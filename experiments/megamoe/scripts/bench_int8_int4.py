"""Measure complete-forward EP16 arms. Run with torchrun from outside the repo.

Use the destination experiments source for integer arms and the historical
FP8/FP4 bundle for the fp arm. Both use the historical route/input generator.
The fixtures are synthetic; finite/count/graph checks are not model acceptance.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


SHAPES = {"case3": (3840, 1280, 24), "case4": (4096, 1536, 40)}
WORLD, TOPK, ROUNDS = 16, 8, 30
ROUTE_SEED, DATA_SEED = 20261014, 20261207


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=SHAPES, required=True)
    parser.add_argument("--bs", required=True, help="comma separated: 1..10 or 448..512")
    parser.add_argument("--capacity", type=int, default=512)
    parser.add_argument("--schedule", choices=("urma", "urma_fused_reduce", "urma_gate_pack", "urma_gate_tile",
                                               "urma_gate_tile_prefetch", "urma_gate_tile_prefetch_a",
                                               "urma_gate_tile_rotate_k", "urma_gate_tile_cache_fc1",
                                               "urma_gate_small_route",
                                               "urma_gate_packet", "urma_gate_direct_return",
                                               "urma_gate_vector_return", "urma_gate_vector_return_cast",
                                               "urma_gate_vector_return_mte",
                                               "urma_gate_vector_combine", "urma_gate_vector_roundtrip", "fp"), required=True)
    parser.add_argument("--session-candidate", help="Measure --schedule and this integer candidate in one ABBA session")
    parser.add_argument("--hot-multiplier-x2", type=int, choices=(2, 4), default=2)
    parser.add_argument("--gate", action="store_true", help="Quantize in the Gate inside the timed graph")
    parser.add_argument("--cache-mode", choices=("warm", "cold"), required=True)
    parser.add_argument("--cache-flush-lib", type=Path)
    parser.add_argument("--phase-trace", action="store_true", help="Run instrumented, serial warm URMA diagnostics")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        args.bs = [int(bs) for bs in args.bs.split(",")]
    except ValueError:
        parser.error("expected comma-separated integer batch sizes")
    if (not 1 <= args.capacity <= 512 or len(set(args.bs)) != len(args.bs)
            or any(not (1 <= bs <= 10 or 448 <= bs <= 512) or bs > args.capacity for bs in args.bs)):
        parser.error("BS must be unique and in [1,10] or [448,512], within capacity [1,512]")
    if (args.cache_mode == "cold") != (args.cache_flush_lib is not None):
        parser.error("cold cache measurements require --cache-flush-lib; warm does not use it")
    if args.gate and args.schedule == "fp":
        parser.error("--gate requires INT8xINT4")
    if args.phase_trace and (args.schedule == "fp" or args.cache_mode != "warm"):
        parser.error("--phase-trace requires warm INT8xINT4 URMA")
    if args.session_candidate is not None:
        if args.schedule == "fp" or args.phase_trace:
            parser.error("--session-candidate requires integer full-forward events")
        from deep_ep_experimental.megamoe.int4_performance import valid_pair

        if not valid_pair(args.schedule, args.session_candidate, gate=args.gate):
            parser.error("invalid integer ABBA control/candidate pair")
    return args


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(tensor):
    import torch

    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def sample_graph(graph, stream, flusher, synchronize_ranks, torch):
    """Keep the stream fed, with no host collective between timed forwards."""
    events = [(torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True))
              for _ in range(ROUNDS)]
    torch.npu.synchronize()
    synchronize_ranks("before full forward samples")
    with torch.npu.stream(stream):
        for start, stop in events:
            flusher()
            start.record(stream)
            graph.replay()
            stop.record(stream)
    stream.synchronize()
    return [float(start.elapsed_time(stop)) * 1000 for start, stop in events]


def sample_phases(args, torch, megamoe, buf, weights, x, y, eager, graph, stream, agree, barrier, trace_lib):
    from deep_ep_experimental.megamoe.int4_phase_trace import PhaseTrace, TRACE_ROUNDS
    from deep_ep_experimental.megamoe.int4_urma import forward

    trace = PhaseTrace(torch, trace_lib, stream, y.device, args.schedule, gate=args.gate, bs=y.shape[0])
    stream.synchronize()
    barrier("before phase trace capture")
    traced = torch.npu.NPUGraph()
    with torch.npu.graph(traced, stream=stream):
        trace.mark("start")
        if args.gate:
            megamoe.int8_int4_mega_gate(x, weights, buf)
            trace.mark("gate_quant")
        with buf._lock, torch.no_grad():
            forward(buf, y, weights, None if args.gate else x, None, trace=trace)

    # Serialize replays so each trace read refers to exactly one iteration.
    # Alternate control/candidate order, with the same untimed rank barrier.
    def measure(candidate, label):
        start = torch.npu.Event(enable_timing=True)
        stop = torch.npu.Event(enable_timing=True)
        if candidate:
            trace.reset()
            y.fill_(float("nan"))
        stream.synchronize()
        barrier(label)
        start.record(stream)
        (traced if candidate else graph).replay()
        stop.record(stream)
        stream.synchronize()
        return float(start.elapsed_time(stop)) * 1000

    samples = []
    for i in range(TRACE_ROUNDS):
        row = {}
        for candidate in ((False, True) if i % 2 == 0 else (True, False)):
            name = "traced" if candidate else "plain"
            row[name + "_us"] = measure(candidate, f"phase diagnostic {i} {name}")
            if candidate:
                agree(torch.equal(y.cpu(), eager), "phase graph output matches eager", require_true=True)
                row.update(trace.read())
        samples.append(row)
    return samples


def build_weights(args, rank, h, i, local, torch, np, megamoe):
    if args.schedule == "fp":
        from deep_ep_experimental.megamoe.reference import make_weights

        raw = make_weights(local, h, i, DATA_SEED + rank)
        identity = [hashlib.sha256(a.tobytes()).hexdigest() for pair in raw for a in pair]
        pairs = [(torch.from_numpy(data).npu(), torch.from_numpy(scale).npu().view(torch.float8_e8m0fnu))
                 for data, scale in raw]
        return megamoe.transform_weights_for_mega_moe(*pairs), identity

    # Dense synthetic packed q4, no repeated-row shortcut. Keep both Smooth
    # factors and all quantization metadata fixed across the integer arms.
    def projection(n, k, seed):
        rng = np.random.default_rng(seed)
        shape = (local, n, k // 256)
        packed = rng.integers(0, 256, (local, n, k // 2), dtype=np.uint8)
        step = rng.integers(2, 14, shape, dtype=np.uint8)
        offset = 128 - 7 * step
        scale = rng.uniform(2e-4, 4e-4, (local, n)).astype(np.float32)
        arrays = (packed, scale, step, offset)
        identity = [hashlib.sha256(a.tobytes()).hexdigest() for a in arrays]
        return tuple(torch.from_numpy(a).npu() for a in arrays), identity

    w1, hashes1 = projection(2 * i, h, DATA_SEED + rank * 2)
    w2, hashes2 = projection(h, i, DATA_SEED + rank * 2 + 1)
    m1 = 0.5 + torch.arange(h).remainder(13).float() / 16
    m2 = 0.5 + torch.arange(i).remainder(17).float() / 16
    packed = megamoe.prepare_int8_int4_weights(
        w1, w2, spec1=megamoe.IntWeightSpec.liquid256(0, "fc1"),
        spec2=megamoe.IntWeightSpec.liquid256(0, "fc2"), smooth1=m1.npu(), smooth2=m2.npu(),
    )
    return packed, [*hashes1, *hashes2, digest(m1), digest(m2)]


def run(args, torch, np, rank, device, megamoe, agree, barrier, *, control_group=None):
    from deep_ep_experimental.megamoe.reference import bf16
    from moe_comm_bench import routing
    import deep_ep
    import torch_npu

    h, i, local = SHAPES[args.case]
    config = dict(case=args.case, batches=args.bs, capacity=args.capacity, topk=TOPK, world=WORLD,
                  routing="ref-balanced", hot=args.hot_multiplier_x2, route_seed=ROUTE_SEED,
                  data_seed=DATA_SEED, cache_mode=args.cache_mode, rounds=ROUNDS,
                  metric="same_stream_complete_forward_event_us",
                  verification_scope="synthetic_count_finite_eager_graph")
    if args.phase_trace:
        from deep_ep_experimental.megamoe.int4_phase_trace import TRACE_METRIC, TRACE_ROUNDS

        config.update(metric=TRACE_METRIC, rounds=TRACE_ROUNDS)
    if args.gate:
        config["input_quantization"] = "gate_in_graph"
    if args.session_candidate is not None:
        from deep_ep_experimental.megamoe.int4_performance import ABBA_SESSION

        config["launch_mode"] = ABBA_SESSION
    compare = dict(config, torch=torch.__version__, torch_npu=torch_npu.__version__,
                   device=torch.npu.get_device_name(device), routing_source_sha256=sha(routing.__file__),
                   cache_lib_sha256=sha(args.cache_flush_lib) if args.cache_flush_lib else None,
                   topology_sha256=os.getenv("PHASE1_TOPOLOGY_SHA256"),
                   npu_visibility=os.getenv("ASCEND_RT_VISIBLE_DEVICES"))
    with open(Path(deep_ep.__file__).with_name("_build_info.json")) as stream:
        sdk_info = json.load(stream)
    manifest = dict(compare=compare, sdk_info=sdk_info, deep_ep=deep_ep.__file__, experiment=megamoe.__file__,
                    schedule=args.schedule, entry_sha256=sha(__file__), rank=rank,
                    ascend_home=os.getenv("ASCEND_HOME_PATH"),
                    environment={k: v for k, v in sorted(os.environ.items())
                                 if k.startswith(("DEEPEP_MEGAMOE_", "ASCEND_RT_"))})
    if args.session_candidate is not None:
        manifest.update(session_id=args.session_id, session_arm=args.session_arm,
                        shmem_endpoint=os.environ["DEEPEP_SHMEM_ENDPOINT"])
    if args.cache_mode == "cold":
        from moe_comm_bench.cache.icache import ICacheFlusher, resolve_device_cache_info
        from moe_comm_bench.cache.l2 import L2CacheFlusher

        aic, l2_bytes = resolve_device_cache_info(rank)
        sink = torch.zeros(16, dtype=torch.uint8, device=device)
        icache = ICacheFlusher(str(args.cache_flush_lib), sink, aic, l2_bytes)
        l2 = L2CacheFlusher(str(args.cache_flush_lib), device, l2_bytes=l2_bytes, aic_count=aic)
        compare["icache"] = icache.metadata()
        compare["l2"] = l2.metadata()

        def flush():
            l2()
            icache()
    else:
        def flush():
            pass

    agree(compare, "benchmark configuration")
    local_out = args.output / f"rank_{rank:02d}"
    local_out.mkdir(parents=True, exist_ok=False)
    weights, identity = build_weights(args, rank, h, i, local, torch, np, megamoe)
    fp = args.schedule == "fp"
    if fp:
        extension = megamoe.api._extension()
        manifest["kernel_library"] = extension.__file__
        manifest["kernel_sha256"] = sha(extension.__file__)
    else:
        manifest["git_head"] = subprocess.check_output(
            ["git", "-C", str(Path(__file__).resolve().parents[3]), "rev-parse", "HEAD"], text=True
        ).strip()
    kwargs = dict(ranks_per_node=16) if fp else dict(
        mma_type="int8xint4", quant_spec=weights.spec, schedule=args.schedule, control_group=control_group,
    )
    # The runtime owns the SHMEM workspace; prepare within this rank's group.
    buf = megamoe.SymmBuffer(agree.group, WORLD * local, args.capacity, TOPK, h, i, **kwargs)
    try:
        if not fp:
            library = buf._runtime.kernels.lib._name
            manifest["kernel_library"] = library
            manifest["kernel_sha256"] = sha(library)
        if args.phase_trace:
            from deep_ep_experimental.megamoe.int4_native import _compile

            trace_lib = _compile(urma=True, trace=True)
            manifest["trace_kernel_library"] = trace_lib._name
            manifest["trace_kernel_sha256"] = sha(trace_lib._name)
        write(local_out / "manifest.json", dict(manifest, weight_sha256=identity))
        stream = buf._runtime.stream
        for bs in args.bs:
            barrier(f"BS{bs} start")
            routes = routing.make_ref_balanced_expert_ids(
                bs, WORLD, WORLD * local, TOPK, ROUTE_SEED, args.hot_multiplier_x2
            )
            rng = np.random.default_rng(DATA_SEED + rank * 1009 + bs)
            act = torch.from_numpy(bf16(rng.normal(0, 0.2, (bs, h)).astype(np.float32))).bfloat16()
            p = rng.random((bs, TOPK), dtype=np.float32)
            p /= np.abs(p).sum(axis=1, keepdims=True)
            route_weights = torch.from_numpy(p)
            expected = torch.bincount(routes.flatten().long(), minlength=WORLD * local)
            expected = expected[rank * local:(rank + 1) * local]
            with torch.npu.stream(stream):
                if not fp:
                    buf.prepare(bs)
                buf.topk_idx[:bs].copy_(routes[rank])
                buf.topk_weights[:bs].copy_(route_weights)
                x = act.to(device)
                y = torch.empty_like(x)
                stats = torch.zeros(local, dtype=torch.int32, device=device)
                if fp:
                    def call(counts=None):
                        megamoe.fp8_fp4_mega_moe(y, *weights, buf, x=x, cumulative_local_expert_recv_stats=counts)
                elif args.gate:
                    def call(counts=None):
                        # Precomputed routing is held fixed in both arms; FC1 Quant stays inside the graph.
                        megamoe.int8_int4_mega_gate(x, weights, buf)
                        megamoe.int8_int4_mega_moe(y, weights, buf, cumulative_local_expert_recv_stats=counts)
                else:
                    def call(counts=None):
                        megamoe.int8_int4_mega_moe(y, weights, buf, x=x, cumulative_local_expert_recv_stats=counts)

                # Match frequency/collective warmup across arms; none enters the events.
                a = torch.empty((4096, 4096), dtype=torch.float16, device=device).fill_(0.01)
                for _ in range(20):
                    _ = a @ a
                del a, _
                call(stats)
                eager = y.cpu().clone()
                ok = bool(torch.isfinite(eager).all() and torch.any(eager)) and torch.equal(stats.cpu().long(), expected)
                agree(ok, "finite nonzero eager output and expert counts", require_true=True)
                for _ in range(4):
                    call()
                stream.synchronize()
                barrier(f"BS{bs} before capture")
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    call()
                y.fill_(float("nan"))
                graph.replay()
                stream.synchronize()
                agree(torch.equal(y.cpu(), eager), "graph output matches eager", require_true=True)
                if args.phase_trace:
                    recorded = {"rounds": sample_phases(
                        args, torch, megamoe, buf, weights, x, y, eager, graph, stream, agree, barrier, trace_lib)}
                else:
                    recorded = {"samples_us": sample_graph(graph, stream, flush, barrier, torch)}
                agree(torch.equal(y.cpu(), eager), "timed graph output matches eager", require_true=True)
                del graph
            backend = buf._backend_name if fp else buf.last_launched_backend
            write(local_out / f"bs_{bs}.json", dict(
                bs=bs, rank=rank, **recorded, input_sha256=digest(act),
                route_sha256=digest(routes), route_weights_sha256=digest(route_weights),
                output_sha256=digest(eager), backend=backend,
            ))
            barrier(f"BS{bs} complete")
    finally:
        buf.destroy()
    return local_out


class PeerAgreement:
    def __init__(self, group, gather):
        self.group, self.gather = group, gather

    def __call__(self, value, label, require_true=False):
        peers = self.gather(value, label)
        if any(p != value for p in peers) or (require_true and value is not True):
            raise RuntimeError(f"{label}: {peers}")


def run_session(args, run_arm, barrier, reserve_endpoint, session_id):
    """Each arm gets its own SHMEM lifetime; all ranks finish closing before the next."""
    schedules = (args.schedule, args.session_candidate, args.session_candidate, args.schedule)
    prior = os.environ.get("DEEPEP_SHMEM_ENDPOINT")
    outputs, endpoints = [], set()
    try:
        for index, schedule in enumerate(schedules, 1):
            endpoint = reserve_endpoint()
            if endpoint in endpoints:
                raise RuntimeError("Repeated SHMEM endpoint in ABBA session")
            endpoints.add(endpoint)
            os.environ["DEEPEP_SHMEM_ENDPOINT"] = endpoint
            arm = argparse.Namespace(**vars(args))
            arm.schedule, arm.output = schedule, args.output / f"arm-{index}"
            arm.session_id, arm.session_arm = session_id, index
            outputs.append(run_arm(arm))
            barrier(f"arm {index} SHMEM finalized")
    finally:
        if prior is None:
            os.environ.pop("DEEPEP_SHMEM_ENDPOINT", None)
        else:
            os.environ["DEEPEP_SHMEM_ENDPOINT"] = prior
    return outputs


def main():
    args = parse_args()
    import numpy as np
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401
    from deep_ep_experimental import megamoe

    if ("DEEPEP_MEGAMOE_TIMER" in os.environ
            and os.environ["DEEPEP_MEGAMOE_TIMER"].strip().lower() not in ("", "0", "off")):
        raise ValueError("Disable internal timers before recording full-forward events")
    if int(os.environ["WORLD_SIZE"]) != WORLD or int(os.environ["LOCAL_WORLD_SIZE"]) != WORLD:
        raise ValueError("Single node EP16 required")
    rank = int(os.environ["LOCAL_RANK"])
    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    device = torch.device(f"npu:{rank}")
    if args.schedule == "fp":
        group = megamoe.StoreGroup.from_env()
        try:
            outputs = [run(args, torch, np, rank, device, megamoe,
                           PeerAgreement(group, group.all_gather), group.barrier)]
        except BaseException as error:
            group.abort(str(error))
            raise
        finally:
            group.close()
    else:
        dist.init_process_group("hccl")
        try:
            group = dist.group.WORLD
            # Host-only checks should not initialize or use a device collective.
            control = dist.new_group(backend="gloo")
            try:
                def gather(value, label):
                    objects = [None] * WORLD
                    dist.all_gather_object(objects, value, group=control)
                    return objects

                def barrier(label):
                    dist.barrier(group=control)

                def run_arm(arm):
                    return run(arm, torch, np, rank, device, megamoe,
                               PeerAgreement(group, gather), barrier, control_group=control)

                if args.session_candidate is None:
                    outputs = [run_arm(args)]
                else:
                    import socket
                    from uuid import uuid4

                    session_id = gather(uuid4().hex if rank == 0 else None, "ABBA session identity")[0]
                    ports = set()

                    def reserve_endpoint():
                        endpoint = None
                        if rank == 0:
                            while True:
                                with socket.socket() as sock:
                                    sock.bind(("127.0.0.1", 0))
                                    port = sock.getsockname()[1]
                                if port not in ports:
                                    ports.add(port)
                                    endpoint = f"tcp://127.0.0.1:{port}"
                                    break
                        return gather(endpoint, "arm SHMEM endpoint")[0]

                    outputs = run_session(args, run_arm, barrier, reserve_endpoint, session_id)
            finally:
                dist.destroy_process_group(control)
        finally:
            dist.destroy_process_group()
    for local_out in outputs:
        write(local_out / "completed.json", {"rank": rank, "success": True})


if __name__ == "__main__":
    main()
