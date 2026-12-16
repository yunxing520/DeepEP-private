"""Gate-side kernels against the replaced path. Run on one NPU: python tests/w4a8/test_gate_dispatch.py"""

import torch
import torch_npu  # noqa: F401
from deep_ep_experimental.megamoe.int4_native import LiquidKernels


def reference_route(ids, experts):
    dest = torch.where((ids >= 0) & (ids < experts), ids, experts).int()
    permutation = (dest * ids.numel() + torch.arange(ids.numel(), device=ids.device)).float().argsort().int()
    counts = torch.zeros(experts + 1, dtype=torch.int32, device=ids.device)
    counts.scatter_add_(0, dest.long(), torch.ones_like(dest))
    return permutation, counts[:-1].cumsum(0, dtype=torch.int32)


def main():
    torch.npu.set_device(0)
    kernels = LiquidKernels()
    torch.manual_seed(7)
    failures = 0
    for experts, tokens in ((384, 512), (384, 5), (640, 512), (640, 1), (640, 10)):
        for invalid in (0, 1):
            ids = torch.randint(0, experts, (tokens, 8), dtype=torch.int32)
            if invalid:
                ids.view(-1)[::7] = -1
            ids = ids.npu()
            permutation, inverse, ends = kernels.gate_route(ids, experts)
            ref_permutation, ref_ends = reference_route(ids.flatten(), experts)
            same_route = torch.equal(permutation, ref_permutation) and torch.equal(ends, ref_ends) and torch.equal(
                inverse, torch.argsort(ref_permutation).int()
            )
            failures += not same_route
            for width in (3840, 4096):
                x = torch.randn(tokens, width).bfloat16().npu()
                smooth = (0.5 + torch.rand(width) / 16).float().npu()
                packed, scales = kernels.gate_quant(x, smooth, inverse)
                q, sx = kernels.quantize(x, smooth)
                tokens_of = ref_permutation.long() // 8
                same_quant = torch.equal(packed, q.index_select(0, tokens_of)) and torch.equal(
                    scales, sx.index_select(0, tokens_of)
                )
                failures += not same_quant
                print(f"experts={experts} tokens={tokens} invalid={invalid} width={width} "
                      f"route={same_route} quant={same_quant}", flush=True)
    print("GATE_DISPATCH_PASS" if not failures else f"GATE_DISPATCH_FAIL {failures}")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
