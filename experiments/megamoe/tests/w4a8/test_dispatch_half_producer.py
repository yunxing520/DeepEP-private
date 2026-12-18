"""Contracts for the independent cooperative K128 schedule and selector."""
import importlib.util
from pathlib import Path
import random
import re
import sys
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
PYTHON = ROOT / 'python/deep_ep_experimental/megamoe'


def load(name):
    spec = importlib.util.spec_from_file_location(name, PYTHON / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DispatchHalfProducerTests(unittest.TestCase):
    def test_producer_banks_and_queues_never_share_a_reserved_hardware_event(self):
        text = (ROOT/'csrc/kernels/mega_moe_urma/int8_int4/liquid_dispatch_fragment.hpp').read_text()
        start = text.index('struct HalfWeightProducer {')
        stop = text.index('    __aicore__ inline void Produce(',start)
        init = text[start:stop]
        calls = re.findall(r'(inputEmpty|inputReady|outputEmpty|outputReady)\[bank\] = pipe\.'
                           r'(FetchEventID|AllocEventID)(?:<HardEvent::(\w+)>\(\)|\(HardEvent::(\w+)\));',init)
        self.assertEqual(len(calls),4)
        occupied, assigned = {}, {}
        # CANN9.2 kernel_tpipe_impl.h: Fetch only sff0; Alloc also sbitset1.
        for bank in range(2):
            for field,method,template,event in calls:
                event = template or event
                pool = occupied.setdefault(event,set())
                identity = next(value for value in range(8) if value not in pool)
                assigned[field,bank] = identity
                if method=='AllocEventID': pool.add(identity)
        for field,_,template,event in calls:
            event = template or event
            self.assertNotEqual(assigned[field,0],assigned[field,1],'FetchEventID does not reserve a bank event')
            queue = next(value for value in range(8) if value not in occupied[event])
            self.assertNotIn(queue,[assigned[field,0],assigned[field,1]],'TQue would reuse producer event')

    def test_independent_cursor_matches_cube_for_empty_experts_and_tail_batches(self):
        m = load('int4_half_producer')
        rng = random.Random(20261218)
        for counts in ([], [0] * 40, [1, 0, 257, 512, 3], [800, 1, 300],
                       *[[rng.randrange(514) for _ in range(11)] for _ in range(5)]):
            ends, fragments = [], []
            begin = 0
            for expert, count in enumerate(counts):
                end = begin + count
                ends.append(end)
                fragments.extend((expert, row, min(row + 256, end)) for row in range(begin, end, 256))
                begin = end
            batches = [fragments[start:start + 4] for start in range(0, len(fragments), 4)]
            order = []
            for batch in range(len(batches)):
                order.append((0, batch))
                if batch:
                    order.append((1, batch - 1))
            if batches:
                order.append((1, len(batches) - 1))
            expected = [[] for _ in range(28)]
            offsets = [0, 0]
            for phase, batch in order:
                columns, groups = ((12, 16), (16, 6))[phase]
                for fragment, (expert, begin, end) in enumerate(batches[batch]):
                    for column in range(columns):
                        core = (offsets[phase] + fragment * columns + column) % 28
                        for group in range(groups):
                            expected[core].append((phase, batch * 4 + fragment, expert, begin, end, column, group))
                offsets[phase] += len(batches[batch]) * columns
            for core in range(28):
                actual = list(m.weight_tasks(ends, core, columns=(12, 16), groups=(16, 6)))
                self.assertEqual([task[:-1] for task in actual], expected[core])
                self.assertEqual([task[-1] for task in actual], list(range(len(actual))))

    def test_selector_rejects_unsupported_variants_before_compiler_access(self):
        m = load('int4_native')
        with patch.dict(sys.modules, {'deep_ep': types.ModuleType('deep_ep')}):
            for value in (1, '1', None):
                with self.assertRaisesRegex(ValueError, 'Half'):
                    m._compile(True, fused=True, fragment_overlap=True, dispatch_overlap=True,
                               dispatch_half_producer=value)
            for options in ({}, {'fragment_overlap': True},
                            {'fragment_overlap': True, 'dispatch_overlap': True, 'dispatch_trace': True}):
                with self.assertRaisesRegex(ValueError, 'Half'):
                    m._compile(True, fused=True, dispatch_half_producer=True, **options)


if __name__ == '__main__':
    unittest.main()
