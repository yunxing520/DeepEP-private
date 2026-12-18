"""Selector boundaries for cooperative half-weight scheduling quanta."""
import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]


def native():
    spec = importlib.util.spec_from_file_location('native',ROOT/'python/deep_ep_experimental/megamoe/int4_native.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class HalfQuantumTests(unittest.TestCase):
    def test_invalid_quanta_fail_before_compiler_access(self):
        module = native()
        with patch.dict(sys.modules,{'deep_ep':types.ModuleType('deep_ep')}), patch.object(module.shutil,'which') as compiler:
            for quantum in (0,2,8,32,True,'4',None):
                with self.subTest(quantum=quantum), self.assertRaisesRegex(ValueError,'[Qq]uantum'):
                    module._compile(True,fused=True,fragment_overlap=True,dispatch_overlap=True,
                                    dispatch_half_producer=True,dispatch_half_quantum=quantum)
            compiler.assert_not_called()

    def test_nondefault_quantum_requires_half_producer(self):
        module = native()
        with patch.dict(sys.modules,{'deep_ep':types.ModuleType('deep_ep')}), patch.object(module.shutil,'which') as compiler:
            for quantum in (4,16):
                with self.assertRaisesRegex(ValueError,'[Qq]uantum'):
                    module._compile(True,fused=True,fragment_overlap=True,dispatch_overlap=True,
                                    dispatch_half_quantum=quantum)
            compiler.assert_not_called()

    def test_supported_quanta_pass_validation_without_accessing_a_device(self):
        module = native()
        with patch.dict(sys.modules,{'deep_ep':types.ModuleType('deep_ep')}), patch.object(module.shutil,'which',return_value=None):
            for quantum in (1,4,16):
                with self.assertRaisesRegex(RuntimeError,'bisheng'):
                    module._compile(True,fused=True,fragment_overlap=True,dispatch_overlap=True,
                                    dispatch_half_producer=True,dispatch_half_quantum=quantum)


if __name__ == '__main__': unittest.main()
