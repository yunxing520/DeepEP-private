"""Real C++ checks: scalar-only trace cannot overflow on dense tile events."""
import importlib.util
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[2]
HEADER=ROOT/'csrc/kernels/mega_moe_urma/int8_int4/liquid_pipeline_timer.hpp'
SOURCE=ROOT/'python/deep_ep_experimental/megamoe/int4_pipeline_source.py'


class ScalarPipelineTimerTests(unittest.TestCase):
    def module(self):
        spec=importlib.util.spec_from_file_location('pipeline_source',SOURCE)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        self.assertTrue(hasattr(module,'scalar_timer_variant'),'Bounded scalar-only timer generator is missing')
        return module

    def test_baseline_header_unchanged_and_anchors_fail_closed(self):
        m=self.module(); text=HEADER.read_text()
        self.assertEqual(m.scalar_timer_variant(text,False),text)
        with self.assertRaises(ValueError):m.scalar_timer_variant(text,'yes')
        with self.assertRaises(ValueError):m.scalar_timer_variant('unknown timer',True)

    def test_dense_tile_records_cannot_hide_or_overflow_scalar_envelope(self):
        m=self.module();compiler=shutil.which('clang++') or shutil.which('g++')
        self.assertIsNotNone(compiler)
        for scalar in (False,True):
            with tempfile.TemporaryDirectory() as root:
                root=Path(root);(root/'timer.hpp').write_text(m.scalar_timer_variant(HEADER.read_text(),scalar))
                (root/'main.cpp').write_text('''#include <cstdint>
#include <cassert>
#include <algorithm>
#define LIQUID_TIMER_CPU 1
#define __gm__
#define __aicore__
int64_t asc_get_system_cycle() { return 100; }
template<class T> void asc_store_dev(T* p,T value) { *p=value; }
#include "timer.hpp"
int main() { int64_t data[320]; std::fill(data,data+320,-1);
  liquid256::pipeline::PipelineTimer<true> timer(data,0);
  for(int i=0;i<1000;++i) timer.record(1,10,20,i);
  timer.record(0,100,400,0);timer.flush();
  assert(data[0]==1);
  #ifdef EXPECT_SCALAR
  assert(data[1]==1 && data[4]==100 && data[5]==400 && data[6]==0);
  #else
  assert(data[1]==1001); // Full tracing retains detectable overflow.
  #endif
}
''')
                command=[compiler,'-std=c++17',str(root/'main.cpp'),'-o',str(root/'check')]
                if scalar:command.insert(1,'-DEXPECT_SCALAR')
                subprocess.run(command,check=True,capture_output=True,text=True)
                subprocess.run([str(root/'check')],check=True)


if __name__=='__main__':unittest.main()
