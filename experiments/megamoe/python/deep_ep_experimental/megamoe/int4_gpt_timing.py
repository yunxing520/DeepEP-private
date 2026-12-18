"""Independent GPT scalar timing; normal operator libraries remain unchanged."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def timing_library(normal,shape):
    import fcntl
    from .int4_gpt_timing_source import timing_variant

    binary=Path(normal._name);folder=binary.with_suffix('.sources')
    manifest=json.loads((folder/'manifest.json').read_text())
    if manifest['shape']!=list(shape):
        raise ValueError('GPT scalar timing requires the same complete frozen shape')
    headers={name:(folder/name).read_bytes() for name in manifest['headers']}
    for name,value in headers.items():
        if hashlib.sha256(value).hexdigest()!=manifest['headers'][name]:
            raise ValueError('Frozen GPT generated header identity changed: '+name)
    generated=timing_variant(headers['liquid_fragment.hpp'].decode())
    timer=Path(__file__).resolve().parents[3]/'csrc/kernels/mega_moe_urma/int8_int4/liquid_fragment_timer.hpp'
    compiler=shutil.which('bisheng')
    if compiler is None:raise RuntimeError('GPT scalar timing requires bisheng')
    flags=manifest['flags']
    original_sha=hashlib.sha256(binary.read_bytes()).hexdigest()
    key=hashlib.sha256(original_sha.encode()+generated.encode()+timer.read_bytes()+repr(flags).encode()+
        subprocess.check_output([compiler,'--version'])).hexdigest()
    cache=Path(os.environ.get('DEEPEP_MEGAMOE_TIMING_CACHE','~/.cache/deep_ep/gpt-timing')).expanduser().resolve()
    cache.mkdir(parents=True,exist_ok=True);target=cache/f'timing-{key}.so'
    with (cache/f'{key}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not target.is_file():
            with tempfile.TemporaryDirectory(dir=cache) as scratch:
                scratch=Path(scratch)
                for path in folder.iterdir():
                    if path.is_file() and path.suffix in ('.hpp','.asc'):shutil.copy2(path,scratch/path.name)
                (scratch/'liquid_fragment_timing.hpp').write_text(generated)
                shutil.copy2(timer,scratch/timer.name)
                source=scratch/'liquid.asc'
                source.write_text(source.read_text()+'#include "liquid_fragment_timing.hpp"\n')
                saved=target.with_suffix('.sources');saved.mkdir(exist_ok=True)
                for path in scratch.iterdir():
                    if path.is_file():shutil.copy2(path,saved/path.name)
                (saved/'manifest.json').write_text(json.dumps(dict(shape=shape,compiler=compiler,flags=flags,
                    normal_library=str(binary),normal_sha256=original_sha,diagnostic_only=True,
                    semantics='Scalar observation envelopes; submission is not engine busy time',
                    headers={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in scratch.iterdir() if path.is_file()}),indent=2)+'\n')
                output=scratch/'timing.so'
                subprocess.run([compiler,*flags,'-I',str(timer.parent),str(source),'-o',str(output)],cwd=str(scratch),check=True)
                output.replace(target)
    library=ctypes.CDLL(str(target))
    library.liquid_fragment_timing.argtypes=[ctypes.c_void_p]*19+[ctypes.c_int]*3+[ctypes.c_void_p]
    library.liquid_fragment_timing.restype=None
    return library


class GptFragmentTrace:
    @classmethod
    def create(cls,buf,shape):
        import copy
        import torch
        from .int4_fragment_trace import LANES,LANE_WORDS

        if buf.schedule!='static' or buf.mma_type!='int8xint4' or buf._plan is None:
            raise ValueError('Prepare a frozen INT8xINT4 GPT buffer before scalar timing')
        if buf._stream_is_capturing():raise RuntimeError('Prepare GPT scalar timing before graph capture')
        result=cls();result.shape=tuple(shape)
        result.data=torch.full((LANES,LANE_WORDS),-1,dtype=torch.int64,device=buf._device)
        normal=buf._plan.kernels.lib;result.lib=timing_library(normal,shape)
        result.normal_library=normal._name if hasattr(normal,'_name') else None
        result.kernels=copy.copy(buf._plan.kernels)
        class Proxy:
            def __getattr__(self,name):return getattr(normal,name)
        proxy=Proxy()
        proxy.liquid_fragment=lambda *args:result.lib.liquid_fragment_timing(*args,result.data.data_ptr())
        result.kernels.lib=proxy
        return result

    def reset(self):self.data.fill_(-1)

    def read(self,rank):
        from .int4_fragment_trace import decode_lane
        return [record for lane,data in enumerate(self.data.cpu().tolist()) for record in decode_lane(data,rank,lane)]
