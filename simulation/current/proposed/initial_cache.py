"""Reuse an identical public initial decision across paired mission seeds.

The key includes all public arrays, method/options and complete frozen source.
No sampled workloads enter a key or cached value. Disable this cache for all
formal timing with UAV_DISABLE_INITIAL_CACHE=1. Kernels remain unchanged.
"""
from pathlib import Path
from functools import lru_cache
import fcntl,hashlib,json,os
import numpy as np

@lru_cache(maxsize=1)
def identity():
    from ..experiment import source_identity
    return source_identity()

def decision(controller, state, public, method, options):
    if os.environ.get('UAV_DISABLE_INITIAL_CACHE') == '1':
        return controller.select_task(state), False
    assert state.node == 0 and state.time_s == 0 and state.energy_kj == 0
    digest=hashlib.sha256(identity().encode())
    digest.update(json.dumps([method,options],sort_keys=True).encode())
    for name in sorted(public):
        a=np.ascontiguousarray(public[name]);digest.update(name.encode());digest.update(str(a.shape).encode());digest.update(a.tobytes())
    directory=Path(__file__).resolve().parents[3]/'runtime/public_initial_decisions'
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/f'{digest.hexdigest()}.json'
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if path.exists():
            value=json.loads(path.read_text());return (int(value[0]),value[1]),True
        value=controller.select_task(state)
        tmp=path.with_suffix(f'.{os.getpid()}.tmp');tmp.write_text(json.dumps([int(value[0]),value[1]],allow_nan=False));tmp.replace(path)
        return value,False
