"""Infrastructure-owned executable paths, never Agent-supplied call arguments."""
import hashlib
import json
import os
import platform
from pathlib import Path
import shutil


def resolve_executable(name):
    explicit=os.environ.get('ORPICK_'+name.upper()+'_BIN')
    local=os.environ.get('ORPICK_LOCAL_MINIZINC_BIN') if name=='minizinc' else None
    root=os.environ.get('ORPICK_LOCAL_DEPLOYMENT_ROOT')
    if local and root and explicit==str(Path(root)/'runtime/bin/minizinc'):
        # Only the verified deployment may redirect its own copied wrapper.
        # A deliberate external override keeps its original meaning.
        expected=Path(root)/'local_minizinc/bin/minizinc'
        if Path(local)!=expected or expected.is_symlink() or not expected.is_file():
            raise ValueError('local MiniZinc deployment entry is not bound')
        explicit=local
    if explicit:
        path=Path(explicit)
        return str(path) if path.is_absolute() and path.is_file() and os.access(path,os.X_OK) else None
    system=shutil.which(name)
    if system:return system
    root=Path(__file__).resolve().parents[2]/'runtime/toolchains'
    manifest=root/'ENGINES.json'
    if not manifest.is_file():return None
    entry=json.loads(manifest.read_text()).get(name)
    if entry is None:return None
    if entry.get('platform')!=platform.system() or entry.get('machine')!=platform.machine():return None
    path=(root/entry['relative_path']).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file() or not os.access(path,os.X_OK):return None
    if hashlib.sha256(path.read_bytes()).hexdigest()!=entry['binary_sha256']:raise ValueError('runtime executable digest mismatch: '+name)
    return str(path)
