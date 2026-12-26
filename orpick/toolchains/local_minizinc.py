"""Relocate only the pinned MiniZinc CLI paths, never models or native bytes."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile


MINI='engines/MiniZinc-2.10.1-x86_64-linux-gnu'
COMMANDS=('minizinc','fzn-chuffed','fzn-gecode')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def prepare(root, spec):
    root=Path(root).resolve()
    original=spec['native_cli_relocation']['original_runtime_root']
    source=root/'runtime';target=root/'local_minizinc'
    pins=spec['files']
    std_prefix='runtime/'+MINI+'/share/minizinc/'
    std={n[len(std_prefix):]:h for n,h in pins.items() if n.startswith(std_prefix)}
    if not std:raise ValueError('MiniZinc standard library pins are missing')

    def bound_text(name):
        path=root/name
        if path.is_symlink() or sha(path)!=pins[name]:
            raise ValueError('MiniZinc relocation source digest mismatch')
        return path.read_text()

    changed={}
    for command in COMMANDS:
        text=bound_text('runtime/bin/'+command)
        if original not in text:raise ValueError('unrecognized original CLI wrapper')
        text=text.replace(original,str(source))
        text=text.replace(str(source/MINI/'share/minizinc'),str(target/'stdlib'))
        if original in text:raise ValueError('shared CLI reference remains')
        changed['bin/'+command]=text.encode()
    for backend in ('chuffed','gecode'):
        name='solvers/'+backend+'.msc'
        text=bound_text(std_prefix+name)
        old=json.dumps(original+'/bin/fzn-'+backend)
        if text.count(old)!=1:raise ValueError('unrecognized original solver configuration')
        text=text.replace(old,json.dumps(str(target/'bin'/('fzn-'+backend))))
        changed['stdlib/'+name]=text.encode()
    expected={'stdlib/'+n:h for n,h in std.items()}
    expected.update({n:hashlib.sha256(data).hexdigest() for n,data in changed.items()})
    # Verify the actual local binaries and every native library in the same
    # pinned MiniZinc bundle. The original v5 check still runs independently.
    native={n:h for n,h in pins.items() if n.startswith('runtime/'+MINI+'/') and
            not n.startswith(std_prefix)}
    for name,wanted in native.items():
        path=root/name
        if path.is_symlink() or sha(path)!=wanted:
            raise ValueError('MiniZinc native bytes differ from the frozen runtime')
    if not target.exists():
        temp=Path(tempfile.mkdtemp(prefix='local-minizinc.partial-',dir=root))
        try:
            shutil.copytree(source/MINI/'share/minizinc',temp/'stdlib')
            (temp/'bin').mkdir()
            for name,data in changed.items():
                path=temp/name;path.write_bytes(data)
                path.chmod(0o755 if name.startswith('bin/') else 0o644)
            verify(temp,expected)
            os.replace(temp,target)
        finally:
            if temp.exists():shutil.rmtree(temp)
    verify(target,expected)
    binding=dict(schema='orpick-local-minizinc-paths-v1',
                 files=expected,native_files=native,native_bytes_unchanged=True,
                 path_only_changes=sorted(changed),optimizer_calls=0)
    marker=root/'LOCAL_MINIZINC_BINDING.json'
    payload=json.dumps(binding,sort_keys=True).encode()
    if marker.exists():
        if marker.read_bytes()!=payload:raise ValueError('MiniZinc relocation binding mismatch')
    else:marker.write_bytes(payload)
    return target/'bin/minizinc'


def verify(target, expected):
    if target.is_symlink() or target.stat().st_uid!=os.getuid():
        raise ValueError('invalid MiniZinc relocation directory')
    actual={str(p.relative_to(target)) for p in target.rglob('*') if p.is_file() or p.is_symlink()}
    if actual!=set(expected):raise ValueError('MiniZinc local file set differs')
    for name,wanted in expected.items():
        path=target/name
        if path.is_symlink() or sha(path)!=wanted:
            raise ValueError('MiniZinc local file digest mismatch')
