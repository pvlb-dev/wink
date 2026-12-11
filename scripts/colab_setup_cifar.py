import os, shutil, tarfile
from pathlib import Path
out=Path('/content/data/cifar10'); out.mkdir(parents=True,exist_ok=True)
parts=sorted(Path('/content').glob('cifar.part*'))
assert len(parts)==6, parts
with open(out/'cifar-10-python.tar.gz','wb') as f:
    for p in parts:
        f.write(p.read_bytes())
with tarfile.open(out/'cifar-10-python.tar.gz') as t:
    t.extractall(out, filter='data')
print('cifar ready', len(list(out.glob('cifar-10-batches-py/*'))), flush=True)
