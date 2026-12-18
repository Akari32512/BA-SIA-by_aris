"""Fetch the exact upstream model and verify all raw dataset archives."""
from pathlib import Path
import hashlib
from urllib.request import urlopen
from torchvision.datasets import FashionMNIST, MNIST

commit = '995a840b0debc5ef50c8f6e7d843bf5a3eb61917'
url = 'https://raw.githubusercontent.com/sourav2609/Sparse-Incremental-Aggregation/'
target = Path('LeNet.py')
source = target.read_bytes() if target.exists() else urlopen(
    url + commit + '/My%20Code%20v.1/fedml_api/model/LeNet/LeNet.py', timeout=90).read()
if hashlib.sha256(source).hexdigest() != '3a23bb748922e69c95109fa7165d40fb4676ef0a9d2bdc76fc5eb3b91b752655':
    raise ValueError('LeNet version mismatch')
target.write_bytes(source)
for cls, base in [(MNIST,'https://ossci-datasets.s3.amazonaws.com/mnist/'),
                  (FashionMNIST,'https://storage.googleapis.com/tensorflow/tf-keras-datasets/')]:
    folder = Path('data') / cls.__name__ / 'raw'
    folder.mkdir(exist_ok=True, parents=True)
    for filename, digest in cls.resources:
        p = folder / filename
        raw = p.read_bytes() if p.exists() else urlopen(base + filename,timeout=180).read()
        if hashlib.md5(raw).hexdigest() != digest:
            raise ValueError(filename)
        p.write_bytes(raw)
        print('Verified', p)
