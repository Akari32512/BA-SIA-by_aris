"""Single-GPU satellite FL simulator. Run from this directory."""
import csv
import gzip
import hashlib
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from torchvision.datasets import MNIST, FashionMNIST
from LeNet import LeNet
from aggregation import relay, schedule, trace, SLOT, ENTRY, check

METHODS = ['dense', 'sia', 'tc', 'matched', 'instant', 'ba']
LINKS = {'low': (1, 5), 'mid': (5, 15), 'high': (15, 30)}


def data(name):
    cls = {'MNIST': MNIST, 'FashionMNIST': FashionMNIST}[name]
    root = Path('data') / name / 'raw'
    for filename, digest in cls.resources:
        src = root / filename
        if not src.exists():
            cls('data', download=True)
        assert hashlib.md5(src.read_bytes()).hexdigest() == digest, filename
        dst = src.with_suffix('')
        with gzip.open(src) as stream:
            dst.write_bytes(stream.read())
    def split(train):
        ds = cls('data', train=train)
        x = ds.data.to('cuda').float().unsqueeze(1) / 127.5 - 1
        return F.pad(x, (2, 2, 2, 2), value=-1), ds.targets.to('cuda')
    return split(True) + split(False)


def run(dataset, tensors, seed, clients, link, method, rounds, folder, ratio=.025):
    tag = f'{dataset}-{seed}-{clients}-{link}-{method}-{ratio}'
    path = folder / (tag + '.csv')
    if path.exists():
        return
    start = time.monotonic()
    torch.manual_seed(seed)
    model = LeNet().cuda()
    weights = parameters_to_vector(model.parameters()).detach()
    dim = weights.numel()
    errors = weights.new_zeros((clients, dim))
    train, labels, test, targets = tensors
    rng = np.random.default_rng(seed)
    ids = rng.permutation(len(train))[:12000].reshape(clients, -1)
    rates = trace(seed, rounds, clients, LINKS[link])
    caps = schedule(rates, dim, method)
    tmp = path.with_suffix('.partial')
    with tmp.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['round','correct','test_size','bytes','overruns','seconds','allowance','residual_norm'])
        for r in range(rounds):
            incoming = torch.zeros_like(weights)
            nnz = []
            for i, shard in enumerate(ids):
                vector_to_parameters(weights.clone(), model.parameters())
                opt = torch.optim.SGD(model.parameters(), lr=.06, momentum=.8)
                for batch in np.array_split(rng.permutation(shard), 5):
                    b = torch.as_tensor(batch, device='cuda')
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(model(train[b]), labels[b])
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    delta = (parameters_to_vector(model.parameters()) - weights) / clients
                    incoming, errors[i] = relay(delta, incoming, errors[i], method, caps[r,i], ratio)
                    nnz.append(incoming.count_nonzero())
            sizes = torch.stack(nnz).cpu().numpy() * ENTRY
            if method == 'dense':
                sizes[:] = dim * 4
            delays = sizes * 8 / rates[r]
            if method in ('instant', 'ba', 'matched'):
                assert (sizes <= caps[r] * ENTRY).all() and (delays <= SLOT + 1e-12).all()
            weights = weights + incoming
            with torch.no_grad():
                vector_to_parameters(weights, model.parameters())
                assert weights.isfinite().all()
                prediction = torch.cat([model(chunk) for chunk in test.split(500)])
                correct = int((prediction.argmax(1) == targets).sum())
            writer.writerow([r+1, correct, len(test), sizes.sum(), (delays>SLOT).sum(),
                             delays.sum(), caps[r].sum()*ENTRY, errors.norm().item()])
            f.flush()
            if r in (0, rounds-1) or (r+1)%10 == 0:
                print(tag, r+1, correct/len(test), 'elapsed', round(time.monotonic()-start, 2))
    os.replace(tmp, path)


if __name__ == '__main__':
    assert torch.cuda.device_count() == 1, 'Expose exactly one GPU'
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    check()
    mode = sys.argv[1]
    assert mode in ('pilot', 'main', 'extra')
    print(torch.__version__, torch.cuda.get_device_name(), mode)
    folder = Path(mode)
    folder.mkdir(exist_ok=True)
    for name in (['FashionMNIST'] if mode=='extra' else ['MNIST','FashionMNIST']):
        tensors = data(name)
        for seed in ([77] if mode=='pilot' else [11,22,33]):
            if mode=='extra':
                for n, link in [(6,'mid'),(24,'mid'),(12,'low'),(12,'high')]:
                    for method in ('matched','instant','ba'):
                        run(name,tensors,seed,n,link,method,30,folder)
                for ratio in (.01,.05,.10):
                    run(name,tensors,seed,12,'mid','sia',30,folder,ratio)
            else:
                for method in METHODS:
                    run(name,tensors,seed,12,'mid',method,5 if mode=='pilot' else 30,folder)
    print('COMPLETE', mode)
