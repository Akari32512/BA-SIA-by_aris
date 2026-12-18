"""One serial collection path. All message sizes are in bytes."""
import numpy as np
import torch

ENTRY = 8  # fp32 value, uint32 index
SLOT = 0.01  # seconds


def trace(seed, rounds, clients, mbps):
    rng = np.random.default_rng(seed + 10000)
    return rng.uniform(*mbps, (rounds, clients)) * 1e6


def schedule(rates, dim, method, beta=0.8):
    """Compute causal caps except for the offline, traffic-matched control."""
    if not 0 <= beta <= 1 or (rates < 0).any():
        raise ValueError("Invalid smoothing or link rate")
    ema = rates[0].copy()
    caps = []
    for row in rates:
        ema = beta * ema + (1 - beta) * row
        effective = np.minimum(ema, row) if method in ('ba', 'matched') else row
        caps.append(np.minimum(dim, np.floor(effective * SLOT / (8 * ENTRY))).astype(int))
    caps = np.array(caps)
    if method == 'matched':
        # A constant ceiling clipped to instantaneous capacity. Match the
        # full trace BA allowance to within one coordinate per transmission.
        raw = schedule(rates, dim, 'instant')
        lo, hi = 0, dim
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if np.minimum(raw, mid).sum() <= caps.sum():
                lo = mid
            else:
                hi = mid - 1
        return np.minimum(raw, lo)
    return caps


def select(v, k):
    indices = v.abs().topk(int(k), sorted=False).indices
    return torch.zeros_like(v).scatter_(0, indices, v[indices])


def relay(local, incoming, residual, method, cap, ratio=0.025):
    """All inputs are normalized contributions, not model weights."""
    if method == 'dense':
        return incoming + local, residual
    value = local + residual
    if method in ('sia', 'tc'):
        sent = select(value, max(1, int(ratio * value.numel())))
        if method == 'tc':
            sent = torch.where(incoming != 0, value, sent)
        return incoming + sent, value - sent
    if method not in ('instant', 'ba', 'matched'):
        raise ValueError(method)
    total = incoming + value
    sent = select(total, cap)
    return sent, total - sent


def check():
    rates = np.array([[1e6, 5e6], [10e6, 0], [3e6, 10e6]])
    raw = schedule(rates, 3000, 'instant')
    ba = schedule(rates, 3000, 'ba')
    matched = schedule(rates, 3000, 'matched')
    assert (ba <= raw).all() and ba[1, 1] == 0 and ba[1, 0] < raw[1, 0]
    assert 0 <= ba.sum() - matched.sum() < rates.size
    assert (matched <= raw).all()
    for key in ('ba', 'instant', 'matched', 'sia', 'tc', 'dense'):
        x, y, z = torch.tensor([1., -4., 2.]), torch.tensor([0., 0., 3.]), torch.zeros(3)
        out, error = relay(x, y, z, key, 1)
        torch.testing.assert_close(out + error, x + y)
        if key in ('ba', 'instant', 'matched'):
            assert out.count_nonzero() == 1
            assert relay(x, y, z, key, 0)[0].count_nonzero() == 0
        if key == 'tc':
            torch.testing.assert_close(out, torch.tensor([0., -4., 5.]))
    print('Relay and budget checks passed')


if __name__ == '__main__':
    check()
