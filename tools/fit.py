"""Turn the dense outlines into clean curves."""

import numpy as np


def _bezier(c, t):
    u = 1 - t
    return (u ** 3)[:, None] * c[0] + (3 * u * u * t)[:, None] * c[1] + (3 * u * t * t)[:, None] * c[2] + (t ** 3)[:, None] * c[3]


def _solve(points, t, d0, d1):
    a, b = points[0], points[-1]
    u = 1 - t
    b0, b1, b2, b3 = u ** 3, 3 * u * u * t, 3 * u * t * t, t ** 3
    base = np.outer(b0 + b1, a) + np.outer(b2 + b3, b)
    gap = points - base
    p, q = np.outer(b1, d0), np.outer(b2, d1)
    m = np.array([[np.sum(p * p), np.sum(p * q)], [np.sum(p * q), np.sum(q * q)]])
    v = np.array([np.sum(p * gap), np.sum(q * gap)])
    size = np.hypot(*(b - a))
    try:
        k0, k1 = np.linalg.solve(m, v)
    except np.linalg.LinAlgError:
        k0 = k1 = size / 3
    if not (size * 0.02 < k0 < size * 3 and size * 0.02 < k1 < size * 3):
        k0 = k1 = size / 3
    return np.array([a, a + d0 * k0, b + d1 * k1, b])


def _fit(points, d0, d1, tolerance, heading, first, depth=0):
    """Fit one curve, and split at the worst point while it misses by more than the tolerance."""
    if len(points) < 3:
        size = np.hypot(*(points[-1] - points[0])) / 3
        return [np.array([points[0], points[0] + d0 * size, points[-1] + d1 * size, points[-1]])]
    steps = np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
    t = steps / steps[-1]
    for _ in range(6):
        curve = _solve(points, t, d0, d1)
        on = _bezier(curve, t)
        d = 3 * ((1 - t) ** 2)[:, None] * (curve[1] - curve[0]) + 6 * ((1 - t) * t)[:, None] * (curve[2] - curve[1]) + 3 * (t ** 2)[:, None] * (curve[3] - curve[2])
        t = np.clip(t - np.sum((on - points) * d, axis=1) / np.maximum(np.sum(d * d, axis=1), 1e-9), 0, 1)
        t = np.maximum.accumulate(t)
        t[0], t[-1] = 0, 1
    miss = np.hypot(*(_bezier(curve, t) - points).T)
    worst = int(np.argmax(miss))
    if miss[worst] <= tolerance or depth > 12:
        return [curve]
    worst = min(max(worst, 1), len(points) - 2)
    d = heading[first + worst]
    return (_fit(points[:worst + 1], d0, -d, tolerance, heading, first, depth + 1)
            + _fit(points[worst:], d, d1, tolerance, heading, first + worst, depth + 1))


def outline(ring, tolerance=0.8, step=4.0):
    """Cubic curves around a closed ring of dense points, with nodes at its extremes."""
    raw = np.array(ring.coords[:-1])
    closed = np.vstack([raw, raw[:1]])
    length = np.r_[0, np.cumsum(np.hypot(*np.diff(closed, axis=0).T))]
    count = max(int(length[-1] / step), 24)
    at = np.linspace(0, length[-1], count, endpoint=False)
    points = np.column_stack([np.interp(at, length, closed[:, k]) for k in (0, 1)])
    ahead, behind = np.roll(points, -2, 0), np.roll(points, 2, 0)
    heading = ahead - behind
    heading /= np.maximum(np.hypot(*heading.T), 1e-9)[:, None]
    near = np.roll(points, -1, 0) - np.roll(points, 1, 0)
    near /= np.maximum(np.hypot(*near.T), 1e-9)[:, None]
    # Straight runs are kept straight, so their ends are nodes, and so are the extremes of every curve.
    nodes = set()
    for axis in (0, 1):
        sign = np.sign(np.where(np.abs(near[:, axis]) < 0.02, 0, near[:, axis]))
        last, last_at = 0, 0
        for i in range(2 * count):
            s = sign[i % count]
            if s == 0:
                continue
            if last and s != last and i - last_at < count / 3:
                nodes.add(((last_at + i) // 2) % count)
            last, last_at = s, i
    straight = np.zeros(count, bool)
    span = 8
    for i in range(count):
        ids = [(i + k) % count for k in range(span + 1)]
        run = points[ids]
        d = run[-1] - run[0]
        size = np.hypot(*d)
        off = np.abs((run[:, 0] - run[0, 0]) * d[1] - (run[:, 1] - run[0, 1]) * d[0]) / max(size, 1e-9)
        if off.max() < 0.12:
            straight[ids] = True
    for i in range(count):
        if straight[i] != straight[i - 1]:
            nodes.add(i if straight[i] else (i - 1) % count)
    nodes = sorted(nodes) or [0, count // 2]
    if len(nodes) == 1:
        nodes.append((nodes[0] + count // 2) % count)
        nodes.sort()
    result = []
    for k, start in enumerate(nodes):
        stop = nodes[(k + 1) % len(nodes)]
        size = (stop - start) % count or count
        ids = [(start + j) % count for j in range(size + 1)]
        run = points[ids]
        turn = heading[ids]
        d = run[-1] - run[0]
        drift = np.abs((run[:, 0] - run[0, 0]) * d[1] - (run[:, 1] - run[0, 1]) * d[0]) / max(np.hypot(*d), 1e-9)
        if size >= 2 and drift.max() < 0.5 and all(straight[j] for j in ids):
            result.append(("line", run[-1]))
            continue
        result += [("curve", c[1], c[2], c[3]) for c in _fit(run, turn[0], -turn[-1], tolerance, turn, 0)]
    return points[nodes[0]], result
