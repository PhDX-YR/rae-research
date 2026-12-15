import math
import numpy as np

def survival(a, b, ta, tb, mask):
    ia = np.searchsorted(ta, a[mask].astype(np.float64), side='right') - 1
    ib = np.searchsorted(tb, b[mask].astype(np.float64), side='right') - 1
    assert (ia >= 0).all() and (ib >= 0).all()
    hist = np.bincount(ia * len(tb) + ib, minlength=len(ta) * len(tb)).reshape(len(ta), len(tb))
    return hist[::-1, ::-1].cumsum(0).cumsum(1)[::-1, ::-1]

def clean_rule(rule):
    return {k: None if isinstance(v, float) and v == -math.inf else v for k, v in rule.items()}

def choose(a, b, labels, strategy, targets):
    n = len(labels)
    pos = np.eye(n, dtype=bool)
    same = (labels[:, None] == labels[None, :]) & ~pos
    cross = labels[:, None] != labels[None, :]
    pa, pb = (np.diag(a), np.diag(b))
    ta = np.r_[-np.inf, np.unique(pa).astype(np.float64)] if strategy != 'z0' else np.array([-np.inf])
    tb = np.r_[-np.inf, np.unique(pb).astype(np.float64)] if strategy != 'eps' else np.array([-np.inf])
    true = survival(a, b, ta, tb, pos)
    sw = survival(a, b, ta, tb, same)
    cw = survival(a, b, ta, tb, cross)
    cost = sw * int(cross.sum()) + cw * int(same.sum())
    allwrong = sw + cw
    frontier = []
    for tp in range(math.ceil(0.9 * n), n + 1):
        indices = np.flatnonzero(true == tp)
        if not len(indices):
            continue
        c = cost.ravel()[indices]
        indices = indices[c == c.min()]
        w = allwrong.ravel()[indices]
        indices = indices[w == w.min()]
        i, j = np.unravel_index(int(indices[0]), true.shape)
        frontier.append(dict(strategy=strategy, cal_true=tp, cal_same=int(sw[i, j]), cal_cross=int(cw[i, j]), objective_cost=int(cost[i, j]), eps_cutoff=float(ta[i]), z0_cutoff=float(tb[j])))
    rules = []
    for target in targets:
        eligible = [r for r in frontier if r['cal_true'] >= math.ceil(n * target - 1e-09)]
        best = min(eligible, key=lambda r: (r['objective_cost'], -r['cal_true'], r['cal_same'] + r['cal_cross'], r['eps_cutoff'], r['z0_cutoff']))
        rules.append(dict(target=target, **best))
    return (rules, frontier)
