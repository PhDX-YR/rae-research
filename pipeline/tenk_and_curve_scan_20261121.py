"""Scan existing cosine scores; no generation, fusion change, or rule overwrite."""
import datetime
import hashlib
import json
from pathlib import Path
import numpy as np

BASE = Path('E:/noiseprints-rae-results/tenk_two_route_20261120_v1/dinov2')


def histogram(a, b, te, tz, mask):
    x = np.searchsorted(te, a[mask], side='right') - 1
    y = np.searchsorted(tz, b[mask], side='right') - 1
    assert (x >= 0).all() and (y >= 0).all()
    return np.bincount(x * len(tz) + y, minlength=len(te) * len(tz)).reshape(len(te), len(tz))


def surviving(hist):
    return hist[::-1, ::-1].cumsum(0).cumsum(1)[::-1, ::-1]


def test():
    a = np.array([[.1, .7, .4], [.5, .8, .2], [.9, .3, .6]])
    b = a.T.copy()
    te = np.array([-np.inf, .1, .4, .8, np.inf])
    tz = np.array([-np.inf, .3, .5, .9, np.inf])
    mask = ~np.eye(3, dtype=bool)
    actual = surviving(histogram(a, b, te, tz, mask))
    for i, e in enumerate(te):
        for j, z in enumerate(tz):
            assert actual[i, j] == ((a >= e) & (b >= z) & mask).sum()


def frontier(t, w, same, cross, te, tz, strategy):
    rows = []
    for i, j in np.ndindex(t.shape):
        if strategy == 'eps' and j != 0:
            continue
        if strategy == 'z0' and i != 0:
            continue
        rows.append((int(w[i, j]), -int(t[i, j]), i, j))
    rows.sort()
    best = -1
    result = []
    for wrong, neg_true, i, j in rows:
        true = -neg_true
        if true <= best:
            continue
        best = true
        result.append(dict(true=true, wrong=wrong, same=int(same[i, j]), cross=int(cross[i, j]),
                           eps_cutoff=None if not np.isfinite(te[i]) else float(te[i]),
                           z0_cutoff=None if not np.isfinite(tz[j]) else float(tz[j])))
    assert all(result[i]['wrong'] < result[i+1]['wrong'] and result[i]['true'] < result[i+1]['true'] for i in range(len(result)-1))
    return result


def main():
    test()
    frozen_path = BASE / 'frozen_rules.json'
    frozen_hash = hashlib.sha256(frozen_path.read_bytes()).hexdigest()
    rules = json.loads(frozen_path.read_text())['rules']
    p = json.loads((BASE / 'protocol.json').read_text())
    a = np.load(BASE / 'pool_open_scores/eps.npy', mmap_mode='r')
    b = np.load(BASE / 'pool_open_scores/z0.npy', mmap_mode='r')
    n = 10240
    da, db = np.diag(a[:n, :n]).copy(), np.diag(b[:n, :n]).copy()
    # Dense near the lowest true scores, where high-retention operating points lie.
    quantiles = np.unique(np.r_[np.linspace(0, .02, 129), np.linspace(.025, 1, 65)])
    te = np.unique(np.r_[-np.inf, np.sort(da)[:257], np.quantile(da, quantiles), [r['eps_cutoff'] for r in rules if r['eps_cutoff'] is not None], np.inf])
    tz = np.unique(np.r_[-np.inf, np.sort(db)[:257], np.quantile(db, quantiles), [r['z0_cutoff'] for r in rules if r['z0_cutoff'] is not None], np.inf])
    hp, hs, hc = [np.zeros((len(te), len(tz)), dtype=np.int64) for _ in range(3)]
    labels = np.array([r['class_label'] for r in p['identities']['pool']])
    for i in range(0, n, 64):
        j = min(i + 64, n)
        aa, bb = np.asarray(a[i:j, :n]), np.asarray(b[i:j, :n])
        pos = np.zeros(aa.shape, dtype=bool)
        pos[np.arange(j-i), np.arange(i, j)] = True
        same = labels[i:j, None] == labels[None, :]
        hp += histogram(aa, bb, te, tz, pos)
        hs += histogram(aa, bb, te, tz, same & ~pos)
        hc += histogram(aa, bb, te, tz, ~same)
        if i % 2048 == 0:
            print(json.dumps(dict(rows_scanned=j, total=n)), flush=True)
    true, same, cross = [surviving(h) for h in (hp, hs, hc)]
    wrong = same + cross
    assert true[0, 0] == n and wrong[0, 0] == n * (n-1)
    existing = json.loads((BASE / 'n10240/summary.json').read_text())['verification']
    for r in rules:
        i = 0 if r['eps_cutoff'] is None else int(np.where(te == r['eps_cutoff'])[0][0])
        j = 0 if r['z0_cutoff'] is None else int(np.where(tz == r['z0_cutoff'])[0][0])
        old = next(v['counts'] for v in existing if v['rule'] == r['id'])
        assert int(true[i, j]) == old['true'] and int(wrong[i, j]) == old['wrong']
    out = BASE / 'threshold_curve_20261121'
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / 'grid_counts.npz', eps_cutoffs=te, z0_cutoffs=tz, true=true, same=same, cross=cross)
    single = {}
    for strategy, thresholds, counts_t, counts_w in [('eps', te, true[:, 0], wrong[:, 0]), ('z0', tz, true[0, :], wrong[0, :])]:
        single[strategy] = [dict(cutoff=float(t), true=int(nt), wrong=int(nw)) for t, nt, nw in zip(thresholds, counts_t, counts_w) if np.isfinite(t)]
    result = dict(created=datetime.datetime.now().astimezone().isoformat(), system='dinov2_native256',
                  role='existing 10240-record cohort threshold-development curves; not new independent test',
                  n=n, wrong_n=n*(n-1), same_n=int(same[0, 0]), cross_n=int(cross[0, 0]),
                  grid_shape=[len(te), len(tz)], grid_pairs=len(te)*len(tz),
                  selection='Pareto frontier minimizing all-wrong pair count at each true retention; visualization only, not a frozen replacement calibration rule',
                  limitations=['finite quantile grid, not exhaustive every-score frontier', 'shared identities; pair count is not independent sample size', 'no unseen-data guarantee', 'closed-set only; open-set curve not scanned here'],
                  frontiers={k:frontier(true, wrong, same, cross, te, tz, k) for k in ('eps', 'z0', 'and')},
                  single_threshold_sweeps=single,
                  original_rules=[dict(rule=r, counts=next(v['counts'] for v in existing if v['rule']==r['id'])) for r in rules],
                  source_frozen_sha256=frozen_hash, original_nine_rule_counts_verified=True, self_test_passed=True,
                  source_score_sha256=json.loads((BASE/'pool_open_scores/complete.json').read_text())['score_sha256'])
    assert hashlib.sha256(frozen_path.read_bytes()).hexdigest() == frozen_hash
    target = out / 'curve_data.json'
    target.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(dict(complete=True, data_bytes=target.stat().st_size, sha256=hashlib.sha256(target.read_bytes()).hexdigest(), grid=result['grid_shape'], frontier_points={k:len(v) for k,v in result['frontiers'].items()})), flush=True)


if __name__ == '__main__':
    main()
