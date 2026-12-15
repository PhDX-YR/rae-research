"""Replay the historical Base 256 pool into an isolated recovery directory."""

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

import rae_tenk_cosine_20261120 as old


root = Path(__file__).resolve().parent
old.OUT = root
old.DATA = root / "records"
old.SCRATCH = root / "scratch"
old.RECOVERY = root
os.environ["CUDA_VISIBLE_DEVICES"] = old.UUID
formal = old.read(Path("E:/XYR-RAE/results/dino100k_stream_20261121_v1/protocol.json"))
assert old.sha(root / "historical_protocol.json") == formal["development_protocol_sha256"]
assert old.sha(root / "historical_grid.npz") == formal["development_grid_sha256"]
historical = old.read(root / "historical_protocol.json")
pool = historical["identities"]["pool"]
assert len(pool) == len({row["seed"] for row in pool}) == 10240
replay = {"identities": {"pool": pool, "open": []}}
if not (root / "summary.json").exists():
    torch = old.device()
    assert torch.__version__ == "2.11.0+cu128" and np.__version__ == "2.3.5"
    expected_source = "0fc4f03fab2044bb759dd46308b1ebcf827cbb3bbb0e476c35329992f5d949f6"
    assert old.sha(old.ROOT / "rae_multiclass_b.py") == expected_source
    requirements = root / "requirements_restored.txt"
    if not requirements.exists():
        requirements.write_bytes(subprocess.check_output([sys.executable, "-m", "pip", "freeze"]))
    old.generate(replay, "pool")
    old.matrices(replay, "pool_open")
    arrays = [np.load(root / "pool_open_scores" / f"{name}.npy", mmap_mode="r", allow_pickle=False)
              for name in ("eps", "z0")]
    assert all(a.shape == (10240, 10240) and a.dtype == np.float64 for a in arrays)
    te, tz = (formal["thresholds"][key] for key in ("eps_cutoff", "z0_cutoff"))
    true = wrong = 0
    for first in range(0, len(pool), 128):
        e, z = (a[first:first+128] for a in arrays)
        hit = (e >= te) & (z >= tz)
        rows = np.arange(len(hit))
        matches = int(hit[rows, first+rows].sum())
        true += matches
        wrong += int(hit.sum()) - matches
    with np.load(root / "historical_grid.npz") as grid:
        i, j = (np.flatnonzero(grid[k] == t).item()
                for k, t in (("eps_cutoffs", te), ("z0_cutoffs", tz)))
        ref_true = int(grid["true"][i, j])
        ref_wrong = int(grid["same"][i, j] + grid["cross"][i, j])
    summary = dict(complete=True, records=len(pool), eps_cutoff=te, z0_cutoff=tz,
                   true=true, wrong=wrong, historical_true=ref_true, historical_wrong=ref_wrong,
                   frozen_counts_match=(true, wrong) == (ref_true, ref_wrong),
                   evidence="replayed historical identities; do not label arrays original")
    old.save(root / "summary.json", summary)
    old.status("complete", **summary)
    print(json.dumps(summary), flush=True)
