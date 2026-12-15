"""Diagnose frozen noise-only and AND rules on saved test score matrices."""

import json
from pathlib import Path
import sys

import numpy as np

from rae_threshold_ablation import CONDITIONS, SYSTEMS, read, scores, sha, tally


def diagnose(root, replay):
    for record in replay:
        name = record["system"]
        assert name in SYSTEMS
        basic = name == SYSTEMS[0]
        system = root / "dino100k_stream_20261121_v1" if basic else (
            root / "five_suite100k_20261130_v1" / name
        )
        protocol = read(system / "protocol.json")
        summary = read(system / "summary.json")
        assert summary["complete"]
        assert sha(system / "protocol.json") == summary["protocol_sha256"]
        official = protocol["thresholds"] if basic else summary["thresholds"]
        indices = np.array([query["index"] for query in protocol["queries"]])
        assert len(indices) == len(set(indices)) == 100
        columns = np.arange(len(indices))
        post = root / "dino100k_postprocess_20261126_v1"
        post_summary = read(post / "summary.json") if basic else None
        single = record["rules"]["eps_dev0"]["eps"]
        eps = official["eps_cutoff"]
        z0 = official["z0_cutoff"]
        assert (eps, z0) == (record["rules"]["and_dev0"]["eps"], record["rules"]["and_dev0"]["z0"])
        assert eps <= single
        rows = {}
        for condition in CONDITIONS:
            if basic:
                folder = system if condition == "clean" else post / condition
                ref = summary if condition == "clean" else post_summary["conditions"][condition]
            else:
                folder = system / condition
                ref = summary["results"][condition]
            x, y = (
                scores(folder / f"{key}_scores.npy", ref["score_sha256"][key], (100000, 100))
                for key in ("eps", "z0")
            )
            baseline = x >= single
            noise = x >= eps
            terminal = y >= z0
            joint = noise & terminal
            entering = noise & ~baseline
            added = entering & terminal
            lost = baseline & ~terminal
            masks = {
                "single": baseline,
                "and": joint,
                "added": added,
                "lost": lost,
                "relaxed_noise": noise,
                "entering": entering,
                "entering_filtered": entering & ~terminal,
                "only_eps_failed": ~noise & terminal,
                "only_z0_failed": noise & ~terminal,
                "both_failed": ~noise & ~terminal,
            }
            counts = {key: tally(mask, indices) for key, mask in masks.items()}
            expected = record["results"][condition]
            assert counts["single"] == expected["eps_dev0"]
            assert counts["and"] == expected["and_dev0"]
            for i in (0, 1):
                assert counts["and"][i] == counts["single"][i] + counts["added"][i] - counts["lost"][i]
                assert counts["entering"][i] == counts["added"][i] + counts["entering_filtered"][i]
            rows[condition] = {
                "counts": counts,
                "query_scores": np.column_stack((x[indices, columns], y[indices, columns])).tolist(),
                "query_indices_by_outcome": {
                    key: indices[mask[indices, columns]].tolist() for key, mask in masks.items()
                },
            }
        yield {"system": name, "thresholds": [single, eps, z0], "query_indices": indices.tolist(),
               "conditions": rows}


if __name__ == "__main__":
    for result in diagnose(Path(sys.argv[1]), read(Path(sys.argv[2]))):
        print(json.dumps(result, allow_nan=False, separators=(",", ":")), flush=True)
