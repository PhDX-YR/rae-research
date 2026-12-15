"""Evaluate saved FP64 RAE scores with fixed gates. CPU only."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.stats import norm


Q, N = 100, 100_000
WRONG = Q * (N - 1)
ALPHA = 1e-5
SYSTEMS = {
    "dinov2_native256": "DINOv2 基础 256",
    "dinov2_ag256": "DINOv2 引导 256",
    "dinov2_512": "DINOv2 引导 512",
    "siglip2": "SigLIP2 256",
    "pe": "PE 256",
}
OLD = {
    "clean": "原图", "jpeg25": "JPEG25", "jpeg15": "JPEG15", "jpeg10": "JPEG10",
    "resize030": "缩放 0.30", "resize025": "缩放 0.25", "resize020": "缩放 0.20",
}
NEW = {
    "crop95": "95% 中心裁剪", "crop90": "90% 中心裁剪", "shift": "微幅平移",
    "blur2": "高斯模糊 r=2", "blur4": "高斯模糊 r=4",
    "noise01": "高斯噪声 σ=0.1", "noise02": "高斯噪声 σ=0.2",
    "brightness2": "亮度 ×2", "brightness3": "亮度 ×3",
    "contrast2": "对比度 ×2", "contrast3": "对比度 ×3",
}
CONDITIONS = OLD | NEW
THRESHOLDS = ("tau_noise_1e5", "tau_eps_frozen", "tau_z0_frozen")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def matrix(folder, key):
    array = np.load(folder / f"{key}_scores.npy", mmap_mode="r", allow_pickle=False)
    assert array.shape == (N, Q) and array.dtype == np.float64, (folder, key)
    return array.T


def discover(root):
    configs = []
    for system in SYSTEMS:
        basic = system == "dinov2_native256"
        parent = root / "dino100k_stream_20261121_v1" if basic else root / "five_suite100k_20261130_v1" / system
        post = root / "dino100k_postprocess_20261126_v1"
        extension = root / "rae_postprocessing_extension_20261211" / system
        protocol, summary, extra = (read(p) for p in (
            parent / "protocol.json", parent / "summary.json", extension / "summary.json"
        ))
        assert summary["complete"] and extra["complete"]
        frozen = protocol["thresholds"] if basic else summary["thresholds"]
        eps, z0 = frozen["eps_cutoff"], frozen["z0_cutoff"]
        assert frozen["development_wrong"] == 0
        assert (eps, z0) == tuple(extra["rules"]["and_dev0"][k] for k in ("eps", "z0"))
        truth = np.array([r["index"] for r in protocol["queries"]], dtype=np.int64)
        assert len(truth) == len(set(truth)) == Q and ((truth >= 0) & (truth < N)).all()
        assert np.array_equal(truth, [r["index"] for r in extra["queries"]])
        shape = protocol["shape"]
        dimension = math.prod(shape)
        params = dict(system=system, shape=shape, D=dimension,
                      tau_noise_1e5=float(norm.ppf(1.0 - ALPHA) / math.sqrt(dimension)),
                      tau_eps_frozen=eps, tau_z0_frozen=z0)
        previous = read(post / "summary.json") if basic else None
        assert set(extra["results"]) == {"clean", *NEW}
        assert set(previous["conditions"] if basic else summary["results"]) == (
            set(OLD) - {"clean"} if basic else set(OLD)
        )
        sources = {}
        for condition in CONDITIONS:
            if condition in NEW:
                folder = extension / condition
                expected = extra["results"][condition]["counts"]["and"]
            else:
                if basic:
                    folder = parent if condition == "clean" else post / condition
                    ref = summary if condition == "clean" else previous["conditions"][condition]
                else:
                    folder = parent / condition
                    ref = summary["results"][condition]
                expected = [ref["results"]["and"][key]
                            for key in ("true", "wrong", "any_wrong_queries")]
            for key in ("eps", "z0"):
                assert matrix(folder, key).shape == (Q, N)
            sources[condition] = (folder, expected)
        print(json.dumps(dict(**params, conditions=list(sources))), file=sys.stderr, flush=True)
        configs.append((params, truth, sources))
    return configs


def metrics(true_pass, wrong_counts):
    tp = int(true_pass.sum())
    fa = int(wrong_counts.sum())
    any_wrong = wrong_counts > 0
    collision = int((true_pass & any_wrong).sum())
    unique = int((true_pass & ~any_wrong).sum())
    miss = Q - tp
    fpir_count = int(any_wrong.sum())
    assert unique + collision + miss == Q
    assert unique + collision == tp
    assert 0 <= fa <= WRONG and 0 <= fpir_count <= min(fa, Q)
    return dict(tp=tp, tpr=tp / Q, fa=fa, pairwise_far=fa / WRONG,
                unique_hits=unique, unique_hit_rate=unique / Q,
                collisions=collision, collision_rate=collision / Q,
                misses=miss, miss_rate=miss / Q,
                pool_fpir_count=fpir_count, pool_fpir=fpir_count / Q,
                mean_fas_per_query=fa / Q)


def evaluate(params, truth, condition, folder, expected):
    eps, z0 = (matrix(folder, key) for key in ("eps", "z0"))
    assert eps.shape == z0.shape == (Q, N)
    queries = np.arange(Q)
    assert len(truth) == Q and Q * N - len(truth) == WRONG
    assert np.isfinite(eps).all() and np.isfinite(z0).all()
    noise = eps >= params["tau_noise_1e5"]
    noise_true = noise[queries, truth]
    baseline = metrics(noise_true, noise.sum(axis=1) - noise_true)
    del noise
    eps_true = eps[queries, truth] >= params["tau_eps_frozen"]
    z0_true = z0[queries, truth] >= params["tau_z0_frozen"]
    joint = eps >= params["tau_eps_frozen"]
    joint &= z0 >= params["tau_z0_frozen"]
    dual_true = joint[queries, truth]
    dual = metrics(dual_true, joint.sum(axis=1) - dual_true)
    del joint
    assert np.array_equal(dual_true, eps_true & z0_true)
    assert [dual[k] for k in ("tp", "fa", "pool_fpir_count")] == expected, (params["system"], condition)
    reasons = dict(only_eps=int((~eps_true & z0_true).sum()),
                   only_z0=int((eps_true & ~z0_true).sum()),
                   both=int((~eps_true & ~z0_true).sum()))
    assert sum(reasons.values()) == dual["misses"]
    # The ungated Top-1 is a separate closed-set reference.
    top1 = int((np.argmax(eps, axis=1) == truth).sum())
    fold = baseline["fa"] / dual["fa"] if dual["fa"] else None
    return dict(**params, condition=condition, true_pairs=Q, wrong_pairs=WRONG,
                in_pool_candidates=N, out_of_pool_candidates=N-1,
                noise=baseline, dual=dual, noise_closed_set_top1=top1,
                delta_tpr_pp=100 * (dual["tp"] - baseline["tp"]) / Q,
                fa_reduction=baseline["fa"] - dual["fa"], fa_suppression_fold=fold,
                fa_suppression_status="finite" if dual["fa"] else (
                    "zero_observed_dual_fa" if baseline["fa"] else "both_zero"
                ), dual_miss_attribution=reasons)


def validate(rows):
    keys = {(r["system"], r["condition"]) for r in rows}
    assert len(rows) == len(keys) == len(SYSTEMS) * len(CONDITIONS)
    assert keys == {(s, c) for s in SYSTEMS for c in CONDITIONS}
    for system in SYSTEMS:
        group = [r for r in rows if r["system"] == system]
        assert len({tuple(r[k] for k in THRESHOLDS) for r in group}) == 1
    for r in rows:
        assert r["true_pairs"] == Q and r["wrong_pairs"] == WRONG
        for method in ("noise", "dual"):
            m = r[method]
            assert m["unique_hits"] + m["collisions"] + m["misses"] == Q
        assert sum(r["dual_miss_attribution"].values()) == r["dual"]["misses"]


def render(rows, output):
    validate(rows)
    output.mkdir(parents=True, exist_ok=True)
    document = dict(alpha=ALPHA, noise_formula="norm.ppf(1.0 - 1e-5) / sqrt(D)",
                    score_dtype="float64", results=rows)
    (output / "summary_all_metrics.json").write_text(
        json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    flat = []
    for r in rows:
        row = {k: v for k, v in r.items() if k not in ("noise", "dual", "dual_miss_attribution")}
        row["shape"] = "x".join(map(str, row["shape"]))
        for key in ("noise", "dual", "dual_miss_attribution"):
            row.update({f"{key}_{k}": v for k, v in r[key].items()})
        flat.append(row)
    with (output / "summary_all_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)

    def pair(r, key, fmt):
        return "→".join(fmt(r[method][key]) for method in ("noise", "dual"))

    def comparison(r):
        fold = r["fa_suppression_fold"]
        fold_label = f"{fold:.2f}×" if fold is not None else (
            "—（双路 0）" if r["noise"]["fa"] else "—（均 0）"
        )
        return [
            pair(r, "tpr", lambda v: f"{v:.0%}"),
            f"{r['delta_tpr_pp']:+g}",
            pair(r, "fa", lambda v: f"{v:,}"),
            pair(r, "pairwise_far", lambda v: f"{v:.3g}"),
            f"{r['fa_reduction']:+,}", fold_label,
            *(pair(r, k, str) for k in ("unique_hits", "collisions", "misses", "pool_fpir_count")),
            pair(r, "mean_fas_per_query", lambda v: f"{v:.2f}"),
            str(r["noise_closed_set_top1"]),
        ]

    def table(headers, data):
        yield "| " + " | ".join(headers) + " |"
        yield "| " + " | ".join("---" for _ in headers) + " |"
        for row in data:
            yield "| " + " | ".join(map(str, row)) + " |"

    columns = ["TP /100（%）", "ΔTPR（百分点）", "FA", "Pairwise FAR（比例）",
               "减少 FA", "FA 压制倍数", "唯一命中 /100", "碰撞 /100", "漏检 /100",
               "无真库 FPIR /100", "单图平均 FA", "噪声闭集 Top‑1 /100"]
    lines = [
        "# RAE 噪声单路与冻结双路 AND 对照", "",
        "箭头从噪声单路指向冻结双路 AND。噪声单路采用 α=10⁻⁵ 的标准正态近似门槛，双路沿用原图开发集冻结的两个门槛。每个条件有 100 个自然真配对和 9,999,900 个自然错配。配对可共享查询图或候选身份。",
        "",
        "有真库对所有候选逐一应用门控。唯一命中是真候选通过且无错候选通过，碰撞是真候选和至少一个错候选同时通过，漏检是真候选未通过。无真库从每张图的同一候选池移除其真候选，FPIR 以出现至少一个错候选通过的查询图为分子。闭集 Top‑1 单独按全池噪声分数排序。",
        "",
        "Pairwise FAR 为错收数除以 9,999,900。压制倍数为单路 FA 除以双路 FA，双路零观测错收时以破折号表示该次样本比值无法报告为有限数。完整数值和计数见 CSV 与 JSON。",
        "", "## 表 1 原图综合对照", "",
        *table(["配置", *columns], (
            [SYSTEMS[r["system"]], *comparison(r)] for r in rows if r["condition"] == "clean"
        )),
        "", "## 表 2 全部后处理条件", "",
        *table(["配置", "条件", *columns], (
            [SYSTEMS[r["system"]], CONDITIONS[r["condition"]], *comparison(r)]
            for r in rows if r["condition"] != "clean"
        )),
        "", "## 表 3 冻结双路 AND 真配对掉点归因", "",
        *table(["配置", "条件", "通过 /100", "仅噪声路未过", "仅终态路未过", "两路均未过"], (
            [SYSTEMS[r["system"]], CONDITIONS[r["condition"]], r["dual"]["tp"],
             *(r["dual_miss_attribution"][k] for k in ("only_eps", "only_z0", "both"))]
            for r in rows
        )),
    ]
    (output / "report_tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("E:/XYR-RAE/results"))
    parser.add_argument("--out", type=Path, default=Path("results/single_vs_dual_eval"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--jsonl", action="store_true", help="Stream rows for report generation on another host")
    mode.add_argument("--from-jsonl", type=Path, help="Render reports from an already evaluated JSONL stream")
    args = parser.parse_args()
    if args.from_jsonl:
        rows = [json.loads(line) for line in args.from_jsonl.read_text(encoding="utf-8-sig").splitlines()]
    else:
        rows = []
        for params, truth, sources in discover(args.root):
            for condition, (folder, expected) in sources.items():
                row = evaluate(params, truth, condition, folder, expected)
                rows.append(row)
                if args.jsonl:
                    print(json.dumps(row, allow_nan=False), flush=True)
    validate(rows)
    if not args.jsonl:
        render(rows, args.out)


if __name__ == "__main__":
    main()
