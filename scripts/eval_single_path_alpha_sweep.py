"""Replay analytic noise thresholds against the saved frozen AND reference."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import norm

from eval_single_vs_dual_comparison import (
    CONDITIONS, Q, SYSTEMS, THRESHOLDS, WRONG, discover, matrix, metrics, read,
)


ALPHAS = (1e-5, 1e-6, 1e-7, 1e-8)
TESTS = ("clean", "crop90", "blur4", "noise02", "brightness3", "jpeg10")
FIELDS = ("tp", "tpr", "fa", "pairwise_far", "unique_hits", "unique_hit_rate",
          "pool_fpir_count", "pool_fpir")
DEFAULT_OUT = Path("results/single_vs_dual_eval")


EXTENDED_ALPHAS = (*ALPHAS, *(10.0**-k for k in range(9, 16)), 2.0**-64, 1e-25, 2.0**-128)


def alpha_label(alpha):
    if alpha in (2.0**-64, 2.0**-128):
        return f"2^{round(math.log2(alpha))}"
    return f"10^{round(math.log10(alpha))}"


def sweep(root, tests, alphas):
    for params, truth, sources in discover(root):
        cuts = [float((norm.ppf(1.0 - alpha) if alpha in ALPHAS else norm.isf(alpha))
                      / math.sqrt(params["D"])) for alpha in alphas]
        assert cuts[0] == params["tau_noise_1e5"]
        assert all(a < b for a, b in zip(cuts, cuts[1:]))
        queries = np.arange(Q)
        for condition in tests:
            folder, expected_and = sources[condition]
            scores = matrix(folder, "eps")
            assert np.isfinite(scores).all()
            previous = Q, WRONG, Q
            for alpha, cut in zip(alphas, cuts):
                passed = scores >= cut
                tp = passed[queries, truth]
                result = metrics(tp, passed.sum(axis=1) - tp)
                current = tuple(result[k] for k in ("tp", "fa", "pool_fpir_count"))
                assert all(a <= b for a, b in zip(current, previous))
                previous = current
                yield dict(params, condition=condition, alpha=alpha, tau_noise=cut,
                           expected_and=expected_and, **{k: result[k] for k in FIELDS})
                del passed


def write(rows, output, reference, tests, alphas, extended):
    ref = {(r["system"], r["condition"]): r for r in read(reference)["results"]}
    by_key = {(r["system"], r["condition"], r["alpha"]): r for r in rows}
    assert len(rows) == len(by_key) == len(SYSTEMS) * len(tests) * len(alphas)
    records = []
    for system in SYSTEMS:
        for condition in tests:
            original = ref[system, condition]
            dual = original["dual"]
            for alpha in alphas:
                row = by_key[system, condition, alpha]
                assert row["D"] == original["D"] and row["shape"] == original["shape"]
                assert all(row[k] == original[k] for k in THRESHOLDS)
                assert row["expected_and"] == [dual[k] for k in ("tp", "fa", "pool_fpir_count")]
                if alpha == ALPHAS[0]:
                    assert all(row[k] == original["noise"][k] for k in FIELDS)
                records.append(dict(
                    system=system, condition=condition, D=row["D"], alpha=alpha,
                    tau_noise=row["tau_noise"], tau_eps_frozen=row["tau_eps_frozen"],
                    tau_z0_frozen=row["tau_z0_frozen"], queries=Q, natural_wrong_pairs=WRONG,
                    **{f"noise_{k}": row[k] for k in FIELDS},
                    **{f"and_{k}": dual[k] for k in FIELDS},
                ))
    output.mkdir(parents=True, exist_ok=True)
    stem = "single_path_alpha_sweep_postprocessing" if extended else "single_path_alpha_sweep"
    with (output / f"{stem}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    def cell(row):
        return " / ".join(str(row[k]) for k in ("tp", "fa", "unique_hits", "pool_fpir_count"))

    if extended:
        lines = [
            "# 五套配置后处理噪声阈值扫描", "",
            "噪声单路沿用正态近似。10⁻⁵ 到 10⁻⁸ 使用原计算式，"
            "更小的 α 使用等价的 `norm.isf(alpha) / sqrt(D)` 以避免 1−α 的浮点精度损失。"
            "冻结双路 AND 采用既有原图开发集阈值。", "",
            "每格依次为真接受数 / 错收配对数 / 有真库唯一命中数 / 无真库 FPIR 图像数。"
            "错收分母为 9,999,900，其余分母为 100。无真库在同一候选池中移除对应真记录。", "",
        ]
        for system in SYSTEMS:
            lines += ["", f"## {SYSTEMS[system]}", ""]
            for group in (alphas[:7], alphas[7:]):
                columns = ["处理条件", *(alpha_label(a) for a in group), "冻结双路 AND"]
                lines += ["| " + " | ".join(columns) + " |",
                          "| " + " | ".join(["---"] + ["---:"] * (len(columns)-1)) + " |"]
                for condition in tests:
                    noise = [cell(by_key[system, condition, a]) for a in group]
                    dual = cell(ref[system, condition]["dual"])
                    lines.append("| " + " | ".join([CONDITIONS[condition], *noise, dual]) + " |")
                lines.append("")
        (output / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return

    lines = [
        "# 五套配置原图噪声阈值扫描与冻结 AND 对照", "",
        "噪声阈值按 `norm.ppf(1 - alpha) / sqrt(D)` 计算，直接与 FP64 余弦比较。"
        "AND 列引用原图开发集冻结阈值对应的既有测试结果。两种规则都逐候选判定。", "",
        "每格依次为 **真接受 / 错收 / 有真库唯一命中 / 无真库 FPIR**。"
        "真接受、唯一命中与 FPIR 的分母为 100，错收的分母为 9,999,900。"
        "无真库由每张图的原候选池移除该图真记录得到，FPIR 统计至少一个错候选过线的图像数。", "",
        "| 配置 | D | α=10⁻⁵ | α=10⁻⁶ | α=10⁻⁷ | α=10⁻⁸ | 冻结 AND 阈值 ε / z₀ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for system in SYSTEMS:
        row = ref[system, "clean"]
        cuts = " | ".join(f"{by_key[system, 'clean', a]['tau_noise']:.12f}" for a in ALPHAS)
        lines.append(f"| {SYSTEMS[system]} | {row['D']:,} | {cuts} | "
                     f"{row['tau_eps_frozen']:.12f} / {row['tau_z0_frozen']:.12f} |")
    lines += [
        "", "## 原图实测结果", "",
        "| 配置 | 噪声 α=10⁻⁵ | 噪声 α=10⁻⁶ | 噪声 α=10⁻⁷ | 噪声 α=10⁻⁸ | 冻结双路 AND |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for system in SYSTEMS:
        noise = [cell(by_key[system, "clean", alpha]) for alpha in ALPHAS]
        dual = cell(ref[system, "clean"]["dual"])
        lines.append("| " + " | ".join([SYSTEMS[system], *noise, dual]) + " |")
    (output / "single_path_alpha_sweep.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("E:/XYR-RAE/results"))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--reference", type=Path, default=DEFAULT_OUT / "summary_all_metrics.json")
    parser.add_argument("--postprocessing", action="store_true",
                        help="Evaluate all 17 postprocessing conditions with the extended alpha grid")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--jsonl", action="store_true")
    mode.add_argument("--from-jsonl", type=Path)
    args = parser.parse_args()
    tests = tuple(c for c in CONDITIONS if c != "clean") if args.postprocessing else TESTS
    alphas = EXTENDED_ALPHAS if args.postprocessing else ALPHAS
    if args.jsonl:
        for row in sweep(args.root, tests, alphas):
            print(json.dumps(row, allow_nan=False), flush=True)
    else:
        rows = ([json.loads(line) for line in args.from_jsonl.read_text(encoding="utf-8-sig").splitlines()]
                if args.from_jsonl else list(sweep(args.root, tests, alphas)))
        write(rows, args.out, args.reference, tests, alphas, args.postprocessing)


if __name__ == "__main__":
    main()
