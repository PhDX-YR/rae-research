# RAE 图像与生成记录的关联判定

研究问题是给定一张图和一条候选生成记录，初始噪声 ε 与采样终态 z₀ 各自和图像重编码 E(x) 有多相似？在十万候选中，同时要求两项余弦过线，能减少多少误收，又会漏掉多少真配对？

## 阅读顺序

1. [主实验表](results/single_vs_dual_eval/report_tables.md) 和 [90 行明细 CSV](results/single_vs_dual_eval/summary_all_metrics.csv) 给出验证、有真库溯源、无真库拒识和漏检归因。每行都有潜空间维度和三项实际阈值。[JSON](results/single_vs_dual_eval/summary_all_metrics.json) 保留分层字段。
2. [冻结组件对照](results/z0_only_ablation.md) 收录五套配置原图与六项后处理的单路和 AND 结果。单独启用一条冻结门槛可观察另一条门槛过滤了哪些错配。
3. [原图敏感度](results/single_vs_dual_eval/single_path_alpha_sweep.md) 与 [后处理敏感度](results/single_vs_dual_eval/single_path_alpha_sweep_postprocessing.md) 用于考察噪声单路的工作点。柱状图选取其中部分档位。
4. [历史消融表 3B](archive/RAE阈值消融复算表.md) 的终态单路另行校准。历史预算、理论公式与联合搜索对照单独保存在 archive，不能用来描述正式 AND 的定阈值过程。

## 实验口径

五套配置为 DINOv2 基础 256、引导 256、引导 512、SigLIP2 256 和 PE 256。每套在 10,240 条原图开发记录上搜索二维阈值网格，在 104,847,360 个有序错配中联合过线数为零的可行点里最大化真接受数。原图和 17 种后处理沿用同一对冻结门槛。正式噪声基线用 norm.ppf(1−10⁻⁵)/√D。

各配置每条件有 100 张查询图，每张对应 100,000 个候选。配对错收率分母为 9,999,900，无真库 FPIR 分母为 100。唯一命中要求真候选通过且无错候选通过。闭集 Top-1 仅看排序。条件间重复使用查询图，不能把汇总次数当作独立图像数。观测零错收仍有抽样不确定性。

## 本地复核

在仓库根目录运行以下命令可从已保存的逐条件记录重建主报告，无需 GPU。

~~~sh
python -m pip install -r requirements.txt
python scripts/eval_single_vs_dual_comparison.py --from-jsonl results/single_vs_dual_eval.jsonl --out replay
~~~

从原始 FP64 分数重新统计需要另备实验目录，使用 --root 指向该目录并去掉 --from-jsonl。具体结构见 [discover 和 matrix](scripts/eval_single_vs_dual_comparison.py)。分数按候选 × 查询保存，转置后用 queries[i].index 取真列。汇总记录无法还原逐对分数。

## 代码索引

- pipeline/rae_tenk_cosine_20261120.py、tenk_calibration_rules.py、tenk_and_curve_scan_20261121.py 记录早期开发和校准。基础 256 的十万实验见 rae_dino_100k_stream、rae_dino100k_dual 和 rae_dino100k_postprocess。recover_rae_base256_dev 记录开发分数重建。
- pipeline/five_native_loader_20261130.py 与 five_suite_100k_20261130.py 包含其余四套的生成、校准与评分。rae_new_postprocessing.py 增加 11 项变换。
- scripts/ 下的 CPU 评估脚本用于检查主指标和噪声敏感度。pipeline 与 archive 保留历史 Windows 目录布局和外部依赖，设备 UUID 已替换为占位符，历史脚本哈希可能变化。请先对照原运行环境再执行。仓库未打包第三方模型源码、权重、图像、原始分数矩阵和运行缓存。requirements.txt 仅覆盖主报告复核。
