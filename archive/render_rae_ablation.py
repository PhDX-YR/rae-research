import json
from pathlib import Path

root=Path("outputs")
raw=[json.loads(l) for l in Path("work/rae_full_replay.jsonl").read_text(encoding="utf-8-sig").splitlines() if l]
assert len(raw)==5 and all(len(r["results"])==7 and len(r["theory"])==13 for r in raw)
names=["DINOv2 基础 256","DINOv2 引导 256","SigLIP2 256","PE 256","DINOv2 引导 512"]
conds=dict(clean="原图",jpeg25="JPEG25",jpeg15="JPEG15",jpeg10="JPEG10",resize030="缩放 0.30",resize025="缩放 0.25",resize020="缩放 0.20")
alpha_names=["10⁻²","10⁻³","10⁻⁴","10⁻⁵","10⁻⁶","10⁻⁷","10⁻⁸","10⁻¹⁰","10⁻¹²","10⁻¹⁵","2⁻⁶⁴","10⁻²⁵","2⁻¹²⁸"]
for row in raw:
    true, wrong, affected = zip(*row["results"]["clean"]["alpha_sweep"])
    assert all(all(a>=b for a,b in zip(seq,seq[1:])) for seq in (true,wrong,affected))
    for i, key in enumerate(("hybrid_1e-"+str(x) for x in range(2,9))):
        if key in row["rules"]:
            assert row["rules"][key]["eps"]==row["theory"][i]
    assert row["results"]["clean"]["and_dev0"]==[100,0,0]

def table(headers, rows):
    return "\n".join(["| "+" | ".join(headers)+" |","|"+"|".join(["---"]*len(headers))+"|"]+
                     ["| "+" | ".join(map(str,r))+" |" for r in rows])

def metric(x):
    return "缺原始开发分数" if x is None else f"{x[0]:g}% / {x[1]:,} / {x[2]:g}"

def macro(x):
    return "缺原始开发分数" if x is None else " / ".join([f"{x[0]:.2f}%",f"{x[1]:.2f}",f"{x[2]:.2f}"])

def rule(r,key):
    z=r["rules"].get(key)
    if z is None:return "缺原始开发分数"
    return " / ".join("—" if z[k]==-1 else f"{z[k]:.10f}" for k in ("eps","z0"))

def delta(x,b):
    return "—" if x is None else f"{x[0]-b[0]:+d}"

parts=["# 五套 RAE 阈值消融与敏感度复算",
"**历史归档，当前暂停。** 表 3B 的 0.1% 是终态单路消融的开发集错收预算。理论扫描、预算扫描及替换阈值均属既有对照。正式研究使用各配置原图开发集在联合零错收约束下选定并冻结的 AND 阈值。",
"复算只使用保存的 FP64 余弦分数。测试格为 **真接受率 / 错收配对数 / 有错收的图像数**。分母依次为 100 个真配对、9,999,900 个错配和 100 张查询图。后处理六条件的宏平均是三项各自按条件取算术平均，复用的查询图未视为独立新样本。",
"开发集每套 10,240 条记录，共 104,847,360 个错配。单路与固定噪声门槛的 AND 在开发集上按完整分数选择满足预算的最小 FP64 门槛。联合经验 AND 沿用正式实验的有限网格与冻结规则。所有测试只应用固定规则。理论阈值按 Student-t isf 精确计算。10⁻⁸ 是本次指定的参考档，对应开发集理论期望错收约 1.05 条。此前已经查看过同批测试上这一档的结果，因此本次报告仍属于既有测试的回放。",
"基础 256 的旧原始开发矩阵及其清单在已查位置未找到。其经验单路使用经哈希核对的原开发有限网格，联合 AND 使用原冻结结果。表 3A 原始分布统计和表 4 固定理论门槛后重新精确校准的终态阈值缺数据。表 1 和各配置测试矩阵均有完整原始分数支持。"]
parts+=["## 表 1 原图噪声单路理论阈值扫描",
table(["α","理论期望错收","τ 196,608","τ 262,144","τ 786,432",*names],
 [[alpha_names[i],f"{a*9999900:.6g}",*[f'{raw[k]["theory"][i]:.10f}' for k in [0,3,4]],
 *[metric(r["results"]["clean"]["alpha_sweep"][i]) for r in raw]] for i,a in enumerate(raw[0]["alphas"])]),
"理论期望列独立于各配置的实测格。期望与单批计数允许有差异，尤其在期望不足一条时。"]
parts+=["## 表 2 噪声单路全条件对照",
table(["配置","条件","理论 10⁻⁸","开发零错收"],[[n,conds[c],metric(r["results"][c]["eps_theory_1e-8"]),metric(r["results"][c]["eps_dev0"])] for n,r in zip(names,raw) for c in conds]),
table(["配置","理论 ε 阈值","经验 ε 阈值","经验开发真接受 / 10,240"],[[n,f'{r["theory"][6]:.10f}',f'{r["rules"]["eps_dev0"]["eps"]:.10f}',r["rules"]["eps_dev0"]["dev_true"]] for n,r in zip(names,raw)])]
parts+=["## 表 3A 开发集终态错配余弦分布",
table(["配置","均值","总体标准差","99% 分位","最大值","球面标准差"],[[n,*([f'{r["stats"][k]:.8f}' for k in ("mean","std","q99","max")] if r["stats"] else ["缺原始开发分数"]*4),f'{r["d"]**-.5:.8f}'] for n,r in zip(names,raw)]),
"统计排除真配对，分位数使用 NumPy 线性插值。球面标准差用于量级对照。均值和尾部统计描述的是错配分数分布。",
"## 表 3B 终态单路三个开发错收预算",
table(["配置","预算","终态阈值","开发真接受","开发错收","原图","JPEG10","缩放 0.20"],[
[n,b,f'{r["rules"][k]["z0"]:.10f}',r["rules"][k]["dev_true"],r["rules"][k]["dev_wrong"],*[metric(r["results"][c].get(k)) for c in ("clean","jpeg10","resize020")]]
for n,r in zip(names,raw) for b in (0,10,104847) if (k:=f"z_dev{b}") in r["rules"]])]
parts+=["## 表 4A 双路全条件对照",
"Δ 相对同一行开发零错收噪声单路的真接受率，单位为百分点。冻结参数按 ε / z₀ 给出。表 4B 含理论 10⁻⁵ 的各项摘要。",
table(["配置","噪声单路","理论 10⁻⁴ AND","经验联合 AND"],[[n,*[rule(r,k) for k in ("eps_dev0","hybrid_1e-4","and_dev0")]] for n,r in zip(names,raw)]),
table(["配置","条件","噪声单路","理论 10⁻⁴ AND","Δ","经验联合 AND","Δ"],[
[n,conds[c],metric(b),metric(x),delta(x,b),metric(y),delta(y,b)]
for n,r in zip(names,raw) for c in conds for m in [r["results"][c]]
for b,x,y in [(m["eps_dev0"],m.get("hybrid_1e-4"),m["and_dev0"])]]),
"## 表 4B 固定理论噪声阈值的 AND 扫描",
table(["配置","α","冻结 ε / z₀","开发真接受","原图","JPEG15","JPEG10","缩放 0.25","缩放 0.20","六后处理宏平均"],[
[n,alpha_names[i],rule(r,k),r["rules"].get(k,{}).get("dev_true","—"),
 *[metric(r["results"][c].get(k)) for c in ("clean","jpeg15","jpeg10","resize025","resize020")],
 macro(r["postprocess_macro"].get(k))]
 for n,r in zip(names,raw) for i in range(7) for k in [f"hybrid_1e-{i+2}"]])]
(root/"rae_threshold_ablation.json").write_text(json.dumps(raw,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
(root/"RAE阈值消融复算表.md").write_text("\n\n".join(parts)+"\n",encoding="utf-8")
for n,r in zip(names,raw):
 print(n,'stats',r['stats'])
 for k in ['eps_dev0','eps_theory_1e-8','and_dev0',*(f'hybrid_1e-{i}' for i in range(2,9))]:
  if k in r['rules']: print(k,r['rules'][k],r['results']['jpeg10'][k],r['postprocess_macro'][k])
 print('z_clean',[r['results']['clean'].get(k) for k in ('z_dev0','z_dev10','z_dev104847')])
