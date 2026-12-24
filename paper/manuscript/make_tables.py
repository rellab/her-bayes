"""tables/*.tex, numbers.tex, figs/*.pdf を ../../reproduce/results の JSON から作る。数値は手で直さない。
実行 (この場所で): ~/venvs/vb-plot/bin/python make_tables.py"""
import json, os
from collections import defaultdict
import numpy as np
R = "../../reproduce/results/"; PN = ["main", "sh1", "sh4", "sc2"]; TBF = r"\textcolor{red}{[TBF]}"
LAB = {"ml": "ML", "map": "MAP", "pb": "Bootstrap", "i": "VB-N", "iii": "VB-C", "nuts": "MCMC"}; MS = list(LAB)
def rd(n): p = R + n + ".jsonl"; return [json.loads(l) for l in open(p)] if os.path.exists(p) else []
NUM = {}
def num(k, v): NUM[k] = str(v)
def tab(n, rows): open(f"tables/{n}.tex", "w").write("\n".join(" & ".join(r) + r" \\" if isinstance(r, (list, tuple)) else r for r in rows) + "\n")
def f(x, d=3): s = f"{x:.{d}f}"; return s.replace("-", "$-$")

# 故障時刻: 記録 = (単位, 条件, 手法 -> 結果)
key = lambda d: (d.get("sys", d.get("sc")), d.get("frac", d.get("j")))
def timed(new, old):
    O = {key(d): d for d in rd(old)}; out = {p: [] for p in PN}
    for d in rd(new):
        o = O[key(d)]
        for p in PN:
            for a, z in d["fix"][p].items(): out[p].append((key(d), a, {**o["ml"][a], **{m: o["fix"][p][a][m] for m in ("map", "i", "iii")}, "nuts": z}, d["K"]))
    return out
def grouped(k, n):
    B, N = {key(d): d for d in rd("her_group_base_" + k)}, {key(d): d for d in rd("her_group_nuts_" + k)}
    if len(N) < n or len(B) < n: return None
    out = {p: [] for p in PN}
    for q in B:
        for a, z in B[q]["fix"].items():
            for p in PN:
                if f"i.{p}" in z: out[p].append((q, a, {**{m: z[m] for m in ("ml", "pb") if m in z}, **{m: z[f"{m}.{p}"] for m in ("map", "i", "iii") if f"{m}.{p}" in z}, "nuts": N[q]["fix"][a][f"nuts.{p}"]}, B[q]["K"]))
    return out
T, G = timed("her_nuts_fix", "her_robust_real"), grouped("real", 48); TS, GS = timed("her_nuts_synth", "her_robust_synth"), grouped("synth", 600)
def wl(F, m):
    d = defaultdict(list)
    for q, a, r, _ in F: d[q[0]].append(r["nuts"]["all"]["ls"] - r[m]["all"]["ls"])
    return np.array([np.mean(d[k]) for k in sorted(d)]), sorted(d)
W = lambda v: f"{(v > 0).sum()}--{(v < 0).sum()}"
cov = lambda F, m: np.mean([r[m]["all"]["cov"] for _, _, r, _ in F]); med = lambda F, m, k: np.median([r[m]["all"][k] for _, _, r, _ in F])
wid = lambda F, m: np.median([r[m]["all"]["hi"] - r[m]["all"]["lo"] for _, _, r, _ in F])

# 表: 実データ (主の事前分布)
rows = []
for D, nm in ((T, "Fault time"), (G, "Grouped")):
    rows.append(r"\multicolumn{6}{l}{\textit{%s data}} \\" % nm)
    for m in MS: rows.append([LAB[m], f(med(D["main"], m, "ls"), 3), f(cov(D["main"], m)), f"{wid(D['main'], m):.0f}", f"{med(D['main'], m, 'iscore'):.1f}", "--" if m == "nuts" else W(wl(D["main"], m)[0])])
    if D is T: rows.append(r"\midrule")
tab("real", rows)
# 表: 事前分布の感度
rows = []
PT = {"main": r"$\mathrm{Gamma}(2,\,2t_c/\alpha_k)$", "sh1": r"$\mathrm{Gamma}(1,\,t_c/\alpha_k)$", "sh4": r"$\mathrm{Gamma}(4,\,4t_c/\alpha_k)$", "sc2": r"$\mathrm{Gamma}(2,\,4t_c/\alpha_k)$"}
for D, nm in ((T, "Fault time"), (G, "Grouped")):
    rows.append(r"\multicolumn{6}{l}{\textit{%s data}} \\" % nm)
    for p in PN: rows.append([PT[p]] + [W(wl(D[p], m)[0]) for m in ("map", "pb", "i", "iii")] + [f(cov(D[p], "nuts"))])
    if D is T: rows.append(r"\midrule")
tab("prior", rows)
# 表: 合成データ
rows = []; NS = {"S1": 0, "S2": 0, "S3": 0}
for D, nm in ((TS, "Fault time"), (GS, "Grouped")):
    rows.append(r"\multicolumn{10}{l}{\textit{%s data}} \\" % nm)
    for m in MS:
        c = [LAB[m]]
        for s in NS:
            if D is None: c += [TBF] * 3; continue
            F = [x for x in D["main"] if x[0][0] == s]; c += [f(np.mean([x[2][m]["all"]["ls"] for x in F]), 2), f(cov(F, m)), f(np.mean([x[2][m]["resid"]["cov"] for x in F]))]
        rows.append(c)
    if D is TS: rows.append(r"\midrule")
tab("synth", rows)
rows = []
for D, nm in ((TS, "Fault time"), (GS, "Grouped")):
    rows.append(r"\multicolumn{7}{l}{\textit{%s data}} \\" % nm)
    for m in ("map", "pb", "i", "iii"):
        c = [LAB[m]]
        for s in NS:
            if D is None: c += [TBF] * 2; continue
            v = np.array([x[2]["nuts"]["all"]["ls"] - x[2][m]["all"]["ls"] for x in D["main"] if x[0][0] == s]); c += [W(v), f"{v.mean():+.3f} ({v.std(ddof=1) / len(v) ** .5:.3f})".replace("-", "$-$")]
        rows.append(c)
    if D is TS: rows.append(r"\midrule")
tab("synthpair", rows)
# 表: 残存の分位点と裾
rows = []
for D, S, nm in ((T, TS, "Fault time"), (G, GS, "Grouped")):
    rows.append(r"\multicolumn{6}{l}{\textit{%s data}} \\" % nm)
    for m in ("i", "iii", "nuts"):
        q = np.array([[(r[m]["resid"]["q"][j] + 1) / (r["nuts"]["resid"]["q"][j] + 1) for j in (1, 2, 3)] for _, _, r, _ in D["main"]]); t = lambda F: str(sum(r[m]["over"][1] >= .05 for _, _, r, _ in F))
        rows.append([LAB[m]] + [f(v) for v in np.median(q, 0)] + [t(D["main"]), TBF if S is None else t(S["main"])])
    if D is T: rows.append(r"\midrule")
tab("tail", rows)
num("tailT", sum(r["nuts"]["over"][1] >= .05 for _, _, r, _ in T["main"])); num("tailTVN", sum(r["i"]["over"][1] >= .05 for _, _, r, _ in T["main"])); num("tailTVC", sum(r["iii"]["over"][1] >= .05 for _, _, r, _ in T["main"]))
# 表: 時間と 3・4 成分
O = {(d["sys"], d["frac"], str(d["al"])): d for d in rd("her_robust_timeR")}; rows = []; X = {"[1, 2, 4]": [], "[1, 2, 4, 8]": []}
for d in rd("her_nuts_many"):
    for a, z in d["fix"]["main"].items(): X[a].append((key(d), a, {**{m: O[(*key(d), a)][m] for m in ("i", "iii")}, "nuts": z}, d["K"]))
tm = lambda F, m: "%.2f / %.1f" % (np.median([r[m]["time"] for _, _, r, _ in F]), max(r[m]["time"] for _, _, r, _ in F))
S2 = [z["time"] for d in rd("her_std_nuts") for z in d["res"].values()]
rows.append([r"$(1,2),(1,4)$, fault time", "--", "--", "%.2f / %.1f" % (np.median(S2), max(S2)), "--", "--"])
for a, F in X.items(): rows.append([f"$({a[1:-1].replace(' ', '')})$, fault time", tm(F, "i"), tm(F, "iii"), tm(F, "nuts"), W(wl(F, "i")[0]), W(wl(F, "iii")[0])])
B, N = {key(d): d for d in rd("her_group_base_many")}, {key(d): d for d in rd("her_group_nuts_many")}; okM = len(B) == len(N) == 48
for a in ("[1, 4]", "[1, 2, 4, 8]"):
    if okM: F = [(q, a, {"i": B[q]["fix"][a]["i.main"], "iii": B[q]["fix"][a]["iii.main"], "nuts": N[q]["fix"][a]["nuts.main"]}, 0) for q in B]; c = [tm(F, m) for m in ("i", "iii", "nuts")] + ([W(wl(F, m)[0]) for m in ("i", "iii")] if len(a) > 6 else ["--"] * 2)
    else: c = [TBF] * 5
    rows.append([f"$({a[1:-1].replace(' ', '')})$, grouped"] + c)
tab("time", rows)
# 表: 形状の選択 (故障時刻、K < 84)
Q = {key(d): d for d in rd("her_std_quad")}; O = {key(d): d for d in rd("her_robust_real")}; C = [k for k in Q if Q[k]["K"] < 84]; top = lambda o: len(json.loads(max(o, key=o.get))); two = lambda o: {a: v for a, v in o.items() if len(json.loads(a)) <= 2}; rows = []
for p in PN: rows.append([PT[p], str(sum(top({a: z["logz"] for a, z in Q[k]["res"][p].items()}) == 1 for k in C))] + [str(sum(top(two(O[k]["sel"][p]["crit"][m])) == 1 for k in C)) for m in ("i", "iii")])
tab("select", rows); num("nsel", len(C))
# 表: 追加の合成データ S4-S6
O = {key(d): d for d in rd("her_robust_timeS")}; rows = []
for s in ("S4", "S5", "S6"):
    F = [(q, a, {**{m: O[q][m] for m in ("i", "iii")}, "nuts": z}, 0) for d in rd("her_nuts_new") for q in [key(d)] if q[0] == s for a, z in d["fix"]["main"].items()]; assert len(F) == 100
    for m in ("i", "iii", "nuts"): v = np.array([x[2]["nuts"]["all"]["ls"] - x[2][m]["all"]["ls"] for x in F]); rows.append([s if m == "i" else "", LAB[m], f(np.mean([x[2][m]["all"]["ls"] for x in F]), 2), f(cov(F, m)), f(np.mean([x[2][m]["resid"]["cov"] for x in F])), "--" if m == "nuts" else W(v)])
    if s != "S6": rows.append(r"\midrule")
tab("new", rows)
# 収束
def conv(L): return len(L), sum(not (z["rhat"] <= 1.01 and z["ess"] >= 400) for z in L), sum(z["div"] > 0 for z in L)
A = [z for n in ("fix", "synth", "many", "new") for d in rd("her_nuts_" + n) for p in d["fix"].values() for z in p.values()]; a = conv(A); num("runsT", f"{a[0]:,}"); num("ncT", a[1]); num("divT", f"{a[2]:,}")
A = [z for n in ("real", "synth", "many") for d in rd("her_group_nuts_" + n) for s in d["fix"].values() for z in s.values() if isinstance(z, dict)]; a = conv(A); fin = GS is not None and okM
num("runsG", f"{a[0]:,}" if fin else TBF); num("ncG", a[1] if fin else TBF); num("divG", a[2] if fin else TBF)
for s, D in (("T", T), ("G", G)):
    for m in MS: num("cov" + {"ml": "ML", "map": "MAP", "pb": "PB", "i": "VN", "iii": "VC", "nuts": "MC"}[m] + s, f(cov(D["main"], m)))
open("numbers.tex", "w").write("".join(r"\newcommand{\%s}{%s}" % kv + "\n" for kv in NUM.items()))
# 図
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "font.family": "serif", "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(6.4, 3.8), sharey=True)
for x, D, nm in zip(ax, (T, G), ("(a) Fault time data", "(b) Grouped data")):
    for m, mk, c in (("map", "o", "#1b6ca8"), ("pb", "s", "#d1701f"), ("i", "^", "#4c4c4c"), ("iii", "x", "#8a5fb0")): v, n = wl(D["main"], m); x.plot(v, range(len(n)), mk, ms=4, mfc="none", color=c, label=LAB[m])
    x.axvline(0, lw=.7, color="k"); x.set_xscale("symlog", linthresh=1); x.set_xlim(-20, 500); x.set_title(nm, fontsize=8); x.set_yticks(range(len(n)), [k.upper() for k in n]); x.set_xlabel("Difference in mean log score (MCMC $-$ method)"); x.grid(axis="y", lw=.3)
fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, fontsize=8, loc="upper center", ncol=4); fig.tight_layout(rect=(0, 0, 1, .94)); fig.savefig("figs/diff.pdf"); plt.close(fig)
fig, ax = plt.subplots(1, 2, figsize=(6.4, 3.0), sharex=True, sharey=True)
for x, D, nm in zip(ax, (T, G), ("(a) Fault time data", "(b) Grouped data")):
    for m, mk, c in (("i", "^", "#4c4c4c"), ("iii", "x", "#8a5fb0")): x.plot([r["nuts"]["resid"]["q"][3] + 1 for _, _, r, _ in D["main"]], [r[m]["resid"]["q"][3] + 1 for _, _, r, _ in D["main"]], mk, ms=3.5, mfc="none", color=c, label=LAB[m])
    x.set_xscale("log"); x.set_yscale("log"); l = [1, 1e5]; x.plot(l, l, "k-", lw=.6); x.set_title(nm, fontsize=8); x.set_xlabel("95% point of residual faults + 1 (MCMC)")
ax[0].set_ylabel("95% point of residual faults + 1 (VB)"); ax[0].legend(frameon=False, fontsize=7); fig.tight_layout(); fig.savefig("figs/tail.pdf")
