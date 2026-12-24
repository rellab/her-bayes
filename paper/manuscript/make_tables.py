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
V2 = rd("her_review2_T"); tv = lambda m: "%.2f / %.1f" % (np.median([d[m] for d in V2]), max(d[m] for d in V2)) if len(V2) == 96 else "--"
rows.append([r"$(1,2),(1,4)$, fault time", tv("i"), tv("iii"), "%.2f / %.1f" % (np.median(S2), max(S2)), "--", "--"])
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
# ---- 査読コメントで加えた集計 (EXPERIMENT_PLAN_her_review.md)
for s, D in (("T", T), ("G", G)): num("mldiv" + s, sum(r["ml"]["omega"] > 10 * K for _, _, r, K in D["main"]))
# 表: 合成データの区間の幅と区間スコア
rows = []
for D, nm in ((TS, "Fault time"), (GS, "Grouped")):
    rows.append(r"\multicolumn{7}{l}{\textit{%s data}} \\" % nm)
    for m in MS:
        c = [LAB[m]]
        for s in NS: F = [x for x in D["main"] if x[0][0] == s]; c += [f"{wid(F, m):.1f}", f"{np.mean([x[2][m]['all']['iscore'] for x in F]):.1f}"]
        rows.append(c)
    if D is TS: rows.append(r"\midrule")
tab("synthwidth", rows)
# 表: 周辺尤度と下限の差 (cubature が収束しなかった 6 組は her_review2 Q の 1 次元求積の値。3 回目の査読コメントで変更)
O = O_ = {key(d): d for d in rd("her_robust_real")}; rows = []; tot = neg = bad = 0; QD = {(d["key"][0], d["key"][1], d["key"][2], str(d["key"][3])): d["logz"] for d in rd("her_review2_Q")}
for p in PN:
    g = defaultdict(list)
    for k in C:
        for a, z in Q[k]["res"][p].items():
            lz = z["logz"]
            if not z["ok"]: bad += 1; lz = QD[k[0], k[1], p, a]
            m = len(json.loads(a))
            for v in (("i",) if m == 1 else ("i", "iii")): x = lz - O[k]["sel"][p]["crit"][v][a]; g[m, v].append(x); tot += 1; neg += x < -1e-3
    rows.append([PT[p]] + ["%.2f (%.2f--%.2f)" % (np.median(g[q]), min(g[q]), max(g[q])) for q in ((1, "i"), (2, "i"), (2, "iii"))])
tab("gap", rows); num("gapTot", f"{tot:,}"); num("gapNeg", neg); num("gapBad", bad)
# 収束しなかった形状が 1 成分の選択数に響くか: 除いても同じかを確かめる
for p in PN:
    x = [top({a: z["logz"] for a, z in Q[k]["res"][p].items()}) for k in C]; y = [top({a: z["logz"] for a, z in Q[k]["res"][p].items() if z["ok"]}) for k in C]; assert x == y, p
# 表: 発散のない回だけの Table 6
rows = []
for D, S, nm in ((T, TS, "Fault time"), (G, GS, "Grouped")):
    D, S = ([x for x in F["main"] if x[2]["nuts"]["div"] == 0] for F in (D, S)); rows.append(r"\multicolumn{6}{l}{\textit{%s data (%d real cases and %d synthetic data sets)}} \\" % (nm, len(D), len(S)))
    for m in ("i", "iii", "nuts"):
        q = np.array([[(r[m]["resid"]["q"][j] + 1) / (r["nuts"]["resid"]["q"][j] + 1) for j in (1, 2, 3)] for _, _, r, _ in D]); t = lambda F: str(sum(r[m]["over"][1] >= .05 for _, _, r, _ in F))
        rows.append([LAB[m]] + [f(v) for v in np.median(q, 0)] + [t(D), t(S)])
    if nm == "Fault time": rows.append(r"\midrule")
tab("taildiv", rows)
# 計算の確認 A, B, C
A_, B_, C_ = rd("her_review_A"), rd("her_review_B"), rd("her_review_C")
if A_:
    base = {("T", *q, a): r for q, a, r, _ in T["main"]} | {("G", *q, a): r for q, a, r, _ in G["main"]}; kk = lambda d: tuple(d["key"])
    x = np.array([(d["resid"]["q"][3] + 1) / (base[kk(d)]["nuts"]["resid"]["q"][3] + 1) for d in A_]); num("reN", len(A_)); assert not any(d["div"] for d in A_); num("reIn", int(((x >= .9) & (x <= 1.1)).sum())); num("reMin", f"{x.min():.2f}"); num("reMax", f"{x.max():.2f}"); assert all(d["rhat"] <= 1.01 and d["ess"] >= 400 for d in A_)
    new = {kk(d): d for d in A_}
    print("A 差し替え後の比の中央値", {F: {m: np.round([np.median([(r[m]["resid"]["q"][j] + 1) / (new.get(k, r["nuts"])["resid"]["q"][j] + 1) for k, r in base.items() if k[0] == F]), ][0], 3) for m in ("i", "iii") for j in (3,)} for F in "TG"}, "裾", {F: sum(new.get(k, r["nuts"])["over"][1] >= .05 for k, r in base.items() if k[0] == F) for F in "TG"})
if B_:
    at = np.array([d["at"][2] for d in B_ if d["ok"]]); be = np.array([d["below"][2] for d in B_ if d["ok"]]); num("cbN", len(B_)); num("cbOk", len(at)); num("cbMin", f"{at.min():.3f}"); num("cbMax", f"{at.max():.3f}"); num("cbIn", int(((be < .96) & (at > .94)).sum()))
if C_:
    c = [d for d in C_ if d["key"][0] != "sel"]; e = [d for d in C_ if d["key"][0] == "sel"]
    for m, t in (("i", "VN"), ("iii", "VC")):
        x = np.array([d[m + "_new"]["q"][1] / max(d[m + "_old"]["q"][1], 1) - 1 for d in c]); y = np.array([d[m + "_new"]["bound"] - d[m + "_old"]["bound"] for d in c]); num("cut" + t, f"{100 * abs(x).max():.1f}"); num("cutb" + t, f"{abs(y).max():.4f}"); print("C", m, len(c), "95% 点の相対変化の最大", abs(x).max(), "1% 超", (abs(x) > .01).sum(), "下限の変化の最大", abs(y).max(), "0.01 超", (abs(y) > .01).sum(), "Rmax 最大", max(d[m + "_new"]["Rmax"] for d in c))
    if e: num("cutsel", sum(len(json.loads(max(d["bound"], key=d["bound"].get))) == 1 for d in e)); print("C 選択", len(e), NUM["cutsel"], "下限の変化の最大", max(abs(v - O[d["key"][1], d["key"][2]]["sel"]["main"]["crit"]["i"][a]) for d in e for a, v in d["bound"].items()))
    print("tails VC", max(max(d["iii_old"]["tails"]) for d in c))
# ---- 2 回目の査読コメントの確認 (EXPERIMENT_PLAN_her_review2.md)
P2, L2, Q2, I2 = (rd("her_review2_" + k) for k in "PLQI")
base = {("T", *q, a): r["nuts"] for q, a, r, _ in T["main"]} | {("G", *q, a): r["nuts"] for q, a, r, _ in G["main"]}
rows = []
for F, nm in (("T", "Fault time"), ("G", "Grouped")):
    rows.append(r"\multicolumn{7}{l}{\textit{%s data}} \\" % nm); X = [d for d in P2 if d["key"][0] == F]; assert len(X) == 96
    for m in ("i", "iii"):
        for h, l in (("par", "Parameters"), ("lat", "Latent variables")):
            g = defaultdict(list)
            for d in X: g[d["key"][1]].append(base[tuple(d["key"])]["all"]["ls"] - d[f"{m}_{h}"]["ls"])
            z = [d[f"{m}_{h}"] for d in X]; rt = np.median([(d[m + "_par"]["R95par" if h == "par" else "R95"] + 1) / (base[tuple(d["key"])]["resid"]["q"][3] + 1) for d in X])
            rows.append([LAB[m] if h == "par" else "", l, f(np.median([v["ls"] for v in z])), f(np.mean([v["cov"] for v in z])), f"{np.median([v['hi'] - v['lo'] for v in z]):.1f}", W(np.array([np.mean(v) for v in g.values()])), f(rt)])
    if F == "T": rows.append(r"\midrule")
tab("twopred", rows); e = [(d, m) for d in P2 for m in ("i", "iii") if not abs(d[m + "_par"]["ls"] - d[m + "_lat"]["ls"]) < 1]
num("ptot", 2 * len(P2)); num("pbig", len(e)); assert all(not d[m + "_par"]["cov"] and not d[m + "_lat"]["cov"] and base[tuple(d["key"])]["all"]["ls"] > max(d[m + "_par"]["ls"], d[m + "_lat"]["ls"]) for d, m in e)
num("esInf", sum(not np.isfinite(d[m + "_lat"]["ls"]) for d in P2 for m in ("i", "iii")))
E3 = rd("her_review3_E"); assert len(E3) == 192; PM = {tuple(d["key"]): d for d in P2}; big = 0
for d in E3:
    for m in ("i", "iii"):
        assert np.isfinite(d[m]["ls"])
        if abs(d[m]["ls"] - PM[tuple(d["key"])][m + "_par"]["ls"]) > 1: big += 1; assert base[tuple(d["key"])]["all"]["ls"] > max(d[m]["ls"], PM[tuple(d["key"])][m + "_par"]["ls"])
num("exBig", big)
for F in "TG":
    for m, t in (("i", "VN"), ("iii", "VC")):
        g = defaultdict(list)
        for d in E3:
            if d["key"][0] == F: g[d["key"][1]].append(base[tuple(d["key"])]["all"]["ls"] - d[m]["ls"])
        num("ex" + t + F, W(np.array([np.mean(v) for v in g.values()])))
h = [d for d in L2 if d["hit"]]; num("limN", f"{len(L2):,}"); num("limHit", len(h)); assert all(d["key"][1] == "sys5" and d["big"]["tail"] < 1e-12 for d in h); num("limQ", f"{100 * max(abs(d['big']['q'][1] / d['q'][1] - 1) for d in h):.2f}"); num("limB", f"{max(abs(d['big']['bound'] - d['bound']) for d in h):.6f}")
assert len(Q2) == 6 and all(abs(d["logz"] - Q[d["key"][0], d["key"][1]]["res"][d["key"][2]][str(d["key"][3])]["logz"]) < 1e-3 for d in Q2)
num("qgap", f"{min(max(v['logz'] for v in Q[d['key'][0], d['key'][1]]['res'][d['key'][2]].values()) - d['logz'] for d in Q2):.0f}")
if len(I2) == 186:
    for m, t in (("i", "VN"), ("iii", "VC")):
        x = np.array([max(d[m]) - d[m][0] for d in I2]); eq = np.array([d["key"][2][0] == d["key"][2][1] for d in I2]); n1 = 0
        for k in C:
            c = O_[k]["sel"]["main"]["crit"]; one = max(v for a, v in c["i"].items() if len(json.loads(a)) == 1); two_ = max(max(d[m]) for d in I2 if tuple(d["key"][:2]) == k); n1 += one >= two_
        gp = np.median([Q[tuple(d["key"][:2])]["res"]["main"][str(d["key"][2])]["logz"] - max(d[m]) for d in I2]); num("ini" + t + "one", n1); num("ini" + t + "max", f"{x.max():.2f}"); num("ini" + t + "gap", f"{gp:.2f}"); num("ini" + t + "n", int((x > .01).sum()))
        print("I", m, "増加 >0.01", (x > .01).sum(), "形状が異なる組で", (x[~eq] > .01).sum(), "最大", x[eq].max(), x[~eq].max(), "1 成分", n1, "差の中央値", gp, "未収束", sum(d["nc"][0 if m == "i" else 1] for d in I2), "周辺尤度超え", sum(max(d[m]) > Q[tuple(d["key"][:2])]["res"]["main"][str(d["key"][2])]["logz"] + 1e-3 for d in I2))
V_, W2 = rd("her_review2_V"), {tuple(d["key"]): d for d in rd("her_review2_W")}
if V_:
    rows = []
    for F, nm in (("T", "Fault time"), ("G", "Grouped")):
        rows.append(r"\multicolumn{7}{l}{\textit{%s data}} \\" % nm); X = [d for d in V_ if d["key"][0] == F]; assert len(X) == 96
        for m in ("i", "iii"):
            n = 0
            for h, l in (("first", "Single"), ("best", "Best")):
                g = defaultdict(list); z = []
                for d in X:
                    k = tuple(d["key"]); q, bd = d[m][h], max(d[m]["bounds"])
                    if h == "best" and k in W2 and max(W2[k][m]["bounds"]) > bd + .01: q, bd = W2[k][m]["best"], max(W2[k][m]["bounds"])
                    if h == "best": n += bd > d[m]["bounds"][0] + .01
                    z.append((q, k)); g[k[1]].append(base[k]["all"]["ls"] - q["all"]["ls"])
                rows.append([LAB[m] if h == "first" else "", l, f(np.median([q["all"]["ls"] for q, _ in z])), f(np.mean([q["all"]["cov"] for q, _ in z])), W(np.array([np.mean(v) for v in g.values()])), f(np.median([(q["resid"]["q"][3] + 1) / (base[k]["resid"]["q"][3] + 1) for q, k in z])), str(sum(q["over"][1] >= .05 for q, _ in z))])
            num("best" + {"i": "VN", "iii": "VC"}[m] + F, n)
        if F == "T": rows.append(r"\midrule")
    tab("best", rows)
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
