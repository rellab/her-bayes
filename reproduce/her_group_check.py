"""試作の確認 (EXPERIMENT_PLAN_her_group.md)。<vb-srm python> her_group_check.py a (mpmath があれば 1、2〜4、6、cubature) ; <vb-nuts python> her_group_check.py nuts"""
import sys, time, json
import numpy as np
from scipy import optimize, special
import her_group as g, her_ref as r, her_robust as rb, srm_bayes as s
from her_between_timing import cut
SH = ([1], [2], [1, 2], [1, 4]); FR = (1.0, .5); rng = np.random.default_rng(1); clk = time.perf_counter
def bp(al): return r.bprior(al, 1.0, 2, 1)
def g1(D, al):                                   # srm_bayes の Data (打ち切り 1)
    return s.Data([(b - a, x, 0) for a, b, x in zip(D.edges[:-1], D.edges[1:], D.xall)])
if sys.argv[1] == "a":
    import mpmath as mp; mp.mp.dps = 50; w = 0
    for al in (1, 2, 4, 5, 9):
        for be in (1e-3, .5, 7, 300):
            for lo in (0, .01, .5, .99):
                for d in (1e-6, 1 / 64, .01):
                    v = mp.gammainc(al, mp.mpf(be) * mp.mpf(lo), mp.mpf(be) * (mp.mpf(lo) + mp.mpf(d)), regularized=True); w = max(w, abs(float(mp.log(v)) - float(g.lcell(al, be, lo, d))))
    print("1. log 区間確率の最大誤差", w)
    t, tc = cut("sys17", .7); t = t / tc
    for al in ([1, 2], [1, 4], [1, 1], [1, 2, 4]):
        D = g.Obs(t=t); print("2.", al, "VB-i", g.vb_n(D, al, bp(al))["bound"] - r.vb_n(t, 1., al, bp(al))["bound"], "VB-iii", g.vb_indep(D, al, bp(al))["bound"] - r.vb_indep(t, 1., al, bp(al))["bound"])
    for fr in FR:
        D, end, y = g.load("sys17", fr); print(f"frac {fr}: K={D.K} days={len(D.xall)} end={end:.3f} y={y}")
        for al in ([1], [2]):
            p = bp(al); q = g.vb_n(D, al, p); w_, be, R = r.samp_n(q, D.K, al, p, 400000, rng); N = D.K + (q["p"] @ q["R"]); z = s.summary(s.vb2(g1(D, al), float(al[0]), (0., 0., p[0][0], p[1][0]), nmax0=20000)); x = np.exp(q["lx"](g.f.xr(q["R"])))
            print("3. VB-i 対 vb2", al, "E[w]", N, z["Ew"], "E[b]", float(q["p"] @ ((p[0][0] + al[0] * x[:, 0]) / (p[1][0] + x[:, 1]))), z["Eb"])
    m = 2 * 10 ** 6; e = np.linspace(0, 1, m + 1); x = np.bincount(np.minimum((t * m).astype(int), m - 1), minlength=m); D = g.Obs(edges=e, x=x)
    for al in ([1, 2], [1, 4]):
        c = len(t) * np.log(m); print("4.", al, "件数の最大", x.max(), "VB-i", g.vb_n(D, al, bp(al))["bound"] + c - r.vb_n(t, 1., al, bp(al))["bound"], "VB-iii", g.vb_indep(D, al, bp(al))["bound"] + c - r.vb_indep(t, 1., al, bp(al))["bound"])
    for fr in FR:
        D, end, y = g.load("sys17", fr)
        for al in SH:
            p = tuple(np.asarray(v, float) for v in bp(al)); a_ = np.asarray(al, float); O = g.obj_for(D.lo, D.d); X = D.n[None]; q = np.array([D.K - len(al) + 0.]); x0 = rng.normal(size=(1, 2 * len(al) - 1)) + 1
            G = O(x0, X, X, a_, 1., q, p)[1][0]; num = np.array([(O(x0 + 1e-6 * v, X, X, a_, 1., q, p)[0][0] - O(x0 - 1e-6 * v, X, X, a_, 1., q, p)[0][0]) / 2e-6 for v in np.eye(len(G))])
            o = {}
            for nm, pp, qq in (("ML", None, q * 0 + D.K), ("MAP", p, q)):
                (w_, be, i), T = rb.run(g.fit, D, al, pp, end, rng); f0 = min(optimize.minimize(lambda z: -O(np.clip(z, -30, 30)[None], X, X, a_, 1., qq, pp)[0][0], v, method="Nelder-Mead", options=dict(maxiter=20000, xatol=1e-9, fatol=1e-11)).fun for v in r.inits(D.pts, al, 10, rng)); own = O(i["x"][None], X, X, a_, 1., qq, pp)[0][0]
                o[nm] = (round(own + f0, 7), round(T, 2), round(i["omega"], 2), i["conv"])
                if nm == "ML": z = i, w_, be
            (W, B, j), T = rb.run(g.boot, D, al, z[1], z[2], z[0]["x"], end, 1000, rng)
            print("6.", fr, al, "勾配の差", np.abs(G - num).max(), "(自作−scipy, 秒, omega, 収束)", o, "PB 秒", round(T, 1), j, flush=True)
            sc = lambda w, b, R=None: rb.sc(w, b, al, R, D.K, {"all": (end if y else 1.5, y)}, rng); pr = lambda n, z, T: print(f"   {n:7s} ls {z['all']['ls']:.3f} [{z['all']['lo']:.0f},{z['all']['hi']:.0f}] 残存 平均 {z['resid']['mean']:.2f} 5/50/95% {z['resid']['q'][1:4]} {T:.2f}s")
            pr("ML", sc(z[1], z[2]), 0); pr("MAP", sc(w_, be), 0); pr("PB", sc(W, B), T); q_, T = rb.run(g.vb_n, D, al, bp(al)); pr("VB-i", sc(*r.samp_n(q_, D.K, al, bp(al), 20000, rng)), T); b1 = q_["bound"]
            q_, T = rb.run(g.vb_indep, D, al, bp(al)); pr("VB-iii", sc(*r.samp_indep(q_, D.K, al, bp(al), 20000, rng)), T)
            Q, T = rb.run(g.quad, D, end if y else 1.5, y, al, bp(al)); print("   cubature", Q, f"{T:.1f}s", "下界 VB-i", round(b1, 4), "VB-iii", round(q_["bound"], 4), flush=True)
else:
    for fr in FR:
        D, end, y = g.load("sys17", fr)
        for al in SH:
            w, be, i = g.nuts(D, al, bp(al), 77); z = rb.sc(w, be, al, None, D.K, {"all": (end if y else 1.5, y)}, rng); print(fr, al, "NUTS ls %.4f" % z["all"]["ls"], [z["all"]["lo"], z["all"]["hi"]], "残存", round(z["resid"]["mean"], 2), z["resid"]["q"][1:4], i, flush=True)
            if len(al) == 1:
                p = bp(al); e = s.summary(s.exact(g1(D, al), float(al[0]), (0., 0., p[0][0], p[1][0]))); print("   3. E[b] NUTS", be.mean(), "exact", e["Eb"], "z", (be.mean() - e["Eb"]) / (be.std() / np.sqrt(i["ess"])), "| log S の中央値", np.median(np.log(w.sum(1))), "exact の E[w]", e["Ew"], "NUTS", w.sum(1).mean(), flush=True)
