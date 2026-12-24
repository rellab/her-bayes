"""VB・Gibbs・格子の計算時間だけを測る (EXPERIMENT_PLAN_her_between.md)。推定値と手法間の差は出さない。
実行: <python> her_between_timing.py            全条件 (子プロセスごとに 300 秒で打ち切り)
      <python> her_between_timing.py sys frac a1 a2 method   1 条件"""
import json, math, subprocess, sys, time
import numpy as np
from scipy import special
import her_bayes as h, her_split as H, srm_bayes as s


def cut(sysn, frac):
    d = s.Data.read(f"data/musa/{sysn}.csv")
    k = math.ceil(frac * len(d.t) - 1e-9)
    return d.t[:k], float(d.t[k - 1])


def grid(t, te, alpha, prior, n=(40, 80, 80), drop=30.0):
    """(logit pi1, log b1, log b2) の 3 次元格子。omega は Gamma で積分ずみ。粗い格子で範囲を決めてから細かい格子を敷く。"""
    a, b, mb, pb = (np.asarray(v, float) for v in prior)
    al = np.asarray(alpha, float); K = len(t)

    def lp(x, y1, y2):
        pi = special.expit(x); ys = (y1, y2)
        G = [np.exp(H.logg(t[None], al[k], np.exp(ys[k])[:, None])) for k in (0, 1)]
        F = [special.gammainc(al[k], np.exp(ys[k]) * te) for k in (0, 1)]
        pr = [mb[k] * ys[k] - pb[k] * np.exp(ys[k]) + mb[k] * np.log(pb[k]) - special.gammaln(mb[k]) for k in (0, 1)]
        out = np.empty((len(x), len(y1), len(y2)))
        for i, p in enumerate(pi):
            mix = p * G[0][:, None, :] + (1 - p) * G[1][None]
            ll = np.log(np.maximum(mix, 1e-300)).sum(2)
            m = p * F[0][:, None] + (1 - p) * F[1][None]
            out[i] = ll - (a.sum() + K) * np.log(b + m) + pr[0][:, None] + pr[1][None] + a[0] * np.log(p) + a[1] * np.log1p(-p)
        return out + a.sum() * np.log(b) - special.gammaln(a.sum()) + special.gammaln(a.sum() + K) - special.betaln(*a)

    c = np.log(al / te)
    ax = [np.linspace(-14, 14, 41)] + [np.linspace(c[k] - 12, c[k] + 10, 89) for k in (0, 1)]
    for _ in range(2):
        L = lp(*ax); keep = L > L.max() - drop; new = []
        for j in range(3):
            w = np.where(keep.any(axis=tuple(q for q in range(3) if q != j)))[0]
            new.append(np.linspace(ax[j][max(w[0] - 1, 0)], ax[j][min(w[-1] + 1, len(ax[j]) - 1)], n[j]))
        ax = new
    L = lp(*ax)
    logz = special.logsumexp(L) + sum(np.log(x[1] - x[0]) for x in ax)
    P = np.exp(L - L.max()); P /= P.sum()
    nd = [np.exp(y) for y in ax[1:]]
    pi = special.expit(ax[0])[:, None, None]
    S = [special.gammaincc(al[k], nd[k] * te) for k in (0, 1)]
    mF = 1 - (pi * S[0][None, :, None] + (1 - pi) * S[1][None, None])
    resid = (P * (a.sum() + K) / (b + mF) * (1 - mF)).sum()
    return logz, resid


def one(sysn, frac, a1, a2, meth):
    t, te = cut(sysn, frac); K = len(t); al = [a1, a2]
    a, b, mb, pb = [1.0, 1.0], 1.0 / K, [2.0, 2.0], [2 * te / a1, 2 * te / a2]
    t0 = time.perf_counter(); info = {}
    if meth == "i":
        q = h.vb_n(t, te, al, (2.0, b, a, mb, pb)); info = {"iters": q["iters"], "nN": len(q["p"]), "tail": float(q["p"][-1])}
    elif meth == "ii":
        q = H.vb_pair_fast(t, te, al, (a, b, mb, pb)); info = {k: q[k] for k in ("ncells", "Rmax", "notconv", "maxits", "tail")}
    elif meth == "iii":
        q = H.vb_indep(t, te, al, (a, b, mb, pb)); info = {"iters": q["iters"], "tails": q["tails"]}
    elif meth == "gibbs":
        h.gibbs(t, te, al, (2.0, b, a, mb, pb), n=20000, burn=10000, thin=10, seed=1)
    else:
        z1, r1 = grid(t, te, al, (a, b, mb, pb)); el = time.perf_counter() - t0
        z2, r2 = grid(t, te, al, (a, b, mb, pb), n=(80, 160, 160))
        info = {"time_fine": time.perf_counter() - t0 - el, "self_dlogz": abs(z1 - z2), "self_relresid": abs(r1 / r2 - 1)}
        t0 = time.perf_counter() - el
    return {"sys": sysn, "frac": frac, "K": K, "alpha": al, "method": meth, "time": time.perf_counter() - t0, **info}


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(json.dumps(one(sys.argv[1], *map(float, sys.argv[2:5]), sys.argv[5])))
    else:
        with open("results/her_between_timing.jsonl", "w") as f:
            for sy in ("sys17", "sys6", "sys1"):
                for fr in (0.3, 0.7):
                    for al in ((1, 2), (1, 4)):
                        for me in ("grid", "iii", "i", "gibbs", "ii"):
                            cmd = [sys.executable, __file__, sy, str(fr), str(al[0]), str(al[1]), me]
                            try:
                                r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
                                line = r.stdout.strip() or json.dumps({"cmd": cmd[2:], "error": r.stderr[-400:]})
                            except subprocess.TimeoutExpired:
                                line = json.dumps({"cmd": cmd[2:], "timeout": 300})
                            f.write(line + "\n"); f.flush(); print(line, flush=True)
