"""ガンマ型 NHPP ソフトウェア信頼性モデル (形状 alpha 固定) のベイズ推論。
事前分布: omega ~ Gamma(mw, pw), beta ~ Gamma(mb, pb) (形状, 率)。データ: 故障時刻、グループデータ、その混在。

  exact  : omega を解析的に積分し、beta の 1 次元数値積分で厳密な事後分布と周辺対数尤度を求める (基準)
  vb1    : q(U) q(mu)                      (Okamura, Sakoh, Dohi 2006 の一般化)
  vb2    : q(T|N) q(mu|N) q(N)             (Okamura, Grottke, Dohi, Trivedi, DSN 2007 の式 (16)-(30))
  gibbs  : データ拡大つき Gibbs (Kuo-Yang 1996)

実行 (会議版の表との照合): ~/venvs/context-bva/bin/python srm_bayes.py
"""

from __future__ import annotations

import csv
import time

import numpy as np
from scipy import optimize, special

GL, GLW = np.polynomial.legendre.leggauss(16)


class Data:
    """rows: (区間長, 区間内の故障数, 区間の終わりで故障が起きたか)。"""

    def __init__(self, rows):
        c = np.cumsum([r[0] for r in rows])
        s0 = np.concatenate([[0.0], c[:-1]])
        self.te = float(c[-1])
        self.t = np.array([ci for ci, r in zip(c, rows) if r[2] == 1])                 # 厳密な故障時刻
        g = [(a, b, r[1]) for a, b, r in zip(s0, c, rows) if r[1] > 0]
        self.lo, self.hi, self.x = (np.array(v, dtype=float) for v in zip(*g)) if g else (np.zeros(0),) * 3
        self.me = len(self.t) + self.x.sum()

    @classmethod
    def read(cls, path):
        rows = []
        for r in csv.DictReader(open(path)):
            rows.append((float(r["time"]), float(r["fault"]), int(r.get("indicator", 0) or 0)))
        return cls(rows)


def _sf(a, x):
    return special.gammaincc(a, x)


def _pieces(d, a0, rate):
    """rate (配列) ごとの、観測部分の対数尤度の核と、区間内の故障時刻の期待値の和。rate の形は (n,)。"""
    r = np.atleast_1d(rate)[:, None]
    logk = (len(d.t) * a0 * np.log(r[:, 0]) + (a0 - 1) * np.log(d.t).sum() - r[:, 0] * d.t.sum() - len(d.t) * special.gammaln(a0))
    zobs = np.full(len(r), d.t.sum())
    if len(d.x):
        dg0 = _sf(a0, r * d.lo) - _sf(a0, r * d.hi)
        dg1 = _sf(a0 + 1, r * d.lo) - _sf(a0 + 1, r * d.hi)
        dg0 = np.maximum(dg0, 1e-300)
        logk = logk + (d.x * np.log(dg0) - special.gammaln(d.x + 1)).sum(1)
        zobs = zobs + (d.x * a0 / r * dg1 / dg0).sum(1)
    return logk, zobs


def exact(d, a0, prior, n=4001, width=60.0):
    """beta の格子上の厳密な周辺事後分布。omega | beta ~ Gamma(mw + me, pw + G(te; beta))。"""
    mw, pw, mb, pb = prior

    def logf(b):
        logk, _ = _pieces(d, a0, b)
        G = special.gammainc(a0, b * d.te)
        out = (mb - 1) * np.log(b) - pb * b + logk + special.gammaln(mw + d.me) - (mw + d.me) * np.log(pw + G)
        return out

    b0 = d.me * a0 / max(d.t.sum() + (d.x * (d.lo + d.hi) / 2).sum(), 1e-300)
    res = optimize.minimize_scalar(lambda u: -logf(np.array([np.exp(u)]))[0], bracket=(np.log(b0) - 1, np.log(b0) + 1))
    um, fm = res.x, -res.fun
    lo, hi = um, um
    while logf(np.array([np.exp(lo)]))[0] > fm - width and lo > um - 200:
        lo -= 0.5
    while logf(np.array([np.exp(hi)]))[0] > fm - width and hi < um + 200:
        hi += 0.5
    u = np.linspace(lo, hi, n)
    b = np.exp(u)
    lf = logf(b) + u                                   # d beta = beta du
    w = np.exp(lf - lf.max())
    w[0] *= 0.5
    w[-1] *= 0.5
    Z = w.sum() * (u[1] - u[0])
    logev = np.log(Z) + lf.max()
    if mw > 0 and pw > 0 and mb > 0 and pb > 0:
        logev += mw * np.log(pw) - special.gammaln(mw) + mb * np.log(pb) - special.gammaln(mb)
    else:
        logev = float("nan")
    w /= w.sum()
    return {"kind": "exact", "beta": b, "p": w, "aw": np.full(n, mw + d.me), "bw": pw + special.gammainc(a0, b * d.te), "logev": float(logev),
            "edge": float(max(w[0], w[-1]))}


def vb2(d, a0, prior, eps=5e-15, nmax0=200, ncap=25600, accel=True, tol=1e-12):
    """N ごとの不動点 xi = f(xi) はスカラーなので、Steffensen (Aitken) 加速つきの逐次代入で解く。収束した N は以後の反復から外す。
    accel=False なら会議版と同じ単純な逐次代入。"""
    mw, pw, mb, pb = prior
    me = d.me
    mid = d.t.sum() + (d.x * (d.lo + d.hi) / 2).sum()

    def zeta_of(x, Ns):
        _, zobs = _pieces(d, a0, x)
        return zobs + (Ns - me) * a0 / x * _sf(a0 + 1, x * d.te) / _sf(a0, x * d.te)

    def solve(Ns):
        f = lambda x, n: (mb + n * a0) / (pb + zeta_of(x, n))
        x = (mb + Ns * a0) / (pb + mid + (Ns - me) * d.te)
        act = np.ones(len(Ns), dtype=bool)
        evals = 0
        for it in range(200000):
            n, x0 = Ns[act], x[act]
            x1 = f(x0, n)
            evals += len(n)
            ok = np.abs(x1 - x0) <= tol * x1
            if accel:
                x2 = f(x1, n)
                evals += len(n)
                den = x2 - 2 * x1 + x0
                with np.errstate(divide="ignore", invalid="ignore"):
                    xa = x0 - (x1 - x0) ** 2 / den
                xn = np.where(np.isfinite(xa) & (xa > 0) & (np.abs(den) > 0), xa, x2)
                xn = np.where(ok, x1, xn)
            else:
                xn = x1
            x[act] = xn
            idx = np.flatnonzero(act)
            act[idx[ok]] = False
            if not act.any():
                break
        return x, it + 1, evals, not act.any()

    nmax = int(max(nmax0, 2 * me))
    Ns = np.arange(me, nmax + 1).astype(float)
    x, iters, evals, conv = solve(Ns)
    while True:
        logk, _ = _pieces(d, a0, x)
        zeta = zeta_of(x, Ns)
        logc = logk + (Ns - me) * np.log(_sf(a0, x * d.te)) - special.gammaln(Ns - me + 1)
        logq = (special.gammaln(mw + Ns) + special.gammaln(mb + Ns * a0) - (mw + Ns) * np.log(pw + 1)
                - (mb + Ns * a0) * np.log(pb + zeta) + logc - Ns * a0 * np.log(x) + x * zeta)
        p = np.exp(logq - logq.max())
        p /= p.sum()
        if p[-1] < eps or nmax >= ncap:
            break
        new = np.arange(nmax + 1, 2 * nmax + 1).astype(float)          # 追加分だけ解く
        xn, it2, ev2, c2 = solve(new)
        Ns, x, nmax = np.concatenate([Ns, new]), np.concatenate([x, xn]), 2 * nmax
        iters, evals, conv = max(iters, it2), evals + ev2, conv and c2
    bound = special.logsumexp(logq)
    bound = bound + mw * np.log(pw) - special.gammaln(mw) + mb * np.log(pb) - special.gammaln(mb) if min(mw, pw, mb, pb) > 0 else float("nan")
    return {"kind": "mix", "p": p, "aw": mw + Ns, "bw": np.full(len(Ns), pw + 1.0), "ab": mb + Ns * a0, "bb": pb + zeta,
            "tail": float(p[-1]), "nmax": nmax, "iters": iters, "evals": evals, "conv": bool(conv), "bound": float(bound)}


def vb1(d, a0, prior):
    mw, pw, mb, pb = prior
    en, ez = d.me + 1.0, d.t.sum() + (d.x * (d.lo + d.hi) / 2).sum() + d.te
    for it in range(1000000):
        aw, bw, ab, bb = mw + en, pw + 1.0, mb + a0 * en, pb + ez
        xi = np.array([ab / bb])
        lw, lb = special.digamma(aw) - np.log(bw), special.digamma(ab) - np.log(bb)
        logk, zobs = _pieces(d, a0, xi)
        r = np.exp(lw + a0 * lb - a0 * np.log(xi[0])) * _sf(a0, xi[0] * d.te)
        en2 = d.me + r
        ez2 = zobs[0] + r * a0 / xi[0] * _sf(a0 + 1, xi[0] * d.te) / _sf(a0, xi[0] * d.te)
        if abs(en2 - en) < 1e-12 * en and abs(ez2 - ez) < 1e-12 * ez:
            break
        en, ez = en2, ez2
    # 下界 F = E_q[ln p(o,u,mu)] - E_q[ln q(u)] - E_q[ln q(mu)]
    if min(mw, pw, mb, pb) > 0:
        ew, eb = aw / bw, ab / bb
        e_lnp = (mw * np.log(pw) - special.gammaln(mw) + (mw - 1) * lw - pw * ew + mb * np.log(pb) - special.gammaln(mb) + (mb - 1) * lb - pb * eb
                 - ew + en * lw + en * a0 * lb - eb * ez)
        # q(u) ∝ exp(E[ln p(o,u|mu)]) の正規化定数: 観測部分の核 (rate xi, 係数 exp(lw + a0 lb) xi^{-a0}) × exp(r)
        c = lw + a0 * lb - a0 * np.log(xi[0])
        ln_zu = d.me * c + logk[0] + r
        e_lnq_u = (en * lw + en * a0 * lb - eb * ez) - ln_zu      # E[ln q(u)] のうち t^{a0-1}/Gamma(a0) の項は p 側と打ち消す
        e_lnq_mu = (aw * np.log(bw) - special.gammaln(aw) + (aw - 1) * lw - bw * ew + ab * np.log(bb) - special.gammaln(ab) + (ab - 1) * lb - bb * eb)
        bound = float(e_lnp - e_lnq_u - e_lnq_mu)
    else:
        bound = float("nan")
    return {"kind": "mix", "p": np.array([1.0]), "aw": np.array([aw]), "bw": np.array([bw]), "ab": np.array([ab]), "bb": np.array([bb]),
            "iters": it + 1, "bound": bound}


def gibbs(d, a0, prior, n=20000, burn=10000, thin=10, seed=1):
    mw, pw, mb, pb = prior
    rng = np.random.default_rng(seed)
    me, st = d.me, d.t.sum()
    w, b = float(me) + 1, me * a0 / (st + (d.x * (d.lo + d.hi) / 2).sum())
    xi = d.x.astype(int)
    glo, ghi = np.repeat(d.lo, xi), np.repeat(d.hi, xi)
    out = np.empty((n, 2))
    for i in range(burn + n * thin):
        pte = special.gammaincc(a0, b * d.te)
        r = rng.poisson(w * pte)
        w = rng.gamma(mw + me + r, 1 / (pw + 1))
        tot = st
        if len(glo):
            c0, c1 = special.gammainc(a0, b * glo), special.gammainc(a0, b * ghi)
            tot += special.gammaincinv(a0, c0 + (c1 - c0) * rng.random(len(glo))).sum() / b
        if r > 0:
            tot += special.gammainccinv(a0, pte * rng.random(r)).sum() / b
        b = rng.gamma(mb + (me + r) * a0, 1 / (pb + tot))
        if i >= burn and (i - burn) % thin == 0:
            out[(i - burn) // thin] = w, b
    return out


def summary(q, levels=(0.005, 0.995)):
    """E[w], E[b], Var(w), Var(b), Cov と、w・b の分位点。"""
    if q["kind"] == "exact":
        p, b, ew = q["p"], q["beta"], q["aw"] / q["bw"]
        Ew, Eb = (p * ew).sum(), (p * b).sum()
        Vw = (p * (q["aw"] / q["bw"] ** 2 + ew ** 2)).sum() - Ew ** 2
        Vb = (p * b ** 2).sum() - Eb ** 2
        cov = (p * ew * b).sum() - Ew * Eb
        cdf = np.cumsum(p) - p / 2
        qb = [float(np.interp(lv, cdf, b)) for lv in levels]
        fw = lambda x, lv: (p * special.gammainc(q["aw"], q["bw"] * x)).sum() - lv
    else:
        p, ew, eb = q["p"], q["aw"] / q["bw"], q["ab"] / q["bb"]
        Ew, Eb = (p * ew).sum(), (p * eb).sum()
        Vw = (p * (q["aw"] / q["bw"] ** 2 + ew ** 2)).sum() - Ew ** 2
        Vb = (p * (q["ab"] / q["bb"] ** 2 + eb ** 2)).sum() - Eb ** 2
        cov = (p * ew * eb).sum() - Ew * Eb
        fb = lambda x, lv: (p * special.gammainc(q["ab"], q["bb"] * x)).sum() - lv
        qb = [optimize.brentq(fb, Eb * 1e-8, Eb * 1e4, args=(lv,), xtol=1e-300, rtol=1e-12) for lv in levels]
        fw = lambda x, lv: (p * special.gammainc(q["aw"], q["bw"] * x)).sum() - lv
    qw = [optimize.brentq(fw, Ew * 1e-8, Ew * 1e6, args=(lv,), xtol=1e-300, rtol=1e-12) for lv in levels]
    return {"Ew": float(Ew), "Eb": float(Eb), "Vw": float(Vw), "Vb": float(Vb), "cov": float(cov), "qw": qw, "qb": qb}


def summary_samples(s, levels=(0.005, 0.995)):
    c = np.cov(s.T)
    return {"Ew": float(s[:, 0].mean()), "Eb": float(s[:, 1].mean()), "Vw": float(c[0, 0]), "Vb": float(c[1, 1]), "cov": float(c[0, 1]),
            "qw": [float(np.quantile(s[:, 0], lv)) for lv in levels], "qb": [float(np.quantile(s[:, 1], lv)) for lv in levels]}


def fmt(m):
    return (f"E[w]={m['Ew']:.2f} E[b]={m['Eb']:.3e} Var(w)={m['Vw']:.2f} Var(b)={m['Vb']:.3e} Cov={m['cov']:.3e} | "
            f"w=({m['qw'][0]:.2f}, {m['qw'][1]:.2f}) b=({m['qb'][0]:.3e}, {m['qb'][1]:.3e})")


if __name__ == "__main__":
    cases = [("sys17 times, Info", "data/musa/sys17.csv", (10.0, 0.2, 10.0, 1.0e6),
              "DSN: NINT 41.78 1.11E-05 37.69 4.26E-12 -2.13E-06 (27.74,59.45)(6.27E-06,1.69E-05) | VB1 41.37 1.14E-05 34.47 2.60E-12 | VB2 41.75 1.12E-05 37.57 4.15E-12 -2.08E-06 (27.73,59.38)(6.41E-06,1.69E-05)"),
             ("sys17 grouped, Info", "data/musa/sys17g.csv", (10.0, 0.2, 10.0, 300.0),
              "DSN: NINT 48.63 2.57E-02 65.35 3.51E-05 -2.20E-02 (31.20,73.80)(1.27E-02,4.29E-02) | VB1 47.11 2.64E-02 39.26 1.23E-05 (32.54,64.81)(9.93E-03,1.84E-02) | VB2 48.39 2.59E-02 63.90 3.31E-05 -2.13E-02 (31.10,73.18)(1.35E-02,4.28E-02)")]
    for name, path, prior, ref in cases:
        d = Data.read(path)
        print(f"== {name}: me={d.me:.0f} te={d.te:.0f} exact times={len(d.t)} groups with faults={len(d.x)} prior={prior}")
        print("  " + ref)
        for meth, f in (("exact", exact), ("VB1", vb1), ("VB2", vb2)):
            t0 = time.perf_counter()
            q = f(d, 1.0, prior)
            dt = time.perf_counter() - t0
            extra = f"logev={q['logev']:.4f} edge={q['edge']:.1e}" if meth == "exact" else f"bound={q['bound']:.4f}" + (f" nmax={q['nmax']} tail={q['tail']:.1e}" if meth == "VB2" else "")
            print(f"  {meth:5s}: {fmt(summary(q))} | {extra} | {dt:.3f}s", flush=True)
        t0 = time.perf_counter()
        s = gibbs(d, 1.0, prior)
        print(f"  Gibbs: {fmt(summary_samples(s))} | {time.perf_counter() - t0:.1f}s", flush=True)
