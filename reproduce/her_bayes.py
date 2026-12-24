"""Hyper-Erlang 型 NHPP モデルの変分ベイズ (潜在故障数 N だけで構造化) と Gibbs。故障時刻データ用の試作。
  q(N) q(Z,T|N) q(omega|N) q(pi|N) prod_j q(beta_j|N)
事前分布: omega ~ Gamma(mw, pw), pi ~ Dirichlet(a), beta_j ~ Gamma(mb_j, pb_j)。形状 alpha_j は固定。
"""
import numpy as np
from scipy import special

import srm_bayes as s


def _kl_gamma(a, b, a0, b0):          # KL(Gamma(a,b) || Gamma(a0,b0))
    return (a - a0) * special.digamma(a) - special.gammaln(a) + special.gammaln(a0) + a0 * (np.log(b) - np.log(b0)) + a * (b0 - b) / b


def _kl_dir(c, c0):
    return (special.gammaln(c.sum()) - special.gammaln(c).sum() - special.gammaln(c0.sum()) + special.gammaln(c0).sum()
            + ((c - c0) * (special.digamma(c) - special.digamma(c.sum()))).sum())


def vb_n(t, te, alpha, prior, eps=5e-15, nmax0=200, ncap=6400, tol=1e-10, maxit=100000):
    mw, pw, a, mb, pb = prior
    alpha, a, mb, pb = (np.asarray(v, dtype=float) for v in (alpha, a, mb, pb))
    K, m = len(t), len(alpha)
    lt = np.log(t)[:, None]
    res, logq, N = [], [], K
    n = np.full(m, K / m)
    sj = np.full(m, t.sum() / m)
    while True:
        r = N - K
        if N > K:                                   # 直前の N の解から始める
            n, sj = n * N / (N - 1), sj * N / (N - 1)
        for it in range(maxit):
            c, ab, bb = a + n, mb + alpha * n, pb + sj
            xi = ab / bb
            lw = (special.digamma(c) - special.digamma(c.sum())                    # E[ln pi_j]
                  + alpha * (special.digamma(ab) - np.log(bb) - np.log(xi)))       # 形状ごとの補正 alpha_j (E[ln beta_j] - ln E[beta_j])
            logg = alpha * np.log(xi) + (alpha - 1) * lt - xi * t[:, None] - special.gammaln(alpha)
            lobs = lw + logg
            lW = special.logsumexp(lobs, axis=1)
            R = np.exp(lobs - lW[:, None])
            sf0, sf1 = special.gammaincc(alpha, xi * te), special.gammaincc(alpha + 1, xi * te)
            u = np.exp(lw) * sf0
            U = u.sum()
            n2 = R.sum(0) + r * u / U
            s2 = (R * t[:, None]).sum(0) + r * u / U * alpha / xi * sf1 / np.maximum(sf0, 1e-300)
            d = max(np.max(np.abs(n2 - n) / (np.abs(n2) + 1e-12)), np.max(np.abs(s2 - sj) / s2))
            n, sj = n2, s2
            if d < tol:
                break
        c, ab, bb = a + n, mb + alpha * n, pb + sj
        aw, bw = mw + N, pw + 1.0
        lq = (lW.sum() + r * np.log(U) - special.gammaln(r + 1) - aw / bw + N * (special.digamma(aw) - np.log(bw))
              - _kl_gamma(aw, bw, mw, pw) - _kl_dir(c, a) - _kl_gamma(ab, bb, mb, pb).sum())
        res.append((N, aw, bw, c.copy(), ab.copy(), bb.copy(), it + 1))
        logq.append(lq)
        p = np.exp(np.array(logq) - max(logq))
        if (len(logq) > nmax0 and p[-1] / p.sum() < eps) or N - K >= ncap:
            break
        N += 1
    p /= p.sum()
    return {"p": p, "res": res, "bound": float(special.logsumexp(logq)), "iters": max(x[6] for x in res)}


def vb_moments(q):
    p = q["p"]
    ew = np.array([x[1] / x[2] for x in q["res"]])
    vw = np.array([x[1] / x[2] ** 2 for x in q["res"]])
    Ew = (p * ew).sum()
    pi = np.array([x[3] / x[3].sum() for x in q["res"]])
    eb = np.array([x[4] / x[5] for x in q["res"]])
    vb = np.array([x[4] / x[5] ** 2 for x in q["res"]])
    Epi, Eb = p @ pi, p @ eb
    return {"Ew": Ew, "SDw": ((p * (vw + ew ** 2)).sum() - Ew ** 2) ** .5, "Epi": Epi, "Eb": Eb, "SDb": (p @ (vb + eb ** 2) - Eb ** 2) ** .5}


def gibbs(t, te, alpha, prior, n=20000, burn=10000, thin=10, seed=1, keep_r=False, keep_rj=False):
    mw, pw, a, mb, pb = prior
    alpha, a, mb, pb = (np.asarray(v, dtype=float) for v in (alpha, a, mb, pb))
    rng = np.random.default_rng(seed)
    K, m = len(t), len(alpha)
    w, pi, b = K * 1.2, np.full(m, 1 / m), alpha * K / t.sum()
    lt = np.log(t)[:, None]
    out = np.empty((n, 1 + 2 * m))
    rs = np.empty(n, dtype=int)
    rjs = np.empty((n, m), dtype=int)
    for i in range(burn + n * thin):
        lobs = np.log(pi) + alpha * np.log(b) + (alpha - 1) * lt - b * t[:, None] - special.gammaln(alpha)
        P = np.exp(lobs - special.logsumexp(lobs, axis=1)[:, None])
        z = (rng.random(K)[:, None] > np.cumsum(P, axis=1)).sum(1).clip(max=m - 1)
        sf = special.gammaincc(alpha, b * te)
        u = pi * sf
        r = rng.poisson(w * u.sum())
        rj = rng.multinomial(r, u / u.sum()) if r > 0 else np.zeros(m, dtype=int)
        nj = np.bincount(z, minlength=m) + rj
        sj = np.bincount(z, weights=t, minlength=m)
        for j in range(m):
            if rj[j] > 0:
                sj[j] += special.gammainccinv(alpha[j], sf[j] * rng.random(rj[j])).sum() / b[j]
        w = rng.gamma(mw + K + r, 1 / (pw + 1))
        pi = rng.dirichlet(a + nj)
        b = rng.gamma(mb + alpha * nj, 1 / (pb + sj))
        if i >= burn and (i - burn) % thin == 0:
            out[(i - burn) // thin] = np.concatenate([[w], pi, b])
            rs[(i - burn) // thin] = r
            rjs[(i - burn) // thin] = rj
    if keep_rj:
        return out, rs, rjs
    return (out, rs) if keep_r else out


if __name__ == "__main__":
    import time
    d = s.Data.read("data/musa/sys17.csv")
    t, te = d.t, d.te
    print("== check 1: m = 1 must reduce to the gamma-type VB2 (sys17, Info)")
    for a0 in (1.0, 2.0):
        q = vb_n(t, te, [a0], (10.0, 0.2, [1.0], [10.0 * a0], [1.0e6]))
        mo = vb_moments(q)
        q0 = s.vb2(d, a0, (10.0, 0.2, 10.0 * a0, 1.0e6)); m0 = s.summary(q0)
        print(f"  alpha={a0}: HEr-VB E[w]={mo['Ew']:.4f} SD(w)={mo['SDw']:.4f} E[b]={mo['Eb'][0]:.5e} bound={q['bound']:.4f} | "
              f"gamma VB2 E[w]={m0['Ew']:.4f} SD(w)={m0['Vw'] ** .5:.4f} E[b]={m0['Eb']:.5e} bound={q0['bound']:.4f}")
    print("== check 2: m = 2, shapes (1, 2) and (1, 4), against Gibbs (sys17)")
    for alpha in ([1, 2], [1, 4]):
        prior = (10.0, 0.2, [1.0, 1.0], [10.0 * alpha[0], 10.0 * alpha[1]], [1.0e6, 1.0e6])
        t0 = time.perf_counter(); q = vb_n(t, te, alpha, prior); tv = time.perf_counter() - t0
        mo = vb_moments(q)
        t0 = time.perf_counter(); g = gibbs(t, te, alpha, prior); tg = time.perf_counter() - t0
        print(f"  shapes {alpha}: VB    E[w]={mo['Ew']:.2f} SD(w)={mo['SDw']:.2f} E[pi]={np.round(mo['Epi'], 3)} E[b]={mo['Eb']} SD(b)={mo['SDb']} bound={q['bound']:.3f} N={len(q['p'])} it={q['iters']} {tv:.2f}s")
        print(f"                 Gibbs E[w]={g[:, 0].mean():.2f} SD(w)={g[:, 0].std():.2f} E[pi]={np.round(g[:, 1:3].mean(0), 3)} E[b]={g[:, 3:].mean(0)} SD(b)={g[:, 3:].std(0)} {tg:.1f}s")
