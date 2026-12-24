"""Hyper-Erlang 版 (重ね合わせ Λ(t) = Σ_k ω_k G_k(t)) の変分事後分布 3 種と Gibbs の比較。規則は EXPERIMENT_PLAN_her_split.md。
  (i)   her_bayes.vb_n               : q(N) q(Z,T|N) q(ω|N) q(π|N) Π q(β_k|N)
  (ii)  vb_pair (成分 2 つ専用)      : q(N1,N2) q(Z,T|N1,N2) Π q(ω_k|N_k) q(β_k|N1,N2)   (Z は K_1 の動的計画法で正確に)
  (iii) vb_indep                     : q(Z) Π_k q(R_k) q(T_k|R_k) q(ω_k|R_k) q(β_k|R_k)   (R_k は成分 k の未観測の故障数)
事前分布: ω_k ~ Gamma(a_k, b) 独立, β_k ~ Gamma(mb_k, pb_k)。
実行: <python> her_split.py [sys] [n_vb] [n_gibbs]   既定 (本番) は sys17, 200,000, 20,000。 <python> her_split.py check で実行前の確認。
"""
import itertools
import json
import sys
import time

import numpy as np
from scipy import special

import her_bayes as h
import srm_bayes as s

UFRAC = [0.01, 0.05, 0.2, 1.0]
LV = (0.005, 0.5, 0.995)


def logg(t, a, xi):
    return a * np.log(xi) + (a - 1) * np.log(t) - xi * t - special.gammaln(a)


def kl_g(a, b, a0, b0):
    return h._kl_gamma(a, b, a0, b0)


def mtail(a, xi, te):
    """E[T | T > te] (T ~ Gamma(a, xi))"""
    return a / xi * special.gammaincc(a + 1, xi * te) / np.maximum(special.gammaincc(a, xi * te), 1e-300)


# ---------------------------------------------------------------- (ii)
def _pair_estep(t, te, alpha, ab, bb, N1, N2):
    """cells (C,) について、log W、K_1 の分布、観測故障 i が成分 1 に属する確率 r1 (C,K) を返す。"""
    C, K = len(N1), len(t)
    xi = ab / bb
    c = alpha * (special.digamma(ab) - np.log(bb) - np.log(xi))                       # (C,2)
    lg = c[:, None, :] + logg(t[None, :, None], alpha, xi[:, None, :])                 # (C,K,2)
    sN = special.logsumexp(lg, axis=2)                                                 # (C,K)
    p1 = np.exp(lg[:, :, 0] - sN)
    lG = c + np.log(np.maximum(special.gammaincc(alpha, xi * te), 1e-300))              # (C,2)
    pre = np.zeros((C, K + 1, K + 1)); pre[:, 0, 0] = 1
    for i in range(K):
        pre[:, i + 1] = pre[:, i] * (1 - p1[:, i, None])
        pre[:, i + 1, 1:] += pre[:, i, :-1] * p1[:, i, None]
    suf = np.zeros((C, K + 1, K + 1)); suf[:, K, 0] = 1                                # suf[:, i] = Π_{l >= i}
    for i in range(K - 1, -1, -1):
        suf[:, i] = suf[:, i + 1] * (1 - p1[:, i, None])
        suf[:, i, 1:] += suf[:, i + 1, :-1] * p1[:, i, None]
    e = pre[:, K]
    k1 = np.arange(K + 1)[None]
    R1, R2 = N1[:, None] - k1, N2[:, None] - K + k1
    valid = (R1 >= 0) & (R2 >= 0)
    R1c, R2c = np.maximum(R1, 0), np.maximum(R2, 0)
    lrest = R1c * lG[:, :1] - special.gammaln(R1c + 1) + R2c * lG[:, 1:] - special.gammaln(R2c + 1)
    with np.errstate(divide="ignore"):
        lterm = np.where(valid & (e > 0), np.log(e) + lrest, -np.inf)
    lse = special.logsumexp(lterm, axis=1)
    pk = np.exp(lterm - lse[:, None])
    lc = np.where(valid & (e > 0), np.minimum(lrest - lse[:, None], 700), -np.inf)
    cv = np.concatenate([np.exp(lc), np.zeros((C, K + 2))], axis=1)
    idx = np.arange(K + 1)[:, None] + np.arange(K + 1)[None] + 1
    H = cv[:, idx]                                                                     # (C,K+1,K+1)
    r1 = p1 * np.einsum("cia,cab,cib->ci", pre[:, :K], H, suf[:, 1:])
    return sN.sum(1) + lse, pk, r1


def vb_pair(t, te, alpha, prior, eps=5e-15, rmin=60, rcap=400, tol=1e-10, maxit=20000):
    a, b, mb, pb = (np.asarray(v, float) for v in prior)
    alpha = np.asarray(alpha, float)
    K = len(t)
    cells, prev_bb, lev_l, notconv, maxits = [], None, [], 0, 0
    for R in range(rcap + 1):
        N1 = np.arange(K + R + 1); N2 = K + R - N1
        Nk = np.stack([N1, N2], 1).astype(float)
        ab = mb + alpha * Nk
        if prev_bb is None:
            bb = ab / (alpha * K / t.sum())
        else:
            bb = np.vstack([prev_bb, prev_bb[-1:]])
        def F(bbx, sel):
            _, pk_, r1_ = _pair_estep(t, te, alpha, ab[sel], bbx, N1[sel], N2[sel])
            EK1_ = pk_ @ np.arange(K + 1)
            ER_ = np.stack([N1[sel] - EK1_, N2[sel] - K + EK1_], 1)
            return pb + np.stack([r1_ @ t, (1 - r1_) @ t], 1) + ER_ * mtail(alpha, ab[sel] / bbx, te)
        act = np.arange(len(N1))
        for it in range(maxit):                           # SQUAREM (Varadhan & Roland 2008)、収束したセルは外す
            x0 = bb[act]
            x1 = F(x0, act); x2 = F(x1, act)
            rr, vv = x1 - x0, x2 - 2 * x1 + x0
            st = -np.sqrt((rr ** 2).sum(1) / np.maximum((vv ** 2).sum(1), 1e-300))
            st = np.minimum(st, -1.0)[:, None]
            xn = x0 - 2 * st * rr + st ** 2 * vv
            bad = ~np.all(np.isfinite(xn) & (xn > pb), axis=1)
            xn[bad] = x2[bad]
            xn = F(xn, act)
            d = np.max(np.abs(xn - x0) / xn, axis=1)
            bb[act] = xn
            act = act[d >= tol]
            if len(act) == 0:
                break
        else:
            notconv += len(act)
        maxits = max(maxits, it + 1)
        lW, pk, r1 = _pair_estep(t, te, alpha, ab, bb, N1, N2)
        aw, bw = a + Nk, b + 1
        L = lW + (Nk * (special.digamma(aw) - np.log(bw)) - aw / bw - kl_g(aw, bw, a, b) - kl_g(ab, bb, mb, pb)).sum(1)
        EK1 = pk @ np.arange(K + 1)
        cells.append(dict(N1=N1, N2=N2, L=L, ab=ab, bb=bb.copy(), ER1=N1 - EK1, ER2=N2 - K + EK1, pk=pk))
        prev_bb = bb
        lev_l.append(special.logsumexp(L))
        tot = special.logsumexp(lev_l)
        if R >= rmin and lev_l[-1] - tot < np.log(eps):
            break
    cat = {k: np.concatenate([c[k] for c in cells]) for k in ("N1", "N2", "L", "ab", "bb", "ER1", "ER2")}
    bound = special.logsumexp(cat["L"])
    cat["p"] = np.exp(cat["L"] - bound)
    cat["pk"] = [c["pk"] for c in cells]
    return dict(cells=cat, bound=float(bound), Rmax=R, tail=float(np.exp(lev_l[-1] - tot)), notconv=notconv, maxits=maxits,
                ncells=len(cat["L"]))


def _pair_estep_fast(t, te, alpha, ab, bb, N1, N2, maxel=2e7):
    """_pair_estep と同じ量を O(C K^2) で。r1 は後ろ向きの漸化式 g_i(a) = (1-p_{i+1}) g_{i+1}(a) + p_{i+1} g_{i+1}(a+1) で求める。"""
    C, K = len(N1), len(t)
    step = max(1, int(maxel // ((K + 1) ** 2)))
    if C > step:
        parts = [_pair_estep_fast(t, te, alpha, ab[i:i + step], bb[i:i + step], N1[i:i + step], N2[i:i + step], maxel) for i in range(0, C, step)]
        return tuple(np.concatenate(x) for x in zip(*parts))
    xi = ab / bb
    c = alpha * (special.digamma(ab) - np.log(bb) - np.log(xi))
    lg = c[:, None, :] + logg(t[None, :, None], alpha, xi[:, None, :])
    sN = special.logsumexp(lg, axis=2)
    p1 = np.exp(lg[:, :, 0] - sN)
    lG = c + np.log(np.maximum(special.gammaincc(alpha, xi * te), 1e-300))
    pre = np.zeros((C, K + 1, K + 1)); pre[:, 0, 0] = 1
    for i in range(K):
        pre[:, i + 1] = pre[:, i] * (1 - p1[:, i, None])
        pre[:, i + 1, 1:] += pre[:, i, :-1] * p1[:, i, None]
    e = pre[:, K]
    k1 = np.arange(K + 1)[None]
    R1, R2 = N1[:, None] - k1, N2[:, None] - K + k1
    valid = (R1 >= 0) & (R2 >= 0) & (e > 0)
    R1c, R2c = np.maximum(R1, 0), np.maximum(R2, 0)
    lrest = R1c * lG[:, :1] - special.gammaln(R1c + 1) + R2c * lG[:, 1:] - special.gammaln(R2c + 1)
    with np.errstate(divide="ignore"):
        lterm = np.where(valid, np.log(np.where(valid, e, 1.0)) + lrest, -np.inf)
    lse = special.logsumexp(lterm, axis=1)
    pk = np.exp(lterm - lse[:, None])
    lc = np.where(valid, lrest - lse[:, None], -np.inf)
    M = lc.max(1)
    cs = np.exp(lc - M[:, None])                                   # (C, K+1): c_j / e^M
    g = np.zeros((C, K + 2)); g[:, :K] = cs[:, 1:]                 # g_{K-1}(a) = c_{a+1}
    raw = np.empty((C, K))
    for i in range(K - 1, -1, -1):
        if i < K - 1:
            g[:, :-1] = (1 - p1[:, i + 1, None]) * g[:, :-1] + p1[:, i + 1, None] * g[:, 1:]
        raw[:, i] = (pre[:, i] * g[:, :K + 1]).sum(1)
    with np.errstate(divide="ignore", over="ignore"):
        r1 = np.where(raw > 0, np.exp(np.log(np.where(raw > 0, raw, 1.0)) + M[:, None]), 0.0) * p1
    return sN.sum(1) + lse, pk, np.minimum(r1, 1.0)


def _pair_solve(t, te, alpha, a, b, mb, pb, N1, N2, bb, tol, maxit):
    K = len(t)
    Nk = np.stack([N1, N2], 1).astype(float)
    ab = mb + alpha * Nk

    def F(bbx, sel):
        _, pk_, r1_ = _pair_estep_fast(t, te, alpha, ab[sel], bbx, N1[sel], N2[sel])
        EK1_ = pk_ @ np.arange(K + 1)
        ER_ = np.stack([N1[sel] - EK1_, N2[sel] - K + EK1_], 1)
        return pb + np.stack([r1_ @ t, (1 - r1_) @ t], 1) + ER_ * mtail(alpha, ab[sel] / bbx, te)
    act = np.arange(len(N1)); bb = bb.copy(); its = 0
    for its in range(1, maxit + 1):
        x0 = bb[act]
        x1 = F(x0, act); x2 = F(x1, act)
        rr, vv = x1 - x0, x2 - 2 * x1 + x0
        st = np.minimum(-np.sqrt((rr ** 2).sum(1) / np.maximum((vv ** 2).sum(1), 1e-300)), -1.0)[:, None]
        xn = x0 - 2 * st * rr + st ** 2 * vv
        # 外挿の歯止め (2026-12-22、16 システムの時間測定で bb ~ 1e133 → NaN が出たため追加): 前の点から 10 倍を超えて動く外挿は使わない
        bad = ~np.all(np.isfinite(xn) & (xn > pb) & (xn < 10 * x0) & (xn > x0 / 10), axis=1)
        xn[bad] = x2[bad]
        xn = F(xn, act)
        nf = ~np.all(np.isfinite(xn), axis=1)
        xn[nf] = x2[nf]
        d = np.max(np.abs(xn - x0) / xn, axis=1)
        bb[act] = xn
        act = act[d >= tol]
        if len(act) == 0:
            break
    lW, pk, _ = _pair_estep_fast(t, te, alpha, ab, bb, N1, N2)
    aw, bw = a + Nk, b + 1
    L = lW + (Nk * (special.digamma(aw) - np.log(bw)) - aw / bw - kl_g(aw, bw, a, b) - kl_g(ab, bb, mb, pb)).sum(1)
    EK1 = pk @ np.arange(K + 1)
    return dict(N1=N1, N2=N2, L=L, ab=ab, bb=bb, ER1=N1 - EK1, ER2=N2 - K + EK1, pk=pk), len(act), its


def vb_pair_fast(t, te, alpha, prior, eps=5e-15, rmin=60, rcap=400, tol=1e-10, maxit=20000, T=40.0, grow=4):
    """vb_pair と同じ変分事後分布。R ごとに N_1 の範囲を、その R の最大値から e^-T 以内に絞る (T = inf で絞らない)。"""
    a, b, mb, pb = (np.asarray(v, float) for v in prior)
    alpha = np.asarray(alpha, float)
    K = len(t)
    cells, lev_l, notconv, maxits = [], [], 0, 0
    prev = None                                   # 前の R の {N1: bb}
    lo, hi = 0, K
    for R in range(rcap + 1):
        top = K + R
        if np.isinf(T):
            lo, hi = 0, top
        hi = min(hi + 1, top)

        def init(n1s):
            if prev is None:
                return np.stack([mb + alpha * np.array([n, top - n]) for n in n1s]) / (alpha * K / t.sum())
            keys = np.array(sorted(prev))
            return np.stack([prev[keys[np.argmin(np.abs(keys - n))]] for n in n1s])
        got = {}

        def run(n1s):
            nonlocal notconv, maxits
            n1s = np.array(n1s)
            cdict, nc, its = _pair_solve(t, te, alpha, a, b, mb, pb, n1s, top - n1s, init(n1s), tol, maxit)
            notconv += nc; maxits = max(maxits, its)
            for j, n in enumerate(n1s):
                got[int(n)] = {k: (v[j] if k != "pk" else v[j]) for k, v in cdict.items()}
        run(range(lo, hi + 1))
        while True:                               # 端が最大値から e^-T 以内なら外へ広げる
            Lmax = max(v["L"] for v in got.values())
            new = []
            if lo > 0 and got[lo]["L"] > Lmax - T:
                new += list(range(max(0, lo - grow), lo)); lo = max(0, lo - grow)
            if hi < top and got[hi]["L"] > Lmax - T:
                new += list(range(hi + 1, min(top, hi + grow) + 1)); hi = min(top, hi + grow)
            if not new:
                break
            run(new)
        ks = sorted(got)
        Lv = np.array([got[k]["L"] for k in ks])
        keep = [k for k in ks if got[k]["L"] > Lv.max() - T]
        lo, hi = min(keep), max(keep)
        prev = {k: got[k]["bb"] for k in ks}
        cells.extend(got[k] for k in ks)
        lev_l.append(special.logsumexp(Lv))
        tot = special.logsumexp(lev_l)
        if R >= rmin and lev_l[-1] - tot < np.log(eps):
            break
    cat = {k: np.array([c[k] for c in cells]) for k in ("N1", "N2", "L", "ab", "bb", "ER1", "ER2")}
    bound = special.logsumexp(cat["L"])
    cat["p"] = np.exp(cat["L"] - bound)
    cat["pk"] = [c["pk"] for c in cells]
    return dict(cells=cat, bound=float(bound), Rmax=R, tail=float(np.exp(lev_l[-1] - tot)), notconv=notconv, maxits=maxits,
                ncells=len(cat["L"]))


# ---------------------------------------------------------------- (iii)
def vb_indep(t, te, alpha, prior, rmax=200, tol=1e-10, maxit=100000):
    a, b, mb, pb = (np.asarray(v, float) for v in prior)
    alpha = np.asarray(alpha, float)
    K, m = len(t), len(alpha)
    Rg = np.arange(rmax + 1, dtype=float)
    lt = np.log(t)
    r = np.full((K, m), 1 / m)
    if m > 1:                                    # 早い故障は形状の小さい成分へ寄せて始める (対称な解を避ける)
        o = np.argsort(np.argsort(t)) / (K - 1)
        r = np.stack([1 - o, o], 1) * 0.5 + 0.25 if m == 2 else r
    bbs = [None] * m
    hist = []
    for it in range(maxit):
        E = np.zeros((K, m)); Ls = []; comp = []
        for k in range(m):
            Kk, Sk = r[:, k].sum(), r[:, k] @ t
            aw, bw = a[k] + Kk + Rg, b + 1
            ab = mb[k] + alpha[k] * (Kk + Rg)
            bb = ab / (alpha[k] * K / t.sum()) if bbs[k] is None else bbs[k]
            for _ in range(100000):
                bb2 = pb[k] + Sk + Rg * mtail(alpha[k], ab / bb, te)
                dd = np.max(np.abs(bb2 - bb) / bb2); bb = bb2
                if dd < 1e-13:
                    break
            bbs[k] = bb
            xi = ab / bb
            cc = alpha[k] * (special.digamma(ab) - np.log(bb) - np.log(xi))
            lG = cc + np.log(np.maximum(special.gammaincc(alpha[k], xi * te), 1e-300))
            Eobs = cc[:, None] + logg(t[None], alpha[k], xi[:, None])                 # (R,K)
            L = (Eobs @ r[:, k] + Rg * lG - special.gammaln(Rg + 1) + (Kk + Rg) * (special.digamma(aw) - np.log(bw)) - aw / bw
                 - kl_g(aw, bw, a[k], b) - kl_g(ab, bb, mb[k], pb[k]))
            qR = np.exp(L - special.logsumexp(L))
            E[:, k] = (qR * (special.digamma(aw) - np.log(bw))).sum() + qR @ Eobs     # E[log ω_k] + E[log g_k(t_i)]
            Ls.append(L); comp.append(dict(qR=qR, aw=aw, bw=bw, ab=ab, bb=bb.copy()))
        r2 = np.exp(E - special.logsumexp(E, axis=1, keepdims=True))
        d = np.max(np.abs(r2 - r))
        r = r2
        if d < tol:
            break
    ent = -(r * np.log(np.maximum(r, 1e-300))).sum()
    bound = sum(special.logsumexp(L) for L in Ls) + ent
    tails = [float(c["qR"][-1]) for c in comp]
    return dict(comp=comp, r=r, bound=float(bound), iters=it + 1, tails=tails)


# ---------------------------------------------------------------- 標本と量
def samples_i(q, n, rng):
    idx = rng.choice(len(q["p"]), size=n, p=q["p"])
    m = len(q["res"][0][3])
    N = np.empty(n); w = np.empty(n); pi = np.empty((n, m)); be = np.empty((n, m))
    for k in np.unique(idx):
        sel = idx == k; nk = sel.sum()
        Nk, aw, bw, c, ab, bb, _ = q["res"][k]
        N[sel] = Nk; w[sel] = rng.gamma(aw, 1 / bw, nk); pi[sel] = rng.dirichlet(c, nk); be[sel] = rng.gamma(ab, 1 / bb, (nk, m))
    return w[:, None] * pi, be, N, None


def samples_ii(q, n, rng, a, b, K):
    c = q["cells"]
    idx = rng.choice(len(c["p"]), size=n, p=c["p"])
    Nk = np.stack([c["N1"][idx], c["N2"][idx]], 1)
    wk = rng.gamma(a + Nk, 1 / (b + 1))
    be = rng.gamma(c["ab"][idx], 1 / c["bb"][idx])
    ER = np.array([(c["p"] * c["ER1"]).sum(), (c["p"] * c["ER2"]).sum()])
    return wk, be, Nk.sum(1), ER


def samples_iii(q, n, rng, K):
    wk, be, Rk = [], [], []
    for cp in q["comp"]:
        R = rng.choice(len(cp["qR"]), size=n, p=cp["qR"] / cp["qR"].sum())
        wk.append(rng.gamma(cp["aw"][R], 1 / cp["bw"])); be.append(rng.gamma(cp["ab"][R], 1 / cp["bb"][R])); Rk.append(R)
    Rk = np.stack(Rk, 1)
    ER = np.array([(cp["qR"] * np.arange(len(cp["qR"]))).sum() for cp in q["comp"]])
    return np.stack(wk, 1), np.stack(be, 1), K + Rk.sum(1), ER


def summ(wk, be, N, ER, alpha, te, K):
    alpha = np.asarray(alpha, float)
    sf = special.gammaincc(alpha, be * te)
    res = N - K
    out = {"resid": {"mean": float(res.mean()), "sd": float(res.std()), "p0": float((res == 0).mean()), "q995": float(np.quantile(res, 0.995))},
           "ERk": None if ER is None else [float(x) for x in ER]}
    for f in UFRAC:
        R = np.exp(-(wk * (sf - special.gammaincc(alpha, be * te * (1 + f)))).sum(1))
        q = np.quantile(R, LV)
        out[f"R{f}"] = {"mean": float(R.mean()), "q005": float(q[0]), "q50": float(q[1]), "q995": float(q[2])}
    w = wk.sum(1); pi1 = wk[:, 0] / w
    out.update(omega={"mean": float(w.mean()), "sd": float(w.std())}, pi1={"mean": float(pi1.mean()), "sd": float(pi1.std())},
               beta_mean=be.mean(0).tolist(), beta_sd=be.std(0).tolist())
    return out


# ---------------------------------------------------------------- 実行前の確認
def check():
    rng = np.random.default_rng(5)
    K, te = 6, 10.0
    t = np.sort(rng.uniform(0.5, 9.5, K))
    alpha = np.array([1.0, 3.0])
    ab = np.array([[3.0, 7.0], [4.0, 5.0]]); bb = np.array([[6.0, 4.0], [5.0, 3.5]])
    N1 = np.array([4, 7]); N2 = np.array([5, 1])
    lW, pk, r1 = _pair_estep(t, te, alpha, ab, bb, N1, N2)
    for ci in range(2):
        xi = ab[ci] / bb[ci]
        cc = alpha * (special.digamma(ab[ci]) - np.log(bb[ci]) - np.log(xi))
        lg = cc + logg(t[:, None], alpha, xi)
        lG = cc + np.log(special.gammaincc(alpha, xi * te))
        tot, r1b = -np.inf, np.full(K, -np.inf)
        for z in itertools.product([0, 1], repeat=K):
            z = np.array(z); k1 = (z == 0).sum()
            R1, R2 = N1[ci] - k1, N2[ci] - (K - k1)
            if R1 < 0 or R2 < 0:
                continue
            v = lg[np.arange(K), z].sum() + R1 * lG[0] - special.gammaln(R1 + 1) + R2 * lG[1] - special.gammaln(R2 + 1)
            tot = np.logaddexp(tot, v)
            r1b = np.where(z == 0, np.logaddexp(r1b, v), r1b)
        print(f"  brute force cell {ci}: logW {lW[ci]:.10f} vs {tot:.10f}; max|r1 diff| {np.max(np.abs(r1[ci] - np.exp(r1b - tot))):.2e}")
    d = s.Data.read("data/musa/sys17.csv")
    q = vb_indep(d.t, d.te, [1.0], ([10.0], 0.2, [10.0], [1e6]))
    q0 = s.vb2(d, 1.0, (10.0, 0.2, 10.0, 1.0e6)); m0 = s.summary(q0)
    cp = q["comp"][0]; Ew = (cp["qR"] * cp["aw"] / cp["bw"]).sum()
    print(f"  (iii) m=1 sys17: bound {q['bound']:.6f} vs VB2 {q0['bound']:.6f}; E[w] {Ew:.6f} vs {m0['Ew']:.6f}")


# ---------------------------------------------------------------- 本番
def main(SYS, NVB, NG):
    d = s.Data.read(f"data/musa/{SYS}.csv")
    t, te, K = d.t, d.te, len(d.t)
    out = {"sys": SYS, "K": K, "n_vb": NVB, "n_gibbs": NG, "cells": []}
    for alpha in ([1, 2], [1, 4]):
        a, b, mb, pb = [5.0, 5.0], 0.2, [10.0 * x for x in alpha], [1e6, 1e6]
        cell = {"alpha": alpha}
        t0 = time.perf_counter(); q1 = h.vb_n(t, te, alpha, (10.0, 0.2, a, mb, pb)); cell["i_time"] = time.perf_counter() - t0
        t0 = time.perf_counter(); q2 = vb_pair(t, te, alpha, (a, b, mb, pb)); cell["ii_time"] = time.perf_counter() - t0
        t0 = time.perf_counter(); q3 = vb_indep(t, te, alpha, (a, b, mb, pb)); cell["iii_time"] = time.perf_counter() - t0
        cell["bound"] = {"i": q1["bound"], "ii": q2["bound"], "iii": q3["bound"]}
        cell["diag"] = {"ii": {k: q2[k] for k in ("Rmax", "tail", "notconv", "maxits", "ncells")}, "iii": {"iters": q3["iters"], "tails": q3["tails"]}}
        cell["i"] = summ(*samples_i(q1, NVB, np.random.default_rng(1)), alpha, te, K)
        cell["ii"] = summ(*samples_ii(q2, NVB, np.random.default_rng(1), np.array(a), b, K), alpha, te, K)
        cell["iii"] = summ(*samples_iii(q3, NVB, np.random.default_rng(1), K), alpha, te, K)
        gs = []
        for seed in (1, 2):
            t0 = time.perf_counter()
            g, r, rj = h.gibbs(t, te, alpha, (10.0, 0.2, a, mb, pb), n=NG, burn=10000, thin=10, seed=seed, keep_rj=True)
            cell[f"g{seed}_time"] = time.perf_counter() - t0
            gs.append((g, r, rj))
            cell[f"gibbs{seed}"] = summ(g[:, :1] * g[:, 1:3], g[:, 3:], K + r, rj.mean(0), alpha, te, K)
        g = np.vstack([x[0] for x in gs]); r = np.concatenate([x[1] for x in gs]); rj = np.vstack([x[2] for x in gs])
        cell["gibbs"] = summ(g[:, :1] * g[:, 1:3], g[:, 3:], K + r, rj.mean(0), alpha, te, K)
        out["cells"].append(cell)
        print(f"done {alpha}", flush=True)
    tag = "" if (SYS == "sys17" and NVB == 200_000 and NG == 20_000) else f"_smoke_{SYS}"
    json.dump(out, open(f"results/her_split{tag}.json", "w"), indent=1)
    report(out, f"results/her_split{tag}.txt")


def report(out, path):
    L = [f"# Hyper-Erlang 重ね合わせ: (i) N で構造化 / (ii) (N1,N2) で構造化 / (iii) 成分ごとに独立 ({out['sys']}, K={out['K']}; VB 標本 {out['n_vb']}, Gibbs {out['n_gibbs']}×2)",
         "列: (i) | (ii) | (iii) | Gibbs(2本合計) | Gibbs1 | Gibbs2 | (i)−G | (ii)−G | (iii)−G"]
    for c in out["cells"]:
        L.append(f"\n## shapes {c['alpha']}  bound (i) {c['bound']['i']:.4f} (ii) {c['bound']['ii']:.4f} (iii) {c['bound']['iii']:.4f}  "
                 f"time (i) {c['i_time']:.1f}s (ii) {c['ii_time']:.1f}s (iii) {c['iii_time']:.1f}s Gibbs {c['g1_time']:.0f}+{c['g2_time']:.0f}s")
        L.append(f"  diag {json.dumps(c['diag'])}")
        src = [c["i"], c["ii"], c["iii"], c["gibbs"], c["gibbs1"], c["gibbs2"]]
        def row(name, key, sub):
            v = [x[key][sub] for x in src]
            v += [v[0] - v[3], v[1] - v[3], v[2] - v[3]]
            L.append(f"  {name:<20}" + " | ".join(f"{x:.4f}" for x in v))
        for sub in ("mean", "sd"):
            row(f"pi1 {sub}", "pi1", sub)
        for sub in ("mean", "sd", "p0", "q995"):
            row(f"N-K {sub}", "resid", sub)
        L.append(f"  {'E[R_k]':<20}" + " | ".join("-" if x["ERk"] is None else np.array2string(np.array(x["ERk"]), precision=4) for x in src))
        for f in UFRAC:
            for sub in ("mean", "q005", "q50", "q995"):
                row(f"R({f}te) {sub}", f"R{f}", sub)
        for sub in ("mean", "sd"):
            row(f"omega {sub}", "omega", sub)
        for k in ("beta_mean", "beta_sd"):
            L.append(f"  {k:<20}" + " | ".join(np.array2string(np.array(x[k]), precision=4) for x in src))
    open(path, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        check()
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else "sys17", int(sys.argv[2]) if len(sys.argv) > 2 else 200_000,
             int(sys.argv[3]) if len(sys.argv) > 3 else 20_000)
