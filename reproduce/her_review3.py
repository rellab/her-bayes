"""3 回目の査読コメントへの確認 E (EXPERIMENT_PLAN_her_review2.md の末尾)。潜在変数からの対数スコアを総和で計算する。<vb-srm> her_review3.py N"""
import os, sys, json, time
import multiprocessing as mp
import numpy as np
from scipy import special
import her_fast as f, her_group as g
from her_review2 import BP, base, obs, binlp, pstep


def lsum(q, lp):
    with np.errstate(divide="ignore"): return float(special.logsumexp(np.log(q) + lp))


def job(k):
    D, end, y = obs(k); al = json.loads(k[3]); a = np.array(al, float); bp = BP(al); K = D.K; o = dict(key=k, K=K, y=y)
    q = g.vb_n(D, al, bp); R = np.asarray(q["R"], float); w = np.asarray(q["p"]) / np.sum(q["p"])
    x = np.exp(q["lx"](f.xr(R))); ab = np.array(bp[0]) + a * x[:, :2]; xi = ab / (np.array(bp[1]) + x[:, 2:]); c = 1 + x[:, :2]
    v = np.exp(special.digamma(c) - special.digamma(c.sum(1, keepdims=True)) + a * (special.digamma(ab) - np.log(ab))) * special.gammaincc(a, xi); p = np.clip((v * pstep(a, xi, end)).sum(1) / v.sum(1), 0, 1)
    o["i"] = dict(ls=lsum(w, binlp(y, R, p)), pge=float(w[R >= y].sum()), Rmax=float(R.max()))
    q = g.vb_indep(D, al, bp); s = np.arange(y + 1.0); L = []; top = 0
    for j, c in enumerate(q["comp"]):
        w = c["qR"] / c["qR"].sum(); rr = np.arange(len(w)); bb = np.exp(np.interp(f.xr(rr), f.xr(q["nd"]), np.log(c["bb"]))); p = pstep(a[j], (bp[0][j] + a[j] * (c["Kk"] + rr)) / bb, end)
        L.append(np.array([lsum(w, binlp(z, rr.astype(float), p)) for z in s])); top += len(w) - 1
    o["iii"] = dict(ls=float(special.logsumexp(L[0] + L[1][::-1])), Rmax=top); return o


if __name__ == "__main__":
    p = "results/her_review3_E.jsonl"; assert not os.path.exists(p); J = list(base()); t0 = time.time()
    with open(p, "w") as fo, mp.get_context("spawn").Pool(int(sys.argv[1])) as P:
        for i, o in enumerate(P.imap_unordered(job, J)): fo.write(json.dumps(o) + "\n"); fo.flush(); print(i + 1, len(J), round(time.time() - t0), flush=True)
