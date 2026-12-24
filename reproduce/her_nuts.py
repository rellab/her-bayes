"""基準を NUTS にそろえる (EXPERIMENT_PLAN_her_nuts.md)。<vb-nuts python> her_nuts.py fix|synth|new N, many, smoke"""
import json, os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import numpy as np
import jax; jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp, numpyro, numpyro.distributions as D
from numpyro.infer import MCMC, NUTS
from numpyro.diagnostics import summary
import her_between as b, her_ref as r, her_robust as h
from her_std import load


def nuts(t, al, bp, seed):
    a = jnp.array(al, float); K = len(t); T = jnp.array(t)
    def model():
        be = numpyro.sample("beta", D.Gamma(jnp.array(bp[0]), jnp.array(bp[1])).to_event(1)); pi = numpyro.sample("pi", D.Dirichlet(jnp.ones(len(al))))
        ls = numpyro.sample("logS", D.ImproperUniform(D.constraints.real, (), ()))          # p(S) = 1/S
        lf = jax.scipy.special.logsumexp(jnp.log(pi) + D.Gamma(a, be).log_prob(T[:, None]), axis=1)
        numpyro.factor("lik", K * ls + lf.sum() - jnp.exp(ls) * (pi * jax.scipy.special.gammainc(a, be)).sum())
    k = MCMC(NUTS(model, target_accept_prob=.95), num_warmup=2000, num_samples=5000, num_chains=4, chain_method="sequential", progress_bar=False)
    t0 = time.perf_counter(); k.run(jax.random.PRNGKey(seed)); z = {n: np.asarray(v) for n, v in k.get_samples(True).items()}; el = time.perf_counter() - t0
    q = summary(z); x = {n: v.reshape((-1,) + v.shape[2:]) for n, v in z.items()}
    return np.exp(x["logS"])[:, None] * x["pi"], x["beta"], dict(time=el, rhat=float(max(np.max(v["r_hat"]) for v in q.values())), ess=float(min(np.min(v["n_eff"]) for v in q.values())), div=int(k.get_extra_fields()["diverging"].sum()))


def one(t, end, y, al, pr, seed, Rtrue=None):
    try: w, be, i = nuts(t, al, r.bprior(al, 1.0, *h.PR[pr]), seed); return dict(h.sc(w, be, al, None, len(t), {"all": (end, y)}, np.random.default_rng(seed), Rtrue), **i)
    except Exception as e: return dict(err=f"{type(e).__name__} {e}"[:300])


def real(a, shapes, prs):
    (sy, fr), t0 = a, time.time(); t, end, y = load(sy, fr); s0 = 800000 + 1000 * b.SYS.index(sy) + int(100 * fr)
    return dict(sys=sy, frac=fr, K=len(t), y=y, fix={p: {str(al): one(t, end, y, al, p, s0 + 10 * i + len(al) + al[-1]) for al in shapes} for i, p in enumerate(prs)})


def fix(a): return real(a, ([1, 2], [1, 4]), list(h.PR))
def many(a): return real(a, ([1, 2, 4], [1, 2, 4, 8]), ["main"])


def syn(a):
    c, j = a
    if c in h.NEW: x, al = h.newdata(c, j); prs = ["main"]
    else: x = b.simulate(c, np.random.default_rng(50000 + 1000 * int(c[1]) + j)); al = [1, 4] if c == "S2" else [1, 2]; prs = list(h.PR)
    t = x[x <= .8]; y = int(((x > .8) & (x <= 2)).sum()); R = len(x) - len(t)
    return dict(sc=c, j=j, K=len(t), y=y, Rtrue=R, fix={p: {str(al): one(t / .8, 2.5, y, al, p, 900000 + 10000 * int(c[1]) + 10 * j + i, R)} for i, p in enumerate(prs)})


RC = [(y, f) for y in b.SYS for f in (.3, .5, .7)]
JOBS = {"fix": (fix, RC), "many": (many, RC), "synth": (syn, [(c, j) for c in ("S1", "S2", "S3") for j in range(200)]), "new": (syn, [(c, j) for c in h.NEW for j in range(100)])}
if __name__ == "__main__":
    k = sys.argv[1]
    if k == "smoke":
        for c in ("S1", "S4", "S5", "S6"): print(syn((c, 5000)), flush=True)          # 本番に無い番号
        sys.exit()
    fn, J = JOBS[k]; p = f"results/her_nuts_{k}.jsonl"; assert not os.path.exists(p); t0 = time.time()
    def put(o, i): fo.write(json.dumps(o) + "\n"); fo.flush(); print(i + 1, len(J), round(time.time() - t0), flush=True)
    with open(p, "w") as fo:
        if k == "many":
            for i, a in enumerate(J): put(fn(a), i)
        else:
            import multiprocessing as mp
            with mp.get_context("spawn").Pool(int(sys.argv[2]), maxtasksperchild=20) as P:
                for i, o in enumerate(P.imap_unordered(fn, J)): put(o, i)
