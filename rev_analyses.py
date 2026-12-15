"""Revision analyses that do not involve a neural network. Each step_* returns a JSON-serialisable dict.
Depends on pipeline.py (release v1.1.0, unchanged) and rev_data.py."""
import numpy as np, pandas as pd, itertools, warnings
from numpy.random import default_rng
from scipy import stats
import scipy.special as sp
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.metrics import roc_auc_score, average_precision_score
import pipeline as P
warnings.filterwarnings("ignore")

CART = ["OA_cartilage_114007", "OA_cartilage_117999", "OA_cartilage_57218"]
SYN = ["OA_synovium_55235", "OA_synovium_55457"]
ALL8 = CART + ["OA_synovium_55235", "OA_synovium_55457", "RA_synovium_55235", "RA_synovium_55457", "AD_brain_5281"]
GROUPED = {"OA_cartilage_57218", "AD_brain_5281"}
r2f = P.point_biserial_r2

# ------------------------------------------------------------------ helpers
def tci(a):
    a = np.asarray(a, float); m = a.mean(); n = len(a)
    h = stats.t.ppf(0.975, n - 1) * a.std(ddof=1) / n ** 0.5 if n > 1 else 0.0
    return [float(m), float(m - h), float(m + h)]

def dist(a):
    a = np.asarray(a, float)
    return dict(mean=float(a.mean()), sd=float(a.std(ddof=1)), p2_5=float(np.percentile(a, 2.5)),
                p97_5=float(np.percentile(a, 97.5)), min=float(a.min()), max=float(a.max()), n=int(len(a)))

def resid(M, C):
    """Residuals of the columns of M after least-squares regression on C (intercept added)."""
    A = np.column_stack([np.ones(len(C)), C]); Q, _ = np.linalg.qr(A); return M - Q @ (Q.T @ M)

def partial_r2(X, y, C):
    """Squared partial correlation of each gene with y given covariates C."""
    Xr = resid(X, C); yr = resid(y.astype(float)[:, None], C)[:, 0]
    num = (Xr * yr[:, None]).sum(0); den = np.sqrt((Xr ** 2).sum(0) * (yr ** 2).sum())
    r = np.divide(num, den, out=np.zeros_like(num), where=den > 1e-12); return r ** 2

def covars(d, names):
    cols = []
    for n in names:
        if n == "region": cols.append(pd.get_dummies(d["region"], drop_first=True).values.astype(float))
        elif n == "group": cols.append(pd.get_dummies(d["group"], drop_first=True).values.astype(float))
        else: cols.append(np.asarray(d[n], float)[:, None])
    return np.column_stack(cols)

def summ(r2, idx):
    v = r2[idx]; q95 = np.quantile(r2, 0.95)
    return dict(median=float(np.median(v)), mean=float(v.mean()), q75=float(np.quantile(v, .75)),
                q90=float(np.quantile(v, .90)), prop_gt_q95=float((v > q95).mean()))
SUMK = ["median", "mean", "q75", "q90", "prop_gt_q95"]

def rand_idx(G, k, n, seed=0):
    rng = default_rng(10_000 + seed); return [rng.choice(G, k, replace=False) for _ in range(n)]

def topk(score, k=100): return np.argsort(score)[::-1][:k]
def sel_de(X, y, k=100): return topk(P.f_oneway_vec(X, y)[0], k)
def sel_hv(X, y=None, k=100): return topk(X.var(0), k)

def common(D, keys):
    S = sorted(set.intersection(*[set(D[k]["genes"]) for k in keys])); out = {}
    for k in keys:
        pos = {g: i for i, g in enumerate(D[k]["genes"])}; col = [pos[g] for g in S]
        out[k] = dict(D[k]); out[k]["X"] = D[k]["X"][:, col]; out[k]["genes"] = np.array(S)
    return out

def splits(d, key, grouped, n_splits=5, n_repeats=5, seed=0):
    X, y = d["X"], d["y"]
    if grouped and key in GROUPED:
        out = []
        for r in range(n_repeats):
            out += list(StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + r).split(X, y, d["group"]))
        return out
    return list(RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed).split(X, y))

def cv_auc(X, y, sp_, idx=None, fn=None, k=100, clf="lr"):
    aucs = []
    for tr, te in sp_:
        if len(set(y[te])) < 2: continue
        ii = fn(X[tr], y[tr], k) if fn is not None else idx
        if clf == "lr": m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        elif clf == "svm": m = make_pipeline(StandardScaler(), LinearSVC(C=1.0, max_iter=5000))
        else: m = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=2)
        m.fit(X[tr][:, ii], y[tr])
        s = m.decision_function(X[te][:, ii]) if clf != "rf" else m.predict_proba(X[te][:, ii])[:, 1]
        aucs.append(roc_auc_score(y[te], s))
    return float(np.mean(aucs)), float(np.std(aucs))

# ------------------------------------------------------------------ S1 moderated t
def moderated_fixed(X, y):
    """Moderated t with the prior degrees of freedom d0 solving trigamma(d0/2) = evar (Smyth 2004), as in limma::eBayes (trend = FALSE, robust = FALSE)."""
    from scipy.optimize import brentq
    g1, g0 = X[y == 1], X[y == 0]; n1, n0 = len(g1), len(g0); df = n1 + n0 - 2
    s2 = np.clip(((n1 - 1) * g1.var(0, ddof=1) + (n0 - 1) * g0.var(0, ddof=1)) / df, 1e-12, None)
    s2f = np.maximum(s2, 1e-5 * np.median(s2))      # limma (fitFDist) floors very small variances when estimating the prior
    e = np.log(s2f) - sp.digamma(df / 2) + np.log(df / 2); emean = e.mean(); evar = e.var(ddof=1) - sp.polygamma(1, df / 2)
    if evar <= 0: d0 = np.inf; s0 = np.exp(emean); st = np.full_like(s2, s0); dft = 1e6
    else:
        d0 = brentq(lambda d: sp.polygamma(1, d / 2) - evar, 1e-3, 1e6)
        s0 = np.exp(emean + sp.digamma(d0 / 2) - np.log(d0 / 2)); st = (d0 * s0 + df * s2) / (d0 + df); dft = d0 + df
    t = (g1.mean(0) - g0.mean(0)) / np.sqrt(st * (1 / n1 + 1 / n0)); p = 2 * stats.t.sf(np.abs(t), dft)
    return t, p, P.bh_fdr(p), float(d0)

def step_modt(D):
    out = {}
    for k in CART:
        X, y = D[k]["X"], D[k]["y"]
        _, _, f_old = P.moderated_ttest(X, y); _, _, f_new, d0 = moderated_fixed(X, y)
        out[k] = dict(pctDE_released=round(100 * float((f_old < .05).mean()), 1), pctDE_corrected=round(100 * float((f_new < .05).mean()), 1),
                      d0_corrected=d0, d0_released=2 * d0)
    return out

# ------------------------------------------------------------------ S2 AUC of random panels, grouped CV
def step_auc(D, n_rand=200):
    out = {}
    for key in ALL8:
        d = D[key]; X, y = d["X"], d["y"]; G = X.shape[1]; res = {}
        for mode in (["grouped", "ungrouped"] if key in GROUPED else ["ungrouped"]):
            sp_ = splits(d, key, mode == "grouped")
            ra = np.array([cv_auc(X, y, sp_, idx=i)[0] for i in rand_idx(G, 100, n_rand)])
            de = cv_auc(X, y, sp_, fn=lambda a, b, k: sel_de(a, b, k)); hv = cv_auc(X, y, sp_, fn=lambda a, b, k: sel_hv(a, k=k))
            res[mode] = dict(random=dist(ra), DE=de[0], DE_sd_folds=de[1], HV=hv[0], HV_sd_folds=hv[1],
                             DE_pct_in_random=float((ra < de[0]).mean() * 100), HV_pct_in_random=float((ra < hv[0]).mean() * 100),
                             random_seed0_original=cv_auc(X, y, sp_, idx=P.sel_random(X, seed=0))[0])
        out[key] = res; print(key, {m: (round(v["DE"], 3), round(v["HV"], 3), round(v["random"]["mean"], 3), round(v["random"]["p2_5"], 3), round(v["random"]["p97_5"], 3)) for m, v in res.items()}, flush=True)
    # Alzheimer: within-region analysis (each donor contributes at most one sample per region)
    d = D["AD_brain_5281"]; reg = {}
    for r in sorted(set(d["region"])):
        m = d["region"] == r; X, y = d["X"][m], d["y"][m]
        sp_ = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0).split(X, y))
        ra = np.array([cv_auc(X, y, sp_, idx=i)[0] for i in rand_idx(X.shape[1], 100, 20)])
        r2 = r2f(X, y); rd = [float(np.median(r2[i])) for i in rand_idx(X.shape[1], 100, 1000)]
        reg[r] = dict(n_case=int(y.sum()), n_ctrl=int((y == 0).sum()), random=dist(ra), DE=cv_auc(X, y, sp_, fn=lambda a, b, k: sel_de(a, b, k))[0],
                      HV=cv_auc(X, y, sp_, fn=lambda a, b, k: sel_hv(a, k=k))[0], DAV_DE=float(np.median(r2[sel_de(X, y)])),
                      DAV_HV=float(np.median(r2[sel_hv(X)])), DAV_random=float(np.mean(rd)))
        print(" region", r, round(reg[r]["DE"], 3), round(reg[r]["random"]["mean"], 3), flush=True)
    out["AD_by_region"] = reg
    return out

# ------------------------------------------------------------------ S3 alternative summaries and panel size
def step_summaries(D, n_rand=1000, sizes=(25, 50, 100, 200, 500)):
    out = {"in_sample": {}, "transfer": {}, "auc_by_size": {}}
    for key in ALL8:
        X, y = D[key]["X"], D[key]["y"]; r2 = r2f(X, y); G = X.shape[1]; F = P.f_oneway_vec(X, y)[0]; v = X.var(0); o = {}
        for k in sizes:
            rs = [summ(r2, i) for i in rand_idx(G, k, n_rand)]
            o[k] = dict(DE=summ(r2, topk(F, k)), HV=summ(r2, topk(v, k)), Random={s: float(np.mean([r[s] for r in rs])) for s in SUMK})
        out["in_sample"][key] = o
    for tag, keys in (("cartilage", CART), ("synovium", SYN)):
        C = common(D, keys); G = C[keys[0]]["X"].shape[1]; o = {}
        r2 = {k: r2f(C[k]["X"], C[k]["y"]) for k in keys}
        for k in sizes:
            res = {}
            for name, fn in (("DE", lambda d: topk(P.f_oneway_vec(d["X"], d["y"])[0], k)), ("HV", lambda d: topk(d["X"].var(0), k))):
                ins, cr = [], []
                for a in keys:
                    idx = fn(C[a]); ins.append(summ(r2[a], idx))
                    cr += [summ(r2[b], idx) for b in keys if b != a]
                res[name] = dict(in_sample={s: float(np.mean([x[s] for x in ins])) for s in SUMK}, cross={s: float(np.mean([x[s] for x in cr])) for s in SUMK})
            rs = [{s: float(np.mean([summ(r2[a], i)[s] for a in keys])) for s in SUMK} for i in rand_idx(G, k, n_rand)]
            res["Random"] = {s: dist([r[s] for r in rs]) for s in SUMK}
            o[k] = res
        out["transfer"][tag] = o
    for key in ALL8:
        d = D[key]; X, y = d["X"], d["y"]; sp_ = splits(d, key, True, n_repeats=2); o = {}
        for k in sizes:
            ra = [cv_auc(X, y, sp_, idx=i)[0] for i in rand_idx(X.shape[1], k, 10)]
            o[k] = dict(DE=cv_auc(X, y, sp_, fn=lambda a, b, kk: sel_de(a, b, kk), k=k)[0], HV=cv_auc(X, y, sp_, fn=lambda a, b, kk: sel_hv(a, k=kk), k=k)[0],
                        Random_mean=float(np.mean(ra)), Random_min=float(np.min(ra)), Random_max=float(np.max(ra)))
        out["auc_by_size"][key] = o; print("auc_by_size", key, {k: (round(v["DE"], 2), round(v["Random_mean"], 2)) for k, v in o.items()}, flush=True)
    return out

# ------------------------------------------------------------------ S4 covariate-adjusted DAV
COV = {"OA_cartilage_114007": ["age", "male", "platform"], "OA_cartilage_117999": ["age", "male"], "OA_cartilage_57218": ["age", "male"],
       "OA_synovium_55457": ["age", "male"], "RA_synovium_55457": ["age", "male"], "AD_brain_5281": ["age", "male", "region"]}
def step_adjusted(D, n_rand=1000):
    out = {"in_sample": {}, "cartilage_transfer": {}, "covariate_balance": {}}
    for key, cv in COV.items():
        d = D[key]; X, y = d["X"], d["y"]; C = covars(d, cv); G = X.shape[1]
        r2 = r2f(X, y); pr2 = partial_r2(X, y, C); de = sel_de(X, y); ri = rand_idx(G, 100, n_rand)
        yr = resid(y.astype(float)[:, None], C)[:, 0]
        out["in_sample"][key] = dict(covariates=cv, label_var_explained_by_covariates=float(1 - yr.var() / y.astype(float).var()),
            DE_unadj=float(np.median(r2[de])), DE_adj=float(np.median(pr2[de])), DE_adjsel_adj=float(np.median(pr2[topk(pr2)])),
            Random_unadj=float(np.mean([np.median(r2[i]) for i in ri])), Random_adj=float(np.mean([np.median(pr2[i]) for i in ri])))
        out["covariate_balance"][key] = {c: [float(np.mean(np.asarray(d[c], float)[y == 1])), float(np.mean(np.asarray(d[c], float)[y == 0]))] for c in cv if c != "region"}
    C3 = common(D, CART); G = C3[CART[0]]["X"].shape[1]
    r2 = {k: r2f(C3[k]["X"], C3[k]["y"]) for k in CART}; pr2 = {k: partial_r2(C3[k]["X"], C3[k]["y"], covars(C3[k], COV[k])) for k in CART}
    rows = {m: [] for m in ("DE_unadj", "DE_adj_eval", "DEadjsel_adj_eval")}; pairs = []
    for a in CART:
        de = topk(r2[a]); dea = topk(pr2[a])
        for b in CART:
            if a == b: continue
            pairs.append(f"{a.split('_')[-1]}->{b.split('_')[-1]}")
            rows["DE_unadj"].append(float(np.median(r2[b][de]))); rows["DE_adj_eval"].append(float(np.median(pr2[b][de])))
            rows["DEadjsel_adj_eval"].append(float(np.median(pr2[b][dea])))
    ri = rand_idx(G, 100, n_rand)
    out["cartilage_transfer"] = dict(pairs=pairs, per_pair=rows, mean={m: float(np.mean(v)) for m, v in rows.items()},
        in_sample_unadj=float(np.mean([np.median(r2[k][topk(r2[k])]) for k in CART])), in_sample_adj=float(np.mean([np.median(pr2[k][topk(r2[k])]) for k in CART])),
        Random_unadj=dist([np.mean([np.median(r2[k][i]) for k in CART]) for i in ri]), Random_adj=dist([np.mean([np.median(pr2[k][i]) for k in CART]) for i in ri]),
        Random_adj_per_cohort={k: float(np.mean([np.median(pr2[k][i]) for i in ri])) for k in CART},
        Random_unadj_per_cohort={k: float(np.mean([np.median(r2[k][i]) for i in ri])) for k in CART})
    return out

# ------------------------------------------------------------------ S5 GSE57218 by control type (paired / healthy)
def step_strata(D, n_rand=1000):
    C = common(D, CART); d = C["OA_cartilage_57218"]; X, y, st, g = d["X"], d["y"], d["state"], d["group"]
    cnt = pd.Series(g).value_counts(); paired = np.isin(g, cnt[cnt == 2].index) & (st != "Healthy")
    hm = (st == "OA") | (st == "Healthy"); G = X.shape[1]; ri = rand_idx(G, 100, n_rand)
    Xp, yp, gp = X[paired], y[paired], g[paired]
    r2_pair = partial_r2(Xp, yp, pd.get_dummies(gp, drop_first=True).values.astype(float))     # patient as fixed effect
    r2_pair_unpaired = r2f(Xp, yp); r2_h = r2f(X[hm], y[hm]); r2_all = r2f(X, y)
    ev = {"paired_OA_vs_preserved(patient-adjusted)": r2_pair, "OA_vs_preserved(unpaired)": r2_pair_unpaired, "OA_vs_healthy": r2_h, "original(all controls)": r2_all}
    out = dict(n_pairs=int(paired.sum() // 2), n_healthy=int((st == "Healthy").sum()), n_OA=int((st == "OA").sum()), evaluation={})
    src = {k: sel_de(C[k]["X"], C[k]["y"]) for k in CART[:2]}
    for name, r in ev.items():
        out["evaluation"][name] = dict(in_stratum_DE=float(np.median(r[topk(r)])), original_DE_panel=float(np.median(r[sel_de(X, y)])),
            from_114007=float(np.median(r[src[CART[0]]])), from_117999=float(np.median(r[src[CART[1]]])), random=dist([np.median(r[i]) for i in ri]),
            n_random_below_114007=int(sum(np.median(r[i]) < np.median(r[src[CART[0]]]) for i in ri)), n_random_below_117999=int(sum(np.median(r[i]) < np.median(r[src[CART[1]]]) for i in ri)))
    out["reverse"] = {}
    for name, r in (("paired_panel", r2_pair), ("healthy_panel", r2_h), ("original_panel", r2_all)):
        idx = topk(r); out["reverse"][name] = {k.split("_")[-1]: float(np.median(r2f(C[k]["X"], C[k]["y"])[idx])) for k in CART[:2]}
    out["reverse"]["random"] = {k.split("_")[-1]: float(np.mean([np.median(r2f(C[k]["X"], C[k]["y"])[i]) for i in ri])) for k in CART[:2]}
    return out

# ------------------------------------------------------------------ S6 model transfer vs re-fitted AUC
def step_modeltransfer(D, n_rand=1000, n_rand_refit=20):
    out = {}
    z = lambda X: (X - X.mean(0)) / (X.std(0) + 1e-9)
    for tag, keys in (("cartilage", CART), ("synovium", SYN)):
        C = common(D, keys); G = C[keys[0]]["X"].shape[1]; Z = {k: z(C[k]["X"]) for k in keys}; rows = []
        ri = rand_idx(G, 100, n_rand)
        def mt(a, b, idx):
            m = LogisticRegression(max_iter=2000).fit(Z[a][:, idx], C[a]["y"]); return roc_auc_score(C[b]["y"], m.decision_function(Z[b][:, idx]))
        for a in keys:
            pan = {"DE": sel_de(C[a]["X"], C[a]["y"]), "HV": sel_hv(C[a]["X"]), "PCA": P.sel_pca(C[a]["X"])}
            for b in keys:
                if a == b: continue
                sp_ = splits(C[b], b, True); r2b = r2f(C[b]["X"], C[b]["y"])
                rt = np.array([mt(a, b, i) for i in ri]); rr = np.array([cv_auc(C[b]["X"], C[b]["y"], sp_, idx=i)[0] for i in ri[:n_rand_refit]])
                row = dict(source=a, target=b, random_transfer=dist(rt), random_refit=dist(rr))
                for n, idx in pan.items():
                    row[n] = dict(transfer_auc=float(mt(a, b, idx)), refit_auc=cv_auc(C[b]["X"], C[b]["y"], sp_, idx=idx)[0], cross_dav=float(np.median(r2b[idx])),
                                  transfer_pct_in_random=float((rt < mt(a, b, idx)).mean() * 100))
                rows.append(row); print(tag, a[-6:], "->", b[-6:], {n: (round(row[n]["transfer_auc"], 3), round(row[n]["refit_auc"], 3)) for n in pan}, "rand", round(rt.mean(), 3), round(rr.mean(), 3), flush=True)
        mean = {n: {q: float(np.mean([r[n][q] for r in rows])) for q in ("transfer_auc", "refit_auc", "cross_dav")} for n in ("DE", "HV", "PCA")}
        mean["Random"] = dict(transfer_auc=float(np.mean([r["random_transfer"]["mean"] for r in rows])), refit_auc=float(np.mean([r["random_refit"]["mean"] for r in rows])),
                              transfer_sd=float(np.mean([r["random_transfer"]["sd"] for r in rows])))
        out[tag] = dict(pairs=rows, mean=mean)
    return out

# ------------------------------------------------------------------ S7 leave-one-cohort-out, redesigned
def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); r = p[o] * n / np.arange(1, n + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]; out = np.empty(n); out[o] = np.clip(r, 0, 1); return out

def tstat(X, y):
    g1, g0 = X[y == 1], X[y == 0]; n1, n0 = len(g1), len(g0)
    s2 = ((n1 - 1) * g1.var(0, ddof=1) + (n0 - 1) * g0.var(0, ddof=1)) / (n1 + n0 - 2)
    return (g1.mean(0) - g0.mean(0)) / np.sqrt(np.clip(s2, 1e-12, None) * (1 / n1 + 1 / n0))

def relieff(X, y, k=10):
    """ReliefF (binary classes, Manhattan distance on range-scaled features, k nearest hits and misses)."""
    rng_ = X.max(0) - X.min(0); Xs = (X - X.min(0)) / np.where(rng_ > 0, rng_, 1); n = len(y); W = np.zeros(X.shape[1])
    Dm = np.abs(Xs[:, None, :] - Xs[None, :, :]).sum(2) if n * n * X.shape[1] < 2e8 else np.array([[np.abs(Xs[i] - Xs[j]).sum() for j in range(n)] for i in range(n)])
    for i in range(n):
        same = np.where((y == y[i]) & (np.arange(n) != i))[0]; diff = np.where(y != y[i])[0]
        h = same[np.argsort(Dm[i, same])[:k]]; m = diff[np.argsort(Dm[i, diff])[:k]]
        W += np.abs(Xs[m] - Xs[i]).mean(0) - np.abs(Xs[h] - Xs[i]).mean(0)
    return W / n

def rfe_score(X, y, k=100, step=0.1):
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-9)
    r = RFE(LinearSVC(C=0.01, max_iter=5000), n_features_to_select=k, step=step).fit(Xs, y)
    s = -r.ranking_.astype(float); s[r.support_] = 1 + np.abs(r.estimator_.coef_[0]) / (np.abs(r.estimator_.coef_[0]).max() + 1e-12)
    return s

def step_loco(D, n_rand=10000):
    C = common(D, CART); G = C[CART[0]]["X"].shape[1]; z = lambda X: (X - X.mean(0)) / (X.std(0) + 1e-9)
    r2 = {k: r2f(C[k]["X"], C[k]["y"]) for k in CART}; F = {k: P.f_oneway_vec(C[k]["X"], C[k]["y"])[0] for k in CART}
    T = {k: tstat(C[k]["X"], C[k]["y"]) for k in CART}; n = {k: len(C[k]["y"]) for k in CART}
    rk = {k: np.argsort(np.argsort(F[k])) for k in CART}
    RF = {k: rfe_score(C[k]["X"], C[k]["y"]) for k in CART}; RL = {k: relieff(C[k]["X"], C[k]["y"]) for k in CART}
    single = {"DE_single": lambda k: topk(F[k]), "HighVar_single": lambda k: topk(C[k]["X"].var(0)), "RFE_single": lambda k: topk(RF[k]), "ReliefF_single": lambda k: topk(RL[k])}
    rows = {m: [] for m in list(single) + ["ConsensusDE", "ConsensusDE_direction", "PooledDE", "MetaStouffer"]}; labels = {m: [] for m in rows}; conc = []
    for held in CART:
        tr = [k for k in CART if k != held]; r = r2[held]
        for m, fn in single.items():
            for s in tr: rows[m].append(summ(r, fn(s))); labels[m].append(f"{s[-6:]}->{held[-6:]}")
        cons = topk(np.minimum(rk[tr[0]], rk[tr[1]])); rows["ConsensusDE"].append(summ(r, cons)); labels["ConsensusDE"].append(held[-6:])
        same = np.sign(T[tr[0]]) == np.sign(T[tr[1]])
        cd = topk(np.where(same, np.minimum(rk[tr[0]], rk[tr[1]]), -1)); rows["ConsensusDE_direction"].append(summ(r, cd)); labels["ConsensusDE_direction"].append(held[-6:])
        Xp = np.vstack([z(C[k]["X"]) for k in tr]); yp = np.concatenate([C[k]["y"] for k in tr])
        cohort = np.concatenate([[i] * n[k] for i, k in enumerate(tr)]).astype(float)[:, None]
        rows["PooledDE"].append(summ(r, topk(partial_r2(Xp, yp, cohort)))); labels["PooledDE"].append(held[-6:])
        dfs = [n[k] - 2 for k in tr]; Z = [np.sign(T[k]) * stats.norm.isf(stats.t.sf(np.abs(T[k]), df) ) for k, df in zip(tr, dfs)]
        w = [np.sqrt(n[k]) for k in tr]; zs = (w[0] * Z[0] + w[1] * Z[1]) / np.sqrt(w[0] ** 2 + w[1] ** 2)
        rows["MetaStouffer"].append(summ(r, topk(np.abs(zs)))); labels["MetaStouffer"].append(held[-6:])
        conc.append(dict(held=held, consensus_same_sign_in_training=float(same[cons].mean()),
                         consensus_concordant_also_in_heldout=float((np.sign(T[held][cons][same[cons]]) == np.sign(T[tr[0]][cons][same[cons]])).mean()),
                         n_opposite_sign=int((~same[cons]).sum())))
    ri = rand_idx(G, 100, n_rand); out = {"per_fold_labels": labels, "direction": conc, "by_summary": {}}
    for s in ("median", "mean", "prop_gt_q95"):
        q95 = {k: np.quantile(r2[k], .95) for k in CART}
        f = {"median": lambda v, k: np.median(v), "mean": lambda v, k: v.mean(), "prop_gt_q95": lambda v, k: (v > q95[k]).mean()}[s]
        pm = np.array([np.mean([f(r2[k][i], k) for k in CART]) for i in ri])
        meth = {m: float(np.mean([x[s] for x in v])) for m, v in rows.items()}
        pv = {m: float((1 + (pm >= v).sum()) / (n_rand + 1)) for m, v in meth.items()}; adj = dict(zip(pv, bh(list(pv.values()))))
        out["by_summary"][s] = dict(random=dist(pm), methods={m: dict(mean=meth[m], per_fold=[float(x[s]) for x in rows[m]], range=[float(min(x[s] for x in rows[m])), float(max(x[s] for x in rows[m]))],
                                    diff_from_random_mean=meth[m] - float(pm.mean()), pct_random_below=float((pm < meth[m]).mean() * 100), p_emp=pv[m], p_BH=float(adj[m])) for m in rows})
    # original design (first training cohort only) with the enlarged reference, six original-style methods are not reproducible without the deep selectors
    out["random_per_cohort_median"] = {k: float(np.mean([np.median(r2[k][i]) for i in ri[:1000]])) for k in CART}
    # overlap and direction of single-cohort DE panels
    ov = []
    for tag, keys in (("cartilage", CART), ("synovium", SYN)):
        Cc = common(D, keys); pan = {k: sel_de(Cc[k]["X"], Cc[k]["y"]) for k in keys}; Tt = {k: tstat(Cc[k]["X"], Cc[k]["y"]) for k in keys}
        for a, b in itertools.combinations(keys, 2):
            sh = len(set(pan[a]) & set(pan[b]))
            ov.append(dict(tissue=tag, a=a, b=b, shared=sh, jaccard=sh / (200 - sh), sign_agree_a_panel_in_b=float((np.sign(Tt[a][pan[a]]) == np.sign(Tt[b][pan[a]])).mean()),
                           sign_agree_b_panel_in_a=float((np.sign(Tt[a][pan[b]]) == np.sign(Tt[b][pan[b]])).mean()), expected_shared_random=100 * 100 / len(Tt[a])))
    out["overlap"] = ov
    return out

def step_transfer_ref(D, n_rand=10000):
    """Cross-cohort transfer (Table S5) with the enlarged random reference, plus RFE and ReliefF."""
    out = {}
    for tag, keys in (("cartilage", CART), ("synovium", SYN)):
        C = common(D, keys); G = C[keys[0]]["X"].shape[1]; r2 = {k: r2f(C[k]["X"], C[k]["y"]) for k in keys}
        pm = np.array([np.mean([np.median(r2[k][i]) for k in keys]) for i in rand_idx(G, 100, n_rand)]); res = {}
        sel = {"DE": lambda d: sel_de(d["X"], d["y"]), "HV": lambda d: sel_hv(d["X"]), "PCA": lambda d: P.sel_pca(d["X"]),
               "RFE": lambda d: topk(rfe_score(d["X"], d["y"])), "ReliefF": lambda d: topk(relieff(d["X"], d["y"]))}
        for m, fn in sel.items():
            ins, cr = [], []
            for a in keys:
                idx = fn(C[a]); ins.append(float(np.median(r2[a][idx]))); cr += [float(np.median(r2[b][idx])) for b in keys if b != a]
            res[m] = dict(in_sample=float(np.mean(ins)), cross=float(np.mean(cr)), cross_per_pair=cr, pct_random_below=float((pm < np.mean(cr)).mean() * 100),
                          p_emp=float((1 + (pm >= np.mean(cr)).sum()) / (n_rand + 1)))
        out[tag] = dict(random=dist(pm), methods=res)
    return out

# ------------------------------------------------------------------ S8 split-half, subject-aware, stability
def step_splithalf(D, n_splits=40):
    C = common(D, CART); out = {}
    for key in CART:
        d = C[key]; X, y, g = d["X"], d["y"], d["group"]; res = {}
        for mode in (["class_stratified", "participant_level"] if key in GROUPED else ["class_stratified"]):
            vals, rv, pans = [], [], []
            for s in range(n_splits):
                rng = default_rng(s)
                if mode == "class_stratified":
                    A = []
                    for cls in (0, 1):
                        ix = np.where(y == cls)[0].copy(); rng.shuffle(ix); A += list(ix[:len(ix) // 2])
                    A = np.array(sorted(A))
                else:   # split participants; paired patients and healthy donors are halved separately
                    cnt = pd.Series(g).value_counts(); ga = []
                    for grp in (cnt[cnt == 2].index.values, cnt[cnt == 1].index.values):
                        grp = np.array(sorted(grp)); rng.shuffle(grp); ga += list(grp[:len(grp) // 2])
                    A = np.where(np.isin(g, ga))[0]
                B = np.setdiff1d(np.arange(len(y)), A); r2B = r2f(X[B], y[B]); idx = sel_de(X[A], y[A])
                vals.append(float(np.median(r2B[idx]))); rv.append(float(np.median(r2B[P.sel_random(X, seed=s)]))); pans.append(set(idx.tolist()))
            jac = [len(a & b) / len(a | b) for a, b in itertools.combinations(pans, 2)]
            freq = pd.Series([i for p in pans for i in p]).value_counts() / n_splits
            res[mode] = dict(dav=tci(vals), random=tci(rv), jaccard_mean=float(np.mean(jac)), mean_shared_genes=float(np.mean([len(a & b) for a, b in itertools.combinations(pans, 2)])),
                             n_genes_in_half_or_more_splits=int((freq >= .5).sum()), n_genes_ever_selected=int(len(freq)),
                             full_cohort_panel_recovered=float(np.mean([len(p & set(sel_de(X, y).tolist())) for p in pans])))
        out[key] = res
    return out

# ------------------------------------------------------------------ S9 semi-synthetic: checks, scenarios, RFE and ReliefF
def make_v2(Xbg, G=0, n_case=20, n_ctrl=20, n_true=50, n_conf=50, log2fc=1.0, conf_amp=2.0, conf_corr=0.0, seed=0):
    """Generator of release v1.1.0 (run_all.make_v2), returning in addition the latent confounder f."""
    rng = default_rng(seed)
    if G and G < Xbg.shape[1]: gsub = rng.choice(Xbg.shape[1], G, replace=False); B = Xbg[:, gsub]
    else: B = Xbg; G = Xbg.shape[1]
    idx = rng.integers(0, B.shape[0], n_case + n_ctrl)
    X = B[idx].astype(float).copy() + rng.normal(0, B.std(0) * 0.1 + 1e-6, (n_case + n_ctrl, G))
    y = np.array([1] * n_case + [0] * n_ctrl)
    perm = rng.permutation(G); true = perm[:n_true]; cg = perm[n_true:n_true + n_conf]
    X[np.ix_(y == 1, true)] += log2fc
    ys = (y - y.mean()) / (y.std() + 1e-9)
    f = conf_corr * ys + np.sqrt(max(1 - conf_corr ** 2, 0)) * rng.normal(size=len(y))
    X[:, cg] += np.outer(f, rng.normal(size=n_conf) * conf_amp)
    tm = np.zeros(G, bool); tm[true] = True; cm = np.zeros(G, bool); cm[cg] = True
    return X, y, (f > np.median(f)).astype(int), tm, cm, f

def scenario(Xbg, name, seed, G=3000):
    """Disease signal variants; background, confounder programme and gene sets are those of the base generator (rho = 0, amplitude 2)."""
    X, y, conf, tm, cm, f = make_v2(Xbg, G=G, log2fc=0.0, conf_amp=2.0, conf_corr=0.0, seed=seed)
    rng = default_rng(50_000 + seed); t = np.where(tm)[0]; case = y == 1
    if name == "fixed": X[np.ix_(case, t)] += 1.0
    elif name == "heterogeneous": X[np.ix_(case, t)] += rng.uniform(0.25, 1.75, len(t))            # mean log2FC 1.0
    elif name == "bidirectional": X[np.ix_(case, t)] += np.where(np.arange(len(t)) % 2 == 0, 1.0, -1.0)
    elif name == "correlated_programme":                                                             # shared latent factor: mean shift w, within-group co-variation 0.5 w
        w = rng.uniform(0.5, 1.5, len(t)); lat = case.astype(float) + rng.normal(0, 0.5, len(y)); X[:, t] += np.outer(lat, w)
    return X, y, tm, cm

SYN_METH = {"SupervisedDE": lambda X, y, s: P.f_oneway_vec(X, y)[0], "HighVar": lambda X, y, s: X.var(0),
            "PCA": lambda X, y, s: np.abs(np.linalg.svd((X - X.mean(0)) / (X.std(0) + 1e-9), full_matrices=False)[2][:10]).max(0),
            "Random": lambda X, y, s: default_rng(s).random(X.shape[1]), "RFE": lambda X, y, s: rfe_score(X, y), "ReliefF": lambda X, y, s: relieff(X, y)}

def step_synth(D, seeds=10, G=3000):
    d = D["OA_cartilage_114007"]; Xbg = d["X"][d["y"] == 0]; out = {}
    out["scale"] = dict(min=float(d["X"].min()), max=float(d["X"].max()), frac_negative=float((d["X"] < 0).mean()), frac_at_floor_controls=float((Xbg == Xbg.min()).mean()),
                        frac_genes_floor_in_more_than_half_controls=float(((Xbg == Xbg.min()).mean(0) > .5).mean()))
    A = {m: {} for m in SYN_METH}; real = {}
    for fc in (0.5, 1.0, 1.5):
        res = {m: [] for m in SYN_METH}; rd = []
        for s in range(seeds):
            X, y, conf, tm, cm, f = make_v2(Xbg, G=G, log2fc=fc, conf_amp=2.0, conf_corr=0.0, seed=s)
            X0 = make_v2(Xbg, G=G, log2fc=0.0, conf_amp=2.0, conf_corr=0.0, seed=s)[0]
            rd.append(float((X[y == 1][:, tm].mean(0) - X0[y == 1][:, tm].mean(0)).mean()))
            for m, fn in SYN_METH.items(): res[m].append(average_precision_score(tm, fn(X, y, s)))
        for m in SYN_METH: A[m][fc] = tci(res[m])
        real[fc] = dict(implanted_shift=float(np.mean(rd)))
    out["effect_sweep_tCI"] = A; out["realised_shift"] = real
    B = {};
    for cc in (0.0, 0.4, 0.8):
        rc, rb = [], []; au = {m: [] for m in ("SupervisedDE", "RFE", "ReliefF")}; cn = {m: [] for m in au}
        for s in range(seeds):
            X, y, conf, tm, cm, f = make_v2(Xbg, G=G, log2fc=1.0, conf_amp=3.0, conf_corr=cc, seed=s)
            rc.append(float(np.corrcoef(f, y)[0, 1])); rb.append(float(np.corrcoef(conf, y)[0, 1]))
            for m in au:
                sc = SYN_METH[m](X, y, s); au[m].append(average_precision_score(tm, sc)); cn[m].append(100 * cm[topk(sc)].mean())
        B[cc] = dict(realised_corr_latent=dict(mean=float(np.mean(rc)), min=float(np.min(rc)), max=float(np.max(rc))),
                     realised_phi_binarised=dict(mean=float(np.mean(rb)), min=float(np.min(rb)), max=float(np.max(rb))),
                     auprc={m: tci(v) for m, v in au.items()}, contamination={m: tci(v) for m, v in cn.items()})
    out["confounding_sweep"] = B
    S = {}
    for sc_ in ("fixed", "heterogeneous", "bidirectional", "correlated_programme"):
        res = {m: [] for m in SYN_METH}
        for s in range(seeds):
            X, y, tm, cm = scenario(Xbg, sc_, s, G)
            for m, fn in SYN_METH.items(): res[m].append(average_precision_score(tm, fn(X, y, s)))
        S[sc_] = {m: tci(v) for m, v in res.items()}
    out["scenarios"] = S
    keep = (Xbg == Xbg.min()).mean(0) <= 0.5; Xf = Xbg[:, keep]; Fz = {}
    for fc in (0.5, 1.0, 1.5):
        res = {m: [] for m in ("SupervisedDE", "HighVar", "PCA", "Random")}
        for s in range(seeds):
            X, y, conf, tm, cm, f = make_v2(Xf, G=G, log2fc=fc, conf_amp=2.0, conf_corr=0.0, seed=s)
            for m in res: res[m].append(average_precision_score(tm, SYN_METH[m](X, y, s)))
        Fz[fc] = {m: tci(v) for m, v in res.items()}
    out["expressed_genes_only"] = dict(n_genes_kept=int(keep.sum()), n_genes_total=int(len(keep)), effect_sweep=Fz)
    return out

# ------------------------------------------------------------------ S10 probe level vs gene level
def step_probes(D, data=None, n_rand=1000):
    import os; data = data or os.environ.get("OAC_DATA", "data")
    ann = {}
    for gpl in ("GPL96", "GPL570"):
        import gzip, io
        L = gzip.open(f"{data}/{gpl}.annot.gz", "rt", encoding="latin1").read().splitlines()
        b = next(i for i, l in enumerate(L) if l.startswith("!platform_table_begin")); e = next(i for i, l in enumerate(L) if l.startswith("!platform_table_end"))
        a = pd.read_csv(io.StringIO("\n".join(L[b + 1:e])), sep="\t", dtype=str, usecols=["ID", "Gene symbol"]).set_index("ID")["Gene symbol"]
        ann[gpl] = a
    out = {}; GL = {}
    for key in ALL8[3:]:
        d = D[key]; a = ann["GPL570" if "5281" in key else "GPL96"].reindex(d["genes"]); X, y = d["X"], d["y"]
        un = a.isna().values; multi = a.fillna("").str.contains("///").values; ok = ~un & ~multi
        r2 = r2f(X, y); pan = {"DE": sel_de(X, y), "HV": sel_hv(X), "Random(seed 0)": P.sel_random(X, seed=0)}
        o = dict(n_probes=int(len(a)), n_unannotated=int(un.sum()), n_multi_gene=int(multi.sum()), n_unique_genes_single=int(a[ok].nunique()), panels={})
        for n, idx in pan.items():
            s = a.iloc[idx]; o["panels"][n] = dict(unique_gene_symbols=int(s[ok[idx]].nunique()), unannotated=int(un[idx].sum()), multi_gene=int(multi[idx].sum()))
        df = pd.DataFrame(X[:, ok].T, index=a[ok].values); mean = df.mean(1).values
        best = pd.Series(mean).groupby(df.index.values).idxmax().values; Xg = df.values[best].T; genes = df.index.values[best]
        GL[key] = dict(d); GL[key]["X"] = Xg; GL[key]["genes"] = genes
        r2g = r2f(Xg, y); sp_ = splits(d, key, True); spo = splits(d, key, True)
        o["probe_level"] = dict(DAV_DE=float(np.median(r2[pan["DE"]])), DAV_HV=float(np.median(r2[pan["HV"]])), DAV_random=float(np.mean([np.median(r2[i]) for i in rand_idx(X.shape[1], 100, n_rand)])))
        ra = [cv_auc(Xg, y, sp_, idx=i)[0] for i in rand_idx(Xg.shape[1], 100, 20)]
        o["gene_level"] = dict(n_genes=int(Xg.shape[1]), DAV_DE=float(np.median(r2g[sel_de(Xg, y)])), DAV_HV=float(np.median(r2g[sel_hv(Xg)])),
                               DAV_random=float(np.mean([np.median(r2g[i]) for i in rand_idx(Xg.shape[1], 100, n_rand)])),
                               AUC_DE=cv_auc(Xg, y, sp_, fn=lambda a_, b_, k: sel_de(a_, b_, k))[0], AUC_HV=cv_auc(Xg, y, sp_, fn=lambda a_, b_, k: sel_hv(a_, k=k))[0], AUC_random=dist(ra))
        out[key] = o; print(key, o["panels"], flush=True)
    C = common(GL, SYN); r2 = {k: r2f(C[k]["X"], C[k]["y"]) for k in SYN}; G = C[SYN[0]]["X"].shape[1]
    ins = [float(np.median(r2[k][sel_de(C[k]["X"], C[k]["y"])])) for k in SYN]
    cr = [float(np.median(r2[b][sel_de(C[a]["X"], C[a]["y"])])) for a, b in ((SYN[0], SYN[1]), (SYN[1], SYN[0]))]
    pm = np.array([np.mean([np.median(r2[k][i]) for k in SYN]) for i in rand_idx(G, 100, 10000)])
    out["synovium_transfer_gene_level"] = dict(n_genes=G, DE_in=float(np.mean(ins)), DE_cross=float(np.mean(cr)), random=dist(pm), pct_random_below=float((pm < np.mean(cr)).mean() * 100))
    return out

# ------------------------------------------------------------------ S11 sex (recorded annotation), S12 low-expression filter, S13 redundancy, S14 classifiers
def step_sex(D, n_rand=1000):
    C = common(D, CART); sset = P.load_sexchr_set(); out = {}
    for key in CART:
        d = C[key]; X, y, genes = d["X"], d["y"], d["genes"]; inf = P.infer_sex(X, genes); male = d["male"]
        rs = r2f(X, male); G = X.shape[1]; ri = rand_idx(G, 100, n_rand)
        sp_ = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0).split(X, male))
        pan = {"DE": sel_de(X, y), "HV": sel_hv(X)}; o = dict(n=int(len(y)), agreement_inferred_vs_recorded=int((inf == male).sum()),
            male_cases=int(male[y == 1].sum()), n_cases=int((y == 1).sum()), male_controls=int(male[y == 0].sum()), n_controls=int((y == 0).sum()),
            phi_sex_disease=float(np.corrcoef(male, y)[0, 1]), n_sexchr_genes_present=int(len(sset & set(genes))))
        for n, idx in pan.items():
            o[n] = dict(sexR2_median=float(np.median(rs[idx])), sexR2_max=float(rs[idx].max()), n_sexchr=int(sum(genes[i] in sset for i in idx)), sex_auc=cv_auc(X, male, sp_, idx=idx)[0])
        ra = [cv_auc(X, male, sp_, idx=i)[0] for i in ri[:50]]
        o["Random"] = dict(sexR2_median=dist([np.median(rs[i]) for i in ri]), n_sexchr_mean=float(np.mean([sum(genes[j] in sset for j in i) for i in ri])), sex_auc=dist(ra))
        out[key] = o
    return out

def step_lowexpr(D, n_rand=1000):
    C = common(D, CART); keep = np.ones(C[CART[0]]["X"].shape[1], bool)
    for k in CART: m = C[k]["X"].mean(0); keep &= m > np.quantile(m, .25)
    out = dict(n_before=int(len(keep)), n_after=int(keep.sum()))
    for tag, msk in (("all_genes", np.ones_like(keep)), ("filtered", keep)):
        r2 = {k: r2f(C[k]["X"][:, msk], C[k]["y"]) for k in CART}; ins, cr = [], []
        for a in CART:
            idx = sel_de(C[a]["X"][:, msk], C[a]["y"]); ins.append(np.median(r2[a][idx])); cr += [np.median(r2[b][idx]) for b in CART if b != a]
        pm = [np.mean([np.median(r2[k][i]) for k in CART]) for i in rand_idx(int(msk.sum()), 100, n_rand)]
        out[tag] = dict(DE_in=float(np.mean(ins)), DE_cross=float(np.mean(cr)), random=dist(pm), pct_random_below=float((np.array(pm) < np.mean(cr)).mean() * 100))
    return out

def step_redundancy(D, n_rand=100):
    C = common(D, CART); out = {}
    def mac(X, idx):
        c = np.corrcoef(X[:, idx].T); c = c[np.triu_indices(len(idx), 1)]; return float(np.nanmean(np.abs(c)))
    for k in CART:
        X, y = C[k]["X"], C[k]["y"]
        out[k] = dict(DE=mac(X, sel_de(X, y)), HV=mac(X, sel_hv(X)), Random=float(np.mean([mac(X, i) for i in rand_idx(X.shape[1], 100, n_rand)])))
    return out

def step_classifiers(D, n_rand=20):
    out = {}
    for key in ALL8:
        d = D[key]; X, y = d["X"], d["y"]; sp_ = splits(d, key, True, n_repeats=1); o = {}
        for clf in ("lr", "svm", "rf"):
            ra = [cv_auc(X, y, sp_, idx=i, clf=clf)[0] for i in rand_idx(X.shape[1], 100, n_rand)]
            o[clf] = dict(DE=cv_auc(X, y, sp_, fn=lambda a, b, k: sel_de(a, b, k), clf=clf)[0], Random_mean=float(np.mean(ra)), Random_min=float(np.min(ra)), Random_max=float(np.max(ra)))
        out[key] = o; print(key, {c: (round(v["DE"], 3), round(v["Random_mean"], 3)) for c, v in o.items()}, flush=True)
    return out
