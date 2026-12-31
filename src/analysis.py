"""Calibrate Delta-V severity weights with CISS injury data and apply them to NGSIM conflicts.

Run from anywhere: python src/analysis.py
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
NGSIM = ROOT.parent / "severity-aware-conflict-ranking"
MODES = {"D": "Rear-end", "F": "Same-direction sideswipe/angle", "J": "Crossing/turning",
         "K": "Crossing/turning", "L": "Crossing/turning"}
MODE_ORDER = ["Rear-end", "Same-direction sideswipe/angle", "Crossing/turning"]
CONFLICT_MODE = {"rear-end": "Rear-end", "lane-change": "Same-direction sideswipe/angle",
                 "crossing": "Crossing/turning"}
DECELS = (0, 4, 8)
BOOT = 1000


def load(table):
    return pd.concat([pd.read_csv(glob.glob(str(ROOT / "data" / "ciss" / str(y) / "**" / f"{table}.csv"),
                                            recursive=True)[0], low_memory=False, encoding="latin1")
                      .assign(YEAR=y) for y in range(2017, 2025)], ignore_index=True)


def sample():
    gv, occ = load("GV"), load("OCC")
    flow = [("Vehicle records, 2017-2024", len(gv))]
    gv = gv[gv["BODYCAT"].isin([1, 2, 3, 4, 5, 6])]
    flow.append(("Light vehicles", len(gv)))
    gv = gv[gv["CRASHCONF"].isin(MODES)]
    flow.append(("Rear-end, sideswipe or crossing/turning configuration", len(gv)))
    gv = gv[gv["DVBASIS"].isin([1, 2, 3, 4]) & gv["DVTOTAL"].between(1, 160)]
    flow.append(("Delta-V computed by WinSMASH", len(gv)))
    d = occ.merge(gv[["YEAR", "CASEID", "VEHNO", "DVTOTAL", "CRASHCONF", "PSU", "PSUSTRAT", "RELTOJUNCT"]],
                  on=["YEAR", "CASEID", "VEHNO"], suffixes=("_occ", ""))
    flow.append(("Occupants of those vehicles", len(d)))
    d = d[d["MAIS"].isin(range(7)) | (d["MORTALITY"] == 1)]
    d = d[d["CASEWGT"] > 0]
    flow.append(("Known injury severity and case weight", len(d)))
    mais = d["MAIS"].where(d["MAIS"].isin(range(7)), 0)
    fatal = d["MORTALITY"] == 1
    d = d.assign(mode=d["CRASHCONF"].map(MODES), dv=d["DVTOTAL"].astype(float),
                 mais1=((mais >= 1) | fatal).astype(float), mais2=((mais >= 2) | fatal).astype(float),
                 mais3=((mais >= 3) | fatal).astype(float),
                 age=d["AGE"].where(d["AGE"] < 120), female=(d["SEX"].isin([2, 3, 4, 5, 6])).astype(float),
                 unbelted=(d["BELTUSE"] == 0).astype(float), belt_unknown=(d["BELTUSE"] == 99).astype(float),
                 cluster=d["PSUSTRAT"].astype(int).astype(str) + "-" + d["PSU"].astype(int).astype(str))
    return d.reset_index(drop=True), flow


def design(d, form, covariates=False):
    """Mode-specific intercept and Delta-V slope. form: 'log' (power law) or 'linear'."""
    x = np.log(d["dv"].to_numpy()) if form == "log" else d["dv"].to_numpy() / 10
    cols = [(d["mode"] == m).to_numpy(float) for m in MODE_ORDER]
    cols += [c * x for c in cols]
    if covariates:
        cols += [((d["age"].fillna(d["age"].median()) - 40) / 10).to_numpy(),
                 d["female"].to_numpy(), d["unbelted"].to_numpy(), d["belt_unknown"].to_numpy()]
    return np.column_stack(cols)


def fit(X, y, w, start=None):
    w = w / w.mean()

    def nll(b):
        z = X @ b
        p = 1 / (1 + np.exp(-np.clip(z, -35, 35)))
        return np.sum(w * (np.logaddexp(0, z) - y * z)), X.T @ (w * (p - y))

    r = minimize(nll, np.zeros(X.shape[1]) if start is None else start, jac=True, method="BFGS",
                 options={"gtol": 1e-6, "maxiter": 2000})
    return r.x


def predict(b, dv_kmh, mode, form):
    """Risk for reference occupant (age 40, male, belted). dv = 0 gives zero risk."""
    i = MODE_ORDER.index(mode)
    dv = np.asarray(dv_kmh, float)
    x = np.log(np.maximum(dv, 1e-9)) if form == "log" else dv / 10
    p = 1 / (1 + np.exp(-np.clip(b[i] + b[3 + i] * x, -35, 35)))
    return np.where(dv > 0, p, 0.0)


def bootstrap_fits(d, outcome, form, covariates, weighted=True, n=BOOT, seed=1):
    """Resample PSUs with replacement within strata."""
    X = design(d, form, covariates)
    y = d[outcome].to_numpy()
    w = d["CASEWGT"].to_numpy() if weighted else np.ones(len(d))
    point = fit(X, y, w)
    psu = d.groupby("cluster").indices
    strata = d.groupby("PSUSTRAT")["cluster"].unique()
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        idx = np.concatenate([psu[c] for s in strata for c in rng.choice(s, len(s))])
        draws.append(fit(X[idx], y[idx], w[idx], start=point))
    return point, np.array(draws)


def cv_scores(d, outcome, folds=5):
    """Grouped (by PSU) cross-validated weighted log loss of the two functional forms."""
    clusters = np.random.default_rng(3).permutation(d["cluster"].unique())
    fold = d["cluster"].map({c: i % folds for i, c in enumerate(clusters)}).to_numpy()
    y, w = d[outcome].to_numpy(), d["CASEWGT"].to_numpy()
    out = {}
    for form in ("log", "linear"):
        X = design(d, form)
        loss = np.zeros(len(d))
        for f in range(folds):
            tr, te = fold != f, fold == f
            z = X[te] @ fit(X[tr], y[tr], w[tr])
            loss[te] = np.logaddexp(0, z) - y[te] * z
        for name, m in (("all", np.ones(len(d), bool)), ("low_dv", d["dv"].to_numpy() <= 15)):
            out[f"{form}_{name}"] = float(np.sum(w[m] * loss[m]) / w[m].sum())
    return out


def ttc_weight(ttc):
    return 1 + (ttc < 1.0).astype(float) + (ttc < 0.5).astype(float)


def zone_scores(c, weight):
    codes, zones = pd.factorize(c["zone"])
    return np.bincount(codes, weights=weight, minlength=len(zones)), zones


def rank_of(scores):
    return pd.Series(scores).rank(ascending=False, method="min").to_numpy().astype(int)


def main():
    OUT.mkdir(exist_ok=True)
    d, flow = sample()
    d.to_csv(OUT / "ciss_analysis_sample.csv", index=False)
    desc = d.groupby("mode").agg(occupants=("dv", "size"), dv_median=("dv", "median"),
                                 dv_p05=("dv", lambda s: s.quantile(0.05)), dv_p95=("dv", lambda s: s.quantile(0.95)),
                                 mais1=("mais1", "sum"), mais2=("mais2", "sum"), mais3=("mais3", "sum"))
    desc.to_csv(OUT / "ciss_descriptives.csv")
    print(pd.DataFrame(flow).to_string(index=False), "\n", desc.to_string(), flush=True)

    # Models: outcome x form, plus sensitivity variants of the MAIS2+ power-law model.
    specs = {f"{o}_{f}": (d, o, f, False, True) for o in ("mais1", "mais2", "mais3") for f in ("log", "linear")}
    specs["mais2_log_adjusted"] = (d, "mais2", "log", True, True)
    specs["mais2_log_unweighted"] = (d, "mais2", "log", False, False)
    trim = d.assign(CASEWGT=d["CASEWGT"].clip(upper=d["CASEWGT"].quantile(0.99)))
    specs["mais2_log_trimmed"] = (trim, "mais2", "log", False, True)
    specs["mais2_log_junction"] = (d[d["RELTOJUNCT"] == 2].reset_index(drop=True), "mais2", "log", False, True)
    specs["mais2_log_dv_le40"] = (d[d["dv"] <= 40].reset_index(drop=True), "mais2", "log", False, True)
    fits, coefs = {}, []
    for name, (data, o, form, cov, wt) in specs.items():
        point, draws = bootstrap_fits(data, o, form, cov, wt)
        fits[name] = (point, draws, form)
        for i, m in enumerate(MODE_ORDER):
            lo, hi = np.percentile(draws[:, 3 + i], [2.5, 97.5])
            coefs.append(dict(model=name, mode=m, n=int((data["mode"] == m).sum()),
                              events=int(data.loc[data["mode"] == m, o].sum()),
                              intercept=point[i], slope=point[3 + i], slope_lo=lo, slope_hi=hi))
        print("fitted", name, flush=True)
    coefs = pd.DataFrame(coefs)
    coefs.to_csv(OUT / "model_coefficients.csv", index=False)
    print(coefs.round(2).to_string(index=False))
    np.savez(OUT / "bootstrap_draws.npz", **{k: v[1] for k, v in fits.items()},
             **{f"point_{k}": v[0] for k, v in fits.items()})
    cv = {o: cv_scores(d, o) for o in ("mais1", "mais2", "mais3")}
    print(json.dumps(cv, indent=1))

    # Implied exponent k = dln(p)/dln(dv).
    grid = [3, 5, 7, 10, 15, 20, 30, 50]
    implied = []
    for name in ("mais2_log", "mais2_linear", "mais3_log", "mais3_linear", "mais1_log", "mais1_linear"):
        point, draws, form = fits[name]
        for i, m in enumerate(MODE_ORDER):
            for v in grid:
                def k(b):
                    s = b[..., 3 + i]
                    p = predict_many(b, v, i, form)
                    return s * (1 - p) * (1 if form == "log" else v / 10)
                lo, hi = np.percentile(k(draws), [2.5, 97.5])
                implied.append(dict(model=name, mode=m, dv_kmh=v, k=float(k(point)), lo=lo, hi=hi))
    pd.DataFrame(implied).to_csv(OUT / "implied_k.csv", index=False)

    # Apply to conflicts.
    c = pd.read_csv(NGSIM / "outputs" / "conflicts.csv")
    c["mode"] = c["conflict_type"].map(CONFLICT_MODE)
    if c["mode"].isna().any():
        raise ValueError("unmapped conflict type")
    tw = ttc_weight(c["ttc"]).to_numpy()
    support = []
    for dec in DECELS:
        v = c[f"delta_v_{dec}"].to_numpy() * 3.6
        for m in MODE_ORDER:
            sel = (c["mode"] == m).to_numpy()
            ref = d.loc[d["mode"] == m, "dv"]
            support.append(dict(decel=dec, mode=m, conflicts=int(sel.sum()), dv_median_kmh=float(np.median(v[sel])),
                                share_zero=float((v[sel] == 0).mean()),
                                share_below_ciss_p05=float((v[sel] < ref.quantile(0.05)).mean()),
                                share_below_ciss_min=float((v[sel] < ref.min()).mean())))
    pd.DataFrame(support).to_csv(OUT / "support_overlap.csv", index=False)
    print(pd.DataFrame(support).round(2).to_string(index=False))

    schemes = {"TTC only": ("power", 0), "Delta-V (k=1)": ("power", 1), "Delta-V squared (k=2)": ("power", 2),
               "Delta-V^4": ("power", 4)}
    for o, label in (("mais2", "MAIS2+"), ("mais3", "MAIS3+"), ("mais1", "MAIS1+")):
        schemes[f"{label} risk, power form"] = ("risk", f"{o}_log")
        schemes[f"{label} risk, linear form"] = ("risk", f"{o}_linear")
    for extra in ("adjusted", "unweighted", "trimmed", "junction", "dv_le40"):
        schemes[f"MAIS2+ power, {extra}"] = ("risk", f"mais2_log_{extra}")

    def weights(kind, arg, dec, b=None):
        v = c[f"delta_v_{dec}"].to_numpy() * 3.6
        if kind == "power":
            return tw * v ** arg
        point, _, form = fits[arg]
        b = point if b is None else b
        p = np.zeros(len(c))
        for m in MODE_ORDER:
            sel = (c["mode"] == m).to_numpy()
            p[sel] = predict(b, v[sel], m, form)
        return tw * p

    rng = np.random.default_rng(7)
    resamples = rng.integers(0, len(c), (BOOT, len(c)))
    summary, ranks_rows, prob_rows = [], [], []
    for dec in DECELS:
        base, zones = zone_scores(c, weights("power", 0, dec))
        base_rank = rank_of(base)
        codes = pd.factorize(c["zone"])[0]
        for name, (kind, arg) in schemes.items():
            w = weights(kind, arg, dec)
            s, _ = zone_scores(c, w)
            r = rank_of(s)
            # Joint uncertainty: conflict resample x (for risk schemes) injury-model draw.
            wins = np.zeros((len(zones), len(zones)))
            for j, i in enumerate(resamples):
                wj = w if kind == "power" else weights(kind, arg, dec, fits[arg][1][j])
                sj = np.bincount(codes[i], weights=wj[i], minlength=len(zones))
                order = np.argsort(-sj, kind="stable")
                wins[order, np.arange(len(zones))] += 1
            wins /= BOOT
            top = int(np.argmax(s))
            summary.append(dict(decel=dec, scheme=name, top_zone=zones[top], top_changed=bool(top != np.argmax(base)),
                                top5_shared=len(set(np.argsort(-s)[:5]) & set(np.argsort(-base)[:5])),
                                spearman=float(pd.Series(r).corr(pd.Series(base_rank), method="spearman")),
                                top_prob=float(wins[top, 0])))
            for z, zn in enumerate(zones):
                ranks_rows.append(dict(decel=dec, scheme=name, zone=zn, score=s[z], share=s[z] / s.sum(), rank=r[z]))
                prob_rows.append(dict(decel=dec, scheme=name, zone=zn, p1=wins[z, 0], p3=wins[z, :3].sum(),
                                      p5=wins[z, :5].sum(), **{f"r{q + 1}": wins[z, q] for q in range(10)}))
        print("ranked decel", dec, flush=True)
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT / "ranking_summary.csv", index=False)
    pd.DataFrame(ranks_rows).to_csv(OUT / "zone_ranks.csv", index=False)
    pd.DataFrame(prob_rows).to_csv(OUT / "rank_probabilities.csv", index=False)
    for name, (kind, arg) in schemes.items():
        for dec in DECELS:
            c[f"w|{name}|{dec}"] = weights(kind, arg, dec)
    c.to_csv(OUT / "conflicts_weighted.csv", index=False)
    (OUT / "run_summary.json").write_text(json.dumps(
        dict(flow=flow, cv=cv, conflicts=len(c), zones=int(c["zone"].nunique()), bootstrap=BOOT), indent=2))
    print(summary.round(3).to_string(index=False))


def predict_many(b, dv, i, form):
    x = np.log(dv) if form == "log" else dv / 10
    return 1 / (1 + np.exp(-np.clip(b[..., i] + b[..., 3 + i] * x, -35, 35)))


if __name__ == "__main__":
    main()
