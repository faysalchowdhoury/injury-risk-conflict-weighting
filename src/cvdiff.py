"""PSU-bootstrap interval for the power-minus-linear held-out log-loss difference."""
import json, numpy as np
from analysis import OUT, sample, design, fit

def main():
    d, _ = sample()
    w = d["CASEWGT"].to_numpy()
    res = {}
    for o in ("mais1", "mais2", "mais3"):
        y = d[o].to_numpy()
        diffs = []
        for rep in range(10):  # repeated grouped 5-fold
            cl = np.random.default_rng(100 + rep).permutation(d["cluster"].unique())
            fold = d["cluster"].map({c: i % 5 for i, c in enumerate(cl)}).to_numpy()
            loss = {}
            for form in ("log", "linear"):
                X = design(d, form); l = np.zeros(len(d))
                for f in range(5):
                    z = X[fold == f] @ fit(X[fold != f], y[fold != f], w[fold != f])
                    l[fold == f] = np.logaddexp(0, z) - y[fold == f] * z
                loss[form] = l
            diffs.append(loss["log"] - loss["linear"])
        diff = np.mean(diffs, axis=0) * w
        g = d.assign(a=diff, b=w).groupby("cluster")[["a", "b"]].sum()
        rng = np.random.default_rng(5)
        idx = rng.integers(0, len(g), (4000, len(g)))
        boot = g["a"].to_numpy()[idx].sum(1) / g["b"].to_numpy()[idx].sum(1)
        res[o] = dict(diff=float(diff.sum() / w.sum()), lo=float(np.percentile(boot, 2.5)),
                      hi=float(np.percentile(boot, 97.5)), psus=len(g))
    (OUT / "cv_difference.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

if __name__ == "__main__":
    main()
