"""Does the change of leading zone depend on lane changes or on the conflict thresholds?

Re-ranks zones on subsets of the conflicts, with the same joint resampling as analysis.py.
Thresholds can only be tightened: looser ones would need the trajectories to be processed again.
"""
import numpy as np
import pandas as pd

from analysis import BOOT, MODE_ORDER, OUT, predict, ttc_weight

SCHEMES = {"TTC only": None, "MAIS2+ power": "mais2_log", "MAIS2+ linear": "mais2_linear"}


def main():
    c = pd.read_csv(OUT / "conflicts_weighted.csv")
    boot = np.load(OUT / "bootstrap_draws.npz")
    variants = {
        "All conflicts": (np.ones(len(c), bool), True),
        "Without lane changes": ((c["conflict_type"] != "lane-change").to_numpy(), True),
        "TTC at most 1.25 s": ((c["ttc"] <= 1.25).to_numpy(), True),
        "TTC at most 1.0 s": ((c["ttc"] <= 1.0).to_numpy(), True),
        "PET at most 3 s": ((~(c["pet"] > 3)).to_numpy(), True),
        "Equal TTC weights": (np.ones(len(c), bool), False),
    }
    rows = []
    for label, (keep, weighted) in variants.items():
        g = c[keep].reset_index(drop=True)
        codes, zones = pd.factorize(g["zone"], sort=True)
        tw = ttc_weight(g["ttc"]).to_numpy() if weighted else np.ones(len(g))
        for dec in (0, 4, 8):
            v = g[f"delta_v_{dec}"].to_numpy() * 3.6
            rng = np.random.default_rng(7)
            resamples = rng.integers(0, len(g), (BOOT, len(g)))
            for scheme, form in SCHEMES.items():
                def weights(b, form=form):
                    if form is None:
                        return tw
                    p = np.zeros(len(g))
                    for m in MODE_ORDER:
                        sel = (g["mode"] == m).to_numpy()
                        p[sel] = predict(b, v[sel], m, form.split("_")[1].replace("log", "log"))
                    return tw * p

                s = np.bincount(codes, weights=weights(None if form is None else boot[f"point_{form}"]),
                                minlength=len(zones))
                top = int(np.argmax(s))
                wins = 0
                for j, i in enumerate(resamples):
                    w = tw if form is None else weights(boot[form][j])
                    wins += int(np.argmax(np.bincount(codes[i], weights=w[i], minlength=len(zones))) == top)
                rows.append(dict(variant=label, conflicts=len(g), decel=dec, scheme=scheme, top_zone=zones[top],
                                 top_prob=wins / BOOT))
        print("done", label, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "diagnostics.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
