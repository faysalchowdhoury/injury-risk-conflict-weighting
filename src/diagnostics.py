"""Does the change of leading zone depend on lane changes or on the conflict thresholds?

Re-ranks zones on subsets of the conflicts, with the same joint resampling as analysis.py.
Thresholds can only be tightened: looser ones would need the trajectories to be processed again.
Two assumptions are also tested: equal vehicle masses, and extrapolation below the crash data.
"""
import numpy as np
import pandas as pd

from analysis import BOOT, MODE_ORDER, OUT, load, predict, ttc_weight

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
    rows += assumptions(c, boot)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "diagnostics.csv", index=False)
    print(out.to_string(index=False))


def curb_weights():
    """Curb weights (kg) and case weights of CISS light vehicles."""
    gv = load("GV")
    gv = gv[gv["BODYCAT"].isin([1, 2, 3, 4, 5, 6]) & gv["CURBWT"].between(600, 4500) & (gv["CASEWGT"] > 0)]
    return gv["CURBWT"].to_numpy(float), (gv["CASEWGT"] / gv["CASEWGT"].sum()).to_numpy()


def assumptions(c, boot):
    """Re-rank with unequal masses, and with risk held flat below each mode's 5th percentile of crash Delta-V."""
    mass, share = curb_weights()
    ciss = pd.read_csv(OUT / "ciss_descriptives.csv").set_index("mode")
    floor = c["mode"].map(ciss["dv_p05"]).to_numpy()
    codes, zones = pd.factorize(c["zone"], sort=True)
    tw = ttc_weight(c["ttc"]).to_numpy()
    sel = {m: (c["mode"] == m).to_numpy() for m in MODE_ORDER}

    def risk(b, v, form):
        p = np.zeros(len(c))
        for m in MODE_ORDER:
            p[sel[m]] = predict(b, v[sel[m]], m, form)
        return p

    def unequal(b, v, form, rng):
        # v is the equal-mass Delta-V; with masses ma, mb vehicle a takes v * 2 mb / (ma + mb).
        ma, mb = rng.choice(mass, (2, len(c)), p=share)
        return 0.5 * (risk(b, v * 2 * mb / (ma + mb), form) + risk(b, v * 2 * ma / (ma + mb), form))

    def flat(b, v, form, rng):
        return risk(b, np.where(v > 0, np.maximum(v, floor), 0.0), form)

    rows = []
    for label, rule, draws in (("Unequal vehicle masses", unequal, 200),
                               ("Risk flat below 5th percentile", flat, 1)):
        for dec in (0, 4, 8):
            v = c[f"delta_v_{dec}"].to_numpy() * 3.6
            resamples = np.random.default_rng(7).integers(0, len(c), (BOOT, len(c)))
            for scheme, form in SCHEMES.items():
                rng = np.random.default_rng(11)
                if form is None:
                    point = tw
                else:
                    f = form.split("_")[1]
                    point = tw * np.mean([rule(boot[f"point_{form}"], v, f, rng) for _ in range(draws)], axis=0)
                top = int(np.argmax(np.bincount(codes, weights=point, minlength=len(zones))))
                wins = 0
                for j, i in enumerate(resamples):
                    w = tw if form is None else tw * rule(boot[form][j], v, f, rng)
                    wins += int(np.argmax(np.bincount(codes[i], weights=w[i], minlength=len(zones))) == top)
                rows.append(dict(variant=label, conflicts=len(c), decel=dec, scheme=scheme, top_zone=zones[top],
                                 top_prob=wins / BOOT))
        print("done", label, flush=True)
    return rows


if __name__ == "__main__":
    main()
