"""LaTeX tables generated from the result files."""
import json
import pandas as pd
from analysis import OUT, ROOT, MODE_ORDER

P = ROOT / "paper"
P.mkdir(exist_ok=True)
SHORT = dict(zip(MODE_ORDER, ("Rear-end", "Sideswipe/angle", "Crossing/turning")))

def write(name, spec, head, rows):
    body = " \\\\\n".join(" & ".join(r) for r in rows)
    (P / f"{name}.tex").write_text(f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{head} \\\\\n\\midrule\n{body} \\\\\n\\bottomrule\n\\end{{tabular}}\n", encoding="utf-8")

def main():
    s = json.loads((OUT / "run_summary.json").read_text())
    write("tab_flow", "lr", "Selection step & Records", [[a, f"{n:,}"] for a, n in s["flow"]])
    d = pd.read_csv(OUT / "ciss_descriptives.csv")
    d = d.set_index("mode").loc[MODE_ORDER]
    write("tab_sample", "lrrrrrr", r"Crash mode & Occupants & Median $\Delta v$ & 5th--95th & MAIS1+ & MAIS2+ & MAIS3+",
          [[SHORT[m], f"{int(r.occupants):,}", f"{r.dv_median:.0f}", f"{r.dv_p05:.0f}--{r.dv_p95:.0f}",
            f"{int(r.mais1):,}", f"{int(r.mais2):,}", f"{int(r.mais3):,}"] for m, r in d.iterrows()])
    c = pd.read_csv(OUT / "model_coefficients.csv")
    rows = []
    for o in ("mais1", "mais2", "mais3"):
        for m in MODE_ORDER:
            cell = []
            for f in ("log", "linear"):
                r = c[(c.model == f"{o}_{f}") & (c["mode"] == m)].iloc[0]
                cell += [f"{r.intercept:.2f}", f"{r.slope:.2f} ({r.slope_lo:.2f}, {r.slope_hi:.2f})"]
            rows.append([f"MAIS{o[-1]}+", SHORT[m]] + cell)
    write("tab_coef", "llrrrr", r"Outcome & Crash mode & $\alpha_m$ & $\beta_m$ (95\% CI) & $\alpha_m$ & $\gamma_m$ (95\% CI)", rows)
    t = (P / "tab_coef.tex").read_text(encoding="utf-8").replace("\\toprule\n", "\\toprule\n & & \\multicolumn{2}{c}{Power form} & \\multicolumn{2}{c}{Linear form} \\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\n")
    (P / "tab_coef.tex").write_text(t, encoding="utf-8")
    r = pd.read_csv(OUT / "ranking_summary.csv")
    names = [("TTC only", "TTC only"), ("Delta-V (k=1)", r"$\Delta v$, $k=1$"), ("Delta-V squared (k=2)", r"$\Delta v$, $k=2$"),
             ("Delta-V^4", r"$\Delta v$, $k=4$"), ("MAIS1+ risk, power form", "MAIS1+ power"), ("MAIS1+ risk, linear form", "MAIS1+ linear"),
             ("MAIS2+ risk, power form", "MAIS2+ power"), ("MAIS2+ risk, linear form", "MAIS2+ linear"),
             ("MAIS3+ risk, power form", "MAIS3+ power"), ("MAIS3+ risk, linear form", "MAIS3+ linear")]
    def z(x):
        x = x.replace("Lankershim", "LK").replace("Peachtree", "PT").replace(" leg, ", " ").replace(" quadrant", "").replace("stop-bar area", "stop bar")
        return x
    rows = []
    for key, lab in names:
        g = r[r.scheme == key].set_index("decel")
        rows.append([lab, z(g.loc[0, "top_zone"]), f"{int(g.loc[0,'top5_shared'])}", f"{g.loc[0,'spearman']:.2f}"] + [f"{g.loc[k,'top_prob']:.2f}" for k in (0, 4, 8)])
    write("tab_rank", "llrrrrr", r"Scoring rule & First zone (no braking) & Top-5 & $\rho$ & $P_0$ & $P_4$ & $P_8$", rows)

if __name__ == "__main__":
    main()


def diagnostics_table():
    d = pd.read_csv(ROOT / "outputs" / "diagnostics.csv")

    def zone(z):
        site, rest = z.split(": ", 1)
        return (site.split()[-1] + " " + rest.replace("South leg, stop-bar area", "S stop bar")
                .replace("South leg, upstream", "S upstream").replace("Box ", "box ").replace(" quadrant", ""))

    rows = ["\\begin{tabular}{lrlll}", "\\toprule",
            "Conflicts used & $n$ & TTC only & MAIS2+ power & MAIS2+ linear \\\\", "\\midrule"]
    for variant, g in d[d["decel"] == 0].groupby("variant", sort=False):
        t = g.set_index("scheme")
        cells = [f"{zone(t.loc[s, 'top_zone'])} ({t.loc[s, 'top_prob']:.2f})"
                 for s in ("TTC only", "MAIS2+ power", "MAIS2+ linear")]
        rows.append(f"{variant} & {t['conflicts'].iloc[0]:,} & " + " & ".join(cells) + " \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    (ROOT / "paper" / "tab_diag.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


diagnostics_table()
