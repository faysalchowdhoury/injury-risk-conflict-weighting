"""All manuscript figures, from the outputs of analysis.py and the NGSIM trajectories."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from scipy.ndimage import gaussian_filter

from analysis import MODE_ORDER, NGSIM, OUT, ROOT, predict

sys.path.insert(0, str(NGSIM / "src"))
sys.path.insert(0, str(NGSIM))
from run import centres  # noqa: E402  (intersection centres used by the conflict study)

FIG = ROOT / "figures"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix",
                     "font.size": 9, "axes.titlesize": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "savefig.dpi": 400, "savefig.bbox": "tight"})
BLUE, ORANGE, GREEN, RED, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#777777"
TYPE = {"rear-end": (BLUE, "o", "Rear-end"), "lane-change": (ORANGE, "^", "Lane-change"),
        "crossing": (RED, "X", "Crossing")}
MODE_COL = dict(zip(MODE_ORDER, (BLUE, ORANGE, RED)))
MODE_SHORT = dict(zip(MODE_ORDER, ("Rear-end", "Sideswipe/angle", "Crossing/turning")))
HEAT = LinearSegmentedColormap.from_list("heat", ["#FFFFFF00", "#fee08b", "#fdae61", "#f46d43", "#d73027", "#7f0000"])
SEQ = LinearSegmentedColormap.from_list("seq", ["#f7fbff", "#9ecae1", "#3182bd", "#08306b"])
THREE = [("TTC only", "TTC only"), ("MAIS2+ risk, power form", "Injury risk, power curve"),
         ("MAIS2+ risk, linear form", "Injury risk, linear curve")]


def save(fig, name):
    fig.savefig(FIG / f"{name}.png")
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)
    print(name, flush=True)


def trajectories():
    """Positions and speeds (m) per intersection, relative to its centre."""
    out = {}
    for site in ("Lankershim", "Peachtree"):
        path = NGSIM / "data" / "ngsim" / f"{site.lower()}.csv"
        d = pd.read_csv(path, usecols=["local_x", "local_y", "v_vel"], thousands=",").iloc[::6] * 0.3048
        for i, m in centres(path).iterrows():
            x, y = d["local_x"] - m["local_x"], d["local_y"] - m["local_y"]
            keep = (x.abs() <= 80) & (y.abs() <= 80)
            out[(site, int(i))] = np.column_stack([x[keep], y[keep], d["v_vel"][keep]])
    return out


def base_map(ax, p, ext, speed=False, s=5):
    ax.scatter(p[:, 0], p[:, 1], s=s, c="#e4e2dc", lw=0, rasterized=True, zorder=0)
    if speed:
        sc = ax.scatter(p[:, 0], p[:, 1], s=0.15, c=p[:, 2], cmap="viridis", vmin=0, vmax=18, lw=0,
                        rasterized=True, zorder=1)
    else:
        sc = ax.scatter(p[:, 0], p[:, 1], s=0.15, c="#c5c2b9", lw=0, rasterized=True, zorder=1)
    ax.set_xlim(-ext, ext)
    ax.set_ylim(-ext, ext)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#bbbbbb")
    return sc


def scalebar(ax, ext, length=20):
    ax.plot([-ext * 0.93, -ext * 0.93 + length], [-ext * 0.9] * 2, c="k", lw=1.5, zorder=8)
    ax.text(-ext * 0.93 + length / 2, -ext * 0.86, f"{length} m", ha="center", fontsize=7, zorder=8)
    ax.annotate("N", xy=(ext * 0.86, ext * 0.92), xytext=(ext * 0.86, ext * 0.66), ha="center", fontsize=8,
                arrowprops=dict(arrowstyle="-|>", color="k", lw=0.8))


def type_handles():
    return [Line2D([], [], ls="", marker=m, mfc=c, mec="white", ms=8, label=n) for c, m, n in TYPE.values()]


def fig_framework(c, d, boot, ranks, traj):
    """Three side-by-side stages: inputs at the top, operation in the middle, output at the foot."""
    W, H = 7.0, 4.75  # inches, so data units are inches
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    navy, teal, grey, ink = "#1F3A5F", "#2A7F7A", "#8C8C8C", "#222222"
    pw, xs = 2.14, (0.05, 2.43, 4.81)

    def text(x, y, t, size=10, **kw):
        ax.text(x, y, t, ha=kw.pop("ha", "center"), va="center", fontsize=size, linespacing=1.3, **kw)

    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, color=ink, lw=1.0, shrinkA=0,
                                     shrinkB=0))

    def inset(x, y, w, h):
        a = fig.add_axes([x / W, y / H, w / W, h / H])
        a.tick_params(labelsize=9, length=2, pad=1)
        return a

    titles = (("1  Injury calibration", "CISS crashes, 2017\u20132024"),
              ("2  Conflict exposure", "NGSIM trajectories"),
              ("3  Zone screening", "Weighting and ranking"))
    outputs = ("Risk curves $p_m(\\Delta v)$ and\nimplied exponent $k$",
               "$\\Delta v_i$ and crash mode\nof each conflict",
               "Zone ranks and probability\nof rank 1 (not validated\nagainst crash history)")
    for x, (title, sub), out in zip(xs, titles, outputs):
        ax.add_patch(Rectangle((x, 0.05), pw, H - 0.1, fill=False, ec="#C9C9C9", lw=0.7))
        text(x + pw / 2, H - 0.22, title, 11.5, fontweight="bold", color=navy)
        text(x + pw / 2, H - 0.42, sub, 10, color=ink)
        ax.plot([x + 0.1, x + pw - 0.1], [H - 0.55] * 2, color=navy, lw=0.8)
        ax.add_patch(Rectangle((x + 0.08, 0.14), pw - 0.16, 0.66, fc="#F4F5F6", ec="#C9C9C9", lw=0.8))
        text(x + pw / 2, 0.47, out)
    for x in xs[:2]:
        arrow((x + pw + 0.02, 0.47), (x + pw + 0.24 + 0.06, 0.47))

    # 1: sample -> two risk forms
    x, m = xs[0], xs[0] + pw / 2
    text(m, 3.95, f"{len(d):,} light-vehicle occupants")
    arrow((m, 3.7), (m, 3.52))
    a = inset(x + 0.42, 2.22, 1.6, 1.18)
    v = np.linspace(1, 60, 200)
    for form, col, ls, lab in (("log", navy, "-", "power"), ("linear", teal, "--", "linear")):
        a.plot(v, predict(boot[f"point_mais2_{form}"], v, MODE_ORDER[0], form), ls, color=col, lw=1.4, label=lab)
    a.set_xticks([0, 30, 60])
    a.set_yticks([0, 0.1, 0.2])
    a.set_xlabel("Delta-V (km h$^{-1}$)", fontsize=9, labelpad=1)
    a.set_title("MAIS2+ risk, rear-end", fontsize=9, pad=2)
    a.legend(frameon=False, fontsize=9, loc="upper left")
    text(m, 1.68, "Power form:\n$\\mathrm{logit}\\,p=\\alpha_m+\\beta_m \\ln \\Delta v$")
    text(m, 1.24, "Linear form:\n$\\mathrm{logit}\\,p=\\alpha_m+\\gamma_m \\Delta v/10$")

    # 2: conflicts -> matched mode -> Delta-V
    x, m = xs[1], xs[1] + pw / 2
    text(m, 3.95, f"{len(c):,} conflicts at\n9 intersections")
    arrow((m, 3.7), (m, 3.52))
    text(m, 3.36, "Conflict type \u2192 injury curve", 10, fontweight="bold")
    n = c["conflict_type"].value_counts()
    for y, t, curve in ((3.08, "rear-end", "rear-end"), (2.62, "lane-change", "sideswipe/angle"),
                        (2.16, "crossing", "crossing/turning")):
        text(m, y + 0.09, f"{TYPE[t][2]} ({n[t]:,})")
        text(m, y - 0.09, f"\u2192 {curve}", color=teal)
    ax.plot([x + 0.25, x + pw - 0.25], [1.88] * 2, color=grey, lw=0.6)
    text(m, 1.66, "$\\Delta v_i=\\frac{1}{2}\\,\\|\\mathbf{v}_a-\\mathbf{v}_b\\|$", 12)
    text(m, 1.21, "braking 0, 4 or 8 m s$^{-2}$\nequal masses")

    # 3: score -> spatial pattern -> rank probability
    x, m = xs[2], xs[2] + pw / 2
    text(m, 3.98, "$S_z=\\sum_{i\\in z} w_i\\,p_{m(i)}(\\Delta v_i)$", 12)
    text(m, 3.68, f"{c['zone'].nunique()} zones")
    z = inset(x + 0.62, 2.33, 1.05, 1.05)
    g = ranks[(ranks["decel"] == 0) & (ranks["scheme"] == "MAIS2+ risk, power form")].set_index("zone")
    norm = Normalize(0, max(g["share"].get(f"Lankershim I3: {k}", 0.0) for k in ZONES))
    for name, (zx, zy, zw, zh) in ZONES.items():
        zone = f"Lankershim I3: {name}"
        z.add_patch(Rectangle((zx, zy), zw, zh, fc=SEQ(norm(g["share"].get(zone, 0.0))), ec="#777777", lw=0.5))
        if zone in g.index and g.loc[zone, "rank"] == 1:
            z.text(zx + zw / 2, zy + zh / 2, "#1", ha="center", va="center", fontsize=9, color="white",
                   fontweight="bold")
    z.set_xlim(-78, 78)
    z.set_ylim(-78, 78)
    z.set_aspect("equal")
    z.axis("off")
    text(m, 3.45, "Intersection I3, power curve", 9)
    pr = pd.read_csv(OUT / "rank_probabilities.csv")
    pr = pr[pr["decel"] == 0].set_index(["scheme", "zone"])["p1"]
    i3, i4 = "Lankershim I3: South leg, stop-bar area", "Lankershim I4: South leg, upstream"
    text(m, 2.22, "Probability of rank 1", 9)
    a = inset(x + 0.62, 1.34, 1.28, 0.8)
    for y, scheme in ((1, "MAIS2+ risk, power form"), (0, "MAIS2+ risk, linear form")):
        for off, zone, col in ((0.215, i3, navy), (-0.215, i4, "#B5B5B5")):
            val = pr.get((scheme, zone), 0.0)
            a.barh(y + off, val, height=0.43, color=col)
            a.text(val + 0.03, y + off, f"{val:.2f}", va="center", fontsize=10.5)
    a.set_yticks([1, 0], ["power", "linear"])
    a.set_xlim(0, 1.0)
    a.set_xticks([])
    a.spines["bottom"].set_visible(False)
    for y, col, lab in ((1.14, navy, "#1: I3 south stop bar"), (0.95, "#B5B5B5", "I4 south upstream")):
        ax.add_patch(Rectangle((x + 0.3, y - 0.05), 0.11, 0.1, fc=col, ec="none"))
        text(x + 0.48, y, lab, 9, ha="left")
    fig.savefig(FIG / "fig01_framework.png", dpi=600)
    fig.savefig(FIG / "fig01_framework.pdf")
    plt.close(fig)
    print("fig01_framework", flush=True)


def fig_intersections(c, traj):
    fig, axes = plt.subplots(3, 3, figsize=(7.2, 7.6))
    for ax, key in zip(axes.flat, sorted(traj)):
        sc = base_map(ax, traj[key], 76, speed=True, s=3)
        g = c[(c["site"] == key[0]) & (c["intersection"] == key[1])]
        for t, (col, m, _) in TYPE.items():
            h = g[g["conflict_type"] == t]
            ax.scatter(h["rx"], h["ry"], s=13, c=col, marker=m, ec="white", lw=0.35, zorder=4)
        ax.set_title(f"{key[0]} I{key[1]}  (n = {len(g)})", fontsize=9)
        scalebar(ax, 76)
    fig.subplots_adjust(wspace=0.04, hspace=0.13, bottom=0.1)
    fig.legend(handles=type_handles(), loc="lower left", ncol=3, frameon=False, bbox_to_anchor=(0.11, 0.035))
    cax = fig.add_axes([0.58, 0.055, 0.3, 0.012])
    fig.colorbar(sc, cax=cax, orientation="horizontal", label="Vehicle speed (m s$^{-1}$)")
    save(fig, "fig02_conflict_maps")


def fig_ciss(d):
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), sharex="col")
    bins = np.arange(0, 82, 4)
    for j, m in enumerate(MODE_ORDER):
        g = d[d["mode"] == m]
        top, bot = axes[0, j], axes[1, j]
        top.hist(g["dv"], bins=bins, color=MODE_COL[m], alpha=0.85)
        top.set_title(f"{MODE_SHORT[m]} (n = {len(g):,})")
        cut = pd.cut(g["dv"], [0, 10, 20, 30, 40, 60, 160])
        for o, lab, col in (("mais1", "MAIS1+", "#9ecae1"), ("mais2", "MAIS2+", "#3182bd"),
                            ("mais3", "MAIS3+", "#08306b")):
            r = g.assign(a=g[o] * g["CASEWGT"]).groupby(cut, observed=False)[["a", "CASEWGT"]].sum()
            bot.plot([5, 15, 25, 35, 50, 70], r["a"] / r["CASEWGT"].replace(0, np.nan), "o-", color=col, ms=3.5,
                     label=lab)
        bot.set_xlabel("Delta-V (km h$^{-1}$)")
        bot.set_xlim(0, 80)
        bot.set_ylim(0, 1)
    axes[0, 0].set_ylabel("Occupants (unweighted)")
    axes[1, 0].set_ylabel("Weighted injury proportion")
    axes[1, 0].legend(frameon=False)
    fig.tight_layout()
    save(fig, "fig03_ciss_sample")


def fig_risk(d, boot):
    fig, axes = plt.subplots(3, 3, figsize=(7.2, 6.6), sharex=True, sharey="row")
    v = np.linspace(1, 60, 240)
    for i, (o, lab) in enumerate((("mais1", "MAIS1+"), ("mais2", "MAIS2+"), ("mais3", "MAIS3+"))):
        for j, m in enumerate(MODE_ORDER):
            ax = axes[i, j]
            for form, col, ls in (("log", RED, "-"), ("linear", BLUE, "--")):
                p = predict(boot[f"point_{o}_{form}"], v, m, form)
                draws = np.array([predict(b, v, m, form) for b in boot[f"{o}_{form}"]])
                lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
                ax.fill_between(v, lo, hi, color=col, alpha=0.15, lw=0)
                ax.plot(v, p, ls, color=col, lw=1.4, label="power" if form == "log" else "linear")
            g = d[d["mode"] == m]
            cut = pd.cut(g["dv"], [0, 7, 10, 14, 18, 24, 32, 45, 60])
            r = g.assign(a=g[o] * g["CASEWGT"], x=g["dv"] * g["CASEWGT"]).groupby(cut, observed=True)[
                ["a", "x", "CASEWGT"]].sum()
            ax.plot(r["x"] / r["CASEWGT"], r["a"] / r["CASEWGT"], "o", mfc="white", mec="k", ms=3.5, mew=0.7,
                    label="observed")
            if i == 0:
                ax.set_title(MODE_SHORT[m])
            if j == 0:
                ax.set_ylabel(f"P({lab})")
            if i == 2:
                ax.set_xlabel("Delta-V (km h$^{-1}$)")
        axes[i, 0].set_ylim(0, {0: 1.0, 1: 0.8, 2: 0.6}[i])
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "fig04_risk_curves")


def fig_implied_k():
    k = pd.read_csv(OUT / "implied_k.csv")
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), sharex=True, sharey=True)
    for i, o in enumerate(("mais2", "mais3")):
        for j, m in enumerate(MODE_ORDER):
            ax = axes[i, j]
            for form, col, ls in (("log", RED, "-"), ("linear", BLUE, "--")):
                g = k[(k["model"] == f"{o}_{form}") & (k["mode"] == m)]
                ax.fill_between(g["dv_kmh"], g["lo"], g["hi"], color=col, alpha=0.15, lw=0)
                ax.plot(g["dv_kmh"], g["k"], ls, color=col, marker="o", ms=3,
                        label="power" if form == "log" else "linear")
            for ref in (1, 2):
                ax.axhline(ref, color=GREY, lw=0.6, ls=":")
            ax.set_ylim(0, 4.5)
            if i == 0:
                ax.set_title(MODE_SHORT[m])
            else:
                ax.set_xlabel("Delta-V (km h$^{-1}$)")
            if j == 0:
                ax.set_ylabel(f"Implied $k$, MAIS{o[-1]}+")
    axes[0, 0].legend(frameon=False)
    fig.tight_layout()
    save(fig, "fig05_implied_exponent")


def fig_support(c, d):
    fig, axes = plt.subplots(3, 3, figsize=(7.2, 5.6), sharex=True)
    bins = np.arange(0, 62, 2)
    names = {"Rear-end": "rear-end", "Same-direction sideswipe/angle": "lane-change", "Crossing/turning": "crossing"}
    for i, dec in enumerate((0, 4, 8)):
        for j, m in enumerate(MODE_ORDER):
            ax = axes[i, j]
            ref = d.loc[d["mode"] == m, "dv"]
            v = c.loc[c["conflict_type"] == names[m], f"delta_v_{dec}"] * 3.6
            ax.hist(ref, bins=bins, density=True, color=GREY, alpha=0.5, label="CISS crashes")
            ax.hist(v, bins=bins, density=True, histtype="step", color=MODE_COL[m], lw=1.4, label="NGSIM conflicts")
            p05 = ref.quantile(0.05)
            ax.axvline(p05, color="k", lw=0.8, ls="--")
            ax.text(0.97, 0.93, f"{(v < p05).mean():.0%} below CISS P5\nn = {len(v):,}", transform=ax.transAxes,
                    ha="right", va="top", fontsize=7.5)
            ax.set_yscale("log")
            ax.set_ylim(5e-4, 1.5)
            if i == 0:
                ax.set_title(MODE_SHORT[m])
            if i == 2:
                ax.set_xlabel("Delta-V (km h$^{-1}$)")
        axes[i, 0].set_ylabel(f"Density (braking {dec} m s$^{{-2}}$)")
    handles = [Rectangle((0, 0), 1, 1, fc=GREY, alpha=0.5, label="CISS crashes"),
               Line2D([], [], color="k", label="NGSIM conflicts (coloured by mode)"),
               Line2D([], [], color="k", ls="--", lw=0.8, label="CISS 5th percentile")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout()
    save(fig, "fig06_support_gap")


def fig_polar(c):
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.9), subplot_kw=dict(projection="polar"), gridspec_kw=dict(wspace=0.45))
    for ax, dec in zip(axes, (0, 4, 8)):
        for t, (col, m, _) in TYPE.items():
            h = c[c["conflict_type"] == t]
            ax.scatter(np.radians(h["angle"]), h[f"delta_v_{dec}"] * 3.6, s=5, c=col, marker=m, alpha=0.5, lw=0)
        ax.set_thetamin(0)
        ax.set_thetamax(180)
        ax.set_ylim(0, 40)
        ax.set_yticks([10, 20, 30, 40])
        ax.tick_params(labelsize=7)
        ax.set_title(f"braking {dec} m s$^{{-2}}$", pad=2)
    fig.legend(handles=type_handles(), loc="lower center", ncol=3, frameon=False)
    fig.text(0.5, 0.13, "Angle: difference in vehicle headings (deg). Radius: Delta-V (km h$^{-1}$)", ha="center",
             fontsize=8)
    save(fig, "fig07_angle_deltav")


def fig_heat(c, traj):
    ext, n = 70, 141
    rows = [("Lankershim", 4), ("Lankershim", 3), ("Lankershim", 2), ("Peachtree", 2)]
    fig, axes = plt.subplots(len(rows), 3, figsize=(7.2, 9.4))
    edges = np.linspace(-ext, ext, n)
    for r, key in enumerate(rows):
        g = c[(c["site"] == key[0]) & (c["intersection"] == key[1])]
        for j, (scheme, title) in enumerate(THREE):
            ax = axes[r, j]
            base_map(ax, traj[key], ext)
            w = g[f"w|{scheme}|0"].to_numpy()
            h, _, _ = np.histogram2d(g["rx"], g["ry"], bins=[edges, edges], weights=w)
            h = gaussian_filter(h, 4)
            im = ax.imshow((h / h.max()).T, origin="lower", extent=(-ext, ext, -ext, ext), cmap=HEAT,
                           norm=PowerNorm(0.6, 0, 1), alpha=0.85, zorder=3, interpolation="bilinear")
            iy, ix = np.unravel_index(h.T.argmax(), h.T.shape)
            ax.plot(edges[ix], edges[iy], "+", c="k", ms=9, mew=1.4, zorder=6)
            if r == 0:
                ax.set_title(title)
            if j == 0:
                ax.set_ylabel(f"{key[0]} I{key[1]}", fontsize=10)
            scalebar(ax, ext)
    fig.subplots_adjust(wspace=0.03, hspace=0.03, bottom=0.07)
    cax = fig.add_axes([0.3, 0.04, 0.42, 0.009])
    fig.colorbar(im, cax=cax, orientation="horizontal",
                 label="Kernel density of weighted conflicts, scaled to each panel maximum (+ = peak)")
    save(fig, "fig08_heatmaps")


ZONES = {"Box NE quadrant": (0, 0, 20, 20), "Box NW quadrant": (-20, 0, 20, 20),
         "Box SE quadrant": (0, -20, 20, 20), "Box SW quadrant": (-20, -20, 20, 20),
         "North leg, stop-bar area": (-20, 20, 40, 25), "North leg, upstream": (-20, 45, 40, 31),
         "South leg, stop-bar area": (-20, -45, 40, 25), "South leg, upstream": (-20, -76, 40, 31),
         "East leg, stop-bar area": (20, -20, 25, 40), "East leg, upstream": (45, -20, 31, 40),
         "West leg, stop-bar area": (-45, -20, 25, 40), "West leg, upstream": (-76, -20, 31, 40)}


def fig_zones(ranks):
    rows = [("Lankershim", 4), ("Lankershim", 3), ("Lankershim", 2)]
    r0 = ranks[ranks["decel"] == 0]
    fig, axes = plt.subplots(len(rows), 3, figsize=(7.2, 7.5))
    norm = Normalize(0, max(r0[r0["scheme"] == s]["share"].max() for s, _ in THREE))
    for i, (site, n) in enumerate(rows):
        for j, (scheme, title) in enumerate(THREE):
            ax = axes[i, j]
            g = r0[r0["scheme"] == scheme].set_index("zone")
            for name, (x, y, w, h) in ZONES.items():
                z = f"{site} I{n}: {name}"
                share = g["share"].get(z, 0.0)
                ax.add_patch(Rectangle((x, y), w, h, fc=SEQ(norm(share)), ec="#888888", lw=0.6))
                if z in g.index and g.loc[z, "rank"] <= 5:
                    ax.text(x + w / 2, y + h / 2, f"#{int(g.loc[z, 'rank'])}\n{share:.0%}", ha="center",
                            va="center", fontsize=7.5, color="white" if norm(share) > 0.55 else "black")
            ax.set_xlim(-78, 78)
            ax.set_ylim(-78, 78)
            ax.set_aspect("equal")
            ax.axis("off")
            if i == 0:
                ax.set_title(title)
            if j == 0:
                ax.text(-77, 40, f"{site}\nI{n}", fontsize=10, fontweight="bold")
    fig.subplots_adjust(wspace=0.02, hspace=0.02, bottom=0.08)
    cax = fig.add_axes([0.3, 0.05, 0.42, 0.011])
    fig.colorbar(plt.cm.ScalarMappable(norm, SEQ), cax=cax, orientation="horizontal",
                 label="Share of the network score (# = network rank, five highest)")
    save(fig, "fig09_zone_diagrams")


def short(z):
    z = z.replace("Lankershim", "LK").replace("Peachtree", "PT").replace(" leg, ", " ").replace(" quadrant", "")
    return z.replace("stop-bar area", "stop bar")


def leading(ranks, dec, schemes, top=4):
    r = ranks[(ranks["decel"] == dec) & ranks["scheme"].isin(schemes)]
    return list(r[r["rank"] <= top].sort_values(["rank", "zone"])["zone"].unique())


def fig_bump(ranks):
    order = [("TTC only", "TTC\nonly"), ("Delta-V (k=1)", "$k$ = 1"), ("MAIS1+ risk, power form", "MAIS1+\npower"),
             ("MAIS2+ risk, linear form", "MAIS2+\nlinear"), ("MAIS2+ risk, power form", "MAIS2+\npower"),
             ("MAIS3+ risk, power form", "MAIS3+\npower"), ("Delta-V squared (k=2)", "$k$ = 2"),
             ("Delta-V^4", "$k$ = 4")]
    names = [s for s, _ in order]
    zones = leading(ranks, 0, names, 3)
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 9), sharex=True)
    colors = plt.get_cmap("tab10")
    for ax, dec in zip(axes, (0, 4, 8)):
        r = ranks[ranks["decel"] == dec].set_index(["zone", "scheme"])["rank"]
        for i, z in enumerate(zones):
            ax.plot(range(len(names)), [r[(z, s)] for s in names], marker="os^Dv"[i % 5], ms=4.5,
                    color=colors(i % 10), lw=1.5, label=short(z))
        ax.set_yscale("log")
        ax.set_yticks([1, 2, 3, 5, 10, 20, 40], ["1", "2", "3", "5", "10", "20", "40"])
        ax.invert_yaxis()
        ax.set_ylabel("Network rank")
        ax.set_title(f"Braking {dec} m s$^{{-2}}$", loc="left")
        ax.grid(color="#e5e5e5", lw=0.6)
    axes[-1].set_xticks(range(len(names)), [t for _, t in order])
    axes[0].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "fig10_rank_bump")


def fig_rankprob(prob, ranks):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.9), sharey=True)
    zones = leading(ranks, 0, [s for s, _ in THREE], 5)
    for ax, (scheme, title) in zip(axes, THREE):
        g = prob[(prob["decel"] == 0) & (prob["scheme"] == scheme)].set_index("zone")
        m = g.loc[zones, [f"r{i}" for i in range(1, 6)]].to_numpy()
        im = ax.imshow(m, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
        for (i, j), v in np.ndenumerate(m):
            if v >= 0.05:
                ax.text(j, i, f"{v:.2f}".lstrip("0") if v < 0.995 else "1", ha="center", va="center", fontsize=7,
                        color="white" if v > 0.55 else "black")
        ax.set_xticks(range(5), range(1, 6))
        ax.set_xlabel("Rank")
        ax.set_title(title, fontsize=9)
    axes[0].set_yticks(range(len(zones)), [short(z) for z in zones], fontsize=8)
    fig.tight_layout()
    fig.colorbar(im, ax=axes, shrink=0.8, label="Bootstrap probability")
    save(fig, "fig11_rank_probability")


def fig_composition(c):
    schemes = [("TTC only", "TTC only"), ("MAIS1+ risk, power form", "MAIS1+ power"),
               ("MAIS2+ risk, linear form", "MAIS2+ linear"), ("MAIS2+ risk, power form", "MAIS2+ power"),
               ("MAIS3+ risk, power form", "MAIS3+ power"), ("Delta-V^4", "$k$ = 4")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3), sharey=True)
    for ax, dec in zip(axes, (0, 4, 8)):
        left = np.zeros(len(schemes))
        for t, (col, _, lab) in TYPE.items():
            share = np.array([c.loc[c["conflict_type"] == t, f"w|{s}|{dec}"].sum() / c[f"w|{s}|{dec}"].sum()
                              for s, _ in schemes])
            ax.barh(range(len(schemes)), share, left=left, color=col, label=lab, height=0.7)
            left += share
        ax.set_title(f"Braking {dec} m s$^{{-2}}$")
        ax.set_xlim(0, 1)
        ax.set_xlabel("Share of total score")
    axes[0].set_yticks(range(len(schemes)), [s for _, s in schemes])
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.55, -0.07))
    fig.tight_layout()
    save(fig, "fig12_score_composition")


def fig_sensitivity(summary):
    schemes = list(summary.loc[summary["decel"] == 0, "scheme"])
    labels = [s.replace("Delta-V^4", "Delta-V, k = 4").replace("dv_le40", "Delta-V up to 40 km/h")
              .replace("junction", "intersection crashes only") for s in schemes]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 5), sharey=True)
    y = np.arange(len(schemes))
    for dec, col, m, off in ((0, BLUE, "o", -0.22), (4, ORANGE, "s", 0), (8, RED, "^", 0.22)):
        g = summary[summary["decel"] == dec].set_index("scheme").loc[schemes]
        for ax, key in zip(axes, ("spearman", "top5_shared", "top_prob")):
            ax.plot(g[key], y + off, m, color=col, ms=4, label=f"{dec} m s$^{{-2}}$")
    for ax, title in zip(axes, ("Rank correlation\nwith TTC only", "Top-5 zones shared\nwith TTC only",
                                "Probability the\nfirst zone stays first")):
        ax.set_title(title, fontsize=9)
        ax.grid(color="#e5e5e5", lw=0.6)
    axes[0].set_yticks(y, labels, fontsize=8)
    axes[0].invert_yaxis()
    axes[2].set_xlim(0, 1.03)
    axes[1].set_xlim(0, 5.3)
    fig.tight_layout()
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, title="Braking", ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.65, 0.01))
    save(fig, "fig13_sensitivity")


def main():
    FIG.mkdir(exist_ok=True)
    c = pd.read_csv(OUT / "conflicts_weighted.csv")
    d = pd.read_csv(OUT / "ciss_analysis_sample.csv", low_memory=False)
    boot = np.load(OUT / "bootstrap_draws.npz")
    ranks = pd.read_csv(OUT / "zone_ranks.csv")
    traj = trajectories()
    fig_framework(c, d, boot, ranks, traj)
    fig_intersections(c, traj)
    fig_ciss(d)
    fig_risk(d, boot)
    fig_implied_k()
    fig_support(c, d)
    fig_polar(c)
    fig_heat(c, traj)
    fig_zones(ranks)
    fig_bump(ranks)
    fig_rankprob(pd.read_csv(OUT / "rank_probabilities.csv"), ranks)
    fig_composition(c)
    fig_sensitivity(pd.read_csv(OUT / "ranking_summary.csv"))


if __name__ == "__main__":
    main()
