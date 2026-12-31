<div align="center">

# Injury-risk conflict weighting

**How strongly should Delta-V weight intersection traffic conflicts?**

![Python](https://img.shields.io/badge/Python-3.12-3776AB) ![Crash%20data](https://img.shields.io/badge/Crash%20data-NHTSA%20CISS%202017--2024-1F3A5F) ![Trajectories](https://img.shields.io/badge/Trajectories-NGSIM-2A7F7A) ![Status](https://img.shields.io/badge/Status-research%20code-lightgrey)

[Findings](#key-findings) · [Method](#method) · [Figures](#figure-gallery) · [Run it](#quick-start) · [Limits](#limits)

</div>

Conflict-based screening often weights severity by judgement. This project estimates that weight from crash
injury data, applies it to real arterial conflicts, and tests how firmly it fixes a location ranking.

**Two injury curves that fit the crash data about equally well can put different zones first.**

| 18,092 | 2,585 | 9 | 69 |
|:-:|:-:|:-:|:-:|
| crash-involved occupants | traffic conflicts | intersections | screening zones |

## Method

![Analysis pipeline](figures/fig01_framework.png)

## Key findings

| | Power curve | Linear-logit curve |
|---|---|---|
| Implied Delta-V exponent (MAIS2+) | 1.7 to 2.2 | about 0.5 at conflict speeds |
| First-ranked zone versus TTC only | changes | unchanged at the main thresholds |
| Stability without braking | new leader first in 71% of replicates | two zones split 56% and 43% |

- Cross-validation does not separate the two curves for MAIS2+.
- 76% of rear-end conflicts lie below the 5th percentile of crash Delta-V, so much of this is extrapolation.

### Does the power-curve leader stay first?

| Test (no braking) | Result |
|---|:-:|
| TTC at most 1.25 s or 1.0 s | ✅ |
| PET at most 3 s | ✅ |
| Equal TTC weights | ✅ |
| Vehicle masses drawn from CISS curb weights | ✅ |
| Risk held flat below the 5th percentile of crash Delta-V | ✅ |
| Lane-change conflicts removed | ❌ |

## Figure gallery

All figures are also available as PDF in [figures/](figures/). Click any image to enlarge it.

<details open>
<summary><b>Conflicts on the intersections</b></summary>

<table>
<tr>
<td width="50%" valign="top">
<b>Conflict maps of the nine intersections</b><br>
<a href="figures/fig02_conflict_maps.png"><img src="figures/fig02_conflict_maps.png" alt="Conflict maps of the nine intersections"></a><br>
<sub>Each conflict is drawn at its projected collision point over observed vehicle positions, coloured by speed. Side streets were recorded only near each junction.</sub>
</td>
<td width="50%" valign="top">
<b>Weighted conflict heatmaps</b><br>
<a href="figures/fig08_heatmaps.png"><img src="figures/fig08_heatmaps.png" alt="Weighted conflict heatmaps"></a><br>
<sub>No braking. Each panel is scaled to its own maximum, so compare places within a panel only.</sub>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<b>Intersection zone diagrams</b><br>
<a href="figures/fig09_zone_diagrams.png"><img src="figures/fig09_zone_diagrams.png" alt="Intersection zone diagrams"></a><br>
<sub>Three Lankershim intersections, no braking, showing each zone's share of the network score.</sub>
</td>
<td width="50%" valign="top">
<b>Delta-V by heading difference</b><br>
<a href="figures/fig07_angle_deltav.png"><img src="figures/fig07_angle_deltav.png" alt="Delta-V by heading difference"></a><br>
<sub>By conflict type and assumed braking rate.</sub>
</td>
</tr>
</table>

</details>

<details>
<summary><b>Crash data and injury risk</b></summary>

<table>
<tr>
<td width="50%" valign="top">
<b>CISS crash sample</b><br>
<a href="figures/fig03_ciss_sample.png"><img src="figures/fig03_ciss_sample.png" alt="CISS crash sample"></a><br>
<sub>Occupants by Delta-V (top) and weighted proportion injured (bottom), by crash mode.</sub>
</td>
<td width="50%" valign="top">
<b>Injury-risk curves</b><br>
<a href="figures/fig04_risk_curves.png"><img src="figures/fig04_risk_curves.png" alt="Injury-risk curves"></a><br>
<sub>By outcome and crash mode, with 95% bootstrap bands. Circles are weighted proportions in Delta-V bins.</sub>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<b>Implied Delta-V exponent</b><br>
<a href="figures/fig05_implied_exponent.png"><img src="figures/fig05_implied_exponent.png" alt="Implied Delta-V exponent"></a><br>
<sub>Power and linear curve forms give very different weights.</sub>
</td>
<td width="50%" valign="top">
<b>Crash data versus conflicts</b><br>
<a href="figures/fig06_support_gap.png"><img src="figures/fig06_support_gap.png" alt="Crash data versus conflicts"></a><br>
<sub>Delta-V in investigated crashes and in conflicts. Density is on a log scale.</sub>
</td>
</tr>
</table>

</details>

<details>
<summary><b>Rankings and sensitivity</b></summary>

<table>
<tr>
<td width="50%" valign="top">
<b>Rank changes across scoring rules</b><br>
<a href="figures/fig10_rank_bump.png"><img src="figures/fig10_rank_bump.png" alt="Rank changes across scoring rules"></a><br>
<sub>Leading zones under three braking assumptions, log scale.</sub>
</td>
<td width="50%" valign="top">
<b>Rank probability</b><br>
<a href="figures/fig11_rank_probability.png"><img src="figures/fig11_rank_probability.png" alt="Rank probability"></a><br>
<sub>Bootstrap probability that each leading zone takes each of the first five ranks, no braking.</sub>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<b>Score composition</b><br>
<a href="figures/fig12_score_composition.png"><img src="figures/fig12_score_composition.png" alt="Score composition"></a><br>
<sub>Share of the network score from each conflict type.</sub>
</td>
<td width="50%" valign="top">
<b>Sensitivity</b><br>
<a href="figures/fig13_sensitivity.png"><img src="figures/fig13_sensitivity.png" alt="Sensitivity"></a><br>
<sub>Agreement with the TTC-only ranking and stability of the first zone.</sub>
</td>
</tr>
</table>

</details>

## Quick start

```bash
# the conflict list comes from the companion repository, cloned beside this one
git clone https://github.com/faysalchowdhoury/severity-aware-conflict-ranking
git clone https://github.com/faysalchowdhoury/injury-risk-conflict-weighting
cd injury-risk-conflict-weighting
pip install -r requirements.txt
```

Then fetch the raw data. NGSIM is downloaded by the companion repository and CISS by the script here.

```bash
cd ../severity-aware-conflict-ranking && python run.py   # NGSIM trajectories and the conflict list
cd ../injury-risk-conflict-weighting
python src/download_data.py                             # CISS 2017-2024
```

```bash
python src/analysis.py      # injury models, bootstrap, rankings
python src/cvdiff.py        # power versus linear cross-validation
python src/diagnostics.py   # conflict subsets, unequal masses, low-speed test
python src/figures.py       # 13 figures
python src/tables.py        # LaTeX tables
```

## Repository layout

```text
src/       analysis, tests, figures and tables
outputs/   result files (coefficients, rankings, probabilities)
figures/   13 figures as PNG and PDF
```

Raw data are not included.

## Limits

- No ranking has been checked against crash history. This is a sensitivity audit, not a validated screening method.
- The change of leader depends on lane-change conflicts, whose injury curve rests on 557 occupants.
- CISS samples tow-away crashes. NGSIM covers two short periods on two arterials.

## Citation

```bibtex
@misc{chowdhoury_injury_risk_weighting,
  author = {Chowdhoury, S M Tanvir Faysal Alam},
  title  = {Injury-risk conflict weighting},
  year   = {2026},
  url    = {https://github.com/faysalchowdhoury/injury-risk-conflict-weighting}
}
```
