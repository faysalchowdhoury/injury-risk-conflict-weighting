# injury-risk-conflict-weighting

How strongly should Delta-V weight intersection traffic conflicts? Injury-risk curves fitted to
NHTSA CISS 2017-2024, applied to NGSIM conflicts from
[severity-aware-conflict-ranking](https://github.com/faysalchowdhoury/severity-aware-conflict-ranking)
(expected as a sibling folder, with its `data/` and `outputs/`).

## What it finds
Data: 18,092 CISS occupants and 2,585 conflicts at nine intersections.

- A power-form risk curve implies an exponent of 1.7 to 2.2 for moderate or worse injury (MAIS2+). It changes
  the first-ranked zone, which stays first in 71% of bootstrap replicates without braking (44-53% with braking).
- A linear-logit curve implies about 0.5 at conflict speeds and keeps the original leader at the main thresholds.
  Cross-validation does not separate the two curves for MAIS2+.
- Of rear-end conflicts, 76% lie below the 5th percentile of crash Delta-V, so much of this is extrapolation.

| Test (power curve, no braking) | Does the new leader stay first? |
|---|---|
| Lane-change conflicts removed | No |
| TTC at most 1.25 s or 1.0 s, PET at most 3 s, equal TTC weights | Yes |
| Vehicle masses drawn from CISS curb weights | Yes |
| Risk held flat below the 5th percentile of crash Delta-V | Yes |

## Limits
- No ranking has been checked against crash history. This is a sensitivity audit, not a validated screening method.
- The change of leader depends on lane-change conflicts, whose injury curve rests on 557 occupants.
- CISS samples tow-away crashes; NGSIM covers two short periods on two arterials.

## Data (not included)
CISS CSV files: `https://static.nhtsa.gov/nhtsa/downloads/CISS/<year>/CISS_<year>_CSV_files.zip`,
unzipped to `data/ciss/<year>/` for 2017-2024.

## Run
    python src/analysis.py   # models, bootstrap, rankings
    python src/cvdiff.py     # power vs linear cross-validation
    python src/diagnostics.py   # conflict subsets, unequal masses, low-speed test
    python src/figures.py    # 13 figures
    python src/tables.py     # LaTeX tables

**Manuscript** (working draft, not peer reviewed): [paper/main.pdf](paper/main.pdf)

**AI use:** Claude Sonnet 5.6 (Anthropic) was used to write the analysis and figure code, run the analysis, and
draft and revise the manuscript.

## Figures
PDF versions are in [figures/](figures/).

### 1. Analysis pipeline
![Analysis pipeline](figures/fig01_framework.png)

Injury curves calibrated on crashes (stage 1) are applied to conflicts (stage 2) to score and rank zones (stage 3).

### 2. Conflict maps of the nine intersections
![Conflict maps of the nine intersections](figures/fig02_conflict_maps.png)

Each conflict is drawn at its projected collision point over observed vehicle positions, coloured by speed. Side streets were recorded only near each junction.

### 3. CISS crash sample
![CISS crash sample](figures/fig03_ciss_sample.png)

Occupants by Delta-V (top) and weighted proportion injured (bottom), by crash mode.

### 4. Injury-risk curves
![Injury-risk curves](figures/fig04_risk_curves.png)

By outcome and crash mode, with 95% bootstrap bands. Circles are weighted proportions in Delta-V bins.

### 5. Implied Delta-V exponent
![Implied Delta-V exponent](figures/fig05_implied_exponent.png)

Power and linear curve forms give very different weights.

### 6. Crash data versus conflicts
![Crash data versus conflicts](figures/fig06_support_gap.png)

Delta-V in investigated crashes and in conflicts. Density is on a log scale.

### 7. Delta-V by heading difference
![Delta-V by heading difference](figures/fig07_angle_deltav.png)

By conflict type and assumed braking rate.

### 8. Weighted conflict heatmaps
![Weighted conflict heatmaps](figures/fig08_heatmaps.png)

No braking. Each panel is scaled to its own maximum, so compare places within a panel only.

### 9. Intersection zone diagrams
![Intersection zone diagrams](figures/fig09_zone_diagrams.png)

Three Lankershim intersections, no braking, showing each zone's share of the network score.

### 10. Rank changes across scoring rules
![Rank changes across scoring rules](figures/fig10_rank_bump.png)

Leading zones under three braking assumptions, log scale.

### 11. Rank probability
![Rank probability](figures/fig11_rank_probability.png)

Bootstrap probability that each leading zone takes each of the first five ranks, no braking.

### 12. Score composition
![Score composition](figures/fig12_score_composition.png)

Share of the network score from each conflict type.

### 13. Sensitivity
![Sensitivity](figures/fig13_sensitivity.png)

Agreement with the TTC-only ranking and stability of the first zone.
