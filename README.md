# injury-risk-conflict-weighting

How strongly should Delta-V weight intersection traffic conflicts? Injury-risk curves fitted to
NHTSA CISS 2017-2024, applied to NGSIM conflicts from
[severity-aware-conflict-ranking](https://github.com/faysalchowdhoury/severity-aware-conflict-ranking)
(expected as a sibling folder, with its `data/` and `outputs/`).

## Data (not included)
CISS CSV files: `https://static.nhtsa.gov/nhtsa/downloads/CISS/<year>/CISS_<year>_CSV_files.zip`,
unzipped to `data/ciss/<year>/` for 2017-2024.

## Run
    python src/analysis.py   # models, bootstrap, rankings
    python src/cvdiff.py     # power vs linear cross-validation
    python src/diagnostics.py   # rankings on conflict subsets
    python src/figures.py    # 13 figures
    python src/tables.py     # LaTeX tables

**Manuscript** (working draft, not peer reviewed): [paper/main.pdf](paper/main.pdf)

## Figures
PDF versions are in [figures/](figures/).

### 1. Analysis pipeline
![Analysis pipeline](figures/fig01_framework.png)

Risk curves learned from CISS crashes are evaluated at the Delta-V of each NGSIM conflict.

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
