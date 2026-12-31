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
    python src/figures.py    # 13 figures
    python src/tables.py     # LaTeX tables
