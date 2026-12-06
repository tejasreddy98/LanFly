# Lantern-Fly-Predictor

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://lanfly.streamlit.app)

**Live dashboard:** https://lanfly.streamlit.app

Group Members:

Tejas Reddy - zkw2ag

Lukas Vrouwenvelder - kuc3by

Nasrullah Safdari - hdq6xy

Michael Wagner - vfb8rk

Aaron Witzel - asy3fx

**Problem Space** _(original proposal, September; the final data and predictors are in [Data Sources](#data-sources) and [Decisions Made](#decisions-made))_:

We aim to create and compare prediction models (ones learned in class and outside the scope of the class) on Lantern Fly population in the US given a set of predictor variables describing the environment of these lantern flies to determine which factors affect their growth in population the most.
The predictor variables we will be using are:

- Latitude
- Longitude
- Climate (Temperature/Humidity/Sunlight/Rainfall)
- Host Plants (Categorical)
- Season
- Propogation Timeline (rate at which the Lantern Fly propogates)

Note: This is not the final list and is subject to change depending on available datasets in this space.

Some of the available datasets found so far are from sources such as 

- iNaturalist (Zenodo) - Lantern Fly historical sightings/population data
- USDA Forest Service Maps (FIA DataMart)
- Tree of Heaven distribution maps (eddmaps through University of Georgia)
- PRISM/Daymet (Temperature, Precipitation, other climate values)

_Final choice: climate comes from NOAA nClimDiv county data instead of PRISM/Daymet, and Tree of Heaven from USFS FIA and GBIF instead of EDDMapS; season and propagation-timeline predictors were not built (last year's count is used as the spread predictor)._




---

## Data Sources

Raw downloads are not committed; running the notebooks in order re-downloads them via [`src/data_sources.py`](src/data_sources.py) (exact URLs and parameters are there). Cleaned tables are committed in `data/processed/`.

| Source | What we use | Access | Function | Notebook |
|---|---|---|---|---|
| iNaturalist | Research-grade spotted lanternfly sightings (US) | API: `api.inaturalist.org/v1/observations` (taxon 324726, place 1) | `fetch_inat` | 01 |
| GBIF (iNaturalist dataset) | Observer effort (all-species observation counts) and Tree of Heaven sightings per county-year | API: `api.gbif.org/v1`, county facets mapped to FIPS | `fetch_gbif_county_counts`, `load_gadm_fips` | 02, 02c |
| NOAA nClimDiv | Monthly county temperature (avg, max, min) and precipitation | `ncei.noaa.gov/pub/data/cirs/climdiv` | `load_climate` | 01 |
| US Census cartographic boundaries 2020 | County outlines and FIPS codes | `www2.census.gov/geo/tiger/GENZ2020` | `load_counties` | 01 |
| lydemapr (Zenodo 7976229) | Field-survey lanternfly density, 2014–2021, for validating iNaturalist | `zenodo.org/records/7976229` | `load_lyde` | 02b |
| USFS FIA (EVALIDator API) | Host trees per county: Tree of Heaven, black walnut, maples, willows | `apps.fs.usda.gov/fiadb-api/fullreport` | `fetch_fia_hosts` | 02c |
| USDA ERS Rural-Urban Continuum Codes (2023; 2013 for CT) | Metro status, rural-urban code, population | `ers.usda.gov` data files | `load_county_features` | 02d |
| EPA Level III ecoregions | Ecoregion per county | EPA ecoregion shapefile (S3) | `load_county_features` | 02d |
| Census TIGER 2023 roads and rails | Interstate and rail density per county | `www2.census.gov/geo/tiger/TIGER2023` | `load_county_features` | 02d |

Data was downloaded October–November 2026; re-downloading adds newer records, so results may shift slightly.

---

## Project Roadmap

> _Drafted with AI assistance (Claude Code) from team notes and the DS6021 rubric; reviewed and edited by the team. Logged in the AI-usage documentation._

### Deliverables (due Sun 12/6, presentations 12/7)
- Slides (8–10, PDF/HTML) with a live app demo; 12 min including Q&A
- Raw **and** cleaned data, plus the code that turns one into the other
- Reproducible, commented GitHub repo with run instructions
- Publicly deployed app (Streamlit, approved by the professor)
- AI-usage document: AI-generated code flagged and how it was verified; any CLAUDE.md/prompts included. **No AI for written explanations or reflections.**

### Decisions Made
1. **Response:** log(1 + count) of research-grade iNaturalist sightings per county-year; observer effort is a predictor, not an offset (notebook 02). Counts track field-survey density (ρ ≈ 0.69, notebook 02b).
2. **Unit:** county × year.
3. **Scope:** eastern invasion region; county-years with ≥200 observations and full climate data; 2015–2025.
4. **Goal:** predict next-year sightings per county; coefficients and odds ratios for interpretation.
5. **Evaluation:** train 2015–2022, test 2023–2025; RMSE, MAE, R² (log scale) against baselines. No stakeholder-specific cost of error was set.
6. **Spread vs. environment:** last year's count is included (feature set B) and is the largest single improvement.
7. **Predictors:** effort, climate, location, last year's count, host plants, transport and land-use features (≥4 numeric and ≥4 categorical; full list in `src/modeling.py`).
8. **Hypotheses:** stated by the team in the presentation.

### Methodology
- **Validation:** temporal holdout with baselines (training mean, effort only, persistence).
- **Models:** OLS and Elastic Net (notebook 03; Elastic Net B has the best log-scale test RMSE) and a two-stage model (03c): logistic regression for whether a county has any sightings, with a cut-off tuned on validation years, then ridge regression for how many.
- **Unsupervised learning:** k-means county clusters (02e) on climate, Tree of Heaven and log rail/interstate density, with a table of which features separate the clusters.
- **Tracking:** every run in [`experiments/experiment_log.csv`](experiments/experiment_log.csv), same rows and metrics.

### Timeline
Followed the course's suggested timetable; the app and clustering came later than planned.

### Roles
_To be completed by the team before submission:_ data pipeline · EDA/visualization · modeling · unsupervised learning · app · presentation/AI documentation.

### Repository Structure
```
data/raw/        original downloads (not committed; re-created by src/data_sources.py)
data/processed/  cleaned, model-ready data
notebooks/       EDA and modeling notebooks
src/             reusable data and modeling code
experiments/     experiment log (every model run, same train/test rows)
app/             Streamlit dashboard and its small data files
presentations/   internal walkthrough deck (not the final presentation; open the .html in a browser)
docs/            AI-usage log, to-do list, notes
```

## Getting Started
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/jupyter lab notebooks/01_data_loading.ipynb
```
Run the notebooks in order: `01_data_loading` (data); the EDA notebooks `02_eda` (observer effort), `02b_inat_vs_lydemapr` (field-survey check), `02c_host_plants`, `02d_county_features` and `02e_clustering` (k-means county types); then the models `03_regularized_regression` (baselines, OLS, Elastic Net) and `03c_two_part_model_v2` (two-stage model: will a county have sightings, and how many). The first run downloads the data into `data/raw/` (about 10 minutes, mostly the iNaturalist API). Later runs use the cached files. AI usage is logged in [`docs/ai_usage.md`](docs/ai_usage.md).

## Modeling Table
All models use one shared county-year table: 8,773 rows (train 2015–2022: 5,305; test 2023–2025: 3,468), 51 columns.
- **Saved copy:** [`data/processed/model_table.csv`](data/processed/model_table.csv) (also `.parquet`), with the row count after each filter in `model_table_filter_steps.csv`.
- **Source of truth:** `build_model_table()` in [`src/modeling.py`](src/modeling.py), which shows every merge, filter and feature definition. Feature sets A and B are listed in `FEATURE_SETS` (C is defined but unused).
- **Use in a notebook:** `df = m.load_model_table()`, then `train, test = m.split(df)`. Log results with `m.log_experiment(...)`.
- **Rebuild after changing the code or the processed data:** `cd src && python modeling.py`

## Streamlit App
Pages: Spatial Distribution (maps, observed vs. predicted, host plants), County-Level Predictions (compare models by county), Model Evaluation (from the experiment log) and Project Overview. It reads only `app/data/` (~1 MB, committed) and the experiment log.

```bash
.venv/bin/streamlit run app/streamlit_app.py      # run locally
.venv/bin/python app/prepare_data.py              # rebuild app/data after model changes
```

Deployed on Streamlit Community Cloud from `main` (main file `app/streamlit_app.py`, installs [`app/requirements.txt`](app/requirements.txt)); it redeploys on every push.
