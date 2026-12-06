# Generative AI Usage Disclosure

Required by the DS6021 final project rubric. AI-generated code is marked with an
`# AI-GENERATED` header (or a note in the notebook's first cell). 

Written explanations/interpretations/reflections are done by hand. 

| Date | Tool | What | Files | How it was verified |
|---|---|---|---|---|
| 2026-10-27 | Claude Code (Claude Opus 5.5) | Data download/loading code and first notebook | `src/data_sources.py`, `notebooks/01_data_loading.ipynb`, `requirements.txt` | See below |
| 2026-10-28 | Claude Code (Claude Opus 5.5) | GBIF observer-effort loaders; EDA section 1 (observer effort) | `src/data_sources.py` (GBIF section), `notebooks/02_eda.ipynb` | See below |
| 2026-11-03 | Claude Code (Claude Opus 5.5) | Preliminary regularized regression (Ridge / Lasso / Elastic Net) | `notebooks/03_regularized_regression.ipynb`, `requirements.txt` (added scikit-learn) | See below |
| 2026-11-03 | Claude Code (Claude Opus 5.5) | lydemapr survey loader; iNaturalist vs. field-survey comparison (EDA 02b) | `src/data_sources.py` (lydemapr section), `notebooks/02b_inat_vs_lydemapr.ipynb`, `requirements.txt` (added scipy, statsmodels) | See below |
| 2026-11-03 | Claude Code (Claude Opus 5.5) | FIA host-tree and GBIF Tree of Heaven loaders; host-plant EDA (02c) | `src/data_sources.py` (host plants section), `notebooks/02c_host_plants.ipynb` | See below |
| 2026-11-17 | Claude Code (Claude Opus 5.5) | County categorical features: rural-urban codes, EPA ecoregions, interstates, rail, Census division (EDA 02d) | `src/data_sources.py` (county features section), `notebooks/02d_county_features.ipynb`, `requirements.txt` (added xlrd) | See below |
| 2026-11-17 | Claude Code (Claude Opus 5.5) | Shared modeling table, experiment log, negative binomial model (notebook 04; notebook later removed on 2026-12-05, runs kept in the log) | `src/modeling.py`, `notebooks/04_negative_binomial.ipynb`, `experiments/experiment_log.csv` | See below |
| 2026-11-20 | Claude Code (Claude Opus 5.5) | Streamlit app skeleton (map explorer, county predictions, model comparison) and its data prep | `app/streamlit_app.py`, `app/prepare_data.py`, `app/data/`, `app/requirements.txt`, `requirements.txt` (added streamlit, plotly) | See below |
| 2026-12-02 | Claude Code (Claude Opus 5.5) | Unsupervised learning: k-means county clusters; cluster labels tested as a feature (a PCA section was later removed because PCA was not covered in class) | `notebooks/02e_clustering.ipynb` (originally 05), `data/processed/county_clusters.csv`, `experiments/experiment_log.csv` (1 run) | See below |
| 2026-12-05 | Claude Code (Claude Opus 5.5) | Logged notebook 03's Ridge, Lasso and Elastic Net runs (A and B) to the experiment log; marked superseded negative binomial rows | `notebooks/03_regularized_regression.ipynb` (new section 8), `experiments/experiment_log.csv` | See below |
| 2026-12-05 | Claude Code (Claude Opus 5.5) | Removed duplicate models: Michael's two-part model moved to its own notebook on the shared table; his copy of notebook 03 (duplicate regression + superseded negative binomial) removed | `notebooks/03b_two_part_model.ipynb`, `notebooks/03_regularized_regression_michael.ipynb` (removed), `experiments/experiment_log.csv` | See below |
| 2026-12-05 | Claude Code (Claude Opus 5.5) | Added plain OLS (A, B) and baseline logging to notebook 03; removed the negative binomial model (notebook 04) at the team's request; app updated to match (OLS and two-part model added, negative binomial removed) | `notebooks/03_regularized_regression.ipynb`, `notebooks/04_negative_binomial.ipynb` (removed), `app/prepare_data.py`, `app/streamlit_app.py`, `app/data/model_predictions.parquet`, `experiments/experiment_log.csv` | See below |
| 2026-12-05 | Claude Code (Claude Opus 5.5) | Fixed duplicate county-years (GADM areas merged into one FIPS were not summed); rebuilt processed data, modeling table and all model results. Dashboard feature-set switch (A/B) with an A-vs-B comparison chart | `src/data_sources.py`, notebooks 02–03b (re-run), `data/processed/`, `experiments/experiment_log.csv`, `app/prepare_data.py`, `app/streamlit_app.py`, `app/data/` | See below |
| 2026-12-06 | Claude Code (Claude Opus 5.5) | Added EPA Level II ecoregion (`ecoregion_l2`) to the county features and modeling table, to group the small Level III regions | `src/data_sources.py`, `src/modeling.py`, `data/processed/county_features.parquet`, `data/processed/model_table.*` | See below |
| 2026-12-06 | Claude Code (Claude Opus 5.5) | Added `rucc_group` (rural-urban codes in 4 bands) and `has_rail` (0/1) to the modeling table; notebook 02d re-run with `ecoregion_l2` in place of Level I/III | `src/modeling.py`, `data/processed/model_table.*`, `notebooks/02d_county_features.ipynb` | See below |
| 2026-12-06 | Claude Code (Claude Opus 5.5) | Redefined feature sets A and B to include the county categorical features (census division, Level II ecoregion, rural-urban group, interstate, rail) as 0/1 columns; re-ran notebooks 03, 03b, 02e and rebuilt the app's model data | `src/modeling.py`, `data/processed/model_table.*`, `notebooks/03_regularized_regression.ipynb`, `notebooks/03b_two_part_model.ipynb`, `notebooks/02e_clustering.ipynb`, `experiments/experiment_log.csv`, `app/streamlit_app.py`, `app/data/model_predictions.parquet`, `app/data/elasticnet_coefficients.csv` | See below |
| 2026-12-06 | Claude Code (Claude Opus 5.5) | Clustering reworked: k-means on 7 continuous features (climate, `log_toh_rate_train`, log rail/interstate density) after trying binary flags, Gower + k-medoids and hierarchical clustering; feature-separation table (means, medians, centroids, eta², Kruskal-Wallis); profile-based map colors; Elastic Net and logging removed from the notebook | `notebooks/02e_clustering.ipynb`, `data/processed/county_clusters.csv`, `experiments/cluster_feature_separation.csv` | See below |
| 2026-12-06 | Claude Code (Claude Opus 5.5) | Feature set A: `has_interstate` / `has_rail` replaced by log rail and interstate density, `fia_toh_present` added (A 27, B 28 predictors); notebook 03 reduced to OLS and Elastic Net; new two-stage notebook 03c; notebook 03b removed; app rebuilt on notebooks 03 and 03c | `src/modeling.py`, `data/processed/model_table.*`, `notebooks/03_regularized_regression.ipynb`, `notebooks/03c_two_part_model_v2.ipynb`, `experiments/experiment_log.csv`, `app/prepare_data.py`, `app/streamlit_app.py`, `app/data/*` | See below |

## Verification: 2026-10-27 data loading
- **iNaturalist:** 98,859 rows vs. 98,856 from the API's `total_results` at the start (3 new sightings during the download); 0 duplicate IDs. The first attempt died silently at 23,800 rows, so the download was made resumable with retries.
- **NOAA climate:** spot-checked Philadelphia (42101) 2023 monthly averages against expected seasonal values (Jan ~42 °F, Jul ~79 °F). Checked min/max of every column after parsing, which caught that missing temperatures are `-99.90` rather than the documented `-99.99`.
- **County join:** compared climate FIPS codes with Census FIPS codes. Found and fixed the Connecticut mismatch (switched to 2020 boundaries) and documented the remaining gaps (DC, Lexington VA, NOAA code 24511).
- **Still to do by the team:** review the code and confirm the iNaturalist query filters (research grade, US) are the ones we want.

## Verification: 2026-10-28 observer effort
- **GBIF taxon key** 5157899 confirmed as *Lycorma delicatula* via `/species/5157899`.
- **GADM → FIPS county matching:** every lower-48 Census county checked for a match. Fixed accented names (Doña Ana), GADM labeling Fairfax City as a county, and two renamed/merged counties. Four cities that GADM merges into their same-named county are documented as a limitation.
- **Counts:** GBIF lanternfly total (~70k) is consistent with GBIF holding ~73% of the iNaturalist API's records.
- **Charts** were checked visually against the printed tables.

## Verification: 2026-11-03 regularized regression
- **Response variable:** the first choice was the log rate per 10k observations. Before modeling, the EDA 1b log-log slope was recomputed from the saved data: 0.51 (r = 0.39, n = 1,080). Dividing by effort assumes a slope of 1, so the response was changed to `log1p(slf_obs)` with `log(all_obs)` as a predictor. The notebook reproduces the 0.51 (0.57 on the modeling table).
- **Modeling table:** row counts printed at each filter step (35,827 → 8,790). The 15 rows dropped for missing climate are DC and Lexington, VA, both already-known NOAA gaps. Asserts confirm no missing values in the predictors or the response.
- **Leakage checks:** an assert confirms train (2015–2022) and test (2023–2025) years don't overlap. The lag feature is built by shifting the year forward by 1, so it only uses the previous year. CV folds are expanding-window by year (printed in the notebook).
- **Penalty grid:** on the first run, feature set A chose the smallest alpha on the grid. The grid was widened from 1e-4 to 1e-6 and A still chose the smallest value, so the notebook flags this with an `alpha_at_grid_edge` column and a note that A is effectively OLS. Feature set B's alphas are inside the grid.
- **Baselines:** every model is compared with the training mean, effort-only OLS and persistence. On the test years, persistence has a lower MAE (0.214) than the best model, ElasticNet (B) (0.251), even though the best model's RMSE is lower (0.525 vs. 0.556). The table reports both.
- **Charts** were checked visually against the printed tables (coefficient bars against the coefficient table, the CV alpha line against the chosen alpha).
- **Run:** executed end to end in the `ds6021` conda environment (Python 3.12, scikit-learn 1.9.0) with no errors.

## Verification: 2026-11-03 iNaturalist vs. lydemapr (02b)
- **Source checked:** Zenodo record 7976229 (v1.0.0, 2023). Column definitions taken from its `_Metadata` file. Inspected every source and collection method before filtering.
- **Independence:** lydemapr includes 11,181 iNaturalist rows and 269,380 public-hotline reports. Both are dropped; only field surveys (PDA, other state agencies, USDA; 377,829 records, 2014–2021) are used as the reference.
- **Parsing:** `lyde_established` loads with mixed types, so it is read as a nullable boolean (78k missing values kept as missing, not counted as False). Verified every `lyde_present == False` record has density "Unpopulated".
- **County join:** 0.18% of survey points fall outside any county.
- **Errors fixed during the run:** nullable booleans broke the mean aggregation, and SciPy's `spearmanr` failed on pandas columns under NumPy/Python 3.14; both converted to plain floats/arrays. Results were rechecked after each fix.
- **Thresholds are choices, not findings:** ≥10 survey points per county-year and ≥5% established for "established". The notebook states both; results may change with different cutoffs.
- **Charts** checked against the printed tables. The "High" density group has n = 3 and is flagged as too small to interpret.

## Verification: 2026-11-03 host plants (02c)
- **FIA API:** the parameter pages don't list the evaluation codes in a usable form, so the most recent evaluation group per state was parsed from the `wc` table and a single-state query (Delaware) was inspected by hand before running all 48 states. Berks County, PA was spot-checked (maples ~19% of live trees, Tree of Heaven present).
- **FIA species codes:** Tree of Heaven 341, black walnut 602, maples 313–322, willows 920–929 (FIA species list). Standard errors within a host group are combined assuming independence, which is noted in the code as an approximation.
- **Coverage checked:** 2,724 of 3,108 lower-48 counties have FIA data. The gaps (west Texas/Plains, 34 Virginia independent cities including Arlington) are reported in the notebook.
- **Noise checked:** median relative SE of Tree of Heaven estimates is 93%. The notebook states that FIA zeros mostly mean "not sampled on forest plots".
- **GBIF taxon key** 3190653 confirmed as *Ailanthus altissima* (exact, accepted) via `/species/match`.
- **Caveats added after reviewing results:** geographic confounding with distance from PA, and shared reporting between lanternfly and Tree of Heaven campaigns inflating the GBIF correlation.
- **Run:** both notebooks executed end to end in the project `.venv` (Python 3.14) with no errors.

## Verification: 2026-11-17 county features (02d)
- **Sources checked before use:** every download URL was tested; the USDA plant hardiness zone file was unavailable (404) and was dropped, since it would largely duplicate winter temperature.
- **Rural-urban codes:** 8 counties were missing after the join, all in Connecticut, because the 2023 file uses CT's new planning regions. Filled from the 2013 edition (population 2010) and flagged in `rucc_source`. Final table has no missing values (3,108 lower-48 counties).
- **Spot checks:** Manhattan, Arlington and DC are code 1 (large metro) with interstates and rail; Berks County, PA is code 2 in the Ridge and Valley ecoregion.
- **Geometry:** lengths and areas computed in CONUS Albers (EPSG:5070). Ecoregion boundaries simplified at 500 m before taking each county's largest-area ecoregion.
- **Finding flagged in the notebook:** Level I ecoregion has only 2 testable groups in the invasion region, so Level III is the usable version.
- **Run:** executed end to end in the project `.venv` with no errors.

## Verification: 2026-11-17 modeling table and negative binomial (04, later removed)
- **Shared table reproduces notebook 03 exactly:** same filter steps and row counts (35,827 → 8,790; train 5,309, test 3,481), persistence baseline RMSE 0.556 / MAE 0.214, and Elastic Net (B) re-fitted with notebook 03's settings scores RMSE 0.525 / MAE 0.251, matching the reported values.
- **Leakage:** the Tree of Heaven sighting rate added in feature set C uses training years (≤2022) only; scalers are fitted on training years only.
- **Fitting problems found and fixed:** the first optimizer (BFGS from default start) failed to converge for feature set B and produced infinite α. The model is now started from the Poisson solution with Newton's method, falling back to BFGS; all three feature sets converge (reported in the notebook).
- **Scoring choice checked:** log1p of the NB predicted mean made the model look much worse than its training fit implied, because high α drags the mean up. The notebook scores the simulated expected log1p(count) instead (4,000 draws, fixed seed), which is the fair counterpart to models fitted on log1p(count). Both are explained in the notebook.
- **Claims checked against data:** largest test-year count (1,723) verified before being quoted; zero shares and per-year errors computed directly.
- **Result reported as is:** NB trails Elastic Net and persistence on every test year; the notebook diagnoses why (distribution shift, explosive extrapolation, collinear climate coefficients) rather than tuning until it looks better.
- **Run:** executed end to end in the project `.venv` with no errors.

## Verification: 2026-11-20 Streamlit app (app/)
- **Model reproduced:** `app/prepare_data.py` refits Elastic Net (B) with notebook 03's alphas, l1 ratios and expanding-window CV on the shared table; test scores (RMSE 0.5248, MAE 0.2513, R² 0.8345) match the experiment log exactly.
- **Bug found and fixed:** the first export merged county names twice (duplicate `state_x`/`state_y` columns), which crashed the app on load; fixed by using the names already in the county-year table.
- **Pages tested:** Streamlit's headless `AppTest` loaded all four pages and every map option with no exceptions; the map was also checked visually in a browser.
- **Self-contained deploy:** the app reads only `app/data/` (~1 MB, committed) and `experiments/experiment_log.csv`, never `data/raw` or the network.
- **Written text is a placeholder:** the About page and chart captions were drafted by AI and must be rewritten by the team (course rule on written explanations).

## Verification: 2026-12-02 k-means clustering (02e, originally 05)
- **No outcome leakage:** clusters use only predictor features averaged over training years (2015–2022); lanternfly counts are never an input.
- **Bug found and fixed:** 115 counties enter the modeling sample only in the test years and initially got no cluster, so 196 test rows were silently treated as cluster 0. They are now assigned to the nearest fitted cluster from their own predictor values, and the notebook asserts every train and test row has a cluster.
- **Choice of k made by a stated rule:** the highest silhouette for k ≥ 3 (k = 4, silhouette 0.248), shown next to the elbow plot.
- **Reference reproduced:** Elastic Net (B) refitted in the notebook scores RMSE 0.5248, matching the experiment log, so the cluster run is compared on identical rows and settings.
- **Run:** executed end to end in the project `.venv` with no errors.

## Verification: 2026-12-05 logging notebook 03 models
- **Logged, not refitted differently:** a new section 8 in notebook 03 logs the models the notebook already fits, after re-running it end to end. Scores match the notebook's own comparison table, and Elastic Net (B) matches its earlier log row (RMSE 0.5248, MAE 0.2513, R² 0.8345).
- **Notes recorded per run:** chosen penalty (alpha, l1 ratio); all three feature-set A models hit the smallest penalty on the grid, so they are flagged as effectively unregularized least squares.
- **Old runs kept:** Michael's two negative binomial rows stay in the log, with a note that they are superseded by notebook 04 and not comparable (one did not converge; the other uses mean-based scoring).

## Verification: 2026-12-05 two-part model moved to 03b
- **Model code unchanged:** Michael's two-part section (logistic presence model + ridge on positive counts, combined as P × amount) was copied as written; only the data setup now uses `src/modeling.py` instead of a copy of notebook 03's table code.
- **Reproduces exactly:** on the shared table it gives the same results as Michael's notebook: test RMSE 0.515, MAE 0.218, R² 0.840 (set B); presence AUC 0.930 and 0.858; identical odds ratios.
- **Nothing lost:** the removed notebook's other content duplicated notebook 03 cell for cell, plus a negative binomial superseded by notebook 04. It remains in the git history, and its experiment-log rows are kept with notes.

## Verification: 2026-12-05 OLS added, negative binomial removed
- **OLS:** plain least squares (standardized predictors, no penalty) on feature sets A and B, fitted on the same rows and split as the regularized models. Set A matches the regularized A models (RMSE 1.229), consistent with their penalties falling to the grid minimum; set B scores RMSE 0.529 vs. 0.525 for Elastic Net.
- **Baselines moved:** notebook 03 now logs the three baselines it already computed; their scores are identical to the rows notebook 04 had logged.
- **Negative binomial removed:** notebook 04 deleted (kept in git history). Its experiment-log rows are kept with a "KEPT FOR THE RECORD" note, and the app's Model Evaluation page hides rows marked that way.
- **App rebuilt and tested:** `app/prepare_data.py` now fits OLS (B) and the two-part model (B) as in notebooks 03 and 03b; the two-part test RMSE in the app data (0.5152) matches notebook 03b. All four pages load with no errors in Streamlit's headless test, with every model selected.

## Verification: 2026-12-05 duplicate county-year fix and feature-set switch
- **Bug found while testing the dashboard:** the app counted 1,459 counties for 2025 instead of about 1,197. Cause: GBIF reports some former independent cities (Clifton Forge, Bedford city) as their own areas, which map to the surrounding county's FIPS (Alleghany 51005, Bedford 51019); their counts were not summed, so those county-years appeared more than once and joins multiplied them (Bedford 2025 appeared 8 times in the modeling table).
- **Fix at the source:** `fetch_gbif_county_counts` now sums counts per FIPS-year. The effort table has no duplicates; the modeling table has 8,773 unique county-years (train 5,305, test 3,468), down from 8,790 rows.
- **Everything downstream re-run:** notebooks 02, 02b, 02c, 02d (processed tables), the modeling table, 02e, 03 and 03b, and the app data. All test RMSEs fell by about 0.005 and the ranking is unchanged (two-part B 0.509, Elastic Net B 0.520, persistence 0.551, two-part A 1.201). Clusters unchanged (same k and labels). EDA statistics quoted in the slides are unchanged at the precision shown, except the effort log-log slope (0.51 → 0.53).
- **Feature-set switch:** the app fits every model for both feature sets; its scores match the experiment log for all 11 models. Every page was tested under both A and B with Streamlit's headless test.

## Verification: 2026-12-06 Level II ecoregion
- **Same source, same assignment:** `_county_ecoregions` now also reads `NA_L2NAME` from the EPA `us_eco_l3.zip` already used for Level III. Re-running it reproduced the existing `ecoregion_l3` and `ecoregion_l1` for all 3,108 counties with zero mismatches, and every Level III region falls in exactly one Level II region.
- **Data files updated without a full rebuild:** `ecoregion_l2` was joined by FIPS into the saved `county_features.parquet` and modeling table (placed after `ecoregion_l3`, where `build_model_table()` puts it). All other columns and the 8,773 rows were checked to be identical to before. No model results change, because no feature set uses ecoregions yet.
- **Result:** 34 Level III regions in the modeling table group into 8 Level II regions. The smallest, Temperate Prairies, still has only 49 rows (22 in training).

## Verification: 2026-12-06 rucc_group, has_rail and notebook 02d
- **Same definitions as notebook 02d:** `rucc_group` uses the notebook's bands (1, 2–3, 4–6, 7–9), now stored as `RUCC_BINS`/`RUCC_LABELS` in `src/modeling.py`; every row's group was checked against its `rucc_2023`. `has_rail` is the county-features flag stored as 0/1, like `has_interstate`.
- **Data files updated without a full rebuild:** both columns were joined by FIPS into the saved modeling table, in the positions `build_model_table()` gives them. All other columns and the 8,773 rows were checked to be identical. No feature set uses them yet, so no model results change.
- **Notebook 02d:** re-run with `ecoregion_l2` in the feature summary and Kruskal-Wallis test (6 groups, H = 19.15, p = 0.002; Level I had 2 groups, p = 0.49). All other outputs are unchanged.

## Verification: 2026-12-06 feature sets A and B redefined
- **New definitions (`FEATURE_SETS` in `src/modeling.py`):** A = the original 7 predictors (effort, 4 climate, latitude, longitude) + 18 categorical 0/1 columns: 6 census divisions (baseline South Atlantic), 7 Level II ecoregions (baseline Southeastern USA Plains, the largest), 3 rural-urban groups (baseline 1 large metro), `has_interstate`, `has_rail`. B = A + `lag_log_count`. C (unused) dropped `is_metro`, which is an exact combination of the rural-urban columns. `build_model_table()` now checks that every category level is either a 0/1 column or the baseline.
- **Table:** the 10 new 0/1 columns were added to the saved modeling table by FIPS (8,773 rows, other columns identical); each row has at most one 1 per group. Notebook 03 now takes A and B from `src/modeling.py` instead of defining them itself, and joins the categorical columns from the shared table; its rows are unchanged.
- **Results (test RMSE, old → new):** Elastic Net A 1.225 → 1.154; two-part A 1.201 → 1.071; Elastic Net B 0.520 → 0.524; two-part B 0.509 → 0.537; Elastic Net B + clusters 0.517 → 0.524. The categorical features help A but not B, where last year's count already carries most of the signal. Persistence (0.551) is unchanged and still beaten by every B model.
- **Old runs kept:** the previous A/B rows of notebooks 03, 03b and 02e stay in the experiment log with feature set `A (v1)`, `B (v1)` or `B+clusters (v1)` and a "KEPT FOR THE RECORD" note, so the app hides them.
- **App:** `app/prepare_data.py` was run on the saved modeling table (a full rebuild needs raw GBIF downloads not available in this session); its 11 test RMSEs match the experiment log exactly. Every page was loaded under both feature sets with Streamlit's headless test, with no errors. Clusters (`county_clusters.csv`) are unchanged.

## Verification: 2026-12-06 clustering on continuous features (02e)
- **Approach tried and dropped, with evidence in the notebook history:** k-means with the 0/1 flags produced a cluster that was exactly the 84 counties without rail; Gower distance (k-medoids, then average-linkage hierarchical) produced clusters that were just the combinations of the three flags (eta² 0.75–1.0 for the flags, under 0.07 for climate). Final version: k-means on z-scored continuous features, densities log-transformed (skew 6.5 → about 0).
- **Checks:** k = 3 chosen by silhouette (0.27, k ≥ 3 rule); all clusters 300+ counties; lanternfly counts never used to fit; Kruskal-Wallis on test-year sightings p ≈ 1e-158 (cluster 1 has sightings in 46% of county-years vs 8%). Map colors are assigned from centroids, not cluster numbers, and the map was viewed after each change.

## Verification: 2026-12-06 feature sets, notebook 03, two-stage notebook 03c, app
- **Feature sets:** `FEATURE_SETS` printed after each change (A 27, B 28); log densities computed from columns already in the saved table and added to it (no raw rebuild needed); `load_model_table()` adds them to older saved tables.
- **Notebook 03:** re-run top to bottom; results essentially unchanged by the new features (Elastic Net B 0.5226 → 0.5225; A 1.1505). Previous runs kept in the log as `A (v2)` / `B (v2)` (flag version) and `A (v3)` / `B (v3)` (raw densities).
- **Notebook 03c:** cut-off chosen only on validation years 2019–2022 (out-of-fold refits), never on the test years; smearing back-transform tried and dropped because it over-corrected set B (128% of the actual total vs 92% without). Test results B: F1 0.796 vs persistence 0.785, AUC 0.946, log RMSE 0.529, count bias −1.1.
- **App:** `app/prepare_data.py` reproduces every notebook test RMSE exactly (OLS/Elastic Net A 1.1505, B 0.5253 / 0.5225; two-stage A 0.8527, B 0.5292; persistence 0.5511). Every page under both feature sets and every map variable loaded without errors in Streamlit's headless test (`streamlit.testing`); Model Evaluation page screenshotted. The app reads only notebook 03 and 03c rows from the log.
- **03b removed:** its log rows are kept for the record; README, to-do list and app no longer reference it.

## Prompts
Prompts were given conversationally in Claude Code. Key requests:
1. "Given that description, what other questions need to be answered to define the project scope and objectives?"
2. "Condense questions and direction in a README form so that we have a roadmap for the project."
3. "Work on getting data loaded into the notebook" (iNaturalist + climate; Python with requirements.txt).
4. "Looking at the data, what do you see as the best ways to continue EDA?" then "Let's work on these 1 at a time" (started with observer effort).
5. "Make a new notebook that runs a preliminary regression model with regularization on the dataset in the EDA notebook" (scope, feature sets and response chosen by the team in follow-up questions; the response was changed after asking "why are we using log rate here?").
6. Planning summaries from two other Claude chats (first-model planning; lanternfly data sources and modeling notes) were pasted in and condensed. Decisions made by the team from them: keep everything in Python, compare iNaturalist with lydemapr, and predict population numbers rather than classification.
7. "Compare inaturalist data with lydemapr for now."
8. "Can we get host plant data as well?"
9. "Let's get a few more categorical features in the set."
10. "Before we build spread features, does it make sense to add another model?" then "Set up both [modeling table and experiment log] and start the negative binomial."
11. "Let's work on the dashboard/application portion of the project" (framework chosen by the team: Streamlit, approved by the professor).
12. "Where did we use unsupervised learning?" then "Pull first and start notebook 05" (k-means and PCA plan proposed by Claude and approved by the team), then "We didn't really cover PCA in class, so let's take that analysis out of the project."
13. "Would the notebook fit better sequentially above the regularization and binomial models?" then "Rename it to 02e and update the references" (clustering moved into the EDA sequence).
14. "Log the unlogged linear models. Let's keep old experiments to be thorough, but make a note."
15. "Before we commit and push, let's address the duplicate models in the notebooks."
16. "Yes, add OLS, and let's remove the negative binomial model."
17. "Go ahead with 1-7, then let me review" (repo tidy-up: README data sources and decisions, to-do status, walkthrough deck labeled internal).
18. "In the dashboard, let's add a way to toggle between each feature set ... in a clear and obvious comparison" (feature set A is the presentation default).
19. "How much impact is this bug having?" then "Yes, fix it at the source, then commit and push."
20. "How many unique regions are in ecoregion_l3?" then "How would we merge them into other groups" then "Let's add ecoregion_l2" (EPA Level II grouping proposed by Claude, chosen by the team).
21. "Can we rerun [02d] but make sure ecoregion_l2 is used instead of l1 or l3" then "Add rucc_group and has_rail to the model table."
22. "Change A to add ecoregion_l2, census_division, rucc_group, has_interstate, and has_rail and B to have all of the new A's features as well as lag_log_count."
23. "Let's look at the clustering notebook ... cluster by only climate features, tree of heaven features and has_rail, has_interstate and a table where we compare feature means, medians, centroids across the clusters"; then Gower distance, hierarchical clustering, and finally "Just use k-means clustering since all variables we are using now are continuous" with rail/interstate density.
24. "I want to figure out how to classify whether a county will have lanternfly sightings in the next year (logistic regression) and then figure out how many ... without our predictions being pulled down" then "make a copy of 3b and rebuild it with your changes" (negative binomial excluded by the team; smearing later removed).
25. "Remove has_interstate and has_rail and replace them with the continuous rail and interstate densities in our feature set A. Let's also add fia_toh_present" then "use the log versions."
26. "Update the app to reflect the new features and use 03 and 03c results. Do not make it use anything from 03b" then "remove the 03b notebook and confirm the other notebooks and app are ready to push."

## 2026-12-06: Tree of Heaven added to feature set A
- **Change:** `log_toh_rate_train` (GBIF Tree of Heaven sightings per 10k iNaturalist observations, training years ≤2022 only) moved from feature set C into A, so A has 26 predictors and B 27. C keeps the FIA flags and road/rail density.
- **Check before the change:** plain OLS on the saved model table, same split: A test RMSE 1.1543 → 1.1505 (R² 0.197 → 0.202); B + host features 0.5264 → 0.5250. Small gain; caveats from 02c apply (geographic confounding with distance from PA, shared reporters with lanternfly campaigns).
- **Re-run:** notebooks 03, 03b and 02e, and `app/prepare_data.py` (run on the saved model table because the raw GBIF caches weren't available; same rows). Notebook 03 now merges `log_toh_rate_train` from the shared table along with the categorical columns. Results: A (OLS/Ridge/Lasso/Elastic Net) 1.1543 → 1.1505; two-part A 1.0713 → 1.0516; Elastic Net B 0.5244 → 0.5226; two-part B 0.5366 → 0.5365; B+clusters 0.5236 → 0.5224. The log from before the change is saved at `Claude outputs/experiment_log_before_toh_2026-12-06.csv`.
