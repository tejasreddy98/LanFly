Team ToDos

- [ ] 1) review the code and confirm the iNaturalist query filters (research grade, US) are the ones we want.
- [x] 2) Review and handle missing data: (example: NOAA’s files mark missing temperatures as -99.90, not the -99.99 its documentation says.) _Handled in notebook 01 / `load_climate`._



## EDA ToDos (`notebooks/02_eda.ipynb`)

Each item: question --> chart(s) --> decision/problem it helps solve. (We'll need to write interpretations for each cell).

- [x] **1. Observer effort**: do sightings track lanternflies or iNaturalist usage? --> effort trends, log-log scatter, count vs. rate maps --> response variable choice
  - [ ] Team interpretation written _(moved out of the notebooks; see the shared Google Doc)_
  - [ ] Check Arlington, VA outlier (13% of all observations are SLF; possible targeted campaign) _(not pursued; mention as a caveat)_
- [ ] _Not pursued (future work)._ **2. Invasion spread**: how has SLF spread since 2014? --> map of first-detection year by county; new counties per year --> scope (region/years); possible "will county X be invaded next year?" response
- [x] **3. Response distribution**: share of zeros, skew, mean vs. variance --> Poisson vs. negative binomial, transforms, two-part model _(done: notebook 03 response check; negative binomial tried and removed; two-part model in 03b)_
- [ ] _Not pursued (future work)._ **4. Climate vs. invasion**: do invaded counties differ in climate from not-yet-invaded counties near the front? --> distributions of winter min temp, avg temp, precipitation --> hypotheses and predictor list
- [x] **5. Predictor correlation**: how correlated are the climate variables? --> correlation heatmap --> PCA / regularization justification _(done: heatmap in notebook 03; PCA dropped as not covered in class)_
- [ ] _Not pursued (future work)._ **6. Seasonality**: when in the year are SLF seen, by latitude? --> sightings by month/year --> which climate months matter; year vs. season time step
- [ ] _Not pursued (future work)._ **7. Data quality sensitivity**: do results change when dropping obscured or low-accuracy coordinates? --> county counts under different cutoffs --> cleaning thresholds
- [ ] _Not pursued (future work); k-means county clustering is in notebook 02e._ **8. Spatial clustering**: are neighboring counties similar? --> county vs. neighbor-average scatter --> validation design (spatial/temporal holdout)
- [x] **9. Assign Host-Plants to  counties** _(done: notebook 02c)_--> map county to known vegetations and do another effort analysis to look at proportion of vegetations and how they change with lanternfly observations. Help to determine if this is a feature we want to include in our model

**Order:** 1–3 decide the response variable (first model due 10/30); 4–6 inform predictors; 7–8 shape cleaning and validation.


## Modeling ToDos (`notebooks/03_regularized_regression.ipynb`, `03c_two_part_model_v2.ipynb`)

Preliminary Ridge / Lasso / Elastic Net on `log1p(slf_obs)` with log effort as a predictor; invasion region, county-years with ≥200 observations; train 2015–2022, test 2023–2025.

- [ ] Team interpretation written _(moved out of the notebooks; see the shared Google Doc)_
- [x] Decide whether feature set B's spread feature (last year's count) belongs in the final model _(yes: largest single improvement; README Decisions Made 6)_
- [x] Feature set A chose no penalty (alpha at the bottom of the grid): discuss whether regularization is needed for these predictors, or only once more features are added _(plain OLS added: A identical, B 0.524 vs. 0.520 for Elastic Net)_
- [x] Try a regularized Poisson / negative binomial model on `slf_obs` with log effort as a comparison; also a two-part model for the zeros (88% of county-years) _(negative binomial tried and removed; two-part model now in notebook 03c as a two-stage model; 03b removed 2026-12-06)_
- [x] Revisit the EDA 1b note: the log-log slope is about 0.53, so an effort *offset* (which fixes the slope at 1) isn't supported. Bears on the response-variable decision in EDA section 1. _(settled: effort is a predictor, not an offset)_
- [ ] _Not pursued (future work)._ Add a spatial holdout (e.g., hold out states) alongside the temporal one


## Submission checklist (due Sun 12/6, 11:59 pm)

- [ ] Final 8–10 slide presentation (slide 1: title, Group 8, members by last name; slide 2: executive summary)
- [ ] Recorded app demo (~2 min)
- [ ] Written interpretations and conclusions (team's own words)
- [ ] App overview page and chart captions rewritten by the team
- [ ] Name the four k-means clusters
- [ ] Teammates' own AI use added to `docs/ai_usage.md`
- [ ] README Roles section filled in
- [ ] One person submits the GitHub repo link (final slides easy to find)
