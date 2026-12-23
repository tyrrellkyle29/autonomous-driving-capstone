# Stage 7 — Tesla accident and Autopilot safety analysis

## Findings at a glance

The supplied historical dataset contains 294 identified fatal-accident cases and 353 reported deaths from April 2, 2013 through January 17, 2023. The verified Autopilot-deaths field is positive in 16 cases and sums to 19 deaths, while the broader verified-plus-NHTSA-SGO field is positive in 24 cases and sums to 27. These are recorded case counts, and they do not establish whether Autopilot increases or decreases road risk. The dataset lacks comparable manual-driving records, total crashes and miles driven by operating mode.

![Summary of recorded fatal accidents and Autopilot indicators](figures/stage-07-tesla-analysis.png)

## Step 1 — Verify and prepare the source

`src/analyze_tesla_safety.py` reads the original `Tesla - Deaths.csv` and the Stage 2 cleaned case export. It checks the original SHA-256 and reconciles 307 raw rows to 294 distinct case IDs (1–294) and 13 non-case rows. Every original case field is compared to its corresponding source row. Five date/year inconsistencies remain flagged. The analysis uses the calendar year derived from the supplied Date field, with a sensitivity calculation excluding those cases.

It normalizes Holland to Netherlands while retaining raw country values, accepts identified USA postal state codes, and keeps `HA` as unverified rather than assuming Hawaii. It retains two ambiguous vehicle-model codes (`1` and `2`) as unverified. The 181 unknown model records remain in the denominator. The two unnamed fields, source URLs, narrative descriptions, notes and deceased-person names are preserved locally but excluded from aggregate analytics because they are not required for the requested calculations.

Numeric values greater than zero are positive indicators. Dashes, blanks and other nonnumeric values remain unknown or unrecorded. There are no explicit zeros in the casualty and Autopilot fields used here. This convention prevents classifying missing Autopilot information as confirmed inactivity. Record grain is one fatal-accident case, while `Deaths` is the number of reported fatalities within the case.

## Step 2 — Analyze accident timing

| Calendar year derived from Date | Fatal cases | Reported deaths | Verified Autopilot field-positive cases | Verified Autopilot deaths recorded |
| --- | ---: | ---: | ---: | ---: |
| 2013 | 2 | 3 | 0 | 0 |
| 2014 | 4 | 6 | 0 | 0 |
| 2015 | 5 | 5 | 0 | 0 |
| 2016 | 15 | 16 | 2 | 2 |
| 2017 | 11 | 11 | 0 | 0 |
| 2018 | 18 | 21 | 2 | 2 |
| 2019 | 46 | 50 | 5 | 6 |
| 2020 | 39 | 47 | 1 | 1 |
| 2021 | 58 | 75 | 1 | 1 |
| 2022 | 93 | 116 | 5 | 7 |
| 2023 (through Jan 17) | 3 | 3 | 0 | 0 |
| **Total** | **294** | **353** | **16** | **19** |

2022 had the highest recorded case count (93) and reported deaths (116). The 2023 period is incomplete, with coverage through January 17 only. Recorded counts increased from 58 cases in 2021 to 93 in 2022, but changes in fleet size, driving exposure, and reporting coverage cannot be separated using this dataset. All three 2023 records have source Year discrepancies. Excluding all five flagged cases yields 289 cases and 348 deaths; 2022 falls from 93 to 92 cases and remains the largest observed annual count. 2020 falls from 39 to 38. The original dates have not been independently source-verified.

The exact-date grouped table contains 263 observed dates and a maximum of three cases on any one date. Day-of-week counts were Saturday 53, Sunday 49, Friday 45, Monday 43, Wednesday 41, Tuesday 35, and Thursday 28. These are counts of recorded cases, not risk per day or exposure-normalized rates. The exact daily, annual and weekday tables by country and state are available under `data/stage-07/` (`day_country_state.csv`, `year_country_state.csv`, `weekday_country_state.csv`). They contain observed groups only, not assumed zero events on days absent from the source.

## Step 3 — Analyze geographic distribution

| Country | Recorded cases | Reported deaths |
| --- | ---: | ---: |
| USA | 215 | 261 |
| China | 16 | 20 |
| Germany | 11 | 16 |
| Canada | 10 | 12 |
| Netherlands (including Holland) | 9 | 9 |
| Other 17 countries | 33 | 35 |
| **Total** | **294** | **353** |

The USA accounts for 215 of 294 cases (73.13%). Within the USA, California has 91 cases and 110 reported deaths, followed by Florida with 32 cases and 40 deaths, Georgia with nine cases and nine deaths, Arizona with eight cases and 11 deaths, and Pennsylvania with seven cases and eight deaths. California's 91 cases are 42.33% of US records. Counts describe where incidents were recorded, not where travel is more dangerous. Complete country and state groupings reconcile to all 294 cases. State information is unavailable for the non-USA records, and one USA record contains the unverified code `HA`.

## Step 4 — Analyze fatality counts and fatality-related fields

| Deaths per case | Cases |
| --- | ---: |
| 1 | 247 |
| 2 | 38 |
| 3 | 6 |
| 4 | 3 |
| Total | 294 |

There were 47 multiple-fatality cases (15.99% of cases) and an average of 1.20 deaths per recorded case.

| Source field | Positive cases | Share of all fatal cases | Numeric field total | Dash or blank cases |
| --- | ---: | ---: | ---: | ---: |
| Tesla driver | 117 | 39.80% | 117 | 177 |
| Tesla occupant | 43 | 14.63% | 48 | 251 |
| Other vehicle | 110 | 37.41% | 130 | 184 |
| Cyclists / Peds | 44 | 14.97% | 46 | 250 |

The `Tesla driver` field identifies 117 driver-fatality cases, and the `Tesla occupant` field identifies 43 cases with at least one recorded occupant fatality. At least one of those two fields is positive in 139 cases (47.28%). The cyclist/pedestrian field is positive in 44 cases, including 42 cases with value one and two cases with value two. One case contains positive driver or occupant and cyclist/pedestrian indicators together. The `Other vehicle` field is positive in 110 cases. The course description refers to collisions, but these numeric fields frequently reconcile as casualty counts and the source is restricted to fatal events. Thus 110 is the observed positive-field frequency, not a count of all possible Tesla collisions with other vehicles. Similarly, cases with unrecorded cyclist/pedestrian values may still involve those road users.

The four numeric casualty fields total 341, which is 12 below the independently reconciled 353 recorded deaths. The discrepancy occurs in eight cases with no numeric role values. The `TSLA+cycl / peds` combined field has a numeric total of 210 and may overlap the separate fields, so it is retained separately and never added to total deaths. The exact eight cases and source-field values are inspectable in the machine-readable report. This is an incomplete casualty breakdown, not evidence of another 12 independently classified deaths.

## Step 5 — Compare vehicle models

| Source model grouping | Cases | Recorded deaths | Verified Autopilot field deaths |
| --- | ---: | ---: | ---: |
| Model S | 45 | 53 | 5 |
| Model 3 | 39 | 47 | 7 |
| Model X | 17 | 19 | 1 |
| Model Y | 10 | 13 | 1 |
| Unknown | 181 | 219 | 5 |
| Unverified code 1 | 1 | 1 | 0 |
| Unverified code 2 | 1 | 1 | 0 |
| **Total** | **294** | **353** | **19** |

Only 111 of the 294 cases (37.76%) have an identified S, 3, X or Y model code. Model S has the largest recorded count among known models, but 183 unknown or unresolved records limit the comparison. Model-specific sales, miles driven and time in service are unavailable, so counts cannot rank model safety.

## Step 6 — Analyze Autopilot-related records

| Dataset field | Positive case count | Share of fatal cases | Numeric field sum | Dash or blank cases |
| --- | ---: | ---: | ---: | ---: |
| Autopilot claimed | 35 | 11.90% | 38 | 259 |
| Verified Tesla Autopilot Deaths | 16 | 5.44% | 19 | 278 |
| Verified Tesla Autopilot Deaths + All Deaths Reported to NHTSA SGO | 24 | 8.16% | 27 | 270 |

The claimed field's numeric sum is 38 and the 35 positive cases include 43 total recorded deaths; the precise nature of a claim is not consistently established by the supplied metadata. We do not interpret that field as independent verification of automation use. The 16 cases with positive verified-death values total 19 dataset-coded verified deaths. All 16 appear in the broader verified-plus-SGO field. The broader field includes eight additional cases and eight additional recorded deaths. Two verified cases have a blank claimed field, illustrating why blank is not a negative status. Thirteen claim-positive cases have neither of the other two indicators positive, eight are positive in the broader field only, fourteen are positive in all three fields, and two have only the verified and broader indicators. In total, 37 cases have some positive Autopilot-related indicator and 257 have none recorded; the latter group is not confirmed as manual driving. Do not add 35, 16 and 24 as distinct cases because the fields overlap.

The verified field is missing/dash in 278 cases (94.56%). These results describe the assignment's historical dataset and its own verification labels. They are neither a complete census of Autopilot crashes nor independently verified causal attribution. The National Highway Traffic Safety Administration also notes in its [Level 2 crash-reporting summary](https://www.nhtsa.gov/sites/nhtsa.gov/files/2022-06/ADAS-L2-SGO-Report-June-2022.pdf#page=4) that reporting counts are not adjusted for exposure such as driving miles, and differences in reporting systems and telemetry affect availability. A comparative fatal-crash risk analysis would require verified automation status, miles or other comparable exposure, representative crash data including nonfatal events, and appropriate controls for conditions and drivers.

## Step 7 — Verify results and preserve evidence

- Source reconciliation: all 307 records accounted for, 294 unique identified cases and 353 reported deaths. Independently recomputed from the raw CSV.
- Each original case field matches the source row; all aggregate case and death counts reconcile across years, dates, weekdays, countries, states and models. Headline casualty and Autopilot values independently recomputed from the source.
- The 18 project integrity checks passed before and after the analysis. No change was made to training, validation or test partitions, or their model evaluation results.
- `stage-07-tesla-analysis.json` contains aggregate metrics, field distributions, eight casualty mismatch case IDs, date sensitivity and source fingerprints. `data/stage-07/` contains generated detailed CSV grouping tables for local review. The source remains unchanged.
- `src/analyze_tesla_safety.py` defines the full reproducible workflow with a summary chart. The accident analysis is deterministic descriptive analytics rather than an additional machine-learning model. The object detector and the Tesla records have different data grains and cannot be directly joined.

Stage 7 fulfills the dataset-based exploratory analysis requirements. It establishes recorded distributions and limitations, without attributing causation or concluding the comparative safety of Autopilot.
