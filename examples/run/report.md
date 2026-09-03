# BEACON run report

**Request.** Which census tracts in Harris County, Texas are most exposed to flooding, and which of those have the least capacity to recover?

**What this says.** Identified 1110 census tracts in Harris County with measurable flood exposure and recovery capacity. 111 tracts score in the highest-priority tier, combining substantial Special Flood Hazard Area coverage with the county's highest social vulnerability scores. These neighborhoods face the dual challenge of significant flood risk and limited resources to prepare, evacuate, and rebuild.

**Result.** 1110 census tracts ranked by combined flood exposure and recovery capacity deficit, in 26 agent step(s).

## Where flood risk meets social vulnerability

The highest-ranked tracts sit where FEMA Special Flood Hazard Areas (the 1% annual chance floodplain) overlap with communities scoring in the top tier of social vulnerability. 80 tracts fall into both the top quartile for flood exposure and the top quartile for vulnerability. These are neighborhoods where flooding is both physically likely and socially consequential—where households face barriers including poverty, limited English proficiency, elderly or disabled members, unstable housing, and limited vehicle access.

## The range across Harris County

Flood exposure varies widely: 295 tracts have no SFHA coverage at all, 118 have more than half their area in the floodplain, and 30 are almost entirely within it. Social vulnerability also spans the full range, with SVI scores from 0.000 to 1.000. The top 278 tracts (the highest priority quarter) all combine above-median exposure with above-median vulnerability.

## What the agent did

- resolved the region, once
- listed the registered sources, once
- read a source's handbook, 4 times
- fetched a source, 6 times (3 of these returned an error and were retried)
- inspected a staged layer, 4 times
- wrote and ran analysis code, 9 times (2 of these returned an error and were retried)
- recorded a judgement call, 4 times (1 of these returned an error and was retried)
- put a question to a person, 4 times
- declared what the request left open, 2 times

## Which data it chose, and what it passed over

Used: cdc_svi_tract, fema_nfhl_flood_zones, tigerweb_census_tracts.

Registered and not used: census_acs, cms_hospitals, fema_critical_facilities, fema_nri_tract, nhc_active_storms, nifc_wfigs_fire_perimeters, tigerweb_roads, usgs_3dep_elevation, usgs_3dep_elevation_raster, usgs_earthquake_catalog. Choosing among these is a judgement call like any other, and it is the one the sensitivity analysis below does **not** cover -- varying it means fetching a different dataset for every configuration rather than re-running the same code. A different source here could move the answer by more than anything that was measured.

## The choices it made, and what each cost

| choice | taken | moved the answer | share of variance | above the noise floor? |
|---|---|---|---|---|
| exposure_metric | Use the fraction of each tract's area that falls | 0.000 | 0.000 | no |
| recovery_reading | inverse_svi_overall | 0.000 | 0.000 | no |
| blend_weight | Emphasize recovery capacity deficit more (0.3 ex | 0.246 | 0.182 | no |
| flood_zone_filter | Special Flood Hazard Areas only (SFHA_TF='T') | 1.000 | 0.909 | yes |
| svi_vintage | CDC SVI 2022 release | 0.000 | 0.000 | no |
| exposure_weight_recovery_weight | {'exposure': 0.3, 'recovery': 0.7} | 0.000 | 0.000 | no |

Noise floor: **0.5952** (measured for this county).

An effect below the floor moved the ranking less than resampling the input data
within its own published margins does.

## What the weighting decides

The analysis balances flood_fraction against recovery_deficit. Of 1110 census tracts with values on both, **10** sit on the non-dominated frontier: no weighting of these objectives can dismiss them in favour of another unit that is better on everything.
Across every weighting tried, **0** census tracts are selected at all of them and **63** move in or out depending on the balance. The first group is not worth arguing about; the second is what the weighting actually decides.
The selection changes at 15 point(s) on the curve — crossing weight 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, and 9 more on flood_fraction. Between those points the answer is the same however the slider is set.

## Who the answer serves

How much of each group the priority set leaves out, across the 324 configurations the sweep executed, next to how much that same share moves when only the input data is resampled:

| group | exclusion across choices | across noise alone | choices vs noise | delivered |
|---|---|---|---|---|
| households with no vehicle | 0.950–0.977 | 0.953–0.966 | 2.1× | 0.976 |
| residents with a disability | 0.968–0.986 | 0.971–0.980 | 2.1× | 0.984 |
| residents 65 and over | 0.979–0.990 | 0.980–0.988 | 1.4× | 0.988 |
| limited-English households | 0.965–0.974 | 0.953–0.962 | 0.9× | 0.973 |
| residents under 18 | 0.977–0.985 | 0.975–0.982 | 1.2× | 0.985 |
| minority residents | 0.976–0.983 | 0.974–0.979 | 1.4× | 0.983 |

For 5 of 6 groups the recorded choices move the exclusion further than resampling the data does; the widest gap is residents with a disability, where the choices move it 2.1 times as far as resampling does. How much of these groups the answer reaches was decided by the analysis, not the data.

## How stable the answer is

Across 324 configuration(s) of the agent's own alternatives:

- 0 unit(s) were in the priority set under every configuration tried
- 49 were in it under some and not others, so their place depends on a choice rather than on the data
- 49 appeared at all

Of the contested ones, 0 came up in at least 90% of configurations and 31 in at least half. **These are counts over the configurations that were run, not probabilities.** Reading them as likelihoods would assume every configuration is equally likely to be the right one and that they are interchangeable, which is not something this run establishes -- the alternatives were proposed by the agent, not weighed against each other.

## What was put to a person, and what they said

A person settled 3 choice(s) in this run.

- **How should I measure flood exposure for Harris County census tracts?**
  - they chose **Use the fraction of each tract's area that falls within FEMA flood hazard zones**
  - over: Use expected annual loss from coastal and riverine flooding (FEMA NRI dollar estimates), Combine both: expected annual loss weighted by the proportion of tract area in flood zones
  - **this answer changed nothing**: every alternative produced the same priority set, because the analysis code never branched on it. The choice was recorded and not honoured; see the checks below.
- **Which aspects of recovery capacity matter most for Harris County tracts facing flood risk?**
  - they chose **inverse_svi_overall**
  - over: inverse_svi_resources_access
  - **this answer changed nothing**: every alternative produced the same priority set, because the analysis code never branched on it. The choice was recorded and not honoured; see the checks below.
- **When identifying tracts that are both highly exposed and have low recovery capacity, how should these two factors be weighted?**
  - they chose **Emphasize recovery capacity deficit more (0.3 exposure, 0.7 recovery capacity deficit)**
  - over: Equal weight (0.5 exposure, 0.5 recovery capacity deficit), Emphasize exposure more (0.7 exposure, 0.3 recovery capacity deficit)

## Reliability review

**HOLD FOR EXPERT REVIEW -- do not release unreviewed**

33 checks ran, 3 failed, 6 raised a warning, 2 could not be evaluated. A human expert should review before this result is used.

### What the analysis produced

- **1110** census tracts scored by *combined flood exposure and recovery capacity deficit*
- Highest-ranked: 48201422601, 48201423002, 48201433503, 48201530701, 48201240101

### Verdict by dimension

| Dimension | Verdict |
|---|---|
| task alignment | pass |
| data validity | warning |
| spatial consistency | pass |
| computational correctness | warning |
| uncertainty | FAIL |
| external evidence | not checked |

### Uncertainty

The measured noise floor is 0.5952; movement smaller than that is indistinguishable from the input data's own margins of error. 1 choice(s) move the priority set by more than that: flood_zone_filter. The answer is one position among several defensible ones.

### Issues found

**[FAIL] Value-laden choices were put to a person** (`uncertainty.value_choices_defaulted`, deterministic, high confidence)

- 1 value-laden choice(s) were settled by default, not by a person: exposure_weight_recovery_weight
- Evidence: exposure_weight_recovery_weight={'exposure': 0.3, 'recovery': 0.7}
- Would clear if: Every value-laden choice is answered by a person.

**[FAIL] verify: choice never bound** (`verify.choice_never_bound:svi_vintage`, deterministic, high confidence)

- choice 'svi_vintage' was recorded and varied across 3 values, and the analysis code never reads it -- there is no beacon_ws.choice('svi_vintage', ...) binding it. Its reported effect of zero measures nothing.
- Would clear if: Bind it in the analysis: svi_vintage = beacon_ws.choice('svi_vintage', <default>), and use the value. A choice the code does not read cannot be varied, so it drops out of the reported uncertainty silently.

**[FAIL] verify: choice never bound** (`verify.choice_never_bound:exposure_weight_recovery_weight`, deterministic, high confidence)

- choice 'exposure_weight_recovery_weight' was recorded and varied across 3 values, and the analysis code never reads it -- there is no beacon_ws.choice('exposure_weight_recovery_weight', ...) binding it. Its reported effect of zero measures nothing.
- Would clear if: Bind it in the analysis: exposure_weight_recovery_weight = beacon_ws.choice('exposure_weight_recovery_weight', <default>), and use the value. A choice the code does not read cannot be varied, so it drops out of the reported uncertainty silently.

**[warning] critic: units dropped** (`critic.units_dropped:svi`, deterministic, high confidence)

- layer 'svi' has 1115 row(s) and the analysis delivered 1110 unit(s): 5 unit(s) the layer carries are not in the result
- Would clear if: say which units were left out and why (no data, sentinel values, no geometry), or deliver them with an empty score

**[warning] critic: units dropped** (`critic.units_dropped:tracts`, deterministic, high confidence)

- layer 'tracts' has 1115 row(s) and the analysis delivered 1110 unit(s): 5 unit(s) the layer carries are not in the result
- Would clear if: say which units were left out and why (no data, sentinel values, no geometry), or deliver them with an empty score

**[warning] critic: sentinel values** (`critic.sentinel_values:svi`, deterministic, high confidence)

- staged layer 'svi' carries sentinel values (-999, -9999, -99999) in 95 column(s), up to 5 row(s) each: EP_POV150 (5), MP_POV150 (5), EP_UNEMP (3), MP_UNEMP (3) and 91 more; the analysis must mask them wherever these columns are read
- Would clear if: mask the sentinel rows of 'svi' before any of its columns is read

**[warning] critic: sentinel values** (`critic.sentinel_values:flood_zones`, deterministic, high confidence)

- staged layer 'flood_zones' carries sentinel values (-999, -9999, -99999) in 5 column(s), up to 10802 row(s) each: STATIC_BFE (10226), DEPTH (10771), VELOCITY (10802), BFE_REVERT (10802) and 1 more; the analysis must mask them wherever these columns are read
- Would clear if: mask the sentinel rows of 'flood_zones' before any of its columns is read

**[warning] verify: choice inert** (`verify.choice_inert:exposure_metric`, deterministic, high confidence)

- choice 'exposure_metric' was varied across 3 values and every one produced an identical answer, with every other choice held at the value the analysis took. This is a one-at-a-time result and does not mean the choice does not matter: check its total effect in the table above, which counts what it does in combination with the others.
- Would clear if: Check that the branches on this choice actually differ. If they do, this is a real robustness finding and worth saying so explicitly -- and if its total effect is large while this says it changed nothing alone, that is the more interesting finding: the choice matters only together with another one, which a one-at-a-time analysis would report as harmless.

**[warning] verify: choice inert** (`verify.choice_inert:recovery_reading`, deterministic, high confidence)

- choice 'recovery_reading' was varied across 2 values and every one produced an identical answer, with every other choice held at the value the analysis took. This is a one-at-a-time result and does not mean the choice does not matter: check its total effect in the table above, which counts what it does in combination with the others.
- Would clear if: Check that the branches on this choice actually differ. If they do, this is a real robustness finding and worth saying so explicitly -- and if its total effect is large while this says it changed nothing alone, that is the more interesting finding: the choice matters only together with another one, which a one-at-a-time analysis would report as harmless.

### Decisions for a human expert

The system does not act on these. It has no repair loop: it cannot revise the analysis or re-run it, so each item below is a decision a person makes using the analysis output together with this review.

- **Choices that move the answer more than noise does** (`uncertainty.effects_above_floor`) -- Read the answer as one position among several: these choices change it by more than the data's own uncertainty.
- **Value-laden choices were put to a person** (`uncertainty.value_choices_defaulted`) -- Decide these yourself before the result is used. They encode what the analysis is trying to protect, and no measurement settles them.
- **The result was compared against published assessments** (`external.triangulation`) -- If corroboration matters for this decision, check the top-ranked units against a published assessment yourself.
- **verify: choice never bound** (`verify.choice_never_bound:svi_vintage`) -- Bind it in the analysis: svi_vintage = beacon_ws.choice('svi_vintage', <default>), and use the value. A choice the code does not read cannot be varied, so it drops out of the reported uncertainty silently.
- **verify: choice never bound** (`verify.choice_never_bound:exposure_weight_recovery_weight`) -- Bind it in the analysis: exposure_weight_recovery_weight = beacon_ws.choice('exposure_weight_recovery_weight', <default>), and use the value. A choice the code does not read cannot be varied, so it drops out of the reported uncertainty silently.

### Not checked

- `compute.score_within_declared_range` -- The result's description states no numeric range for the score.
- `external.triangulation` -- No external corroboration was attempted. Nothing here compares this ranking against FEMA NRI, USGS, NOAA, CDC or state emergency-management assessments.
