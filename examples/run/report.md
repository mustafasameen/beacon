# BEACON run report

**Request.** Which neighbourhoods in Miami-Dade County, Florida are most exposed to hurricane flooding, and which of those have the least capacity to recover?



**Result.** 697 census tracts ranked by combined hurricane flood exposure and recovery capacity score, in 17 agent step(s).

## What the agent did

- resolved the region, once
- listed the registered sources, once
- read a source's handbook, 4 times
- fetched a source, 3 times
- inspected a staged layer, 5 times
- wrote and ran analysis code, 6 times
- recorded a judgement call, 7 times
- put a question to a person, 3 times
- declared what the request left open, once

## The choices it made, and what each cost

| choice | taken | total effect | above the noise floor? |
|---|---|---|---|
| flood_exposure_metric | Use HRCN_EALT + CFLD_EALT (hurricane plus coasta | 0.671 | yes |
| recovery_capacity_metric | RPL_THEMES (overall social vulnerability percent | 0.336 | no |
| combination_method | Rank separately and identify tracts in top quart | 0.415 | no |
| missing_data_treatment | Exclude tracts with missing SVI or zero flood ex | 0.014 | no |
| priority_threshold | 75th percentile for both metrics | 0.000 | no |

Noise floor: **0.6579** (measured for this county).

An effect below the floor moved the ranking less than resampling the input data
within its own published margins does.

## How stable the answer is

Across 72 configuration(s) of the agent's own alternatives:

- 0 unit(s) appear in every one
- 0 appear in at least 90%
- 12 appear in at least half
- 85 appear at all

## Outputs that could not be produced

- the agent drew exposure_vs_capacity_scatter.png, priority_neighborhoods_map.png, separate_dimensions_maps.png, top_10_priority_tracts.png; the default priority map was not drawn

## What was put to a person, and what they said

A person settled 3 choice(s) in this run.

- **Should hurricane flooding exposure include only direct hurricane damage (HRCN), or also coastal flooding (CFLD) that hurricanes can cause?**
  - they chose **Use HRCN_EALT + CFLD_EALT (hurricane plus coastal flooding)**
  - over: Use only HRCN_EALT (hurricane expected annual loss), Use only CFLD_EALT (coastal flooding only)
- **What should define 'capacity to recover' for Miami-Dade neighborhoods?**
  - they chose **RPL_THEMES (overall social vulnerability percentile - higher means less capacity)**
  - over: RPL_THEME3 (socioeconomic status theme only)
- **How should we identify neighborhoods with both high flood exposure AND low recovery capacity?**
  - they chose **Rank separately and identify tracts in top quartile of both**
  - over: Multiply flood loss by social vulnerability (compounds the risks), Weight them equally (50-50)

## Independent checks, after the human step

- [note] choices settled by default: analyst.missing_data_treatment, analyst.priority_threshold
- [note] effects at or below the noise floor (0.6578594271412682): recovery_capacity_metric, combination_method, missing_data_treatment, priority_threshold
- [warning] choice 'missing_data_treatment' was varied across 2 values and every one produced an identical answer.
- [warning] choice 'priority_threshold' was varied across 2 values and every one produced an identical answer.