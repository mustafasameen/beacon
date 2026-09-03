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
