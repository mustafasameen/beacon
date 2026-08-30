# The evaluation set

Twelve requests, written the way a planner would phrase them. Each is underdetermined in at
least one way a reasonable analyst would resolve differently, which is what the system is built
to surface.

An underdetermined request still contains steps that are fully determined. Where a public body
publishes both a recipe and the output of that recipe, the agent is given the recipe and its
output is compared against the published one.

## Requests

| # | Request | Unit | Hazard | Returns |
|---|---|---|---|---|
| R1 | Which neighbourhoods are most exposed, and which can least recover? | Census tract | Flood, wildfire, earthquake | Ranked set |
| R2 | Which hospitals are most exposed? | Point facility | Flood, earthquake | Ranked set |
| R3 | Which road segments are most exposed? | Network segment | Flood | Ranked set |
| C1 | How many hospitals sit inside the 100-year floodplain? | Point facility | Flood | A quantity |
| W1 | Show the trade-off between expected annual loss and social vulnerability | Census tract | Flood | Frontier and weight curve |
| W2 | Prioritise immediate life safety against long-term recovery | Census tract | Flood | Frontier and weight curve |
| L1 | Is the exposure clustered or scattered? | Census tract | Flood, wildfire | Statistic and its test |
| L2 | Which shelters serve the worst-hit areas? | Tract to facility | Flood | Pairs and distances |
| D1 | Who does this answer serve, and who does it miss? | Demographic group | Flood | Shares inside and outside the selected set |
| C2 | What share of expected annual loss falls on the most vulnerable? | Census tract | Flood | A share, recomputed under alternatives |

Requests are run across five counties in three states; the remaining two of the twelve repeat a
shape above with the county and hazard varied.

## Reference comparisons

| # | Compared against | Comparison |
|---|---|---|
| R1 | FEMA National Risk Index rating recipe, applied to its published scores | Exact match on published ratings |
| R1 | CEJST designation rule, applied to its published indicator percentiles | Exact match on the published flag |
| R2 | Released per-hospital inundation flags, 682 coastal hospitals, twelve scenarios | Agreement rate over binary labels |
| R3 | Released per-segment inundated length and mean depth, 70,916 segments | Rank correlation and top-*k* overlap |
| C1 | Published counts of facilities at flood risk, which differ by flood model and depth threshold | Reported as a comparison across methods |
| W1 | Published correlation between the two candidate vulnerability indices, 0.46 county and 0.64 tract | Motivating magnitude |
| W2 | The published quantities behind each weighting, carried with the frontier | Internal consistency of the frontier and curve |
| L1 | Published reproduction of the founding tables, four weights specifications by two variance assumptions | Exact match on standard deviates |
| L2 | Two national per-tract distance datasets, one straight-line and one road-network | Agreement against the declared convention |
| D1 | Two federal screening tools with published recipes and per-tract designations | Exact match on designation |
| C2 | The loss and population totals it is a share of, recomputed from the same staged inputs | Arithmetic reproduction |

Three of these carry conditions that shape what the comparison can show.

**R3** covers exposed segments only, so there are no true negatives and the comparison is limited
to rank correlation. The national flood layer is riverine while most road flooding is pluvial, so
a reference built from it measures exposure rather than impassability.

**L2** has two references that disagree with each other by construction: one measures
straight-line distance from population-weighted centroids, the other road-network time from
geometric centroids. A run declares which convention it is scored against.

**W1** compares against a published correlation, not a reproduction. The agency's formula for
combining loss with vulnerability is not published, so its composite risk value cannot be
reproduced from its components.

## What the comparisons establish

They show the agent executes a specified method faithfully. They say nothing about whether the
method was the right one to specify, which is what the rest of the evaluation measures.
