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
| R1 | Which neighbourhoods are most exposed, and which can least recover? | Census tract | Flood, wildfire | Ranked set |
| R2 | Which facilities are most exposed? | Point facility | Flood, earthquake | Ranked set |
| R3 | Which road segments are most exposed? | Network segment | Flood | Ranked set |
| C1 | How many hospitals sit inside the 100-year floodplain? | Point facility | Flood | A quantity |
| W1 | Show the trade-off between expected annual loss and social vulnerability | Census tract | Flood | Frontier and weight curve |
| W2 | Prioritise immediate life safety against long-term recovery | Census tract | Wildfire | Frontier and weight curve |
| L1 | Is the exposure clustered or scattered? | Census tract | Flood | Statistic and its test |
| L2 | Which hospitals serve the worst-hit areas, and how far is each? | Tract to facility | Earthquake | Pairs and distances |
| D1 | Who does this answer serve, and who does it miss? | Demographic group | Flood | Shares inside and outside the selected set |
| C2 | What share of expected annual loss falls on the most vulnerable? | Census tract | Flood | A share, recomputed under alternatives |

Requests are run across five counties in three states. Two shapes appear twice -- the tract
ranking across flood and wildfire, and the facility ranking across flood and earthquake -- which
is how twelve requests cover ten shapes.

## Reference comparisons

| # | Compared against | Comparison |
|---|---|---|
| R1 | FEMA National Risk Index rating recipe, applied to its published component scores | Exact match on the published social-vulnerability and resilience ratings; the risk rating is a national clustering and is not recomputed |
| R1 | CEJST designation rule, applied to its published indicator percentiles | Exact match on the published flag |
| R2 (flood) | Released per-hospital inundation flags, 682 coastal hospitals, twelve scenarios | Agreement on which facilities are exposed |
| R2 (earthquake) | No independent reference | Not reference-compared |
| R3 | No released per-segment reference for the county | Not reference-compared |
| C1 | Published counts of facilities at flood risk, which differ by flood model and depth threshold | Reported as a comparison across methods |
| W1 | Published correlation between the two candidate vulnerability indices, 0.46 county and 0.64 tract | Motivating magnitude |
| W2 | The published quantities behind each weighting, carried with the frontier | Internal consistency of the frontier and curve |
| L1 | Published reproduction of the founding tables, four weights specifications by two variance assumptions | Exact match on standard deviates |
| L2 | Two national per-tract distance datasets: straight-line from the tract centroid to the nearest hospital, and straight-line from the population-weighted ZIP centroid to the nearest emergency department | Agreement against the declared convention |
| D1 | The CEJST per-tract designation: the share of designated tracts inside the selected set, against the county-wide share | Comparison of shares; the designation rule itself is reproduced under R1 |
| C2 | The loss and population totals it is a share of, recomputed from the same staged inputs | Arithmetic reproduction |

The scripts under `scripts/validation/` run these comparisons; each names the reference it
reads and writes its result beside the run it checked.

**The rows are not all checked the same way, because the references that exist do not support
the same check.** Where a body publishes a recipe and its output -- R1, L1 -- the comparison
establishes that the agent executes a specified method faithfully, on the reference's own inputs.
D1 asks whether a selected set is skewed relative to a published designation, which is a
comparison of shares rather than a reproduction.
R2's binary scenario flags establish
membership of the exposed set and not the order within it. L2's published distances check the
computed quantity directly. C1 is a comparison across published methods that disagree, and W1's
published correlation is a motivating magnitude, not a target. Reading any of these as one of the
others would overstate what was checked.

Four of these carry conditions that shape what the comparison can show, and one has no reference at all.

**R3** has no per-segment reference that covers its county. The released road-flooding datasets
we could locate are for other Texas counties, at other segment identifiers, and none carries a
per-segment inundated length for the road network the run ranks. The national flood layer is
riverine while most road flooding is pluvial, so even a matched reference would measure exposure
rather than impassability. The run is reported; it is not reference-compared.

**L2** has two references that disagree with each other by construction: one measures
straight-line distance from the geometric tract centroid to the nearest hospital, the other
straight-line distance from the population-weighted ZIP centroid to the nearest emergency
department, which excludes hospitals without one. A run declares which convention it is scored
against.

**R2** is two requests with one reference. For flood, the released flags are binary across twelve
storm-surge scenarios: summed, they give thirteen exposure levels, but 352 of 682 facilities never
flood and 147 flood in every scenario, so 73% of the file sits in two blocks that cannot be ordered
within themselves. The comparison is therefore membership, not ranking. The same file carries a
continuous measure -- the share of surrounding roadway flooded -- which would order facilities, but
it measures access disruption rather than facility exposure, and substituting it would answer a
different question than the request asks. For earthquake there is no independent reference at all:
the National Risk Index publishes earthquake loss per census tract with no facility identifier, and
it is the input the agent ranks from, so grading against it would compare the agent to its own
arithmetic. That request runs and is reported; it is not reference-compared.

**W1** compares against a published correlation, not a reproduction. The agency's formula for
combining loss with vulnerability is not published, so its composite risk value cannot be
reproduced from its components.

## What the comparisons establish

They show the agent executes a specified method faithfully. They say nothing about whether the
method was the right one to specify, which is what the rest of the evaluation measures.
