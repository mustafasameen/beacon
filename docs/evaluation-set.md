# The evaluation set

Twelve requests, written in the language a planner would use, chosen so that together they cover
the reference workflow and focus areas the challenge names. Each row says what the agent is asked,
what kind of answer it must return, and — the column that matters — what published artifact its
output can be checked against.

Most rows have no single correct answer. That is the premise of the system, not a gap in the
evaluation: the requests are underdetermined in ways a reasonable analyst would resolve
differently. But an underdetermined request still contains steps that are fully determined, and
those are checkable. Where a public body publishes both a recipe and the output of that recipe,
the agent is told the recipe and scored against the output. Where nothing is published, the row
says so rather than substituting a proxy.

## Coverage of the call

The challenge names a four-step reference workflow (A1–A4) and eight focus areas (B1–B8). This
is where each is exercised.

| Item | What it asks for | Where it is exercised | State |
|---|---|---|---|
| A1 | Natural-language prompt with priorities or constraints | Every request | Covered |
| A2 | Discover, query, clean, align data from public APIs | Every request; 13 registered sources | Covered |
| A3 | Spatial joins, overlay analyses, **or optimization models**, evaluating trade-offs | R1–R3, C1, W1 for joins and trade-offs; **W2 for optimization** | Joins and trade-offs covered; optimization is the open item |
| A4 | Risk maps, ranked intervention lists, structured reports | Every request | Covered |
| B1 | Earthquake impact modeling in coastal cities | R1, R2 with earthquake | Covered |
| B2 | Wildfire evacuation vulnerability in the wildland-urban interface | — | Out of scope, declared. Wildfire hazard works; evacuation does not |
| B3 | Flood risk assessment for critical urban infrastructure | R2, C1 | Covered |
| B4 | Multiscale joins between raster hazard models and vector administrative boundaries | L1, and the areal-interpolation path | Runs offline; not yet exercised live end to end |
| B5 | Dynamic resolution of CRS mismatches during ingestion | Every request; guards fail closed | Covered |
| B6 | Balancing physical economic loss against social marginalization and resilience | W1 | Covered |
| B7 | Immediate life-safety versus long-term recovery | W1, D1 | Life-safety is proxied, not modelled directly |
| B8 | Interactive stakeholder feedback or parameter controls guiding assumptions | The mid-run question path, every request | Covered |

Two gaps are worth stating plainly because they sit on named items rather than on extras.
**A3 names optimization and the agent has none** — closing it is the single highest-value piece of
work left. **B4 runs in tests but has not been exercised live**, so its status is a claim about
code rather than about a run.

## The requests

Status is what a live run currently does, not what the code path supports.

### Ordering units by exposure

| # | Request | Returns | Checked against | Status |
|---|---|---|---|---|
| R1 | Which neighbourhoods are most exposed, and which can least recover? | Ranked tracts | FEMA's published rating recipe, applied to its published scores, reproduces its published ratings. CEJST's rule reproduces its published designation. | Runs |
| R2 | Which hospitals are most exposed? | Ranked facilities | A released per-hospital dataset carrying inundation flags for 682 coastal hospitals under twelve scenarios | Runs |
| R3 | Which road segments are most exposed? | Ranked segments | A released per-segment dataset of 70,916 European road segments with inundated length and mean depth, plus the code that produced it | Runs |

R3 carries two caveats that belong in any write-up. The reference covers exposed segments only,
so there are no true negatives and the comparison is limited to rank correlation and top-*k*
overlap. And the national flood layer is riverine, while most road flooding is pluvial — a
reference built from it measures exposure, not impassability.

### Counting

| # | Request | Returns | Checked against | Status |
|---|---|---|---|---|
| C1 | How many hospitals sit inside the 100-year floodplain? | A quantity | Nothing directly. No published count exists for any named county. | Runs |

This row is scored as a contrast rather than a reproduction. Three national assessments of
hospitals at flood risk disagree because each picks a different flood model and a different
threshold for what counts as at risk, and a county's own hazard plan does not cross-tabulate
hospitals against the floodplain at all. The row reports where our answer sits among published
alternatives and why they differ. The regulatory definition of the floodplain is fixed by
44 CFR 59.1 and is a rule the agent should settle, not a judgement it should escalate.

### Weighing priorities that compete

| # | Request | Returns | Checked against | Status |
|---|---|---|---|---|
| W1 | Show the trade-off between expected loss and social vulnerability | Frontier and weight curve | FEMA published the correlation between the two vulnerability indices it considered: 0.46 at county level, 0.64 at tract level | Runs |
| W2 | Site five shelters to cut travel | Chosen sites and objective value | Forty benchmark instances with published, proven optimal values; comparison is exact | Not built |

W1's reference is a motivating number, not a reproduction target: FEMA's own combination formula
is not retrievable, so its composite risk value cannot be reproduced from its components. Say
this rather than let a reader assume otherwise.

W2 is the open A3 item. The benchmark validates the optimization step alone, not the pipeline
around it, and should be described that way.

### Locating

| # | Request | Returns | Checked against | Status |
|---|---|---|---|---|
| L1 | Is the exposure clustered or scattered? | A computed pattern with its test | A published reproduction of the founding paper's tables, across four weights specifications and two variance assumptions; plus machine-checked fixtures small enough to verify by hand | Runs |
| L2 | Which shelters serve the worst-hit areas? | Pairs and distances | Two national per-tract distance datasets, one straight-line from population-weighted centroids, one road-network from geometric centroids | Partial |

L1's reference has a property no other row can offer: the reproduction disagrees with the
original table at exactly the cells where the original authors applied the wrong weights
convention. The founding table of the field contains an error caused by an undeclared choice.

L2's two references disagree with each other by construction. An agent matching one cannot match
the other, so the run must declare which convention it is scored against. Averaging them would
be wrong.

### Distribution

| # | Request | Returns | Checked against | Status |
|---|---|---|---|---|
| D1 | Who does this answer serve, and who does it miss? | Shares inside and outside the selected set | Two federal screening tools with published recipes and published per-tract designations; one ranks nationally, one within a state | Runs |

Running the same agent against both is a demonstration that the reference population is a choice
that changes who is designated, using two official products rather than an argument.

### Change over time

| # | Request | Returns | Checked against | Status |
|---|---|---|---|---|
| T1 | How has exposure moved since 2015? | Change between two windows | Census guidance endorses comparing non-overlapping five-year windows; boundary changes handled with published crosswalks | Not built |

The request as a planner would phrase it cannot be answered honestly for the hazard indices, and
that is the interesting part. The vulnerability index publisher states that its scores from
different years are not comparable and gives four reasons; the hazard index has no retrievable
archive and its two available releases straddle a change in hazard definitions. Both are trivial
to download anyway. An agent that fetches them, computes a difference and reports a trend is
producing a number its own sources disown. The correct behaviour is to say so and offer the
demographic framing that is endorsed.

## Deliberately excluded

**Routing.** Nothing in the call asks for shortest-path routing, no public artifact provides
known-correct routes over a US road network, and the road geometry available here carries no
speed, direction, or topology — it is cartographic linework, not a routable graph. Building it
would mean grading one engine against another engine's cost model.

**Wildfire evacuation.** Declared out of scope. The hazard is covered; the evacuation modelling
is not.

## How the checkable rows are scored

1. Give the agent the published recipe and the published inputs.
2. Compare its output to the published output, at the tolerance the reference supports — exact
   for integer optima and rule-based designations, rank correlation where the reference covers
   only part of the population.
3. Report disagreement as a rate, with the cases named, not as a pass or fail.

The point of these rows is narrow and worth stating: they show the agent executes a specified
method faithfully. They say nothing about whether the method was the right one to specify. That
second question is what the rest of the evaluation is for.
