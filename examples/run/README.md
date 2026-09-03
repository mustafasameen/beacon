# One real run

Everything here was produced by a single invocation on 3 September 2026, against live public
services, with a person answering the three questions the agent put while the run waited. The
request is the first of the twelve in `docs/evaluation-set.md`.

    Which census tracts in Harris County, Texas are most exposed to flooding, and which of
    those have the least capacity to recover?

Start with `report.md`. It opens with the answer, then what the answer depends on, then how much
of it survives the analysis being set up differently, then the reliability review. `review.md`
is that review on its own; `review.json` is the same review with a stable id per check and an
empty slot for an expert's verdict.

## What is worth noticing

**Two of the three answers the person gave changed nothing, and the run says so.** The person
chose the share of each tract's area inside FEMA flood zones over dollar losses, and the overall
vulnerability index over two of its themes. The agent asked both questions, recorded both
answers, and wrote analysis code that never branched on either. The sensitivity table reports
their effect as zero, the section on what was put to a person says why, and the review lists the
choices the code never bound. Nothing corrected the agent; the record is of what it did.

**One choice moves the answer more than the data's own uncertainty does.** Whether the shaded
X zones count as flood zones moves the priority set by 1.000 against a measured noise floor of
0.595, the movement the same set undergoes when the vulnerability index is resampled within its
published margins of error. The weighting the person chose, 0.3 exposure to 0.7 recovery
capacity, moves it by 0.246, below the floor.

**Five tracts are missing from the result.** The staged vulnerability layer carries -999 in five
tracts; the agent masked them, and the review says five units the layer carries are not in the
result and asks for the reason.

**The agent chose these figures.** Nothing here is a fixed output shape. It drew the two-panel
priority map, the scatter of exposure against vulnerability with the top tenth marked, and the
two distributions.

![The priority score and the top decile](workspace/priority_maps.png)

![Exposure against vulnerability](workspace/exposure_vulnerability_scatter.png)

![The two inputs](workspace/distributions.png)

The system adds three figures on every run: the delivered top 20 on a colour scale clipped to
the 2nd to 98th percentiles, how often each tract is selected across the 324 configurations of
the agent's own alternatives, and what each weighting of the two objectives buys at a fixed
budget of 20.

![The delivered top 20](priority_map.png)

![Selection frequency across 324 configurations](selection_frequency_map.png)

![The trade-off at a budget of 20](tradeoff_curve.png)

**The instability is the finding.** No tract is in the priority set under every configuration;
49 are in it under some. The report says these are counts over the configurations that ran, not
probabilities.

## Files

| file | what it is |
|---|---|
| `report.md` | the run in plain language: answer, choices, stability, who it serves, the review |
| `review.md`, `review.json` | the reliability review; the JSON carries a slot per check for an expert's verdict |
| `answer.json` | the agent's delivered result description |
| `ranking.csv`, `priority_top20.geojson` | every tract with its score; the delivered top 20 with geometry |
| `sweep.csv`, `tradeoff.csv` | every configuration's priority set; the frontier of the two objectives |
| `noise_floor.json`, `equity_spread.json` | the floor and its validity gate; exclusion by group across choices and across noise |
| `manifest-*.json` | the run record: sources, choices, questions, notes |
| `transcript.jsonl` | every model turn and tool call, in order; what `beacon trace` and `beacon reverify` read |
| `workspace/` | the staged layers as fetched, the agent's figures, and the module its code ran against |

`beacon reverify examples/run --write` re-executes the measurement half of this run from these
files, with no model call, and rewrites the review from the current checks. A replay works in
`workspace/`: it regenerates the helper module there and leaves the last configuration's
choices, objectives and result behind it.
