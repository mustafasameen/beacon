# One real run

Everything here was produced by a single invocation on 21 Aug 2026, against live public
services. The question was typed into the chat UI, and the two people-facing decisions below
were answered by a person while the run waited.

    Which neighbourhoods in Miami-Dade County, Florida are most exposed to hurricane
    flooding, and which of those have the least capacity to recover?

Start with `report.md`. It opens with the answer, then what the answer depends on, then how much
of it survives the analysis being set up differently.

## What is worth noticing

**The agent chose these figures.** Nothing here is a fixed output shape. It decided the question
needed a map of the priority set, the two dimensions mapped separately, a scatter showing how the
thresholds divide the county, and a labelled top-10 — and drew all four itself.

The priority set: tracts high on both exposure and vulnerability.

![The priority neighbourhoods](priority_neighborhoods_map.png)

Each dimension on its own, because the question asked about both. Nothing in the system can
return "two maps" as its answer — it returns a ranking — so the agent delivered this as a figure
instead.

![Exposure and recovery capacity, mapped separately](separate_dimensions_maps.png)

Where the thresholds fall, and how much of the county sits near them.

![Exposure against recovery capacity](exposure_vs_capacity_scatter.png)

And the top ten, named.

![The ten highest-priority tracts](top_10_priority_tracts.png)

**It stopped and asked three times**, before computing anything, and only about things no
measurement settles: whether hurricane exposure should include coastal flooding, what "capacity
to recover" should mean, and whether to combine the two dimensions or intersect them. The
alternatives it offered are in `report.md`, with what the person picked.

**One choice mattered and four did not.** `flood_exposure_metric` moved the ranking 0.671 against
a measured noise floor of 0.658 — the only effect that clears it. The rest are reported as below
the floor rather than as zero, because the floor is what resampling the input data within its own
published margins of error does to the same ranking.

**The instability is the finding.** Across 72 configurations, *no* tract appears in every one and
only 12 appear in at least half. For this question, in this county, the priority set is not
robust to how you define it — which is the kind of result that stays invisible when a system
reports one ranking and stops.

This map is that result: how often each tract was selected across all 72 runs. It is the
sweep's own output, not the agent's, and the only figure here the system produces on every run.

![How often each tract is selected across 72 configurations](selection_frequency_map.png)

| file | what it is |
|---|---|
| `report.md` | the run in plain language: answer, choices, stability, what a person settled |
| `priority_neighborhoods_map.png` | the priority set, drawn by the agent |
| `separate_dimensions_maps.png` | exposure and recovery capacity mapped separately |
| `exposure_vs_capacity_scatter.png` | how the chosen thresholds divide the county |
| `top_10_priority_tracts.png` | the top ten, labelled |
| `selection_frequency_map.png` | how often each tract is selected across all 72 configurations |
| `ranking.csv` | every tract, scored |
| `priority_top20.geojson` | the top 20 with geometry |
| `sweep.csv` | every configuration re-run, and what each one selected |
| `manifest.json` | the machine-readable record: every fetch, every choice, every note |
| `choices.json` | the values the analysis was bound to |
| `result_meta.json` | what was scored, and in what units |

`ranking.geojson` is omitted here at 2.6 MB; a run writes it alongside these.

One edit was made to `report.md` after the fact: the figures the agent drew were listed under
"Outputs that could not be produced", which is where a `map:` note is rendered. That was a
reporting bug, fixed in the commit that added this example, and the line was moved to the
`## Figures` heading the current code writes. No run data was changed.
