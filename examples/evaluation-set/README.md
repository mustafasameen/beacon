# The evaluation set

Twelve requests spanning what the system claims to answer, written as a person would ask them.
`prompts.jsonl` is the whole set: one JSON object per line, so a single entry can be run on
its own and the file can be extended without rewriting it.

## Why these twelve

There is no accuracy leaderboard for this task and no ground truth to score against — a priority
set is not right or wrong, it is defensible or not. So the set is not built to be scored. It
is built to **cover**: every question shape the system answers, against every hazard and every
unit type it handles, across five counties in three states.

| Axis | Covered |
|---|---|
| Question shape | ranked set, quantity, trade-off, spatial pattern, equity, nearest |
| Hazard | flood, wildfire, earthquake |
| Unit | area (census tract), facility (point), network (road segment) |
| Region | Harris County TX, Travis County TX, Miami-Dade County FL, Sonoma County CA, San Bernardino County CA |

Each entry carries an `exercises` list naming the capabilities it is meant to reach, phrased the
way the requirements are phrased rather than the way the code is organised. A request that
exercises nothing else exercises is worth keeping even when it is slow; a request that duplicates
another's coverage is not.

## Running it

```bash
while read -r line; do
  id=$(python3 -c "import sys,json;print(json.loads(sys.argv[1])['id'])" "$line")
  prompt=$(python3 -c "import sys,json;print(json.loads(sys.argv[1])['prompt'])" "$line")
  beacon run "$prompt" --out "runs/$id"
done < examples/evaluation-set/prompts.jsonl
```

Each run writes its own directory. Nothing here scores a run against an expected answer, because
there is no expected answer; what the runs produce is read back afterwards:

```bash
beacon failures runs/     # what went wrong, ranked by how many runs hit the same wall
beacon trace runs/        # whether every number in each write-up came from something that ran
```

## Reading the results

Coverage is the point, so report per request rather than as a rate. A evaluation set that succeeds on
eleven of twelve has one uncovered capability, and which one it is matters more than the
fraction. The same applies to the failure and traceability reports: a wall hit by one request is
an incident, and a wall hit by six is a defect.
