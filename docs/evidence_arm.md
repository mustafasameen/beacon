# The evidence arms

In the pilot, BEACON's delivered rankings lost to the plain agent's, while the alternatives BEACON replayed afterwards contained far better rankings. The question these arms test is whether choosing among alternatives with held-out evidence fixes that. The evidence is computed offline, by a tool that is not in this repository, from other counties' earlier floods, and is handed to a run as a file.

With no evidence file, nothing here changes anything: the prompts, the tool belts and the outputs are exactly what they were, except that every sweep now also writes `sweep_full.csv.gz` (see below). `tests/test_evidence_arm.py` checks the prompts and belts against hashes taken before this was built.

## What each arm sees

| arm | prompt | tools | after the loop |
|---|---|---|---|
| `plain` | `PLAIN_SYSTEM` | the plain belt | nothing |
| `plain_evidence` | `PLAIN_SYSTEM`, a blank line, the evidence block | the plain belt | nothing |
| `beacon`, request has an evidence file | `SYSTEM`, the evidence block, the decision checklist | the BEACON belt; `record_choice` also takes `evidence_family` and `library_alternatives` | sweep, review and the rest, as before |
| `beacon`, no evidence file | `SYSTEM` | the BEACON belt | as before |

`plain` is shown no evidence even when its request carries a file, so one requests file can be run through all three arms. `plain_evidence` needs a file for every request, and `load_requests` (and `run_batch`) refuse the batch before it starts if one has none. Give each arm its own `--out`.

The evidence block is the same words in both arms that show it (a test checks this). The checklist and the tags are BEACON-only, because the plain belt has no `record_choice` to tag.

## Giving a request its evidence

```json
[{"id": "storm-1", "prompt": "…", "domain": "flood", "county": "12057", "as_of": "2024-09-20", "evidence": "evidence/storm-1.json"}]
```

`evidence` is a path, absolute or relative to the requests file's directory. `load_requests` reads the file once and checks it against the schema below; a violation stops the batch before any run starts and names the request and the field.

The evidence is bound to the request. A request with an `evidence` file must also have a `county` (a 5-digit FIPS code) and an `as_of`, and the file's `county` and `as_of` must equal them: a file about another county, or computed as of another date, earlier or later, is refused. The MD5 of the bytes read at load goes into the spec (`evidence_md5`). When the run starts it reads the file again, and if its bytes have changed since the requests were loaded the run is not started: it ends `failed` with that reason and makes no model call.

```
{"version": 1, "as_of": "YYYY-MM-DD", "county": "<5-digit FIPS>", "outcome": "<text>", "metric": "<text>",
 "n_events": int, "n_counties": int,
 "families": {"<family key>": {"question": "<text>",
     "alternatives": {"<alt key>": {"label": "<text>", "mean": float, "lo": float, "hi": float}},
     "not_beaten": ["<alt key>", ...]}}}
```

Counts are whole numbers of at least 1; `lo` may not exceed `hi`; every `not_beaten` entry has to be an alternative of its own family. Extra keys are ignored.

## The block

`render_evidence` in `src/beacon/agent/evidence.py` turns the file into this text and nothing else. Families keep the file's order; alternatives go by mean, highest first, ties by key; numbers have two decimals.

```
Evidence from earlier floods in other counties
This was computed before this request from {n_events} past flood events in {n_counties} other counties; none is about this county. Each alternative is scored by how much of the later {outcome} fell in the tracts it ranks highest ({metric}: higher is better, about 0.5 is a random order), averaged over the events, with a 95% interval. "Not beaten" marks the alternatives that no other alternative beats with an interval excluding zero. Whether this evidence applies here is your judgement.

{question}
- {label}: {mean} [{lo}, {hi}]  not beaten
- {label}: {mean} [{lo}, {hi}]
```

The block is added to the system prompt after a blank line. Each run writes it, exactly, as `evidence_block.txt` in its directory before the agent starts, and records `evidence_path` (absolute) and `evidence_md5` (of the file's bytes) in `batch_run.json`, the manifest, `batch_spec.json` (the path) and the transcript's `run` event. A run that was shown no evidence writes none of these. The block shows labels, not keys.

## Tags on choices (BEACON arm, with evidence)

`record_choice` takes two more optional fields, in its schema only for a run with an evidence file:

- `evidence_family`: a family key of this run's evidence file.
- `library_alternatives`: an object with one entry for every value recorded for the choice (the one taken and each alternative), written as text (`0.5`, `true`, `null`; text as it is). Each entry maps the value to an alternative key of that family, or to `null` when the library has no counterpart for it.

The tool's schema lists the valid family keys, and for each family its alternative keys with their labels, because the block does not show keys. The alternatives are listed sorted by key, not in the file's order or by score, so the schema carries no ordering beyond what the block shows; the keys in the tool's error messages are sorted the same way. The two fields go together. The tool refuses, and lists the valid keys, when the family is unknown, when a name is not an alternative of the family, when a recorded value has no entry, when an entry names something that was not recorded, or when two entries name the same recorded value (`"true"` and `"True"` for `true`), whatever their targets and in whatever order the keys come. Two recorded values that are written alike as keys (`"None"` and `null`) are refused too. In a run with no evidence file, passing either field is an error that says so. Both are stored on the manifest's choice record and written to the manifest only when set (and to the transcript's `choice` event). The mapping is stored with each value spelled as text, so a number is `0.5` and a boolean is `true`.

## The checklist and the reminder (BEACON arm, with evidence)

After the block, the prompt carries this checklist (`CHECKLIST` in `evidence.py`):

> Before you write the analysis code, record each of these decisions with record_choice, with its alternatives, wherever your analysis makes it: which exposure measure; which flood components (riverine or inland, coastal, or both); how measures are put on a common scale before they are combined (percentile rank, min-max, z-score, log then min-max); the weights of any combination; how missing values are handled; which tracts are excluded; and, when the request asks about people, which vulnerability or capacity measure. The request fixes what is to be predicted, so a choice among measures of it is technical, not a value choice. When a decision belongs to a family in the evidence above, set evidence_family and map every value you list to the library's name for it in library_alternatives.

When the run is about to end with a saved result and some family has no choice tagged with it, the agent is told once, in the same way a run is told once that a save failed: a message naming those families and their questions, and saying that if the analysis made none of those decisions there is nothing to record. The run may then end whatever it does; the manifest gets a note, `evidence: no recorded choice is tagged with …`, listing the families still untagged. A run with no saved result is not reminded. The default path and the two plain arms are never reminded. As with the other reminder, it gives the loop one extra step, so a run that tags late needs room in its step cap.

## Every replayed configuration's whole ranking

`sweep.csv` keeps the top k of each configuration. The sweep now also writes `sweep_full.csv.gz`: one row per configuration, in the same order as `sweep.csv`, with the same choice columns, `ok` and (for a number answer) `answer_value`, and two columns in place of `top_k`. `ranking` holds every unit of the configuration's ranking in rank order, `|`-joined, and is empty for a replay that failed. `scores` holds the score each of those units got in that configuration, `|`-joined in the same order and written as Python writes a float (`3.0`, `0.5`), so that units tied on a score can be told from units that are only adjacent; it is empty for a failed replay and for a result with no `score` column. `sweep.csv` is unchanged. The gzip carries no timestamp, so the same rows give the same bytes. A plain-arm run has no sweep and writes neither.

## Replaying a finished run: `scripts/replay_full_rankings.py`

```
python scripts/replay_full_rankings.py RUN_DIR OUT_DIR [--max-configurations N] [--allow-extra]
```

This rebuilds a finished run and replays its sweep, and writes `OUT_DIR/sweep_full.csv.gz`, for runs that were made before the file existed or to check one that was. `beacon reverify` writes into the run directory it is given, so the script copies `RUN_DIR` to `OUT_DIR` and works there. `OUT_DIR` must not exist, and neither directory may be the other or inside it. It then rebuilds and replays by the same functions `beacon reverify` uses (`reverify.rebuild`, `reverify.replay`), varying the choices recorded in the loop, and compares the result with `RUN_DIR/sweep.csv`: k is the number of units in the original `top_k` column; each original row is found in the replay by its choice values; its replayed top k and its `ok` must equal the original. It prints how many rows matched, mismatched or were missing from the replay, and how many replayed configurations the original did not have (extra). It exits 1 on any mismatch, missing or extra row (`--allow-extra` lets extra ones pass), 2 if the replay could not be run, and 3 if `RUN_DIR` changed. Whether `RUN_DIR` changed (every file's size and modification time, before and after) is checked in a `finally`, so it is reported even if the replay raises; the tests compare checksums.

`--max-configurations` defaults to the cap a run uses itself (400, or `BEACON_MAX_CONFIGURATIONS`), not to the larger default of `beacon reverify`, so that a design the run screened or narrowed is screened and narrowed the same way.

The replay needs no network and writes nowhere outside its copy. It runs the saved analysis code in the sandbox with the network off and with file access confined: the code reads the copy's `workspace/`, the Python installation and beacon's source, and writes only in the copy's `workspace/` (the sweep's parallel workers write in temporary directories of their own, confined the same way, and read the copy's workspace). It makes no fetch and no model call. A layer whose recorded path is absolute and leads into `RUN_DIR/workspace` is pointed at the copy; if a layer is staged anywhere else the script refuses before copying, since the replay could not read it from the copy.

On macOS the operating system enforces the confinement (and the network denial). Elsewhere a Python-level guard refuses `open` calls outside those places and `import socket`, which code that reaches files or the network through a native library does not pass through; this is the same sandbox as everywhere else in beacon, and `src/beacon/sandbox/` says what it does and does not stop.

## Batch runs are confined to their workspace

A batch run's sandbox (`run_one` in `scripts/run_batch.py`) is created with `confine_files=True`: the code the agent runs may read its own workspace (where the staged layers are), the Python installation and beacon's source, and write only in its workspace. It cannot read other runs' directories, the evidence file or its source, or anything else in the home directory (enforced by the operating system on macOS; elsewhere only a Python-level guard on `open`, as above). The sweep's workers inherit this: each is confined to its own directory and may also read the run's workspace, because it reads the staged layers through links into it.

## What the batch writes

| file | in a run shown evidence |
|---|---|
| `evidence_block.txt` | the block, exactly |
| `batch_run.json` | adds `evidence_path`, `evidence_md5` |
| `manifest-*.json` | adds `evidence_path`, `evidence_md5`; choices carry `evidence_family` and `library_alternatives` when tagged; a note for families left untagged |
| `batch_spec.json` | adds `evidence` (the path) and `evidence_md5` (of the bytes read when the requests were loaded) |
| `answer.json`, `delivery.json`, manifest, transcript | `"arm": "plain_evidence"` in that arm, as `"arm": "plain"` is written in the plain arm |
| `sweep_full.csv.gz` | every BEACON run, with or without evidence |

`scripts/collect_runs.py` writes `plain_evidence` in the `arm` column. The report of a `plain_evidence` run states its arm under the reliability heading, where the reader's copy stops, as the plain report does.
