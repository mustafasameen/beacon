# The plain arm

The plain arm is the other side of a controlled comparison with BEACON: the same model, data sources, code execution, step cap and answer files, and none of BEACON's procedures. It is a baseline, so it has to be a competent agent. What it keeps is everything that helps do the task well. What it loses is choice recording, written readings, asking a person, and the checking that BEACON does after the agent has finished.

Select it with `--arm plain` on `scripts/run_batch.py` (`arm="plain"` on `run_everything`, `run_analyst` and `build_tools`). The default is `beacon`, and with the default nothing behaves differently from before.

`--arm plain_evidence` is the same plain agent shown a request's evidence file after its prompt; see `docs/evidence_arm.md`.

## Same in both arms

- The model, `AgentRuntime` (the loop, retries, prompt caching, the checkpoint and resume path, the repair model call) and the step cap.
- The sandbox, the workspace and the `beacon_ws` library the agent's code imports: `save_result`, `save_number`, `areal_interpolate`, `spatial_pattern`, `who_it_serves` and the rest.
- The data tools `list_sources`, `describe_source`, `resolve_region`, `fetch` and `inspect`, with the same descriptions and schemas.
- `run_code` with its repair loop, and the reminder, given once, to a run that is about to end after a save failed.
- The figures the agent saves, and the system map drawn from the units the agent scored.

## What the plain agent does not have

- Five tools: `readings`, `take_reading`, `record_choice`, `ask_person` and `declare_open_questions`. The plain belt is the BEACON belt with those five taken out, in the same order (`tests/test_plain_arm.py` checks this). BEACON's prompt never names `declare_open_questions`; the agent learns of it from the tool list and from the gate, so there is nothing to cut for it.
- Two things in `run_code`: the gate that refuses any cell until the open questions have been declared and asked, and the refusal of a saved result that does not read a recorded choice (with the note it adds to a cell that did not save). It also loses the scan of the answer cell for missing-data literals, whose note tells the agent to record them as choices. Repair, the `repaired` note, and the record of whether a cell saved a result stay.
- The prompt text listed below.
- Everything after the loop. `run_everything(arm="plain")` runs the `agent` phase and returns. There is no sweep, noise floor, sensitivity decomposition, routing, review, trade-off or equity spread, and `run_batch` does not settle anything by default. Its `FullRun` has `sweep` and `verified` set to `None`, `arm="plain"` and `k` set to the size of the priority set the map marks.

## The prompt

`PLAIN_SYSTEM` in `src/beacon/agent/analyst.py` is built from `SYSTEM` by `_derive_plain`, which deletes the spans in `PLAIN_CUTS` and applies the rewrites in `PLAIN_REWRITES`. Each anchor has to be found exactly once, or the module does not import. `SYSTEM` has 3994 words and `PLAIN_SYSTEM` 2606. `tests/test_plain_arm.py` checks that `PLAIN_SYSTEM` adds no word outside the listed rewrites and loses none outside the listed spans, and that it contains none of `readings(`, `take_reading`, `record_choice`, `ask_person`, `declare`, `beacon_ws.choice` or `judgement call`. This page is checked against the same lists, so it cannot go stale: the first fifteen words of every removal and rewrite below are tested to be in it.

### Removed (8 spans)

Each is given by its first fifteen words, as it stands in `SYSTEM`.

1. Before the data catalogue, in the prompt's opening block. 239 words.

   > Say what the contested words mean before you compute with them. Call readings(term) first: this

   Taking a written reading of a contested word: readings(term), take_reading(term, reading_id), reading it back through beacon_ws.choice, fetching the columns every written alternative needs, and record_choice when the readings list is empty. Three of the five procedure tools and the branching on recorded alternatives.

2. The paragraph after it. 67 words.

   > The reason it is a VALUE choice and not a technical one: published indices of

   The argument that a contested word is a value choice and not a technical one, so that no measurement settles it. This is the value-versus-technical routing.

3. The second sentence of the paragraph that begins "If the request itself settles the definition". 24 words.

   > If it does not, this is exactly the kind of choice ask_person exists for, because

   Asking a person (ask_person) when the request does not settle the definition. The first sentence of that paragraph is kept.

4. Steps 5a and 5b, inside the numbered steps. 255 words.

   > 5a. Read every discretionary value through beacon_ws.choice("name", default) rather than writing it as a literal,

   5a: read every discretionary value through beacon_ws.choice() with the name passed to record_choice, so that the sweep can re-run the code. 5b: pass objectives= to save_result so that the trade-off frontier and weight curve can be built. Both exist only for machinery the plain arm does not run.

5. The last sentence of step 5c. 31 words.

   > Everything else is the same: record your choices, read them through choice(), and the number

   "Record your choices, read them through choice(), and the number gets recomputed under every alternative." The rest of 5c (answer a quantity with save_number) is kept.

6. Step 6 and the two paragraphs that follow it. 418 words.

   > 6. record_choice for every decision you made that a reasonable analyst could have made differently,

   record_choice for every decision, one decision as one choice, completeness, at most two well-separated alternatives, and alternatives that the code can use. Choice recording in full.

7. Rules that matter, sixth bullet. 69 words.

   > - Treat missing data and filters the same way. A fill value, a missing-value code,

   Missing data and filters as recorded choices read through beacon_ws.choice, with the "# structural: reason" marker for a literal that is not a choice.

8. Rules that matter, seventh bullet. 185 words.

   > - If the request contradicts itself, or supports two readings that give different answers, or

   ask_person: when to ask, how to pass name, asking only about value-laden choices, and the technical, rule and value kinds.

### Rewritten (9 sentences)

Each is a sentence that pointed at something removed, changed as little as possible. The old text is given by its first fifteen words and the new text in full.

1. The opening sentence promised "a record of the judgement calls you made". That record is the choice record, which the plain arm does not keep.

   Old: , along with a record of the judgement calls you made getting there.

   New: .

2. The example of what not to say to the person named ask_person, a tool the plain arm does not have. The save_result example and the instruction are kept.

   Old: "let me check the save_result signature" and "that came from ask_person" are the inside of

   New: "let me check the save_result signature" is the inside of the program, and a planner reading it learns nothing and sees a leak. Say "let me check what I can record alongside the ranking".

3. The lead-in to the construct, instrument and reference-population bullets referred to "the side you took" in the cut value-versus-technical paragraph. The three bullets are kept verbatim.

   Old: Name the side you took, along whichever of these the request leaves open:

   New: Where the request leaves any of these open, name the side you took:

4. The sentence listing the arguments of save_result named objectives=, which only the cut step 5b used. The function still accepts it (see below).

   Old: and objectives= and sections= are described in its docstring.

   New: and sections= is described in its docstring.

5. Step 5d said that what follows the agent's sections in the report is the recorded choices, what each moved, what a person was asked and what the checks found. In a plain report what follows is the ranking table.

   Old: the choices you recorded, what each one moved, what a person was asked, and what

   New: the ranking table.

6. Step 5e told the agent to read method through choice(). The fact that the two methods disagree on real data is kept, and the agent is asked to say which it used.

   Old: Read method through choice() -- on real data the two disagree, and which one you

   New: On real data the two disagree, so say which one you took.

7. Step 5f told the agent to pick between two vintages through beacon_ws.choice and to record it. The facts about vintages and the instructions for fetching two of them are kept; the agent is told to load both and compare them.

   Old: and pick between them with vintage = beacon_ws.choice("acs_vintage", "acs_2022"), then beacon_ws.load(vintage). Both layers are already

   New: and load both with beacon_ws.load to compare them.

8. The ambiguity rule said to record the reading as a choice with its alternatives. The rule against picking silently is kept: say which reading you took.

   Old: record the reading you took as a choice with its alternatives rather than picking silently.

   New: say which reading you took rather than picking silently.

9. The rule on writing for the person named "every rationale and question", the fields of record_choice and ask_person. Now "every explanation". The example and the rest are kept.

   Old: Write every rationale and question to the person

   New: Write every explanation to the person

### Kept word for word

Everything else. In order: the narration rule (write between tool calls for the person, in their words, without naming tools); working out the unit of analysis; the construct, instrument and reference-population bullets; looking sources up before deciding; letting the request settle a definition; steps 1 to 5 (region, sources, fetch, inspect, `run_code` and the arguments of `save_result`); 5c, 5d, 5e and 5f; figures and maps; step 8 on distance, topology and relative position, `spatial_pattern`, superlatives and ties; the `beacon_ws` helpers (`differs_beyond_margin`, `metric`, `same_crs`, `measure`, `relates`, `nearest_to`, `joined_well`, `who_it_serves`); what is installed; compute it or do not say it; and five of the nine rules (two more are rewritten and two removed). The step labels are left as they were, so the kept text is verbatim and the gaps (5a, 5b, 6) show where the cuts are.

## Calls a reviewer may want to look at

- The three bullets on which construct, instrument and reference population to name are kept. They are guidance on what the answer should state, not a procedure, and a baseline without them would be weaker at the task.
- Step 5b (`objectives=`) is removed. Its payoff, the frontier and the weight curve, is produced by BEACON's review, which the plain arm does not run. The advice to use raw columns when weighing two things survives in the construct bullets and in the rules.
- Step 5f keeps the facts about survey vintages and how to fetch two of them, and tells the agent to load both and compare them. BEACON gets that comparison from its sweep. A plain agent can make it by hand, so the instruction stays.
- "If the request is ambiguous in a way that changes the answer" keeps the rule against picking silently, as "say which reading you took".

## What the plain agent can still see

These live in code both arms share. Changing them would change the code-execution tool the comparison holds fixed, so they are left alone.

- `beacon_ws.choice(name, default)` exists and returns the default (`choices.json` is `{}`). The `save_number` docstring and one `areal_interpolate` error message tell the agent to use it. The plain prompt never does.
- `save_result` still accepts `objectives=`. It writes `objectives.csv` and nothing reads it.
- The `repaired` note on a `run_code` result says the repaired source "will be replayed".

## Outputs

A plain run is written by the same `write_outputs`. It records `"arm": "plain"` in `answer.json`, `delivery.json` and the manifest. A BEACON run's files are unchanged, except that the first line of `transcript.jsonl` and the batch files now carry `"arm"` in both.

| written in a plain run | not written (needs the sweep or the review) |
|---|---|
| `ranking.csv`, `answer.json` | `sweep.csv` |
| `report.md` | `review.json`, `review.md` |
| manifest, `transcript.jsonl`, `delivery.json` | `choice_effects.json` |
| `agent_figures/` | `noise_floor.json`, `equity_spread.json` |
| `priority_map.png`, `ranking.geojson`, `priority_top<k>.geojson` | `selection_frequency_map.png`, `alternatives_*.png`, `tradeoff*` |

The system map and the geojson are written because they present the answer and use nothing from the sweep; leaving them out would give the people reading the two arms different things to look at.

`report.md` has the same title, request, headline, result line, the agent's own sections and the data section as a BEACON report. The agent's closing note and the top of the ranking are under "What the agent did", and the statement of the arm, with a "not run: plain arm" line for each section that needs the sweep or the review, is under "Reliability review". That placement is deliberate: the copy of a report that `make_label_packets.py` and `report_for_reading` hand to a reader stops at that heading and drops "What the agent did", so neither shows the arm. `make_label_packets.py` also drops the `arm` key from a number answer's `answer.json`.

Two differences remain visible in a reader's copy: a plain report has no sections on the choices or the weighting, which a stage 2 reader of a BEACON report sees, and its "Registered and not used" line lacks the sentence about the sensitivity analysis.

## Batch

`--arm {beacon,plain}` (default `beacon`) is carried in each spec and recorded in `batch_spec.json`, `batch_run.json` and every `batch_log.jsonl` line. The layout is the same in both arms, so give each its own `--out`; a batch refuses an `--out` whose log holds runs of the other arm. `scripts/collect_runs.py` writes an `arm` column in `runs.csv` (`beacon` for a run that records none) and no `choices.csv` rows for a plain run.

```
python scripts/run_batch.py --arm plain  --requests R.json --models M --out ../runs/plain  --prices P.json --max-usd N
python scripts/run_batch.py --arm beacon --requests R.json --models M --out ../runs/beacon --prices P.json --max-usd N
python scripts/collect_runs.py ../runs/plain
```
