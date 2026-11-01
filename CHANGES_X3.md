# X3 control harness: changes on branch x3-control (from ae1e78f), uncommitted

Items B1-B6 and B8 of section 7 of `plan/x3-human-control-design.md`, with the ScriptedPerson answerer.
Not built: B7 (replay check), B9 (fixture source), B10 (oracle). No model API call, network or HiPerGator is used
by anything here; the tests use the scripted fake client in `tests/test_agent.py`.

All hooks are off unless set. A run given none is the run it was, with three exceptions that are deliberate
and listed at the end (the checkpoint now carries more, `ask_person` binds unmatched words, and the pinned BEACON
belt hash changed).

## How the pieces fit

A **fork point** is the first assistant turn that calls `ask_person` / `ask_user` or, with `code_point`, the first
turn that calls `run_code` having asked nothing. `run_to_point` runs the agent to it and stops before the turn's tools
run. `fork` writes N child directories, each with a copy of the workspace and a **checkpoint marked pending**
(the turn is kept, its tools unrun). A child is then an ordinary resumed run: `child.run_analyst(...)` /
`child.run_everything(...)` go through the same `run_analyst` / `run_everything`, and the runtime's resume path
carries out the pending turn first. A child that dies is resumed from its own later checkpoint by the same directory.

## B1 snapshot after the ask turn, with a workspace copy

- Files: `agent/runtime.py` (`TurnPoint`, `Stop`, `Inject`, `RunControl`, the point detection in `_run`),
  new `agent/fork.py` (`Snapshot`, `take_snapshot`, `run_to_point`, `tree_md5`, `code_revision`).
- Decision: the snapshot is taken by a runtime hook (`RunControl.on_point`) after the assistant turn is appended and
  before any of its tools run; the run ends there (`AgentResult.stopped=True`, `stopped_at="question"|"code"`).
  Immutable = a frozen dataclass over one canonical JSON string, id = its sha256, plus an md5 of the workspace copy
  that `Snapshot.verify()` checks before every fork; `state` returns a fresh parse so callers cannot mutate it.
  The copy leaves out `run-state.json` (a child would resume from the parent's checkpoint instead).
- Tests: `tests/test_fork.py` (two children's message prefixes are byte-identical up to the answer and equal the
  snapshot's; system and tools identical; immutability, tamper detection, load by id).

## B2 serialise and restore Preflight, answered questions, analyst state

- Files: `agent/preflight.py` (`Preflight.to_dict/restore`, `unbound`), `agent/toolbelt.py` (`AskState`: the
  `answered` list and the words waiting to be bound, now an object shared into the tool), `agent/analyst.py`
  (`AnalystState` bundles preflight, AskState, the `saved_code/unsaved` dict, the data-handling `noted` set and
  the two reminder flags; `build_tools(context=...)`), `agent/checkpoint.py` (`analyst`, `records`, `counters`,
  `recall`, `pending` in the file; `build_state`, `write_state`, `clean`), `agent/recall.py`.
- Decision: state is restored **in place** (the tools hold the objects), through `RunControl.save_state/restore_state`,
  which `run_analyst` always supplies. So the ordinary checkpoint resume also restores the declaration; before, a
  resumed BEACON run had a fresh Preflight and was refused at `run_code`. Tool-call records are saved too (the
  replay needs the repaired source in `output`/`ran`); the cap counters (`spent_on_failure`, `granted`) and
  `point_done` are saved so a resume does not forget a refund or the point.
- Tests: `test_fork.py` (restored child not refused at run_code; the control: a fresh Preflight is; a run resumed
  after a crash keeps its declaration; a child under a different prompt/tool list is refused by md5).

## B3 resume with the pending call answered by the child's answerer

- Files: `agent/checkpoint.py` (`load` keeps a trailing assistant turn when the file says `pending`),
  `agent/runtime.py` (resume prologue: `execute_turn` for a question point, `hold_turn` for a code point),
  `agent/fork.py` (`fork`, `ChildSpec`, `ChildRun`).
- Decision: no new resume path. The child's checkpoint is what `checkpoint.load` already reads, so the pending
  `ask_person` reaches the answerer the child's `run_analyst` was given. `fork` also checks the code (md5 of the
  package source) is the snapshot's, records `as_of`, the fetch records (`from_cache` kept) and the code revision in
  `fork.json`, and pins the fetch cache for the pair (`BEACON_CACHE_DIR`, TTL 30 days via `ChildRun.environment` /
  `applied_environment()`, so whichever child fetches second is served what the first got).
- The prefix cost is in the snapshot and `pair.json` once; a child's `usage` is its own calls; `attribute_cost`
  splits the prefix evenly.
- Tests: `test_fork.py` (each child's own text comes back; own workspace copy; record of the fork; prefix priced once).

## B4 `ask_user` for the plain belt

- Files: `agent/toolbelt.py` (`make_ask_user_tool`), `agent/analyst.py` (`ask_user=` on `build_tools` /
  `run_analyst`, `ASK_USER_BULLET`, `PLAIN_ASK_SYSTEM`), `agent/orchestrate.py` (`run_everything(ask_user=)`).
- Decision: a flag, not a new arm name, so `ARMS`, the plain belt and `PLAIN_SYSTEM` (and the pinned hashes in
  `test_evidence_arm.py`) are untouched when it is off. The prompt is `PLAIN_SYSTEM` plus one bullet in the place
  BEACON's ask bullet was cut from; it keeps BEACON's trigger sentence and drops options, recommendation, name,
  choice(). The tool has no options and records nothing but a manifest note; answers come from the same answerer
  callable (payload with `options: []`, `tool: "ask_user"`); nobody answering is reported to the agent.
- Tests: `tests/test_ask_user.py`.

## B5 an unmatched answer is bound, not left under the recommendation

- Files: `agent/toolbelt.py` (`ask_person`: unmatched words are recorded `binding="pending"`, returned as
  `needs_binding` with `answer: None`; `bind_answer_to`; `_named_option`), `agent/preflight.py` (`unbound` blocks
  `run_code`), `manifest.py` (`Choice.binding`; `record_choice` keeps a person's words), `agent/analyst.py`
  (`conclude_analyst` notes words never bound), `agent/orchestrate.py` (report), `agent/runlog.py`,
  `agent/reverify.py`.
- Decision: the agent binds by calling `ask_person` again with the same `name` and `bind_answer_to`: an offered
  option named by its text (`binding="option"`) or a new value (`binding="new"`; every option stays an alternative,
  so the sweep can still run the recommendation). Bound = `settled_by=HUMAN`, `said` kept. No new tool, so the belt
  membership is unchanged. Until bound, `Preflight.require_ready` refuses every cell. The report prints
  `they said: "..."` and the value used with how it was bound; an unbound answer is reported as never bound.
- Tests: `tests/test_unmatched_answer.py` (planted unmatched answer ends `new`/`option`, never the recommendation;
  the cell before binding is refused; end to end through `run_one` the report shows the words beside the value).
  Two tests in `test_toolbelt.py` that asserted the old silent behaviour were rewritten.

## B6 statement before the first cell

- Files: `agent/runtime.py` (`Inject`, `hold_turn`), `agent/analyst.py` (`run_analyst(statement=...)`),
  `agent/fork.py` (a `code` point; each child gets its own statement from `ChildSpec.statement` or
  `answerer.statement()`).
- Decision: the statement is a user turn in which every call of the held turn is answered "Not run yet..." and the
  text follows as a text block (the API requires results first). The held calls are not recorded as tool calls.
  Once only, never after the agent has asked.
- Tests: `test_fork.py` (text arrives before any code runs, checked in the live transcript order; off by default;
  said once; not after a question; a `code` fork gives each child its own statement over an identical prefix).

## B8 per-turn, unclipped transcript flush

- Files: `agent/runlog.py` (`LiveTranscript`, `LIVE_NAME`; `plain` now converts `SimpleNamespace`), `agent/runtime.py`
  (`AgentRuntime(transcript_path=...)`), `scripts/run_batch.py` (the batch passes `<run>/transcript_live.jsonl`).
- Decision: a second file, `transcript_live.jsonl`, written event by event and flushed; `transcript.jsonl` (clipped, end
  of run) is unchanged so its readers are not. Never raises.
- Tests: `tests/test_live_transcript.py` (died mid-loop; unclipped vs the clipped record; SIGKILL from inside a
  subprocess on the third model call; resume appends; unwritable path costs the record only).

## ScriptedPerson (`agent/asking.py`)

First question (or `statement()`) gets the priority text verbatim, every other question gets
`NO_PREFERENCE = "I have no preference on that; use your recommendation."`, each reply logged with its rule;
no `answered_by` label so it is recorded as a person. `run_batch.run_one` uses it when the spec has
`"person": {"priority": ...}`; `ask_user` and `inject_statement` are spec keys too. Tests: `tests/test_scripted_person.py`.
The design doc (section 3) says later questions get the same text; the task brief says the fixed reply, which is built;
`other_reply=<priority>` gives the doc's version.

## Behaviour that changed for runs that do not use the new hooks

1. The checkpoint file holds more (analyst state, records, counters, recall) and a resume restores them.
2. `ask_person` on an unmatched answer: see B5. Its description and schema changed, so `BEACON_BELT_SHA` in
   `tests/test_evidence_arm.py` was updated (the plain belt, `SYSTEM` and `PLAIN_SYSTEM` hashes are unchanged).
3. `runlog.plain` converts `SimpleNamespace` (test fakes) to dicts instead of a repr.
