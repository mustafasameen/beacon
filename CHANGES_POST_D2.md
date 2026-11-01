# Post-D2 instrument fixes (branch post-d2-fixes, from ae1e78f; uncommitted)

Five defects from the round-14 referee (W1, W2), each checked against the code before changing it. Line
numbers are in the working tree after the change.

## (a) A value question is dropped only when the choice moves nothing over the whole replayed set

- Where: `src/beacon/agent/verify.py` 656-695 (the loop over `ask` decisions; was 621-633).
- Before: any `ask` whose one-at-a-time slice at the delivered configuration selected identical units became
  `settle`, whatever the choice did in combination with another. This also settled technical choices whose movement
  was never measured, and every choice of a single-number run (all such slices hold the one unit "(the answer)").
- After: converted to `settle` only for a VALUE choice whose movement (`gate.effect_for`, the mean Jaccard shift over
  every pair differing in that choice alone) is exactly 0, and the old guards still apply (no uncomputable alternative,
  at least two computed levels). Basis: "value-laden, and on this data it changes nothing: across all N replayed
  configurations, every pair that differs in this choice alone selects the same units (movement exactly 0; ...)".
  If the slice is identical but the movement is positive, the ask is kept and its basis gains "at the agent's own values
  every alternative selects the same units, but the choice moves the priority set by X across the replayed
  configurations ... so it is still asked". The consequence panel is still built from the slice.
- Side effect (intended): a single-number run no longer auto-settles its choices; their movement is undefined, so they
  stay asked, as `gate.py` already intended.
- Tests (`tests/test_verify.py`): `test_a_value_choice_that_matters_only_together_with_another_is_still_asked` (the
  referee's counterexample), `test_a_value_choice_inert_in_every_pair_is_still_settled_when_others_move`,
  `test_a_value_choice_that_moves_a_quantity_is_asked_not_settled_by_a_constant_unit_set`; the existing
  `test_a_value_choice_whose_alternatives_all_select_the_same_units_is_not_asked` still passes.

## (b) A design with failed or missing configurations is not converged

- Where: `src/beacon/agent/verify.py` 619-652 (was 598-611); `src/beacon/contracts.py` 236-256
  (`Sensitivity.incomplete_design`, docs); `src/beacon/check/critic.py` 679-695 (`_check_convergence`),
  message of `_check_design_completeness`; `src/beacon/agent/orchestrate.py` 2204-2243 (record).
- Before: `converged=True` always. `complete_design` already existed but came only from `design_is_complete` over the
  configurations that ran, so a level lost whole (every cell of one alternative failed) read as complete.
- After: `complete_design = design complete AND no configuration failed`; `converged = complete_design`. The distinct
  flag is `complete_design` / `design_gap` (already in the contract) read through the new property
  `Sensitivity.incomplete_design`. The gap text names the lost level ("losing every configuration with a = 'a2'").
  Carried into the record: a manifest note ("... so it is not marked converged"), `summarise()`, the review's
  `uncertainty.decomposition_quality` warning, and `converged` / `incomplete_design` on every entry of
  `choice_effects.json`.
- Decision to check: `critic._check_convergence` blocks on `converged=False` with the remedy "increase the sample
  size". That is wrong for an enumerated product and contradicts the documented "incomplete = warning, not block"
  contract (`tests/test_measure_sobol.py::test_an_incomplete_design_is_a_warning_and_not_a_block`), so it now returns
  nothing when `complete_design` is False and the existing `incomplete_design` warning carries the case. Genuine
  non-convergence still blocks. Delete that early return if an incomplete design should block.
- Tests: `test_a_failed_configuration_leaves_the_decomposition_unconverged_and_flagged`,
  `test_losing_every_configuration_of_one_level_is_also_an_incomplete_design`,
  `test_a_complete_design_is_still_converged`, `test_an_incomplete_design_is_a_warning_in_the_findings_not_a_block`
  (`test_verify.py`); `test_an_incomplete_design_that_is_not_converged_warns_and_does_not_block_on_convergence`
  (`test_measure_sobol.py`); `test_an_incomplete_design_is_not_converged_and_the_entries_say_so`
  (`test_choice_effects.py`).

## (c) No measured floor: settle only if movement is exactly 0, otherwise ask

- Where: `src/beacon/check/gate.py` 91-117 (`route_choice`, before the `below_floor` test at 119), not verify.py: `verify.py` still passes the placeholder
  zero (`ASSUMED_FLOOR`, `noise_floor_measured=False`), and the routing is where the comparison happened. Prose that
  said "compared against zero" now says what happens: `contracts.py` 232-235, `verify.py` docstring, `orchestrate.py`
  1819-1822 (report) and 2184-2189 (docstring), `check/review.py` 1612, `cli.py` (two prints, one comment).
- Before: with no measured floor a technical choice with movement 0 settled ("does not exceed the run's measured noise
  floor 0.000") and one with any movement was spanned ("exceeds the measured noise floor 0.000"), both describing a
  floor nobody measured.
- After: movement exactly 0: `settle`, basis "inert on this data, no floor measured: ..."; any positive movement:
  `ask`, basis "no floor measured: varying it moved the priority set by X ...". A movement never measured still asks as
  before. A measured floor, including a measured floor of 0, routes as before.
- Tests: `tests/test_gate.py::test_with_no_floor_measured_a_technical_choice_that_moved_the_set_is_asked`,
  `...moved_nothing_is_settled_as_inert`, `test_a_measured_floor_of_zero_still_settles_by_the_floor` (the old
  `test_with_no_floor_measured_routing_compares_against_zero...` asserted `span` and was replaced);
  `tests/test_verify.py::test_with_no_floor_a_technical_choice_that_moved_the_set_is_asked`, `..._moved_nothing_settles_as_inert`,
  `test_with_a_measured_floor_a_technical_choice_that_moved_the_set_is_still_spanned`;
  `test_choice_effects.py::test_a_run_with_no_measured_floor_writes_no_floor_and_says_so` now expects `ask`.
- Not changed: `measure/sensitivity.py::run` (non-agent path) also uses floor 0.0 without a resampler but leaves
  `noise_floor_measured=True`, so it is unaffected by this rule.

## (d) Replay equality (B2) is checked in ordinary runs

- Where: `src/beacon/agent/replay.py` 646-778 (`ReplayEquality`, `_score_signature`, `check_replay_equality`);
  `src/beacon/agent/verify.py` 552, 701-721 (new keyword `delivered_ranking`, the check, the record), 762 (field
  `VerifiedRun.replay_equality`), 807-812 (`summarise`); `src/beacon/manifest.py` 204, 410 (`Manifest.replay_equality`,
  written to the manifest only when set); `src/beacon/check/review.py` 1245-1277, 2025-2028 (check
  `compute.replay_equality`); `src/beacon/agent/orchestrate.py` 633 (`_review` passes `delivered_ranking=analyst.ranking`)
  and 2204-2243 (`choice_effects` entries).
- Before: nothing compared the replay at the taken configuration with the delivered answer; only
  `redeliver_under` compared outputs, after a person's override.
- After: the sweep row holding every choice at its taken value is compared with the delivered ranking. Pass: the same
  top-k set, or the two rankings equal apart from the order of units tied on a score (the same signature the override
  check uses: unit and score to 9 decimals, order ignored; recorded as `tie_order_only`). A single-number answer
  compares by value (relative 1e-9). A replay that failed at the taken values is a fail. Fail: the manifest gets the
  structured `replay_equality` record (verdict, reason, units only in each set) and the note "replay equality: FAILED --
  ..."; the review gets a failing check `compute.replay_equality` (so the release recommendation is hold for expert
  review); `summarise()` prints it; every `choice_effects.json` entry carries `replay_equality` ("pass", "fail",
  "not checked") and `replay_mismatch`. The run is not aborted and routes are not changed on a fail.
- `delivered_ranking` is a keyword so existing callers (`beacon reverify`, tests) report "not checked" rather than
  comparing against a ranking that need not match their sweep.
- Tests: `test_verify.py::test_a_replay_that_reproduces_the_delivered_set_passes_and_is_recorded`,
  `test_a_replay_that_differs_from_the_delivered_set_fails_loudly_with_the_mismatch`,
  `test_units_tied_at_the_cut_taken_in_another_order_are_the_same_answer`,
  `test_a_replay_that_failed_at_the_taken_values_fails_the_check`,
  `test_a_quantity_is_compared_by_its_value_not_by_its_one_unit`,
  `test_without_a_delivered_ranking_the_check_says_it_was_not_made`; `test_choice_effects.py::
  test_a_failed_replay_equality_is_on_every_entry_with_what_differed`,
  `test_a_run_whose_replay_differs_from_what_it_delivered_says_so_in_every_record` (end to end through `write_outputs`:
  manifest, notes, `choice_effects.json`, `review.json`); `test_write_outputs_writes_the_file_with_the_runs_own_decisions`
  now also asserts a real scripted run passes; `test_manifest.py::test_the_replay_equality_record_is_written_only_when_there_is_one`.
- `choice_effects.json` stays a list; the four new keys (`converged`, `incomplete_design`, `replay_equality`,
  `replay_mismatch`) are repeated on every entry, as `floor` already is. `ENTRY_KEYS` in the tests was extended.

## (e) A person's first answer is final within a run

- Where: `src/beacon/manifest.py` 250-295 (`Manifest.record_choice`; was 250-273; the new branch starts at 269).
- Before: an existing human settlement survived a later non-human record, but a second record also labelled human
  replaced it wholesale.
- After: a second record by a person for the same choice (same name, or the same decision under another name) is
  rejected; the first answer stands (under the name the code binds, as before) and a note records it: "a second
  record by a person (X, ...) was rejected: the first answer is final within a run", or "with the same answer was
  ignored". No explicit revise path exists in the code (searched: the `ask_person` tool declines to re-ask a settled
  choice, `run_hitl` only reaches choices still routed to `ask`, and nothing else sets `settled_by` or `taken` apart
  from `hitl/session.py::_apply_answer`, which edits a choice in place and is out of reach of this rule), so none is kept.
  A person answering over the agent's own default is still accepted.
- Tests (`tests/test_manifest.py`): `test_a_second_record_by_a_person_cannot_replace_the_first_answer`,
  `test_a_second_person_record_under_the_name_the_code_binds_keeps_the_first_answer_and_that_name`,
  `test_a_second_person_record_with_the_same_answer_is_ignored_and_noted`,
  `test_a_person_answering_over_a_default_is_still_accepted`,
  `test_a_later_non_human_record_still_leaves_the_person_answer_with_its_note`.

## Test counts

- Before (unmodified ae1e78f): the full suite takes over 3 minutes here, so 18 relevant files were run: 448 passed, 0
  failed (354 + 94). A full run reached 58% with no failure before it was stopped.
- After: the whole suite, in four chunks each under 3 minutes: 1891 passed, 55 skipped (network or slow markers), 0
  failed; 1946 collected, 28 more than the 1918 before. The 18 relevant files: 476 passed.
- The new and updated tests were also run against the unmodified source (five test files): 29 of them fail there, so
  they do test the changed behaviour.

Files touched: `src/beacon/{manifest,contracts,cli}.py`, `src/beacon/agent/{verify,replay,orchestrate}.py`,
`src/beacon/check/{gate,critic,review}.py`, and tests `test_verify`, `test_gate`, `test_manifest`, `test_choice_effects`,
`test_measure_sobol`. Nothing in beacon-e8 or beacon-x3 was touched.
