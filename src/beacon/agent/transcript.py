"""A readable account of one run, for someone who was not watching it.

Two audiences, one document. A planner needs to know what the system concluded and what it was
unsure about; a colleague auditing the work needs to see every call the agent made and every
decision it recorded. Splitting those into separate artefacts means the planner reads a summary
nobody can check and the auditor reads a log nobody can follow, so this puts the conclusion first
and the evidence underneath it.

The ordering is not a style preference, and it turns on a distinction worth stating.

Ash et al. (2026) surveyed regional councils, national response agencies and private firms on
presenting flood-risk uncertainty to decision-makers, and found conventional outputs -- extent,
depth, a ranking -- rated **more** useful than confidence and exceedance figures. That is a
finding about *statistical uncertainty representations*, and it is why the noise floor and the
variance decomposition sit near the end here rather than at the front.

It is **not** a reason to demote the value-laden choices. A weighting between economic loss and
social vulnerability is not uncertainty about a fact; it is a position about what matters, and
the whole premise of this problem is that no measurement settles it. Collapsing it into a single
confident ranking would hide the one thing a planner is actually entitled to decide. So it comes
second, immediately after the answer it produced, and before anything statistical.

Design lineage: Realises designed stage 10 (Actionable Outputs), for a reader rather than a machine.
"""

from __future__ import annotations

import re

import json

from beacon.agent.analyst import result_meta_of
from typing import Any


def _fmt(value: Any, width: int = 60) -> str:
    text = str(value)
    return text if len(text) <= width else text[: width - 1] + "…"


_LOADED_LAYER = re.compile(r"""load\(\s*["\']([^"\']+)["\']""")


def _floor_describes_this_analysis(run: Any) -> bool:
    """Whether the measured floor was taken on data this analysis actually reads.

    The floor is produced by resampling the CDC SVI index within its published margins and
    recomputing the ranking, because SVI is the only input among ours that publishes margins at
    all. That makes it a genuine floor for a run whose ranking depends on SVI, and a number about
    a different dataset for a run whose ranking does not.

    Observed on a Butte County wildfire run: the ranking was a deterministic sort of
    ``WFIR_EALT``, SVI was never an input, and the transcript still told the reader that
    "resampling the input data within its published margins of error ... moves the ranking by
    0.462". Every wildfire effect was then declared to sit below a floor measured on data the
    analysis had not used.
    """
    loaded = set(_LOADED_LAYER.findall(run.analysis_code or ""))
    svi_layers = {
        name
        for name, layer in run.workspace.layers.items()
        if "svi" in str(getattr(layer, "source", "")).lower()
    }
    return bool(loaded & svi_layers)


def render(run: Any, *, top_n: int = 10) -> str:
    """Build the markdown transcript for a completed :class:`FullRun`."""
    v = run.verified
    manifest = run.manifest
    ranking = run.analyst.ranking
    lines: list[str] = []

    add = lines.append
    add("# What the agent did, and what it found")
    add("")
    add(f"> {manifest.prompt}")
    add("")

    # -- 1. the answer -------------------------------------------------------------------
    add("## 1. The answer")
    add("")
    # The analyst's own snapshot, not a live read: the sweep rewrites result_meta.json
    # once per configuration, so reading it here labels this ranking with the last
    # configuration's description.
    meta = result_meta_of(run)
    plural = str(meta.get("units") or "units").strip()
    unit_word = plural[:-1] if plural.endswith("s") else plural
    if str(meta.get("kind", "ranking")) == "number":
        # A quantity has no top-k and no map of the places in it. Rendered through the ranking
        # wording it came out as "1 units ranked", which describes the file this was stored in
        # rather than the answer.
        value = meta.get("value")
        shown = f"{value:,.4g}" if isinstance(value, (int, float)) else str(value)
        add(f"**{shown}** {meta.get('what', '')}".rstrip() + ".")
        add("")
    else:
        add(
            f"**{len(ranking)} {unit_word}s ranked** by {meta.get('what', 'score')}. The {v.k} "
            f"highest are listed below; the full result is in `ranking.csv` and "
            "`ranking.geojson`, and `priority_map.png` shows them in place."
        )
        add("")
        add(f"| rank | {unit_word} | {meta.get('what', 'score')} |")
        add("|---:|---|---:|")
        for i, row in enumerate(ranking.head(top_n).itertuples(index=False), start=1):
            add(f"| {i} | {row.unit} | {row.score:.4f} |")
        if len(ranking) > top_n:
            add(f"| … | *{len(ranking) - top_n:,} more in `ranking.csv`* | |")
        add("")

    # -- 2. the judgement calls --------------------------------------------------------
    add("## 2. What this answer depends on")
    add("")
    effects = {e.choice: e for e in v.sensitivity.effects}
    floor = v.sensitivity.noise_floor
    add(
        "These are the decisions a different analyst could reasonably have made "
        "differently. None of them is settled by measurement; the last column only says how "
        "much each one moved the ranking."
    )
    add("")
    add("| the decision | what I used | settled by | moved the answer |")
    add("|---|---|---|---|")
    for choice in manifest.choices:
        effect = effects.get(choice.name)
        settled = getattr(getattr(choice, "settled_by", None), "value", "?")
        if effect is None:
            moved = "not measured"
        elif effect.movement is None:
            moved = "not measured"
        elif not v.floor_measured:
            moved = f"{effect.movement:.3f}, with no floor to compare it with"
        elif v.sensitivity.clears_floor(effect.movement):
            moved = f"**yes** ({effect.movement:.3f})"
        elif not v.sensitivity.below_floor(effect.movement):
            moved = f"at the noise floor, within its uncertainty ({effect.movement:.3f})"
        else:
            moved = f"less than the data's own noise ({effect.movement:.3f})"
        asked = getattr(choice, "question", "") or choice.name.replace("_", " ")
        add(f"| {_fmt(asked, 62)} | {_fmt(choice.taken, 34)} | {settled} | {moved} |")
    add("")
    if v.floor_measured and _floor_describes_this_analysis(run):
        add(
            f"\"Less than the data's own noise\" means: resampling the input data within its "
            f"published margins of error, changing no decision at all, moves the ranking by "
            f"**{floor:.3f}**. A decision that moves it by less than that is not one worth "
            "arguing over."
        )
    elif v.floor_measured:
        add(
            f"**The floor of {floor:.3f} was measured on data this analysis does not read.** It "
            "comes from resampling the CDC Social Vulnerability Index within its published "
            "margins, which is the only input of ours that publishes margins at all -- but this "
            "ranking does not depend on SVI, so the number does not describe the uncertainty in "
            "*these* inputs. Treat the comparisons above as provisional: the quantity that would "
            "settle them has not been measured for this run."
        )
    else:
        reason = (getattr(run, "floor_detail", None) or {}).get("reason")
        add(
            "**The noise floor was not measured for this run**"
            + (f" ({reason})" if reason else "")
            + ", so no movement in this column has been compared with the data's own uncertainty."
        )
    add("")

    escalated = list(v.escalations)
    if escalated:
        add("### What a person was asked")
        add("")
        by_name = {c.name: c for c in manifest.choices}
        for decision in escalated:
            choice = by_name.get(decision.choice)
            settled = getattr(getattr(choice, "settled_by", None), "value", "?")
            who = "a person chose this" if settled == "human" else f"defaulted ({settled})"
            asked = getattr(choice, "question", "") if choice else ""
            add(f"- **{asked or decision.choice}**")
            add(f"  - {decision.basis}")
            add(f"  - answer: `{_fmt(choice.taken if choice else '?', 50)}`, {who}")
            consequence = v.consequences.get(decision.choice)
            if consequence:
                for level, units in consequence.per_alternative.items():
                    add(
                        f"  - under `{_fmt(level, 34)}`: {len(units)} {unit_word}s selected"
                    )
        add("")
        add("`alternatives_*.png` shows each of these answers as a map.")
        add("")

    # -- 3. how much to trust the order -----------------------------------------------
    add("## 3. How much of this order is solid")
    add("")
    add(
        f"The agent's analysis was re-run **{v.configurations} times**, once for every "
        f"combination of the alternatives it said it could reasonably have chosen instead. "
        f"{unit_word.capitalize()}s that keep appearing are the ones that do not depend on "
        "those judgement calls."
    )
    add("")
    add(f"| appears in | {unit_word}s |")
    add("|---|---:|")
    for share, label in ((1.0, "every configuration"), (0.9, "at least 90%"),
                         (0.5, "at least half"), (0.25, "at least a quarter")):
        add(f"| {label} | {len(v.selected_at_least(share))} |")
    add(f"| at all | {len(v.units_seen)} |")
    add("")
    stable = v.selected_at_least(0.5)
    if stable:
        add(
            f"**{len(stable)} {unit_word}s appear in at least half of all configurations.** Those are "
            "the least sensitive to how the analysis was set up:"
        )
        add("")
        add("`" + "`, `".join(stable[:15]) + "`" + (" …" if len(stable) > 15 else ""))
        add("")
    add("See `selection_frequency_map.png` for this as a map.")
    add("")

    # -- 4. what it did ------------------------------------------------------------------
    add("## 4. What the agent actually did")
    add("")
    add(
        f"{run.analyst.steps} steps. Nothing below was scripted: the agent chose which sources "
        "to use, which of their columns held what it needed, and what code to write."
    )
    add("")
    add("| # | tool | detail |")
    add("|---:|---|---|")
    for i, record in enumerate(run.analyst.result.tool_calls, start=1):
        detail = json.dumps(record.input)
        if record.name == "run_code":
            detail = f"{len(record.input.get('code', ''))} characters of Python"
        add(f"| {i} | `{record.name}`{' **failed**' if record.is_error else ''} | {_fmt(detail, 78)} |")
    add("")

    add("### Data it fetched")
    add("")
    add("| source | records | ok |")
    add("|---|---:|---|")
    seen: set[str] = set()
    for fetch in manifest.fetches:
        if fetch.source in seen:
            continue
        seen.add(fetch.source)
        add(f"| {fetch.source} | {fetch.n_records or 0:,} | {'yes' if fetch.ok else 'no'} |")
    add("")

    # -- 5. independent checks ------------------------------------------------------------
    add("## 5. Independent checks")
    add("")
    add(
        "These are run by code the agent cannot call, against the run record and the outputs "
        "rather than against the agent's own account of what it did."
    )
    add("")
    if v.findings:
        for finding in v.findings:
            severity = getattr(finding, "severity", "?")
            add(f"- **[{severity}]** {getattr(finding, 'message', finding)}")
    else:
        add("No findings.")
    add("")
    if v.failed_configurations:
        add(
            f"{v.failed_configurations} of {v.configurations + v.failed_configurations} "
            "configurations could not be computed and were excluded rather than counted as "
            "having selected nothing."
        )
        add("")

    add("## 6. Provenance")
    add("")
    for note in manifest.notes:
        add(f"- {note}")
    add("")
    add(
        f"Full machine-readable record in `manifest-{manifest.run_id}.json`; every configuration "
        "and what it selected in `sweep.csv`."
    )
    return "\n".join(lines)
