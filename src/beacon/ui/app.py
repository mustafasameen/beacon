"""A browser view of a run, for someone who will never open a terminal.

Planners are the audience the outputs exist for, and a Rich panel in a terminal is not something
an emergency manager is going to open. This renders the same run record as a page: the ranking on
an interactive map, the decision that produced it, what each alternative would select instead, and
the provenance underneath.

It reads a finished run's output directory rather than driving the agent itself. Keeping the
viewer separate from the runner means a demo cannot fail because a service was slow, the page can
be reopened later against the same directory, and the thing on screen is provably the thing that
was written rather than something recomputed for display.

    streamlit run src/beacon/ui/app.py -- --run-dir path/to/outputs
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="BEACON", page_icon="//", layout="wide")

PALETTE = [
    [255, 245, 235], [254, 224, 194], [253, 190, 133],
    [253, 141, 60], [230, 85, 13], [166, 54, 3],
]


def _run_dir() -> Path:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=False, default=None)
    known, _ = parser.parse_known_args(sys.argv[1:])
    if known.run_dir:
        return Path(known.run_dir)
    return Path(st.session_state.get("run_dir", "."))


@st.cache_data(show_spinner=False)
def _load(run_dir: str) -> dict:
    """Read everything a run wrote. Missing pieces are absent, not invented."""
    directory = Path(run_dir)
    out: dict = {"dir": directory}
    ranking = directory / "ranking.csv"
    if ranking.exists():
        out["ranking"] = pd.read_csv(ranking, dtype={"unit": str})
    geo = directory / "ranking.geojson"
    if geo.exists():
        out["geojson"] = json.loads(geo.read_text())
    for name in ("transcript.md", "report.md"):
        path = directory / name
        if path.exists():
            out[name] = path.read_text()
    manifests = list(directory.glob("manifest-*.json"))
    if manifests:
        out["manifest"] = json.loads(manifests[0].read_text())
    sweep = directory / "sweep.csv"
    if sweep.exists():
        out["sweep"] = pd.read_csv(sweep)
    return out


def _colour(score: float, lo: float, hi: float) -> list[int]:
    if hi <= lo or pd.isna(score):
        return [230, 230, 230]
    band = min(int((score - lo) / (hi - lo) * len(PALETTE)), len(PALETTE) - 1)
    return PALETTE[band]


def _map(data: dict, top_k: int) -> None:
    import pydeck as pdk

    geojson = data.get("geojson")
    if not geojson:
        st.info("No geometry was written for this run.")
        return
    features = [f for f in geojson["features"] if f["properties"].get("score") is not None]
    if not features:
        st.info("No scored units to draw.")
        return
    scores = [f["properties"]["score"] for f in features]
    lo, hi = min(scores), max(scores)
    # Match the top-k by unit identifier, not by object identity. Streamlit's cache returns a
    # fresh copy of the loaded geojson on every rerun, so identities are not stable across the
    # slider changing, and the highlight silently applied to nothing.
    ranked = sorted(features, key=lambda f: -f["properties"]["score"])
    top = {f["properties"].get("unit") for f in ranked[:top_k]}
    for feature in features:
        score = feature["properties"]["score"]
        is_top = feature["properties"].get("unit") in top
        # The highlight must not be a colour the choropleth can already produce. Filling the
        # top-k red made them indistinguishable from the darkest band of an orange ramp, which
        # is a highlight that highlights nothing. A cool outline against a warm ramp cannot be
        # confused with a high score.
        # Outlining twenty places among eleven hundred is invisible at county scale, whatever
        # colour the outline is: the control appeared to do nothing because, on screen, it did
        # nothing. Muting everything that is not selected is what makes the selection legible
        # and makes moving the slider visibly change the map.
        colour = _colour(score, lo, hi)
        feature["properties"]["fill"] = (
            [*colour, 240] if is_top else [*colour, 90]
        )
        feature["properties"]["is_top"] = is_top
        feature["properties"]["line"] = [23, 78, 120] if is_top else [255, 255, 255]

    layer = pdk.Layer(
        "GeoJsonLayer",
        {"type": "FeatureCollection", "features": features},
        stroked=True,
        filled=True,
        get_fill_color="properties.fill",
        get_line_color="properties.line",
        # A constant width, not a per-feature accessor. deck.gl builds the stroke as its own
        # PathLayer, and a `properties.*` accessor there threw
        # "Cannot read properties of undefined (reading 'length')" on every frame, so no polygon
        # drew at all -- the map showed a basemap and nothing else. The selection is carried by
        # fill opacity and outline colour instead, both of which the fill layer resolves fine.
        get_line_width=1,
        line_width_min_pixels=1,
        pickable=True,
        auto_highlight=True,
    )
    coords = [
        c
        for f in features[:200]
        for poly in (f["geometry"]["coordinates"] if f["geometry"]["type"] == "MultiPolygon" else [f["geometry"]["coordinates"]])
        for ring in poly
        for c in (ring if isinstance(ring[0], (int, float)) is False else [ring])
    ]
    lons = [c[0] for c in coords if isinstance(c, (list, tuple)) and len(c) >= 2]
    lats = [c[1] for c in coords if isinstance(c, (list, tuple)) and len(c) >= 2]
    view = pdk.ViewState(
        longitude=sum(lons) / len(lons) if lons else -95.4,
        latitude=sum(lats) / len(lats) if lats else 29.8,
        zoom=8.4,
    )
    st.pydeck_chart(
        pdk.Deck(
            layers=[layer],
            initial_view_state=view,
            map_style=None,
            tooltip={"text": "{unit}\nscore {score}"},
        )
    )


def _pending(run_dir: Path):
    """A run that has reached its question and is waiting for a person, or None.

    The app reads a pickled run only when one is present and no answer has been recorded yet.
    That is the whole interactive surface: everything else here views what a run already wrote,
    because a viewer that recomputes is a viewer that can disagree with the record.
    """
    path = run_dir / "run.pkl"
    if not path.exists():
        return None
    import pickle

    try:
        run = pickle.load(path.open("rb"))
    except Exception:  # noqa: BLE001 -- an unreadable run is simply not a pending one
        return None
    if not run.verified.escalations:
        return None
    settled = {
        c.name: getattr(getattr(c, "settled_by", None), "value", None) for c in run.manifest.choices
    }
    if any(settled.get(d.choice) == "human" for d in run.verified.escalations):
        return None
    return run


def _ask(run, run_dir: Path) -> bool:
    """Put the escalated question to whoever is looking at the page. Returns True if answered."""
    from beacon.agent.orchestrate import write_outputs
    from beacon.agent.transcript import render as render_transcript
    from beacon.hitl import run_hitl

    v = run.verified
    by_name = {c.name: c for c in run.manifest.choices}
    st.warning(
        "This run has reached a decision that no measurement settles. "
        "It is waiting for a person."
    )

    answers: dict[str, object] = {}
    for decision in v.escalations:
        choice = by_name.get(decision.choice)
        if choice is None:
            continue
        options = [choice.taken, *[a for a in choice.alternatives if a != choice.taken]]
        consequence = v.consequences.get(decision.choice)
        effect = next(
            (e for e in v.sensitivity.effects if e.choice == decision.choice), None
        )

        with st.container(border=True):
            asked = getattr(choice, "question", "") or _pretty(decision.choice)
            st.markdown(f"### {asked}")
            st.caption(f"recorded as `{decision.choice}` -- {decision.basis}")
            if st.session_state.get(f"committed_{decision.choice}"):
                st.markdown("**Why the agent leaned the way it did:**")
                st.info(choice.rationale)

            if effect is not None:
                floor = v.sensitivity.noise_floor
                if effect.movement is None:
                    st.markdown(
                        "How far changing this moves the answer was not measured for this run, "
                        "so it cannot be compared against the data's own uncertainty."
                    )
                elif not v.floor_measured:
                    st.markdown(
                        f"Changing this moves the answer by {effect.movement:.3f}. No noise "
                        "floor was measured for this run, so this cannot be compared against "
                        "the data's own uncertainty."
                    )
                elif not v.sensitivity.below_floor(effect.movement) and not v.sensitivity.clears_floor(
                    effect.movement
                ):
                    st.markdown(
                        f"Changing this moves the answer about as much as the data's own "
                        f"uncertainty does ({effect.movement:.3f} against {floor:.3f}, within the "
                        "floor's own uncertainty). It is reported across its alternatives."
                    )
                elif v.sensitivity.clears_floor(effect.movement):
                    st.markdown(
                        f"Changing this moves the answer **more** than the data's own "
                        f"uncertainty does ({effect.movement:.3f} against {floor:.3f}). "
                        "It is worth deciding deliberately."
                    )
                else:
                    st.markdown(
                        f"Changing this moves the answer **less** than the data's own "
                        f"uncertainty does ({effect.movement:.3f} against {floor:.3f})."
                    )

            if consequence:
                rows = []
                base = set(consequence.per_alternative.get(options[0], []))
                for option in options:
                    units = set(consequence.per_alternative.get(option, []))
                    rows.append(
                        {
                            "if you choose": str(option),
                            "places selected": len(units),
                            "new vs the first option": len(units - base),
                            "dropped vs the first option": len(base - units),
                        }
                    )
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

            committed_key = f"committed_{decision.choice}"
            if not st.session_state.get(committed_key):
                st.caption(
                    "Answer before you are told which one the agent picked. Seeing the "
                    "suggestion first pulls the answer towards it, and an agreement rate "
                    "collected that way measures compliance rather than agreement."
                )
                picked = st.radio("Your decision", options, key=f"ans_{decision.choice}")
                if st.button("Lock in my answer", key=f"lock_{decision.choice}"):
                    st.session_state[committed_key] = picked
                    st.rerun()
                st.stop()

            picked = st.session_state[committed_key]
            agreed = picked == options[0]
            st.markdown(f"**You chose `{picked}`.**")
            if agreed:
                st.info(f"The agent would have picked `{options[0]}` too.")
            else:
                st.warning(
                    f"The agent would have picked `{options[0]}`. Yours is what gets recorded."
                )
            answers[decision.choice] = picked

    if st.button("Record this decision and produce the outputs", type="primary"):
        run_hitl(
            run.manifest,
            v.decisions,
            sensitivity=v.sensitivity,
            consequences=v.consequences,
            answers=answers,
            announce_summary=False,
        )
        from beacon.agent.orchestrate import OutputsIncomplete

        try:
            written = write_outputs(run, run_dir)
        except OutputsIncomplete as exc:
            written = exc.written
            st.warning(
                "Some outputs could not be written: "
                + ", ".join(failure["part"] for failure in exc.failures)
            )
        (run_dir / "transcript.md").write_text(render_transcript(run))
        import pickle

        pickle.dump(run, (run_dir / "run.pkl").open("wb"))
        st.success(f"Recorded. {len(written) + 1} files written.")
        _load.clear()
        st.rerun()
    return False


def _what_if(run_dir: Path) -> None:
    """Checkpoint 4: change an assumption and see the answer move, without re-running the agent.

    The call anticipates a panel giving "live, on-the-spot prompts or parameter adjustments for
    teams to execute with their agent in real time". That is only affordable because the agent's
    analysis is replayable: the same code it wrote is re-executed with different values for the
    choices it recorded, so a what-if costs a second of sandboxed compute rather than a fresh
    agent run. Asking the model again would also answer a slightly different question each time,
    and then the difference between two answers would not be attributable to the change.
    """
    import pickle

    path = run_dir / "run.pkl"
    if not path.exists():
        return
    try:
        run = pickle.load(path.open("rb"))
    except Exception:  # noqa: BLE001
        return

    choices = [c for c in run.manifest.choices if c.alternatives]
    if not choices:
        return

    st.subheader("What if we had assumed something else?")
    st.caption(
        "Change any assumption and the analysis is re-run with it. This is the agent's own "
        "code, executed again with one value swapped, so what changes is attributable to the "
        "change."
    )

    columns = st.columns(min(len(choices), 4))
    assignment: dict[str, object] = {}
    for index, choice in enumerate(choices):
        options = [choice.taken, *[a for a in choice.alternatives if a != choice.taken]]
        with columns[index % len(columns)]:
            assignment[choice.name] = st.selectbox(
                _pretty(choice.name), options, key=f"whatif_{choice.name}"
            )

    changed = {k: v for k, v in assignment.items()
               if v != next(c.taken for c in choices if c.name == k)}
    if not st.button("Re-run with these assumptions", disabled=not changed):
        if not changed:
            st.caption("Change at least one assumption to re-run.")
        return

    from beacon.agent.replay import replay_once
    from beacon.agent.workspace import Workspace
    from beacon.sandbox import ExecutionSandbox

    workdir = Path(run.workspace.directory)
    if not workdir.exists():
        st.error(
            f"The run's working directory is gone (`{workdir}`), so its layers cannot be "
            "re-read and nothing can be re-run. This view needs the directory the run wrote."
        )
        return

    with st.spinner("Re-running the analysis..."):
        with ExecutionSandbox(timeout=300, workdir=workdir) as sandbox:
            result = replay_once(
                sandbox=sandbox,
                workspace=Workspace(workdir),
                code=run.analysis_code,
                assignment=assignment,
            )

    if not result.ok:
        st.error("The analysis did not run under those assumptions.")
        st.code(result.stderr[-1200:] or "no output")
        return

    baseline = set(run.analyst.ranking["unit"].astype(str).head(run.verified.k))
    now = set(result.top_k(run.verified.k))
    entering, leaving = sorted(now - baseline), sorted(baseline - now)

    a, b, c = st.columns(3)
    a.metric("places in the top set", len(now))
    b.metric("newly in", len(entering))
    c.metric("dropped out", len(leaving))
    st.caption(
        f"Changed: {', '.join(f'{_pretty(k)} to {v}' for k, v in changed.items())}. "
        f"{len(now & baseline)} of {len(baseline)} places are in the top set either way."
    )
    if entering or leaving:
        st.dataframe(
            pd.DataFrame(
                {
                    "newly in": pd.Series(entering, dtype=str),
                    "dropped out": pd.Series(leaving, dtype=str),
                }
            ),
            hide_index=True,
            use_container_width=True,
        )
    st.info(
        "This is exploratory. It has not replaced the recorded answer, and nothing here has "
        "been written to the run."
    )


def _pretty(name: str) -> str:
    """A variable name a planner did not choose, said the way they would say it."""
    return str(name).replace("_", " ")


def _live(run_dir: Path) -> bool:
    """Show a run that is still going, and keep the page following it.

    Returns True when a run is in progress, in which case nothing else should be drawn: a page
    that shows a half-finished run beside a finished run's outputs invites reading one as the
    other.
    """
    from beacon.agent.progress import read as read_progress

    steps = read_progress(run_dir)
    if not steps or (run_dir / "run.pkl").exists():
        return False

    st.subheader("Working on it")
    st.caption("Nothing here was scripted. This is the agent deciding what to do, as it does it.")

    for step in steps:
        if step.is_speech:
            # No avatar: Streamlit accepts an emoji, an image or a URL, and rejects anything else
            # outright rather than falling back, which took the whole page down.
            with st.chat_message("assistant"):
                st.markdown(step.detail)
            continue
        line = f"&nbsp;&nbsp;&nbsp;&nbsp;`{step.seconds:>5.1f}s` &nbsp; {step.headline}"
        if step.detail:
            line += f": *{step.detail}*"
        if not step.ok:
            line += " &nbsp; **that failed, reading the error and trying again**"
        st.markdown(line, unsafe_allow_html=True)

    spoken = sum(1 for s in steps if s.is_speech)
    st.caption(
        f"{len(steps) - spoken} actions so far. The page follows along on its own."
    )
    time.sleep(2)
    st.rerun()
    return True


def main() -> None:
    run_dir = _run_dir()

    if _live(run_dir):
        return

    pending = _pending(run_dir)
    if pending is not None:
        st.title("BEACON")
        st.caption(pending.manifest.prompt)
        _ask(pending, run_dir)
        return

    data = _load(str(run_dir))

    manifest = data.get("manifest", {})
    st.title("BEACON")
    st.caption(manifest.get("prompt", "no request recorded"))

    if "ranking" not in data:
        st.error(f"No run found in `{run_dir}`. Point at a directory a run wrote.")
        return

    ranking = data["ranking"]
    choices = manifest.get("choices", [])
    human = [c for c in choices if c.get("settled_by") == "human"]

    a, b, c, d = st.columns(4)
    a.metric("tracts ranked", f"{len(ranking):,}")
    b.metric("decisions recorded", len(choices))
    c.metric("settled by a person", len(human))
    d.metric("configurations tested", len(data.get("sweep", [])))

    left, right = st.columns([3, 2], gap="large")

    with left:
        st.subheader("Priority")
        top_k = st.slider(
            "How many places to highlight", 5, 50, 20, step=5,
            help="The highlighted places are the highest-priority under the answer that was chosen.",
        )
        _map(data, top_k)
        st.caption(
            f"The {top_k} highest-priority places are drawn solid and outlined; everything else "
            "is faded so the selection is visible. Shading within the selection runs palest to "
            "darkest by score. "
            "Hover a place for its identifier and score."
        )

    with right:
        st.subheader("What this depends on")
        if choices:
            frame = pd.DataFrame(
                [
                    {
                        "decision": c.get("question") or _pretty(c["name"]),
                        "taken": str(c["taken"])[:36],
                        "settled by": c.get("settled_by", "?"),
                        "total effect": c.get("total_effect"),
                    }
                    for c in choices
                ]
            )
            st.dataframe(frame, hide_index=True, use_container_width=True)
        if human:
            st.success(
                f"A person settled: {', '.join(c['name'] for c in human)}. "
                "Everything else was left to the agent's own recommendation."
            )
        else:
            st.warning("No decision was settled by a person in this run.")

        st.subheader("Highest priority")
        st.dataframe(ranking.head(20), hide_index=True, use_container_width=True)

    st.divider()
    _what_if(run_dir)

    st.divider()
    tabs = st.tabs(["Transcript", "Provenance", "Every configuration"])
    with tabs[0]:
        st.markdown(data.get("transcript.md") or data.get("report.md") or "_none written_")
    with tabs[1]:
        for note in manifest.get("notes", []):
            st.text(note)
        st.json(
            {
                "run_id": manifest.get("run_id"),
                "status": manifest.get("status"),
                "sources": sorted({f["source"] for f in manifest.get("fetches", [])}),
                "fetches": len(manifest.get("fetches", [])),
            }
        )
    with tabs[2]:
        if "sweep" in data:
            st.dataframe(data["sweep"], hide_index=True, use_container_width=True)


main()
