"""Saving the loop's state, and picking a dead run back up.

What a crash costs is not the data -- the layers are files and are still there -- it is the
conversation about them: every fetch the agent reasoned over, and every question a person already
answered. These check that the state written is usable, that an unusable one is refused rather
than half-applied, and that a checkpoint never costs the run it was meant to protect.
"""

from __future__ import annotations

import json
from pathlib import Path

from beacon.agent import checkpoint


def _messages():
    return [
        {"role": "user", "content": "rank the tracts"},
        {"role": "assistant", "content": [{"type": "text", "text": "fetching"}]},
        {"role": "user", "content": [{"type": "tool_result", "content": "ok"}]},
    ]


def test_state_saved_after_a_step_comes_back_intact(tmp_path):
    checkpoint.save(
        tmp_path, prompt="rank the tracts", model="m", messages=_messages(),
        steps=7, tool_calls=12,
    )
    resumed = checkpoint.load(tmp_path, prompt="rank the tracts", model="m")

    assert resumed is not None
    assert resumed.steps == 7
    assert resumed.tool_calls_before == 12
    assert resumed.messages[0]["content"] == "rank the tracts"


def test_a_checkpoint_from_a_different_question_is_refused(tmp_path):
    """Resuming one run into another reads as an agent that lost track of what it was doing."""
    checkpoint.save(tmp_path, prompt="rank the tracts", model="m", messages=_messages(),
                    steps=3, tool_calls=1)

    assert checkpoint.load(tmp_path, prompt="a different question", model="m") is None
    assert checkpoint.load(tmp_path, prompt="rank the tracts", model="another-model") is None


def test_an_incomplete_tail_is_dropped_rather_than_sent(tmp_path):
    """A history ending on a tool request has no results for it, and sending it back is a
    malformed request. The last complete exchange is the only safe resume point."""
    messages = _messages() + [
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "fetch"}]}
    ]
    checkpoint.save(tmp_path, prompt="p", model="m", messages=messages, steps=4, tool_calls=2)

    resumed = checkpoint.load(tmp_path, prompt="p", model="m")

    assert resumed is not None
    assert resumed.messages[-1]["role"] == "user"


def test_nothing_to_resume_returns_none_rather_than_raising(tmp_path):
    assert checkpoint.load(tmp_path, prompt="p", model="m") is None

    (tmp_path / checkpoint.FILENAME).write_text("{not json at all")
    assert checkpoint.load(tmp_path, prompt="p", model="m") is None

    checkpoint.save(tmp_path, prompt="p", model="m", messages=[], steps=1, tool_calls=0)
    assert checkpoint.load(tmp_path, prompt="p", model="m") is None


def test_a_save_that_cannot_be_written_does_not_end_the_run(tmp_path):
    """A full disk should cost the ability to resume, never the answer."""
    blocked = tmp_path / "a-file-not-a-directory"
    blocked.write_text("x")

    assert checkpoint.save(blocked, prompt="p", model="m", messages=_messages(),
                           steps=1, tool_calls=0) is None


def test_the_previous_checkpoint_survives_a_failed_write(tmp_path, monkeypatch):
    """Replaced atomically, so a process dying mid-write leaves the last good state readable.

    A checkpoint that can be found half-written is worse than none: it turns a resumable run
    into a confusing one, and the reader cannot tell which of two files is real.
    """
    checkpoint.save(tmp_path, prompt="p", model="m", messages=_messages(), steps=1, tool_calls=0)

    def fails(*args, **kwargs):
        raise OSError("no space left on device")

    monkeypatch.setattr(checkpoint.os, "replace", fails)
    assert checkpoint.save(tmp_path, prompt="p", model="m", messages=_messages(),
                           steps=2, tool_calls=0) is None

    still_there = checkpoint.load(tmp_path, prompt="p", model="m")
    assert still_there is not None and still_there.steps == 1
    assert not list(Path(tmp_path).glob("*.partial")), "no half-written file may be left behind"


def test_a_manifest_snapshot_travels_with_the_state(tmp_path):
    """The choices and the answers a person gave are the expensive part to reproduce."""
    from beacon.manifest import Manifest

    manifest = Manifest(run_id="r", prompt="p")
    manifest.note("fetched NRI")
    checkpoint.save(tmp_path, prompt="p", model="m", messages=_messages(), steps=1,
                    tool_calls=0, manifest=manifest)

    written = json.loads((tmp_path / checkpoint.FILENAME).read_text())
    assert "manifest" in written
    assert any("fetched NRI" in str(n) for n in written["manifest"]["notes"])


def test_clearing_is_safe_when_there_is_nothing_to_clear(tmp_path):
    checkpoint.clear(tmp_path)
    checkpoint.save(tmp_path, prompt="p", model="m", messages=_messages(), steps=1, tool_calls=0)
    checkpoint.clear(tmp_path)
    assert checkpoint.load(tmp_path, prompt="p", model="m") is None


def test_an_assistant_turn_survives_the_round_trip_as_structure(tmp_path):
    """The saved file has to hold content blocks the API will accept back. Written as repr
    strings it still looks like a complete checkpoint, and the resumed request is rejected for
    sending a string where a block belongs."""
    import json

    from beacon.agent import checkpoint

    class Block:
        """Stands in for an SDK content block: an object, not a dict."""

        def __init__(self, text):
            self._text = text

        def model_dump(self, **_):
            return {"type": "text", "text": self._text}

        def __str__(self):  # what default=str would have written instead
            return f"Block(text={self._text!r})"

    messages = [
        {"role": "user", "content": "rank them"},
        {"role": "assistant", "content": [Block("thinking about it")]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]},
    ]
    checkpoint.save(tmp_path, prompt="rank them", model="a-model", messages=messages,
                    steps=2, tool_calls=1, manifest=None)

    written = json.loads((tmp_path / "run-state.json").read_text())
    block = written["messages"][1]["content"][0]

    assert isinstance(block, dict), f"stored as {type(block).__name__}: {block!r}"
    assert block == {"type": "text", "text": "thinking about it"}

    resumed = checkpoint.load(tmp_path, prompt="rank them", model="a-model")
    assert resumed is not None
    assert resumed.messages[1]["content"][0]["type"] == "text"


def test_a_resumed_run_gets_its_answers_and_fetches_back(tmp_path):
    """The conversation carries what a person answered; the manifest is what grades it. A run
    continued after a stop must not read as one where nobody was asked and nothing arrived."""
    from beacon.manifest import Choice, ChoiceKind, Fetch, Manifest, Settlement

    before = Manifest(prompt="rank the tracts")
    before.fetches.append(Fetch(source="cdc_svi_tract", url="https://x", ok=True, seconds=2.5, n_records=1115))
    before.choices.append(Choice(
        stage="analyst", name="exposure_threshold", taken="top 10%", alternatives=["top 20%"],
        kind=ChoiceKind.VALUE, settled_by=Settlement.HUMAN, rationale="a person chose it",
    ))
    before.note("ask_person: exposure_threshold -> 'top 10%' (a person chose this)")
    checkpoint.save(
        tmp_path, prompt="rank the tracts", model="m", messages=_messages(),
        steps=9, tool_calls=14, manifest=before,
    )

    resumed = checkpoint.load(tmp_path, prompt="rank the tracts", model="m")
    after = Manifest(prompt="rank the tracts")
    added = checkpoint.restore_manifest(after, resumed.manifest)

    assert added == 3
    assert after.fetches[0].source == "cdc_svi_tract" and after.fetches[0].n_records == 1115
    assert after.choices[0].settled_by is Settlement.HUMAN
    assert after.choices[0].kind is ChoiceKind.VALUE
    assert after.notes == before.notes
    assert checkpoint.restore_manifest(after, resumed.manifest) == 0  # twice adds nothing
