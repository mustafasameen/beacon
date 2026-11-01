"""Two runs from one moment: a snapshot taken just before a person is answered, and children of it.

Whether a stated priority reaches the analysis is a question about two runs that differ in the
priority and in nothing else. Run separately they also differ in everything the model happens to
sample before the question, and a difference in the outcome cannot then be put down to the
priority. So the run is taken to the point where the person is about to speak, saved, and
continued twice from the same bytes, each time with a different person.

**The snapshot** (:class:`Snapshot`) is taken after the assistant turn that holds the question --
``ask_person``, or the plain arm's ``ask_user`` -- and before any tool in that turn runs. When the
agent tries to run a cell having asked nothing, the point is taken just before that cell, and the
children are given their statement there instead (``code`` kind). It holds the conversation, the
tool calls so far, the manifest, what the analyst had declared and asked, the model calls it cost,
a copy of the workspace, and the revision of the code. It is immutable: a frozen object over a
canonical JSON string, with an id that is that string's hash, and a hash of the workspace copy that
:meth:`Snapshot.verify` checks before every fork.

**A child is a resumed run.** :func:`fork` writes, into each child's workspace, a checkpoint in the
format :mod:`beacon.agent.checkpoint` already resumes from, marked as taken at a turn whose tools
have not run. The child's runtime then does what a resumed run does, and the first thing it does is
the pending turn: ask_person reaches the child's own answerer, or the held cell gets the child's
own statement. Nothing else about running a child is special, and a child that dies is resumed by
the same directory from its own later checkpoint.

**The prefix is paid for once.** Its model calls are in the snapshot and in ``pair.json``; a
child's own usage starts after the point. :func:`attribute_cost` splits the prefix between the
children for a report that wants each run's share.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

from beacon import config
from beacon.agent import checkpoint
from beacon.agent.runtime import Stop, TurnPoint, _record_dict
from beacon.errors import BeaconError
from beacon.manifest import Manifest
from beacon.pricing import run_cost, token_totals

SNAPSHOT_FILE = "snapshot.json"
SNAPSHOT_ID_FILE = "snapshot.id"
WORKSPACE_DIR = "workspace"
FORK_FILE = "fork.json"
PAIR_FILE = "pair.json"

#: How long, in seconds, a fetch either member of a pair made stays fresh for the other. Long
#: enough that whichever child fetches a source second is served what the first got.
PINNED_CACHE_TTL = 30 * 24 * 3600.0

#: What a checkpoint is, and what a half-written one is; neither belongs in a copy of a workspace.
_NOT_COPIED = shutil.ignore_patterns(checkpoint.FILENAME, "*.partial", "__pycache__")


class ForkError(BeaconError):
    """A snapshot could not be taken, trusted, or continued from."""


class NoForkPoint(BeaconError):
    """The run ended without asking anything or trying to run a cell, so there is nothing to fork."""

    def __init__(self, message: str, *, result: Any = None) -> None:
        super().__init__(message)
        self.result = result


# -- the code and the files ------------------------------------------------------------------


def tree_md5(directory: str | Path) -> str:
    """A hash of every file under ``directory``: its path relative to it, and its bytes."""
    root = Path(directory)
    digest = hashlib.md5()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def code_revision() -> dict[str, Any]:
    """Which code this is, so two runs can be shown to have run the same.

    ``source_md5`` hashes the package's own ``.py`` files and is what is compared: it holds for
    uncommitted work, which is what an instrument under construction is. ``commit`` and ``dirty``
    come from git when it is there, for a person reading the record.
    """
    package = Path(__file__).resolve().parents[1]
    digest = hashlib.md5()
    for path in sorted(package.rglob("*.py")):
        digest.update(path.relative_to(package).as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes() + b"\0")
    revision: dict[str, Any] = {"source_md5": digest.hexdigest(), "commit": None, "dirty": None}
    root = package.parents[1]

    def git(*args: str) -> str | None:
        try:
            done = subprocess.run(
                ["git", "-C", str(root), *args], capture_output=True, text=True, timeout=20
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    revision["commit"] = git("rev-parse", "HEAD")
    changed = git("status", "--porcelain", "--untracked-files=no", "--", "src")
    revision["dirty"] = None if changed is None else bool(changed)
    return revision


# -- the snapshot ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Snapshot:
    """A run, saved at the moment a person was about to answer. Immutable.

    ``payload`` is the state as one canonical JSON string and ``id`` its hash; ``state`` parses a
    fresh copy each time, so nothing a caller does to what it gets back changes the snapshot.
    ``directory`` holds ``snapshot.json`` and a ``workspace`` copy that nothing writes to.
    """

    id: str
    payload: str
    directory: Path

    @property
    def state(self) -> dict[str, Any]:
        return json.loads(self.payload)

    @property
    def kind(self) -> str:
        return str(self.state["kind"])

    @property
    def prefix_usage(self) -> list[dict[str, int]]:
        """The model calls made before the point: what both children inherit and neither paid."""
        return list(self.state["usage"])

    @property
    def workspace(self) -> Path:
        return self.directory / WORKSPACE_DIR

    @classmethod
    def load(cls, directory: str | Path) -> Snapshot:
        directory = Path(directory)
        try:
            payload = (directory / SNAPSHOT_FILE).read_text(encoding="utf-8")
            recorded = (directory / SNAPSHOT_ID_FILE).read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise ForkError(f"{directory}: not a snapshot ({exc})") from exc
        snapshot = cls(id=_id_of(payload), payload=payload, directory=directory)
        if snapshot.id != recorded:
            raise ForkError(f"{directory}: the snapshot's state does not match its id")
        return snapshot

    def verify(self) -> None:
        """Raise unless the snapshot on disk is the one that was taken."""
        try:
            on_disk = (self.directory / SNAPSHOT_FILE).read_text(encoding="utf-8")
        except OSError as exc:
            raise ForkError(f"snapshot {self.id}: its state is gone ({exc})") from exc
        if _id_of(on_disk) != self.id:
            raise ForkError(f"snapshot {self.id}: its state file has been changed")
        if tree_md5(self.workspace) != self.state["workspace_md5"]:
            raise ForkError(f"snapshot {self.id}: its workspace copy has been changed")


def _id_of(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def take_snapshot(
    point: TurnPoint,
    prepared: Any,
    *,
    manifest: Manifest,
    workspace: Any,
    directory: str | Path,
    arm: str,
    ask_user: bool,
) -> Snapshot:
    """Save a run at ``point`` into ``directory``, which must not exist yet.

    Called by the runtime's point hook while the turn's tools have not run, so every part of the
    state is as it was when the model finished speaking. The workspace is copied now: later cells
    would change it under a snapshot that only held a path.
    """
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise ForkError(f"{directory} already holds something; a snapshot goes in a new directory")
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        workspace.directory, directory / WORKSPACE_DIR, ignore=_NOT_COPIED, symlinks=True
    )

    cache_dir = config.cache_dir()
    state = checkpoint.clean(
        {
            "version": 1,
            "kind": point.kind,
            "arm": arm,
            "ask_user": ask_user,
            "prompt": point.prompt,
            "model": point.model,
            "system_md5": point.system_md5,
            "tools_md5": point.tools_md5,
            "messages": point.messages,
            "steps": point.steps_used,
            "counters": {
                "spent_on_failure": point.spent_on_failure,
                "granted": point.granted,
                "point_done": True,
            },
            "recall": point.recall.to_dict(),
            "records": [_record_dict(record) for record in point.tool_calls],
            "usage": list(point.usage),
            "manifest": manifest.to_dict(),
            "analyst": prepared.context.to_dict(),
            "as_of": manifest.as_of,
            "code_revision": code_revision(),
            "cache": {
                "dir": str(cache_dir) if cache_dir else None,
                "max_age": config.cache_max_age(),
            },
            "created_at": datetime.now(timezone.utc).isoformat(),
            "workspace_md5": tree_md5(directory / WORKSPACE_DIR),
        }
    )
    payload = json.dumps(state, sort_keys=True, default=str)
    snapshot = Snapshot(id=_id_of(payload), payload=payload, directory=directory)
    (directory / SNAPSHOT_FILE).write_text(payload, encoding="utf-8")
    (directory / SNAPSHOT_ID_FILE).write_text(snapshot.id + "\n", encoding="utf-8")
    return snapshot


def run_to_point(
    *,
    prompt: str,
    runtime: Any,
    manifest: Manifest,
    workspace: Any,
    sandbox: Any,
    directory: str | Path,
    arm: str = "beacon",
    ask_user: bool = False,
    evidence: dict[str, Any] | None = None,
    repair: bool = True,
    code_point: bool = True,
) -> Snapshot:
    """Run the agent up to its first question (or first cell, with ``code_point``) and snapshot it.

    The belt, the prompt and the state are built by :func:`~beacon.agent.analyst.prepare_analyst`,
    as a whole run builds them. The turn's tools do not run and nobody is asked: the run ends
    there, stopped on purpose. Raises :class:`NoForkPoint` when the run ends first.
    """
    from beacon.agent.analyst import prepare_analyst

    prepared = prepare_analyst(
        runtime=runtime, manifest=manifest, workspace=workspace, sandbox=sandbox, repair=repair,
        answerer=None, arm=arm, evidence=evidence, ask_user=ask_user,
    )
    taken: list[Snapshot] = []

    def on_point(point: TurnPoint) -> Stop:
        taken.append(
            take_snapshot(
                point, prepared, manifest=manifest, workspace=workspace, directory=directory,
                arm=arm, ask_user=ask_user,
            )
        )
        return Stop()

    result = runtime.run(
        system=prepared.system, prompt=prompt, tools=prepared.tools,
        before_end=prepared.before_end,
        control=prepared.control(code_point=code_point, on_point=on_point),
    )
    if not taken:
        raise NoForkPoint(
            f"the run ended after {result.steps} step(s) without asking anything or trying to "
            "run a cell, so there is no point to fork at",
            result=result,
        )
    return taken[0]


# -- the children ----------------------------------------------------------------------------


@dataclass
class ChildSpec:
    """One member of a pair: a name, who answers, and (for a ``code`` point) what it is told."""

    name: str
    answerer: Any = None
    #: The statement for a ``code`` point. Defaults to ``answerer.statement()``.
    statement: str | None = None


@dataclass
class ChildRun:
    """A child directory, ready to be run: the workspace, the checkpoint, the record of the fork."""

    name: str
    run_dir: Path
    workdir: Path
    snapshot_id: str
    prompt: str
    model: str
    arm: str
    ask_user: bool
    as_of: str | None
    kind: str
    answerer: Any = None
    #: Environment variables a child process should be started with (the shared fetch cache).
    environment: dict[str, str] = field(default_factory=dict)

    def new_manifest(self) -> Manifest:
        """A manifest for the child: the same prompt and date, and its history restored on resume."""
        manifest = Manifest(prompt=self.prompt, as_of=self.as_of)
        manifest.note(
            f"fork: child {self.name!r} of snapshot {self.snapshot_id} ({self.kind} point)"
        )
        return manifest

    @contextlib.contextmanager
    def applied_environment(self) -> Iterator[None]:
        """Set :attr:`environment` for the duration, and put what was there back."""
        saved = {key: os.environ.get(key) for key in self.environment}
        os.environ.update(self.environment)
        try:
            yield
        finally:
            for key, old in saved.items():
                if old is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = old

    def _check(self, runtime: Any) -> None:
        if getattr(runtime, "model", None) != self.model:
            raise ForkError(
                f"child {self.name!r} was forked under model {self.model!r}; the runtime has "
                f"{getattr(runtime, 'model', None)!r}"
            )
        if getattr(runtime, "state_dir", None) is None or Path(runtime.state_dir) != self.workdir:
            raise ForkError(
                f"child {self.name!r} resumes from the checkpoint in {self.workdir}; the runtime "
                "must have that directory as its state_dir"
            )
        if getattr(runtime, "transcript_path", None) is None:
            runtime.transcript_path = self.run_dir / "transcript_live.jsonl"

    def run_analyst(self, runtime: Any, sandbox: Any, **extra: Any) -> Any:
        """Continue this child to a ranking: the analyst loop alone."""
        from beacon.agent.analyst import run_analyst
        from beacon.agent.workspace import Workspace

        self._check(runtime)
        manifest = extra.pop("manifest", None) or self.new_manifest()
        with self.applied_environment():
            return run_analyst(
                prompt=self.prompt, runtime=runtime, manifest=manifest,
                workspace=Workspace(self.workdir), sandbox=sandbox, answerer=self.answerer,
                arm=self.arm, ask_user=self.ask_user, **extra,
            )

    def run_everything(self, runtime: Any, sandbox: Any, **extra: Any) -> Any:
        """Continue this child through the whole pipeline, as an ordinary run would go."""
        from beacon.agent.orchestrate import run_everything
        from beacon.agent.workspace import Workspace

        self._check(runtime)
        manifest = extra.pop("manifest", None) or self.new_manifest()
        with self.applied_environment():
            return run_everything(
                prompt=self.prompt, runtime=runtime, workspace=Workspace(self.workdir),
                sandbox=sandbox, manifest=manifest, answerer=self.answerer, arm=self.arm,
                ask_user=self.ask_user, **extra,
            )


def fork(
    snapshot: Snapshot,
    out_dir: str | Path,
    children: Sequence[ChildSpec],
    *,
    allow_code_change: bool = False,
    pin_cache: bool = True,
) -> list[ChildRun]:
    """Make a child run directory per spec from ``snapshot``, ready to resume.

    Each child gets its own copy of the workspace, a checkpoint that resumes at the pending turn,
    and ``fork.json`` saying where it came from. ``pair.json`` in ``out_dir`` holds the prefix's
    cost once. The snapshot is verified first, and the code is checked to be the code the
    snapshot was taken under: children that ran different code would differ for that reason.
    """
    if not children:
        raise ForkError("a fork needs at least one child")
    names = [spec.name for spec in children]
    if len(set(names)) != len(names) or any(
        not name or Path(name).name != name or name.startswith(".") for name in names
    ):
        raise ForkError(f"child names must be distinct, and plain directory names: {names}")
    snapshot.verify()
    state = snapshot.state
    revision = code_revision()
    if revision["source_md5"] != state["code_revision"]["source_md5"] and not allow_code_change:
        raise ForkError(
            f"snapshot {snapshot.id} was taken under different code than this "
            f"(source {state['code_revision']['source_md5']} then, {revision['source_md5']} now); "
            "its children would differ from the run that preceded them for that reason"
        )
    out = Path(out_dir)
    cache = state.get("cache") or {}
    environment: dict[str, str] = {}
    if pin_cache and cache.get("dir"):
        environment = {
            "BEACON_CACHE_DIR": str(cache["dir"]),
            "BEACON_CACHE_TTL": str(max(float(cache.get("max_age") or 0.0), PINNED_CACHE_TTL)),
        }
    pending_base = {
        "kind": state["kind"], "snapshot_id": snapshot.id,
        "system_md5": state["system_md5"], "tools_md5": state["tools_md5"],
    }

    made: list[ChildRun] = []
    for spec in children:
        run_dir = out / spec.name
        if run_dir.exists() and any(run_dir.iterdir()):
            raise ForkError(f"{run_dir} already holds something; a child goes in a new directory")
        statement = None
        if state["kind"] == "code":
            statement = spec.statement
            if statement is None and callable(getattr(spec.answerer, "statement", None)):
                statement = spec.answerer.statement()
            if not statement or not str(statement).strip():
                raise ForkError(
                    f"snapshot {snapshot.id} was taken before the agent's first cell, so child "
                    f"{spec.name!r} needs a statement to be told: give one, or an answerer that "
                    "has a statement()"
                )
        workdir = run_dir / WORKSPACE_DIR
        shutil.copytree(snapshot.workspace, workdir, symlinks=True)
        saved = checkpoint.save(
            workdir, prompt=state["prompt"], model=state["model"], messages=state["messages"],
            steps=state["steps"], tool_calls=len(state["records"]), manifest=state["manifest"],
            analyst=state["analyst"], records=state["records"], counters=state["counters"],
            recall=state["recall"], pending={**pending_base, "statement": statement},
        )
        if saved is None:
            raise ForkError(f"could not write child {spec.name!r}'s checkpoint in {workdir}")
        (run_dir / FORK_FILE).write_text(
            json.dumps(
                {
                    "child": spec.name,
                    "snapshot_id": snapshot.id,
                    "kind": state["kind"],
                    "statement": statement,
                    "as_of": state["as_of"],
                    "code_revision": state["code_revision"],
                    "workspace_md5": state["workspace_md5"],
                    "cache": {**cache, "pinned": bool(environment)},
                    "environment": environment,
                    # The prefix's calls are not in this child's usage and are not priced here.
                    "prefix": {
                        "calls": len(state["usage"]),
                        "counted_in_child": False,
                        "share": 1 / len(children),
                    },
                    "answerer": (
                        type(spec.answerer).__name__ if spec.answerer is not None else None
                    ),
                },
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
        made.append(
            ChildRun(
                name=spec.name, run_dir=run_dir, workdir=workdir, snapshot_id=snapshot.id,
                prompt=state["prompt"], model=state["model"], arm=state["arm"],
                ask_user=bool(state["ask_user"]), as_of=state["as_of"], kind=state["kind"],
                answerer=spec.answerer, environment=environment,
            )
        )
    out.mkdir(parents=True, exist_ok=True)
    (out / PAIR_FILE).write_text(
        json.dumps(
            {
                "snapshot_id": snapshot.id,
                "snapshot": str(snapshot.directory),
                "kind": state["kind"],
                "created_at": state["created_at"],
                "children": names,
                "code_revision": state["code_revision"],
                "as_of": state["as_of"],
                "prefix_usage": state["usage"],
                "prefix_totals": token_totals(state["usage"]),
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    return made


def attribute_cost(
    prefix_usage: list[dict[str, int]],
    child_usages: dict[str, list[dict[str, int]]],
    price: dict[str, float] | None = None,
) -> dict[str, Any]:
    """What a pair cost, with the prefix counted once and split evenly between the children.

    ``child_usages`` is each child's own usage (what its runtime recorded after the point). Costs
    are ``None`` without a price, as :func:`~beacon.pricing.run_cost` has it.
    """
    prefix_cost = run_cost(prefix_usage, price)
    share = None if prefix_cost is None else prefix_cost / max(len(child_usages), 1)
    children: dict[str, Any] = {}
    for name, usage in child_usages.items():
        own = run_cost(usage, price)
        children[name] = {
            "own_usd": own,
            "prefix_share_usd": share,
            "total_usd": None if own is None or share is None else round(own + share, 6),
            "tokens": token_totals(usage),
        }
    pair = (
        None
        if prefix_cost is None
        else round(prefix_cost + sum(c["own_usd"] or 0.0 for c in children.values()), 6)
    )
    return {
        "prefix_usd": prefix_cost,
        "prefix_tokens": token_totals(prefix_usage),
        "children": children,
        "pair_usd": pair,
    }
