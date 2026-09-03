"""Run the evaluation set, one measurement run per prompt.

The one thing this script exists to enforce is freshness. Fetches are cached between ordinary
runs because an annual-release dataset does not change between Tuesday and Wednesday; a
measurement run is different, because the write-up reports how often the live services fail,
and a run answered from disk did not measure that. So the cache is disabled here, per process,
and the setting is printed so a transcript shows it.

Each prompt becomes its own `beacon run` process with its own output directory. A prompt that
fails does not stop the evaluation set; it is reported at the end with the others.

    python scripts/run_evaluation_set.py --out ../runs/final            # everything, once
    python scripts/run_evaluation_set.py --out ../runs/final --repeat 5 --only rank-flood-tract
    python scripts/run_evaluation_set.py --out ../runs/final --ask   # a person answers

With `--ask`, each run relays its questions through `question.json` in its own directory and
waits for `answer.json` beside it; without it the agent's recommendation stands and is
recorded as a default.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PROMPTS = REPO / "examples" / "evaluation-set" / "prompts.jsonl"


def command_for(prompt: str, out_dir: Path, top_k: int, max_steps: int | None, *, ask: bool) -> list[str]:
    """The `beacon run` invocation for one prompt.

    With ``ask`` the run's questions are relayed through files in its own directory, so the
    person answering has the run's outputs beside the question; otherwise the agent's own
    recommendation stands and is recorded as a default.
    """
    command = [sys.executable, "-m", "beacon.cli", "run", prompt, "--out", str(out_dir), "--top-k", str(top_k)]
    command += ["--ask-dir", str(out_dir)] if ask else ["--defaults"]
    if max_steps:
        command += ["--max-steps", str(max_steps)]
    return command


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--out", type=Path, required=True, help="directory to hold one subdirectory per run")
    parser.add_argument("--only", action="append", metavar="ID", help="run only these prompt ids (repeatable)")
    parser.add_argument("--repeat", type=int, default=1, metavar="N", help="repetitions per prompt (default 1); repeats feed the coverage comparison")
    parser.add_argument("--top-k", type=int, default=20, dest="top_k")
    parser.add_argument("--resume", action="store_true", help="re-enter runs whose directory already exists instead of skipping them; a run that stopped mid-way continues from its own checkpoint, with its answers and staged data, and only pays for the steps it has not taken")
    parser.add_argument("--ask", action="store_true", help="relay each run's questions to a person through question.json in the run directory, instead of recording the agent's recommendation as a default")
    parser.add_argument("--max-steps", type=int, default=60, dest="max_steps", help="ceiling on agent loop iterations per run (default 60). A measurement run asks its open questions before any analysis and is refused code that does not read its own choices, so it needs more turns than the CLI default")
    args = parser.parse_args(argv)

    rows = [json.loads(line) for line in PROMPTS.read_text().splitlines() if line.strip()]
    if args.only:
        unknown = sorted(set(args.only) - {r["id"] for r in rows})
        if unknown:
            print(f"unknown prompt id(s): {', '.join(unknown)}")
            return 2
        rows = [r for r in rows if r["id"] in args.only]

    env = dict(os.environ)
    env["BEACON_CACHE_TTL"] = "0"  # fallback-only: never answer ahead of the network
    if os.environ.get("BEACON_CACHE_TTL") not in (None, "", "0"):
        print(f"note: BEACON_CACHE_TTL={os.environ['BEACON_CACHE_TTL']} overridden to 0 for measurement")
    if os.environ.get("BEACON_MAX_CONFIGURATIONS"):
        print(f"note: BEACON_MAX_CONFIGURATIONS={os.environ['BEACON_MAX_CONFIGURATIONS']} is set and will apply")

    def current_rev() -> str:
        # Read per run, not once: a source fixed while the set is running is a different
        # revision for the runs that start after it, and the record should say so.
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True
        ).stdout.strip() or "unknown"
    import sys as _sys
    _sys.path.insert(0, str(REPO / "src"))
    from beacon import config as _config

    args.out.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    for row in rows:
        for repeat in range(1, args.repeat + 1):
            name = row["id"] if args.repeat == 1 else f"{row['id']}-r{repeat}"
            out_dir = args.out / name
            if out_dir.exists() and not args.resume:
                print(f"skip {name}: {out_dir} already exists (pass --resume to continue it)")
                continue
            resumed = out_dir.exists()
            command = command_for(row["prompt"], out_dir, args.top_k, args.max_steps, ask=args.ask)
            print(f"\n=== {name} ===")
            started = time.time()
            result = subprocess.run(command, env=env, cwd=REPO)
            (args.out / f"{name}.runinfo.json").write_text(json.dumps({
                "id": row["id"], "repeat": repeat, "prompt": row["prompt"],
                "exit_code": result.returncode, "seconds": round(time.time() - started, 1),
                "cache_ttl": env["BEACON_CACHE_TTL"], "git_rev": current_rev(),
                "model": _config.model(),
                "answered_by": "person" if args.ask else "defaults",
                "resumed": resumed,
            }, indent=2))
            if result.returncode != 0:
                failures.append(name)

    print(f"\n{len(rows) * args.repeat} run(s) attempted; {len(failures)} failed"
          + (f": {', '.join(failures)}" if failures else ""))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
