"""A contradiction is a finding only once deterministic code has reproduced it from the data.

The checker's ``contradicted`` verdict names the probe it relied on. Here that probe is run
again, by this code and not by a model, on a fresh copy of the run built from the allow-list, in
the confined sandbox. The verdict is confirmed only when every one of these holds:

* the claim states a number, so there is something to compute;
* the probe prints ``COMPUTED: <json>``, the value it computed, and that value does not agree with
  the stated one at the precision the report wrote it to, by the audit's own comparison;
* the probe computes a different value from a copy whose numbers are perturbed, so its value
  comes from the data rather than from text the probe wrote itself;
* every quote is at least as long as the stated value it is quoted against, and is found again,
  in the probe's new output or on the file line it cites.

Anything less, and the verdict is kept as a candidate: a contradiction only the model supports,
for a person to look at, never a finding. An audit finding needs none of this: the audit is
deterministic code already.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from beacon.check.claims_audit import _compare, written_forms
from beacon.verify.checker import PROBE_TIMEOUT, Check, run_probe
from beacon.verify.claims import Claim
from beacon.verify.run_copy import copy_run

#: The line a probe prints its computed value on.
COMPUTED = re.compile(r"^COMPUTED:\s*(.+?)\s*$", re.MULTILINE)


@dataclass
class Confirmation:
    confirmed: bool
    reason: str
    #: The value the probe computed on a fresh copy, and on a perturbed one.
    computed: float | None = None
    perturbed: float | None = None
    stdout: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def computed_value(stdout: str) -> float | None:
    """The number on the last ``COMPUTED:`` line, as JSON: a bare number or ``{"value": n}``."""
    found = COMPUTED.findall(stdout or "")
    if not found:
        return None
    try:
        value = json.loads(found[-1])
    except ValueError:
        return None
    if isinstance(value, dict):
        value = value.get("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(float(value)) else None


def confirm(
    check: Check,
    claim: Claim,
    run_dir: Path,
    *,
    probes_allowed: bool = True,
    timeout: float = PROBE_TIMEOUT,
    seed: int = 0,
) -> Confirmation:
    if check.verdict != "contradicted":
        return Confirmation(False, "only a contradiction needs confirming")
    if not probes_allowed:
        return Confirmation(False, "probes are not run on this platform, so nothing reproduces it")
    if not check.probe_code:
        return Confirmation(False, "the verdict names no probe, so there is nothing to re-run")
    if claim.stated_value is None:
        return Confirmation(False, "the claim states no number, so no value can contradict it")
    written = _written(claim)
    quotes = [e for e in check.evidence if str(e.get("quote") or "").strip()]
    if not quotes:
        return Confirmation(False, "the verdict quotes no evidence")
    short = [e["quote"] for e in quotes if len(str(e["quote"]).strip()) < len(written)]
    if short:
        return Confirmation(
            False, f"{short[0]!r} is shorter than the value {written} it is quoted against"
        )

    with tempfile.TemporaryDirectory(prefix="beacon-confirm-") as scratch:
        fresh = copy_run(Path(run_dir), Path(scratch) / "run")
        first = run_probe(check.probe_code, fresh, timeout=timeout)
        stdout = first["stdout"]
        value = computed_value(stdout) if first["ok"] else None
        if value is None:
            return Confirmation(
                False, "the probe printed no COMPUTED value on a fresh copy", stdout=stdout[-2000:]
            )
        verdict, _reason, _evidence = _compare(claim.linked(), value, "the probe", {})
        if verdict == "consistent":
            return Confirmation(
                False,
                f"the probe computed {value:g}, which agrees with the stated {written} at the "
                "report's precision",
                computed=value,
                stdout=stdout[-2000:],
            )
        for item in quotes:
            quote = _squash(item["quote"])
            if quote in _squash(stdout):
                continue
            if not _on_line(fresh, item.get("file"), item.get("line"), quote):
                return Confirmation(
                    False,
                    f"{item['quote']!r} was not reproduced on a fresh copy",
                    computed=value,
                    stdout=stdout[-2000:],
                )
        shaken = perturbed_copy(fresh, Path(scratch) / "perturbed", seed=seed)
        second = run_probe(check.probe_code, shaken, timeout=timeout)
        moved = computed_value(second["stdout"]) if second["ok"] else None
    if moved is not None and math.isclose(moved, value, rel_tol=1e-9, abs_tol=1e-12):
        return Confirmation(
            False,
            f"the probe computed {value:g} from perturbed data too, so its value does not depend "
            "on the data",
            computed=value,
            perturbed=moved,
            stdout=stdout[-2000:],
        )
    return Confirmation(
        True,
        f"the probe computed {value:g} from the data, which does not round to the stated "
        f"{written}",
        computed=value,
        perturbed=moved,
        stdout=stdout[-2000:],
    )


def perturbed_copy(source: Path, destination: Path, *, seed: int) -> Path:
    """A copy of ``source`` with every number in its tables and JSON files scaled at random.

    Each numeric cell of a CSV or parquet file, and each number in a JSON file, is multiplied by
    its own draw from Uniform(0.5, 1.5). A probe that computes its value from those files
    computes a different one; a probe that only prints what it was written to print does not.
    """
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    shutil.copytree(source, destination)
    rng = np.random.default_rng(seed)
    for path in sorted(destination.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix == ".csv":
            frame = pd.read_csv(path)
            for column in frame.columns:
                if pd.api.types.is_numeric_dtype(frame[column]) and not pd.api.types.is_bool_dtype(
                    frame[column]
                ):
                    frame[column] = frame[column] * rng.uniform(0.5, 1.5, size=len(frame))
            frame.to_csv(path, index=False)
        elif path.suffix == ".parquet":
            table = pq.read_table(path)
            for index, field in enumerate(table.schema):
                if pa.types.is_integer(field.type) or pa.types.is_floating(field.type):
                    values = table.column(index).to_numpy(zero_copy_only=False).astype(float)
                    scaled = pa.array(values * rng.uniform(0.5, 1.5, size=len(values)))
                    table = table.set_column(index, pa.field(field.name, pa.float64()), scaled)
            pq.write_table(table, path)
        elif path.suffix == ".json":
            try:
                data = json.loads(path.read_text())
            except ValueError:
                continue
            path.write_text(json.dumps(_scaled(data, rng)))
    return destination


def _scaled(value: Any, rng: Any) -> Any:
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return float(value) * float(rng.uniform(0.5, 1.5))
    if isinstance(value, list):
        return [_scaled(item, rng) for item in value]
    if isinstance(value, dict):
        return {key: _scaled(item, rng) for key, item in value.items()}
    return value


def _written(claim: Claim) -> str:
    """The stated value as the report wrote it."""
    stated = float(claim.stated_value or 0.0)
    for form in written_forms(claim.text):
        if math.isclose(form.value, stated, rel_tol=1e-9) or math.isclose(
            form.value * form.scale, stated, rel_tol=1e-9
        ):
            return form.token
    return f"{stated:g}"


def _on_line(root: Path, file: Any, line: Any, quote: str) -> bool:
    if not isinstance(file, str) or file == "probe" or not isinstance(line, int):
        return False
    path = (root / file).resolve()
    if root.resolve() not in path.parents or not path.is_file():
        return False
    lines = path.read_text(errors="replace").splitlines()
    return 1 <= line <= len(lines) and quote in _squash(lines[line - 1])


def _squash(text: Any) -> str:
    return " ".join(str(text).split())
