"""Notice when a run hits the same wall twice, and say so.

A tool that fails returns its error and the loop continues, which is right: a failed call is a
normal event and the model usually recovers from what the message says. What it does not do is
remember. The same call fails again, the same message comes back, and nothing in the exchange
tells the agent it has been here before -- so a run can spend a third of its budget rediscovering
one broken endpoint or one malformed argument.

The addition is small: when an error repeats, the repeat carries a line saying how many times it
has now happened and what has already been tried. That turns a loop into information the agent
can act on, which is the difference between retrying and changing approach.

**Matched on the shape of the failure, not its text.** Errors carry row counts, ids and timings
that differ every time while the failure is identical, so the comparison strips digits and
compares the tool name against the remaining skeleton. Two genuinely different failures from one
tool stay separate; the same failure with a different number in it does not.

**The note is appended, never substituted.** The original message is what the agent needs in
order to fix the problem; the count is context around it. Replacing the message with a summary
would take away the only thing that helps.
"""

from __future__ import annotations

import re
from collections import Counter

#: Anything numeric is stripped before comparison: "returned 466 rows" and "returned 12 rows"
#: are the same failure, and treating them as different is what lets a loop go unnoticed.
_VARIABLE = re.compile(r"\d+")

#: Below this a repeat is ordinary -- an agent retrying once after reading an error is the
#: behaviour we want, not a problem. The note starts when a third attempt is being made, which
#: is the point at which the same approach is plainly not working.
NOTICE_AFTER = 2

#: What an error looks like once the varying parts are gone, capped so one enormous traceback
#: cannot dominate the comparison.
_SHAPE_CHARS = 400


def shape_of(tool: str, message: str) -> str:
    """A stable key for "this failure, from this tool", ignoring the parts that vary."""
    skeleton = _VARIABLE.sub("#", str(message))[:_SHAPE_CHARS]
    return f"{tool}::{' '.join(skeleton.split())}"


class Recall:
    """Counts failure shapes across one run and annotates the ones that repeat."""

    def __init__(self, notice_after: int = NOTICE_AFTER) -> None:
        self.notice_after = notice_after
        self._seen: Counter[str] = Counter()
        #: Every distinct failure shape, in order, so a note can say what else was tried.
        self._order: list[str] = []

    def note(self, tool: str, message: str) -> str:
        """Record one failure and return the message the agent should see.

        Below the threshold that is the message unchanged. At or above it, the message with a
        line appended saying how often this has happened and what else this tool has failed on,
        so the agent can tell "retry" from "try something else".
        """
        key = shape_of(tool, message)
        if key not in self._seen:
            self._order.append(key)
        self._seen[key] += 1
        count = self._seen[key]

        if count < self.notice_after + 1:
            return message

        others = [
            k for k in self._order
            if k != key and k.startswith(f"{tool}::")
        ]
        note = (
            f"\n\n[This is attempt {count} at the same thing, and it has failed the same way "
            f"every time. Repeating it will not work. Either change the approach -- different "
            f"source, different arguments, a smaller request -- or, if there is no other route, "
            f"say so in your answer rather than spending more steps here."
        )
        if others:
            note += f" You have also hit {len(others)} other distinct failure(s) with {tool}."
        return message + note + "]"

    def to_dict(self) -> dict[str, object]:
        """The counts, for a snapshot a run is continued from."""
        return {"seen": dict(self._seen), "order": list(self._order)}

    def restore(self, data: dict[str, object]) -> None:
        self._seen = Counter({str(k): int(v) for k, v in dict(data.get("seen") or {}).items()})
        self._order = [str(k) for k in (data.get("order") or [])]

    @property
    def repeated(self) -> dict[str, int]:
        """Failure shapes seen more than once, for the run record."""
        return {key: count for key, count in self._seen.items() if count > 1}
