"""An independent check of a delivered run, by a model that never sees how the run was made.

The analyst's conversation, and any review of the run, are kept out by construction: the
verifier works on a copy built from an allow-list (:mod:`beacon.verify.run_copy`). Claims are
extracted from the report (:mod:`beacon.verify.claims`), settled by the deterministic audit
wherever it has rules (:mod:`beacon.verify.audit`), checked by a model with a small read-only
tool budget where it has none (:mod:`beacon.verify.checker`), and a contradiction counts only
once deterministic code has reproduced it (:mod:`beacon.verify.confirm`).
:func:`~beacon.verify.run.verify_run` does all of it, several times over.
"""

from beacon.verify.run import verify_run

__all__ = ["verify_run"]
