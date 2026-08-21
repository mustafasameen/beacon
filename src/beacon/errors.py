"""Exception hierarchy.

The system fails closed. A stage that cannot establish what it needs raises rather
than substituting a default, because a silent default becomes an unattributable part
of the answer.
"""

from __future__ import annotations


class BeaconError(Exception):
    """Base class for every error this package raises deliberately."""


class AcquisitionError(BeaconError):
    """A source could not be fetched, or returned something other than what it promised.

    Raised in particular when a response carries a success status code but a body of the
    wrong type. Several public endpoints answer a malformed or unauthenticated request
    with HTTP 200 and an HTML error page; a checker that reads only the status code
    records those as successes.
    """


class CRSError(BeaconError):
    """A geometric operation was attempted in a coordinate reference system that cannot
    support it, or two layers were combined without a common CRS."""


class ManifestIncomplete(BeaconError):
    """A result was requested from a run whose provenance record has unresolved failures."""


class GateError(BeaconError):
    """The routing gate could not classify a decision."""
