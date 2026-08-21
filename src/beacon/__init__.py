"""An agent that turns a natural-language disaster-risk request into a priority set.

The output is a priority set: which places or assets get acted on, together with a
statement of which parts of that set were decided by evidence and which by a choice
the agent made. A vulnerability index, where one is used, is a component inside the
pipeline and never the deliverable.
"""

__version__ = "0.1.0"

from beacon.errors import (
    AcquisitionError,
    CRSError,
    BeaconError,
    ManifestIncomplete,
)
from beacon.manifest import Choice, ChoiceKind, Fetch, Manifest

__all__ = [
    "AcquisitionError",
    "CRSError",
    "Choice",
    "ChoiceKind",
    "Fetch",
    "BeaconError",
    "Manifest",
    "ManifestIncomplete",
    "__version__",
]
