"""Post-hoc measurement of a run's own uncertainty.

:mod:`beacon.measure.sensitivity` defines the Jaccard-shift metric and the sensitivity
machinery that consumes a noise floor once one exists. :mod:`beacon.measure.noise_floor`
produces that floor for a run: its delivered analysis replayed on resampled copies of the CDC
SVI layer it staged, the only input that ships a published margin of error for every estimate
it contributes.
"""

from beacon.measure.noise_floor import (
    ValidityGateError,
    check_published_index,
    floor_from_replays,
    perturb_svi_layer,
)

__all__ = ["ValidityGateError", "check_published_index", "floor_from_replays", "perturb_svi_layer"]
