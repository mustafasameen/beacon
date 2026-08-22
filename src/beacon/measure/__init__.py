"""Post-hoc measurement of a run's own uncertainty.

:mod:`beacon.measure.sensitivity` defines the Jaccard-shift metric and the sensitivity
machinery that consumes a noise floor once one exists. This package supplies the one
concrete resampler that produces that floor for the CDC SVI vulnerability component, the
only input in the pipeline that ships a published margin of error for every estimate it
contributes. Without it, ``s07_measure.run`` has nothing to pass as ``resample`` and every
run reports a floor of zero with a note that none was measured.
"""

from beacon.measure.noise_floor import ValidityGateError, build_resampler, measure_floor

__all__ = ["ValidityGateError", "build_resampler", "measure_floor"]
