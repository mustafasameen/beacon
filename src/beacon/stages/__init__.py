"""The pipeline stages.

Eleven stages, one module each. The types passing between them are fixed in
:mod:`beacon.stages.contracts`; the bodies are not. Working against the contract rather than
against a neighbouring stage is what lets several people build different stages at once.

  1  INPUTS    the written request, carried forward unchanged
  2  FRAME     objectives, rules, and the competing definitions kept as a set
  3  ACQUIRE   live fetch of every required source, and discovery of the ones not named
  4  ALIGN     one CRS, one set of analysis units, with the reconciliation recorded
  5  STATE     the typed layer store the analysis reads from
  6  ANALYZE   one ranking per definition, and the core they agree on
  7  MEASURE   the noise floor, and how far each recorded choice moves the answer
  8  CRITIC    an independent check of the run against its own record
  8a REPAIR    bounded repair of what the critic found blocking
  9  GATE      settle, span or ask, decided per choice
  10 OUTPUTS   the priority set, under each definition and across all of them
  11 FEEDBACK  re-entry when an answer or a priority changes
"""

from beacon.stages import contracts

__all__ = ["contracts"]
