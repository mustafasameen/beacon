"""Exceptions raised while presenting or recording an escalated choice."""

from __future__ import annotations


class HitlError(Exception):
    """Base class for errors this package raises deliberately."""


class HitlAnswerError(HitlError):
    """A supplied answer matched no option and was not a valid index into them.

    Raised only for a programmatically supplied answer. An interactive person typing an
    invalid entry is re-prompted instead; a caller passing bad data through ``answers``
    has made a programming error and should see it immediately.
    """
