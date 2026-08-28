"""Liveness probing, in one place.

Both the ``beacon check`` subcommand and ``scripts/check_endpoints.py`` call this. They used to
carry separate implementations, and the duplicate one guessed a URL from attribute names that no
source has, so it reported every source dead while fetching itself worked.

A checker with its own request path tests something other than what runs. This module goes
through :meth:`Source.fetch`, so a probe exercises the real retry, the real body validation and
the real manifest recording: a passing probe means that exact path works.
"""

from __future__ import annotations

from dataclasses import dataclass

from beacon.manifest import Fetch, Manifest
from beacon.sources.registry import registered


@dataclass
class SourceInfo:
    """What a source declares about itself, for listing."""

    name: str
    description: str
    requires_key: bool
    optional: bool
    expects: str


def describe_sources() -> list[SourceInfo]:
    """Every registered source, sorted by name."""
    return sorted(
        (
            SourceInfo(
                name=cls.name,
                description=cls.description,
                requires_key=cls.requires_key,
                optional=cls.optional,
                expects=cls.expects,
            )
            for cls in registered().values()
        ),
        key=lambda info: info.name,
    )


def probe_all(manifest: Manifest, *, timeout: float = 20.0) -> list[Fetch]:
    """Probe every registered source using its own declared ``probe_params``.

    A source that cannot even be constructed, which is how a missing API key surfaces, is
    recorded as a failed fetch rather than raising. One unusable source must not prevent the
    rest of the check from running, since the usual reason to run this is to find out which
    ones are unusable.
    """
    for cls in sorted(registered().values(), key=lambda c: c.name):
        try:
            # Deliberately uncached. This command answers "is the service up", and a probe
            # served from disk answers a different question with the same green tick.
            source = cls()
        except Exception as exc:  # noqa: BLE001 - construction failure is a probe result
            manifest.record_fetch(
                Fetch(
                    source=cls.name,
                    url="",
                    ok=False,
                    seconds=0.0,
                    error=f"could not construct {cls.__name__}: {type(exc).__name__}: {exc}",
                    optional=cls.optional,
                )
            )
            continue
        source.timeout = timeout
        source.fetch(manifest, **cls.probe_params)
    return manifest.fetches
