"""Data releases: which release of a source was public at a run's as-of date.

A request can carry an as-of date (:mod:`beacon.sources.as_of`). Storms and fires are filtered by
the dates on their records. Three sources are not records but *releases*: FEMA's National Risk
Index, CDC/ATSDR's Social Vulnerability Index and the Census Bureau's 5-year American Community
Survey are each republished every year or two, and the live service always holds the newest. A
run asked about September 2024 must be given the release a person could have opened in September
2024, not the one published a year later. This module holds the table of releases and the rule
that picks one; ``fema_nri.py``, ``cdc_svi.py`` and ``census_acs.py`` act on it.

**One convention.** A release is available to a run when its rule date is strictly before the
as-of date, the same convention as the record filters (``docs/as_of.md``): a release made
available on the as-of day itself is not yet something the question could have been answered
from. Without an as-of date nothing here runs and every source serves its newest release, as it
always did.

**Two dates per release.** ``verified_available_by`` is the earliest date by which the release
was shown to be available (an archived agency page, a dated download), which is always known.
``published`` is the agency's own publication date, recorded where it is known and credible. The
rule uses the later of the two, so a release is never served to a date before it was verifiably
available, and never before its stated publication date either. Where an agency gave only a
month (the SVI 2022 release), the date held is the last day of that month. ``docs/vintages.md``
has the table with its citations.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Mapping

from beacon.errors import AcquisitionError


class VintageError(AcquisitionError):
    """The run's as-of date asks for a release this package cannot serve.

    Raised instead of returning a newer release: a release published after the as-of date is
    exactly the leak the as-of date exists to prevent.
    """


@dataclass(frozen=True)
class Release:
    """One published release of a source."""

    source: str
    #: The release's name in the form the source's own metadata uses.
    label: str
    #: The earliest date by which the release was shown to be available. Always known.
    verified_available_by: date
    #: The agency's own publication date, where it is known; ``None`` where it is not established.
    published: date | None
    #: False when an agency stated no day, so the dates held are the end of the stated month.
    day_known: bool
    citation: str
    #: Source-specific facts (a data version, a survey year, where it is served from).
    detail: Mapping[str, Any] = field(default_factory=dict)

    @property
    def public(self) -> date:
        """The date the rule uses: the later of the dates the release carries."""
        return max(d for d in (self.verified_available_by, self.published) if d is not None)


# -- FEMA National Risk Index -----------------------------------------------------------------

NRI = "fema_nri_tract"

#: Where v1.19.0 comes from: a local copy of FEMA's own download, because the live service holds
#: only the newest version. The path is read from this environment variable at fetch time.
NRI_ARCHIVE_ENV = "BEACON_NRI_ARCHIVE_V119"

_NRI_CITATION = (
    "FEMA, National Risk Index Data Version and Update Documentation (September 2025)"
)

NRI_V1_19 = Release(
    source=NRI,
    label="v1.19.0",
    verified_available_by=date(2023, 3, 23),
    published=date(2023, 3, 23),
    day_known=True,
    citation=_NRI_CITATION,
    detail={
        "version": "1.19.0",
        "version_date": "March 2023",
        "nri_ver": "March 2023",
        "served_from": "archive",
    },
)
#: v1.20.0 is held as verified available by 2025-12-20, FEMA's own announcement, and its first
#: publication date is not established. The version document says v1.20.0 was "publicly released
#: on June 25, 2025", but FEMA's National Risk Index page as captured by the Internet Archive on
#: 2025-11-20 does not mention v1.20, and on 2025-12-20 it reads "December 2025 v1.20 National Risk
#: Index Data Now Available"; the live layer's data were last edited 2025-12-16 and OpenFEMA's v1.20
#: tract zip is dated 2025-12-18. The document's date is contradicted, so it is not recorded as the
#: publication date, and the later announcement date is the one the rule uses.
_NRI_V1_20_CITATION = (
    "FEMA, National Risk Index web page "
    "(www.fema.gov/flood-maps/products-tools/national-risk-index) as captured by the Internet "
    "Archive: absent 2025-11-20, announced 2025-12-20 ('December 2025 "
    "v1.20 National Risk Index Data Now Available'); the version document's 'June 25, 2025' is "
    "contradicted by this and not used"
)

NRI_V1_20 = Release(
    source=NRI,
    label="v1.20.0",
    verified_available_by=date(2025, 12, 20),
    published=None,
    day_known=True,
    citation=_NRI_V1_20_CITATION,
    detail={
        "version": "1.20.0",
        "served_from": "live",
        "date_note": (
            "verified available by 2025-12-20 (FEMA's NRI page as archived: absent 2025-11-20, "
            "announced 2025-12-20); first publication date not established"
        ),
    },
)
#: What the live layer itself reported when this was written (2026-10-27): ``NRI_VER`` is
#: "December 2025" for every tract, and the layer was last edited on 2025-12-16, before the
#: 2025-12-20 public date above, so the live layer is the release as it was published. See
#: ``docs/vintages.md``.
NRI_LIVE_NRI_VER = "December 2025"
NRI_LIVE_REVISED = date(2025, 12, 16)

# -- CDC/ATSDR Social Vulnerability Index -----------------------------------------------------

SVI = "cdc_svi_tract"

_SVI_CITATION = "ATSDR, Social Vulnerability Index news page (SVI 2022 released May 2024)"

SVI_2020 = Release(
    source=SVI,
    label="SVI 2020",
    verified_available_by=date(2022, 12, 22),
    published=None,
    day_known=True,
    citation=(
        "CDC/ATSDR SVI 2020 documentation dated 2022-08-05 (the documentation's date, not the "
        "data's release) and a state-hosted copy of the SVI 2020 data published 2022-12-22; "
        "served from CDC's consolidated SVI layer (ReleaseYear 2020)"
    ),
    detail={
        "release_year": 2020,
        "served_from": "consolidated",
        "date_note": (
            "verified available by 2022-12-22 (a state-hosted copy published that day); "
            "first publication date not established"
        ),
    },
)
SVI_2022 = Release(
    source=SVI,
    label="SVI 2022",
    verified_available_by=date(2024, 5, 31),
    published=None,
    day_known=False,
    citation=_SVI_CITATION,
    detail={
        "release_year": 2022,
        "served_from": "live",
        "date_note": "released in May 2024, no day stated; held as the last day of the month",
    },
)

# -- Census Bureau ACS 5-year -----------------------------------------------------------------

ACS = "census_acs"

ACS_CITATION = (
    "Census Bureau, ACS 5-year data release pages for the 2021, 2022, 2023 and 2024 data "
    "(2017-2021 'Released December 8' 2022)"
)

ACS_RELEASES: tuple[Release, ...] = tuple(
    Release(
        source=ACS,
        label=f"ACS {year - 4}-{year} 5-year",
        verified_available_by=public,
        published=public,
        day_known=True,
        citation=ACS_CITATION,
        detail={"year": year, "first_year": year - 4},
    )
    for year, public in (
        (2021, date(2022, 12, 8)),
        (2022, date(2023, 12, 7)),
        (2023, date(2024, 12, 12)),
        (2024, date(2026, 1, 29)),
    )
)

#: Sources whose release depends on the as-of date, with their releases oldest first.
VERSIONED: dict[str, tuple[Release, ...]] = {
    NRI: (NRI_V1_19, NRI_V1_20),
    SVI: (SVI_2020, SVI_2022),
    ACS: ACS_RELEASES,
}


def _released_before(release: Release, as_of: date) -> bool:
    """Whether the release was public strictly before ``as_of``."""
    return release.public < as_of


def acs_latest_year(as_of: date) -> Release:
    """The newest ACS 5-year release public strictly before ``as_of``.

    Raises :class:`VintageError` when there is none: on or before 2022-12-08 this package holds no
    release date to serve from, and guessing one would risk serving a release the question
    could not have used.
    """
    allowed = [r for r in ACS_RELEASES if _released_before(r, as_of)]
    if not allowed:
        first = ACS_RELEASES[0]
        raise VintageError(
            f"census_acs: as_of {as_of.isoformat()} is not supported. The earliest ACS 5-year "
            f"release this package knows is {first.label} (year {first.detail['year']}), public "
            f"{first.public.isoformat()}; nothing is served for an as-of date on or before it."
        )
    return allowed[-1]


def acs_year_allowed(year: int, as_of: date) -> Release:
    """The release for ``year`` if it was public before ``as_of``, else a :class:`VintageError`.

    A year older than every release in the table is allowed: the 5-year survey publishes every
    December, so an earlier year was public before any of the dates held here.
    """
    latest = acs_latest_year(as_of)
    if year > latest.detail["year"]:
        raise VintageError(
            f"census_acs: year {year} was not public at as_of {as_of.isoformat()}. The latest "
            f"ACS 5-year release public before that date is year {latest.detail['year']} "
            f"({latest.detail['first_year']}-{latest.detail['year']}), released "
            f"{latest.public.isoformat()}. Request year {latest.detail['year']} or earlier."
        )
    for release in ACS_RELEASES:
        if release.detail["year"] == year:
            return release
    return latest


def release_for(source_name: str, as_of: date | None) -> dict[str, Any]:
    """The release of ``source_name`` that was public at ``as_of``, as plain data.

    Always returns a dict. ``versioned`` says whether the source has releases that depend on the
    date at all; ``release`` is its label, ``served_from`` is ``"live"``, ``"archive"`` or
    ``"consolidated"`` (see each source), and ``citation`` says where the date comes from. With
    ``as_of`` of ``None`` a versioned source reports its newest release, which is what it serves.
    A source with no releases reports ``versioned: False`` and is served as it always was.

    Raises :class:`VintageError` when ``as_of`` is earlier than anything this package can serve.
    """
    base: dict[str, Any] = {
        "source": source_name,
        "as_of": None if as_of is None else as_of.isoformat(),
    }
    releases = VERSIONED.get(source_name)
    if releases is None:
        return {
            **base,
            "versioned": False,
            "release": None,
            "served_from": "live",
            "note": "a current layer with no archive of past states; see docs/vintages.md",
        }

    if source_name == ACS:
        chosen = releases[-1] if as_of is None else acs_latest_year(as_of)
    elif as_of is None:
        chosen = releases[-1]
    elif source_name == NRI:
        # Nothing older than v1.19.0 is held, and it was not public before its own date.
        if not _released_before(NRI_V1_19, as_of):
            raise VintageError(
                f"{NRI}: as_of {as_of.isoformat()} is not supported. The oldest National Risk "
                f"Index version this package can serve is {NRI_V1_19.label} "
                f"({NRI_V1_19.detail['version_date']}), public {NRI_V1_19.public.isoformat()}; "
                "nothing is served for an as-of date on or before it."
            )
        chosen = NRI_V1_20 if _released_before(NRI_V1_20, as_of) else NRI_V1_19
    else:  # SVI: 2022 once its month is over, 2020 from the day after it was verified available.
        if not _released_before(SVI_2020, as_of):
            raise VintageError(
                f"{SVI}: as_of {as_of.isoformat()} is not supported. The oldest release this "
                f"package can serve is {SVI_2020.label}, verified available by "
                f"{SVI_2020.verified_available_by.isoformat()}; nothing is served for an as-of "
                "date on or before it."
            )
        chosen = SVI_2022 if _released_before(SVI_2022, as_of) else SVI_2020

    out = {
        **base,
        "versioned": True,
        "release": chosen.label,
        "public": chosen.public.isoformat(),
        "verified_available_by": chosen.verified_available_by.isoformat(),
        "published": None if chosen.published is None else chosen.published.isoformat(),
        "public_day_known": chosen.day_known,
        "citation": chosen.citation,
        "served_from": chosen.detail.get("served_from", "live"),
        **{k: v for k, v in chosen.detail.items() if k != "served_from"},
    }
    if source_name == NRI and chosen is NRI_V1_19:
        out["env_var"] = NRI_ARCHIVE_ENV
    return out


def uses_archive(source_name: str, as_of: date | None) -> bool:
    """Whether a fetch of this source in a run with this as-of date is served from a local archive.

    Decided by the date alone and never raises, so the caller can route to the archive path and
    let that path record a refusal (an as-of date earlier than the archive's version) on the
    manifest like any other failed fetch.
    """
    if as_of is None or source_name != NRI:
        return False
    return not _released_before(NRI_V1_20, as_of)


def svi_uses_2020(as_of: date | None) -> bool:
    """Whether a run with this as-of date is served SVI 2020 rather than SVI 2022.

    Decided by the date alone and never raises; a date too early for SVI 2020 is refused by
    :func:`release_for`, which the source calls inside its fetch so the refusal is recorded.
    """
    return as_of is not None and not _released_before(SVI_2022, as_of)


def record_failure(
    manifest: Any, source: str, url: str, exc: Exception, *, optional: bool = False
) -> None:
    """Put a refusal on the manifest as a failed fetch, so the record shows the source did not
    arrive. The caller re-raises."""
    from beacon.manifest import Fetch

    manifest.record_fetch(
        Fetch(
            source=source,
            url=url,
            ok=False,
            seconds=0.0,
            attempts=0,
            error=f"{type(exc).__name__}: {exc}",
            optional=optional,
        )
    )


def note_once(manifest: Any, message: str) -> None:
    """Add ``message`` to the manifest's notes unless this run already says exactly that.

    A paged fetch calls a source once per page; a vintage note that said the same thing on every
    page would bury the rest of the record.
    """
    if message not in manifest.notes:
        manifest.note(message)


def describe_nri_live_caveat(as_of: date) -> str | None:
    """A sentence for a run whose as-of date is not later than the live NRI layer's last edit.

    A run is served the live layer from the day after v1.20.0 was verified available
    (2025-12-20), which is after the layer's last edit (2025-12-16), so this returns ``None`` for
    every date the live layer is served. It stays as a guard: if the verified date were ever moved
    earlier than the layer's last edit, a run dated between them would be given a layer newer than
    its date, and this says so rather than staying silent.
    """
    if as_of > NRI_LIVE_REVISED:
        return None
    return (
        f"{NRI}: as_of {as_of.isoformat()} is on or after v1.20.0's verified-available date "
        f"({NRI_V1_20.public.isoformat()}), so the live layer is served, but that layer reports "
        f"NRI_VER {NRI_LIVE_NRI_VER!r} (revised {NRI_LIVE_REVISED.isoformat()}), which is later "
        "than the as-of date. No earlier copy of v1.20.0 is held."
    )


# -- what the agent is told about a source ----------------------------------------------------


def describe_for(source_name: str, as_of: date | None) -> dict[str, Any] | None:
    """What a source should tell the agent about itself in a run with this as-of date.

    ``describe_source`` and ``list_sources`` read a source's class: its one-line description, its
    docstring and its parameter table. Those describe the newest release (the NRI docstring
    names v1.20.0 and fields only it has), which is wrong for a run served an older one. This
    returns the replacement text, or ``None`` when the source is described by its class as
    usual: no as-of date, a source with no releases, or a date whose release is the newest.

    The keys: ``description`` (one line), ``handbook`` (the full text), ``release`` (the dict
    from :func:`release_for`) and, only when they differ from the class, ``parameters`` and
    ``county_filter_example``.
    """
    if as_of is None or source_name not in VERSIONED:
        return None
    try:
        release = release_for(source_name, as_of)
    except VintageError:
        return None  # the fetch will refuse this date; there is no release to describe
    if source_name == NRI:
        if release["served_from"] != "archive":
            return None
        from beacon.sources import nri_archive

        return {
            "description": nri_archive.DESCRIPTION,
            "handbook": nri_archive.handbook(),
            "release": release,
        }
    if source_name == SVI:
        if release["release_year"] != 2020:
            return None
        from beacon.sources import svi_vintage

        return {
            "description": svi_vintage.DESCRIPTION,
            "handbook": svi_vintage.handbook(),
            "release": release,
        }
    # ACS: the same source with its year default and ceiling moved by the date.
    from beacon.sources.census_acs import ALLOWED_DATASETS
    from beacon.sources.census_acs import AmericanCommunitySurvey as acs

    year = release["year"]
    headline = acs.description
    body = inspect.getdoc(acs) or ""
    handbook = (
        f"{headline}\n\n{body}\n\n"
        f"As-of mode (as_of {as_of.isoformat()}): only releases public before that date are "
        f"served. The latest is {release['release']} (year {year}), released {release['public']}"
        f" ({release['citation']}). `year` defaults to {year}; a later year is refused with an "
        "error naming this one. Only these dataset paths are accepted, exactly: "
        + ", ".join(ALLOWED_DATASETS)
        + "."
    )
    parameters = dict(acs.PARAMETERS)
    parameters["year"] = (
        f"Four-digit ACS 5-year release year (the last year of the five). Defaults to {year}, "
        f"the latest release public before as_of {as_of.isoformat()}; a later year is refused."
    )
    return {
        "description": headline,
        "handbook": handbook,
        "release": release,
        "parameters": parameters,
    }
