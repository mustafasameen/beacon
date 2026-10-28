"""FEMA National Risk Index v1.19.0 (March 2023), read from a local copy of FEMA's own download.

The live National Risk Index service holds only the newest version, which was published after
the date a run can be asked to answer as of. For an as-of date before v1.20.0's public date
(``beacon.sources.vintages``) ``fema_nri_tract`` is therefore served from
``NRI_Table_CensusTracts.zip``, FEMA's official tract table for version 1.19.0, and never calls
the live service. The path comes from the ``BEACON_NRI_ARCHIVE_V119`` environment variable;
without it, or without the file, the fetch fails with a clear error rather than falling back to
a newer version.

**What the archive is.** FEMA's download is a zip with the tract table
(``NRI_Table_CensusTracts.csv``, 85,154 tracts by 467 columns, no geometry), a data dictionary
and hazard table, and the version's metadata. It is stored, not compressed, so a tract's row
is read from its byte offset instead of the whole 625 MB table being parsed.

**Load once.** The first fetch of a process hashes the file (SHA-1) and indexes each row's byte
span and its four identifier columns; later fetches of the same file (same path, same SHA-1)
reuse that index. A fetch reads and parses only the rows it returns.

**Version check.** The table's ``NRI_VER`` column must say "March 2023" on every row and the
data dictionary must say version 1.19.0; any other file is refused, whatever its name.

**Same payload as the live source.** A GeoJSON FeatureCollection in EPSG:4326, one feature per
tract, properties typed from the data dictionary (integers, doubles, text; an empty cell is
``None``), paged by ``offset`` and ``page_size`` with ``has_more`` like the live layer. The one
column the live layer names differently is the row id, exposed as ``OBJECTID``. The table has no
geometry. When geometry is wanted (``return_geometry``, true by default as on the live layer) the
2020 Census tract polygons come from the Census Bureau's TIGERweb ``Census2020`` service, joined
on the tract GEOID: v1.19.0 is a 2020-tract release (85,154 tracts, 1,115 in Harris County, the
count the live layer and TIGERweb's 2020 vintage also give). ``return_geometry=False`` reads
the archive alone and makes no network call.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import os
import re
import struct
import threading
import time
import zipfile
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Callable, Iterable

from beacon.errors import AcquisitionError
from beacon.manifest import Fetch, Manifest
from beacon.sources import vintages
from beacon.sources.base import ArcGISFeatureSource, Payload

ENV_VAR = vintages.NRI_ARCHIVE_ENV
TABLE_MEMBER = "NRI_Table_CensusTracts.csv"
DICTIONARY_MEMBER = "NRIDataDictionary.csv"
#: What the table's ``NRI_VER`` column and the data dictionary's ``Version`` column must say.
TABLE_VERSION = "March 2023"
DICTIONARY_VERSION = "1.19.0"

#: The live layer's ``maxRecordCount``; an unpaged request over this many rows is refused there
#: (the service truncates it) and here, for the same reason.
MAX_RECORD_COUNT = 2000

#: The identifier columns a ``where`` clause may name. Everything else in a clause is refused.
KEY_FIELDS = ("STATEFIPS", "COUNTYFIPS", "STCOFIPS", "TRACTFIPS")

#: The 2020 Census tract polygons the archive path joins to the table.
TIGERWEB_2020 = (
    "https://tigerweb.geo.census.gov/arcgis/rest/services/Census2020/tigerWMS_Census2020/"
    "MapServer/6"
)
#: GEOIDs per geometry request: keeps the query string short.
GEOMETRY_CHUNK = 150

SUPPORTED_WHERE = (
    "STCOFIPS='12057' (also STATEFIPS='12', COUNTYFIPS='057', TRACTFIPS='12057000101'), "
    "joined by AND, e.g. STATEFIPS='12' AND COUNTYFIPS='057'; "
    "TRACTFIPS IN ('12057000101','12057000102'); TRACTFIPS LIKE '12057%' (a prefix and a "
    "trailing %); and 1=1"
)

DESCRIPTION = (
    "FEMA National Risk Index, expected annual loss from natural hazards, tract "
    "(data version 1.19.0, March 2023)."
)


# -- the field documentation, from FEMA's NRIDataDictionary.csv (version 1.19.0) -----------------
#: (field, alias, type) for each column that is not one of a hazard's repeated fields.
OTHER_FIELDS = (
    ("OBJECTID", "OBJECTID", "Integer"),
    ("NRI_ID", "National Risk Index ID", "String"),
    ("STATE", "State Name", "String"),
    ("STATEABBRV", "State Name Abbreviation", "String"),
    ("STATEFIPS", "State FIPS Code", "String"),
    ("COUNTY", "County Name", "String"),
    ("COUNTYTYPE", "County Type", "String"),
    ("COUNTYFIPS", "County FIPS Code", "String"),
    ("STCOFIPS", "State-County FIPS Code", "String"),
    ("TRACT", "Census Tract", "String"),
    ("TRACTFIPS", "Census Tract FIPS Code", "String"),
    ("POPULATION", "Population (2020)", "Integer"),
    ("BUILDVALUE", "Building Value ($)", "Double"),
    ("AGRIVALUE", "Agriculture Value ($)", "Double"),
    ("AREA", "Area (sq mi)", "Double"),
    ("RISK_VALUE", "National Risk Index - Value - Composite", "Double"),
    ("RISK_SCORE", "National Risk Index - Score - Composite", "Double"),
    ("RISK_RATNG", "National Risk Index - Rating - Composite", "String"),
    ("RISK_SPCTL", "National Risk Index - State Percentile - Composite", "Double"),
    ("EAL_SCORE", "Expected Annual Loss - Score - Composite", "Double"),
    ("EAL_RATNG", "Expected Annual Loss - Rating - Composite", "String"),
    ("EAL_SPCTL", "Expected Annual Loss - State Percentile - Composite", "Double"),
    ("EAL_VALT", "Expected Annual Loss - Total - Composite", "Double"),
    ("EAL_VALB", "Expected Annual Loss - Building Value - Composite", "Double"),
    ("EAL_VALP", "Expected Annual Loss - Population - Composite", "Double"),
    ("EAL_VALPE", "Expected Annual Loss - Population Equivalence - Composite", "Double"),
    ("EAL_VALA", "Expected Annual Loss - Agriculture Value - Composite", "Double"),
    ("ALR_VALB", "Expected Annual Loss Rate - Building - Composite", "Double"),
    ("ALR_VALP", "Expected Annual Loss Rate - Population - Composite", "Double"),
    ("ALR_VALA", "Expected Annual Loss Rate - Agriculture - Composite", "Double"),
    ("ALR_NPCTL", "Expected Annual Loss Rate - National Percentile - Composite", "Double"),
    (
        "ALR_VRA_NPCTL",
        "Social Vulnerability and Community Resilience Adjusted Expected Annual Loss Rate - "
        "National Percentile - Composite",
        "Double",
    ),
    ("SOVI_SCORE", "Social Vulnerability - Score", "Double"),
    ("SOVI_RATNG", "Social Vulnerability - Rating", "String"),
    ("SOVI_SPCTL", "Social Vulnerability - State Percentile", "Double"),
    ("RESL_SCORE", "Community Resilience - Score", "Double"),
    ("RESL_RATNG", "Community Resilience - Rating", "String"),
    ("RESL_SPCTL", "Community Resilience - State Percentile", "Double"),
    ("RESL_VALUE", "Community Resilience - Value", "Double"),
    ("CRF_VALUE", "Community Risk Factor - Value", "Double"),
    ("NRI_VER", "National Risk Index Version", "String"),
)
#: (suffix, metric, type): each hazard prefix is joined to these, as HRCN_EALT.
HAZARD_SUFFIXES = (
    ("EVNTS", "Number of Events", "Double"),
    ("AFREQ", "Annualized Frequency", "Double"),
    ("EXP_AREA", "Exposure - Impacted Area (sq mi)", "Double"),
    ("EXPB", "Exposure - Building Value", "Double"),
    ("EXPP", "Exposure - Population", "Double"),
    ("EXPPE", "Exposure - Population Equivalence", "Double"),
    ("EXPT", "Exposure - Total", "Double"),
    ("HLRB", "Historic Loss Ratio - Buildings", "Double"),
    ("HLRP", "Historic Loss Ratio - Population", "Double"),
    ("HLRR", "Historic Loss Ratio - Total Rating", "String"),
    ("EALB", "Expected Annual Loss - Building Value", "Double"),
    ("EALP", "Expected Annual Loss - Population", "Double"),
    ("EALPE", "Expected Annual Loss - Population Equivalence", "Double"),
    ("EALT", "Expected Annual Loss - Total", "Double"),
    ("EALS", "Expected Annual Loss Score", "Double"),
    ("EALR", "Expected Annual Loss Rating", "String"),
    ("ALRB", "Expected Annual Loss Rate - Building", "Double"),
    ("ALRP", "Expected Annual Loss Rate - Population", "Double"),
    ("ALR_NPCTL", "Expected Annual Loss Rate - National Percentile", "Double"),
    ("RISKV", "Hazard Type Risk Index Value", "Double"),
    ("RISKS", "Hazard Type Risk Index Score", "Double"),
    ("RISKR", "Hazard Type Risk Index Rating", "String"),
    ("EXPA", "Exposure - Agriculture Value", "Double"),
    ("HLRA", "Historic Loss Ratio - Agriculture", "Double"),
    ("EALA", "Expected Annual Loss - Agriculture Value", "Double"),
    ("ALRA", "Expected Annual Loss Rate - Agriculture", "Double"),
)
_NO_AGRICULTURE = ("EXPA", "HLRA", "EALA", "ALRA")
#: (prefix, hazard, suffixes this hazard does not have).
HAZARDS = (
    ("AVLN", "Avalanche", _NO_AGRICULTURE),
    ("CFLD", "Coastal Flooding", _NO_AGRICULTURE),
    ("CWAV", "Cold Wave", ()),
    (
        "DRGT",
        "Drought",
        ("EXPB", "EXPP", "EXPPE", "HLRB", "HLRP", "EALB", "EALP", "EALPE", "ALRB", "ALRP"),
    ),
    ("ERQK", "Earthquake", _NO_AGRICULTURE),
    ("HAIL", "Hail", ()),
    ("HWAV", "Heat Wave", ()),
    ("HRCN", "Hurricane", ()),
    ("ISTM", "Ice Storm", _NO_AGRICULTURE),
    ("LNDS", "Landslide", _NO_AGRICULTURE),
    ("LTNG", "Lightning", _NO_AGRICULTURE),
    ("RFLD", "Riverine Flooding", ()),
    ("SWND", "Strong Wind", ()),
    ("TRND", "Tornado", ()),
    ("TSUN", "Tsunami", _NO_AGRICULTURE),
    ("VLCN", "Volcanic Activity", _NO_AGRICULTURE),
    ("WFIR", "Wildfire", ()),
    ("WNTW", "Winter Weather", ()),
)


def documented_columns() -> list[str]:
    """Every column the documentation above names, in table order of the groups."""
    names = [name for name, _alias, _kind in OTHER_FIELDS]
    for prefix, _hazard, lacks in HAZARDS:
        names += [f"{prefix}_{s}" for s, _m, _k in HAZARD_SUFFIXES if s not in lacks]
    return names


def handbook() -> str:
    """The text ``describe_source`` shows for this source in a run served version 1.19.0."""
    other = "\n".join(f"  {name} - {alias} [{kind}]" for name, alias, kind in OTHER_FIELDS)
    suffixes = "\n".join(
        f"  <PREFIX>_{suffix} - <hazard> - {metric} [{kind}]"
        for suffix, metric, kind in HAZARD_SUFFIXES
    )
    prefixes = "\n".join(
        f"  {prefix} ({hazard})"
        + (f": no {', '.join(lacks)}" if lacks else "")
        for prefix, hazard, lacks in HAZARDS
    )
    return f"""{DESCRIPTION}

FEMA National Risk Index (NRI), tract level, data version 1.19.0, the March 2023 release (public
2023-03-23). This is the version that was public at this run's as-of date; later versions are
not available to it. Every row's NRI_VER is 'March 2023'. The table is read from FEMA's own
download of that version, not from a live service.

Expected Annual Loss (EAL) is the modelled dollar value of loss a tract is projected to sustain
per year from natural hazards, summed over eighteen hazard types. EAL_VALT is the composite total
across all hazards. It equals the sum of its four components, EAL_VALB (buildings), EAL_VALP
(population), EAL_VALPE (population equivalence) and EAL_VALA (agriculture), to within a few
dollars on every tract (largest difference checked: $1.32). Each hazard repeats the decomposition
under its own prefix, for example HRCN_EALT (hurricane, total) or WFIR_EALT (wildfire, total).
EAL_SCORE (0-100), EAL_RATNG (a rating such as 'Relatively High') and EAL_SPCTL (state
percentile) are derived from the dollar total and are not dollars: do not sum or average them as
dollars. Riverine flooding is RFLD in this version (RFLD_EALT and so on). The hazard prefixes are:
{prefixes}
Where a hazard is marked "no", those columns do not exist for it.

What EAL is not. RISK_VALUE and RISK_SCORE are the Risk Index, a different quantity that blends
Expected Annual Loss with Social Vulnerability and Community Resilience. On the same tract
(48201100001) RISK_VALUE is 7,881,264 and EAL_VALT is 6,155,636. Where loss and social
marginalization are weighed as two separate axes, use the EAL_* fields for loss and not
RISK_VALUE, which already has a marginalization term folded in.

Community Resilience is a separate recovery-capacity reading. RESL_SCORE (0-100; higher means
stronger baseline capacity) holds one value per county: every tract of a county carries its
county's value (checked on all 3,231 counties in this version). It can compare counties and
cannot rank tracts within one. RESL_VALUE, RESL_RATNG and RESL_SPCTL go with it. It is baseline
capacity, not an observed post-disaster outcome.

Identifiers. TRACTFIPS is the eleven-digit tract GEOID (state 2, county 3, tract 6 digits).
STCOFIPS is the five-digit state-plus-county code, STATEFIPS the two-digit state, COUNTYFIPS the
three-digit county. COUNTY holds a bare name ('Harris'). Tract geography is Census 2020:
POPULATION is 'Population (2020)', the table has 85,154 tracts, and Harris County, TX
(STCOFIPS='48201') has 1,115.

Filtering. Pass the county in 'where'. Supported forms: {SUPPORTED_WHERE}. Any other clause (a
condition on a score, an OR, a bounding box) is refused with this list. 'out_fields' (a
comma-separated list, or '*') and 'count_only' work as for any ArcGIS source, and so do 'offset'
and 'page_size': a response larger than {MAX_RECORD_COUNT} rows needs paging.

Geometry. The table itself has none. With return_geometry true (the default) each tract carries
its 2020 Census tract polygon, in EPSG:4326, from the Census Bureau's TIGERweb Census2020 service
joined on the tract GEOID; pass return_geometry=false to get the attributes alone.

What EAL does not say. It is a model, not an observed or insured loss. FEMA's metadata for this
version says the data are "meant for planning purposes only", built for broad nationwide
comparisons, and not a substitute for localized risk assessment. The dollar year of the building
values is not stated in the data dictionary. FEMA asks that any use cite the dataset name,
version and access date: National Risk Index, version 1.19.0 (March 2023).

Field documentation, from FEMA's NRIDataDictionary.csv for this version. Fields:
{other}
Fields repeated for each hazard prefix (a hazard has all of them except where noted above):
{suffixes}
"""


# -- the where clause ----------------------------------------------------------------------------

@dataclass(frozen=True)
class Condition:
    """One ``FIELD op value`` term of a where clause, on an identifier column."""

    field: str
    op: str
    values: tuple[str, ...]

    def matches(self, value: str) -> bool:
        if self.op == "eq":
            return value == self.values[0]
        if self.op == "in":
            return value in self.values
        return value.startswith(self.values[0])


def _split_on_and(clause: str) -> list[str]:
    """The terms of a clause joined by AND, outside quotes. OR is not understood."""
    terms: list[str] = []
    current: list[str] = []
    in_quote = False
    i = 0
    while i < len(clause):
        char = clause[i]
        if char == "'":
            in_quote = not in_quote
        if not in_quote and re.match(r"\s+AND\s+", clause[i:], flags=re.IGNORECASE):
            terms.append("".join(current))
            current = []
            i += re.match(r"\s+AND\s+", clause[i:], flags=re.IGNORECASE).end()
            continue
        current.append(char)
        i += 1
    terms.append("".join(current))
    return [t.strip() for t in terms]


def _unwrap(term: str) -> str:
    """Drop parentheses that wrap the whole term: ``(STCOFIPS='15003')``."""
    while term.startswith("(") and term.endswith(")"):
        depth = 0
        in_quote = False
        for index, char in enumerate(term):
            if char == "'":
                in_quote = not in_quote
            elif not in_quote and char == "(":
                depth += 1
            elif not in_quote and char == ")":
                depth -= 1
                if depth == 0 and index != len(term) - 1:
                    return term
        term = term[1:-1].strip()
    return term


_FIELD = r"(?P<field>" + "|".join(KEY_FIELDS) + r")"
_LITERAL = r"'(?P<v>[^']*)'"
_EQ = re.compile(rf"^{_FIELD}\s*=\s*{_LITERAL}$", re.IGNORECASE)
_LIKE = re.compile(rf"^{_FIELD}\s+LIKE\s+'(?P<v>[^'%_]*)%'$", re.IGNORECASE)
_IN = re.compile(rf"^{_FIELD}\s+IN\s*\((?P<list>[^)]*)\)$", re.IGNORECASE)
_LIST_ITEM = re.compile(r"^\s*'([^']*)'\s*$")
_ALL = re.compile(r"^1\s*=\s*1$")


def parse_where(where: str | None, *, source: str = "fema_nri_tract") -> list[Condition]:
    """The conditions of a where clause, or a clear error naming the forms that are supported."""
    text = "1=1" if where is None or not str(where).strip() else str(where).strip()
    conditions: list[Condition] = []
    for term in _split_on_and(text):
        term = _unwrap(term)
        if _ALL.match(term):
            continue
        match = _EQ.match(term)
        if match:
            conditions.append(Condition(match["field"].upper(), "eq", (match["v"],)))
            continue
        match = _LIKE.match(term)
        if match:
            conditions.append(Condition(match["field"].upper(), "prefix", (match["v"],)))
            continue
        match = _IN.match(term)
        if match:
            items = [_LIST_ITEM.match(part) for part in match["list"].split(",")]
            if match["list"].strip() and all(items):
                values = tuple(item.group(1) for item in items if item)
                conditions.append(Condition(match["field"].upper(), "in", values))
                continue
        raise AcquisitionError(
            f"{source}: this run is served the archived National Risk Index v1.19.0, which "
            f"supports only these where clauses: {SUPPORTED_WHERE}. Could not use "
            f"{term!r} in {text!r}. Select the county or tracts with one of those forms and "
            "filter the rest after fetching."
        )
    return conditions


# -- the archive ---------------------------------------------------------------------------------


@dataclass
class Archive:
    """An opened archive: its identity and an index of the tract table's rows."""

    path: Path
    sha1: str
    sha1_base32: str
    #: Output column names in table order (the row id is ``OBJECTID``).
    columns: list[str]
    #: ``int``, ``float`` or ``str`` for each column, from the data dictionary.
    kinds: list[str]
    #: Row ids ordered by TRACTFIPS: the order every query returns.
    order: list[int]
    keys: dict[str, list[str]]
    versions: Counter
    _spans: list[tuple[int, int]]
    _read: Callable[[int, int], bytes]
    _close: Callable[[], None]

    @property
    def n_rows(self) -> int:
        return len(self._spans)

    def select(self, conditions: Iterable[Condition]) -> list[int]:
        """The row ids matching every condition, in TRACTFIPS order."""
        ids = self.order
        for condition in conditions:
            column = self.keys[condition.field]
            ids = [i for i in ids if condition.matches(column[i])]
        return ids

    def fields(self, row_id: int) -> list[str]:
        """The raw text of every cell of one row."""
        start, end = self._spans[row_id]
        return next(csv.reader([self._read(start, end).decode("utf-8")]))

    def typed(self, fields: list[str], wanted: list[int]) -> dict[str, Any]:
        """The ``wanted`` column positions of a row, typed as the live layer would send them."""
        return {
            self.columns[p]: _typed(fields[p] if p < len(fields) else "", self.kinds[p])
            for p in wanted
        }

    def close(self) -> None:
        self._close()


def _typed(text: str, kind: str) -> Any:
    """A cell as the live layer would send it: a number, text, or ``None`` for an empty cell."""
    if text == "":
        return None
    if kind == "int":
        try:
            return int(text)
        except ValueError:
            try:
                return int(float(text))
            except ValueError:
                return text
    if kind == "float":
        try:
            return float(text)
        except ValueError:
            return text
    return text


_LOCK = threading.RLock()
_DIGESTS: dict[tuple[str, int, int], tuple[str, str]] = {}
_ARCHIVES: dict[tuple[str, str], Archive] = {}


def clear_cache() -> None:
    """Close every opened archive and forget it (for tests, and to release the file)."""
    with _LOCK:
        for archive in _ARCHIVES.values():
            archive.close()
        _ARCHIVES.clear()
        _DIGESTS.clear()


def file_digest(path: Path) -> tuple[str, str]:
    """The SHA-1 of the file as hex and as base32 (the Internet Archive's form), memoised."""
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    with _LOCK:
        if key in _DIGESTS:
            return _DIGESTS[key]
        digest = hashlib.sha1()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 23), b""):
                digest.update(block)
        result = (digest.hexdigest(), base64.b32encode(digest.digest()).decode("ascii"))
        _DIGESTS[key] = result
        return result


def load(path: str | Path) -> Archive:
    """The archive at ``path``, opened and indexed once per process for a given path and SHA-1."""
    resolved = Path(path).expanduser().resolve()
    try:
        hex_digest, b32 = file_digest(resolved)
    except OSError as exc:
        raise AcquisitionError(
            f"fema_nri_tract: cannot read the National Risk Index archive {resolved}: {exc}"
        ) from exc
    with _LOCK:
        cached = _ARCHIVES.get((str(resolved), hex_digest))
        if cached is not None:
            return cached
        archive = _open(resolved, hex_digest, b32)
        _ARCHIVES[(str(resolved), hex_digest)] = archive
        return archive


def _member(names: list[str], wanted: str) -> str | None:
    for name in names:
        if name == wanted or name.rsplit("/", 1)[-1] == wanted:
            return name
    return None


def _refuse(path: Path, why: str) -> AcquisitionError:
    return AcquisitionError(
        f"fema_nri_tract: {path.name} is not the National Risk Index v1.19.0 (March 2023) tract "
        f"table: {why}. Set {ENV_VAR} to FEMA's NRI_Table_CensusTracts.zip for that version."
    )


def _stored_data_start(path: Path, info: zipfile.ZipInfo) -> int:
    """Where a stored member's bytes begin in the zip file: past its local header."""
    with path.open("rb") as handle:
        handle.seek(info.header_offset)
        header = handle.read(30)
    if len(header) < 30 or header[:4] != b"PK\x03\x04":
        raise _refuse(path, "its local file header is damaged")
    name_len, extra_len = struct.unpack("<HH", header[26:30])
    return info.header_offset + 30 + name_len + extra_len


def _open(path: Path, hex_digest: str, b32: str) -> Archive:
    try:
        zf = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as exc:
        raise _refuse(path, f"it is not a readable zip file ({exc})") from exc
    with zf:
        table_name = _member(zf.namelist(), TABLE_MEMBER)
        dictionary_name = _member(zf.namelist(), DICTIONARY_MEMBER)
        if table_name is None:
            raise _refuse(path, f"it has no {TABLE_MEMBER}")
        if dictionary_name is None:
            raise _refuse(path, f"it has no {DICTIONARY_MEMBER}, so its columns cannot be typed")
        kinds_by_name, dictionary_versions = _read_dictionary(path, zf.read(dictionary_name))
        if dictionary_versions != {DICTIONARY_VERSION}:
            raise _refuse(
                path,
                f"its data dictionary says version {sorted(dictionary_versions)}, not "
                f"{DICTIONARY_VERSION}",
            )
        info = zf.getinfo(table_name)
        if info.compress_type == zipfile.ZIP_STORED:
            handle: Any = path.open("rb")
            base = _stored_data_start(path, info)
            size = info.file_size
        else:  # a compressed copy has to be held in memory to be read by offset
            handle = io.BytesIO(zf.read(table_name))
            base, size = 0, info.file_size
    try:
        header, spans, keys, versions = _index(path, handle, base, size)
    except BaseException:
        handle.close()
        raise
    lock = threading.Lock()

    def read(start: int, stop: int) -> bytes:
        with lock:
            handle.seek(base + start)
            return handle.read(stop - start)

    def close() -> None:
        handle.close()

    bad = {v: n for v, n in versions.items() if v != TABLE_VERSION}
    if bad or not versions:
        close()
        shown = ", ".join(f"{v!r} on {n} rows" for v, n in sorted(bad.items())) or "no rows"
        raise _refuse(path, f"its NRI_VER column says {shown}, not {TABLE_VERSION!r} on every row")

    columns = ["OBJECTID" if name == "OID_" else name for name in header]
    kinds = [kinds_by_name.get(name, "str") for name in columns]
    order = sorted(range(len(spans)), key=keys["TRACTFIPS"].__getitem__)
    return Archive(
        path=path,
        sha1=hex_digest,
        sha1_base32=b32,
        columns=columns,
        kinds=kinds,
        order=order,
        keys=keys,
        versions=versions,
        _spans=spans,
        _read=read,
        _close=close,
    )


_KINDS = {"integer": "int", "double": "float", "string": "str"}


def _read_dictionary(path: Path, raw: bytes) -> tuple[dict[str, str], set[str]]:
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    if not rows or "Field Name" not in rows[0] or "Type" not in rows[0]:
        raise _refuse(path, f"its {DICTIONARY_MEMBER} has no 'Field Name' and 'Type' columns")
    kinds = {
        row["Field Name"]: _KINDS.get(row["Type"].strip().lower(), "str") for row in rows
    }
    return kinds, {row.get("Version", "").strip() for row in rows}


_BLOCK = 1 << 24


def _records(handle: Any, base: int, size: int) -> Iterable[tuple[int, bytes]]:
    """Each record of a CSV member as ``(offset in the member, bytes)``, read in blocks.

    A record ends at a newline that is not inside a quoted cell; the line ending (LF or CRLF) is
    not part of it. Memory use is one block, whatever the size of the table.
    """
    handle.seek(base)
    read = 0
    carry = b""
    carry_start = 0
    held: tuple[int, bytes] | None = None  # a record still open inside a quoted cell
    while True:
        block = handle.read(min(_BLOCK, size - read)) if read < size else b""
        read += len(block)
        final = read >= size
        parts = (carry + block).split(b"\n")
        carry = b"" if final else parts.pop()
        if final and parts and parts[-1] == b"":
            parts.pop()
        offset = carry_start
        for part in parts:
            if held is not None:  # the newline split a quoted cell: put it back
                line_start, line = held[0], held[1] + b"\n" + part
            else:
                line_start, line = offset, part
            if line.count(b'"') % 2 == 1:
                held = (line_start, line)
            else:
                held = None
                yield line_start, line[:-1] if line.endswith(b"\r") else line
            offset += len(part) + 1
        carry_start = offset
        if final:
            if held is not None:
                yield held[0], held[1][:-1] if held[1].endswith(b"\r") else held[1]
            return


def _index(
    path: Path, handle: Any, base: int, size: int
) -> tuple[list[str], list[tuple[int, int]], dict[str, list[str]], Counter]:
    """Each row's byte span, its identifier columns and its NRI_VER, in one pass."""
    records = iter(_records(handle, base, size))
    try:
        _offset, header_line = next(records)
    except StopIteration:
        raise _refuse(path, "its table is empty") from None
    header = next(csv.reader([header_line.decode("utf-8-sig")]))
    upper = [name.strip().upper() for name in header]
    for needed in (*KEY_FIELDS, "NRI_VER"):
        if needed not in upper:
            raise _refuse(path, f"its table has no {needed} column")
    positions = {name: upper.index(name) for name in KEY_FIELDS}
    version_at = upper.index("NRI_VER")
    last_key = max(positions.values())
    prefix_bytes = 96 * (last_key + 2)
    keys: dict[str, list[str]] = {name: [] for name in KEY_FIELDS}
    spans: list[tuple[int, int]] = []
    versions: Counter = Counter()
    version_is_last = version_at == len(header) - 1

    for start, record in records:
        if not record.strip():
            continue
        spans.append((start, start + len(record)))
        parsed = next(csv.reader([record[:prefix_bytes].decode("utf-8", "replace")]))
        if len(parsed) <= last_key + 1:
            parsed = next(csv.reader([record.decode("utf-8", "replace")]))
        for name, position in positions.items():
            keys[name].append(parsed[position].strip() if position < len(parsed) else "")
        if version_is_last and b'"' not in record[-40:]:
            versions[record[record.rfind(b",") + 1 :].decode("utf-8", "replace").strip()] += 1
        else:
            full = next(csv.reader([record.decode("utf-8", "replace")]))
            versions[full[version_at].strip() if version_at < len(full) else ""] += 1
    return header, spans, keys, versions


# -- geometry ------------------------------------------------------------------------------------


class _Tracts2020(ArcGISFeatureSource):
    """TIGERweb's 2020 Census tract polygons: where the archive path gets its geometry.

    Deliberately not registered. The agent's roster of sources is unchanged by the as-of date;
    this is a helper of ``fema_nri_tract`` that records its requests on the manifest like any
    other fetch.
    """

    name = "tigerweb_census_tracts_2020"
    description = "Census 2020 tract polygons from TIGERweb (geometry for the archived NRI)."
    service_url = TIGERWEB_2020


def _geometries(
    source: Any, manifest: Manifest, geoids: list[str], params: dict[str, Any]
) -> dict[str, Any]:
    helper = _Tracts2020(cache_dir=source.cache_dir, cache_max_age=source.cache_max_age)
    extra = {k: params[k] for k in ("precision", "simplify") if params.get(k) is not None}
    found: dict[str, Any] = {}
    for index in range(0, len(geoids), GEOMETRY_CHUNK):
        chunk = geoids[index : index + GEOMETRY_CHUNK]
        where = "GEOID IN (" + ",".join(f"'{g}'" for g in chunk) + ")"
        payload = helper.fetch_all(
            manifest, page_size=len(chunk), where=where, out_fields="GEOID", **extra
        )
        if payload is None:
            raise AcquisitionError(
                f"{source.name}: the tract polygons for the archived National Risk Index could "
                "not be fetched from the Census Bureau's TIGERweb service (the attempts are on "
                "the manifest). Retry, or pass return_geometry=false to get the attributes alone."
            )
        for feature in payload.data.get("features", []):
            geoid = (feature.get("properties") or {}).get("GEOID")
            if geoid is not None and feature.get("geometry") is not None:
                found[str(geoid)] = feature["geometry"]
    return found


# -- serving a request ---------------------------------------------------------------------------

_UNSUPPORTED = ("bbox", "bbox_epsg")


def _record_failure(source: Any, manifest: Manifest, started: float, url: str, exc: Exception):
    manifest.record_fetch(
        Fetch(
            source=source.name,
            url=url,
            ok=False,
            seconds=round(time.monotonic() - started, 2),
            attempts=0,
            error=f"{type(exc).__name__}: {exc}",
            optional=source.optional,
        )
    )


def serve(source: Any, manifest: Manifest, as_of: date, **params: Any) -> Payload:
    """Answer one ``fetch`` of ``fema_nri_tract`` from the archive, in the live payload's shape.

    Records the fetch, or its failure, on the manifest and raises
    :class:`~beacon.errors.AcquisitionError` when the archive cannot be used. Never touches the
    live National Risk Index service.
    """
    started = time.monotonic()
    configured = os.environ.get(ENV_VAR, "").strip()
    url = f"file://{configured}" if configured else f"archive://{ENV_VAR}"
    try:
        release = vintages.release_for(source.name, as_of)
        if not configured or not Path(configured).expanduser().is_file():
            where_it_was = f"{ENV_VAR}={configured!r} is not a file" if configured else (
                f"{ENV_VAR} is not set"
            )
            raise AcquisitionError(
                f"{source.name}: as_of {as_of.isoformat()} needs the National Risk Index "
                f"{release['release']} ({release['version_date']}), which only a local archive "
                f"holds, and {where_it_was}. Set {ENV_VAR} to the path of FEMA's "
                "NRI_Table_CensusTracts.zip for version 1.19.0. The live service holds a "
                f"newer version (v1.20.0, verified available by "
                f"{vintages.NRI_V1_20.verified_available_by.isoformat()}) and "
                "is deliberately not used instead."
            )
        archive = load(configured)
        unsupported = [name for name in _UNSUPPORTED if params.get(name) is not None]
        if unsupported:
            raise AcquisitionError(
                f"{source.name}: {', '.join(unsupported)} is not supported for the archived "
                f"National Risk Index (the table has no geometry to intersect). Select the "
                f"tracts with 'where': {SUPPORTED_WHERE}."
            )
        conditions = parse_where(params.get("where"), source=source.name)
        wanted = _wanted_columns(archive, params.get("out_fields", "*"), source.name)
        selected = archive.select(conditions)
        count_only = bool(params.get("count_only"))
        if count_only:
            payload = Payload(
                data={"count": len(selected)},
                source=source.name,
                url=url,
                body_type="json",
                n_records=len(selected),
            )
        else:
            payload = _page(source, manifest, archive, selected, wanted, params, url)
    except AcquisitionError as exc:
        _record_failure(source, manifest, started, url, exc)
        raise
    manifest.record_fetch(
        Fetch(
            source=source.name,
            url=url,
            ok=True,
            seconds=round(time.monotonic() - started, 2),
            body_type=payload.body_type,
            n_records=payload.n_records,
            attempts=0,
            optional=source.optional,
        )
    )
    vintages.note_once(manifest, _note(release, archive, params, count_only))
    return payload


def _wanted_columns(archive: Archive, out_fields: Any, source: str) -> list[int]:
    text = "*" if out_fields is None else str(out_fields).strip()
    if text in ("", "*"):
        return list(range(len(archive.columns)))
    index = {name.upper(): i for i, name in enumerate(archive.columns)}
    asked = [name.strip() for name in text.split(",") if name.strip()]
    unknown = [name for name in asked if name.upper() not in index]
    if unknown:
        raise AcquisitionError(
            f"{source}: out_fields names {', '.join(unknown)}, which are not columns of the "
            "archived National Risk Index v1.19.0. Riverine flooding is RFLD_* in this version. "
            "Use '*' or names from the data dictionary shown by describe_source."
        )
    return [index[name.upper()] for name in asked]


def _page(
    source: Any,
    manifest: Manifest,
    archive: Archive,
    selected: list[int],
    wanted: list[int],
    params: dict[str, Any],
    url: str,
) -> Payload:
    offset = int(params.get("offset") or 0)
    page_size = params.get("page_size")
    limit = MAX_RECORD_COUNT if page_size is None else max(1, min(int(page_size), MAX_RECORD_COUNT))
    remaining = len(selected) - offset
    if page_size is None and remaining > MAX_RECORD_COUNT:
        raise AcquisitionError(
            f"{source.name} returned {MAX_RECORD_COUNT} features but {remaining} match, so this "
            "response would be silently truncated. Use fetch_all, or pass page_size and offset "
            "and iterate. Accepting it would treat a partial layer as a complete one."
        )
    page = selected[offset : offset + limit]
    has_more = offset + len(page) < len(selected)
    geometry_wanted = params.get("return_geometry", True) not in (False, "false", "False", 0)
    shapes: dict[str, Any] = {}
    if geometry_wanted and page:
        geoids = [archive.keys["TRACTFIPS"][i] for i in page]
        shapes = _geometries(source, manifest, geoids, params)
        missing = sum(1 for g in geoids if g not in shapes)
        if missing:
            manifest.note(
                f"{source.name}: {missing} of {len(geoids)} tracts on this page have no polygon "
                "in the Census 2020 tract layer; their geometry is null"
            )
    object_id = [archive.columns.index("OBJECTID")] if "OBJECTID" in archive.columns else []
    features = []
    for row_id in page:
        cells = archive.fields(row_id)
        feature: dict[str, Any] = {
            "type": "Feature",
            "geometry": shapes.get(archive.keys["TRACTFIPS"][row_id]) if geometry_wanted else None,
            "properties": archive.typed(cells, wanted),
        }
        if object_id:
            feature["id"] = archive.typed(cells, object_id)["OBJECTID"]
        features.append(feature)
    return Payload(
        data={"type": "FeatureCollection", "features": features},
        source=source.name,
        url=url,
        body_type="geojson",
        epsg=source.out_epsg,
        n_records=len(features),
        has_more=has_more,
    )


def _note(release: dict[str, Any], archive: Archive, params: dict[str, Any], count_only: bool):
    text = (
        f"fema_nri_tract: as-of release served (as_of {release['as_of']}): National Risk Index "
        f"{release['release']} (NRI_VER {TABLE_VERSION!r}, public {release['public']}), read "
        f"from the local archive {archive.path.name} (SHA-1 {archive.sha1}, base32 "
        f"{archive.sha1_base32}); the live service, which holds a newer version, was not called"
    )
    if count_only:
        return text
    if params.get("return_geometry", True) in (False, "false", "False", 0):
        return text + "; no geometry was returned (return_geometry false)"
    return (
        text + "; tract geometry is the 2020 Census tract polygons from TIGERweb Census2020 "
        f"({TIGERWEB_2020}) joined on TRACTFIPS=GEOID, because the archived table has none"
    )
