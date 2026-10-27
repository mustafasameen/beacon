"""CDC/ATSDR Social Vulnerability Index 2020, served under the standard SVI field names.

``cdc_svi_tract`` normally queries the CDC's SVI 2022 tract layer. SVI 2022 was released in May
2024, so a run whose as-of date is earlier (``beacon.sources.vintages``) is served SVI 2020.

**Where SVI 2020 lives.** The CDC server that hosts the 2022 layer (``onemap.cdc.gov``) has no
separate SVI 2020 tract service. Its services under ``SVI/`` are SVI 2000, 2010, 2014 and 2022 as
separate MapServers, plus ``SVI_consolidated_data``, one layer holding every release year at
every level. The consolidated layer is the only CDC service there with 2020 tracts, and it uses
its own field names for the website (``FIPS``, ``Overall_SVI_Percentile``, ``Theme1_EPL_POV150``)
rather than the standard SVI names (``STCNTY``, ``RPL_THEMES``, ``EPL_POV150``) that the 2022
layer, the agent's queries and the noise floor's SVI recipe (``EPL_``, ``SPL_THEMES``,
``RPL_THEMES``) all use. So this module queries the consolidated layer for release year 2020,
tract level, national percentile ranks, and maps its names to the standard ones, in both
directions: the ``where`` clause and ``out_fields`` going out, the properties coming back.

**The mapping was checked against the 2022 layer.** The same rules applied to the consolidated
layer's 2022 rows reproduce the standard 2022 service for Hillsborough County, FL (333 tracts):
49,950 values compared, every one equal except ``MP_CROWD``, which differs on 278 of the 333
tracts (the consolidated layer's value is the smaller on every one of them, by 0.1 to 34.4
percentage points; its estimate ``EP_CROWD`` and count ``E_CROWD`` agree with the standard
layer's). ``docs/vintages.md`` has the
numbers and the tests that repeat the check.

**What is derived and what is missing.** ``STCNTY`` (the first five digits of ``FIPS``),
``STATE`` and ``ST_ABBR`` (from the state FIPS code) are computed. ``COUNTY``, ``LOCATION`` and
``AREA_SQMI`` are not in the consolidated layer and are not returned; a ``where`` clause on them
is refused, and a request for them in ``out_fields`` is dropped and noted on the manifest.
"""

from __future__ import annotations

import re
from typing import Any

from beacon.errors import AcquisitionError

CONSOLIDATED_URL = (
    "https://onemap.cdc.gov/onemapservices/rest/services/SVI/SVI_consolidated_data/"
    "MapServer/0"
)
RELEASE_YEAR = 2020
#: The rows of the consolidated layer that are SVI 2020, tracts, ranked against all US tracts
#: (the 2022 layer's ``RPL_THEMES`` is also a national rank).
RELEASE_FILTER = f"ReleaseYear={RELEASE_YEAR} AND GeoLevel='tract' AND Comparison='national'"

DESCRIPTION = "CDC/ATSDR Social Vulnerability Index 2020, overall summary rank, tract level."

# -- the field names ---------------------------------------------------------------------------

#: Theme number -> its variables, in the order the standard layer lists them.
THEMES: dict[int, tuple[str, ...]] = {
    1: ("POV150", "UNEMP", "HBURD", "NOHSDP", "UNINSUR"),
    2: ("AGE65", "AGE17", "DISABL", "SNGPNT", "LIMENG"),
    3: ("MINRTY",),
    4: ("MUNIT", "MOBILE", "CROWD", "NOVEH", "GROUPQ"),
}
THEME_OF = {var: theme for theme, vars_ in THEMES.items() for var in vars_}
VARIABLES = tuple(var for vars_ in THEMES.values() for var in vars_)
TOTALS = ("TOTPOP", "HU", "HH")
ADJUNCT = ("NOINT", "AFAM", "HISP", "ASIAN", "AIAN", "NHPI", "TWOMORE", "OTHERRACE")

#: Standard name -> the name the consolidated layer uses for it.
STD_TO_NATIVE: dict[str, str] = {"ST": "ST", "FIPS": "FIPS"}
#: The standard names served, in the standard layer's order.
STD_ORDER: list[str] = ["ST", "STATE", "ST_ABBR", "STCNTY", "FIPS"]


def _add(std: str, native: str | None = None) -> None:
    STD_TO_NATIVE[std] = native or std
    STD_ORDER.append(std)


for _total in TOTALS:
    _add(f"E_{_total}")
    _add(f"M_{_total}")
for _var in VARIABLES:
    _add(f"E_{_var}", f"Theme{THEME_OF[_var]}_E_{_var}")
    _add(f"M_{_var}", f"Theme{THEME_OF[_var]}_M_{_var}")
for _var in VARIABLES:
    _add(f"EP_{_var}", f"Theme{THEME_OF[_var]}_EP_{_var}")
    _add(f"MP_{_var}", f"Theme{THEME_OF[_var]}_MP_{_var}")
for _theme, _vars in THEMES.items():
    for _var in _vars:
        _add(f"EPL_{_var}", f"Theme{_theme}_EPL_{_var}")
    _add(f"SPL_THEME{_theme}", f"Theme{_theme}_SPL")
    _add(f"RPL_THEME{_theme}", f"Theme{_theme}_Percentile")
_add("SPL_THEMES", "SPL_Themes")
_add("RPL_THEMES", "Overall_SVI_Percentile")
for _theme, _vars in THEMES.items():
    for _var in _vars:
        _add(f"F_{_var}")
    _add(f"F_THEME{_theme}", f"F_Theme{_theme}")
_add("F_TOTAL", "F_Total")
_add("E_DAYPOP")
for _adj in ADJUNCT:
    _add(f"E_{_adj}")
    _add(f"M_{_adj}")
for _adj in ADJUNCT:
    _add(f"EP_{_adj}")
    _add(f"MP_{_adj}")

NATIVE_TO_STD = {native: std for std, native in STD_TO_NATIVE.items()}
#: Standard names computed from ``FIPS`` rather than read.
DERIVED = ("STATE", "ST_ABBR", "STCNTY")
#: Standard names the 2020 rows of the consolidated layer do not carry.
UNAVAILABLE = ("COUNTY", "LOCATION", "AREA_SQMI")
#: Every standard name this source can return.
SERVED = tuple(STD_ORDER)

#: State FIPS -> (name, USPS abbreviation): the 50 states, DC and Puerto Rico, which SVI covers.
STATES: dict[str, tuple[str, str]] = {
    "01": ("Alabama", "AL"), "02": ("Alaska", "AK"), "04": ("Arizona", "AZ"),
    "05": ("Arkansas", "AR"), "06": ("California", "CA"), "08": ("Colorado", "CO"),
    "09": ("Connecticut", "CT"), "10": ("Delaware", "DE"), "11": ("District of Columbia", "DC"),
    "12": ("Florida", "FL"), "13": ("Georgia", "GA"), "15": ("Hawaii", "HI"),
    "16": ("Idaho", "ID"), "17": ("Illinois", "IL"), "18": ("Indiana", "IN"),
    "19": ("Iowa", "IA"), "20": ("Kansas", "KS"), "21": ("Kentucky", "KY"),
    "22": ("Louisiana", "LA"), "23": ("Maine", "ME"), "24": ("Maryland", "MD"),
    "25": ("Massachusetts", "MA"), "26": ("Michigan", "MI"), "27": ("Minnesota", "MN"),
    "28": ("Mississippi", "MS"), "29": ("Missouri", "MO"), "30": ("Montana", "MT"),
    "31": ("Nebraska", "NE"), "32": ("Nevada", "NV"), "33": ("New Hampshire", "NH"),
    "34": ("New Jersey", "NJ"), "35": ("New Mexico", "NM"), "36": ("New York", "NY"),
    "37": ("North Carolina", "NC"), "38": ("North Dakota", "ND"), "39": ("Ohio", "OH"),
    "40": ("Oklahoma", "OK"), "41": ("Oregon", "OR"), "42": ("Pennsylvania", "PA"),
    "44": ("Rhode Island", "RI"), "45": ("South Carolina", "SC"), "46": ("South Dakota", "SD"),
    "47": ("Tennessee", "TN"), "48": ("Texas", "TX"), "49": ("Utah", "UT"),
    "50": ("Vermont", "VT"), "51": ("Virginia", "VA"), "53": ("Washington", "WA"),
    "54": ("West Virginia", "WV"), "55": ("Wisconsin", "WI"), "56": ("Wyoming", "WY"),
    "72": ("Puerto Rico", "PR"),
}
_STATE_BY_NAME = {name.upper(): fips for fips, (name, _abbr) in STATES.items()}
_STATE_BY_ABBR = {abbr: fips for fips, (_name, abbr) in STATES.items()}

SUPPORTED_WHERE = (
    "STCNTY='12057' (also STCNTY IN ('12057','12086'), STCNTY LIKE '12%', ST='12', "
    "ST_ABBR='FL', STATE='Florida', FIPS='12057000101', FIPS LIKE '12057%'), and conditions on "
    "any standard SVI field such as RPL_THEMES >= 0.9 or EP_POV150 > 20, joined by AND/OR"
)


# -- the where clause --------------------------------------------------------------------------

_LITERAL = re.compile(r"('(?:[^']|'')*')")
_STCNTY_EQ = re.compile(r"\bSTCNTY\s*=\s*'([^']*)'", re.IGNORECASE)
_STCNTY_LIKE = re.compile(r"\bSTCNTY\s+LIKE\s+'([^']*)'", re.IGNORECASE)
_STCNTY_IN = re.compile(r"\bSTCNTY\s+IN\s*\(([^)]*)\)", re.IGNORECASE)
_ABBR_EQ = re.compile(r"\bST_ABBR\s*=\s*'([^']*)'", re.IGNORECASE)
_STATE_EQ = re.compile(r"\bSTATE\s*=\s*'((?:[^']|'')*)'", re.IGNORECASE)
_WORD = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")


def _refused(source: str, clause: str, why: str) -> AcquisitionError:
    return AcquisitionError(
        f"{source}: this run is served SVI 2020, whose fields are mapped from CDC's "
        f"consolidated layer. {why} in {clause!r}. Supported: {SUPPORTED_WHERE}."
    )


def _like_prefix(value: str) -> str:
    return value if "%" in value else value + "%"


def translate_where(where: str | None, *, source: str = "cdc_svi_tract") -> str:
    """The where clause in the consolidated layer's terms, with the SVI 2020 rows selected.

    The county, state and tract forms agents write are rewritten onto ``FIPS`` and ``ST``; any
    other standard field name is replaced by the layer's own. A name the 2020 rows do not carry
    (``COUNTY``, ``LOCATION``, ``AREA_SQMI``) raises. The result is the translated clause in
    parentheses, joined with the release filter.
    """
    text = "1=1" if where is None or not str(where).strip() else str(where).strip()

    def stcnty_in(match: re.Match[str]) -> str:
        items = [part.strip() for part in match.group(1).split(",") if part.strip()]
        if not items or not all(re.fullmatch(r"'[^']*'", item) for item in items):
            raise _refused(source, text, "STCNTY IN needs a list of quoted values")
        return "(" + " OR ".join(f"FIPS LIKE '{item[1:-1]}%'" for item in items) + ")"

    def state_name(match: re.Match[str]) -> str:
        fips = _STATE_BY_NAME.get(match.group(1).replace("''", "'").upper())
        if fips is None:
            raise _refused(source, text, f"STATE {match.group(1)!r} is not a state SVI covers")
        return f"ST='{fips}'"

    def state_abbr(match: re.Match[str]) -> str:
        fips = _STATE_BY_ABBR.get(match.group(1).upper())
        if fips is None:
            raise _refused(source, text, f"ST_ABBR {match.group(1)!r} is not a state SVI covers")
        return f"ST='{fips}'"

    text = _STCNTY_IN.sub(stcnty_in, text)
    text = _STCNTY_EQ.sub(lambda m: f"FIPS LIKE '{m.group(1)}%'", text)
    text = _STCNTY_LIKE.sub(lambda m: f"FIPS LIKE '{_like_prefix(m.group(1))}'", text)
    text = _ABBR_EQ.sub(state_abbr, text)
    text = _STATE_EQ.sub(state_name, text)

    pieces = _LITERAL.split(text)
    for index in range(0, len(pieces), 2):  # even pieces lie outside quotes
        def word(match: re.Match[str]) -> str:
            name = match.group(0)
            upper = name.upper()
            if upper in UNAVAILABLE or upper in DERIVED:
                raise _refused(
                    source, text, f"{name} cannot be used in a condition here (SVI 2020)"
                )
            return STD_TO_NATIVE.get(upper, name)

        pieces[index] = _WORD.sub(word, pieces[index])
    return f"({''.join(pieces)}) AND {RELEASE_FILTER}"


def translate_out_fields(
    out_fields: Any, *, source: str = "cdc_svi_tract"
) -> tuple[str, list[str]]:
    """``(outFields for the layer, the standard names asked for)``; ``("*", [])`` for ``*``.

    Names the 2020 rows do not carry are left out of both; :func:`dropped_fields` lists them.
    The layer's ``FIPS`` and ``ST`` are always requested, because ``STCNTY``, ``STATE`` and
    ``ST_ABBR`` are computed from them.
    """
    text = "*" if out_fields is None else str(out_fields).strip()
    if text in ("", "*"):
        return "*", []
    asked = [name.strip().upper() for name in text.split(",") if name.strip()]
    unknown = [n for n in asked if n not in SERVED and n not in UNAVAILABLE]
    if unknown:
        raise AcquisitionError(
            f"{source}: out_fields names {', '.join(unknown)}, which SVI 2020 does not have. "
            "The fields are the standard SVI names (E_, M_, EP_, MP_, EPL_, SPL_, RPL_, F_ "
            "followed by a variable, theme or TOTPOP/HU/HH, plus ST, STATE, ST_ABBR, STCNTY, "
            "FIPS); describe_source lists them."
        )
    wanted = [n for n in asked if n in SERVED]
    native = ["FIPS", "ST"] + [STD_TO_NATIVE[n] for n in wanted if n in STD_TO_NATIVE]
    return ",".join(dict.fromkeys(native)), wanted


def dropped_fields(out_fields: Any) -> list[str]:
    """The names in ``out_fields`` that the 2020 rows do not carry."""
    text = "*" if out_fields is None else str(out_fields).strip()
    if text in ("", "*"):
        return []
    return [n.strip().upper() for n in text.split(",") if n.strip().upper() in UNAVAILABLE]


def translate_params(params: dict[str, Any], *, source: str = "cdc_svi_tract") -> dict[str, Any]:
    """``params`` rewritten for the consolidated layer (the request, not the response)."""
    out = dict(params)
    out["where"] = translate_where(params.get("where"), source=source)
    native, _wanted = translate_out_fields(params.get("out_fields"), source=source)
    out["out_fields"] = native
    return out


# -- the response ------------------------------------------------------------------------------


def reshape_properties(
    properties: dict[str, Any] | None, wanted: list[str] | None = None
) -> dict[str, Any]:
    """One feature's properties under the standard names, in the standard order.

    Only the standard names SVI 2020 serves are kept: the layer's other columns (the release
    year and level it filters on, the website id, columns that belong to earlier releases) are
    dropped. ``wanted`` limits the result to those names; empty or ``None`` keeps all.
    """
    properties = properties or {}
    std = {
        NATIVE_TO_STD[name]: value
        for name, value in properties.items()
        if name in NATIVE_TO_STD
    }
    fips = std.get("FIPS")
    state = std.get("ST") or (fips[:2] if isinstance(fips, str) else None)
    if isinstance(fips, str):
        std["STCNTY"] = fips[:5]
    if state in STATES:
        std["STATE"], std["ST_ABBR"] = STATES[state]
    keep = set(wanted) if wanted else None
    return {
        name: std[name]
        for name in STD_ORDER
        if name in std and (keep is None or name in keep)
    }


def reshape_body(body: dict[str, Any], out_fields: Any = "*") -> dict[str, Any]:
    """The service's GeoJSON body with every feature's properties under the standard names."""
    _native, wanted = translate_out_fields(out_fields)
    features = [
        {**feature, "properties": reshape_properties(feature.get("properties"), wanted)}
        for feature in body.get("features", [])
    ]
    return {**body, "features": features}


def note(as_of: str) -> str:
    """The sentence for the run's record that SVI 2020 was served, and how."""
    return (
        f"cdc_svi_tract: as-of release served (as_of {as_of}): SVI 2020, not SVI 2022 (released "
        f"May 2024), read from CDC's consolidated SVI layer ({CONSOLIDATED_URL}; {RELEASE_FILTER}) "
        "because the CDC server has no separate SVI 2020 tract service; field names are mapped "
        "to the standard SVI names, STCNTY, STATE and ST_ABBR are computed from FIPS, and "
        "COUNTY, LOCATION and AREA_SQMI are not provided"
    )


# -- what the agent is told -------------------------------------------------------------------

_VARIABLE_TEXT = {
    "POV150": "persons below 150% of the poverty level",
    "UNEMP": "civilians (age 16+) unemployed",
    "HBURD": "housing cost-burdened occupied housing units (30%+ of income on housing; income "
    "under $75,000)",
    "NOHSDP": "persons (age 25+) with no high school diploma",
    "UNINSUR": "uninsured in the civilian noninstitutionalized population",
    "AGE65": "persons aged 65 and older",
    "AGE17": "persons aged 17 and younger",
    "DISABL": "civilian noninstitutionalized population with a disability",
    "SNGPNT": "single-parent households with children under 18",
    "LIMENG": 'persons (age 5+) who speak English "less than well"',
    "MINRTY": "racial and ethnic minority (all except White, not Hispanic or Latino)",
    "MUNIT": "housing in structures with 10 or more units",
    "MOBILE": "mobile homes",
    "CROWD": "occupied housing units with more people than rooms",
    "NOVEH": "households with no vehicle",
    "GROUPQ": "persons in group quarters",
}
_THEME_NAMES = {
    1: "Socioeconomic Status",
    2: "Household Characteristics",
    3: "Racial and Ethnic Minority Status",
    4: "Housing Type and Transportation",
}


def handbook() -> str:
    """The text ``describe_source`` shows for this source in a run served SVI 2020."""
    themes = "\n".join(
        f"  Theme {theme}, {_THEME_NAMES[theme]}: "
        + "; ".join(f"{var} ({_VARIABLE_TEXT[var]})" for var in vars_)
        for theme, vars_ in THEMES.items()
    )
    return f"""{DESCRIPTION}

CDC/ATSDR Social Vulnerability Index (SVI), tract level, release year 2020. This is the release
that was public at this run's as-of date; SVI 2022, released in May 2024, is not available to it.
SVI ranks every tract against every US tract on {len(VARIABLES)} social factors from American
Community Survey estimates, grouped into four themes, plus an overall summary rank:
{themes}

Fields, under the standard SVI names. For each variable VAR above: E_VAR (estimate, a count),
M_VAR (its margin of error), EP_VAR (the percentage) and MP_VAR (its margin), EPL_VAR (percentile
rank of the percentage among all US tracts) and F_VAR (flag: 1 if the percentage is in the 90th
percentile). E_/M_ are also given for TOTPOP (population), HU (housing units) and HH (households).
Per theme N: SPL_THEMEN (sum of the EPL_ values), RPL_THEMEN (its percentile rank) and F_THEMEN
(sum of flags). Overall: SPL_THEMES, RPL_THEMES (the overall percentile rank, 0 to 1, higher means
more vulnerable) and F_TOTAL. Adjunct variables (not in the ranking): E_DAYPOP, and E_, M_, EP_,
MP_ for {', '.join(ADJUNCT)}. A value CDC could not publish is -999. A percentile computed
from an E_ or EP_ field without its M_ or MP_ counterpart treats a sample estimate as exact; the
margins are returned by default.

Identifiers. FIPS is the eleven-digit tract GEOID, ST the two-digit state code. STCNTY (the
five-digit state-plus-county code), STATE (name) and ST_ABBR are computed from FIPS. Filter a
county with a where clause on STCNTY, for example STCNTY='12057'. COUNTY, LOCATION and AREA_SQMI
are not available in this release as served: join to the tract boundaries (tigerweb_census_tracts)
on FIPS for names and areas. Tract geography is Census 2020 (Harris County, TX, STCNTY='48201',
has 1,115 tracts here). Every tract carries its polygon in EPSG:4326.

Filtering. Supported: {SUPPORTED_WHERE}. out_fields, count_only, offset, page_size and
return_geometry work as for any ArcGIS source.

Where it comes from. CDC's server has no separate SVI 2020 tract layer; the data are CDC's own
consolidated SVI layer (release year 2020, tract, ranked nationally), with its field names mapped
to the standard ones. The layer does not label the years of survey data behind its estimates.
One margin column, MP_CROWD, is published differently in this layer than in CDC's standard
layers (checked on one county), so treat it with more caution than the others.
"""
