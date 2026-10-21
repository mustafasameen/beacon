"""The rule for the sections an analysis writes about its own answer, in one place.

``save_result`` and ``save_number`` in the workspace helper both clean their ``sections`` with
:func:`_clean_sections`, whose source is copied into the helper the sandbox imports, and the
report writer reads stored sections with :func:`_section_entry`, so a section the helper accepts
is one the report can show. Both functions use builtins only, because they run inside the sandbox
as well as here.
"""

from __future__ import annotations


def _section_entry(entry):
    """One section as ``{"heading", "body"}``, or ``None`` when it cannot be read as one.

    A ``[heading, body]`` pair is a section, and ``text``, ``content`` or ``prose`` stand for a
    missing ``body``: those are the names a caller reaches for, and a run has been lost at its
    last step for using one of them.
    """
    if isinstance(entry, (list, tuple)) and len(entry) == 2:
        entry = {"heading": entry[0], "body": entry[1]}
    if isinstance(entry, dict) and entry.get("body") is None:
        for alias in ("text", "content", "prose"):
            if entry.get(alias):
                entry = {**entry, "body": entry[alias]}
                break
    if not isinstance(entry, dict) or not entry.get("heading") or not entry.get("body"):
        return None
    return {"heading": str(entry["heading"]).strip(), "body": str(entry["body"]).strip()}


def _clean_sections(sections):
    """``sections`` as a list of ``{"heading", "body"}``, or ``None``; raises on any other shape."""
    if sections is None:
        return None
    if not isinstance(sections, (list, tuple)):
        # A ValueError, as save_result has always raised here, so code that catches it still does.
        raise ValueError(  # noqa: TRY004
            f"sections is a list of {{'heading': ..., 'body': ...}} entries. Got: {sections!r}"
        )
    cleaned = []
    for entry in sections:
        section = _section_entry(entry)
        if section is None:
            raise ValueError(
                f"each section needs a 'heading' and a 'body', both non-empty. Got: {entry!r}"
            )
        cleaned.append(section)
    return cleaned
