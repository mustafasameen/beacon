"""A name-to-source registry, so the framing stage can select sources by name.

Keeping selection in a registry rather than in imports means a new source becomes available
to the agent by being registered, without editing any stage.
"""

from __future__ import annotations

from beacon.sources.base import Source

_REGISTRY: dict[str, type[Source]] = {}


def register(cls: type[Source]) -> type[Source]:
    """Class decorator that adds a source to the registry."""
    if not cls.name:
        raise ValueError(f"{cls.__name__} must set a non-empty name before registration")
    if cls.name in _REGISTRY and _REGISTRY[cls.name] is not cls:
        raise ValueError(f"source name {cls.name!r} is already registered")
    _REGISTRY[cls.name] = cls
    return cls


def get(name: str) -> type[Source]:
    if name not in _REGISTRY:
        known = ", ".join(sorted(_REGISTRY)) or "none"
        raise KeyError(f"no source named {name!r}; registered: {known}")
    return _REGISTRY[name]


def registered() -> dict[str, type[Source]]:
    return dict(_REGISTRY)
