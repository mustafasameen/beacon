"""Marks the suite as a package so tests can share fixtures by importing each other.

`test_analyst.py` reuses the fake Anthropic client from `test_agent.py` rather than restating it.
That import needs `tests` to be a real package; without this file it resolved only through
pytest's rootdir inference, which changed the moment an unrelated directory appeared at the top
level of the repository and took the import down with it.
"""
