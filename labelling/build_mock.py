"""Write mock.html: the labelling page with an in-memory stand-in for its storage.

    python labelling/build_mock.py

mock.html is index.html, unchanged, preceded by mock_runtime.js and wrapped in the small
document skeleton the page gets when it is published, so the page that is clicked through
locally is the page that is published. Run this after every change to either file; a test
fails while mock.html is out of date.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BEGIN = "<!-- index.html: begin -->"
END = "<!-- index.html: end -->"

#: What the publish skeleton gives every page: a charset, a viewport and a small reset.
HEAD = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<style>
:root{color-scheme:light;padding-top:env(safe-area-inset-top,0px);\
padding-bottom:env(safe-area-inset-bottom,0px)}
body{margin:0;font:14px system-ui,-apple-system,sans-serif}
img{max-width:100%}
[hidden]{display:none!important}
</style>
</head>
<body>
"""


def build() -> str:
    page = (HERE / "index.html").read_text(encoding="utf-8")
    runtime = (HERE / "mock_runtime.js").read_text(encoding="utf-8")
    return (
        f"{HEAD}<script>\n{runtime}</script>\n{BEGIN}\n{page}{END}\n</body>\n</html>\n"
    )


def main() -> int:
    (HERE / "mock.html").write_text(build(), encoding="utf-8")
    print(f"wrote {HERE / 'mock.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
