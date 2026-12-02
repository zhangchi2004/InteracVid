#!/usr/bin/env python3
"""Stamp index.html's local asset URLs with a short content hash.

Without this, a browser holding a cached data/samples.js renders cards for
clips that a rebuild has since renamed or deleted, and those cards fail to
play. Re-run after changing the stylesheet, the script, or the sample data.

Usage:  python3 tools/stamp_assets.py [--check]
"""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "index.html"
ASSETS = ("static/css/style.css", "static/js/main.js", "data/samples.js")


def digest(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()[:10]


def main() -> int:
    check = "--check" in sys.argv
    html = PAGE.read_text()
    original = html
    missing = [rel for rel in ASSETS if not (ROOT / rel).exists()]
    if missing:
        print(f"missing asset(s): {', '.join(missing)}", file=sys.stderr)
        return 1

    for rel in ASSETS:
        want = digest(ROOT / rel)
        pattern = re.compile(re.escape(rel) + r"(?:\?v=[0-9a-f]+)?")
        html, count = pattern.subn(f"{rel}?v={want}", html)
        if not count:
            print(f"{rel}: not referenced by index.html", file=sys.stderr)
            return 1
        print(f"{rel:26s} v={want}  ({count} reference{'s' if count > 1 else ''})")

    if html == original:
        print("\nindex.html already up to date")
        return 0
    if check:
        print("\nindex.html is stale: run tools/stamp_assets.py", file=sys.stderr)
        return 1
    PAGE.write_text(html)
    print("\nstamped index.html")
    return 0


if __name__ == "__main__":
    sys.exit(main())
