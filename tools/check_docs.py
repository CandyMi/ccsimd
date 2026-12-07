#!/usr/bin/env python3
"""Check that README.md and README.zh-CN.md stay structurally in sync.

This does not judge translation quality.  It catches the common drift:
a section, code block, link, table or coverage value changed on one side
only.  Run from the repository root or from tools/.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EN = ROOT / "README.md"
ZH = ROOT / "README.zh-CN.md"
LANG_LINKS = {"README.md", "README.zh-CN.md"}


def structure(path):
    text = path.read_text(encoding="utf-8")
    headings = []
    fences = []
    tables = []
    in_fence = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            if in_fence:
                in_fence = False
            else:
                fences.append(line.strip()[3:].strip())
                in_fence = True
            continue
        if in_fence:
            continue
        m = re.match(r"^(#{1,6})\s", line)
        if m:
            headings.append(len(m.group(1)))
        if line.startswith("|"):
            tables.append(line.count("|"))
    links = set(re.findall(r"\]\(([^)]+)\)", text)) - LANG_LINKS
    return {
        "headings": headings,
        "fences": fences,
        "tables": tables,
        "links": links,
        "coverage": coverage_values(text),
    }


def coverage_values(text):
    m = re.search(r"<!-- coverage:start -->(.*?)<!-- coverage:end -->", text, re.S)
    if not m:
        return None
    return re.findall(r"([0-9]+(?:\.[0-9]+)?)%", m.group(1))


def compare(name, a, b, errors):
    if a != b:
        errors.append(f"{name} differ:\n  README.md: {a}\n  README.zh-CN.md: {b}")


def main():
    if not EN.exists() or not ZH.exists():
        print("README.md and README.zh-CN.md are both required", file=sys.stderr)
        return 1

    a = structure(EN)
    b = structure(ZH)
    errors = []

    for key in ("headings", "fences", "tables", "links", "coverage"):
        compare(key, a[key], b[key], errors)

    for path, struct in ((EN, a), (ZH, b)):
        for link in sorted(struct["links"]):
            target = link.split("#", 1)[0].split("?", 1)[0]
            if not target or target.startswith(("http://", "https://", "mailto:", "/")):
                continue
            if not (ROOT / target).exists():
                errors.append(f"{path.name}: broken link {link!r}")

    if a["coverage"] is None or b["coverage"] is None:
        errors.append("both READMEs must contain a <!-- coverage:start/end --> block")

    if errors:
        print("README structure mismatch:", file=sys.stderr)
        for err in errors:
            print("  " + err, file=sys.stderr)
        return 1

    print("README structures match: "
          f"{len(a['headings'])} headings, {len(a['fences'])} code blocks, "
          f"{len(a['links'])} links, {len(a['coverage'])} coverage values")
    return 0


if __name__ == "__main__":
    sys.exit(main())
