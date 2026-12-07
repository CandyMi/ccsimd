#!/usr/bin/env python3
"""Validate the coverage baseline in both READMEs against CI results.

usage: check_coverage.py coverage.json README.md README.zh-CN.md
                         [--min-lines 95] [--min-functions 95]
                         [--tolerance 0.5]

coverage.json is produced by the coverage job and looks like:
  {"x86_64": {"lines": 100.0, "functions": 100.0},
   "scalar": {"lines": 100.0, "functions": 100.0}}
"""

import json
import re
import sys
from pathlib import Path

HEADERS = {"backend", "后端"}


def parse_readme(path):
    text = Path(path).read_text(encoding="utf-8")
    m = re.search(r"<!-- coverage:start -->(.*?)<!-- coverage:end -->", text, re.S)
    if not m:
        raise SystemExit(f"{path}: missing coverage block")
    rows = {}
    for line in m.group(1).splitlines():
        if not line.lstrip().startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 3 or cells[0].lower() in HEADERS:
            continue
        if all(set(c) <= set("-: ") for c in cells):
            continue
        pct = []
        for cell in cells[1:]:
            hit = re.match(r"([0-9]+(?:\.[0-9]+)?)%", cell)
            if not hit:
                raise SystemExit(f"{path}: bad percentage in {line!r}")
            pct.append(float(hit.group(1)))
        rows[cells[0]] = pct
    return rows


def main(argv):
    if len(argv) < 4:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    coverage_json, readmes = argv[1], argv[2:]
    min_lines, min_functions, tolerance = 95.0, 95.0, 0.5
    rest = []
    i = 0
    while i < len(readmes):
        arg = readmes[i]
        if arg == "--min-lines":
            min_lines = float(readmes[i + 1]); i += 2
        elif arg == "--min-functions":
            min_functions = float(readmes[i + 1]); i += 2
        elif arg == "--tolerance":
            tolerance = float(readmes[i + 1]); i += 2
        else:
            rest.append(arg); i += 1

    measured = json.load(open(coverage_json, encoding="utf-8"))
    errors = []

    for backend, values in measured.items():
        if values["lines"] < min_lines:
            errors.append(f"{backend}: line coverage {values['lines']}% < {min_lines}%")
        if values["functions"] < min_functions:
            errors.append(f"{backend}: function coverage {values['functions']}% < {min_functions}%")

    for path in rest:
        rows = parse_readme(path)
        for backend, values in measured.items():
            if backend not in rows:
                errors.append(f"{path}: missing backend row {backend!r}")
                continue
            for idx, metric in ((0, "lines"), (1, "functions")):
                if abs(rows[backend][idx] - values[metric]) > tolerance:
                    errors.append(
                        f"{path}: {backend} {metric} is {rows[backend][idx]}%, "
                        f"CI measured {values[metric]}%")

    if errors:
        print("coverage baseline mismatch:", file=sys.stderr)
        for err in errors:
            print("  " + err, file=sys.stderr)
        print("\nUpdate both README coverage tables to the measured values.", file=sys.stderr)
        return 1

    print("coverage baseline matches:", ", ".join(
        f"{b} {v['lines']}% lines / {v['functions']}% functions"
        for b, v in measured.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
