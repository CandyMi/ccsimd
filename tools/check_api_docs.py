#!/usr/bin/env python3
"""Check that API.md / API2.md only reference symbols present in the headers.

The script expands the compact `simd_add_{u8,i8}` notation used by the
documents, preprocesses the public headers with the host compiler, and
reports every documented `simd_*` / `simd256_*` name that does not appear
in the preprocessed header.  It does not try to prove that every public
function is documented; the API consistency scripts already compare the
backend symbol sets.

Run from the repository root or from tools/.
"""

import platform
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAME_RE = re.compile(r"\b(simd256_[A-Za-z0-9_]+|simd_[A-Za-z0-9_]+)\b")
SET_RE = re.compile(
    r"(simd256_|simd_)([A-Za-z0-9_]*)\{([^}]*)\}([A-Za-z0-9_]*)"
)


def expand_sets(text):
    """Expand simd_xxx_{a,b}_yyy into simd_xxx_a_yyy, simd_xxx_b_yyy, ..."""
    names = set()
    for match in SET_RE.finditer(text):
        head = match.group(1) + match.group(2)
        tail = match.group(4)
        for item in match.group(3).split(","):
            item = item.strip()
            if item:
                names.add(head + item + tail)
    return names, SET_RE.sub(" ", text)


def documented_names(text):
    names, stripped = expand_sets(text)
    for match in NAME_RE.finditer(stripped):
        name = match.group(1)
        # Prefixes and wildcards such as `simd_load_` / `simd_store_*`.
        if not name.endswith("_"):
            names.add(name)
    return names


def preprocessed(header, flags):
    with tempfile.NamedTemporaryFile("w", suffix=".c", delete=False) as src:
        src.write(f'#include "{header}"\n')
        src_path = src.name
    try:
        return subprocess.check_output(
            [CC, "-E", "-P", "-I", str(ROOT), *flags, src_path],
            text=True,
            stderr=subprocess.STDOUT,
        )
    finally:
        Path(src_path).unlink()


def header_flags():
    machine = platform.machine().lower()
    if machine in {"aarch64", "arm64"}:
        return [], []
    if machine in {"x86_64", "amd64"}:
        return ["-msse4.1"], ["-mavx2"]
    # Unknown host: fall back to the portable scalar backend and AVX2 flags.
    return ["-DCCSIMD_FORCE_SCALAR"], ["-mavx2"]


CC = "cc"
DOCS = (
    ("API.md", "ccsimd.h"),
    ("API2.md", "ccsimd2.h"),
)


def main(argv):
    global CC
    if len(argv) > 1 and argv[1] == "--cc":
        if len(argv) < 3:
            print("usage: check_api_docs.py [--cc COMPILER]", file=sys.stderr)
            return 2
        CC = argv[2]
    elif len(argv) > 1:
        print("usage: check_api_docs.py [--cc COMPILER]", file=sys.stderr)
        return 2

    sse_flags, avx2_flags = header_flags()
    # Preprocessing expands macro-generated functions; the source text keeps
    # function-like macros (for example simd_shl_u16) that never appear in the
    # preprocessed output unless they are called.
    haystacks = {
        "ccsimd.h": preprocessed("ccsimd.h", sse_flags)
        + "\n" + (ROOT / "ccsimd.h").read_text(encoding="utf-8"),
        "ccsimd2.h": preprocessed("ccsimd2.h", avx2_flags)
        + "\n" + (ROOT / "ccsimd2.h").read_text(encoding="utf-8"),
    }

    errors = []
    total = 0
    for doc_name, header in DOCS:
        doc = ROOT / doc_name
        if not doc.exists():
            errors.append(f"{doc_name}: missing")
            continue
        names = documented_names(doc.read_text(encoding="utf-8"))
        total += len(names)
        haystack = haystacks[header]
        for name in sorted(names):
            if name not in haystack:
                errors.append(f"{doc_name}: {name!r} is not in {header}")

    if errors:
        print("API documentation mismatch:", file=sys.stderr)
        for error in errors:
            print("  " + error, file=sys.stderr)
        return 1

    print(f"API documentation matches the headers ({total} names checked)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
