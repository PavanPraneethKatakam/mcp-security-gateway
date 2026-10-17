"""Build app/security/data/confusables_latin.json from the pinned Unicode confusables.txt.

Keeps single code points that are letters, are not ASCII and whose Unicode name does not start with LATIN,
and whose confusable target is exactly one ASCII letter. Run once; the output is committed.
"""
from __future__ import annotations

import hashlib
import json
import unicodedata
import urllib.request
from pathlib import Path

URL = "https://www.unicode.org/Public/security/15.1.0/confusables.txt"
OUT = Path(__file__).resolve().parents[1] / "app" / "security" / "data" / "confusables_latin.json"


def build(raw: bytes) -> dict[str, str]:
    table: dict[str, str] = {}
    for line in raw.decode("utf-8-sig").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        src, tgt = (field.strip() for field in line.split(";")[:2])
        src_cps, tgt_cps = src.split(), tgt.split()
        if len(src_cps) != 1 or len(tgt_cps) != 1:
            continue
        s, t = chr(int(src_cps[0], 16)), chr(int(tgt_cps[0], 16))
        if s.isascii() or not s.isalpha() or not (t.isascii() and t.isalpha()):
            continue
        if unicodedata.name(s, "").startswith("LATIN"):
            continue
        table[s] = t
    return dict(sorted(table.items()))


def main() -> None:
    raw = urllib.request.urlopen(URL, timeout=60).read()
    table = build(raw)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"source": URL, "sha256": hashlib.sha256(raw).hexdigest(),
                               "map": table}, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")
    print(f"wrote {len(table)} entries to {OUT}")


if __name__ == "__main__":
    main()
