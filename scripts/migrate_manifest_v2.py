"""One-way deterministic migration for the committed benchmark manifest."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "manifests" / "benchmark-v1.json"


def main() -> None:
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    counts: Counter[str] = Counter()
    for entry in payload["entries"]:
        suite = str(entry["suite"])
        counts[suite] += 1
        entry["suite_selection_rank"] = counts[suite]
        entry["benchmark_split"] = "development" if counts[suite] <= 4 else "locked"
    if counts != {"OpenML-CC18": 12, "OpenML-CTR23": 12}:
        raise RuntimeError(f"unexpected suite counts: {dict(counts)}")
    payload["schema_version"] = 2
    MANIFEST.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
