"""Bundle only explicitly named synthetic data. No logs, paths, model files or credentials."""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path

from llmguard.samples import ARCHIVE, BATCHES, DRILL, INDEX, inventory, validate
from llmguard.serde import dump, read, write


def pack(source: Path, output: Path) -> None:
    entries = {DRILL: read(source / DRILL)}
    for batch in BATCHES:
        for path in sorted((source / batch).glob("*.json")):
            entries[batch + "/" + path.name] = read(path)
    index = inventory(entries)
    count = len(validate(entries, index))
    raw = gzip.compress(dump(entries).encode("utf-8"), mtime=0)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ARCHIVE).open("xb") as compressed:
        compressed.write(raw)
    write(output / INDEX, dump(index))
    print(f"Verified {count} runs. Packaged {len(entries)} records in {len(raw)} bytes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pack(args.source, args.output)
