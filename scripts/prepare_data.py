#!/usr/bin/env python3
"""Download, prepare, and verify the fixed 30-dataset benchmark panel."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
from urllib.request import Request, urlopen
import zipfile

from benchmark_preprocessing import SPECS, prepare_one, sha
from study import PANEL_DIRECTORIES, ROOT, dataset_entries


METADATA = ROOT / "data_sources" / "source_metadata.json"


def acquire_raw(entry: dict, directory: Path) -> None:
    destination = directory / entry["raw_file"]
    expected = entry["raw_sha256"]
    if destination.exists():
        if sha(destination) != expected:
            raise ValueError(f"Raw source checksum mismatch: {destination}")
        return

    failures = []
    urls = [entry["download_url"], entry.get("download_fallback")]
    for url in filter(None, urls):
        try:
            request = Request(
                url, headers={"User-Agent": "TiDE benchmark reproduction/1.0"}
            )
            with urlopen(request, timeout=60) as response:
                payload = response.read()
            if "archive_member" in entry:
                with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                    payload = archive.read(entry["archive_member"])
            temporary = destination.with_suffix(destination.suffix + ".part")
            temporary.write_bytes(payload)
            if sha(temporary) != expected:
                raise ValueError("Downloaded bytes did not match the archived SHA-256")
            temporary.replace(destination)
            return
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
            failures.append(f"{url} ({error})")
    detail = "\n".join(failures)
    raise RuntimeError(
        f"Could not retrieve {entry['id']}. Place the original file at {destination}.\n{detail}"
    )


def verify(entry: dict, output: Path) -> None:
    slug = entry["id"]
    expected = {
        output / "data" / "npz" / f"{slug}.npz": entry["prepared_sha256"],
        output / "splits" / f"{slug}.npz": entry["splits_sha256"],
    }
    for path, digest in expected.items():
        if not path.is_file() or sha(path) != digest:
            raise ValueError(f"Missing or non-matching prepared file: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dataset-panel", choices=PANEL_DIRECTORIES, default="historical")
    parser.add_argument(
        "--dataset",
        action="append",
        help="Prepare selected dataset IDs for a smoke run.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify an already prepared directory.",
    )
    args = parser.parse_args()
    if args.output is None:
        args.output = ROOT / "data" / PANEL_DIRECTORIES[args.dataset_panel]
    by_id = {entry["id"]: entry for entry in dataset_entries(args.dataset_panel)}
    if args.dataset and set(args.dataset) - by_id.keys():
        parser.error(
            "Unknown dataset IDs: "
            + ", ".join(sorted(set(args.dataset) - by_id.keys()))
        )
    entries = [by_id[slug] for slug in dict.fromkeys(args.dataset or by_id)]
    if not args.verify_only:
        args.raw_dir.mkdir(parents=True, exist_ok=True)
        for name, metadata in json.loads(METADATA.read_text(encoding="utf-8")).items():
            (args.raw_dir / name).write_text(
                json.dumps(metadata, ensure_ascii=False), encoding="utf-8"
            )
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda entry: acquire_raw(entry, args.raw_dir), entries))
        for subdirectory in (
            "data/csv",
            "data/npz",
            "metadata/datasets",
            "metadata/variables",
            "splits",
        ):
            (args.output / subdirectory).mkdir(parents=True, exist_ok=True)
        specs = {spec[0]: spec for spec in SPECS}
        for entry in entries:
            prepare_one(specs[entry["id"]], args.raw_dir, args.output, entry=entry)
            verify(entry, args.output)
            print(f"Verified {entry['id']}", flush=True)
    else:
        for entry in entries:
            verify(entry, args.output)
    print(
        f"Verified prepared arrays and split indices for {len(entries)} datasets in {args.output}."
    )


if __name__ == "__main__":
    main()
