"""Fetch the dataset from iNaturalist.

Writes a manifest of every photo with its licence and attribution, then
downloads the images into a gitignored directory. Safe to re-run: existing
images are left alone.

Usage:
    python scripts/fetch_data.py --config config/default.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from nudibranch.config import ConfigError, load_config
from nudibranch.ingest.client import INaturalistClient, INaturalistError, RateLimit
from nudibranch.ingest.images import download_photos, write_manifest
from nudibranch.ingest.observations import fetch_candidate_species, fetch_photos_for_species


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/default.yaml"))
    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help="Query the API and write the manifest without downloading images.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    manifest_path = config.paths.raw_dir / "photos.csv"

    try:
        with INaturalistClient(
            RateLimit(config.ingest.requests_per_second),
            max_retries=config.ingest.max_retries,
            timeout_seconds=config.ingest.timeout_seconds,
        ) as client:
            print("Querying candidate species...")
            species = fetch_candidate_species(client, config.ingest)
            print(f"  {len(species)} species meet the threshold\n")

            records = []
            for position, entry in enumerate(species, start=1):
                photos = fetch_photos_for_species(client, config.ingest, entry)
                observations = len({p.observation_id for p in photos})
                records.extend(photos)
                print(
                    f"  [{position:>2}/{len(species)}] {entry.scientific_name:<34} "
                    f"{len(photos):>4} photos / {observations:>4} observations"
                )
    except INaturalistError as exc:
        print(f"\niNaturalist API error: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"\nUnexpected API response: {exc}", file=sys.stderr)
        return 1

    if not records:
        print("\nNo usable photos were found. Check the licence filter.", file=sys.stderr)
        return 1

    write_manifest(records, manifest_path)
    total_observations = len({r.observation_id for r in records})
    print(
        f"\nManifest written to {manifest_path}\n"
        f"  {len(records)} photos across {total_observations} observations "
        f"({len(records) / total_observations:.2f} photos per observation)"
    )

    if args.manifest_only:
        print("\nStopping before download as requested.")
        return 0

    print(f"\nDownloading images into {config.paths.images_dir} ...")
    summary = download_photos(records, config.paths.images_dir)
    print(
        f"  downloaded {summary.downloaded}, already present {summary.already_present}, "
        f"failed {summary.failed}"
    )
    for failure in summary.failures[:5]:
        print(f"    {failure}")
    if summary.failed > 5:
        print(f"    ... and {summary.failed - 5} more")

    if summary.total_available == 0:
        print("\nNo images available on disk. Cannot train.", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
