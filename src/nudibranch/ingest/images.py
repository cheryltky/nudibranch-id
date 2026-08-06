"""Download photos and record who took them.

Photos are fetched from iNaturalist's CDN into a gitignored directory and
are never committed. Most carry CC-BY-NC, which permits non-commercial
reuse with attribution but not redistribution, so the repository ships the
manifest that lets anyone rebuild the dataset rather than the pixels.

Downloads are idempotent: an existing, readable file is left alone, so an
interrupted run can simply be restarted.
"""

from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import requests
from PIL import Image, UnidentifiedImageError

from .client import USER_AGENT
from .observations import PhotoRecord

MANIFEST_COLUMNS = (
    "photo_id",
    "observation_id",
    "taxon_id",
    "scientific_name",
    "filename",
    "licence",
    "attribution",
    "observed_on",
    "url",
)

# The CDN is not the API, but there is no reason to hammer it either.
DEFAULT_MAX_WORKERS = 8
DEFAULT_TIMEOUT_SECONDS = 30


@dataclass(frozen=True)
class DownloadOutcome:
    """What happened for a single photo."""

    record: PhotoRecord
    path: Path | None
    skipped: bool
    error: str | None

    @property
    def succeeded(self) -> bool:
        return self.error is None


@dataclass(frozen=True)
class DownloadSummary:
    downloaded: int
    already_present: int
    failed: int
    failures: tuple[str, ...]

    @property
    def total_available(self) -> int:
        return self.downloaded + self.already_present


def _is_readable_image(path: Path) -> bool:
    """True if the file exists and PIL can decode it.

    Guards against zero-byte or truncated files left by an interrupted run.
    """
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with Image.open(path) as image:
            image.verify()
    except (UnidentifiedImageError, OSError):
        return False
    return True


def _download_one(
    record: PhotoRecord,
    destination: Path,
    session: requests.Session,
    timeout_seconds: int,
) -> DownloadOutcome:
    target = destination / record.scientific_name.replace(" ", "_") / record.filename

    if _is_readable_image(target):
        return DownloadOutcome(record=record, path=target, skipped=True, error=None)

    target.parent.mkdir(parents=True, exist_ok=True)

    try:
        response = session.get(record.url, timeout=timeout_seconds)
        response.raise_for_status()
    except requests.RequestException as exc:
        return DownloadOutcome(record=record, path=None, skipped=False, error=f"{record.url}: {exc}")

    # Write to a temporary name first so a failure never leaves a partial
    # file that a later run would mistake for a complete download.
    temporary = target.with_suffix(".part")
    try:
        temporary.write_bytes(response.content)
        if not _is_readable_image(temporary):
            temporary.unlink(missing_ok=True)
            return DownloadOutcome(
                record=record, path=None, skipped=False, error=f"{record.url}: not a decodable image"
            )
        temporary.replace(target)
    except OSError as exc:
        temporary.unlink(missing_ok=True)
        return DownloadOutcome(record=record, path=None, skipped=False, error=f"{target}: {exc}")

    return DownloadOutcome(record=record, path=target, skipped=False, error=None)


def download_photos(
    records: Sequence[PhotoRecord],
    images_dir: Path,
    *,
    max_workers: int = DEFAULT_MAX_WORKERS,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    session: requests.Session | None = None,
) -> DownloadSummary:
    """Download every photo that is not already present.

    Individual failures are collected rather than raised, so one dead URL
    does not abandon a long download. The summary reports the counts.
    """
    if max_workers < 1:
        raise ValueError("max_workers must be at least 1")

    images_dir.mkdir(parents=True, exist_ok=True)

    owns_session = session is None
    http = session or requests.Session()
    http.headers.update({"User-Agent": USER_AGENT})

    downloaded = 0
    already_present = 0
    failures: list[str] = []

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [
                pool.submit(_download_one, record, images_dir, http, timeout_seconds)
                for record in records
            ]
            for future in as_completed(futures):
                outcome = future.result()
                if not outcome.succeeded:
                    failures.append(outcome.error or "unknown error")
                elif outcome.skipped:
                    already_present += 1
                else:
                    downloaded += 1
    finally:
        if owns_session:
            http.close()

    return DownloadSummary(
        downloaded=downloaded,
        already_present=already_present,
        failed=len(failures),
        failures=tuple(failures),
    )


def write_manifest(records: Sequence[PhotoRecord], path: Path) -> None:
    """Write the photo manifest, including licence and attribution.

    This file is what makes the dataset reproducible and properly credited,
    and it is committed even though the photos themselves are not.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(MANIFEST_COLUMNS))
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "photo_id": record.photo_id,
                    "observation_id": record.observation_id,
                    "taxon_id": record.taxon_id,
                    "scientific_name": record.scientific_name,
                    "filename": record.filename,
                    "licence": record.licence,
                    "attribution": record.attribution,
                    "observed_on": record.observed_on or "",
                    "url": record.url,
                }
            )


def read_manifest(path: Path) -> tuple[PhotoRecord, ...]:
    """Read a manifest back into records, so downloads can resume."""
    if not path.is_file():
        raise FileNotFoundError(f"manifest not found: {path}. Run the fetch script first.")

    records: list[PhotoRecord] = []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(MANIFEST_COLUMNS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"manifest {path} is missing columns: {sorted(missing)}")

        for row in reader:
            records.append(
                PhotoRecord(
                    photo_id=int(row["photo_id"]),
                    observation_id=int(row["observation_id"]),
                    taxon_id=int(row["taxon_id"]),
                    scientific_name=row["scientific_name"],
                    url=row["url"],
                    licence=row["licence"],
                    attribution=row["attribution"],
                    observed_on=row["observed_on"] or None,
                )
            )

    return tuple(records)
