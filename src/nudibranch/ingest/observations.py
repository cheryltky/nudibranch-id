"""Turn iNaturalist API responses into typed, immutable records.

Two things matter here beyond simply fetching data:

1.  Every photo keeps its observation id. Several photos often come from a
    single sighting and are near-duplicates of each other, so splits must
    be grouped by observation to avoid leakage. See data.splits.
2.  Every photo keeps its licence and attribution string, so the dataset
    can credit photographers and so photos without a reusable licence are
    excluded rather than quietly used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from ..config import IngestConfig
from .client import MAX_PER_PAGE, INaturalistClient

# Photo URLs arrive at "square" size; the path segment names the variant.
_PHOTO_SIZE_PATTERN = re.compile(r"/(square|small|medium|large|original)\.")


@dataclass(frozen=True)
class SpeciesRecord:
    """A candidate class: one nudibranch species and its observation count."""

    taxon_id: int
    scientific_name: str
    common_name: str | None
    observation_count: int


@dataclass(frozen=True)
class PhotoRecord:
    """A single photo, tied to the observation it came from."""

    photo_id: int
    observation_id: int
    taxon_id: int
    scientific_name: str
    url: str
    licence: str
    attribution: str
    observed_on: str | None

    @property
    def filename(self) -> str:
        return f"{self.observation_id}_{self.photo_id}.jpg"


def resize_photo_url(url: str, size: str) -> str:
    """Rewrite an iNaturalist photo URL to request a different size variant."""
    if not _PHOTO_SIZE_PATTERN.search(url):
        return url
    return _PHOTO_SIZE_PATTERN.sub(f"/{size}.", url)


def fetch_candidate_species(
    client: INaturalistClient, config: IngestConfig
) -> tuple[SpeciesRecord, ...]:
    """Find the most-photographed species meeting the observation threshold.

    Returns species in descending observation count, capped at
    config.max_species.
    """
    payload = client.get(
        "observations/species_counts",
        {
            "taxon_id": config.taxon_id,
            "place_id": config.place_id,
            "quality_grade": config.quality_grade,
            "photos": "true",
        },
    )

    results = payload.get("results")
    if not isinstance(results, list):
        raise ValueError("species_counts response did not contain a results list")

    species: list[SpeciesRecord] = []
    for entry in results:
        count = entry.get("count", 0)
        if count < config.min_observations_per_species:
            # Results are returned in descending count order, so everything
            # after this point is also below the threshold.
            break

        taxon = entry.get("taxon") or {}
        taxon_id = taxon.get("id")
        name = taxon.get("name")
        if taxon_id is None or not name:
            continue

        species.append(
            SpeciesRecord(
                taxon_id=int(taxon_id),
                scientific_name=str(name),
                common_name=taxon.get("preferred_common_name"),
                observation_count=int(count),
            )
        )

        if len(species) >= config.max_species:
            break

    if len(species) < 2:
        raise ValueError(
            f"only {len(species)} species met the threshold of "
            f"{config.min_observations_per_species} observations. "
            "Lower ingest.min_observations_per_species to build a usable dataset."
        )

    return tuple(species)


def _extract_photos(
    observations: Iterable[Mapping[str, Any]],
    species: SpeciesRecord,
    allowed_licences: Sequence[str],
    photo_size: str,
) -> list[PhotoRecord]:
    allowed = {licence.lower() for licence in allowed_licences}
    photos: list[PhotoRecord] = []

    for observation in observations:
        observation_id = observation.get("id")
        if observation_id is None:
            continue

        for photo in observation.get("photos") or []:
            licence = (photo.get("license_code") or "").lower()
            if licence not in allowed:
                # All rights reserved, or no licence stated. Not ours to reuse.
                continue

            photo_id = photo.get("id")
            url = photo.get("url")
            if photo_id is None or not url:
                continue

            photos.append(
                PhotoRecord(
                    photo_id=int(photo_id),
                    observation_id=int(observation_id),
                    taxon_id=species.taxon_id,
                    scientific_name=species.scientific_name,
                    url=resize_photo_url(str(url), photo_size),
                    licence=licence,
                    attribution=str(photo.get("attribution") or "unknown"),
                    observed_on=observation.get("observed_on"),
                )
            )

    return photos


def fetch_photos_for_species(
    client: INaturalistClient, config: IngestConfig, species: SpeciesRecord
) -> tuple[PhotoRecord, ...]:
    """Page through observations for one species, collecting usable photos.

    Stops once max_photos_per_species is reached or the results run out.
    """
    collected: list[PhotoRecord] = []
    page = 1

    while len(collected) < config.max_photos_per_species:
        payload = client.get(
            "observations",
            {
                "taxon_id": species.taxon_id,
                "place_id": config.place_id,
                "quality_grade": config.quality_grade,
                "photos": "true",
                "per_page": MAX_PER_PAGE,
                "page": page,
                # Highest-voted observations first, which correlates with
                # clear, well-framed photos.
                "order_by": "votes",
                "order": "desc",
            },
        )

        results = payload.get("results") or []
        if not results:
            break

        collected.extend(
            _extract_photos(results, species, config.allowed_licences, config.photo_size)
        )

        # iNaturalist caps deep pagination at 10000 records.
        if len(results) < MAX_PER_PAGE or page * MAX_PER_PAGE >= 10_000:
            break
        page += 1

    return tuple(collected[: config.max_photos_per_species])
