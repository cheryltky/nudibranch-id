"""Shared fixtures."""

from __future__ import annotations

import random

import pytest

from nudibranch.config import SplitConfig
from nudibranch.ingest.observations import PhotoRecord


@pytest.fixture
def split_config() -> SplitConfig:
    return SplitConfig(
        train_fraction=0.70, val_fraction=0.15, test_fraction=0.15, random_seed=42
    )


def make_photo(
    photo_id: int, observation_id: int, species: str, taxon_id: int = 1
) -> PhotoRecord:
    return PhotoRecord(
        photo_id=photo_id,
        observation_id=observation_id,
        taxon_id=taxon_id,
        scientific_name=species,
        url=f"https://example.test/photos/{photo_id}/medium.jpeg",
        licence="cc-by-nc",
        attribution="(c) Test Photographer, some rights reserved",
        observed_on="2025-01-01",
    )


@pytest.fixture
def photo_factory():
    return make_photo


@pytest.fixture
def many_photos() -> list[PhotoRecord]:
    """Six species, each with 20 observations carrying 1 to 3 photos."""
    rng = random.Random(7)
    records: list[PhotoRecord] = []
    photo_id = 0
    observation_id = 0

    for species_index in range(6):
        species = f"Genus species{species_index}"
        for _ in range(20):
            observation_id += 1
            for _ in range(rng.randint(1, 3)):
                photo_id += 1
                records.append(
                    make_photo(photo_id, observation_id, species, taxon_id=species_index)
                )

    return records
