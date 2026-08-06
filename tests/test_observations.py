"""Tests for parsing iNaturalist responses into records."""

from __future__ import annotations

import pytest
import responses

from nudibranch.config import IngestConfig
from nudibranch.ingest.client import API_BASE_URL, INaturalistClient, RateLimit
from nudibranch.ingest.observations import (
    fetch_candidate_species,
    fetch_photos_for_species,
    resize_photo_url,
    SpeciesRecord,
)


@pytest.fixture
def ingest_config() -> IngestConfig:
    return IngestConfig(
        taxon_id=47113,
        place_id=6744,
        quality_grade="research",
        min_observations_per_species=100,
        max_species=3,
        max_photos_per_species=5,
        allowed_licences=("cc0", "cc-by", "cc-by-nc"),
        requests_per_second=1000.0,
        max_retries=1,
        timeout_seconds=5,
        photo_size="medium",
    )


@pytest.fixture
def client() -> INaturalistClient:
    return INaturalistClient(RateLimit(1000.0), sleep=lambda _: None)


def species_payload(*counts: int) -> dict:
    return {
        "results": [
            {
                "count": count,
                "taxon": {
                    "id": 1000 + index,
                    "name": f"Genus species{index}",
                    "preferred_common_name": f"Common {index}",
                },
            }
            for index, count in enumerate(counts)
        ]
    }


def observation(obs_id: int, *licences: str) -> dict:
    return {
        "id": obs_id,
        "observed_on": "2025-03-04",
        "photos": [
            {
                "id": obs_id * 100 + i,
                "url": f"https://static.test/photos/{obs_id * 100 + i}/square.jpeg",
                "license_code": licence,
                "attribution": f"(c) Photographer {i}",
            }
            for i, licence in enumerate(licences)
        ],
    }


def test_resize_photo_url_swaps_the_size_segment():
    url = "https://static.test/photos/123/square.jpeg"

    assert resize_photo_url(url, "medium") == "https://static.test/photos/123/medium.jpeg"


def test_resize_photo_url_leaves_unrecognised_urls_alone():
    url = "https://static.test/photos/123/custom.jpeg"

    assert resize_photo_url(url, "medium") == url


@responses.activate
def test_species_below_the_threshold_are_excluded(client, ingest_config):
    responses.add(
        responses.GET,
        f"{API_BASE_URL}/observations/species_counts",
        json=species_payload(500, 300, 50),
    )

    species = fetch_candidate_species(client, ingest_config)

    assert len(species) == 2
    assert [s.observation_count for s in species] == [500, 300]


@responses.activate
def test_species_list_is_capped_at_max_species(client, ingest_config):
    responses.add(
        responses.GET,
        f"{API_BASE_URL}/observations/species_counts",
        json=species_payload(900, 800, 700, 600, 500),
    )

    assert len(fetch_candidate_species(client, ingest_config)) == 3


@responses.activate
def test_too_few_species_is_actionable(client, ingest_config):
    responses.add(
        responses.GET,
        f"{API_BASE_URL}/observations/species_counts",
        json=species_payload(500, 20),
    )

    with pytest.raises(ValueError, match="Lower ingest.min_observations_per_species"):
        fetch_candidate_species(client, ingest_config)


@responses.activate
def test_malformed_species_response_is_rejected(client, ingest_config):
    responses.add(
        responses.GET, f"{API_BASE_URL}/observations/species_counts", json={"unexpected": 1}
    )

    with pytest.raises(ValueError, match="did not contain a results list"):
        fetch_candidate_species(client, ingest_config)


@responses.activate
def test_photos_without_a_reusable_licence_are_skipped(client, ingest_config):
    responses.add(
        responses.GET,
        f"{API_BASE_URL}/observations",
        json={"results": [observation(1, "cc-by-nc", "all-rights-reserved", None)]},
    )

    photos = fetch_photos_for_species(
        client, ingest_config, SpeciesRecord(1000, "Genus species0", None, 500)
    )

    assert len(photos) == 1
    assert photos[0].licence == "cc-by-nc"


@responses.activate
def test_photos_retain_their_observation_id(client, ingest_config):
    responses.add(
        responses.GET,
        f"{API_BASE_URL}/observations",
        json={"results": [observation(7, "cc0", "cc0")]},
    )

    photos = fetch_photos_for_species(
        client, ingest_config, SpeciesRecord(1000, "Genus species0", None, 500)
    )

    # Both photos came from one sighting, which is what grouping relies on.
    assert {p.observation_id for p in photos} == {7}
    assert len(photos) == 2


@responses.activate
def test_photo_urls_are_rewritten_to_the_configured_size(client, ingest_config):
    responses.add(
        responses.GET, f"{API_BASE_URL}/observations", json={"results": [observation(1, "cc0")]}
    )

    photos = fetch_photos_for_species(
        client, ingest_config, SpeciesRecord(1000, "Genus species0", None, 500)
    )

    assert photos[0].url.endswith("/medium.jpeg")


@responses.activate
def test_photo_count_is_capped(client, ingest_config):
    responses.add(
        responses.GET,
        f"{API_BASE_URL}/observations",
        json={"results": [observation(i, "cc0", "cc0", "cc0") for i in range(1, 6)]},
    )

    photos = fetch_photos_for_species(
        client, ingest_config, SpeciesRecord(1000, "Genus species0", None, 500)
    )

    assert len(photos) == ingest_config.max_photos_per_species


@responses.activate
def test_empty_results_end_pagination(client, ingest_config):
    responses.add(responses.GET, f"{API_BASE_URL}/observations", json={"results": []})

    photos = fetch_photos_for_species(
        client, ingest_config, SpeciesRecord(1000, "Genus species0", None, 500)
    )

    assert photos == ()


def test_filename_is_derived_from_observation_and_photo(photo_factory):
    assert photo_factory(42, 7, "Genus species0").filename == "7_42.jpg"
