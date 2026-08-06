"""Tests for image download and the attribution manifest."""

from __future__ import annotations

import io

import pytest
import responses
from PIL import Image

from nudibranch.ingest.images import (
    download_photos,
    read_manifest,
    write_manifest,
)


def encode_jpeg(colour: tuple[int, int, int] = (200, 30, 90)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), colour).save(buffer, format="JPEG")
    return buffer.getvalue()


def test_manifest_round_trips(tmp_path, photo_factory):
    records = [
        photo_factory(1, 10, "Genus species0"),
        photo_factory(2, 10, "Genus species0"),
        photo_factory(3, 11, "Genus species1"),
    ]
    path = tmp_path / "manifest.csv"

    write_manifest(records, path)

    assert read_manifest(path) == tuple(records)


def test_manifest_preserves_attribution(tmp_path, photo_factory):
    path = tmp_path / "manifest.csv"
    write_manifest([photo_factory(1, 10, "Genus species0")], path)

    restored = read_manifest(path)[0]

    assert restored.attribution == "(c) Test Photographer, some rights reserved"
    assert restored.licence == "cc-by-nc"


def test_reading_a_missing_manifest_is_actionable(tmp_path):
    with pytest.raises(FileNotFoundError, match="Run the fetch script"):
        read_manifest(tmp_path / "absent.csv")


def test_manifest_with_missing_columns_is_rejected(tmp_path):
    path = tmp_path / "broken.csv"
    path.write_text("photo_id,observation_id\n1,2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="missing columns"):
        read_manifest(path)


@responses.activate
def test_photos_are_saved_under_a_species_directory(tmp_path, photo_factory):
    record = photo_factory(1, 10, "Genus species0")
    responses.add(responses.GET, record.url, body=encode_jpeg(), status=200)

    summary = download_photos([record], tmp_path, max_workers=1)

    assert summary.downloaded == 1
    assert summary.failed == 0
    assert (tmp_path / "Genus_species0" / "10_1.jpg").is_file()


@responses.activate
def test_existing_photos_are_not_downloaded_again(tmp_path, photo_factory):
    record = photo_factory(1, 10, "Genus species0")
    responses.add(responses.GET, record.url, body=encode_jpeg(), status=200)

    download_photos([record], tmp_path, max_workers=1)
    second = download_photos([record], tmp_path, max_workers=1)

    assert second.already_present == 1
    assert second.downloaded == 0
    # Only the first run hit the network.
    assert len(responses.calls) == 1


@responses.activate
def test_a_failed_download_does_not_abort_the_batch(tmp_path, photo_factory):
    good = photo_factory(1, 10, "Genus species0")
    bad = photo_factory(2, 11, "Genus species1")
    responses.add(responses.GET, good.url, body=encode_jpeg(), status=200)
    responses.add(responses.GET, bad.url, status=404)

    summary = download_photos([good, bad], tmp_path, max_workers=1)

    assert summary.downloaded == 1
    assert summary.failed == 1
    assert len(summary.failures) == 1


@responses.activate
def test_a_non_image_response_is_rejected_and_leaves_no_file(tmp_path, photo_factory):
    record = photo_factory(1, 10, "Genus species0")
    responses.add(responses.GET, record.url, body=b"<html>error page</html>", status=200)

    summary = download_photos([record], tmp_path, max_workers=1)

    assert summary.failed == 1
    assert not (tmp_path / "Genus_species0" / "10_1.jpg").exists()
    # The temporary file must be cleaned up too.
    assert list((tmp_path / "Genus_species0").glob("*.part")) == []


def test_invalid_worker_count_is_rejected(tmp_path, photo_factory):
    with pytest.raises(ValueError, match="max_workers"):
        download_photos([photo_factory(1, 1, "Genus species0")], tmp_path, max_workers=0)
