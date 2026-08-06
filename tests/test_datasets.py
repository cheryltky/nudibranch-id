"""Tests for the photo dataset and class weighting."""

from __future__ import annotations

import pytest
import torch
from PIL import Image

from nudibranch.data.datasets import (
    NudibranchDataset,
    build_eval_transform,
    build_train_transform,
)

CLASS_TO_INDEX = {"Genus species0": 0, "Genus species1": 1}


def write_image(root, species: str, filename: str) -> None:
    directory = root / species.replace(" ", "_")
    directory.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), (10, 120, 200)).save(directory / filename, format="JPEG")


@pytest.fixture
def images_dir(tmp_path, photo_factory):
    records = [
        photo_factory(1, 10, "Genus species0"),
        photo_factory(2, 11, "Genus species0"),
        photo_factory(3, 12, "Genus species1"),
    ]
    for record in records:
        write_image(tmp_path, record.scientific_name, record.filename)
    return tmp_path, records


def test_dataset_length_matches_files_present(images_dir):
    root, records = images_dir

    dataset = NudibranchDataset(records, root, CLASS_TO_INDEX, build_eval_transform(32))

    assert len(dataset) == 3
    assert dataset.missing_files == 0


def test_items_are_normalised_tensors_of_the_right_shape(images_dir):
    root, records = images_dir

    image, label = NudibranchDataset(records, root, CLASS_TO_INDEX, build_eval_transform(32))[0]

    assert image.shape == (3, 32, 32)
    assert image.dtype == torch.float32
    assert label in {0, 1}


def test_train_transform_produces_the_requested_size(images_dir):
    root, records = images_dir

    image, _ = NudibranchDataset(records, root, CLASS_TO_INDEX, build_train_transform(48))[0]

    assert image.shape == (3, 48, 48)


def test_missing_files_are_counted_not_fatal(images_dir, photo_factory):
    root, records = images_dir
    absent = photo_factory(99, 99, "Genus species0")

    dataset = NudibranchDataset(
        [*records, absent], root, CLASS_TO_INDEX, build_eval_transform(32)
    )

    assert len(dataset) == 3
    assert dataset.missing_files == 1


def test_records_outside_the_class_vocabulary_are_ignored(images_dir, photo_factory):
    root, records = images_dir
    stranger = photo_factory(50, 50, "Genus unknown")
    write_image(root, "Genus unknown", stranger.filename)

    dataset = NudibranchDataset(
        [*records, stranger], root, CLASS_TO_INDEX, build_eval_transform(32)
    )

    assert len(dataset) == 3


def test_no_resolvable_files_is_actionable(tmp_path, photo_factory):
    with pytest.raises(ValueError, match="Run the fetch script"):
        NudibranchDataset(
            [photo_factory(1, 1, "Genus species0")],
            tmp_path,
            CLASS_TO_INDEX,
            build_eval_transform(32),
        )


def test_empty_records_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="zero records"):
        NudibranchDataset([], tmp_path, CLASS_TO_INDEX, build_eval_transform(32))


def test_class_counts_reflect_the_distribution(images_dir):
    root, records = images_dir

    counts = NudibranchDataset(records, root, CLASS_TO_INDEX, build_eval_transform(32)).class_counts()

    assert counts == {0: 2, 1: 1}


def test_class_weights_favour_the_rarer_class(images_dir):
    root, records = images_dir
    dataset = NudibranchDataset(records, root, CLASS_TO_INDEX, build_eval_transform(32))

    weights = dataset.class_weights(num_classes=2)

    # Class 1 has half the samples of class 0, so twice the weight.
    assert weights[1] == pytest.approx(2 * weights[0])
    assert weights.mean() == pytest.approx(1.0)


def test_absent_class_receives_zero_weight(images_dir):
    root, records = images_dir
    dataset = NudibranchDataset(records, root, CLASS_TO_INDEX, build_eval_transform(32))

    weights = dataset.class_weights(num_classes=4)

    assert weights[2] == pytest.approx(0.0)
    assert weights[3] == pytest.approx(0.0)
