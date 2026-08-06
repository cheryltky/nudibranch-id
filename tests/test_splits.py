"""Tests for observation-grouped splitting.

The leakage guarantee is the reason this module exists, so it is tested
directly rather than inferred from accuracy numbers.
"""

from __future__ import annotations

import pytest

from nudibranch.data.splits import (
    SPLIT_NAMES,
    DatasetSplit,
    SplitError,
    assert_no_leakage,
    build_splits,
)


def test_no_observation_appears_in_two_splits(many_photos, split_config):
    split = build_splits(many_photos, split_config)

    train = split.observation_ids("train")
    val = split.observation_ids("val")
    test = split.observation_ids("test")

    assert train & val == frozenset()
    assert train & test == frozenset()
    assert val & test == frozenset()


def test_assert_no_leakage_passes_on_a_valid_split(many_photos, split_config):
    assert_no_leakage(build_splits(many_photos, split_config))


def test_assert_no_leakage_detects_a_shared_observation(photo_factory):
    shared = photo_factory(1, 100, "Genus species0")
    leaked = DatasetSplit(
        train=(shared,),
        val=(photo_factory(2, 100, "Genus species0"),),
        test=(photo_factory(3, 300, "Genus species0"),),
        class_names=("Genus species0",),
    )

    with pytest.raises(SplitError, match="appear in both train and val"):
        assert_no_leakage(leaked)


def test_every_photo_is_assigned_exactly_once(many_photos, split_config):
    split = build_splits(many_photos, split_config)

    assigned = [p.photo_id for name in SPLIT_NAMES for p in getattr(split, name)]

    assert len(assigned) == len(many_photos)
    assert len(set(assigned)) == len(assigned)


def test_every_class_appears_in_every_split(many_photos, split_config):
    split = build_splits(many_photos, split_config)

    for name in SPLIT_NAMES:
        present = {p.scientific_name for p in getattr(split, name)}
        assert present == set(split.class_names), f"{name} is missing classes"


def test_split_is_deterministic(many_photos, split_config):
    first = build_splits(many_photos, split_config)
    second = build_splits(many_photos, split_config)

    assert first.observation_ids("test") == second.observation_ids("test")


def test_split_proportions_are_roughly_respected(many_photos, split_config):
    split = build_splits(many_photos, split_config)
    total = sum(split.counts().values())

    train_share = len(split.train) / total
    # Grouping by observation makes exact fractions impossible, so allow
    # a reasonable tolerance around the 0.70 target.
    assert 0.55 < train_share < 0.85


def test_species_with_too_few_observations_is_dropped(photo_factory, split_config):
    photos = [
        photo_factory(i, i, "Genus common") for i in range(1, 31)
    ] + [
        photo_factory(100, 100, "Genus rare"),
        photo_factory(101, 100, "Genus rare"),
    ] + [
        photo_factory(i, i, "Genus other") for i in range(200, 230)
    ]

    split = build_splits(photos, split_config)

    # "Genus rare" has 2 photos but only one observation, so it cannot
    # populate three splits.
    assert "Genus rare" not in split.class_names
    assert "Genus common" in split.class_names


def test_empty_input_is_rejected(split_config):
    with pytest.raises(SplitError, match="no photos supplied"):
        build_splits([], split_config)


def test_single_usable_class_is_rejected(photo_factory, split_config):
    photos = [photo_factory(i, i, "Genus only") for i in range(1, 11)]

    with pytest.raises(SplitError, match="at least two classes"):
        build_splits(photos, split_config)
