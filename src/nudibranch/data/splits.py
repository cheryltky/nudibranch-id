"""Split photos into train, validation and test without leaking.

A single iNaturalist observation frequently carries several photos of the
same animal, taken seconds apart from almost the same angle. Splitting at
the photo level puts near-duplicates on both sides of the split, and the
resulting accuracy is inflated and meaningless.

Every photo from one observation therefore lands in exactly one split.
Assignment is stratified by species and deterministic given a seed, and
assert_no_leakage makes the guarantee checkable rather than assumed.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

from ..config import SplitConfig
from ..ingest.observations import PhotoRecord

SPLIT_NAMES = ("train", "val", "test")


class SplitError(ValueError):
    """Raised when a valid split cannot be produced from the given photos."""


@dataclass(frozen=True)
class DatasetSplit:
    """Photos assigned to each split, plus the class vocabulary."""

    train: tuple[PhotoRecord, ...]
    val: tuple[PhotoRecord, ...]
    test: tuple[PhotoRecord, ...]
    class_names: tuple[str, ...]

    @property
    def class_to_index(self) -> Mapping[str, int]:
        return {name: index for index, name in enumerate(self.class_names)}

    def counts(self) -> Mapping[str, int]:
        return {"train": len(self.train), "val": len(self.val), "test": len(self.test)}

    def observation_ids(self, split: str) -> frozenset[int]:
        photos = getattr(self, split)
        return frozenset(photo.observation_id for photo in photos)


def _group_by_observation(
    photos: Iterable[PhotoRecord],
) -> dict[int, list[PhotoRecord]]:
    grouped: dict[int, list[PhotoRecord]] = defaultdict(list)
    for photo in photos:
        grouped[photo.observation_id].append(photo)
    return dict(grouped)


def _assign_observations(
    observations: Sequence[tuple[int, list[PhotoRecord]]],
    config: SplitConfig,
    rng: random.Random,
) -> dict[str, list[PhotoRecord]]:
    """Greedily assign whole observations to hit the target photo fractions.

    Observations are shuffled, then each is placed in whichever split is
    furthest below its target share. Greedy placement handles the uneven
    photo counts per observation better than slicing a shuffled list.
    """
    shuffled = list(observations)
    rng.shuffle(shuffled)

    targets = {
        "train": config.train_fraction,
        "val": config.val_fraction,
        "test": config.test_fraction,
    }
    assigned: dict[str, list[PhotoRecord]] = {name: [] for name in SPLIT_NAMES}

    # Seed one observation into each split first so no split is ever empty
    # for this species, which would drop the class from validation or test.
    for name in SPLIT_NAMES:
        if not shuffled:
            break
        _, photos = shuffled.pop()
        assigned[name].extend(photos)

    for _, photos in shuffled:
        total = sum(len(group) for group in assigned.values()) or 1
        deficits = {
            name: targets[name] - (len(assigned[name]) / total) for name in SPLIT_NAMES
        }
        chosen = max(SPLIT_NAMES, key=lambda name: deficits[name])
        assigned[chosen].extend(photos)

    return assigned


def build_splits(
    photos: Sequence[PhotoRecord], config: SplitConfig
) -> DatasetSplit:
    """Build a stratified, observation-grouped train/val/test split.

    Species with fewer than three distinct observations are dropped, since
    they cannot appear in all three splits and would otherwise produce a
    class the model can never be evaluated on.
    """
    if not photos:
        raise SplitError("no photos supplied")

    by_species: dict[str, list[PhotoRecord]] = defaultdict(list)
    for photo in photos:
        by_species[photo.scientific_name].append(photo)

    buckets: dict[str, list[PhotoRecord]] = {name: [] for name in SPLIT_NAMES}
    kept_species: list[str] = []
    dropped: list[str] = []

    for species in sorted(by_species):
        grouped = _group_by_observation(by_species[species])
        if len(grouped) < len(SPLIT_NAMES):
            dropped.append(species)
            continue

        kept_species.append(species)
        # Seed per species so adding a species does not reshuffle the others.
        rng = random.Random(f"{config.random_seed}:{species}")
        assigned = _assign_observations(sorted(grouped.items()), config, rng)
        for name in SPLIT_NAMES:
            buckets[name].extend(assigned[name])

    if len(kept_species) < 2:
        raise SplitError(
            f"only {len(kept_species)} species had at least {len(SPLIT_NAMES)} distinct "
            "observations. A classifier needs at least two classes. "
            f"Dropped: {dropped}"
        )

    return DatasetSplit(
        train=tuple(buckets["train"]),
        val=tuple(buckets["val"]),
        test=tuple(buckets["test"]),
        class_names=tuple(kept_species),
    )


def assert_no_leakage(split: DatasetSplit) -> None:
    """Raise if any observation appears in more than one split.

    Cheap to run and worth running: this is the property the whole split
    strategy exists to guarantee.
    """
    train_ids = split.observation_ids("train")
    val_ids = split.observation_ids("val")
    test_ids = split.observation_ids("test")

    for left_name, left, right_name, right in (
        ("train", train_ids, "val", val_ids),
        ("train", train_ids, "test", test_ids),
        ("val", val_ids, "test", test_ids),
    ):
        overlap = left & right
        if overlap:
            raise SplitError(
                f"{len(overlap)} observation(s) appear in both {left_name} and "
                f"{right_name}, for example {sorted(overlap)[:5]}"
            )
