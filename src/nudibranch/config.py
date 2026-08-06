"""Typed, immutable configuration loaded from YAML.

Every stage of the pipeline reads its settings from here so that a run is
fully described by a single config file. Values are validated on load,
so a bad config fails immediately with a clear message rather than
surfacing as a confusing error deep inside training.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping

import yaml

DEFAULT_CONFIG_PATH = Path("config/default.yaml")

_VALID_QUALITY_GRADES = frozenset({"research", "needs_id", "casual"})
_VALID_PHOTO_SIZES = frozenset({"square", "small", "medium", "large", "original"})


class ConfigError(ValueError):
    """Raised when a configuration file is missing values or self-inconsistent."""


@dataclass(frozen=True)
class IngestConfig:
    taxon_id: int
    place_id: int
    quality_grade: str
    min_observations_per_species: int
    max_species: int
    max_photos_per_species: int
    allowed_licences: tuple[str, ...]
    requests_per_second: float
    max_retries: int
    timeout_seconds: int
    photo_size: str

    def __post_init__(self) -> None:
        if self.quality_grade not in _VALID_QUALITY_GRADES:
            raise ConfigError(
                f"ingest.quality_grade must be one of {sorted(_VALID_QUALITY_GRADES)}, "
                f"got {self.quality_grade!r}"
            )
        if self.photo_size not in _VALID_PHOTO_SIZES:
            raise ConfigError(
                f"ingest.photo_size must be one of {sorted(_VALID_PHOTO_SIZES)}, "
                f"got {self.photo_size!r}"
            )
        if self.max_species < 2:
            raise ConfigError("ingest.max_species must be at least 2 to train a classifier")
        if self.min_observations_per_species < 1:
            raise ConfigError("ingest.min_observations_per_species must be positive")
        if self.requests_per_second <= 0:
            raise ConfigError("ingest.requests_per_second must be positive")
        if not self.allowed_licences:
            raise ConfigError(
                "ingest.allowed_licences must list at least one licence. "
                "Photos with no reusable licence cannot be used."
            )


@dataclass(frozen=True)
class SplitConfig:
    train_fraction: float
    val_fraction: float
    test_fraction: float
    random_seed: int

    def __post_init__(self) -> None:
        total = self.train_fraction + self.val_fraction + self.test_fraction
        if abs(total - 1.0) > 1e-6:
            raise ConfigError(f"split fractions must sum to 1.0, got {total:.6f}")
        for name in ("train_fraction", "val_fraction", "test_fraction"):
            value = getattr(self, name)
            if not 0.0 < value < 1.0:
                raise ConfigError(f"split.{name} must lie strictly between 0 and 1, got {value}")


@dataclass(frozen=True)
class ModelConfig:
    backbone: str
    pretrained: bool
    image_size: int
    dropout: float

    def __post_init__(self) -> None:
        if self.image_size < 32:
            raise ConfigError(f"model.image_size must be at least 32, got {self.image_size}")
        if not 0.0 <= self.dropout < 1.0:
            raise ConfigError(f"model.dropout must lie in [0, 1), got {self.dropout}")


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    warmup_frozen_epochs: int
    label_smoothing: float
    num_workers: int
    early_stopping_patience: int

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ConfigError("training.epochs must be at least 1")
        if self.batch_size < 1:
            raise ConfigError("training.batch_size must be at least 1")
        if self.learning_rate <= 0:
            raise ConfigError("training.learning_rate must be positive")
        if self.warmup_frozen_epochs > self.epochs:
            raise ConfigError(
                "training.warmup_frozen_epochs cannot exceed training.epochs, "
                f"got {self.warmup_frozen_epochs} > {self.epochs}"
            )
        if not 0.0 <= self.label_smoothing < 1.0:
            raise ConfigError("training.label_smoothing must lie in [0, 1)")


@dataclass(frozen=True)
class EvaluationConfig:
    top_k: int
    calibration_bins: int
    abstain_threshold: float

    def __post_init__(self) -> None:
        if self.top_k < 1:
            raise ConfigError("evaluation.top_k must be at least 1")
        if self.calibration_bins < 2:
            raise ConfigError("evaluation.calibration_bins must be at least 2")
        if not 0.0 <= self.abstain_threshold <= 1.0:
            raise ConfigError("evaluation.abstain_threshold must lie in [0, 1]")


@dataclass(frozen=True)
class PathsConfig:
    data_dir: Path
    raw_dir: Path
    images_dir: Path
    artifacts_dir: Path


@dataclass(frozen=True)
class Config:
    ingest: IngestConfig
    split: SplitConfig
    model: ModelConfig
    training: TrainingConfig
    evaluation: EvaluationConfig
    paths: PathsConfig

    def with_overrides(self, **sections: Any) -> "Config":
        """Return a new Config with whole sections replaced.

        The original is never mutated, so a notebook can branch a config
        for an experiment without disturbing the loaded baseline.
        """
        unknown = set(sections) - set(self.__dataclass_fields__)
        if unknown:
            raise ConfigError(f"unknown config sections: {sorted(unknown)}")
        return replace(self, **sections)


def _require(mapping: Mapping[str, Any], section: str) -> Mapping[str, Any]:
    if section not in mapping:
        raise ConfigError(f"config is missing the required '{section}' section")
    value = mapping[section]
    if not isinstance(value, Mapping):
        raise ConfigError(f"config section '{section}' must be a mapping, got {type(value).__name__}")
    return value


def _build_section(cls: type, values: Mapping[str, Any], section: str) -> Any:
    expected = set(cls.__dataclass_fields__)
    provided = set(values)

    missing = expected - provided
    if missing:
        raise ConfigError(f"config section '{section}' is missing keys: {sorted(missing)}")

    unexpected = provided - expected
    if unexpected:
        raise ConfigError(f"config section '{section}' has unknown keys: {sorted(unexpected)}")

    return cls(**dict(values))


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> Config:
    """Load and validate configuration from a YAML file.

    Raises ConfigError with an actionable message if the file is missing,
    unparseable, or fails validation.
    """
    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError(f"config file not found: {config_path}")

    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"could not parse {config_path} as YAML: {exc}") from exc

    if not isinstance(raw, Mapping):
        raise ConfigError(f"{config_path} must contain a YAML mapping at the top level")

    # Report every missing section at once rather than one per run, and in a
    # stable order so the message does not depend on dict iteration.
    required = ("ingest", "split", "model", "training", "evaluation", "paths")
    absent = [section for section in required if section not in raw]
    if absent:
        raise ConfigError(
            f"{config_path} is missing the required section(s): {', '.join(absent)}"
        )

    ingest_raw = dict(_require(raw, "ingest"))
    licences = ingest_raw.get("allowed_licences")
    if isinstance(licences, list):
        ingest_raw["allowed_licences"] = tuple(licences)

    paths_raw = {key: Path(value) for key, value in _require(raw, "paths").items()}

    return Config(
        ingest=_build_section(IngestConfig, ingest_raw, "ingest"),
        split=_build_section(SplitConfig, _require(raw, "split"), "split"),
        model=_build_section(ModelConfig, _require(raw, "model"), "model"),
        training=_build_section(TrainingConfig, _require(raw, "training"), "training"),
        evaluation=_build_section(EvaluationConfig, _require(raw, "evaluation"), "evaluation"),
        paths=_build_section(PathsConfig, paths_raw, "paths"),
    )
