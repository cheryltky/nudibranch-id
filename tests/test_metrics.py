"""Tests for evaluation metrics."""

from __future__ import annotations

import numpy as np
import pytest

from nudibranch.evaluation.metrics import (
    evaluate,
    per_class_metrics,
    top_confusions,
    top_k_accuracy,
)

CLASSES = ("Species a", "Species b", "Species c")


def test_top_1_accuracy_matches_argmax():
    probabilities = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.3, 0.3, 0.4]])
    labels = np.array([0, 1, 0])

    assert top_k_accuracy(probabilities, labels, k=1) == pytest.approx(2 / 3)


def test_top_k_is_monotonic_in_k():
    rng = np.random.default_rng(0)
    probabilities = rng.dirichlet(np.ones(3), size=50)
    labels = rng.integers(0, 3, size=50)

    scores = [top_k_accuracy(probabilities, labels, k) for k in (1, 2, 3)]

    assert scores[0] <= scores[1] <= scores[2]
    assert scores[2] == pytest.approx(1.0)


def test_top_k_larger_than_class_count_is_clamped():
    probabilities = np.array([[0.6, 0.4]])
    labels = np.array([1])

    assert top_k_accuracy(probabilities, labels, k=99) == pytest.approx(1.0)


def test_top_k_rejects_invalid_k():
    with pytest.raises(ValueError, match="k must be at least 1"):
        top_k_accuracy(np.array([[0.5, 0.5]]), np.array([0]), k=0)


def test_perfect_predictions_give_f1_of_one():
    predictions = np.array([0, 1, 2])
    labels = np.array([0, 1, 2])

    for metric in per_class_metrics(predictions, labels, CLASSES):
        assert metric.f1 == pytest.approx(1.0)
        assert metric.support == 1


def test_class_never_predicted_has_zero_recall():
    predictions = np.array([0, 0, 0])
    labels = np.array([0, 1, 1])

    by_name = {m.class_name: m for m in per_class_metrics(predictions, labels, CLASSES)}

    assert by_name["Species b"].recall == pytest.approx(0.0)
    assert by_name["Species b"].support == 2
    # Absent from both predictions and labels, so precision and recall are
    # defined as zero rather than raising.
    assert by_name["Species c"].f1 == pytest.approx(0.0)


def test_macro_f1_ignores_classes_with_no_support():
    # Only classes 0 and 1 appear; class 2 should not drag the mean down.
    probabilities = np.array([[0.9, 0.05, 0.05], [0.05, 0.9, 0.05]])
    labels = np.array([0, 1])

    report = evaluate(probabilities, labels, CLASSES, top_k=2)

    assert report.macro_f1 == pytest.approx(1.0)
    assert report.accuracy == pytest.approx(1.0)


def test_confusions_are_ranked_by_frequency():
    predictions = np.array([1, 1, 1, 2])
    labels = np.array([0, 0, 0, 0])

    confusions = top_confusions(predictions, labels, CLASSES)

    assert confusions[0].true_class == "Species a"
    assert confusions[0].predicted_class == "Species b"
    assert confusions[0].count == 3
    assert confusions[1].count == 1


def test_correct_predictions_are_not_counted_as_confusions():
    predictions = np.array([0, 1, 2])
    labels = np.array([0, 1, 2])

    assert top_confusions(predictions, labels, CLASSES) == ()


def test_weakest_classes_are_returned_worst_first():
    probabilities = np.array(
        [[0.9, 0.05, 0.05], [0.9, 0.05, 0.05], [0.05, 0.05, 0.9]]
    )
    labels = np.array([0, 1, 2])

    weakest = evaluate(probabilities, labels, CLASSES, top_k=2).weakest_classes(limit=1)

    assert weakest[0].class_name == "Species b"


def test_shape_mismatches_are_rejected():
    with pytest.raises(ValueError, match="rows but there are"):
        evaluate(np.zeros((3, 3)), np.array([0, 1]), CLASSES)

    with pytest.raises(ValueError, match="columns but there are"):
        evaluate(np.zeros((2, 5)), np.array([0, 1]), CLASSES)


def test_out_of_range_labels_are_rejected():
    with pytest.raises(ValueError, match="outside the class range"):
        evaluate(np.zeros((2, 3)), np.array([0, 9]), CLASSES)
