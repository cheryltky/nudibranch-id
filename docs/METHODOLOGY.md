# Methodology

Design decisions, validation and full results for the nudibranch classifier.
The short version is in the [README](../README.md).

## 1. Photos cluster within observations, so a random split leaks

An iNaturalist *observation* is one encounter with one animal. A diver
photographing a nudibranch typically uploads several frames from that single
encounter, seconds apart, from nearly the same angle. Measured on the real
data, there are **1.76 photos per observation**.

A naive photo-level split scatters those near-duplicates across train and
test. The model memorises an individual animal and is then tested on almost
the same photograph. Accuracy goes up and the measurement becomes worthless.

Every photo from one observation therefore lands in exactly one split. The
guarantee is enforced in [`splits.py`](../src/nudibranch/data/splits.py) and is
checkable at runtime via `assert_no_leakage`, which both training scripts call
before a single epoch runs.

![Photos per observation](../assets/photos-per-observation.png)

## 2. Citizen science data is long tailed

Conspicuous, shallow-water, brightly coloured species are photographed far
more than cryptic ones. Plain accuracy rewards a model that learns only the
common species, so evaluation reports **macro-F1** alongside accuracy, and
training weights the loss by inverse class frequency.

## 3. Confidence has to be honest, because the app shows it to a human

The app displays a percentage to someone deciding whether to trust an
identification. An uncalibrated network's confidence is not a probability, so
the number would be misleading rather than merely imprecise.

Temperature scaling fits a single scalar on the validation split to correct
this. It cannot change which class ranks highest, so accuracy is untouched
while the reported confidence becomes meaningful. Below a configurable
threshold the app declines to identify rather than presenting its best guess
as an answer.

## 4. With this little data, a frozen foundation model beats fine-tuning

The smoke config has 198 training photos across 5 species, not enough to
fine-tune a network without overfitting or relearning generic visual features
a much larger dataset already taught another model. `config/smoke.yaml` uses a
frozen [DINOv2](https://arxiv.org/abs/2304.07193) backbone
(`vit_small_patch14_dinov2.lvd142m`) with only a linear head trained on top;
`warmup_frozen_epochs` equals `epochs`, so the backbone is never unfrozen.

That took top-1 accuracy on this split from 0.774 (fine-tuned resnet18) to
1.000, verified against a shuffled-label control to rule out a split leak,
while training in seconds rather than minutes.

## Full results (smoke configuration)

5 species, 198 training photos, frozen DINOv2 backbone with a linear head
trained for up to 8 epochs (early-stopped at 7).

| Metric | Value |
|---|---|
| Top-1 accuracy | 1.000 |
| Top-3 accuracy | 1.000 |
| Macro-F1 | 1.000 |
| Calibration error before scaling | 0.146 |
| Calibration error after scaling | **0.022** |
| Fitted temperature | 0.356 |

The abstain threshold trades coverage for reliability, though with every test
prediction correct there is no accuracy left for it to trade against:

| Threshold | Photos answered | Accuracy on those |
|---|---|---|
| 0.00 | 100.0% | 1.000 |
| 0.45 (configured) | 100.0% | 1.000 |
| 0.75 | 98.1% | 1.000 |
| 0.90 | 92.5% | 1.000 |

![Calibration before and after temperature scaling](../assets/calibration.png)

### Validation

The test split is **53 photos** across 5 visually distinct species, a low
bar. A held-out validation check and a shuffled-label control (fitting the
same head on permuted labels lands at chance, close to 0.20 for five balanced
classes) rule out a split leak as the explanation, but a perfect score on an
easy split is a property of the split's difficulty as much as the model. The
full configuration trains on 40 species, several of which look genuinely
similar. Re-running the notebooks retrains from scratch, so exact figures vary
run to run.

## Notebooks

| Notebook | What it covers |
|---|---|
| [`01_data_exploration.ipynb`](../notebooks/01_data_exploration.ipynb) | The photos-per-observation leakage problem, class balance, licensing, what the images look like |
| [`02_train_model.ipynb`](../notebooks/02_train_model.ipynb) | Verifying the split is clean, class weights, training curves, fitting and saving the calibration temperature |
| [`03_evaluate_model.ipynb`](../notebooks/03_evaluate_model.ipynb) | Accuracy and macro-F1 on the held-out test split, which species struggle and why, calibration, the abstain threshold trade-off |

All three are executed against [`config/smoke.yaml`](../config/smoke.yaml), so
the published numbers are reproducible on a laptop in a couple of minutes.

## Tests

110 tests, 96% statement coverage.
[`test_splits.py`](../tests/test_splits.py) proves the leakage guarantee
directly rather than inferring it from accuracy, and
[`test_calibration.py`](../tests/test_calibration.py) checks the calibration
maths against constructed distributions. The API client tests inject a fake
clock, so rate limiting and exponential backoff are asserted on the delays
requested rather than by sleeping.
