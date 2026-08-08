# Nudibranch species identification

Identifying nudibranchs from photographs, trained on research-grade citizen
science observations from iNaturalist.

Nudibranchs are sea slugs. There are thousands of described species, many
separable only by subtle differences in mantle pattern, gill arrangement and
rhinophore shape. Reef survey programmes depend heavily on volunteer divers,
and species-level identification is a real bottleneck in turning their
photographs into usable ecological data.

This repository contains the full pipeline: data ingestion from the
iNaturalist API, a leakage-free dataset construction, a fine-tuned image
classifier, an honest evaluation including confidence calibration, and a
Streamlit app.

---

## What this project is actually about

Fine-tuning an image classifier is not the interesting part. Three decisions
matter more, and each one is where a portfolio project usually goes wrong.

### 1. Photos cluster within observations, so a random split leaks

An iNaturalist *observation* is one encounter with one animal. A diver
photographing a nudibranch typically uploads several frames from that single
encounter, seconds apart, from nearly the same angle. Measured on the real
data, there are **1.76 photos per observation**.

A naive photo-level split scatters those near-duplicates across train and
test. The model memorises an individual animal and is then tested on almost
the same photograph. Accuracy goes up and the measurement becomes worthless.

Every photo from one observation therefore lands in exactly one split. The
guarantee is enforced in [`splits.py`](src/nudibranch/data/splits.py) and is
checkable at runtime via `assert_no_leakage`, which both training scripts call
before a single epoch runs.

### 2. Citizen science data is long tailed

Conspicuous, shallow-water, brightly coloured species are photographed far
more than cryptic ones. Plain accuracy rewards a model that learns only the
common species, so evaluation reports **macro-F1** alongside accuracy, and
training weights the loss by inverse class frequency.

### 3. Confidence has to be honest, because the app shows it to a human

The app displays a percentage to someone deciding whether to trust an
identification. An uncalibrated network's confidence is not a probability, so
the number would be misleading rather than merely imprecise.

Temperature scaling fits a single scalar on the validation split to correct
this. It cannot change which class ranks highest, so accuracy is untouched
while the reported confidence becomes meaningful. Below a configurable
threshold the app declines to identify rather than presenting its best guess
as an answer.

### 4. With this little data, a frozen foundation model beats fine-tuning

The smoke config has 198 training photos across 5 species — not enough to
fine-tune a network from scratch without either overfitting or wasting most
of its capacity relearning generic visual features a much larger dataset
already taught some other model. `config/smoke.yaml` uses a frozen
[DINOv2](https://arxiv.org/abs/2304.07193) backbone
(`vit_small_patch14_dinov2.lvd142m`) with only a linear head trained on top —
`warmup_frozen_epochs` equals `epochs`, so the backbone is never unfrozen.
That took top-1 accuracy on this split from 0.774 (fine-tuned resnet18) to
1.000, verified against a shuffled-label control to rule out a split leak,
while training in seconds rather than minutes: a frugal-AI trade that reuses
someone else's expensive pretraining instead of paying for gradient updates
through a network this data can't really support fine-tuning.

This is a low-data-regime result, not a general claim. `config/default.yaml`
still fine-tunes `convnext_tiny` end to end, deliberately unchanged — with up
to 16,000 photos across 40 species, some genuinely similar to each other,
full fine-tuning has more capacity to learn nudibranch-specific
discriminating detail, and more data narrows exactly the sample-efficiency
gap that makes the frozen approach win here. Which one actually performs
better at that scale is untested.

---

## Notebooks

Outputs are committed, so these read on GitHub as a finished analysis —
tables and charts already rendered, nothing to run:

| Notebook | What it covers |
|---|---|
| [`01_data_exploration.ipynb`](notebooks/01_data_exploration.ipynb) | The photos-per-observation leakage problem, class balance, licensing, what the images actually look like |
| [`02_train_model.ipynb`](notebooks/02_train_model.ipynb) | Verifying the split is clean, class weights, training curves, fitting and saving the calibration temperature |
| [`03_evaluate_model.ipynb`](notebooks/03_evaluate_model.ipynb) | Accuracy and macro-F1 on the held-out test split, which species struggle and why, calibration, the abstain threshold trade-off |

All three are executed against [`config/smoke.yaml`](config/smoke.yaml), the
same small verification run summarised below, so the published numbers are
reproducible from a laptop in a couple of minutes without pulling data from
iNaturalist first.

## Results

From the small verification run in [`config/smoke.yaml`](config/smoke.yaml) —
5 species, 198 training photos, frozen DINOv2 backbone with a linear head
trained for up to 8 epochs (early-stopped at 7) — used to prove the pipeline
works end to end:

| Metric | Value |
|---|---|
| Top-1 accuracy | 1.000 |
| Top-3 accuracy | 1.000 |
| Macro-F1 | 1.000 |
| Calibration error before scaling | 0.146 |
| Calibration error after scaling | **0.022** |
| Fitted temperature | 0.356 |

The abstain threshold trades coverage for reliability — though with every
test prediction correct, there's no accuracy left for it to trade against:

| Threshold | Photos answered | Accuracy on those |
|---|---|---|
| 0.00 | 100.0% | 1.000 |
| 0.45 (configured) | 100.0% | 1.000 |
| 0.75 | 98.1% | 1.000 |
| 0.90 | 92.5% | 1.000 |

Honest caveats. The test split here is **53 photos** across 5 visually
distinct species — a low bar, and not the same claim as "this model performs
well" in general; the full configuration trains on 40 species, several of
which look genuinely similar to each other. A held-out validation check and
a shuffled-label control (fit the same head on permuted labels, which lands
at chance — close to 0.20 for five balanced classes) rule out a split leak
as the explanation, but a perfect score on an easy split is still a property
of the split's difficulty as much as the model. See [decision
4](#4-with-this-little-data-a-frozen-foundation-model-beats-fine-tuning)
above for what this result does and doesn't generalise to. Re-running the
notebooks retrains from scratch, so exact figures will vary run to run.

---

## Running it

Requires Python 3.11 or newer. Training uses Apple Silicon MPS or CUDA
automatically, falling back to CPU.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e .
```

Verify the whole pipeline in a few minutes on the small config:

```bash
python scripts/fetch_data.py --config config/smoke.yaml
python scripts/train.py --config config/smoke.yaml
```

Then the real thing, 40 species:

```bash
python scripts/fetch_data.py
python scripts/train.py
streamlit run app/streamlit_app.py
```

`fetch_data.py` is safe to re-run; existing images are left in place.

---

## Repository layout

```
nudibranch-id/
├── config/
│   ├── default.yaml         40 species, full training run
│   └── smoke.yaml           5 species, fast end-to-end check
├── src/nudibranch/
│   ├── config.py            typed, validated, immutable configuration
│   ├── ingest/
│   │   ├── client.py        rate-limited iNaturalist client with retries
│   │   ├── observations.py  API responses into typed records
│   │   └── images.py        downloads plus the attribution manifest
│   ├── data/
│   │   ├── splits.py        observation-grouped, leakage-free splitting
│   │   └── datasets.py      dataset, transforms, class weights
│   ├── modelling/
│   │   ├── model.py         backbone, device selection, checkpointing
│   │   ├── train.py         frozen warmup, early stopping
│   │   └── predict.py       calibrated inference with abstention
│   └── evaluation/
│       ├── metrics.py       top-k, macro-F1, confusion pairs
│       └── calibration.py   ECE, reliability bins, temperature scaling
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_train_model.ipynb
│   └── 03_evaluate_model.ipynb
├── app/streamlit_app.py
├── scripts/
│   ├── fetch_data.py
│   └── train.py
└── tests/                   110 tests, 96% coverage
```

---

## Tests

```bash
pytest --cov=nudibranch
```

110 tests, 96% statement coverage. The tests worth reading are
[`test_splits.py`](tests/test_splits.py), which proves the leakage guarantee
directly rather than inferring it from accuracy, and
[`test_calibration.py`](tests/test_calibration.py), which checks the
calibration maths against constructed distributions.

The API client tests inject a fake clock, so rate limiting and exponential
backoff are asserted on the delays requested rather than by sleeping.

---

## Known limitations

- **Closed-set.** The model has no way to say "this is a species I have never
  seen". Anything outside its training vocabulary is forced into the nearest
  class it knows. This is the most significant open limitation, and the
  abstain threshold only partly mitigates it.
- **Geographically narrow.** Trained on Australian observations. Performance
  elsewhere will be worse.
- **Photographer bias.** Citizen science photos are taken in good conditions
  of conspicuous animals. Performance on murky, distant or poorly lit images
  will not match the reported figures.
- **Some species genuinely cannot be separated from a photograph**, requiring
  dissection or sequencing. No model fixes that.

---

## Data and licensing

Photographs come from iNaturalist contributors under Creative Commons
licences and remain the property of their photographers. Only reusable
licences are collected; anything all-rights-reserved is skipped at ingestion.

The repository ships the **manifest**, not the images. Every photo's licence
and attribution is recorded in `data/raw/photos.csv`, which makes the dataset
fully reproducible without redistributing other people's work. Images are
gitignored.

Code in this repository is MIT licensed. The data is not mine to license.
