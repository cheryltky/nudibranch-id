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

---

## Results

From the small verification run in [`config/smoke.yaml`](config/smoke.yaml) —
5 species, 198 training photos, 3 epochs — used to prove the pipeline works
end to end:

| Metric | Value |
|---|---|
| Top-1 accuracy | 0.811 |
| Top-3 accuracy | 0.962 |
| Macro-F1 | 0.802 |
| Calibration error before scaling | 0.377 |
| Calibration error after scaling | **0.209** |
| Fitted temperature | 0.506 |

The abstain threshold trades coverage for reliability:

| Threshold | Photos answered | Accuracy on those |
|---|---|---|
| 0.00 | 100.0% | 0.811 |
| 0.45 (configured) | 84.9% | 0.867 |
| 0.60 | 43.4% | 1.000 |

Two honest caveats. The test split here is **53 photos**, so every figure
carries a wide interval and none of it should be read as a serious result;
the full configuration trains on 40 species. And the fitted temperature is
**below 1**, meaning this model is *under*-confident rather than over-confident
— the opposite of the usual pattern, caused by label smoothing on an underfit
model. Calibration was worth doing precisely because the direction was not
what theory predicted.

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
