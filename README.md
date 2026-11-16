# Can a photo tell you which nudibranch you saw?

![Cover](assets/cover.png)

An image classifier that identifies Australian nudibranch species from diver
photographs, with confidence scores calibrated so a person can trust them.

## Project background

Nudibranchs are sea slugs. Thousands of species exist, many separable only by
subtle differences in mantle pattern, gills and rhinophores. Reef survey
programmes rely on volunteer divers, and species-level identification is the
bottleneck in turning their photographs into usable ecological data.

This project builds the full pipeline from research-grade
[iNaturalist](https://www.inaturalist.org) observations to a Streamlit app,
and covers three areas:

- **Honest evaluation:** a train/test split that cannot leak near-duplicate photos
- **Model choice:** a frozen foundation model versus fine-tuning on little data
- **Trustworthy confidence:** calibration and an abstain option for uncertain photos

Links to the technical work:

- Data ingestion and leakage-free splits: [src/nudibranch/data/splits.py](src/nudibranch/data/splits.py)
- Exploration: [notebooks/01_data_exploration.ipynb](notebooks/01_data_exploration.ipynb)
- Training: [notebooks/02_train_model.ipynb](notebooks/02_train_model.ipynb)
- Evaluation: [notebooks/03_evaluate_model.ipynb](notebooks/03_evaluate_model.ipynb)
- App: [app/streamlit_app.py](app/streamlit_app.py)

## Data structure and initial checks

Photographs and metadata come from the iNaturalist API, restricted to
research-grade observations under reusable Creative Commons licences. One
observation is one encounter with one animal and holds **1.76 photos on
average**, so every split is grouped by observation. The full configuration
covers 40 species; the published verification run uses 5 species and 198
training photos.

![Photos per observation](assets/photos-per-observation.png)

## Executive summary

A frozen DINOv2 backbone with a linear head lifted top-1 accuracy on the
verification split **from 0.774 to 1.000** compared with a fine-tuned
ResNet-18, while training in seconds. Temperature scaling cut calibration
error **from 0.146 to 0.022**, so the confidence shown in the app behaves like
a probability. The test split is small and visually easy, so these results
prove the pipeline rather than the model's performance at full scale.

![Calibration before and after temperature scaling](assets/calibration.png)

## Insights deep dive

### Evaluation design

- **A random photo split would have inflated accuracy.** With 1.76 photos per
  observation, near-identical frames would land in both train and test.
  `assert_no_leakage` runs before training and is proven by
  [tests](tests/test_splits.py).
- **Accuracy alone would hide the rare species.** Citizen science data is long
  tailed, so evaluation reports macro-F1 and training weights the loss by
  inverse class frequency.

### Model choice

- **Reusing pretraining beat fine-tuning: 0.774 to 1.000 top-1.** With 198
  training photos, fine-tuning a full network overfits; a frozen DINOv2
  backbone needs only a linear head.
- **The result is not a leak.** A shuffled-label control lands at chance (about
  0.20 for five classes) and a held-out validation check agrees.

### Trustworthy confidence

- **Calibration error fell from 0.146 to 0.022** with a fitted temperature of
  0.356, without changing any prediction.
- **The app can decline to answer.** At a 0.90 threshold it answers 92.5% of
  test photos; the configured 0.45 threshold answers all of them.

## Recommendations

For reef survey programmes and citizen science platforms:

- Volunteer photos cluster by encounter. **Group by observation before any
  model evaluation, or reported accuracy is unreliable.**
- Labelled data is scarce per species. **Start from a frozen foundation model
  before investing in fine-tuning.**
- People act on the confidence number. **Calibrate it and let the model
  abstain, routing low-confidence photos to an expert.**

## Assumptions and caveats

- **Small, easy test split:** 53 photos across 5 distinct species. The full
  40-species run includes look-alike species and will score lower.
- **Closed set:** a species outside the training list is forced into the
  nearest known class; abstention only partly mitigates this.
- **Australian observations only**, taken by photographers in good conditions.
  Murky, distant or poorly lit photos will perform worse.
- Some species cannot be separated from a photograph at all and need
  dissection or sequencing.
- Re-running the notebooks retrains from scratch, so figures vary slightly.

## Technical detail

- How to run it: [docs/SETUP.md](docs/SETUP.md)
- Design decisions, full results and tests: [docs/METHODOLOGY.md](docs/METHODOLOGY.md)
- 110 tests, 96% statement coverage

## Data and licensing

Photographs belong to their iNaturalist contributors under Creative Commons
licences; all-rights-reserved images are skipped at ingestion. The repository
ships the attribution manifest (`data/raw/photos.csv`), not the images. Code is
MIT licensed.
