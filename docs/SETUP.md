# Setup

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

Then the full run, 40 species, and the app:

```bash
python scripts/fetch_data.py
python scripts/train.py
streamlit run app/streamlit_app.py
```

`fetch_data.py` is safe to re-run; existing images are left in place.

Run the tests:

```bash
pytest --cov=nudibranch
```

## Repository layout

```
nudibranch-id/
├── assets/                  charts used by the README
├── config/
│   ├── default.yaml         40 species, full training run
│   └── smoke.yaml           5 species, fast end-to-end check
├── docs/                    setup and methodology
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
├── notebooks/               01 exploration, 02 training, 03 evaluation
├── app/streamlit_app.py
├── scripts/                 fetch_data.py, train.py
└── tests/                   110 tests, 96% coverage
```
