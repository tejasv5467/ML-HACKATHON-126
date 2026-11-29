# PathSnap — GPS Map Matching

PathSnap matches noisy GPS observations to directed road segments. The repository includes data preparation and candidate features, five baseline classifiers, Bayesian tuning, a directed HMM/Viterbi decoder, FastAPI endpoints, Folium maps, and browser dashboards.

## Data and evaluation rules

Raw data is not stored in this repository. Place the organiser-provided files locally under `data/` using this layout:

```text
data/
  train/<trip_id>/<trip_id>.(track|nodes|arcs|route)
  student_test/<trip_id>/<trip_id>.(track|nodes|arcs|route)
  evaluator_test/<trip_id>/<trip_id>.(track|nodes|arcs|route)
```

The `.track`, `.nodes`, `.arcs`, and `.route` files are whitespace-delimited and have no headers. Keep evaluator data separate. Never use evaluator trips or labels for training, tuning, model selection, or development. Do not commit raw data, evaluator labels, credentials, or local caches.

Reference-route labels used in development are nearest-reference-segment proxies, not verified pointwise GPS ground truth. Read the technical notes and report metrics with that limitation in mind.

## Setup

Python 3.10 or newer is recommended. From the repository root on Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install --upgrade pip
py -m pip install -r requirements.txt
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Prepare and train

Run only when the approved `data/train` and `data/student_test` partitions are present:

```bash
python -u pathsnap_real_training.py prepare
python -u pathsnap_real_training.py train
python -u pathsnap_real_tune.py
python -u pathsnap_real_hmm.py
```

Preparation writes local feature caches under `data/processed/`; training and tuning write model artifacts and development results. The committed tuned model is provided for inference, so deployment does not require retraining. Do not overwrite the frozen model unless intentionally reproducing development experiments with the permitted partitions.

To inspect the recorded work, open `notebooks/01_EDA.ipynb` and `notebooks/02_Model_Training.ipynb`. The EDA notebook requires the local development data and does not create synthetic replacement findings.

## Run the student-testing API

With the permitted `data/student_test` files in place:

```bash
python -m uvicorn pathsnap_real_api:app --host 0.0.0.0 --port 8002
```

Useful endpoints are `/`, `/trips`, `/predict/{trip_id}`, `/map/{trip_id}`, `/ui`, and `/docs`.

The separate evaluator API reads `data/evaluator_test` and runs on port 8003. Start it only for an authorised evaluation:

```bash
python -m uvicorn pathsnap_evaluator_api:app --host 0.0.0.0 --port 8003
```

Keep both unauthenticated APIs on a trusted local network; they are not intended for public internet deployment.

## Two-laptop dashboard

On the dashboard laptop, place `pathsnap_combined_ui.html` in a folder and start a local server there:

```bash
python -m http.server 8083 --bind 127.0.0.1
```

Open `http://localhost:8083/pathsnap_combined_ui.html`. Enter the model-server laptop's current LAN address and port 8002 for student testing. Use evaluator mode only during an authorised evaluation.

## Tests

Run the data-preparation, decoder, API, and training-contract checks with:

```bash
python -m pytest tests -q
```

API smoke tests that call a live server require that server to be running; see `docs/charan_hmm_deployment_verification.md`.

## Repository map

- `pathsnap_real_training.py`, `pathsnap_real_tune.py`: preparation, five-model comparison, and Bayesian tuning.
- `src/preprocessing/`, `src/features/`: supporting preprocessing and feature utilities.
- `pathsnap_real_hmm.py`: directed sequence decoder and development evaluation.
- `pathsnap_real_api.py`, `pathsnap_evaluator_api.py`: separate student and evaluator APIs.
- `pathsnap_real_map.py`, `pathsnap_*_ui.html`: maps and dashboards.
- `artifacts/`: frozen model files and configurations.
- `results/`: recorded development metrics, plots, and decoder configuration.
- `notebooks/`: EDA and model-result review notebooks.
- `tests/`: synthetic unit checks and API smoke checks.

See `docs/model-training.md` for the training and tuning details and `docs/charan_hmm_deployment_verification.md` for deployment checks.
