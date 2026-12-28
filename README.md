# Federated Retinal Reliability

A research system that grades diabetic retinopathy across simulated hospitals, knows when it is unsure, and notices when the images change.

> Every output is a **research prediction, not a diagnosis**.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/iamdebolina/federated-retinal-reliability/blob/claude/project-thread-ymucpe/notebooks/run_all.ipynb)

## Run it (Google Colab)

**Once, before the first run**

1. On Kaggle, accept the rules of [APTOS 2019](https://www.kaggle.com/c/aptos2019-blindness-detection/rules).
2. In Colab, open the key icon on the left and save your Kaggle token as a secret named `KAGGLE_API_TOKEN`.

**Every run**

1. Select the **Open in Colab** button above.
2. Choose **Runtime > Change runtime type > T4 GPU**, then **Save**.
3. Choose **Runtime > Run all**, and allow access to Google Drive and to the secret.
4. Keep the tab open. If Colab disconnects, choose **Run all** again: it continues where it stopped.

Start with `PROFILE = "quick"` (about 10,000 images, preliminary scores). When that works, change it to `"full"` for the results you report.

## Where the results are

In Google Drive, under `federated_retinal_reliability/quick` or `/full`:

| File or folder | What it is |
|---|---|
| `report.html` | All results on one page |
| `paper/` | Every comparison figure (PNG and PDF) and table (CSV and LaTeX) |
| `sample_images/` | A few test images to try in the dashboard |
| `dashboard_bundle.zip` | What the dashboard needs on your laptop |
| `mlflow.db` | Training curves for MLflow |

### Comparisons for a paper

| Question | Compared | Files in `paper/` |
|---|---|---|
| Does federated training match central training? | Central baseline, FedAvg, FedProx, on Sites A to C and on held-out Site D | `figure1`, `figure2`, `figure5`, `table2` |
| Is the confidence honest? | Before and after temperature scaling | `figure3`, `table3` |
| Does abstaining help? | No abstention, confidence only, all checks | `figure4`, `table4` |
| Does the agent help? | Model only, fixed threshold, all checks, full orchestrator, on the same images before and after a simulated camera change | `figure7`, `table5` |
| Is drift noticed? | Unchanged images, simulated camera change, Site D | `figure6`, `table6` |

Report wrong answers and coverage together: an agent that refers more cases makes fewer mistakes partly because it answers less.

## Dashboard

The last notebook step opens it from Colab. To run it on Windows instead:

1. Install [Python](https://www.python.org/downloads/) 3.11 or newer.
2. On this GitHub page choose **Code > Download ZIP**, and unzip it.
3. Put `dashboard_bundle.zip` from Google Drive into that folder.
4. Double-click `run_dashboard.bat`. The first start installs packages and takes several minutes.

On Mac or Linux: `pip install -r requirements-app.txt`, unzip the bundle into `outputs/`, then `streamlit run dashboard/app.py`.

To use the API as well, run `uvicorn api.main:app` and open http://127.0.0.1:8000/docs. Set `FRR_API_URL=http://127.0.0.1:8000` to make the dashboard use it. `docker compose up` starts both. The API has no login, so do not expose it to a network.

## How it works

1. **Sites.** EyePACS patients are divided over Sites A, B and C with different class mixes. APTOS 2019 is Site D.
2. **Grader.** EfficientNet-B0, pretrained on ImageNet, five grades.
3. **Federated training.** Flower runs FedAvg and FedProx. The one with the best validation QWK is used from then on.
4. **Calibration.** One temperature value makes confidence match accuracy.
5. **Abstention.** The threshold accepts as many images as possible while the error among accepted cases stays under 15%, tested with a 95% upper bound. If no threshold can do that, every image is referred.
6. **Orchestrator.** Fixed rules, not an LLM. It accepts or refers each image and logs why.
7. **Monitoring.** Each site is compared with its reference data. Critical drift puts the site on hold, and labelled images are used to propose a recalibrated policy. **A person must approve it** before it takes effect.
8. **Dashboard and API.**

### Which images are used for what

Both eyes of a patient always stay in the same site and split.

| Split | Share of A, B, C | Used for |
|---|---|---|
| `train` | 50% | Training |
| `val` | 10% | Best round, and FedAvg or FedProx |
| `calib` | 10% | Temperature and disagreement limit |
| `policy` | 8% | Abstention threshold, novelty limit, drift reference |
| `stream` | 15% | Drift and recalibration |
| `test` | 7% | Final test and orchestrator comparison |

Site D is opened only by the final test, after every setting is fixed.

## Limits

- The hospitals and the camera change are simulated.
- Images stay local during training, but model updates can leak information. There is no secure aggregation or differential privacy.
- Calibration pools model outputs and labels from the three sites on the server.
- Each model is trained once. For a paper, repeat with other seeds (`seed` in `configs/`) to show the variation.

## Code

| Folder | Contents |
|---|---|
| `preprocessing/` | Download, cleaning, quality measures, site split |
| `models/` | EfficientNet-B0, training, inference |
| `federated/` | Flower clients, server, FedAvg, FedProx |
| `reliability/` | Calibration, uncertainty, abstention, policies, orchestrator |
| `agents/` | Site QC, audit and reliability agents |
| `monitoring/` | Metrics, drift detection, camera-change simulation |
| `experiments/` | Evaluation, orchestrator comparison, figures, tables, report |
| `api/`, `dashboard/` | FastAPI and Streamlit |

`python pipeline.py all --profile quick` runs everything without the notebook. `--redo` repeats a stage and everything after it.

Tests: `pip install -r requirements.txt`, then `pytest`. `pytest -m slow` runs the whole notebook on generated images.
