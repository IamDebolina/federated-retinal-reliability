# Federated Retinal Reliability

Put in a retinal photo and a team of agents checks it, grades it, looks again when it is unsure, and gives you the output: a diabetic retinopathy grade, or "send to a clinician". The models are trained across simulated hospitals with federated learning.

> Every output is a **research prediction, not a diagnosis**.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/iamdebolina/federated-retinal-reliability/blob/HEAD/notebooks/run_all.ipynb)

## The agentic loop

```mermaid
flowchart TD
    P[Your picture] --> Q[Quality agent: is it usable?]
    Q --> G[Grader: which grade, how sure?]
    G --> D{Reliability agent: good enough?}
    D -- picture problem --> E[Tool: enhance the picture] --> Q
    D -- unsure --> V[Tool: look from 8 angles] --> D
    D -- still unsure --> S[Tool: ask the second federated model] --> D
    D -- yes --> A[Output: accepted grade]
    D -- no tool left --> C[Output: send to a clinician]
    A --> M[Audit agent: record, watch for drift]
    C --> M
    M -- drift: watch or hold the site --> D
```

- **It chooses its next step** from the problem it found. Each tool is used at most once per picture, so the loop always ends.
- **It learns from the stream, not from one picture.** When the audit agent sees drift, a watched site has every grade double-checked, and a held site refers everything until a person approves a new policy.
- **It follows rules, not an LLM.** Its limits are chosen on validation images. That makes every decision repeatable and explainable.

## Run it (Google Colab)

**Once, before the first run**

1. On Kaggle, accept the rules of [APTOS 2019](https://www.kaggle.com/c/aptos2019-blindness-detection/rules).
2. In Colab, open the key icon on the left and save your Kaggle token as a secret named `KAGGLE_API_TOKEN`.

**Every run**

1. Select the **Open in Colab** button above.
2. Choose **Runtime > Change runtime type > T4 GPU**, then **Save**.
3. Choose **Runtime > Run all**, and allow access to Google Drive and to the secret.
4. Keep the tab open. If Colab disconnects, choose **Run all** again: it continues where it stopped.

**The system cannot examine pictures until this has finished once**, because the model has to be trained first. The last cells then show the agents working on sample pictures and let you upload your own.

`PROFILE = "full"` uses every image and gives the results to report. It can take several Colab sessions. Change it to `"quick"` for a shorter run on about 10,000 images with preliminary scores.

## Where the results are

In Google Drive, under `federated_retinal_reliability/quick` or `/full`:

| File or folder | What it is |
|---|---|
| `report.html` | All results on one page |
| `paper/` | Every comparison figure (PNG and PDF) and table (CSV and LaTeX) |
| `sample_images/` | A few test images to try in the dashboard |
| `dashboard_bundle.zip` | What the dashboard needs on your laptop |
| `mlflow.db` | Training curves for MLflow |

To make the folder simpler after a run has finished, open [`notebooks/tidy_drive.ipynb`](https://colab.research.google.com/github/iamdebolina/federated-retinal-reliability/blob/HEAD/notebooks/tidy_drive.ipynb). It copies the results to one easy folder, lists the files that are no longer needed and removes them only if you type `yes`.

### Comparisons for a paper

| Question | Compared | Files in `paper/` |
|---|---|---|
| Does federated training match central training? | Central baseline, FedAvg, FedProx, on Sites A to C and on held-out Site D | `figure1`, `figure2`, `figure5`, `table2` |
| Is the confidence honest? | Before and after temperature scaling | `figure3`, `table3` |
| Does abstaining help? | No abstention, confidence only, all checks | `figure4`, `table4` |
| Does the agentic loop help? | One look, full loop, and the loop with each tool removed | `figure8`, `table7` |
| Do the agents handle a change? | Model only, fixed threshold, all checks, monitoring, full agentic loop, on the same images before and after a simulated camera change | `figure7`, `table5` |
| What if a different error is allowed? | Confidence only, all checks and the agentic loop at limits of 10, 15 (main), 20, 25 and 30% | `figure9`, `table8`, `table9` |
| Is drift noticed? | Unchanged images, simulated camera change, Site D | `figure6`, `table6` |

The 15% limit is the main result. The other limits were added after a first quick run in which 15% could not be met, so say that when you report them, and report all of them. Every threshold is chosen on validation images only.

Report wrong answers and coverage together: an agent that refers more cases makes fewer mistakes partly because it answers less.

### Research paper figures

`research_figures/` draws three journal-style figures from a finished run: coverage against selective risk, the contribution of each agentic component, and reliability under distribution shift. Open [`notebooks/paper_figures.ipynb`](https://colab.research.google.com/github/iamdebolina/federated-retinal-reliability/blob/HEAD/notebooks/paper_figures.ipynb) in Colab, or run:

```
python -m research_figures.collect   # one row per test image, with the saved models and limits
python -m research_figures.draw      # PNG (300 dpi), PDF, SVG, captions.md and the numbers
```

Nothing is trained or tuned, and the original results stay as they are. `collect` stops if its totals differ from `evaluation/final.json`. Intervals resample patients within one training run, so they do not show the variation between seeds. If the agentic workflow accepted no image, figures 2 and 3 are not drawn.

## Dashboard

The notebook opens it from Colab. Its first page, **Eye photo check**, is for everyone: add a photo and read the result in plain words. The menu at the top left opens the pages for specialists: several pictures with every step, the clinician queue, results, monitoring and policies. To run it on Windows instead:

1. Install [Python](https://www.python.org/downloads/) 3.11 or newer.
2. On this GitHub page choose **Code > Download ZIP**, and unzip it.
3. Put `dashboard_bundle.zip` from Google Drive into that folder.
4. Double-click `run_dashboard.bat`. If Windows shows a blue warning, choose **More info > Run anyway**. The first start installs packages and takes several minutes. Keep the black window open while you use the app.

On Mac or Linux: `pip install -r requirements-app.txt`, unzip the bundle into `outputs/`, then `streamlit run dashboard/app.py`.

To use the API as well, run `uvicorn api.main:app` and open http://127.0.0.1:8000/docs. Set `FRR_API_URL=http://127.0.0.1:8000` to make the dashboard use it. `docker compose up` starts both. The API has no login, so do not expose it to a network.

## How it works

1. **Sites.** EyePACS patients are divided over Sites A, B and C with different class mixes. APTOS 2019 is Site D.
2. **Grader.** EfficientNet-B0, pretrained on ImageNet, five grades.
3. **Federated training.** Flower runs FedAvg and FedProx. The one with the best validation QWK is used from then on.
4. **Calibration.** One temperature value makes confidence match accuracy.
5. **Abstention.** The threshold accepts as many images as possible while the error among accepted cases stays under 15%, tested with a 95% upper bound. If no threshold can do that, every image is referred.
6. **Agentic loop.** The case agent described above. Its two thresholds are chosen together on validation images, for the most accepted cases within the same 15% limit.
7. **Monitoring.** Each site is compared with its reference data. Critical drift puts the site on hold, and labelled images are used to propose a recalibrated policy. **A person must approve it** before it takes effect.
8. **Dashboard and API.**

### Which images are used for what

Both eyes of a patient always stay in the same site and split.

| Split | Share of A, B, C | Used for |
|---|---|---|
| `train` | 50% | Training |
| `val` | 10% | Best round, and FedAvg or FedProx |
| `calib` | 10% | Temperature and disagreement limit |
| `policy` | 8% | Abstention threshold, novelty limit, loop limits, drift reference |
| `stream` | 15% | Drift and recalibration |
| `test` | 7% | Final test and orchestrator comparison |

Site D is opened only by the final test, after every setting is fixed.

## Limits

- The hospitals and the camera change are simulated. The change is mostly a colour and brightness shift, which is what the enhancement tool corrects, so expect less benefit from other kinds of change.
- The loop is validated on Sites A, B and C. On a new kind of image it can accept wrong grades, so read its Site D row in `table7` first.
- The heatmap is a rough hint of where the model looked. It does not mark lesions.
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
| `agents/` | Case agent (the loop), its tools, and the quality, audit and reliability agents |
| `monitoring/` | Metrics, drift detection, camera-change simulation |
| `experiments/` | Evaluation, orchestrator comparison, figures, tables, report |
| `research_figures/` | Figures for the research paper, separate from training |
| `api/`, `dashboard/` | FastAPI and Streamlit |

`python pipeline.py all --profile quick` runs everything without the notebook. `--redo` repeats a stage and everything after it. `python examine.py photo.jpg` examines a picture from the command line.

Tests: `pip install -r requirements.txt`, then `pytest`. `pytest -m slow` runs the whole notebook on generated images.
