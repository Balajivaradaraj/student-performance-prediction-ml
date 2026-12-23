# Student Performance Prediction System (ML)
**GradeScope** is an end-to-end Python machine learning project that estimates a student's final mathematics grade (G3, from 0 to 20) using authentic historical UCI Student Performance data.

## What it includes
- Data ingestion and feature selection from a real, local CSV (no network needed to train).
- Two separately trained regression pipelines: study profile only, and study profile plus previous grades.
- Ridge regression, random forest and gradient boosting compared by five-fold cross-validation MAE.
- Independent 80/20 train/test split, a median-grade baseline and four evaluation metrics.
- A responsive Flask dashboard with individual predictions, batch CSV upload and CSV export, evaluation charts, and dataset documentation.
- Saved models, reproducible training code, REST-style JSON endpoints, and input validation tests.

## 1. Run on macOS (VS Code or Terminal)

Use Python **3.11 or 3.12**. Open this extracted project folder in VS Code, then open its Terminal. Run:

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:5000** in your browser. The trained model files are included, so retraining is optional. Stop the server with Ctrl+C.

If port 5000 is occupied (some Macs use it for AirPlay), run instead:

```bash
python -m flask --app app run --port 5050
```

Then open http://127.0.0.1:5050. This is a local development server; do not expose it to the public internet.

### Train from scratch
From the activated environment:

```bash
python train.py
python -m unittest discover -s tests -v
python app.py
```

Training replaces the two local model files and the metrics JSON. Restart the Flask process after retraining.
Only load trusted joblib files (joblib/pickle loading can execute code); retrain from the included dataset and source if in doubt.

## 2. Project architecture

```text
UCI math CSV (395 rows)
          |
          v
Feature selection + training/test split
          |
          v
Train-only scaling + one-hot encoding
          |
          v
5-fold CV: Ridge / Random Forest / Gradient Boosting
          |
          v
Selected models + holdout evaluation
          |
          v
Saved joblib pipelines + metrics JSON
          |
          v
Flask application --> JSON predictions + CSV batch predictions
          |
          v
HTML/CSS/JavaScript dashboard + charts
```

## 3. Model inputs

| Column | Description | Accepted values |
|---|---|---|
| studytime | Weekly study time | 1: under 2h; 2: 2–5h; 3: 5–10h; 4: over 10h |
| failures | Past class failures | 0–3 (3 represents the highest observed category) |
| schoolsup | Extra academic support from school | yes/no |
| famsup | Family educational support | yes/no |
| paid | Extra paid mathematics classes | yes/no |
| activities | Extracurricular activities | yes/no |
| internet | Internet access at home | yes/no |
| traveltime | Travel time to school | 1: under 15min; 2: 15–30min; 3: 30–60min; 4: over 60min |
| G1 | First period grade (grade-informed mode only) | 0–20, integer |
| G2 | Second period grade (grade-informed mode only) | 0–20, integer |

**Target:** G3 (final mathematics grade).
The study profile model uses the first eight variables; the grade-informed model additionally uses G1 and G2. No final grade is provided to either model. Cumulative absences, which may be unknown at prediction time, are excluded. Demographic and sensitive background fields are also excluded; this does not guarantee fairness or eliminate proxies.

## 4. Actual evaluation results

The fixed split uses 316 training rows and 79 held-out test rows (seed 42). Preprocessing is fitted separately within every cross-validation fold. Models are selected solely by training-set five-fold CV average MAE, refit on training data, and evaluated on the previously unseen holdout. This is a single split, not a guarantee of future results.

| Metric | Study profile (Ridge) | With grades (Gradient boosting) | Median baseline |
|---|---:|---:|---:|
| Held-out MAE (points) | 3.768 | 1.287 | 3.620 |
| Held-out RMSE (points) | 4.611 | 2.270 | 4.534 |
| Held-out R² | -0.037 | 0.749 | -0.003 |
| Within ±2 grade points | 27.8% | 81.0% | 39.2% |

- **MAE:** average absolute distance from the actual final grade, in grade points.
- **RMSE:** prediction error measure that penalizes larger errors more heavily.
- **R²:** fraction of variance explained relative to the test-set mean; it can be negative.
- **Within ±2 points:** fraction of held-out predictions within two points of the observed grade.

The grade-informed model is substantially more useful in this test. The study-profile-only model performs worse than the median baseline; it is included to demonstrate the importance of prior grades and the limitations of prediction without them. Avoid claiming percentage accuracy for R².

## 5. Dashboard usage

1. Select **With previous grades** if both previous period grades are known. Otherwise choose **Study profile** for an exploratory estimate.
2. Enter student profile data, then click **Predict final grade**.
3. Review the estimate, grade scale, selected algorithm, and held-out MAE. Export a CSV if needed.
4. For multiple anonymous rows, open **Batch predictions**, download the example template, fill it in, then upload and export results.
5. Explore **Model analytics** for CV model comparison and actual-versus-predicted chart. Open **Dataset** for the grade distribution and feature documentation.

## 6. API example

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"mode":"grades","inputs":{"studytime":2,"failures":0,"schoolsup":"no","famsup":"yes","paid":"no","activities":"yes","internet":"yes","traveltime":1,"G1":13,"G2":14}}'
```

| Endpoint | Description |
|---|---|
| GET / | Frontend dashboard |
| GET /api/config | Input schemas, metrics and model info |
| POST /api/predict | JSON individual prediction |
| GET /api/sample/early or /api/sample/grades | Download a matching CSV template |
| POST /api/batch | Multipart form data: mode and file; returns JSON predictions |

Invalid inputs return HTTP 400 with an error message. Uploads are limited to 512 KB and 500 records. Student data is processed in memory, not stored by the app. Only validated feature values and predicted scores are returned, with no student name fields.

## 7. Project files

```text
student-performance-ml/
├── app.py                 # Flask dashboard and prediction API
├── train.py               # Reproducible training and evaluation
├── schema.py              # Input definitions and validation
├── requirements.txt
├── data/
│   ├── student-mat.csv    # UCI training data
│   ├── original-data-dictionary.txt
│   └── README.md          # Dataset citation and license
├── models/
│   ├── early.joblib
│   ├── grades.joblib
│   └── metrics.json       # Evaluation, CV comparisons, chart data
├── templates/index.html
├── static/
│   ├── style.css
│   └── app.js
├── tests/test_app.py      # Automated API tests
└── README.md
```

## Data source and limitations

Cortez, P. (2008). Student Performance [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T
The data are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
This project uses only the mathematics course to avoid overlap with Portuguese-language course participants. It is historical data from a small population in two Portuguese schools, not a dataset of current Indian college students. The grade-informed mode is intended after the second period; the profile-only mode is not validated as a prospective early-warning tool. Inputs associated with grades are not necessarily causal. Model results are uncertain and may be unfair or inaccurate for other populations. The project is for academic demonstration only, **not** admissions, grading, placement or consequential decisions about individual students.

## Suggested GitHub repository name

`student-performance-prediction-ml`

Tech stack: Python, Pandas, NumPy, scikit-learn, Flask, Joblib, HTML, CSS, JavaScript.

## 8. Standalone browser demo
The included `browser-demo/` is a static export of the **same fitted scikit-learn models** (not fabricated coefficients). It reproduces the fitted numeric scaling, one-hot encoding and regression parameters in JavaScript. All input and uploaded CSV contents in this demo are handled in the browser; no Python service is required. To run it locally, open `browser-demo/index.html` or serve the directory with:

```bash
python -m http.server 8000 --directory browser-demo
```

Visit http://127.0.0.1:8000. After changing the models, regenerate using `python export_demo.py`. The exporter supports the three candidate algorithm types. Browser inference was compared against the Python models for all 395 original records in each mode (maximum absolute difference below 1e-10 grade points). This confirms numerical parity, not out-of-sample generalization.

Browser dashboard screenshots are in `docs/`. The Python Flask endpoints and static demo were tested separately; the standalone demo does not use the Flask API.
