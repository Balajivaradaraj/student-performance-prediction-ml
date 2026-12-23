"""Local Flask dashboard and JSON/CSV inference API."""
import csv
import io
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, render_template, request
from schema import MODES, fields_for, validate

ROOT = Path(__file__).resolve().parent
MAX_ROWS = 500


def create_app():
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 512 * 1024
    metrics = json.loads((ROOT / "models/metrics.json").read_text())
    models = {mode: joblib.load(ROOT / f"models/{mode}.joblib") for mode in MODES}

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/config")
    def config():
        return jsonify({"modes": {m: {"name": MODES[m], "fields": fields_for(m)} for m in MODES}, "metrics": metrics})

    def predict_many(records, mode):
        columns = list(fields_for(mode))
        preds = np.clip(models[mode].predict(pd.DataFrame(records, columns=columns)), 0, 20)
        return [round(float(v), 2) for v in preds]

    @app.post("/api/predict")
    def predict():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify(error="Send a JSON object."), 400
        mode = data.get("mode")
        try:
            if not isinstance(mode, str) or mode not in MODES:
                raise ValueError("Choose either early or grades mode.")
            clean = validate(data.get("inputs"), mode)
            score = predict_many([clean], mode)[0]
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        return jsonify(mode=mode, predicted_grade=score, scale=20,
                       test_mae=metrics["modes"][mode]["test"]["mae"],
                       model=metrics["modes"][mode]["model"])

    @app.get("/api/sample/<mode>")
    def sample(mode):
        if mode not in MODES:
            return jsonify(error="Unknown prediction mode."), 404
        fields = fields_for(mode)
        out = io.StringIO()
        writer = csv.DictWriter(out, fieldnames=list(fields))
        writer.writeheader()
        writer.writerow({k: spec["default"] for k, spec in fields.items()})
        writer.writerow({k: ({"G1": 8, "G2": 9, "studytime": 1, "failures": 1}.get(k, spec["default"])) for k, spec in fields.items()})
        return Response(out.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="sample_{mode}.csv"'})

    @app.post("/api/batch")
    def batch():
        mode = request.form.get("mode")
        if mode not in MODES:
            return jsonify(error="Choose a prediction mode."), 400
        upload = request.files.get("file")
        if not upload or not upload.filename.lower().endswith(".csv"):
            return jsonify(error="Upload a CSV file."), 400
        try:
            contents = upload.read().decode("utf-8-sig")
            reader = csv.DictReader(io.StringIO(contents), strict=True)
            columns = list(fields_for(mode))
            if reader.fieldnames is None or len(reader.fieldnames) != len(set(reader.fieldnames)):
                raise ValueError("CSV must contain a unique header row.")
            missing = [c for c in columns if c not in reader.fieldnames]
            if missing:
                raise ValueError("Missing CSV columns: " + ", ".join(missing))
            rows = []
            for number, row in enumerate(reader, start=2):
                if len(rows) >= MAX_ROWS:
                    raise ValueError(f"Upload at most {MAX_ROWS} data rows.")
                if None in row:
                    raise ValueError(f"Row {number} has extra CSV values.")
                try:
                    rows.append(validate(row, mode, csv=True))
                except ValueError as exc:
                    raise ValueError(f"Row {number}: {exc}") from None
            if not rows:
                raise ValueError("CSV contains no student rows.")
            scores = predict_many(rows, mode)
        except (UnicodeDecodeError, csv.Error):
            return jsonify(error="Use a valid UTF-8 CSV file."), 400
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        # Only validated feature columns and numeric scores are returned. No names or arbitrary text.
        return jsonify(mode=mode, columns=columns, rows=[{**row, "predicted_grade": score} for row, score in zip(rows, scores)],
                       count=len(rows), test_mae=metrics["modes"][mode]["test"]["mae"])

    @app.errorhandler(413)
    def too_large(_):
        return jsonify(error="File is too large. Limit: 512 KB."), 413

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
