"""Flask API for the Architectural Floorplan Parser.

Run:   python app.py
Check: curl http://127.0.0.1:5000/health
Use:   curl -X POST -F "image=@plan.png" http://127.0.0.1:5000/predict

This file reuses the pipeline in main.py. Importing main loads the YOLO and
segmentation models once, when the server starts.
"""
import os
import tempfile
import uuid

import numpy as np
from flask import Flask, jsonify, request

import main  # loads seg_model and yolo_model once

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB upload limit

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg"}
RESULTS_ROOT = "api_results"


def to_python(value):
    """Convert NumPy types to plain Python so jsonify can serialize them."""
    if isinstance(value, dict):
        return {k: to_python(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_python(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


@app.get("/health")
def health():
    return jsonify({"status": "ok", "models_loaded": True})


@app.post("/predict")
def predict():
    if "image" not in request.files:
        return jsonify({"error": "Send a floor-plan image in the 'image' form field."}), 400

    upload = request.files["image"]
    extension = os.path.splitext(upload.filename or "")[1].lower()
    if extension not in ALLOWED_EXTENSIONS:
        return jsonify({"error": "Use a .png, .jpg or .jpeg image."}), 400

    request_id = uuid.uuid4().hex[:8]
    output_dir = os.path.join(RESULTS_ROOT, request_id)
    os.makedirs(output_dir, exist_ok=True)

    with tempfile.TemporaryDirectory() as temp_dir:
        image_path = os.path.join(temp_dir, f"input{extension}")
        upload.save(image_path)
        try:
            result = main.predict_floorplan_hybrid(
                image_path,
                main.seg_model,
                main.yolo_model,
                output_dir=output_dir,
            )
        except Exception as error:  # report the problem, keep the server running
            return jsonify({"error": f"Processing failed: {error}"}), 500

    response = to_python(result) if isinstance(result, dict) else {"result": to_python(result)}
    response["request_id"] = request_id
    return jsonify(response)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
