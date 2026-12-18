# Architectural Floorplan Parser (Phase 1: YOLO + Segmentation)

![demo](labeled_floorplan.png)
<!-- Better: put an input plan and its labeled output side by side, or a short GIF. -->

Phase 1 of a two-phase team graduation project. It converts a floor-plan image into structured room data (JSON). Phase 2, [Transformer-Driven-Network-Architect](https://github.com/duaashaheen9/Transformer-Driven-Network-Architect), uses that JSON to design a wired network with VLAN zoning.

## What it does

- **Input:** a floor-plan image.
- **Output:** `room_data.json` with, for each room, the center, four corner points and area in pixels, plus a labeled overlay image (`labeled_floorplan.png`).
- **Validity check:** if YOLO finds no room (class 1) at confidence 0.5, the image is rejected (`is_valid_blueprint: false`).

## Results

| Model | Task | Data | Metric | Result |
|---|---|---|---|---|
| ResNet50 + Transformer segmentation | Binary room mask | CubiCasa5K (high-quality architectural subset), 3,217 train / 245 validation plans | Pixel-level IoU (threshold 0.5, 512x512) | about 0.854 |
| YOLO (best checkpoint, 25 epochs) | Wall and room detection | CubiCasa5K | mAP@0.50 / mAP@0.50:0.95 | 0.810 / 0.588 |

YOLO precision 0.816 and recall 0.770 on the validation set (from the best checkpoint's results file).

- IoU is computed over all pixels of the validation set (total intersection / total union), not averaged per image.
- Source: the training log screenshots in `results/`. The validation split also chose the best weights, so these are validation scores, not held-out test scores.

## Quick start

Requirements: Python 3.8+, TensorFlow 2.x, Ultralytics, OpenCV, NumPy, Flask.

```
pip install tensorflow ultralytics opencv-python numpy flask
```

Put the trained weights next to `main.py` (see [Model weights](#model-weights)).

**Run the pipeline on a sample image:**

```
python main.py
```

This processes `sample_floorplan.jpg` and writes `room_data.json` and `labeled_floorplan.png` to `final_results/`.

**Run the API:**

```
python app.py
```

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Service status |
| POST | `/predict` | Upload a floor-plan image (form field `image`), returns the room data as JSON |

```
curl http://127.0.0.1:5000/health

curl -X POST -F "image=@plan.png" http://127.0.0.1:5000/predict
```

Example response (shortened):

```json
{
  "is_valid_blueprint": true,
  "rooms": [ { "room_id": 1, "center": [0, 0], "area_pixels": 0 } ],
  "request_id": "a1b2c3d4"
}
```
<!-- Replace the example above with a real response from your own run. -->

## Model weights

The pipeline needs two files: the trained segmentation model and the YOLO checkpoint `best.pt`.
Download: [add your link here].

## Method

1. **Masks.** CubiCasa5K annotations (`train_coco_pt.json`, `val_coco_pt.json`) contain a single "room" category. Each plan's mask is the union of its room polygons, and a room without a polygon is filled from its bounding box.
2. **Negative samples.** 2,000 natural images from COCO 2017 with all-zero masks teach the segmentation model to ignore images that are not floor plans. Each epoch uses 4 floor plans and 2 negatives.
3. **Segmentation model.** ResNet50 encoder (ImageNet-initialized), 1x1 conv, 16x16 token sequence, 4 Transformer blocks, decoder with skip connections, sigmoid mask.
4. **Training.** Kaggle notebook, Tesla P100 16 GB. Loss 0.5 x binary cross-entropy + 0.5 x Dice. Adam, flips, rotation, brightness/contrast jitter. Two stages (see `training/`). Early stopping on validation loss stopped the run at epoch 39.
5. **YOLO.** A separate wall and room detector trained on CubiCasa5K for 25 epochs on a Kaggle GPU.
6. **Inference.** YOLO boxes plus the segmentation mask give per-box crops, then Gaussian blur, Otsu threshold, morphological close, largest contour, and the room's minimum-area rectangle, exported to JSON.

## Limitations

- The IoU measures binary room vs. background. It is not a per-room score.
- Each epoch uses 2,000 of the 3,217 training plans, because the epoch stops when the 2,000 negative images run out.
- Ground-truth masks mix polygons and bounding boxes. Stage-1 and stage-2 masks were built differently, so their IoU values are not comparable.
- Corner points are a 4-point approximation, so non-rectangular rooms are simplified, which limits area and corner accuracy.
- Trained and evaluated on CubiCasa5K only. Other drawing styles are untested.
- The API is a local development server. It has no authentication and is not production-ready.

## Credits

Team graduation project. Phase 1 (this repository): floor-plan parsing, YOLO and segmentation models, and the inference pipeline and API. Phase 2: network design from the JSON output.
<!-- Add your teammate's name and what they worked on. -->
