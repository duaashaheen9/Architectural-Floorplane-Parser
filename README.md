# Architectural Floorplan Parser (Phase 1: YOLO + Segmentation)

![demo](docs/demo.gif)
<!-- Add a short screen recording or one before/after image here. Input floor plan on the left, labeled output on the right. -->

Phase 1 of a two-phase team graduation project. It converts a floor-plan image into structured room data (JSON). Phase 2, [Transformer-Driven-Network-Architect](https://github.com/duaashaheen9/Transformer-Driven-Network-Architect), uses that JSON to design a wired network with VLAN zoning.

## What it does

- **Input:** a floor-plan image.
- **Output:** `room_data.json` with, for each room, the center, four corner points, and area in pixels, plus a transparent-background crop and a labeled overlay image.
- **Validity check:** if YOLO finds no room (class 1) at confidence 0.5, the image is rejected (`is_valid_blueprint: false`).

## Results

| Model | Task | Data | Metric | Result |
|---|---|---|---|---|
| ResNet50 + Transformer segmentation | Binary room mask | CubiCasa5K (high-quality architectural subset), 3,217 train / 245 validation plans | Pixel-level IoU (threshold 0.5, 512x512) | about 0.854 |
| YOLO (best checkpoint, 25 epochs) | Wall and room detection | CubiCasa5K | mAP@0.50 / mAP@0.50:0.95 | 0.810 / 0.588 |

YOLO precision 0.816 and recall 0.770 on the validation set (from the best checkpoint's results file).

- IoU is computed over all pixels of the validation set (total intersection / total union), not averaged per image.
- Source: the training log screenshots in `results/`. The validation split also chose the best weights, so this is a validation score, not a held-out test score.

## API

A Flask REST API serves the model.

```
python app.py            # <- replace with your real file name
GET  /health             # service status
POST /predict            # upload a floor-plan image, returns structured JSON
```

Example:

```
curl -X POST -F "image=@plan.png" http://127.0.0.1:5000/predict
```

<!-- Paste a short example JSON response here. -->

## Method

1. **Masks.** CubiCasa5K annotations (`train_coco_pt.json`, `val_coco_pt.json`) contain a single "room" category. Each plan's mask is the union of its room polygons, and a room without a polygon is filled from its bounding box.
2. **Negative samples.** 2,000 natural images from COCO 2017 with all-zero masks teach the segmentation model to ignore images that are not floor plans. Each epoch uses 4 floor plans and 2 negatives.
3. **Segmentation model.** ResNet50 encoder (ImageNet-initialized), 1x1 conv, 16x16 token sequence, 4 Transformer blocks, decoder with skip connections, sigmoid mask.
4. **Training.** Kaggle notebook, Tesla P100 16 GB. Loss 0.5 x binary cross-entropy + 0.5 x Dice. Adam, flips, rotation, brightness/contrast jitter. Two stages (see `training/`). Early stopping on validation loss stopped the run at epoch 39.
5. **YOLO.** A separate room detector trained on CubiCasa5K, wall and room classes, 25 epochs, using the Kaggle GPU. I wrote and configured the training; it was run on Kaggle.
6. **Inference.** YOLO boxes plus the segmentation mask give per-box crops, then Gaussian blur, Otsu threshold, morphological close, largest contour, and the room's minimum-area rectangle, exported to JSON.

## Limitations

- The IoU measures binary room vs. background. It is not a per-room score.
- Each epoch uses 2,000 of the 3,217 training plans, because the epoch stops when the 2,000 negative images run out.
- Ground-truth masks mix polygons and bounding boxes. Stage-1 and stage-2 masks were built differently, so their IoU values are not comparable.
- Corner points are a 4-point approximation, so non-rectangular rooms are simplified (this limits the area and corner accuracy).
- Trained and evaluated on CubiCasa5K only. Other drawing styles are untested.
- Model weights: [download link here] (or add them to the repo).

## Run

Requirements: Python 3.8+, TensorFlow 2.x, Ultralytics, OpenCV, NumPy, pycocotools.

```
pip install -r requirements.txt
python main.py
```

## Credits

Team project. Phase 2 and the network-design part build on this output. <!-- Add your teammate's name and what they worked on. -->
