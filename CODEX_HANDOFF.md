# Rice Anomaly Detection: handoff for Codex (and any other AI agent)

Written 2026-11-29 by Claude from the "AI RICE VISSION" project chats. Read this whole file before changing anything.
The owner writes in Thai and prefers short, simple answers in Thai. Explain results in plain words and avoid long theory.

## 0. Working rules (agreed with the owner)

1. **Do not edit the production sorter code (`D:\rice_anomaly_detection_PyTorch\onefileV*.py`) unless the owner asks.** When asked, make a NEW numbered copy (e.g. `onefileV24.py`), never overwrite the running version. After every change, add an entry to `D:\rice_anomaly_detection_PyTorch\HISTORY.md` (that folder's `agents.md` requires this) and run `python -m py_compile <file>`.
2. **Never edit `.bat` / `.py` workflow files while a training run is in progress.** cmd reads `.bat` files incrementally, so edits break the running job. Changes take effect on the next run.
3. Before replacing a workflow file, keep a backup copy next to it (`Train.bat.bak_<reason>_<date>`).
4. **Never change validation labels to match a model's prediction.** Fix a val label only after looking at the image and applying the labelling rules (section 5). The audit does format-only checks on val images for this reason.
5. Do not add, delete, rename or reorder classes in `classes.txt` without a deliberate retrain. Do not rename image files (the train/val split is tracked by file name).
6. During training on PC-MAX: close Docker Desktop after the export step and never run the sorter app. An 8 GB GPU crashed with a CUDA "unknown error" when both ran.
7. Retraining on the same data with `seed=0` only gives noise (around ±0.015 mAP50-95). Treat gaps under about 0.01–0.02 as a tie. Real gains come from more labelled images.

## 1. Machines and folders

- **PC-MAX**: training machine and the sorter machine (same spec: RTX 5060 8 GB, 32 GB RAM, Core Ultra 5). PC-MAX's copy of every file is the source of truth. A second, linked PC has copies of `D:\yoloTrain` and `D:\rice_anomaly_detection_PyTorch` that can be stale; edits made there must be copied to PC-MAX by the owner.
- `D:\yoloTrain`: training workflow (venv, data, runs, champion, logs).
- `D:\rice_anomaly_detection_PyTorch`: production sorter GUI (PyQt6), models, Arduino sketches. Sorter venv: ultralytics 8.4.215, torch 2.11.0+cu128 (upgraded 2026-11-21; the list of packages before the upgrade is in `pip_before_8.4.txt`).
- Label Studio 1.23.0 in Docker: `D:\docker\label-studio\docker-compose.yml`. Container `label-studio-label-studio-1`, port 8080, project id **9**. Uploads are in `D:\docker\label-studio\media\upload\9`. The compose file sets `SSRF_PROTECTION_ENABLED=false` and `USE_DEFAULT_BANNED_SUBNETS=false` (needed after a Docker factory reset).
- Label Studio ML backend (pre-labels): `D:\docker\LM-Backend-Git\label-studio-ml-backend\label_studio_ml\examples\yolo`, container `yolo`, port 9090, ultralytics ~8.4. Use the **legacy token** (starts with `eyJ`) in `LABEL_STUDIO_API_KEY`; a personal access token fails in the SDK client. Model file: `models\best.pt`. After copying a new model, run `docker restart yolo`.

## 2. Training pipeline (D:\yoloTrain)

Started with one click: **`export_and_train.bat`**. Log: `logs\run_YYYYMMDD_HHMMSS.log` (progress bars filtered, ANSI stripped).

1. Pre-checks, then empty `custom_data` (keep the folder: it is a Docker mount).
2. `docker exec label-studio-label-studio-1 label-studio export 9 JSON --export-path=/yolo_export` (JSON only; images come from the upload folder).
3. `ls_json_to_yolo.py`: JSON plus upload images to a YOLO dataset. Uses the latest non-cancelled annotation; an empty submitted annotation means a background image. Rotated boxes become axis-aligned. Class ids come from the frozen `classes.txt` (25 classes); an unknown label stops the run.
4. `Train.bat --noninteractive`:
   - `train_val_split.py`: **frozen validation set** (`val_split.txt`; `seen_images.txt` lists every image already split). New images go about 90% to train and 10% to val, decided by a deterministic file-name hash. Images never move between train and val. `--reset` would break comparability.
   - `snapshot_validation.py` writes `validation_history\<RUN>\manifest.json` (hashes of the val labels used).
   - Train command (current):
     `yolo detect train data=data.yaml model=%MODEL%.pt imgsz=640 epochs=150 patience=40 batch=12 workers=4 device=0 cos_lr=True close_mosaic=70 flipud=0.5 fliplr=0.5 seed=0 %HSV_ARGS% %AUG_ARGS% name=%RUN%`
     - `MODEL=yolo26s` (as of 11-29). The run name is `%MODEL%_%IMGSZ%%RUN_TAG%%AUG_TAG%_%TS%` and is also written to `last_run.txt`.
     - `patience=40` (since 11-23). With patience=20 a run stopped at epoch 80, exactly when mosaic closes, and lost about 0.02. The best epoch is usually 87–130.
     - `HSV_ARGS` is empty: default colour jitter. Low jitter (`lowhsv`) was tried and rejected because it helped colour classes but hurt Spider and Hair.
     - On PC-MAX, `AUG_ARGS=degrees=30` / `AUG_TAG=_rot30` was added on 11-26 because a lying paddy was missed. Check the per-class result for paddy and Rice_straw.
   - `compare_and_deploy.py`: validates the new model and `champion\best.pt` on the same val set. **Promotes only if new mAP50-95 > champion + `MIN_GAIN` (0.002)**. Plain mAP50-95, no class weights (the owner rejected weighted scoring). When promoted, it copies the model to `champion\best.pt`, to the sorter `models\yolo\best.pt` and to the LS backend `models\best.pt`. Copies are atomic and old files are backed up. Results go to `champion\history.csv` and `champion\history\comparison_<ts>.json` (per-class AP, deployment status). Return code 3 means partial deploy failure. A copy fails with "Access denied" when the sorter app or the `yolo` container holds the file.
   - Deploy for `yolo26*` models was enabled on 2026-11-24, after the sorter got ultralytics 8.4.
5. Label audit `rice_label_audit_v2_project9.py` with the newest run's model. Output: `rice_audit_v2_output\<RUN>\` (`review_train.csv`, `review_validation.csv`). Priorities: high = class_disagreement and invalid boxes, medium = possible_missing_annotation, low = human_box_not_matched. Val images get format checks only.
6. Shutdown only when the result is OK (`DO_SHUTDOWN=1`, `SHUTDOWN_ON_FAIL` setting).

Manual deploy of any model to all 3 places: `D:\yoloTrain\deploy_model.bat "<path\best.pt>"`. It backs up to `champion\deploy_backup\<time>\`. Close the sorter app and stop the `yolo` container first.

Manual audit:
```powershell
cd D:\yoloTrain
$json = (Get-ChildItem D:\yoloTrain\custom_data\*.json | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName
.\venv\Scripts\python.exe rice_label_audit_v2_project9.py --data D:\yoloTrain\custom_data --model D:\yoloTrain\champion\best.pt --tasks-json $json --val-manifest D:\yoloTrain\val_split.txt --output D:\yoloTrain\rice_audit_v2_output\review_<name>
```

## 3. Classes (frozen order, classes.txt)

Black_head, Butterfly, Chalky_grain, Damaged_Grain, Discolored_Grain, Hair, Lay_eggs, Other_reject, Rice_Weevil, Rice_Weevil_Small, Rice_partial_mill, Rice_partial_mill_light, Rice_straw, Rice_worm_rest, Seed, Spider, Sticky_Rice, Stone, dot_dust (0 samples), dust_clump, paddy, rice_big_dot, rice_dot, rice_worm, wood.

## 4. Model history and current state

- Data on 11-26: 6,716 images, 9,594 boxes, val 667 images. The val set grows slowly, so scores on different dates are not exactly comparable.
- Model sizes tried: v8s, v8m, YOLO11s, YOLO26s, YOLO26m. Everything sits at a data-limited plateau of about 0.76–0.79 mAP50-95.
- Owner preferences by model:
  - YOLO26m: liked for irregular foreign objects (Spider, Hair, dust_clump, Stone, worm remains).
  - v8m: better on Hair and Sticky_Rice in some runs.
  - **YOLO26s is production now**: fast to train (about 3.4 h, 3.7 GB VRAM), fast to run (about 3.4 ms per image), and good enough.
- **Champion (11-29): `runs\detect\yolo26s_640_20261126_224817\weights\best.pt`** (0.7795 at promotion; 0.788–0.791 on later val sets). The runs on 11-27 (0.7867 vs 0.7913) and 11-28 (0.7885 vs 0.7883) were not promoted.
- The 26s beat the earlier 26m champion mainly because of Damaged_Grain: the 26m was trained before that data existed. Excluding Damaged_Grain they were about equal. A fair 26m vs 26s comparison needs a 26m trained on current data.
- Weak classes (small val counts, so their scores swing a lot): Hair, Spider, Sticky_Rice, Rice_Weevil_Small (about 0.57–0.61), Chalky_grain, Discolored_Grain, wood, Damaged_Grain. The fix is more labelled images of these classes in both train and val.
- Confidence from YOLO26 is NMS-free and calibrated differently from v8. Do not aim for "90% confidence": aim for defects above the action threshold and good grain below it.
- Older detail: project docs `claude/training-log.md`, `claude/model-decision.md` and `claude/training-workflow.md` in the claude.ai project.

## 5. Labelling rules

- Half grains cut by the image edge are not labelled.
- Grain-level classes (Black_head, Discolored_Grain, rice_dot, rice_big_dot, Chalky_grain…) box the whole grain.
- A grain whose tip or head is yellow or brown (not black) is **Discolored_Grain** (decided 11-22). Black spot on the head: Black_head. Chipped, broken or bored grain (a shape defect): Damaged_Grain. Remaining bran or germ: Rice_partial_mill(_light). Unsure but a defect: Other_reject. A good grain falsely detected (e.g. as dust_clump): delete the box and leave the grain unlabelled.
- Rice_Weevil and Rice_Weevil_Small confusion is acceptable (both are rejected).
- Use the same class for the same look every time; consistency matters more than the "perfect" class.

## 6. Production sorter app (onefileV*.py)

- Versions in use:
  - **V21**: the running production version.
  - **V22** (11-25): adds a defect-size gate for the air ejector (`defect_size_rules.ini`, default `mode = log`). Experimental and not calibrated: `px_per_mm` is a guess.
  - **V23** (11-29): V21 plus a fast Colour (HSV) path. Masks are computed at half resolution with OpenCV on the CPU. Colour cost dropped from 10–15 ms to about 3 ms per frame. The `[PERF]` log line shows `color=`. Live Hybrid timing: about 17–19 ms per frame (YOLO about 8.5 ms, Recon about 5 ms, Colour about 3 ms). V23 does not include V22's size gate.
- Modes: Recon only collects training images (no actions). Color (HSV) runs colour plus YOLO. Hybrid runs Colour OR Recon, plus YOLO. YOLO Only.
- **Only YOLO drives the machine, in every mode:**
  - Air ejector (relay): fires on **one frame** when a class in the Ejector list has conf ≥ `yolo_relay_confidence` (0.75 default) (`_get_relay_yolo_hits`).
  - Dangerous classes (e.g. weevils): **one frame** at the detection threshold (0.35) turns the feeder off, moves the servo to the reject path, sounds the alarm, and a high-speed fan blows the item out (`servo_detection_active = dangerous_hit`).
  - Colour and Recon detections only draw boxes, count, beep, save images, feed the service breaker, and pause the feeder when "Stop feeder on anomaly" is on.
- No k-of-n multi-frame confirmation. Each grain is seen in about 30 frames; captures are saved every 0.04 s per class (12–16 images per object). `_consecutive_detection_events` is used only by the service breaker.
- The owner accepts that some Black_head-type grains slip through. Dangerous classes almost never reach the good-rice bin. The cost of the single-frame rule is false stops.
- Ideas not implemented (only if asked): k-of-n confirmation for the ejector with a lower relay confidence (about 0.5); per-class confidence; a script to measure the confidence distribution per class from saved images; a Colour-based foreign-object ejector after the hue ranges are re-tuned. The default Hue1 range (15–35) currently matches plain yellowish rice: about 150–190 regions per frame.

## 7. Cameras and lighting

- Old camera: ELP USB, 1280×720, rolling shutter. Images are blurrier and yellowish. Most of the older training images come from it.
- New camera: industrial **Huateng HT-SUA134GC** (MindVision SDK, `mvsdk_capture.py`), 1280×1024, global shutter. Settings are made in the "Huateng Vision" viewer; close the viewer before starting the sorter.
- Chosen colour (11-28): ColorTemperature "Cloudy day, Indoor", WhiteBalance Manual, **RGain 1.12, GGain 1.11, BGain 1.00**, Saturation 100, Gamma 1.00, Contrast 100, Sharpness 1, denoise off. Save in UserSetControl. **Do not press White Balance every day**: it changes the colours of the training images. Lock exposure, gain and WB.
- The app turns auto exposure off. The exposure slider (-13..0) maps on a log scale to 5 µs – 584 ms: -8 ≈ 0.4 ms, -7 ≈ 1.1 ms, -6 ≈ 2.7 ms, -5 ≈ 6.6 ms. Gain is not set by the app; it uses the camera value (about 2.5).
- AntiFlick is off and must stay off (it forces about 10 ms exposure, which blurs the grains). Mains-powered lamps flicker at 100 Hz, so the ordered **5500K, CRI≥90, flicker-free (DC driver)** industrial light is the real fix. With it: gain at minimum, exposure about -7 to -8, then lock everything and collect 300–500 new images of every class (keep the old images), then retrain.
- Training on images from both cameras is fine (YOLO letterboxes to 640). Keep grain size in pixels similar, balance the image counts, and keep both cameras in val.
- Two cameras at once: use YOLO Only, or one process that batches both frames. Do not share one model object between threads without a lock.

## 8. Open items

1. Install the industrial light, lock camera settings, collect new-light images, and retrain. Consider a separate val subset of new-light images.
2. More labelled data for Hair, Spider, Sticky_Rice, Rice_Weevil_Small, Chalky_grain, Damaged_Grain and wood.
3. Optional: a fair YOLO26m vs YOLO26s comparison on current data (change one line in Train.bat).
4. Optional: re-tune hue ranges in V23 for foreign objects; calibrate V22's size gate (`px_per_mm` measured with a ruler).
