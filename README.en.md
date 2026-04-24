# game-face-capture

[简体中文](README.md)

Windows-only Python script that grabs the current OBS program scene, detects the largest anime face, crops a square around it, and saves a `180x180` PNG for QQ emoji use.

## Setup

1. Install Python 3.11+.
2. Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

3. Download the YOLOv8 anime-face model:

```powershell
python scripts/download_anime_face_model.py
```

4. Copy `config.example.toml` to `config.toml` if you want custom settings.

The default detector is now `Fuyucch1/yolov8_animeface`, which is trained for anime faces and avoids many LBP cascade false positives on hair, UI, and background shapes. The old `lbpcascade_animeface.xml` detector is still kept as a fallback.

## Model weights

- Weights are downloaded to `assets/yolov8x6_animeface.pt` by default.
- The weight file is large and ignored by Git via `.gitignore`.
- The app loads the model from `[assets].anime_face_model`:

```toml
[assets]
anime_face_model = "assets/yolov8x6_animeface.pt"
anime_face_cascade = "assets/lbpcascade_animeface.xml"
```

- Run `python scripts/download_anime_face_model.py` if the file is missing.
- To use another model file, place it anywhere and update `anime_face_model` in `config.toml`.

## Usage

Run once for a quick validation:

```powershell
python main.py --once
```

Run in hotkey mode:

```powershell
python main.py
```

Default hotkeys:

- `Numpad5`: capture and save a face crop
- `Numpad0`: toggle debug mode

When debug mode is enabled, the script captures these keys and applies the new crop values to future captures immediately:

- `Numpad4/Numpad6`: `crop.offset_x +=/- 0.02`
- `Numpad8/Numpad2`: `crop.offset_y -=/+ 0.02`
- `Numpad9/Numpad3`: `crop.scale +=/- 0.1`
- `Numpad1/Numpad7`: switch between detected characters in the current preview frame
- Hold `Shift` for 5x steps
- Hold `Ctrl` for 0.5x steps

Debug-mode updates are written back into the active config file immediately. If you started with the default `config.toml` path and the file does not exist yet, the first debug adjustment will create it.
While debug mode is enabled, a preview window also shows the current OBS program frame with a live crop rectangle overlay. The preview uses a smaller JPEG screenshot path so overlay updates stay responsive while you tune.

## Config

`config.toml` supports these keys:

```toml
hotkey = "num 5"

[obs]
host = "127.0.0.1"
port = 4455
password = ""
timeout_seconds = 3.0

[crop]
scale = 2.2
offset_x = 0.0
offset_y = 0.0

[output]
dir = "captures"
size = 180
failed_dir = "captures/_failed"

[logging]
path = "logs/game-face-capture.log"
level = "INFO"
console = true
max_bytes = 1000000
backup_count = 3

[detector]
backend = "yolo"
confidence = 0.35
iou = 0.5
image_size = 960
preview_image_size = 640
device = "cuda:0"
stabilize_iou = 0.25
stabilize_center_ratio = 0.6
stabilize_similarity = 0.72
stabilize_missing_frames = 4
preview_render_fps = 60
preview_detection_interval = 0.0
fallback_to_cascade = true

[assets]
anime_face_model = "assets/yolov8x6_animeface.pt"
anime_face_cascade = "assets/lbpcascade_animeface.xml"
```

`crop.offset_x` and `crop.offset_y` are ratios of the final square crop size.

- `0.0` means the face stays centered.
- Positive `offset_x` moves the face right in the final image.
- Positive `offset_y` moves the face down in the final image.
- `crop.scale` is clamped to `1.0` through `6.0`.
- `crop.offset_x` and `crop.offset_y` are clamped to `-1.0` through `1.0`.

## Notes

- OBS 28+ already includes obs-websocket. This project connects to `127.0.0.1:4455` by default.
- If OBS or the game is running as Administrator, run this script with the same privilege level or the global hotkey may not fire.
- When face detection fails, the raw screenshot is saved into `captures/_failed` for tuning.
- Debug mode only listens to real numpad keys for `Numpad1/4/6/7/8/2/9/3`; main keyboard digits and arrow keys are ignored.
- Debug mode opens a live preview window: yellow shows the detected face, green shows the final crop, and the top-right thumbnail shows the resulting `180x180` output.
- YOLO settings live under `[detector]`; raise `confidence` to reduce false positives, or lower it if small/partial faces are missed.
- `device = "cuda:0"` uses the first NVIDIA GPU; set it to `"cpu"` if CUDA is unavailable.
- `preview_image_size` keeps debug preview responsive while full captures use `image_size`.
- `stabilize_iou`, `stabilize_center_ratio`, `stabilize_similarity`, and `stabilize_missing_frames` keep the debug box steady when small animated UI elements affect detection.
- `preview_render_fps = 60` makes the debug window repaint at 60 FPS; `preview_detection_interval = 0.0` starts the next OBS screenshot/detection as soon as the previous one finishes.
- Set `detector.backend = "cascade"` to force the old LBP detector for comparison.
- Logs are written to `logs/game-face-capture.log`; set `logging.level = "DEBUG"` temporarily while diagnosing preview, hotkey, or detector issues.

## Tests

```powershell
pytest
```
