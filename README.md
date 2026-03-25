# game-face-capture

Windows-only Python script that grabs the current OBS program scene, detects the largest anime face, crops a square around it, and saves a `180x180` PNG for QQ emoji use.

## Setup

1. Install Python 3.11+.
2. Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

3. Copy `config.example.toml` to `config.toml` if you want custom settings.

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

- `Left/Right`: `crop.offset_x -=/+ 0.02`
- `Up/Down`: `crop.offset_y -=/+ 0.02`
- `PageUp/PageDown`: `crop.scale +=/- 0.1`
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

[assets]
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
- Debug mode suppresses arrow keys and `PageUp/PageDown` so those keys do not reach the game or OBS while tuning.
- Debug mode opens a live preview window: yellow shows the detected face, green shows the final crop, and the top-right thumbnail shows the resulting `180x180` output.
- The detector ignores very small bottom-of-screen candidates, which reduces false positives from HUD elements such as the microphone badge.

## Tests

```powershell
pytest
```
