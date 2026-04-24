# game-face-capture

[English](README.en.md)

Windows 专用 Python 脚本：从 OBS 当前节目场景抓图，检测动漫人脸，按正方形裁剪并保存为 `180x180` PNG，方便制作 QQ 表情。

## 安装

1. 安装 Python 3.11+。
2. 安装依赖：

```powershell
python -m pip install -r requirements.txt
```

3. 下载 YOLOv8 动漫人脸权重：

```powershell
python scripts/download_anime_face_model.py
```

4. 如需自定义设置，将 `config.example.toml` 复制为 `config.toml`。

默认检测器使用 `Fuyucch1/yolov8_animeface`，相比旧的 LBP 级联模型，更不容易把头发、UI、背景形状误识别成人脸。旧的 `lbpcascade_animeface.xml` 仍保留为 fallback。

## 模型权重

- 权重默认下载到 `assets/yolov8x6_animeface.pt`。
- 该权重文件较大，已加入 `.gitignore`，不会提交到 Git。
- 程序通过 `[assets].anime_face_model` 加载权重路径：

```toml
[assets]
anime_face_model = "assets/yolov8x6_animeface.pt"
anime_face_cascade = "assets/lbpcascade_animeface.xml"
```

- 如果权重不存在，先运行 `python scripts/download_anime_face_model.py`。
- 如果想换模型文件，把新权重放到任意路径，再修改 `anime_face_model` 即可。

## 使用

快速运行一次用于验证：

```powershell
python main.py --once
```

热键模式：

```powershell
python main.py
```

默认热键：

- `Numpad5`：截图并保存人脸裁剪图
- `Numpad0`：开启/关闭 debug 模式

debug 模式开启后，以下小键盘按键会立即调整后续裁剪参数，并写回当前配置文件：

- `Numpad4/Numpad6`：`crop.offset_x +=/- 0.02`
- `Numpad8/Numpad2`：`crop.offset_y -=/+ 0.02`
- `Numpad9/Numpad3`：`crop.scale +=/- 0.1`
- `Numpad1/Numpad7`：在当前预览帧检测到的多个角色之间切换
- 按住 `Shift` 为 5 倍步长
- 按住 `Ctrl` 为 0.5 倍步长

debug 模式会实时写回配置。如果使用默认 `config.toml` 且文件尚不存在，第一次调整会自动创建。debug 窗口会显示 OBS 当前节目画面、检测框、最终裁剪框，以及右上角 `180x180` 预览图。

## 配置

`config.toml` 支持以下配置：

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

`crop.offset_x` 和 `crop.offset_y` 是相对最终正方形裁剪边长的比例：

- `0.0` 表示人脸居中。
- 正数 `offset_x` 会让人脸在最终图片中向右移动。
- 正数 `offset_y` 会让人脸在最终图片中向下移动。
- `crop.scale` 会限制在 `1.0` 到 `6.0`。
- `crop.offset_x` 和 `crop.offset_y` 会限制在 `-1.0` 到 `1.0`。

## 说明

- OBS 28+ 已内置 obs-websocket；本项目默认连接 `127.0.0.1:4455`。
- 如果 OBS 或游戏以管理员身份运行，本脚本也需要以相同权限运行，否则全局热键可能不触发。
- 检测失败时，原始截图会保存到 `captures/_failed`，方便调参。
- debug 模式只监听真实小键盘的 `Numpad1/4/6/7/8/2/9/3`；主键盘数字键和方向键会被忽略。
- debug 窗口中：黄色为当前选中的检测框，灰色为其他候选角色，绿色为最终裁剪框，右上角为 `180x180` 输出预览。
- YOLO 参数在 `[detector]` 下；提高 `confidence` 可减少误检，降低它可减少漏检小脸/侧脸。
- `device = "cuda:0"` 使用第一张 NVIDIA GPU；如果没有 CUDA，可改为 `"cpu"`。
- `preview_image_size` 控制 debug 检测输入尺寸；越小越快，但精度可能下降。
- `stabilize_iou`、`stabilize_center_ratio`、`stabilize_similarity` 和 `stabilize_missing_frames` 用于减少动画 UI 导致的检测框闪烁。
- `preview_render_fps = 60` 让 debug 窗口按 60 FPS 重绘；`preview_detection_interval = 0.0` 表示上一轮 OBS 截图/检测完成后立刻开始下一轮。
- 设置 `detector.backend = "cascade"` 可强制使用旧 LBP 检测器做对比。
- 日志写入 `logs/game-face-capture.log`；排查问题时可临时设置 `logging.level = "DEBUG"`。

## 测试

```powershell
pytest
```
