# insta360-face-music（Rust 原生版）

一个运行在 macOS 上的摄像头音乐联动程序：**人脸识别是钥匙，YOLO 是 presence 传感器，2 分钟是暂停后的授权宽限期。**

程序用本地 InsightFace `buffalo_l` 确认画面中的人是 `shaofeng`，用 YOLO26x 的 `person` 类判断画面里是否有人。授权后通过进程内 AppleScript 控制 Apple Music 的歌单“**谢霆锋 - Viva**”。

这个目录是原生 Rust 实现：摄像头帧从 AVFoundation 直接进入 Metal，不经 Python、Qt 或 CPU 颜色转换；YOLO、人脸检测与 ArcFace 对齐/识别均由 ONNX Runtime 在本机执行。

## 运行规则

1. **初始解锁。** YOLO 正在工作且检测到人时，画面中的人脸需要连续命中 `shaofeng`（默认 3 个新的识别批次）。确认后，从“谢霆锋 - Viva”的启用曲目中随机选一首，从头播放一次。
2. **有人就继续。** 获得授权后由 YOLO 决定是否有人，不再持续用人脸识别控制播放。只要 YOLO 还检测到任意一个 `person`，音乐就继续；即使画面里的其他人不是 `shaofeng` 也一样。
3. **确认无人后暂停。** YOLO 连续 `--absence-grace` 秒（默认 2 秒）没有确认任何人时，程序暂停自己正在播放的曲目。确认无人期间，孤立的一批 `person` 误检不会清零计时；连续两批检测到 `person` 才会取消待执行的暂停。保留当前歌曲和播放进度，并从成功暂停时开始计算授权宽限期。其他类别（如 `car`、`chair`）不算有人。
4. **2 分钟内回来。** 从暂停时开始 `--session-grace` 秒（默认 120 秒）内，只要 YOLO 重新检测到任何人，程序就直接恢复刚才暂停的同一首歌和播放进度，不需要再次做人脸确认。
5. **超过 2 分钟。** 宽限期结束时如果画面仍然无人，本轮授权失效，音乐保持暂停。之后出现陌生人只会让程序等待，不会播放或恢复音乐。
6. **超时后重新解锁。** 授权失效后，需要再次连续识别为 `shaofeng` 才触发音乐。程序会从歌单中随机选一首与刚才暂停曲目不同的启用曲目，从头播放。如果歌单只有这一首候选曲目，会报错并在目标仍可见时重试，不会假装换了一首。
7. **下一轮重新计时。** 2 分钟内续播成功后，新的无人状态会开启一轮新的宽限期，不会沿用上一次的截止时间。
8. **跟随并重新接管正在播放的曲目。** 只要本轮授权仍然有效，用户在 Apple Music 里切到其他正在播放的歌曲后，程序会把新曲目作为当前受控曲目；之后确认无人时暂停实际正在播放的新歌。通过人脸授权时，如果目标歌单里已经有一首正在播放的歌，程序会直接接管它而不从头重播；会话暂时放手后，只要发现该歌单又有歌在播放，也会重新接管，保证之后离开仍能暂停。其他歌单或外部内容不会被接管。自然播完或被用户手动暂停后，程序不会强行续播。Apple Music 在启动或缓冲时短暂返回的其他状态不会被立即当成停止；连续两次轮询都确认暂停或停止后才会放手。程序正常退出时会尝试暂停本轮仍受控制的曲目。

正常路径可以写成：

```text
shaofeng 人脸确认 + YOLO 有人
  -> 随机播放歌单曲目
YOLO 持续有人（包括只有其他人）
  -> 继续播放
YOLO 连续无人达到防抖时间
  -> 暂停原曲并开始 120 秒计时
计时内 YOLO 检测到任何人
  -> 不找人脸，续播原曲并保留进度
计时内一直无人
  -> 授权失效，保持暂停
失效后再次识别 shaofeng + YOLO 有人
  -> 排除暂停曲目，随机换一首从头播放
```

## 环境与模型

- macOS，以及 Xcode Command Line Tools（Rust 链接 Apple 框架和 `build.rs` 定位 Clang 运行库时需要）。
- 已登录且能播放目标歌单的 Apple Music。
- 已安装并允许终端或运行宿主访问摄像头。
- 默认参考照片是 `references/shaofeng.jpg`。该目录不随仓库分发，需要自行放置清晰、光线均匀、只包含目标一人的正脸照片，或用 `--reference` 指定。
- YOLO 权重默认取 `~/Projects/Archive/x5_monitor/models/yolo26x.pt`，并优先读取同目录同名的 `yolo26x.onnx`。可直接用 `--model` 指向 ONNX 文件。
- InsightFace 模型默认取 `~/.insightface/models/buffalo_l`，至少需要 `det_10g.onnx` 和 `w600k_r50.onnx`。

程序运行时不依赖 Python、PyTorch 或 Qt。只有迁移旧的 `.pt` 权重时需要一次性导出 ONNX：

```bash
uv run --with ultralytics python scripts/export_yolo_onnx.py \
  ~/Projects/Archive/x5_monitor/models/yolo26x.pt --imgsz 640 --force
```

导出脚本关闭内置 NMS；Rust 侧同时支持 YOLO26 端到端 `[1,300,6]` 和经典 `[1,84,8400]` 输出，并按实际形状解码。旧版 `.pt` 权重不能直接交给 ONNX Runtime。

## 构建与运行

```bash
cargo build --release
./target/release/insta360-preview
```

默认同时启动摄像头、YOLO26x、人脸识别和音乐控制。控制音乐时，YOLO 和人脸识别都是必需的；只传 `--no-detect` 而不关闭音乐会被命令行拒绝，避免出现没有人负责监看 presence 的播放状态。

只验证画面、不做识别也不控制音乐：

```bash
./target/release/insta360-preview --no-detect --no-recognition
```

只验证 YOLO 和人脸叠框、不控制音乐：

```bash
./target/release/insta360-preview --no-music
```

只验证 YOLO、不加载人脸模型：

```bash
./target/release/insta360-preview --no-recognition
```

列出 AVFoundation 能看到的视频设备：

```bash
./target/release/insta360-preview --list-devices
```

### 连接 Insta360 X5 全景相机

1. 将 X5 开机，用支持数据传输的 USB-C 线连接到 Mac。相机屏幕弹出 USB 模式菜单后选择 **“USB 摄像头”**。这个模式会把相机注册成普通的 AVFoundation 视频设备，Rust 程序不需要 Insta360 SDK。
2. 确认设备可见：

   ```bash
   ./target/release/insta360-preview --list-devices
   ```

   列表中应出现 `Insta360 X5`。启动时按名称匹配比按索引更稳定，因为 AVFoundation 的枚举顺序可能变化。
3. 先用仅预览模式验证全景画面：

   ```bash
   ./target/release/insta360-preview \
     --device "Insta360 X5" --width 2880 --height 1440 --fps 30 \
     --no-detect --no-recognition
   ```

4. 确认画面后，去掉 `--no-detect --no-recognition` 即可启用完整的 YOLO、人脸识别和音乐控制。

X5 在 USB 摄像头模式下以 `2880×1440 @ 30 fps` 输出由相机完成拼接和防抖的 2:1 等距柱状全景画面。Rust 版直接显示收到的画面，不进行等距柱状投影，也不控制相机视场角、变焦或曝光。AVFoundation 将 X5 的 30 fps 帧间隔精确表示为 `1000000/30000030` 秒，程序会保留这一原生时基；状态栏显示的是实际收到的尺寸和实测帧率。

查看本程序自己的相机协商与首帧日志（不开启 ONNX Runtime 的大量初始化日志）：

```bash
RUST_LOG=insta360_preview=info ./target/release/insta360-preview
```

## 摄像头与渲染

- 采集使用原生 AVFoundation。`--width`、`--height` 和 `--fps` 默认是 `1280×720 @ 30`。
- macOS 不支持 iOS 的 `AVCaptureSessionPresetInputPriority` 语义，因此程序把像素格式、宽、高显式写入 `AVCaptureVideoDataOutput.videoSettings`，让会话按请求选择原生格式，而不是回落到默认的 `1920×1080`。
- 优先选择摄像头原生 `420v`（`kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange`），其次 `420f` 或 `BGRA`。CVPixelBuffer 的 IOSurface 直接映射成 Metal 纹理，NV12→RGB、等比适配和叠框均由 GPU 完成。
- 帧率在所选格式公布的范围两端直接使用 AVFoundation 的原生 `CMTime`，范围内部才按纳秒精度换算帧间隔。这样既保留 X5 等设备的精确时基，也避免把近似帧时长写回设备时触发异常。
- 如果请求的尺寸不是摄像头原生尺寸，AVFoundation 可能等比缩放；如果请求帧率超出当前格式范围，程序会钳制到最近的支持值。界面底部始终显示实际收到的帧尺寸和实测帧率。
- METAL 叠框的 Rust 顶点结构与 MSL 结构保持相同内存布局（`OverlayVertex` 为 32 字节，`color` 位于偏移 16），避免多条顶点被按错误步长读取。
- YOLO 不跟随摄像头逐帧推理：稳定有人或无人时默认最多每秒分析 2 次；首次发现人或有人/无人状态翻转后，短时提高到每秒 5 次并持续 2 秒，再回落到稳定频率。任务总是取最新帧，不会因推理较慢而积压旧帧。
- 人脸识别按需运行：只有音乐控制正在等待身份确认时才启用；已授权播放、暂停宽限期或等待接管期间，SCRFD 与 ArcFace 都会待机。授权超时并重新进入等待状态后才恢复识别。独立运行识别而不控制音乐时保持常开。

## 常用参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--device DEVICE` | `MacBook Pro` | 摄像头本地化名称中的文字，或 AVFoundation 视频设备索引 |
| `--width WIDTH` / `--height HEIGHT` | `1280` / `720` | 请求的采集输出尺寸；实际尺寸见状态栏 |
| `--fps FPS` | `30` | 请求的采集帧率；超出设备范围时自动钳制 |
| `--model PATH` | 见上 | YOLO 的 `.onnx`，或可解析到同名 `.onnx` 的 `.pt` 路径 |
| `--imgsz N` | `640` | YOLO 输入方形尺寸 |
| `--conf P` | `0.25` | YOLO 置信度门槛，只统计通过的 `person` 框 |
| `--detection-fps F` | `2` | 有人/无人状态稳定时 YOLO 每秒最多分析次数 |
| `--detection-transition-fps F` | `5` | 首次发现人或状态翻转后短时提高的 YOLO 每秒最多分析次数 |
| `--accelerator auto\|mps\|cpu` | `auto` | `auto` 与保留的 `mps` 别名启用 Core ML（设备不支持时回退 CPU）；`cpu` 强制 CPU |
| `--cpu-only` | 关闭 | 强制 YOLO 只使用 CPU Execution Provider |
| `--reference PATH` | `references/shaofeng.jpg` | 目标人物单人参考照片 |
| `--target-name NAME` | `shaofeng` | 人脸标签和重新授权提示中的目标名 |
| `--face-provider auto\|coreml\|cpu` | `auto` | InsightFace SCRFD 与 ArcFace 的推理后端；`auto` 会逐模型回退 |
| `--face-model-dir DIR` | `~/.insightface/models/buffalo_l` | 包含 `det_10g.onnx`、`w600k_r50.onnx` 的目录 |
| `--similarity S` | `0.45` | 人脸余弦相似度门槛；相似度不是概率 |
| `--recognition-fps F` | `5` | 人脸识别每秒最多处理的帧数 |
| `--min-face-size N` | `48` | 参与身份比较的最小人脸边长（采集图像素） |
| `--confirm-hits N` | `3` | 初次或超时后授权所需的连续人脸命中批次数 |
| `--absence-grace SEC` | `2` | YOLO 连续无人多久后确认离开并暂停 |
| `--session-grace SEC` | `120` | 成功暂停后保留授权、可直接续播的秒数 |
| `--playlist NAME` | `谢霆锋 - Viva` | Apple Music 用户歌单名 |
| `--no-music` | 关闭 | 保留识别和 YOLO，不创建音乐控制 |
| `--no-detect` | 关闭 | 不加载 YOLO；只允许配合 `--no-music` 或 `--no-recognition` |
| `--no-recognition` | 关闭 | 不做人脸识别，同时不创建音乐控制 |
| `--list-devices` | 关闭 | 枚举视频设备后退出 |

`--absence-grace` 是防抖时间：摄像头短暂漏检一帧不会马上暂停，空房间里偶发的单帧 `person` 误检也不会反复重置无人计时。`--session-grace` 从程序确认无人并成功暂停后计时，不从最后一个有人画面计时。YOLO 报错、停止或超过 5 秒没有新结果时，程序不会把旧结果当作持续有人；确认离开后会暂停并重试。

## Apple Music 与自动化

- 使用进程内 `NSAppleScript` 发送 Apple Event，不 fork `osascript` 子进程，也不依赖 Python。
- 最高频的播放状态查询脚本会编译一次并常驻复用；播放、暂停、续播使用各自参数化脚本，均设置 10 秒 Apple Event 超时。
- 首次控制 Apple Music 时，macOS 可能请求自动化权限；需要允许当前终端/应用控制 **Music**。
- 播放只从指定用户歌单的启用曲目中随机选择；暂停和续播会校验当前曲目的 persistent ID，避免误暂停用户在 Apple Music 里切到的其他内容。
- 当前实现的脚本调用在音乐工作线程内串行执行，界面和摄像头渲染不会被脚本超时阻塞。

## 界面

- 画面叠加 YOLO 通用目标框（按类别着色）和人脸框；绿色人脸表示匹配目标，蓝色表示未匹配或人脸过小。
- 底部状态栏显示实际采集尺寸、预览帧率、人脸推理后端与耗时、人脸数量、最高相似度、YOLO 目标数和音乐状态。
- 标题显示“正在识别”“已识别”“正在播放《曲名》”“音乐已暂停”“正在继续播放”或 Apple Music / YOLO 不可用等状态。

| 操作 | 效果 |
| --- | --- |
| 双击画面，或按 `F`、`F11` | 切换全屏与窗口 |
| `Esc` | 退出全屏（全屏时） |
| `Q` 或 `Command-Q` | 退出；正常终止时尝试暂停程序启动且仍受控制的曲目 |

## 故障排查

| 现象 | 检查方向 |
| --- | --- |
| 提示模型文件不存在 | 用 `--model` 指向 `.onnx`，或先运行导出脚本 |
| 提示参考照片不存在或人脸不可用 | 检查 `--reference`；登记照片必须恰好有一张清晰正脸 |
| 提示人脸模型文件不存在 | 检查 `--face-model-dir` 下是否有 `det_10g.onnx` 和 `w600k_r50.onnx` |
| 标题显示 YOLO 不可用 | 用 `RUST_LOG=insta360_preview=info` 或 `debug` 查看模型加载/推理错误；此时不会把旧结果当作有人 |
| 标题显示 Apple Music 不可用 | 检查已登录、歌单名、自动化权限和歌单中启用曲目数量 |
| 其他人出现也不能续播 | 必须在暂停后 120 秒内；超时后必须重新识别 `shaofeng` |
| 超时后播放失败并提示没有其他曲目 | 歌单除刚暂停曲目外至少还需要一首已启用曲目 |
| 人脸一直不匹配 | 查看底部最高相似度与“人脸过小”标签，改善光线、角度和距离，或结合实际样本调整 `--similarity`、`--min-face-size` |
| 画面尺寸不是请求值 | 状态栏显示的是实际输出尺寸；摄像头可能按原生宽高比缩放或选择最接近的采集格式 |
| 摄像头被占用或无画面 | 退出其他正在使用摄像头的预览进程，再确认系统设置中当前宿主的摄像头权限 |

## 测试

运行不依赖真实摄像头、权重或 Apple Music 的单元测试：

```bash
cargo test --lib
```

其中 24 项常规测试覆盖：

- YOLO26 端到端 `[1,300,6]` 行格式、经典通道优先输出与 NMS。
- SCRFD 阈值/letterbox 映射、5 点仿射对齐、特征归一化与余弦相似度。
- Metal 顶点结构布局（Rust 与 MSL 的 32 字节步长/字段偏移）和矩形框顶点范围。
- 摄像头帧率选择：保留设备公布的端点时基、范围外钳制，以及范围内帧间隔换算。
- YOLO 推理节拍：稳定频率、状态翻转后的短时提速窗口，以及窗口结束后回落稳定频率。
- 音乐授权状态机：未匹配不播放、非 `person` 不计有人、无人暂停、宽限期内任何人续播原曲、超时后必须重新识别人脸、排除暂停曲目并换歌、AppleScript 字符串转义。
- 人脸识别按需开关：首次授权后关闭推理，授权失效时重新开启，再次授权后关闭。

真实模型人脸烟测默认被忽略，需要本机 `buffalo_l` 和参考照片：

```bash
cargo test --lib buffalo_reference_smoke -- --ignored --nocapture
```

端到端实机检查仍需在本机运行完整程序，确认摄像头、Core ML、叠加框和 Apple Music 自动化权限。本机实机截图与采样记录保存在被 Git 忽略的 `artifacts/` 目录中，不随仓库分发。

## 项目结构

- `src/main.rs`：CLI 解析、服务启动、AppKit 生命周期与退出清理。
- `src/config.rs`：命令行参数、默认路径与校验。
- `src/camera.rs`：AVFoundation 采集、格式协商、帧率钳制、最新帧共享与重连。
- `src/renderer.rs`：NV12/BGRA → Metal 纹理映射、视频显示、YOLO/人脸矩形叠框。
- `src/ui.rs`：原生 AppKit 窗口、底部状态、文字标签、快捷键和全屏。
- `src/yolo.rs`：ONNX Runtime 会话、YOLO 预处理与输出解码、按稳定/切换状态调速的后台检测服务。
- `src/face.rs`：SCRFD 检测、5 点对齐、ArcFace 512 维特征、目标比对与可待机的后台识别服务。
- `src/vision.rs`：CVPixelBuffer 的 Y 平面/UV 读取、letterbox、warpAffine 与输入张量构造。
- `src/music.rs`：授权状态机、presence 防抖/宽限期、进程内 AppleScript 音乐后端与单元测试。
- `src/shared.rs` / `src/types.rs`：线程间共享槽位、状态、检测框与事件通知。
- `build.rs`：为 thin-LTO Release 显式链接 Clang Darwin 运行库，补齐 ONNX Runtime CoreML provider 的符号。
- `scripts/export_yolo_onnx.py`：把已有 Ultralytics `.pt` 一次性导出为 ONNX。
- `references/`：本机参考照片目录（内容不入库）。
- `artifacts/`：本地实机截图与采样记录（不入库）。
