//! YOLO ONNX preprocessing, output decoding and non-blocking background service.

use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, anyhow, bail};
use ort::{environment::Environment, ep, session::Session, value::Tensor};

use crate::{
    shared::{CaptureSlot, DetectionSlot, Latest, Notify},
    types::{Detection, DetectionBatch, DetectionStatus, ServiceState},
    vision::letterbox_nchw,
};

const COCO_NAMES: [&str; 80] = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
];

#[derive(Debug, Clone)]
pub struct YoloConfig {
    pub model_path: PathBuf,
    pub input_size: usize,
    pub confidence: f32,
    pub steady_analysis_fps: f64,
    pub transition_analysis_fps: f64,
    pub use_coreml: bool,
    pub cpu_only: bool,
}

// Covers the default two-second absence grace after a stable presence result
// flips, while still keeping the fast cadence bounded and self-expiring.
const PRESENCE_TRANSITION_WINDOW: Duration = Duration::from_secs(2);

fn analysis_interval(fps: f64) -> Duration {
    let fps = if fps.is_finite() {
        fps.clamp(0.1, 30.0)
    } else {
        2.0
    };
    Duration::from_secs_f64(1.0 / fps)
}

/// Schedules presence inference by elapsed time instead of consuming every
/// camera frame. A stable presence result uses the steady cadence; a flip (or
/// the first positive result while waiting for authorization) starts a short
/// faster window so the music state machine can confirm the transition.
struct DetectionCadence {
    steady_interval: Duration,
    transition_interval: Duration,
    transition_until: Option<Instant>,
    last_presence: Option<bool>,
}

impl DetectionCadence {
    fn new(steady_interval: Duration, transition_interval: Duration) -> Self {
        Self {
            steady_interval,
            transition_interval,
            transition_until: None,
            last_presence: None,
        }
    }

    fn record(&mut self, person_present: bool, now: Instant) {
        let changed = match self.last_presence {
            Some(previous) => previous != person_present,
            None => person_present,
        };
        self.last_presence = Some(person_present);
        if changed {
            self.transition_until = Some(now + PRESENCE_TRANSITION_WINDOW);
        }
    }

    fn interval_at(&self, now: Instant) -> Duration {
        if self.transition_until.is_some_and(|until| now < until) {
            self.transition_interval
        } else {
            self.steady_interval
        }
    }
}

/// Resolve a `.pt` CLI argument to a sibling ONNX export. Keeping the original
/// default lets users retain their existing Ultralytics weights while making the
/// native runtime independent from Python. Export is a one-time offline step.
pub fn resolve_onnx_model(path: &Path) -> Result<PathBuf> {
    let expanded = crate::config::expand_home(path);
    if expanded
        .extension()
        .and_then(|v| v.to_str())
        .is_some_and(|v| v.eq_ignore_ascii_case("onnx"))
    {
        if expanded.is_file() {
            return Ok(expanded);
        }
        bail!("YOLO ONNX 模型不存在：{}", expanded.display());
    }
    let sibling = expanded.with_extension("onnx");
    if sibling.is_file() {
        return Ok(sibling);
    }
    bail!(
        "找到 PyTorch 权重 {}，但 Rust 版需要 ONNX 模型 {}。请先运行 `uv run python scripts/export_yolo_onnx.py {}` 导出一次。",
        expanded.display(),
        sibling.display(),
        expanded.display()
    )
}

fn default_environment() -> &'static Environment {
    static ENV: std::sync::OnceLock<Environment> = std::sync::OnceLock::new();
    ENV.get_or_init(|| {
        ort::init()
            .with_name("insta360-preview")
            .with_telemetry(false)
            .build()
            .expect("failed to initialize ONNX Runtime environment")
    })
}

pub(crate) fn build_session(
    path: &Path,
    use_coreml: bool,
    coreml_units: ep::coreml::ComputeUnits,
    intra_threads: usize,
) -> Result<Session> {
    use ep::CPU;
    let env = default_environment();
    let mut builder = Session::builder(env)
        .map_err(|e| anyhow!(e.to_string()))?
        .with_intra_threads(intra_threads.max(1))
        .map_err(|e| anyhow!(e.to_string()))?;
    if !use_coreml {
        builder = builder
            .with_execution_providers([CPU::default().build()])
            .map_err(|e| anyhow!(e.to_string()))?;
    } else {
        let coreml = ep::CoreML::default()
            .with_compute_units(coreml_units)
            .with_static_input_shapes(false)
            .build();
        let cpu = CPU::default().build();
        builder = builder
            .with_execution_providers([coreml, cpu])
            .map_err(|e| anyhow!(e.to_string()))?;
    }
    builder
        .commit_from_file(path)
        .map_err(|e| anyhow!(e.to_string()))
        .with_context(|| format!("无法加载 ONNX 模型：{}", path.display()))
}

#[derive(Debug, Clone, Copy)]
enum OutputLayout {
    EndToEnd { rows: usize, columns: usize },
    ChannelsFirst { channels: usize, anchors: usize },
    AnchorsFirst { anchors: usize, channels: usize },
}

impl OutputLayout {
    fn from_dims(dims: &[i64]) -> Result<Self> {
        let dims: Vec<usize> = dims.iter().map(|v| (*v).max(0) as usize).collect();
        match dims.as_slice() {
            [1, rows, columns] if *columns == 6 && *rows >= 84 && *rows <= 1000 => {
                Ok(Self::EndToEnd {
                    rows: *rows,
                    columns: *columns,
                })
            }
            [1, channels, anchors] if *channels >= 5 && *anchors > 1 => Ok(Self::ChannelsFirst {
                channels: *channels,
                anchors: *anchors,
            }),
            [1, anchors, channels] if *channels >= 5 && *channels <= 1024 => {
                Ok(Self::AnchorsFirst {
                    anchors: *anchors,
                    channels: *channels,
                })
            }
            [rows, columns] if *columns == 6 => Ok(Self::EndToEnd {
                rows: *rows,
                columns: *columns,
            }),
            [channels, anchors] if *channels >= 5 && *anchors > 1 => Ok(Self::ChannelsFirst {
                channels: *channels,
                anchors: *anchors,
            }),
            _ => bail!("无法识别 YOLO 输出形状：{dims:?}；需要 [1,300,6] 或 [1,84,8400]"),
        }
    }
}

struct YoloRunner {
    session: Session,
    input_size: usize,
    confidence: f32,
}

impl YoloRunner {
    fn load(config: &YoloConfig) -> Result<Self> {
        let path = resolve_onnx_model(&config.model_path)?;
        let units = if config.cpu_only {
            ep::coreml::ComputeUnits::CPUOnly
        } else {
            ep::coreml::ComputeUnits::All
        };
        let session = build_session(&path, config.use_coreml && !config.cpu_only, units, 2)?;
        Ok(Self {
            session,
            input_size: config.input_size,
            confidence: config.confidence,
        })
    }

    fn infer(&mut self, frame: &crate::types::VideoFrame) -> Result<Vec<Detection>> {
        let (input, letterbox) = letterbox_nchw(frame, self.input_size, 0.0, 255.0)?;
        let tensor = Tensor::from_array((
            [1_usize, 3, self.input_size, self.input_size],
            input.into_boxed_slice(),
        ))
        .map_err(|e| anyhow!(e.to_string()))?;
        let outputs = self
            .session
            .run(ort::inputs![tensor])
            .map_err(|e| anyhow!(e.to_string()))?;
        if outputs.len() == 0 {
            bail!("YOLO 没有返回输出张量");
        }
        let output = &outputs[0];
        let (dims, values) = output
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!(e.to_string()))?;
        decode_yolo_output(dims, values, self.confidence, letterbox)
    }
}

fn decode_yolo_output(
    dims: &[i64],
    values: &[f32],
    confidence_threshold: f32,
    letterbox: crate::vision::Letterbox,
) -> Result<Vec<Detection>> {
    let layout = OutputLayout::from_dims(dims)?;
    match layout {
        OutputLayout::EndToEnd { rows, columns } => {
            if values.len() < rows * columns {
                bail!("YOLO 输出数据长度不足");
            }
            let mut detections = Vec::new();
            for row in 0..rows {
                let p = &values[row * columns..(row + 1) * columns];
                let score = p[4];
                if !score.is_finite() || score < confidence_threshold {
                    continue;
                }
                let class_id = (p[5].round() as isize).max(0) as usize;
                let bbox = letterbox.map_box(p[0], p[1], p[2], p[3]);
                if bbox[2] <= bbox[0] || bbox[3] <= bbox[1] {
                    continue;
                }
                detections.push(Detection {
                    class_id,
                    label: coco_name(class_id),
                    confidence: score.clamp(0.0, 1.0),
                    bbox,
                });
            }
            detections.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
            Ok(detections)
        }
        OutputLayout::ChannelsFirst { channels, anchors }
        | OutputLayout::AnchorsFirst { channels, anchors } => {
            let channels_first = matches!(layout, OutputLayout::ChannelsFirst { .. });
            let at = |channel: usize, anchor: usize| -> f32 {
                if channels_first {
                    values[channel * anchors + anchor]
                } else {
                    values[anchor * channels + channel]
                }
            };
            let class_count = channels.saturating_sub(4);
            let mut candidates = Vec::new();
            for anchor in 0..anchors {
                let mut best_class = 0usize;
                let mut best_score = f32::NEG_INFINITY;
                for class in 0..class_count {
                    let score = at(4 + class, anchor);
                    if score > best_score {
                        best_score = score;
                        best_class = class;
                    }
                }
                if !best_score.is_finite() || best_score < confidence_threshold {
                    continue;
                }
                let cx = at(0, anchor);
                let cy = at(1, anchor);
                let w = at(2, anchor);
                let h = at(3, anchor);
                let bbox =
                    letterbox.map_box(cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0);
                if bbox[2] <= bbox[0] || bbox[3] <= bbox[1] {
                    continue;
                }
                candidates.push(Detection {
                    class_id: best_class,
                    label: coco_name(best_class),
                    confidence: best_score.clamp(0.0, 1.0),
                    bbox,
                });
            }
            Ok(nms(candidates, 0.45, 300))
        }
    }
}

fn coco_name(class_id: usize) -> String {
    COCO_NAMES
        .get(class_id)
        .map(|value| (*value).to_string())
        .unwrap_or_else(|| format!("class {class_id}"))
}

pub fn box_iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let x1 = a[0].max(b[0]);
    let y1 = a[1].max(b[1]);
    let x2 = a[2].min(b[2]);
    let y2 = a[3].min(b[3]);
    let intersection = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = area_a + area_b - intersection;
    if union <= 0.0 {
        0.0
    } else {
        intersection / union
    }
}

fn nms(mut candidates: Vec<Detection>, iou_threshold: f32, max_det: usize) -> Vec<Detection> {
    candidates.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    let mut kept: Vec<Detection> = Vec::new();
    for candidate in candidates {
        if kept.len() >= max_det {
            break;
        }
        let overlaps = kept.iter().any(|existing| {
            existing.class_id == candidate.class_id
                && box_iou(existing.bbox, candidate.bbox) > iou_threshold
        });
        if !overlaps {
            kept.push(candidate);
        }
    }
    kept
}

pub struct DetectionService {
    stop: Arc<AtomicBool>,
    notify: Arc<Notify>,
    worker_wake: Arc<Notify>,
    handle: Option<JoinHandle<()>>,
}

pub struct DetectionRuntime {
    pub slot: Arc<DetectionSlot>,
}

impl DetectionRuntime {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            slot: Arc::new(DetectionSlot {
                batch: Latest::new(),
                status: std::sync::RwLock::new(DetectionStatus {
                    state: ServiceState::Loading,
                    title: "正在加载 YOLO".into(),
                    ..Default::default()
                }),
            }),
        })
    }
}

impl DetectionService {
    pub fn start(
        capture: Arc<CaptureSlot>,
        runtime: Arc<DetectionRuntime>,
        config: YoloConfig,
    ) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let notify = capture.notify.clone();
        let worker_wake = Notify::new();
        let wake_thread = worker_wake.clone();
        let stop_thread = stop.clone();
        let handle = thread::Builder::new()
            .name("yolo-detector".into())
            .spawn(move || run_detector(capture, runtime, config, stop_thread, wake_thread))
            .ok();
        Self {
            stop,
            notify,
            worker_wake,
            handle,
        }
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.notify.notify();
        self.worker_wake.notify();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for DetectionService {
    fn drop(&mut self) {
        self.stop();
    }
}

fn run_detector(
    capture: Arc<CaptureSlot>,
    runtime: Arc<DetectionRuntime>,
    config: YoloConfig,
    stop: Arc<AtomicBool>,
    worker_wake: Arc<Notify>,
) {
    let display_device = if config.use_coreml && !config.cpu_only {
        "CoreML"
    } else {
        "CPU"
    };
    runtime.slot.set_status(DetectionStatus {
        state: ServiceState::Loading,
        title: "正在加载 YOLO".into(),
        device: display_device.into(),
        precision: "FP32".into(),
        ..Default::default()
    });
    let mut runner = match YoloRunner::load(&config) {
        Ok(runner) => runner,
        Err(error) => {
            if !stop.load(Ordering::Acquire) {
                runtime.slot.set_status(DetectionStatus {
                    state: ServiceState::Error,
                    title: "YOLO 检测不可用".into(),
                    device: display_device.into(),
                    precision: "FP32".into(),
                    detail: truncate(&format!("{error:#}"), 180),
                    ..Default::default()
                });
            }
            return;
        }
    };
    let mut last_sequence = 0u64;
    let mut latencies = Vec::with_capacity(12);
    let mut completion_intervals = Vec::with_capacity(12);
    let mut last_completed_at: Option<Instant> = None;
    let mut warmup = true;
    let mut cadence = DetectionCadence::new(
        analysis_interval(config.steady_analysis_fps),
        analysis_interval(config.transition_analysis_fps),
    );
    let mut next_analysis = Instant::now();
    while !stop.load(Ordering::Acquire) {
        let now = Instant::now();
        if now < next_analysis {
            let observed = worker_wake.current();
            if !stop.load(Ordering::Acquire) {
                worker_wake.wait_after(observed, next_analysis.saturating_duration_since(now));
            }
            continue;
        }
        let observed_generation = capture.notify.current();
        let Some(frame) = capture.frame.get() else {
            capture
                .notify
                .wait_after(observed_generation, Duration::from_millis(100));
            continue;
        };
        if frame.sequence == last_sequence {
            capture
                .notify
                .wait_after(observed_generation, Duration::from_millis(100));
            continue;
        }
        last_sequence = frame.sequence;
        let started = Instant::now();
        match runner.infer(&frame) {
            Ok(detections) => {
                let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
                if !warmup {
                    if latencies.len() == 12 {
                        latencies.remove(0);
                    }
                    latencies.push(elapsed_ms);
                }
                warmup = false;
                let mean_ms = if latencies.is_empty() {
                    elapsed_ms
                } else {
                    latencies.iter().sum::<f64>() / latencies.len() as f64
                };
                let person_present = detections.iter().any(|detection| {
                    detection.class_id == 0 || detection.label.trim().eq_ignore_ascii_case("person")
                });
                let completed_at = Instant::now();
                if let Some(previous) = last_completed_at {
                    if completion_intervals.len() == 12 {
                        completion_intervals.remove(0);
                    }
                    completion_intervals.push(
                        completed_at
                            .saturating_duration_since(previous)
                            .as_secs_f64()
                            * 1000.0,
                    );
                }
                last_completed_at = Some(completed_at);
                let fps = if completion_intervals.is_empty() {
                    0.0
                } else {
                    1000.0 * completion_intervals.len() as f64
                        / completion_intervals.iter().sum::<f64>()
                };
                cadence.record(person_present, completed_at);
                next_analysis = completed_at + cadence.interval_at(completed_at);
                runtime.slot.batch.publish(DetectionBatch {
                    frame_sequence: frame.sequence,
                    detections,
                    inference_ms: elapsed_ms,
                    completed_at,
                });
                runtime.slot.set_status(DetectionStatus {
                    state: ServiceState::Running,
                    title: "YOLO 检测中".into(),
                    device: display_device.into(),
                    precision: "FP32".into(),
                    inference_ms: mean_ms,
                    measured_fps: fps,
                    object_count: runtime
                        .slot
                        .batch
                        .get()
                        .map(|batch| batch.detections.len())
                        .unwrap_or(0),
                    ..Default::default()
                });
            }
            Err(error) => {
                runtime.slot.set_status(DetectionStatus {
                    state: ServiceState::Error,
                    title: "YOLO 检测不可用".into(),
                    device: display_device.into(),
                    precision: "FP32".into(),
                    detail: truncate(&format!("{error:#}"), 180),
                    ..Default::default()
                });
                thread::sleep(Duration::from_millis(50));
                next_analysis = Instant::now();
            }
        }
    }
}

fn truncate(text: &str, max_chars: usize) -> String {
    text.chars().take(max_chars).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::Letterbox;

    fn letterbox() -> Letterbox {
        Letterbox {
            original_width: 1280,
            original_height: 720,
            input_size: 640,
            resized_width: 640,
            resized_height: 360,
            pad_x: 0.0,
            pad_y: 140.0,
            scale: 0.5,
        }
    }

    #[test]
    fn decodes_yolo26_end_to_end_rows() {
        let mut data = vec![0.0_f32; 300 * 6];
        data[..6].copy_from_slice(&[128.0, 212.0, 384.0, 500.0, 0.9, 0.0]);
        data[6..12].copy_from_slice(&[10.0, 10.0, 20.0, 20.0, 0.1, 2.0]);
        let result = decode_yolo_output(&[1, 300, 6], &data, 0.25, letterbox()).unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].label, "person");
        assert!((result[0].bbox[0] - 0.2).abs() < 1e-5);
        assert!((result[0].bbox[1] - 0.2).abs() < 1e-5);
        assert!((result[0].bbox[2] - 0.6).abs() < 1e-5);
        assert!((result[0].bbox[3] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn decodes_classic_channels_first_and_applies_nms() {
        let anchors = 3usize;
        let channels = 6usize; // xywh + person + car
        let mut data = vec![0.0_f32; channels * anchors];
        for (i, (cx, cy, w, h, person)) in [
            (100.0, 200.0, 100.0, 100.0, 0.95),
            (102.0, 202.0, 100.0, 100.0, 0.90),
            (500.0, 300.0, 80.0, 80.0, 0.10),
        ]
        .into_iter()
        .enumerate()
        {
            data[i] = cx;
            data[anchors + i] = cy;
            data[2 * anchors + i] = w;
            data[3 * anchors + i] = h;
            data[4 * anchors + i] = person;
            data[5 * anchors + i] = 0.05;
        }
        let result = decode_yolo_output(&[1, 6, 3], &data, 0.25, letterbox()).unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].label, "person");
    }

    #[test]
    fn iou_is_zero_for_disjoint_boxes() {
        assert_eq!(box_iou([0.0, 0.0, 1.0, 1.0], [2.0, 2.0, 3.0, 3.0]), 0.0);
    }

    #[test]
    fn detection_cadence_uses_steady_rate_and_temporary_transition_rate() {
        let base = Instant::now();
        let steady = Duration::from_millis(500);
        let transition = Duration::from_millis(200);
        let mut cadence = DetectionCadence::new(steady, transition);

        assert_eq!(cadence.interval_at(base), steady);
        cadence.record(false, base);
        assert_eq!(cadence.interval_at(base), steady);

        let changed = base + Duration::from_secs(1);
        cadence.record(true, changed);
        assert_eq!(cadence.interval_at(changed), transition);
        assert_eq!(
            cadence.interval_at(changed + PRESENCE_TRANSITION_WINDOW),
            steady
        );

        cadence.record(true, changed + Duration::from_millis(100));
        assert_eq!(
            cadence.interval_at(changed + PRESENCE_TRANSITION_WINDOW - Duration::from_millis(1)),
            transition
        );
        assert_eq!(
            cadence.interval_at(changed + PRESENCE_TRANSITION_WINDOW),
            steady
        );

        let flipped = changed + PRESENCE_TRANSITION_WINDOW - Duration::from_millis(100);
        cadence.record(false, flipped);
        assert_eq!(
            cadence.interval_at(flipped + PRESENCE_TRANSITION_WINDOW - Duration::from_millis(1)),
            transition
        );
        assert_eq!(
            cadence.interval_at(flipped + PRESENCE_TRANSITION_WINDOW),
            steady
        );
    }

    #[test]
    fn detection_fps_defaults_to_bounded_steady_and_transition_intervals() {
        assert_eq!(analysis_interval(2.0), Duration::from_millis(500));
        assert_eq!(analysis_interval(5.0), Duration::from_millis(200));
        assert_eq!(analysis_interval(0.0), Duration::from_secs(10));
        assert!(analysis_interval(f64::NAN) >= Duration::from_millis(500));
    }
}
