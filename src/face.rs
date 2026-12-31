//! Native InsightFace buffalo_l pipeline: SCRFD face detection + 5-point
//! alignment + ArcFace embedding, executed through ONNX Runtime.

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, anyhow, bail};
use image::ImageReader;
use ort::{ep, session::Session, value::Tensor};

use crate::{
    config::{FaceProvider, expand_home},
    shared::{CaptureSlot, Notify, RecognitionSlot},
    types::{FaceObservation, RecognitionBatch, RecognitionStatus, ServiceState, VideoFrame},
    vision::{Letterbox, letterbox_nchw, letterbox_nchw_rgb8, warp_affine_rgb, warp_affine_rgb8},
    yolo::build_session,
};

const SCRFD_SIZE: usize = 640;
const ARCFACE_SIZE: usize = 112;
const SCRFD_STRIDES: [usize; 3] = [8, 16, 32];
const SCRFD_ANCHORS: usize = 2;
const ARCFACE_DESTINATION: [[f32; 2]; 5] = [
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
];

#[derive(Debug, Clone)]
pub struct FaceConfig {
    pub model_dir: std::path::PathBuf,
    pub reference_path: std::path::PathBuf,
    pub target_name: String,
    pub similarity_threshold: f32,
    pub detector_threshold: f32,
    pub min_face_pixels: f32,
    pub max_analysis_fps: f64,
    pub provider: FaceProvider,
}

#[derive(Debug, Clone)]
struct ScrfdDetection {
    bbox: [f32; 4],
    score: f32,
    landmarks: [[f32; 2]; 5],
}

struct FaceRunner {
    detector: Session,
    recognizer: Session,
    reference_embedding: Vec<f32>,
    detector_threshold: f32,
    similarity_threshold: f32,
    min_face_pixels: f32,
    provider: &'static str,
}

impl FaceRunner {
    fn load(config: &FaceConfig) -> Result<Self> {
        let dir = expand_home(&config.model_dir);
        let detection_path = dir.join("det_10g.onnx");
        let recognition_path = dir.join("w600k_r50.onnx");
        let (detector, recognizer, provider) = match config.provider {
            FaceProvider::Cpu => (
                build_session(&detection_path, false, ep::coreml::ComputeUnits::CPUOnly, 2)?,
                build_session(
                    &recognition_path,
                    false,
                    ep::coreml::ComputeUnits::CPUOnly,
                    2,
                )?,
                "CPU",
            ),
            FaceProvider::Coreml => (
                build_session(&detection_path, true, ep::coreml::ComputeUnits::All, 2)?,
                build_session(&recognition_path, true, ep::coreml::ComputeUnits::All, 2)?,
                "CoreML",
            ),
            FaceProvider::Auto => {
                let detector =
                    build_session(&detection_path, true, ep::coreml::ComputeUnits::All, 2);
                match detector {
                    Ok(detector) => {
                        match build_session(
                            &recognition_path,
                            true,
                            ep::coreml::ComputeUnits::All,
                            2,
                        ) {
                            Ok(recognizer) => (detector, recognizer, "CoreML"),
                            Err(error) => {
                                tracing::warn!(%error, "CoreML ArcFace failed; using CPU");
                                (
                                    detector,
                                    build_session(
                                        &recognition_path,
                                        false,
                                        ep::coreml::ComputeUnits::CPUOnly,
                                        2,
                                    )?,
                                    "CoreML",
                                )
                            }
                        }
                    }
                    Err(error) => {
                        tracing::warn!(%error, "CoreML SCRFD failed; using CPU for face recognition");
                        (
                            build_session(
                                &detection_path,
                                false,
                                ep::coreml::ComputeUnits::CPUOnly,
                                2,
                            )?,
                            build_session(
                                &recognition_path,
                                false,
                                ep::coreml::ComputeUnits::CPUOnly,
                                2,
                            )?,
                            "CPU",
                        )
                    }
                }
            }
        };

        let reference_path = expand_home(&config.reference_path);
        let reference = ImageReader::open(&reference_path)
            .with_context(|| format!("无法打开目标参考照片：{}", reference_path.display()))?
            .decode()
            .with_context(|| format!("无法解码目标参考照片：{}", reference_path.display()))?
            .to_rgb8();
        let (rw, rh) = (reference.width() as usize, reference.height() as usize);
        let reference_rgb = reference.as_raw();

        let mut runner = Self {
            detector,
            recognizer,
            reference_embedding: Vec::new(),
            detector_threshold: config.detector_threshold,
            similarity_threshold: config.similarity_threshold,
            min_face_pixels: config.min_face_pixels,
            provider,
        };
        let faces = runner.detect_rgb8(rw, rh, reference_rgb)?;
        if faces.len() != 1 {
            if faces.is_empty() {
                bail!("目标参考照片中未检测到人脸");
            }
            bail!(
                "目标参考照片中检测到 {} 张脸，请使用仅含目标一人的照片",
                faces.len()
            );
        }
        let matrix = estimate_norm(&faces[0].landmarks, ARCFACE_SIZE)?;
        let (input, _) = warp_affine_rgb8(
            rw,
            rh,
            reference_rgb,
            &matrix,
            ARCFACE_SIZE,
            ARCFACE_SIZE,
            127.5,
            128.0,
        )?;
        let embedding = runner.recognize_input(input)?;
        runner.reference_embedding = normalize(&embedding)?;
        Ok(runner)
    }

    fn detect_rgb8(
        &mut self,
        width: usize,
        height: usize,
        rgb: &[u8],
    ) -> Result<Vec<ScrfdDetection>> {
        let (input, letterbox) = letterbox_nchw_rgb8(width, height, rgb, SCRFD_SIZE, 127.5, 128.0)?;
        self.detect_preprocessed(input, letterbox)
    }

    fn detect_frame(&mut self, frame: &VideoFrame) -> Result<Vec<ScrfdDetection>> {
        let (input, letterbox) = letterbox_nchw(frame, SCRFD_SIZE, 127.5, 128.0)?;
        self.detect_preprocessed(input, letterbox)
    }

    fn detect_preprocessed(
        &mut self,
        input: Vec<f32>,
        letterbox: Letterbox,
    ) -> Result<Vec<ScrfdDetection>> {
        let tensor = Tensor::from_array((
            [1_usize, 3, SCRFD_SIZE, SCRFD_SIZE],
            input.into_boxed_slice(),
        ))
        .map_err(|e| anyhow!(e.to_string()))?;
        let outputs = self
            .detector
            .run(ort::inputs![tensor])
            .map_err(|e| anyhow!(e.to_string()))?;
        if outputs.len() < 9 {
            bail!("SCRFD 输出数量不足：期望 9 个张量，实际 {}", outputs.len());
        }
        let mut scores = Vec::with_capacity(outputs.len());
        let mut boxes = Vec::with_capacity(outputs.len());
        let mut keypoints = Vec::with_capacity(outputs.len());
        for index in 0..outputs.len() {
            let output = &outputs[index];
            let (_, values) = output
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow!(e.to_string()))?;
            // Keep the raw slice only through this function; copy into owned
            // vectors so the outputs can be released immediately.
            match index {
                0..=2 => scores.push(values.to_vec()),
                3..=5 => boxes.push(values.to_vec()),
                _ => keypoints.push(values.to_vec()),
            }
        }
        decode_scrfd(
            &scores,
            &boxes,
            &keypoints,
            self.detector_threshold,
            letterbox,
        )
    }

    fn recognize_input(&mut self, input: Vec<f32>) -> Result<Vec<f32>> {
        let tensor = Tensor::from_array((
            [1_usize, 3, ARCFACE_SIZE, ARCFACE_SIZE],
            input.into_boxed_slice(),
        ))
        .map_err(|e| anyhow!(e.to_string()))?;
        let outputs = self
            .recognizer
            .run(ort::inputs![tensor])
            .map_err(|e| anyhow!(e.to_string()))?;
        if outputs.len() == 0 {
            bail!("ArcFace 没有返回特征张量");
        }
        let output = &outputs[0];
        let (_, values) = output
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!(e.to_string()))?;
        Ok(values.to_vec())
    }

    fn analyze_frame(
        &mut self,
        frame: &VideoFrame,
    ) -> Result<(Vec<FaceObservation>, bool, Option<f32>)> {
        let detections = self.detect_frame(frame)?;
        let mut observations = Vec::with_capacity(detections.len());
        let mut best_similarity: Option<f32> = None;
        for detection in detections {
            let pixel_width = (detection.bbox[2] - detection.bbox[0]).max(0.0);
            let pixel_height = (detection.bbox[3] - detection.bbox[1]).max(0.0);
            let similarity = if pixel_width.min(pixel_height) >= self.min_face_pixels {
                let matrix = estimate_norm(&detection.landmarks, ARCFACE_SIZE)?;
                let (input, _) =
                    warp_affine_rgb(frame, &matrix, ARCFACE_SIZE, ARCFACE_SIZE, 127.5, 128.0)?;
                let embedding = self.recognize_input(input)?;
                let normalized = normalize(&embedding)?;
                let value = cosine_similarity(&self.reference_embedding, &normalized)?;
                best_similarity = Some(best_similarity.map_or(value, |old| old.max(value)));
                Some(value)
            } else {
                None
            };
            let width = frame.width as f32;
            let height = frame.height as f32;
            observations.push(FaceObservation {
                bbox: [
                    (detection.bbox[0] / width).clamp(0.0, 1.0),
                    (detection.bbox[1] / height).clamp(0.0, 1.0),
                    (detection.bbox[2] / width).clamp(0.0, 1.0),
                    (detection.bbox[3] / height).clamp(0.0, 1.0),
                ],
                detection_score: detection.score,
                similarity,
                matched: similarity.is_some_and(|value| value >= self.similarity_threshold),
            });
        }
        let present = observations.iter().any(|face| face.matched);
        Ok((observations, present, best_similarity))
    }
}

fn decode_scrfd(
    score_groups: &[Vec<f32>],
    box_groups: &[Vec<f32>],
    keypoint_groups: &[Vec<f32>],
    threshold: f32,
    letterbox: Letterbox,
) -> Result<Vec<ScrfdDetection>> {
    let mut candidates = Vec::new();
    for (level, stride) in SCRFD_STRIDES.into_iter().enumerate() {
        let grid_height = SCRFD_SIZE / stride;
        let grid_width = SCRFD_SIZE / stride;
        let count = grid_height * grid_width * SCRFD_ANCHORS;
        let scores = &score_groups[level];
        let boxes = &box_groups[level];
        let keypoints = &keypoint_groups[level];
        if scores.len() < count {
            bail!(
                "SCRFD stride {stride} 分数长度不足：{} < {count}",
                scores.len()
            );
        }
        if boxes.len() < count * 4 {
            bail!("SCRFD stride {stride} 边界框长度不足");
        }
        if keypoints.len() < count * 10 {
            bail!("SCRFD stride {stride} 关键点长度不足");
        }
        for y in 0..grid_height {
            for x in 0..grid_width {
                for anchor in 0..SCRFD_ANCHORS {
                    let index = (y * grid_width + x) * SCRFD_ANCHORS + anchor;
                    let score = scores[index];
                    if !score.is_finite() || score < threshold {
                        continue;
                    }
                    let cx = (x * stride) as f32;
                    let cy = (y * stride) as f32;
                    let b = &boxes[index * 4..index * 4 + 4];
                    let stride_f = stride as f32;
                    let map_x = |value: f32| (value - letterbox.pad_x) / letterbox.scale;
                    let map_y = |value: f32| (value - letterbox.pad_y) / letterbox.scale;
                    let bbox = [
                        map_x(cx - b[0] * stride_f),
                        map_y(cy - b[1] * stride_f),
                        map_x(cx + b[2] * stride_f),
                        map_y(cy + b[3] * stride_f),
                    ];
                    let kp = &keypoints[index * 10..index * 10 + 10];
                    let mut landmarks = [[0.0_f32; 2]; 5];
                    for (point, landmark) in landmarks.iter_mut().enumerate() {
                        landmark[0] = map_x(cx + kp[point * 2] * stride_f);
                        landmark[1] = map_y(cy + kp[point * 2 + 1] * stride_f);
                    }
                    candidates.push(ScrfdDetection {
                        bbox,
                        score,
                        landmarks,
                    });
                }
            }
        }
    }
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<ScrfdDetection> = Vec::new();
    for candidate in candidates {
        if kept.len() >= 100 {
            break;
        }
        // Intersection over union on raw pixel coordinates.
        let overlaps = kept
            .iter()
            .any(|existing| raw_iou(existing.bbox, candidate.bbox) > 0.4);
        if !overlaps {
            kept.push(candidate);
        }
    }
    Ok(kept)
}

fn raw_iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let x1 = a[0].max(b[0]);
    let y1 = a[1].max(b[1]);
    let x2 = a[2].min(b[2]);
    let y2 = a[3].min(b[3]);
    let inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = area_a + area_b - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

/// Estimate the inverse similarity transform mapping ArcFace's canonical
/// output pixels back to the source image. This is the direction required by
/// the inverse warp in `warp_chw`; matrix layout matches `cv2.warpAffine`
/// (the forward matrix must therefore be inverted here).
pub fn estimate_norm(landmarks: &[[f32; 2]; 5], image_size: usize) -> Result<[f32; 6]> {
    if image_size == 0 {
        bail!("人脸对齐输出尺寸必须大于 0");
    }
    let ratio = image_size as f32 / 112.0;
    let mut normal = [[0.0_f32; 4]; 4];
    let mut rhs = [0.0_f32; 4];
    for (index, source) in landmarks.iter().enumerate() {
        let target = [
            ARCFACE_DESTINATION[index][0] * ratio,
            ARCFACE_DESTINATION[index][1] * ratio,
        ];
        let (x, y) = (source[0], source[1]);
        // qx = a*x - b*y + tx; qy = b*x + a*y + ty
        let rows = [[x, -y, 1.0, 0.0], [y, x, 0.0, 1.0]];
        let q = [target[0], target[1]];
        for (r, row) in rows.iter().enumerate() {
            for i in 0..4 {
                rhs[i] += row[i] * q[r];
                for j in 0..4 {
                    normal[i][j] += row[i] * row[j];
                }
            }
        }
    }
    let solution = solve_4x4(normal, rhs).ok_or_else(|| anyhow!("无法从人脸关键点估计对齐矩阵"))?;
    // `solution` maps source landmarks to canonical coordinates:
    //   forward = [a, -b, tx; b, a, ty].
    // The warper samples the source at canonical-output positions, so return
    // its inverse. If det = a*a + b*b, then
    //   inverse = [a/det, b/det, (-a*tx - b*ty)/det;
    //              -b/det, a/det, (b*tx - a*ty)/det].
    let (a, b, tx, ty) = (solution[0], solution[1], solution[2], solution[3]);
    let det = a * a + b * b;
    if !det.is_finite() || det <= 1e-12 {
        bail!("无法从人脸关键点估计可逆的对齐矩阵");
    }
    Ok([
        a / det,
        b / det,
        (-a * tx - b * ty) / det,
        -b / det,
        a / det,
        (b * tx - a * ty) / det,
    ])
}

fn solve_4x4(mut a: [[f32; 4]; 4], mut b: [f32; 4]) -> Option<[f32; 4]> {
    for column in 0..4 {
        let mut pivot = column;
        for row in column + 1..4 {
            if a[row][column].abs() > a[pivot][column].abs() {
                pivot = row;
            }
        }
        if a[pivot][column].abs() < 1e-6 {
            return None;
        }
        if pivot != column {
            a.swap(pivot, column);
            b.swap(pivot, column);
        }
        let divisor = a[column][column];
        for value in &mut a[column][column..] {
            *value /= divisor;
        }
        b[column] /= divisor;
        for row in 0..4 {
            if row == column {
                continue;
            }
            let factor = a[row][column];
            for j in column..4 {
                a[row][j] -= factor * a[column][j];
            }
            b[row] -= factor * b[column];
        }
    }
    Some(b)
}

pub fn normalize(values: &[f32]) -> Result<Vec<f32>> {
    if values.is_empty() || values.iter().any(|v| !v.is_finite()) {
        bail!("人脸特征为空或包含无效数值");
    }
    let norm = values.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm <= 1e-12 {
        bail!("人脸特征长度为零");
    }
    Ok(values.iter().map(|v| *v / norm).collect())
}

pub fn cosine_similarity(first: &[f32], second: &[f32]) -> Result<f32> {
    if first.is_empty() || first.len() != second.len() {
        bail!("人脸特征维度不一致");
    }
    if first.iter().chain(second).any(|v| !v.is_finite()) {
        bail!("人脸特征包含无效数值");
    }
    let dot = first.iter().zip(second).map(|(a, b)| a * b).sum::<f32>();
    let norm_a = first.iter().map(|v| v * v).sum::<f32>().sqrt();
    let norm_b = second.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm_a <= 1e-12 || norm_b <= 1e-12 {
        bail!("人脸特征长度为零");
    }
    Ok(dot / (norm_a * norm_b))
}

pub struct RecognitionService {
    stop: Arc<AtomicBool>,
    notify: Arc<Notify>,
    enabled_notify: Arc<Notify>,
    handle: Option<JoinHandle<()>>,
}

pub struct RecognitionRuntime {
    pub slot: Arc<RecognitionSlot>,
}

impl RecognitionRuntime {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            slot: {
                let slot = RecognitionSlot::new();
                *slot.status.write().unwrap_or_else(|e| e.into_inner()) = RecognitionStatus {
                    state: ServiceState::Loading,
                    title: "正在加载人脸识别模型".into(),
                    ..Default::default()
                };
                slot
            },
        })
    }
}

impl RecognitionService {
    pub fn start(
        capture: Arc<CaptureSlot>,
        runtime: Arc<RecognitionRuntime>,
        config: FaceConfig,
    ) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let notify = capture.notify.clone();
        let enabled_notify = runtime.slot.enabled_notify();
        let stop_thread = stop.clone();
        let handle = thread::Builder::new()
            .name("face-recognition".into())
            .spawn(move || run_recognition(capture, runtime, config, stop_thread))
            .ok();
        Self {
            stop,
            notify,
            enabled_notify,
            handle,
        }
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.notify.notify();
        self.enabled_notify.notify();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for RecognitionService {
    fn drop(&mut self) {
        self.stop();
    }
}

fn run_recognition(
    capture: Arc<CaptureSlot>,
    runtime: Arc<RecognitionRuntime>,
    config: FaceConfig,
    stop: Arc<AtomicBool>,
) {
    runtime.slot.set_status(RecognitionStatus {
        state: ServiceState::Loading,
        title: "正在加载人脸识别模型".into(),
        detail: format!("正在读取 {} 的参考照片", config.target_name),
        ..Default::default()
    });
    let mut runner = match FaceRunner::load(&config) {
        Ok(runner) => runner,
        Err(error) => {
            if !stop.load(Ordering::Acquire) {
                runtime.slot.set_status(RecognitionStatus {
                    state: ServiceState::Error,
                    title: "人脸识别不可用".into(),
                    detail: truncate(&format!("{error:#}"), 180),
                    ..Default::default()
                });
            }
            return;
        }
    };
    let provider = runner.provider;
    runtime.slot.set_status(RecognitionStatus {
        state: ServiceState::Running,
        title: format!("正在等待 {}", config.target_name),
        provider: provider.into(),
        detail: format!("已登记 {} 的参考照片", config.target_name),
        ..Default::default()
    });

    let mut last_sequence = 0u64;
    let mut next_analysis = Instant::now();
    let interval = Duration::from_secs_f64(1.0 / config.max_analysis_fps.max(0.1));
    let mut latencies = Vec::with_capacity(16);
    let mut warmup = true;
    let mut recognition_active = true;
    while !stop.load(Ordering::Acquire) {
        if !runtime.slot.is_enabled() {
            if recognition_active {
                runtime.slot.set_status(RecognitionStatus {
                    state: ServiceState::Waiting,
                    title: "人脸识别按需待机".into(),
                    provider: provider.into(),
                    detail: "等待下一次身份确认".into(),
                    ..Default::default()
                });
                recognition_active = false;
            }
            // Do not wake up with camera frames while recognition is not
            // needed. The control notification supplies both enable and stop
            // wakeups; the timeout is only a defensive fallback.
            loop {
                let observed = runtime.slot.enabled_notify().current();
                if runtime.slot.is_enabled() || stop.load(Ordering::Acquire) {
                    break;
                }
                runtime
                    .slot
                    .enabled_notify()
                    .wait_after(observed, Duration::from_secs(1));
            }
            continue;
        }
        if !recognition_active {
            recognition_active = true;
            next_analysis = Instant::now();
            runtime.slot.set_status(RecognitionStatus {
                state: ServiceState::Running,
                title: format!("正在等待 {}", config.target_name),
                provider: provider.into(),
                detail: format!("已登记 {} 的参考照片", config.target_name),
                ..Default::default()
            });
        }
        let observed = capture.notify.current();
        let Some(frame) = capture.frame.get() else {
            capture
                .notify
                .wait_after(observed, Duration::from_millis(100));
            continue;
        };
        let now = Instant::now();
        if frame.sequence == last_sequence || now < next_analysis {
            capture
                .notify
                .wait_after(observed, Duration::from_millis(20));
            continue;
        }
        last_sequence = frame.sequence;
        next_analysis = now + interval;
        let started = Instant::now();
        match runner.analyze_frame(&frame) {
            Ok((faces, target_present, best_similarity)) => {
                let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
                if !warmup {
                    if latencies.len() == 16 {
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
                let fps = if latencies.is_empty() {
                    0.0
                } else {
                    1000.0 / mean_ms
                };
                runtime.slot.batch.publish(RecognitionBatch {
                    frame_sequence: frame.sequence,
                    face_count: faces.len(),
                    faces,
                    target_present,
                    best_similarity,
                    inference_ms: elapsed_ms,
                    completed_at: Instant::now(),
                });
                runtime.slot.set_status(RecognitionStatus {
                    state: ServiceState::Running,
                    title: if target_present {
                        format!("已识别 {}", config.target_name)
                    } else {
                        format!("未识别到 {}", config.target_name)
                    },
                    provider: provider.into(),
                    inference_ms: mean_ms,
                    measured_fps: fps,
                    face_count: runtime
                        .slot
                        .batch
                        .get()
                        .map_or(0, |batch| batch.faces.len()),
                    best_similarity,
                    target_present,
                    detail: String::new(),
                });
            }
            Err(error) => {
                runtime.slot.set_status(RecognitionStatus {
                    state: ServiceState::Error,
                    title: "人脸识别不可用".into(),
                    provider: provider.into(),
                    detail: truncate(&format!("{error:#}"), 180),
                    ..Default::default()
                });
                thread::sleep(Duration::from_millis(50));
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

    #[test]
    fn cosine_similarity_handles_scale_and_opposites() {
        assert!((cosine_similarity(&[1.0, 0.0], &[3.0, 0.0]).unwrap() - 1.0).abs() < 1e-6);
        assert!(cosine_similarity(&[1.0, 0.0], &[0.0, 1.0]).unwrap().abs() < 1e-6);
        assert!((cosine_similarity(&[1.0, 0.0], &[-2.0, 0.0]).unwrap() + 1.0).abs() < 1e-6);
    }

    #[test]
    fn cosine_similarity_rejects_invalid_vectors() {
        assert!(cosine_similarity(&[0.0, 0.0], &[1.0, 0.0]).is_err());
        assert!(cosine_similarity(&[1.0], &[1.0, 2.0]).is_err());
        assert!(cosine_similarity(&[f32::NAN], &[1.0]).is_err());
    }

    #[test]
    fn alignment_maps_canonical_points_to_identity() {
        let matrix = estimate_norm(&ARCFACE_DESTINATION, 112).unwrap();
        let expected = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        for (actual, wanted) in matrix.iter().zip(expected) {
            assert!((actual - wanted).abs() < 1e-4, "{matrix:?}");
        }
    }

    #[test]
    fn alignment_inverse_maps_canonical_points_to_source_landmarks() {
        let source = ARCFACE_DESTINATION
            .map(|[x, y]| [140.0 + 0.8 * x + 0.12 * y, 75.0 - 0.12 * x + 0.8 * y]);
        let matrix = estimate_norm(&source, 112).unwrap();
        for (canonical, expected) in ARCFACE_DESTINATION.into_iter().zip(source) {
            let actual = [
                matrix[0] * canonical[0] + matrix[1] * canonical[1] + matrix[2],
                matrix[3] * canonical[0] + matrix[4] * canonical[1] + matrix[5],
            ];
            assert!(
                (actual[0] - expected[0]).abs() < 0.02 && (actual[1] - expected[1]).abs() < 0.02,
                "canonical point {canonical:?} mapped to {actual:?}, expected {expected:?}; matrix={matrix:?}"
            );
        }
    }

    #[test]
    fn scrfd_decoder_filters_scores_and_maps_letterbox() {
        let mut score = vec![0.0_f32; (80 * 80 * 2) + (40 * 40 * 2) + (20 * 20 * 2)];
        let mut boxes = vec![0.0_f32; score.len() * 4];
        let kps = vec![0.0_f32; score.len() * 10];
        let offset8 = 80 * 80 * 2;
        // One anchor in the stride-16 grid.
        let index16 = offset8 + (10 * 40 + 20) * 2;
        score[index16] = 0.9;
        boxes[index16 * 4..index16 * 4 + 4].copy_from_slice(&[1.0, 1.0, 1.0, 1.0]);
        let letterbox = Letterbox {
            original_width: 1280,
            original_height: 720,
            input_size: 640,
            resized_width: 640,
            resized_height: 360,
            pad_x: 0.0,
            pad_y: 140.0,
            scale: 0.5,
        };
        let scores = [
            score[..offset8].to_vec(),
            score[offset8..offset8 + 40 * 40 * 2].to_vec(),
            score[offset8 + 40 * 40 * 2..].to_vec(),
        ];
        let boxes = [
            boxes[..offset8 * 4].to_vec(),
            boxes[offset8 * 4..(offset8 + 40 * 40 * 2) * 4].to_vec(),
            boxes[(offset8 + 40 * 40 * 2) * 4..].to_vec(),
        ];
        let kps = [
            kps[..offset8 * 10].to_vec(),
            kps[offset8 * 10..(offset8 + 40 * 40 * 2) * 10].to_vec(),
            kps[(offset8 + 40 * 40 * 2) * 10..].to_vec(),
        ];
        let faces = decode_scrfd(&scores, &boxes, &kps, 0.5, letterbox).unwrap();
        assert_eq!(faces.len(), 1);
        let face = &faces[0];
        assert!((face.bbox[0] - (20.0 * 16.0 - 16.0) / 0.5).abs() < 1e-4);
        assert!((face.bbox[1] - ((10.0 * 16.0 - 16.0) - 140.0) / 0.5).abs() < 1e-4);
    }

    #[test]
    #[ignore = "loads the real buffalo_l ONNX models from ~/.insightface"]
    fn buffalo_reference_smoke() {
        let home = std::env::var_os("HOME").expect("HOME");
        let model_dir = std::path::PathBuf::from(&home).join(".insightface/models/buffalo_l");
        let reference_path =
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("references/shaofeng.jpg");
        let config = FaceConfig {
            model_dir,
            reference_path,
            target_name: "shaofeng".into(),
            similarity_threshold: 0.45,
            detector_threshold: 0.5,
            min_face_pixels: 48.0,
            max_analysis_fps: 5.0,
            provider: FaceProvider::Cpu,
        };
        let runner = FaceRunner::load(&config).expect("load buffalo_l and enroll reference face");
        assert_eq!(runner.reference_embedding.len(), 512);
        let norm = runner
            .reference_embedding
            .iter()
            .map(|value| value * value)
            .sum::<f32>()
            .sqrt();
        assert!((norm - 1.0).abs() < 1e-4);
    }
}
