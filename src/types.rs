use std::time::{Duration, Instant};

use objc2_core_foundation::CFRetained;
use objc2_core_video::CVPixelBuffer;

pub const BOX_STALE_AFTER: Duration = Duration::from_millis(1500);

/// A retained, IOSurface-backed camera frame. Cloning this type only retains the
/// CoreVideo object; pixel data is never copied by the preview path.
#[derive(Clone, Debug)]
pub struct VideoFrame {
    pub sequence: u64,
    pub pixel_buffer: CFRetained<CVPixelBuffer>,
    pub width: usize,
    pub height: usize,
    pub timestamp: Instant,
}

// CVPixelBuffer is immutable while locked read-only, and CFRetain/CFRelease are
// thread-safe. Preview, recognition and detection only take read-only access.
unsafe impl Send for VideoFrame {}
unsafe impl Sync for VideoFrame {}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ServiceState {
    #[default]
    Loading,
    Connecting,
    Running,
    Waiting,
    Error,
}

#[derive(Debug, Clone)]
pub struct PreviewStatus {
    pub state: ServiceState,
    pub title: String,
    pub detail: String,
    pub measured_fps: f64,
    pub width: usize,
    pub height: usize,
}

impl PreviewStatus {
    pub fn connecting(source: &str, width: u32, height: u32, fps: f64) -> Self {
        Self {
            state: ServiceState::Connecting,
            title: "正在查找摄像头".into(),
            detail: format!("{source} · {width}×{height} @ {fps} fps"),
            measured_fps: 0.0,
            width: 0,
            height: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Detection {
    pub class_id: usize,
    pub label: String,
    pub confidence: f32,
    /// Normalized (x1, y1, x2, y2), relative to the original camera frame.
    pub bbox: [f32; 4],
}

#[derive(Debug, Clone)]
pub struct DetectionBatch {
    pub frame_sequence: u64,
    pub detections: Vec<Detection>,
    pub inference_ms: f64,
    pub completed_at: Instant,
}

impl DetectionBatch {
    pub fn person_present(&self) -> bool {
        self.detections
            .iter()
            .any(|d| d.class_id == 0 || d.label.trim().eq_ignore_ascii_case("person"))
    }
}

#[derive(Debug, Clone, Default)]
pub struct DetectionStatus {
    pub state: ServiceState,
    pub title: String,
    pub device: String,
    pub precision: String,
    pub inference_ms: f64,
    pub measured_fps: f64,
    pub object_count: usize,
    pub detail: String,
}

#[derive(Debug, Clone)]
pub struct FaceObservation {
    pub bbox: [f32; 4],
    pub detection_score: f32,
    pub similarity: Option<f32>,
    pub matched: bool,
}

#[derive(Debug, Clone)]
pub struct RecognitionBatch {
    pub frame_sequence: u64,
    pub face_count: usize,
    pub faces: Vec<FaceObservation>,
    pub target_present: bool,
    pub best_similarity: Option<f32>,
    pub inference_ms: f64,
    pub completed_at: Instant,
}

#[derive(Debug, Clone, Default)]
pub struct RecognitionStatus {
    pub state: ServiceState,
    pub title: String,
    pub provider: String,
    pub inference_ms: f64,
    pub measured_fps: f64,
    pub face_count: usize,
    pub best_similarity: Option<f32>,
    pub target_present: bool,
    pub detail: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MusicState {
    #[default]
    Idle,
    Starting,
    Playing,
    Stopping,
    Paused,
    Resuming,
    Finished,
    Error,
}

impl MusicState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Starting => "starting",
            Self::Playing => "playing",
            Self::Stopping => "stopping",
            Self::Paused => "paused",
            Self::Resuming => "resuming",
            Self::Finished => "finished",
            Self::Error => "error",
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct MusicStatus {
    pub state: MusicState,
    pub track: String,
    pub detail: String,
}
