use std::sync::{
    Arc, Condvar, Mutex, RwLock,
    atomic::{AtomicBool, Ordering},
};
use std::time::Duration;

use crate::types::{
    DetectionBatch, DetectionStatus, MusicStatus, PreviewStatus, RecognitionBatch,
    RecognitionStatus, VideoFrame,
};

/// Latest-value slot. Producers overwrite old values so slow consumers never
/// create an unbounded frame or inference queue.
#[derive(Debug)]
pub struct Latest<T>(RwLock<Option<T>>);

impl<T: Clone> Latest<T> {
    pub fn new() -> Arc<Self> {
        Arc::new(Self(RwLock::new(None)))
    }

    pub fn publish(&self, value: T) {
        *self.0.write().unwrap_or_else(|e| e.into_inner()) = Some(value);
    }

    pub fn get(&self) -> Option<T> {
        self.0.read().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

#[derive(Debug)]
pub struct CaptureSlot {
    pub frame: Arc<Latest<VideoFrame>>,
    pub status: RwLock<PreviewStatus>,
    pub notify: Arc<Notify>,
}

impl CaptureSlot {
    pub fn status(&self) -> PreviewStatus {
        self.status
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn set_status(&self, status: PreviewStatus) {
        *self.status.write().unwrap_or_else(|e| e.into_inner()) = status;
    }

    pub fn state(&self) -> crate::types::ServiceState {
        self.status.read().unwrap_or_else(|e| e.into_inner()).state
    }

    /// Hot path from the AVFoundation callback: mutate the existing status in
    /// place so a 30 fps preview does not allocate strings for every frame.
    pub fn record_running_frame(&self, measured_fps: f64, width: usize, height: usize) {
        let mut status = self.status.write().unwrap_or_else(|e| e.into_inner());
        if status.state != crate::types::ServiceState::Running {
            status.state = crate::types::ServiceState::Running;
            status.title.clear();
            status.title.push_str("实时预览");
        }
        status.measured_fps = measured_fps;
        status.width = width;
        status.height = height;
    }
}

/// Monotonic wake-up counter used instead of millisecond polling by inference
/// workers. Waiting threads sleep until a frame arrives or the stop signal is
/// sent.
#[derive(Debug, Default)]
pub struct Notify {
    generation: Mutex<u64>,
    ready: Condvar,
}

impl Notify {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn notify(&self) {
        let mut generation = self.generation.lock().unwrap_or_else(|e| e.into_inner());
        *generation = generation.wrapping_add(1);
        self.ready.notify_all();
    }

    /// Wait until the generation differs from `observed`, or timeout expires.
    pub fn wait_after(&self, observed: u64, timeout: Duration) -> u64 {
        let generation = self.generation.lock().unwrap_or_else(|e| e.into_inner());
        if *generation != observed {
            return *generation;
        }
        let (generation, _) = self
            .ready
            .wait_timeout(generation, timeout)
            .unwrap_or_else(|e| e.into_inner());
        *generation
    }

    pub fn current(&self) -> u64 {
        *self.generation.lock().unwrap_or_else(|e| e.into_inner())
    }
}

#[derive(Debug)]
pub struct DetectionSlot {
    pub batch: Arc<Latest<DetectionBatch>>,
    pub status: RwLock<DetectionStatus>,
}

impl DetectionSlot {
    pub fn status(&self) -> DetectionStatus {
        self.status
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn set_status(&self, status: DetectionStatus) {
        *self.status.write().unwrap_or_else(|e| e.into_inner()) = status;
    }
}

#[derive(Debug)]
pub struct RecognitionSlot {
    pub batch: Arc<Latest<RecognitionBatch>>,
    pub status: RwLock<RecognitionStatus>,
    enabled: AtomicBool,
    enabled_notify: Arc<Notify>,
}

impl RecognitionSlot {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            batch: Latest::new(),
            status: RwLock::new(RecognitionStatus::default()),
            // Standalone recognition (without music control) stays active. The
            // music state machine explicitly disables it once identity is no
            // longer needed for authorization.
            enabled: AtomicBool::new(true),
            enabled_notify: Notify::new(),
        })
    }

    pub fn set_enabled(&self, enabled: bool) {
        let previous = self.enabled.swap(enabled, Ordering::AcqRel);
        if previous != enabled {
            self.enabled_notify.notify();
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Acquire)
    }

    pub fn enabled_notify(&self) -> Arc<Notify> {
        Arc::clone(&self.enabled_notify)
    }

    pub fn status(&self) -> RecognitionStatus {
        self.status
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn set_status(&self, status: RecognitionStatus) {
        *self.status.write().unwrap_or_else(|e| e.into_inner()) = status;
    }
}

#[derive(Debug)]
pub struct MusicSlot {
    pub status: RwLock<MusicStatus>,
}

impl MusicSlot {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            status: RwLock::new(MusicStatus::default()),
        })
    }

    pub fn status(&self) -> MusicStatus {
        self.status
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn set_status(&self, status: MusicStatus) {
        *self.status.write().unwrap_or_else(|e| e.into_inner()) = status;
    }
}
