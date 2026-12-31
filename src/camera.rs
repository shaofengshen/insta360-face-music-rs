//! Native AVFoundation camera capture. Frames stay in their IOSurface-backed
//! CVPixelBuffer all the way to Metal; only inference workers request CPU reads.

use std::{
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, anyhow, bail};
use block2::RcBlock;
use dispatch2::DispatchQueue;
use objc2::{
    AnyThread, DefinedClass, MainThreadMarker,
    rc::Retained,
    runtime::{AnyObject, ProtocolObject},
};
use objc2_av_foundation::{
    AVAuthorizationStatus, AVCaptureDevice, AVCaptureDeviceInput, AVCaptureOutput,
    AVCaptureSession, AVCaptureVideoDataOutput, AVCaptureVideoDataOutputSampleBufferDelegate,
    AVMediaTypeVideo,
};
use objc2_core_media::{CMSampleBuffer, CMTime};
use objc2_core_video::{
    kCVPixelBufferHeightKey, kCVPixelBufferPixelFormatTypeKey, kCVPixelBufferWidthKey,
};
use objc2_foundation::{
    NSDictionary, NSMutableDictionary, NSNumber, NSObject, NSObjectProtocol, NSString,
};

use crate::{
    shared::{CaptureSlot, Latest, Notify},
    types::{PreviewStatus, ServiceState, VideoFrame},
};

#[derive(Debug, Clone)]
pub struct CaptureConfig {
    pub source: String,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
}

#[derive(Debug, Clone)]
pub struct CameraDeviceInfo {
    pub index: usize,
    pub name: String,
    pub unique_id: String,
}

#[allow(deprecated)]
pub fn list_video_devices() -> Result<Vec<CameraDeviceInfo>> {
    let media = unsafe { AVMediaTypeVideo }.ok_or_else(|| anyhow!("AVMediaTypeVideo 不可用"))?;
    let devices = unsafe { AVCaptureDevice::devicesWithMediaType(media) };
    let mut result = Vec::with_capacity(devices.count());
    for index in 0..devices.count() {
        let device = devices.objectAtIndex(index);
        result.push(CameraDeviceInfo {
            index,
            name: unsafe { device.localizedName() }.to_string(),
            unique_id: unsafe { device.uniqueID() }.to_string(),
        });
    }
    Ok(result)
}

#[allow(deprecated)]
fn resolve_device(source: &str) -> Result<Retained<AVCaptureDevice>> {
    let media = unsafe { AVMediaTypeVideo }.ok_or_else(|| anyhow!("AVMediaTypeVideo 不可用"))?;
    let devices = unsafe { AVCaptureDevice::devicesWithMediaType(media) };
    if let Ok(index) = source.parse::<usize>() {
        if index < devices.count() {
            return Ok(devices.objectAtIndex(index));
        }
        bail!("未检测到索引为 {index} 的摄像头");
    }
    let wanted = source.to_lowercase();
    for index in 0..devices.count() {
        let device = devices.objectAtIndex(index);
        let name = unsafe { device.localizedName() }.to_string();
        if name.to_lowercase().contains(&wanted) {
            return Ok(device);
        }
    }
    bail!("未检测到名称包含“{source}”的摄像头")
}

fn ensure_camera_permission() -> Result<()> {
    let media = unsafe { AVMediaTypeVideo }.ok_or_else(|| anyhow!("AVMediaTypeVideo 不可用"))?;
    let status = unsafe { AVCaptureDevice::authorizationStatusForMediaType(media) };
    if status == AVAuthorizationStatus::Authorized {
        return Ok(());
    }
    if status == AVAuthorizationStatus::Denied || status == AVAuthorizationStatus::Restricted {
        bail!("未获摄像头权限；请在“系统设置 → 隐私与安全性 → 摄像头”中允许当前应用");
    }
    let (sender, receiver) = std::sync::mpsc::sync_channel(1);
    let handler = RcBlock::new(move |granted: objc2::runtime::Bool| {
        let _ = sender.try_send(granted.as_bool());
    });
    unsafe {
        AVCaptureDevice::requestAccessForMediaType_completionHandler(media, &handler);
    }
    match receiver.recv_timeout(Duration::from_secs(60)) {
        Ok(true) => Ok(()),
        Ok(false) => bail!("用户拒绝了摄像头权限"),
        Err(_) => bail!("等待摄像头权限超时"),
    }
}

/// Pick an uncompressed pixel layout already exposed by the camera. 420v is
/// preferred so Metal can sample the bi-planar IOSurface directly; 420f and
/// BGRA remain available for cameras that do not offer video-range NV12.
fn preferred_pixel_format(device: &AVCaptureDevice) -> Result<u32> {
    let formats = unsafe { device.formats() };
    let mut fallback = None;
    for index in 0..formats.count() {
        let format = formats.objectAtIndex(index);
        let description = unsafe { format.formatDescription() };
        let subtype = unsafe { description.media_sub_type() };
        match subtype {
            0x3432_3076 => return Ok(subtype), // '420v'
            0x3432_3066 | 0x4247_5241 if fallback.is_none() => fallback = Some(subtype),
            _ => {}
        }
    }
    fallback.ok_or_else(|| anyhow!("摄像头没有可用的 NV12/BGRA 视频格式"))
}

/// Build explicit AVCaptureVideoDataOutput settings. On macOS the session
/// ignores the iOS-only InputPriority preset, so width and height here are
/// what make AVFoundation keep 1280x720 instead of resetting to 1920x1080.
fn output_video_settings(
    width: u32,
    height: u32,
    pixel_format: u32,
) -> Retained<NSDictionary<NSString, AnyObject>> {
    let settings: Retained<NSMutableDictionary<NSString, AnyObject>> = NSMutableDictionary::new();
    let format_key: &NSString = unsafe { kCVPixelBufferPixelFormatTypeKey.as_ref() };
    let format_value: Retained<AnyObject> =
        unsafe { Retained::cast_unchecked(NSNumber::numberWithUnsignedInt(pixel_format)) };
    settings.insert(format_key, &format_value);

    let width_key: &NSString = unsafe { kCVPixelBufferWidthKey.as_ref() };
    let width_value: Retained<AnyObject> =
        unsafe { Retained::cast_unchecked(NSNumber::numberWithUnsignedInt(width)) };
    settings.insert(width_key, &width_value);

    let height_key: &NSString = unsafe { kCVPixelBufferHeightKey.as_ref() };
    let height_value: Retained<AnyObject> =
        unsafe { Retained::cast_unchecked(NSNumber::numberWithUnsignedInt(height)) };
    settings.insert(height_key, &height_value);
    unsafe { Retained::cast_unchecked(settings) }
}

/// Clamp the requested rate to a range advertised by the format AVFoundation
/// actually selected, then apply it to the running device. At either end of a
/// range, use AVFoundation's own CMTime: cameras such as the Insta360 X5 expose
/// 30 fps as 1_000_000 / 30_000_030, and rebuilding that as 1000 / 30000 makes
/// `setActiveVideoMinFrameDuration:` throw because the value is out of range.
fn configure_frame_rate(device: &AVCaptureDevice, requested_fps: f64) -> Result<f64> {
    let active = unsafe { device.activeFormat() };
    let ranges = unsafe { active.videoSupportedFrameRateRanges() };
    let mut best: Option<(CMTime, f64)> = None;
    for index in 0..ranges.count() {
        let range = ranges.objectAtIndex(index);
        let min_fps = unsafe { range.minFrameRate() };
        let max_fps = unsafe { range.maxFrameRate() };
        let Some((duration, candidate)) = frame_duration_in_range(
            requested_fps,
            min_fps,
            max_fps,
            unsafe { range.minFrameDuration() },
            unsafe { range.maxFrameDuration() },
        ) else {
            continue;
        };
        if best
            .is_none_or(|(_, old)| (candidate - requested_fps).abs() < (old - requested_fps).abs())
        {
            best = Some((duration, candidate));
        }
    }
    let (duration, fps) = best.ok_or_else(|| anyhow!("摄像头没有公布有效的帧率范围"))?;
    unsafe { device.lockForConfiguration() }
        .map_err(|error| anyhow!("无法锁定摄像头配置：{}", error.localizedDescription()))?;
    unsafe {
        device.setActiveVideoMinFrameDuration(duration);
        device.setActiveVideoMaxFrameDuration(duration);
        device.unlockForConfiguration();
    }
    Ok(fps)
}

fn frame_duration_in_range(
    requested_fps: f64,
    min_fps: f64,
    max_fps: f64,
    min_duration: CMTime,
    max_duration: CMTime,
) -> Option<(CMTime, f64)> {
    let duration = if requested_fps >= max_fps {
        // Minimum frame duration is the fastest (maxFrameRate) endpoint.
        min_duration
    } else if requested_fps <= min_fps {
        // Maximum frame duration is the slowest (minFrameRate) endpoint.
        max_duration
    } else {
        // Nanosecond resolution keeps an interior rate close to the request
        // while remaining inside the advertised range.
        unsafe { CMTime::with_seconds(1.0 / requested_fps, 1_000_000_000) }
    };
    let seconds = unsafe { duration.seconds() };
    if !seconds.is_finite() || seconds <= 0.0 {
        return None;
    }
    Some((duration, 1.0 / seconds))
}

struct FpsMeter {
    started: Option<Instant>,
    frames: u32,
    measured: f64,
}

impl FpsMeter {
    fn new() -> Self {
        Self {
            started: None,
            frames: 0,
            measured: 0.0,
        }
    }

    fn tick(&mut self, now: Instant) -> f64 {
        match self.started {
            None => self.started = Some(now),
            Some(started) => {
                self.frames += 1;
                let elapsed = now.saturating_duration_since(started).as_secs_f64();
                if elapsed >= 1.0 {
                    self.measured = self.frames as f64 / elapsed;
                    self.started = Some(now);
                    self.frames = 0;
                }
            }
        }
        self.measured
    }
}

struct CaptureDelegateIvars {
    capture: Arc<CaptureSlot>,
    sequence: AtomicU64,
    fps: Mutex<FpsMeter>,
}

objc2::define_class!(
    #[unsafe(super(NSObject))]
    #[ivars = CaptureDelegateIvars]
    struct CaptureDelegate;

    unsafe impl NSObjectProtocol for CaptureDelegate {}

    unsafe impl AVCaptureVideoDataOutputSampleBufferDelegate for CaptureDelegate {
        #[unsafe(method(captureOutput:didOutputSampleBuffer:fromConnection:))]
        unsafe fn did_output_sample_buffer(
            &self,
            _output: &AVCaptureOutput,
            sample_buffer: &CMSampleBuffer,
            _connection: &objc2_av_foundation::AVCaptureConnection,
        ) {
            let Some(pixel_buffer) = (unsafe { sample_buffer.image_buffer() }) else {
                return;
            };
            let width = objc2_core_video::CVPixelBufferGetWidth(&pixel_buffer);
            let height = objc2_core_video::CVPixelBufferGetHeight(&pixel_buffer);
            let sequence = self.ivars().sequence.fetch_add(1, Ordering::Relaxed) + 1;
            if sequence == 1 {
                tracing::info!(
                    width,
                    height,
                    format = objc2_core_video::CVPixelBufferGetPixelFormatType(&pixel_buffer),
                    "first camera frame"
                );
            }
            let now = Instant::now();
            let measured_fps = {
                let mut meter = self.ivars().fps.lock().unwrap_or_else(|e| e.into_inner());
                meter.tick(now)
            };
            self.ivars().capture.frame.publish(VideoFrame {
                sequence,
                pixel_buffer,
                width,
                height,
                timestamp: now,
            });
            self.ivars()
                .capture
                .record_running_frame(measured_fps, width, height);
            self.ivars().capture.notify.notify();
        }
    }
);

impl CaptureDelegate {
    fn new(capture: Arc<CaptureSlot>) -> Retained<Self> {
        let this = Self::alloc().set_ivars(CaptureDelegateIvars {
            capture,
            sequence: AtomicU64::new(0),
            fps: Mutex::new(FpsMeter::new()),
        });
        unsafe { objc2::msg_send![super(this), init] }
    }
}

pub struct CaptureService {
    stop: Arc<AtomicBool>,
    wake: Arc<crate::shared::Notify>,
    handle: Option<JoinHandle<()>>,
    capture: Arc<CaptureSlot>,
}

pub struct CaptureRuntime {
    pub slot: Arc<CaptureSlot>,
}

impl CaptureRuntime {
    pub fn new(config: &CaptureConfig) -> Arc<Self> {
        Arc::new(Self {
            slot: Arc::new(CaptureSlot {
                frame: Latest::new(),
                status: RwLock::new(PreviewStatus::connecting(
                    &config.source,
                    config.width,
                    config.height,
                    config.fps,
                )),
                notify: Notify::new(),
            }),
        })
    }
}

impl CaptureService {
    pub fn start(runtime: Arc<CaptureRuntime>, config: CaptureConfig) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let capture = runtime.slot.clone();
        let capture_thread = capture.clone();
        let wake = capture.notify.clone();
        let stop_thread = stop.clone();
        let handle = thread::Builder::new()
            .name("camera-capture".into())
            .spawn(move || run_capture(capture_thread, config, stop_thread))
            .ok();
        Self {
            stop,
            wake,
            handle,
            capture,
        }
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.wake.notify();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }

    pub fn frame(&self) -> Option<VideoFrame> {
        self.capture.frame.get()
    }
}

impl Drop for CaptureService {
    fn drop(&mut self) {
        self.stop();
    }
}

fn run_capture(capture: Arc<CaptureSlot>, config: CaptureConfig, stop: Arc<AtomicBool>) {
    while !stop.load(Ordering::Acquire) {
        let connected = capture.notify.current();
        match open_capture(&capture, &config, &stop) {
            Ok(()) => {}
            Err(error) => {
                if stop.load(Ordering::Acquire) {
                    break;
                }
                let message = truncate(&format!("{error:#}"), 150);
                capture.set_status(PreviewStatus {
                    state: ServiceState::Waiting,
                    title: if message.contains("未检测到") {
                        "等待摄像头".into()
                    } else if message.contains("权限") {
                        "等待摄像头权限".into()
                    } else {
                        "画面已中断，正在重连".into()
                    },
                    detail: format!("{message}；稍后自动重试"),
                    measured_fps: 0.0,
                    width: 0,
                    height: 0,
                });
                capture.notify.wait_after(connected, Duration::from_secs(1));
            }
        }
    }
}

fn open_capture(
    capture: &Arc<CaptureSlot>,
    config: &CaptureConfig,
    stop: &Arc<AtomicBool>,
) -> Result<()> {
    ensure_camera_permission()?;
    capture.set_status(PreviewStatus {
        state: ServiceState::Connecting,
        title: "正在连接摄像头".into(),
        detail: format!(
            "{} · {}×{} @ {} fps",
            config.source, config.width, config.height, config.fps
        ),
        measured_fps: 0.0,
        width: 0,
        height: 0,
    });
    let device = resolve_device(&config.source)?;
    let pixel_format = preferred_pixel_format(&device)?;
    let session = unsafe { AVCaptureSession::new() };
    let input = unsafe { AVCaptureDeviceInput::deviceInputWithDevice_error(&device) }
        .map_err(|error| anyhow!("无法打开摄像头：{}", error.localizedDescription()))?;
    if !unsafe { session.canAddInput(&input) } {
        bail!("摄像头会话不接受该输入设备");
    }
    unsafe { session.addInput(&input) };

    let output = unsafe { AVCaptureVideoDataOutput::new() };
    unsafe { output.setAlwaysDiscardsLateVideoFrames(true) };
    let video_settings = output_video_settings(config.width, config.height, pixel_format);
    unsafe { output.setVideoSettings(Some(&video_settings)) };
    if !unsafe { session.canAddOutput(&output) } {
        bail!("摄像头会话不接受视频输出");
    }
    unsafe { session.addOutput(&output) };

    let delegate = CaptureDelegate::new(capture.clone());
    let queue = DispatchQueue::new("insta360.camera.frames", None);
    let protocol_delegate: &ProtocolObject<dyn AVCaptureVideoDataOutputSampleBufferDelegate> =
        ProtocolObject::from_ref(&*delegate);
    unsafe {
        output.setSampleBufferDelegate_queue(Some(protocol_delegate), Some(&queue));
        session.startRunning();
    }
    let negotiated_fps = match configure_frame_rate(&device, config.fps) {
        Ok(fps) => fps,
        Err(error) => {
            unsafe { session.stopRunning() };
            return Err(error);
        }
    };
    let active = unsafe { device.activeFormat().formatDescription() };
    let active_dimensions =
        unsafe { objc2_core_media::CMVideoFormatDescriptionGetDimensions(&active) };
    tracing::info!(
        requested_width = config.width,
        requested_height = config.height,
        requested_fps = config.fps,
        native_width = active_dimensions.width,
        native_height = active_dimensions.height,
        negotiated_fps,
        pixel_format,
        "camera output configured"
    );
    while !stop.load(Ordering::Acquire) {
        thread::sleep(Duration::from_millis(50));
    }
    unsafe { session.stopRunning() };
    unsafe {
        output.setSampleBufferDelegate_queue(None, None);
    }
    drop(queue);
    drop(delegate);
    drop(output);
    drop(input);
    drop(session);
    Ok(())
}

fn truncate(text: &str, max_chars: usize) -> String {
    text.chars().take(max_chars).collect()
}

#[allow(dead_code)]
fn _main_thread_type(_: MainThreadMarker) {}

#[allow(dead_code)]
fn _capture_output_context<T>(result: Result<T>) -> Result<T> {
    result.context("AVFoundation capture context")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoint_rates_keep_the_camera_advertised_frame_duration() {
        // The Insta360 X5 reports its 30 fps format with this exact rational
        // duration. Rebuilding it as 1000 / 30000 makes AVFoundation throw.
        let x5_duration = unsafe { CMTime::new(1_000_000, 30_000_030) };
        let (duration, fps) =
            frame_duration_in_range(30.0, 30.000_03, 30.000_03, x5_duration, x5_duration).unwrap();
        assert_eq!(duration, x5_duration);
        assert!((fps - 30.000_03).abs() < 1e-6);

        let fastest = unsafe { CMTime::new(1000, 30_000) };
        let slowest = unsafe { CMTime::new(1000, 15_000) };
        assert_eq!(
            frame_duration_in_range(30.0, 15.0, 30.0, fastest, slowest),
            Some((fastest, 30.0))
        );
        assert_eq!(
            frame_duration_in_range(60.0, 15.0, 30.0, fastest, slowest),
            Some((fastest, 30.0))
        );
        assert_eq!(
            frame_duration_in_range(10.0, 15.0, 30.0, fastest, slowest),
            Some((slowest, 15.0))
        );
    }

    #[test]
    fn interior_rate_uses_nanosecond_resolution() {
        let (duration, fps) = frame_duration_in_range(
            24.0,
            15.0,
            30.0,
            unsafe { CMTime::new(1000, 30_000) },
            unsafe { CMTime::new(1000, 15_000) },
        )
        .unwrap();
        assert_eq!(duration.timescale, 1_000_000_000);
        assert!((fps - 24.0).abs() < 1e-5);
    }
}
