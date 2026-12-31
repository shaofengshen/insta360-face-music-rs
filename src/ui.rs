//! Native AppKit window, status footer and box labels. Video and boxes are
//! rendered by Metal; AppKit only owns a few text layers and event handling.

use std::{
    cell::{Cell, RefCell},
    ffi::c_void,
    ptr::NonNull,
    rc::Rc,
    sync::Arc,
    time::Instant,
};

use anyhow::{Result, anyhow};
use block2::RcBlock;
use objc2::{
    DefinedClass, MainThreadMarker, MainThreadOnly,
    rc::Retained,
    runtime::{AnyObject, ProtocolObject},
};
use objc2_app_kit::{
    NSApplication, NSApplicationActivationPolicy, NSApplicationDelegate, NSBackingStoreType,
    NSColor, NSEvent, NSEventMask, NSEventType, NSFont, NSLineBreakMode, NSTextAlignment,
    NSTextField, NSView, NSWindow, NSWindowStyleMask,
};
use objc2_foundation::{
    NSNotification, NSObject, NSObjectProtocol, NSPoint, NSRect, NSSize, NSString, NSTimer,
};
use objc2_metal::MTLPixelFormat;
use objc2_metal_kit::{MTKView, MTKViewDelegate};

use crate::{
    renderer::{MetalRenderer, fit_rect, hsv_color},
    shared::{CaptureSlot, DetectionSlot, MusicSlot, RecognitionSlot},
    types::{MusicState, ServiceState},
};

const FOOTER_HEIGHT: f64 = 42.0;
const INITIAL_WIDTH: f64 = 1120.0;
const INITIAL_HEIGHT: f64 = 602.0;

pub struct AppDelegateIvars {
    shutdown: RefCell<Option<Box<dyn FnMut()>>>,
}

objc2::define_class!(
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "Insta360PreviewAppDelegate"]
    #[ivars = AppDelegateIvars]
    pub struct AppDelegate;

    unsafe impl NSObjectProtocol for AppDelegate {}

    unsafe impl NSApplicationDelegate for AppDelegate {
        #[unsafe(method(applicationShouldTerminateAfterLastWindowClosed:))]
        fn should_terminate_after_last_window_closed(&self, _sender: &NSApplication) -> bool {
            true
        }

        #[unsafe(method(applicationWillTerminate:))]
        fn will_terminate(&self, _notification: &NSNotification) {
            if let Some(mut shutdown) = self.ivars().shutdown.borrow_mut().take() {
                shutdown();
            }
        }
    }
);

impl AppDelegate {
    pub fn new(mtm: MainThreadMarker, shutdown: impl FnMut() + 'static) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(AppDelegateIvars {
            shutdown: RefCell::new(Some(Box::new(shutdown))),
        });
        unsafe { objc2::msg_send![super(this), init] }
    }
}

#[derive(Clone, PartialEq, Eq)]
struct OverlayKey {
    detection: Option<(u64, Instant, bool)>,
    recognition: Option<(u64, Instant, bool)>,
    viewport: (u64, u64),
}

pub struct PreviewUi {
    mtm: MainThreadMarker,
    window: Retained<NSWindow>,
    root: Retained<NSView>,
    video: Retained<MTKView>,
    _renderer: Retained<MetalRenderer>,
    dot: Retained<NSTextField>,
    title: Retained<NSTextField>,
    metrics: Retained<NSTextField>,
    hint: Retained<NSTextField>,
    labels: RefCell<Vec<Retained<NSTextField>>>,
    last_overlay_key: RefCell<Option<OverlayKey>>,
    capture: Arc<CaptureSlot>,
    detector: Option<Arc<DetectionSlot>>,
    recognizer: Option<Arc<RecognitionSlot>>,
    music: Option<Arc<MusicSlot>>,
    target_name: String,
    _last_size: Cell<(i64, i64)>,
}

impl PreviewUi {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        mtm: MainThreadMarker,
        window_title: String,
        capture: Arc<CaptureSlot>,
        detector: Option<Arc<DetectionSlot>>,
        recognizer: Option<Arc<RecognitionSlot>>,
        music: Option<Arc<MusicSlot>>,
        target_name: String,
        preferred_fps: f64,
    ) -> Result<Rc<Self>> {
        let renderer =
            MetalRenderer::new(mtm, capture.clone(), detector.clone(), recognizer.clone())?;
        let video = MTKView::new(mtm);
        video.setDevice(Some(&*renderer.device()));
        video.setColorPixelFormat(MTLPixelFormat::BGRA8Unorm);
        video.setFramebufferOnly(true);
        video.setClearColor(objc2_metal::MTLClearColor {
            red: 7.0 / 255.0,
            green: 9.0 / 255.0,
            blue: 12.0 / 255.0,
            alpha: 1.0,
        });
        video.setPreferredFramesPerSecond(preferred_fps.round().clamp(1.0, 60.0) as isize);
        video.setFrame(nsrect(
            0.0,
            FOOTER_HEIGHT,
            INITIAL_WIDTH,
            INITIAL_HEIGHT - FOOTER_HEIGHT,
        ));
        video.setAutoresizingMask(
            objc2_app_kit::NSAutoresizingMaskOptions::ViewWidthSizable
                | objc2_app_kit::NSAutoresizingMaskOptions::ViewHeightSizable,
        );
        let delegate: &ProtocolObject<dyn MTKViewDelegate> = ProtocolObject::from_ref(&*renderer);
        video.setDelegate(Some(delegate));

        let style = NSWindowStyleMask::Titled
            | NSWindowStyleMask::Closable
            | NSWindowStyleMask::Miniaturizable
            | NSWindowStyleMask::Resizable;
        let window = unsafe {
            NSWindow::initWithContentRect_styleMask_backing_defer(
                NSWindow::alloc(mtm),
                nsrect(0.0, 0.0, INITIAL_WIDTH, INITIAL_HEIGHT),
                style,
                NSBackingStoreType::Buffered,
                false,
            )
        };
        window.setTitle(&NSString::from_str(&window_title));
        window.setMinSize(NSSize {
            width: 640.0,
            height: 400.0,
        });
        window.setBackgroundColor(Some(&color([7.0 / 255.0, 9.0 / 255.0, 12.0 / 255.0, 1.0])));
        window.center();

        let root = NSView::new(mtm);
        root.setFrame(nsrect(0.0, 0.0, INITIAL_WIDTH, INITIAL_HEIGHT));
        root.addSubview(&video);
        let dot = footer_label(mtm, "●", 13.0, false);
        let title = footer_label(mtm, "", 13.0, true);
        let metrics = footer_label(mtm, "", 13.0, false);
        let hint = footer_label(mtm, "双击或 F 全屏  ·  Q 退出", 13.0, false);
        root.addSubview(&dot);
        root.addSubview(&title);
        root.addSubview(&metrics);
        root.addSubview(&hint);
        window.setContentView(Some(&root));

        let ui = Rc::new(Self {
            mtm,
            window,
            root,
            video,
            _renderer: renderer,
            dot,
            title,
            metrics,
            hint,
            labels: RefCell::new(Vec::new()),
            last_overlay_key: RefCell::new(None),
            capture,
            detector,
            recognizer,
            music,
            target_name,
            _last_size: Cell::new((INITIAL_WIDTH as i64, INITIAL_HEIGHT as i64)),
        });
        ui.tick();
        Ok(ui)
    }

    #[allow(deprecated)]
    pub fn show(&self) {
        self.window.makeKeyAndOrderFront(None);
        NSApplication::sharedApplication(self.mtm).activateIgnoringOtherApps(true);
    }

    pub fn window(&self) -> &NSWindow {
        &self.window
    }

    pub fn toggle_fullscreen(&self) {
        self.window.toggleFullScreen(None);
    }

    pub fn exit_fullscreen(&self) {
        let mask = self.window.styleMask();
        if mask.contains(NSWindowStyleMask::FullScreen) {
            self.window.toggleFullScreen(None);
        }
    }

    pub fn quit(&self) {
        let app = NSApplication::sharedApplication(self.mtm);
        app.terminate(None);
    }

    pub fn tick(&self) {
        self.update_status();
        self.update_overlay_labels();
    }

    fn update_status(&self) {
        let capture = self.capture.status();
        let detection = self.detector.as_ref().map(|s| s.status());
        let recognition = self.recognizer.as_ref().map(|s| s.status());
        let music = self.music.as_ref().map(|s| s.status());
        let mut title;
        let mut metrics;
        let mut dot_color = [0.35, 0.66, 1.0, 1.0];
        let mut metrics_color = [0.68, 0.73, 0.78, 1.0];

        match capture.state {
            ServiceState::Waiting => {
                dot_color = [0.949, 0.678, 0.294, 1.0];
                title = capture.title.clone();
                metrics = capture.detail.clone();
            }
            ServiceState::Connecting | ServiceState::Loading | ServiceState::Error => {
                title = capture.title.clone();
                metrics = capture.detail.clone();
            }
            ServiceState::Running => {
                let preview_fps = if capture.measured_fps > 0.0 {
                    format!("{:.1} fps", capture.measured_fps)
                } else {
                    "测量中".into()
                };
                let size = format!("{}×{}", capture.width, capture.height);
                if let Some(recognition) = recognition.as_ref() {
                    let recognition_idle = recognition.state == ServiceState::Waiting
                        && music
                            .as_ref()
                            .is_some_and(|music| music.state != MusicState::Idle);
                    if recognition.state == ServiceState::Running || recognition_idle {
                        dot_color = if recognition_idle {
                            match music.as_ref().map(|music| music.state) {
                                Some(MusicState::Playing) => [0.216, 0.843, 0.514, 1.0],
                                Some(MusicState::Paused | MusicState::Error) => {
                                    [0.949, 0.678, 0.294, 1.0]
                                }
                                _ => [0.35, 0.66, 1.0, 1.0],
                            }
                        } else if recognition.target_present {
                            [0.216, 0.843, 0.514, 1.0]
                        } else {
                            [0.35, 0.66, 1.0, 1.0]
                        };
                        title = if recognition_idle {
                            format!("按需身份确认 · {size}")
                        } else if recognition.target_present {
                            format!("{} 已识别 · {size}", self.target_name)
                        } else {
                            format!("正在识别 {} · {size}", self.target_name)
                        };
                        if let Some(music) = music.as_ref() {
                            match music.state {
                                MusicState::Error => title.push_str(" · Apple Music 不可用"),
                                MusicState::Playing => {
                                    title.push_str(&format!(" · 正在播放《{}》", music.track))
                                }
                                MusicState::Paused => {
                                    title.push_str(" · 音乐已暂停，宽限期内有任何人出现就会续播")
                                }
                                MusicState::Resuming => {
                                    title.push_str(" · 正在继续播放刚才暂停的歌曲")
                                }
                                MusicState::Stopping => {
                                    title.push_str(" · YOLO 确认无人，正在暂停音乐")
                                }
                                MusicState::Starting => {
                                    title.push_str(" · 人脸已授权，正在选择音乐")
                                }
                                MusicState::Idle => {}
                                MusicState::Finished => {
                                    title.push_str(" · 音乐已由用户控制，等待重新接管或本轮结束")
                                }
                            }
                        }
                        if detection
                            .as_ref()
                            .is_some_and(|status| status.state == ServiceState::Error)
                        {
                            title.push_str(" · YOLO 不可用");
                        }
                        metrics = if recognition_idle {
                            format!("预览 {preview_fps}  ·  人脸识别按需待机")
                        } else {
                            let inference = if recognition.measured_fps > 0.0 {
                                format!("{:.0} ms", recognition.inference_ms)
                            } else {
                                format!("预热 {:.0} ms", recognition.inference_ms)
                            };
                            let similarity = recognition
                                .best_similarity
                                .map_or_else(|| "--".into(), |value| format!("{value:.2}"));
                            format!(
                                "预览 {preview_fps}  ·  人脸 {} {inference}  ·  {} 张脸  ·  最高相似度 {similarity}",
                                recognition.provider, recognition.face_count
                            )
                        };
                        if let Some(detection) = detection
                            .as_ref()
                            .filter(|s| s.state == ServiceState::Running)
                        {
                            metrics
                                .push_str(&format!("  ·  YOLO {} 个目标", detection.object_count));
                        }
                    } else if recognition.state == ServiceState::Error {
                        dot_color = [0.949, 0.678, 0.294, 1.0];
                        title = format!("实时预览 · {size}");
                        metrics_color = dot_color;
                        metrics = format!(
                            "预览 {preview_fps}  ·  人脸识别不可用：{}",
                            recognition.detail.chars().take(62).collect::<String>()
                        );
                    } else {
                        title = format!("实时预览 · {size}");
                        metrics = format!("预览 {preview_fps}  ·  人脸识别：{}", recognition.title);
                    }
                } else if let Some(detection) = detection.as_ref() {
                    if detection.state == ServiceState::Running {
                        dot_color = [0.216, 0.843, 0.514, 1.0];
                        title = format!("实时检测 · {size}");
                        if let Some(music) = music.as_ref() {
                            match music.state {
                                MusicState::Error => title.push_str(" · Apple Music 不可用"),
                                MusicState::Playing => {
                                    title.push_str(&format!(" · 正在播放《{}》", music.track))
                                }
                                MusicState::Paused => {
                                    title.push_str(" · 音乐已暂停，宽限期内有任何人出现就会续播")
                                }
                                _ => {}
                            }
                        }
                        let inference = if detection.measured_fps > 0.0 {
                            format!(
                                "{:.0} ms · {:.1} fps",
                                detection.inference_ms, detection.measured_fps
                            )
                        } else {
                            format!("预热 {:.0} ms", detection.inference_ms)
                        };
                        metrics = format!(
                            "预览 {preview_fps}  ·  YOLO {} {}  ·  {inference}  ·  {} 个目标",
                            detection.device, detection.precision, detection.object_count
                        );
                    } else if detection.state == ServiceState::Error {
                        dot_color = [0.949, 0.678, 0.294, 1.0];
                        title = format!("实时预览 · {size}");
                        metrics_color = dot_color;
                        metrics = format!(
                            "预览 {preview_fps}  ·  YOLO 检测不可用：{}",
                            detection.detail.chars().take(55).collect::<String>()
                        );
                    } else {
                        dot_color = [0.216, 0.843, 0.514, 1.0];
                        title = format!("实时预览 · {size}");
                        metrics = format!("预览 {preview_fps}  ·  YOLO：{}", detection.title);
                    }
                } else {
                    dot_color = [0.216, 0.843, 0.514, 1.0];
                    title = capture.title.clone();
                    metrics = format!("{} × {}  ·  {preview_fps}", capture.width, capture.height);
                }
            }
        }

        self.dot.setTextColor(Some(&color(dot_color)));
        self.title
            .setTextColor(Some(&color([0.91, 0.93, 0.95, 1.0])));
        self.metrics.setTextColor(Some(&color(metrics_color)));
        self.hint
            .setTextColor(Some(&color([0.40, 0.44, 0.50, 1.0])));
        self.title.setStringValue(&NSString::from_str(&title));
        self.metrics.setStringValue(&NSString::from_str(&metrics));
        self.layout_footer();
    }

    fn layout_footer(&self) {
        let width = self.root.bounds().size.width;
        self.dot.sizeToFit();
        self.title.sizeToFit();
        self.metrics.sizeToFit();
        self.hint.sizeToFit();
        let dot_size = self.dot.frame().size;
        let title_size = self.title.frame().size;
        let hint_size = self.hint.frame().size;
        let hidden_hint = width < 1040.0;
        self.hint.setHidden(hidden_hint);
        let y_dot = (FOOTER_HEIGHT - dot_size.height) / 2.0;
        self.dot
            .setFrame(nsrect(18.0, y_dot, dot_size.width, dot_size.height));
        let title_x = 18.0 + dot_size.width + 9.0;
        self.title.setFrame(nsrect(
            title_x,
            (FOOTER_HEIGHT - title_size.height) / 2.0,
            title_size.width,
            title_size.height,
        ));
        let hint_x = width - 18.0 - hint_size.width;
        self.hint.setFrame(nsrect(
            hint_x,
            (FOOTER_HEIGHT - hint_size.height) / 2.0,
            hint_size.width,
            hint_size.height,
        ));
        let right = if hidden_hint {
            width - 18.0
        } else {
            hint_x - 9.0
        };
        let metrics_size = self.metrics.frame().size;
        let available = (right - (title_x + title_size.width + 9.0)).max(60.0);
        self.metrics.setFrame(nsrect(
            title_x + title_size.width + 9.0,
            (FOOTER_HEIGHT - metrics_size.height) / 2.0,
            metrics_size.width.min(available),
            metrics_size.height,
        ));
    }

    fn update_overlay_labels(&self) {
        let capture_running = self.capture.status().state == ServiceState::Running;
        let now = Instant::now();
        let detection = if capture_running {
            self.detector.as_ref().and_then(|slot| {
                let status = slot.status();
                if status.state != ServiceState::Running {
                    return None;
                }
                slot.batch.get().map(|batch| {
                    let fresh = now.saturating_duration_since(batch.completed_at)
                        <= crate::types::BOX_STALE_AFTER;
                    let key = (batch.frame_sequence, batch.completed_at, fresh);
                    (batch, key)
                })
            })
        } else {
            None
        };
        let recognition = if capture_running {
            self.recognizer.as_ref().and_then(|slot| {
                let status = slot.status();
                if status.state != ServiceState::Running {
                    return None;
                }
                slot.batch.get().map(|batch| {
                    let fresh = now.saturating_duration_since(batch.completed_at)
                        <= crate::types::BOX_STALE_AFTER;
                    let key = (batch.frame_sequence, batch.completed_at, fresh);
                    (batch, key)
                })
            })
        } else {
            None
        };
        let size = self.video.bounds().size;
        let viewport = (
            (size.width * 2.0).round() as u64,
            (size.height * 2.0).round() as u64,
        );
        let key = OverlayKey {
            detection: detection.as_ref().map(|(_, key)| *key),
            recognition: recognition.as_ref().map(|(_, key)| *key),
            viewport,
        };
        let changed = self.last_overlay_key.borrow().as_ref() != Some(&key);
        self._last_size.set((viewport.0 as i64, viewport.1 as i64));
        if !changed {
            return;
        }
        {
            let mut labels = self.labels.borrow_mut();
            for label in labels.drain(..) {
                label.removeFromSuperview();
            }
        }
        *self.last_overlay_key.borrow_mut() = Some(key);

        let Some(frame) = self.capture.frame.get() else {
            return;
        };
        let rect = fit_rect(
            (size.width as f32, size.height as f32),
            (frame.width as f32, frame.height as f32),
        );
        let mut labels = self.labels.borrow_mut();
        if let Some((batch, _)) = detection.as_ref().filter(|(_, key)| key.2) {
            for detection in &batch.detections {
                let rgba = hsv_color((detection.class_id as f32 * 137.508) % 360.0, 0.73, 1.0);
                let text = format!("{}  {:.0}%", detection.label, detection.confidence * 100.0);
                let label = overlay_label(self.mtm, &text, rgba);
                let s = label.frame().size;
                let label_w = s.width as f32;
                let label_h = s.height as f32;
                let x = rect.0 + detection.bbox[0] * rect.2;
                let top = rect.1 + detection.bbox[1] * rect.3;
                let mut label_top = top - label_h - 2.0;
                if label_top < rect.1 {
                    label_top = top + 2.0;
                }
                label_top = label_top.clamp(rect.1, rect.1 + rect.3 - label_h);
                let x = x.clamp(rect.0, rect.0 + rect.2 - label_w);
                let y_root = FOOTER_HEIGHT + size.height - (label_top + label_h) as f64;
                label.setFrame(nsrect(x as f64, y_root, s.width, s.height));
                self.root.addSubview(&label);
                labels.push(label);
            }
        }
        if let Some((batch, _)) = recognition.as_ref().filter(|(_, key)| key.2) {
            for face in &batch.faces {
                let rgba = if face.matched {
                    [0.208, 0.878, 0.541, 1.0]
                } else {
                    [0.333, 0.722, 1.0, 1.0]
                };
                let text = match face.similarity {
                    None => "人脸过小".to_string(),
                    Some(value) if face.matched => format!("{}  {value:.2}", self.target_name),
                    Some(value) => format!("未匹配  {value:.2}"),
                };
                let label = overlay_label(self.mtm, &text, rgba);
                let s = label.frame().size;
                let label_w = s.width as f32;
                let label_h = s.height as f32;
                let x = rect.0 + face.bbox[0] * rect.2;
                let top = rect.1 + face.bbox[1] * rect.3;
                let box_height = (face.bbox[3] - face.bbox[1]) * rect.3;
                let mut label_top = top + box_height + 2.0;
                if label_top + label_h > rect.1 + rect.3 {
                    label_top = top - label_h - 2.0;
                }
                label_top = label_top.clamp(rect.1, rect.1 + rect.3 - label_h);
                let x = x.clamp(rect.0, rect.0 + rect.2 - label_w);
                let y_root = FOOTER_HEIGHT + size.height - (label_top + label_h) as f64;
                label.setFrame(nsrect(x as f64, y_root, s.width, s.height));
                self.root.addSubview(&label);
                labels.push(label);
            }
        }
    }
}

fn footer_label(mtm: MainThreadMarker, text: &str, size: f64, bold: bool) -> Retained<NSTextField> {
    let label = NSTextField::labelWithString(&NSString::from_str(text), mtm);
    label.setBezeled(false);
    label.setDrawsBackground(false);
    label.setEditable(false);
    label.setSelectable(false);
    let font = if bold {
        NSFont::boldSystemFontOfSize(size)
    } else {
        NSFont::systemFontOfSize(size)
    };
    label.setFont(Some(&font));
    label.setTextColor(Some(&color([0.68, 0.73, 0.78, 1.0])));
    label
}

fn overlay_label(mtm: MainThreadMarker, text: &str, rgba: [f32; 4]) -> Retained<NSTextField> {
    let label = NSTextField::labelWithString(&NSString::from_str(text), mtm);
    label.setBezeled(false);
    label.setBordered(false);
    label.setEditable(false);
    label.setSelectable(false);
    label.setDrawsBackground(true);
    label.setBackgroundColor(Some(&color(rgba)));
    label.setTextColor(Some(&color([0.027, 0.063, 0.094, 1.0])));
    label.setAlignment(NSTextAlignment::Center);
    label.setLineBreakMode(NSLineBreakMode::ByClipping);
    label.setFont(Some(&NSFont::boldSystemFontOfSize(12.0)));
    label.sizeToFit();
    let size = label.frame().size;
    label.setFrame(nsrect(0.0, 0.0, size.width + 14.0, size.height + 6.0));
    label
}

fn color(rgba: [f32; 4]) -> Retained<NSColor> {
    NSColor::colorWithSRGBRed_green_blue_alpha(
        rgba[0] as f64,
        rgba[1] as f64,
        rgba[2] as f64,
        rgba[3] as f64,
    )
}

fn nsrect(x: f64, y: f64, width: f64, height: f64) -> NSRect {
    NSRect {
        origin: NSPoint { x, y },
        size: NSSize { width, height },
    }
}

pub fn start_ui_timer(ui: &Rc<PreviewUi>) -> Retained<NSTimer> {
    let weak = Rc::downgrade(ui);
    let callback = RcBlock::new(move |_timer: NonNull<NSTimer>| {
        if let Some(ui) = weak.upgrade() {
            ui.tick();
        }
    });
    unsafe { NSTimer::scheduledTimerWithTimeInterval_repeats_block(0.1, true, &callback) }
}

pub fn install_event_monitor(ui: &Rc<PreviewUi>) -> Option<Retained<AnyObject>> {
    let ui = ui.clone();
    let callback = RcBlock::new(move |event: NonNull<NSEvent>| -> *mut NSEvent {
        let event = unsafe { event.as_ref() };
        if event.r#type() == NSEventType::LeftMouseDown && event.clickCount() == 2 {
            ui.toggle_fullscreen();
            return std::ptr::null_mut();
        }
        if event.r#type() == NSEventType::KeyDown {
            match event.keyCode() {
                3 | 103 => {
                    ui.toggle_fullscreen();
                    return std::ptr::null_mut();
                }
                53 => {
                    ui.exit_fullscreen();
                    return std::ptr::null_mut();
                }
                12 => {
                    ui.quit();
                    return std::ptr::null_mut();
                }
                _ => {}
            }
        }
        event as *const NSEvent as *mut NSEvent
    });
    unsafe {
        NSEvent::addLocalMonitorForEventsMatchingMask_handler(
            NSEventMask::KeyDown | NSEventMask::LeftMouseDown,
            &callback,
        )
    }
}

#[allow(deprecated)]
pub fn prepare_application(mtm: MainThreadMarker) -> Retained<NSApplication> {
    let app = NSApplication::sharedApplication(mtm);
    app.setActivationPolicy(NSApplicationActivationPolicy::Regular);
    app.activateIgnoringOtherApps(true);
    app
}

#[allow(dead_code)]
fn _pointer_safety(_: *const c_void) {}

#[allow(dead_code)]
fn _error_context(result: Result<()>) -> Result<()> {
    result.map_err(|error| anyhow!("{error:#}"))
}
