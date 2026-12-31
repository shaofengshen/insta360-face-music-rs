use std::sync::Arc;

use clap::Parser;
use insta360_preview::{
    camera::{CaptureConfig, CaptureRuntime, CaptureService, list_video_devices},
    config::Cli,
    face::{FaceConfig, RecognitionRuntime, RecognitionService},
    music::{AppleMusicClient, MusicBackend, MusicConfig, MusicService},
    shared::{DetectionSlot, MusicSlot, RecognitionSlot},
    ui::{AppDelegate, PreviewUi, install_event_monitor, prepare_application, start_ui_timer},
    yolo::{DetectionRuntime, DetectionService, YoloConfig},
};
use objc2::{MainThreadMarker, runtime::ProtocolObject};
use tracing_subscriber::EnvFilter;

fn main() {
    let cli = Cli::parse();
    if cli.list_devices {
        match list_video_devices() {
            Ok(devices) if devices.is_empty() => {
                println!("未发现可用输入设备。请检查 USB 连接和终端/应用的相机权限。");
            }
            Ok(devices) => {
                for device in devices {
                    println!(
                        "{:>2}  {:<10}  {}  ({})",
                        device.index, "video", device.name, device.unique_id
                    );
                }
            }
            Err(error) => {
                eprintln!("无法枚举摄像头：{error:#}");
                std::process::exit(1);
            }
        }
        return;
    }
    if let Err(error) = cli.validate() {
        eprintln!("{error}");
        std::process::exit(2);
    }

    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_ansi(false)
        .with_target(false)
        .try_init();

    let mtm = MainThreadMarker::new().expect("-- 图形界面必须在主线程运行");
    let app = prepare_application(mtm);

    let capture_config = CaptureConfig {
        source: cli.device.clone(),
        width: cli.width,
        height: cli.height,
        fps: cli.fps,
    };
    let capture_runtime = CaptureRuntime::new(&capture_config);
    let capture_slot = capture_runtime.slot.clone();
    let mut capture_service = CaptureService::start(capture_runtime, capture_config);

    let mut detector_service = None;
    let mut detection_slot: Option<Arc<DetectionSlot>> = None;
    if !cli.no_detect {
        let runtime = DetectionRuntime::new();
        detection_slot = Some(runtime.slot.clone());
        let service = DetectionService::start(
            capture_slot.clone(),
            runtime,
            YoloConfig {
                model_path: cli.model.clone(),
                input_size: cli.imgsz as usize,
                confidence: cli.conf,
                steady_analysis_fps: cli.detection_fps,
                transition_analysis_fps: cli.detection_transition_fps,
                use_coreml: cli.accelerator != insta360_preview::config::Accelerator::Cpu,
                cpu_only: cli.cpu_only,
            },
        );
        detector_service = Some(service);
    }

    let target_name = {
        let trimmed = cli.target_name.trim();
        if trimmed.is_empty() {
            insta360_preview::config::DEFAULT_TARGET_NAME.to_string()
        } else {
            trimmed.to_string()
        }
    };
    let mut recognition_service = None;
    let mut recognition_slot: Option<Arc<RecognitionSlot>> = None;
    if !cli.no_recognition {
        let runtime = RecognitionRuntime::new();
        recognition_slot = Some(runtime.slot.clone());
        let service = RecognitionService::start(
            capture_slot.clone(),
            runtime,
            FaceConfig {
                model_dir: cli.face_model_dir.clone(),
                reference_path: cli.reference.clone(),
                target_name: target_name.clone(),
                similarity_threshold: cli.similarity,
                detector_threshold: 0.5,
                min_face_pixels: cli.min_face_size as f32,
                max_analysis_fps: cli.recognition_fps,
                provider: cli.face_provider,
            },
        );
        recognition_service = Some(service);
    }

    let mut music_service = None;
    let mut music_slot: Option<Arc<MusicSlot>> = None;
    if cli.controls_music() {
        let rec_slot = recognition_slot
            .clone()
            .expect("validated recognition slot for music");
        let det_slot = detection_slot
            .clone()
            .expect("validated detection slot for music");
        let recognizer_source: Arc<dyn insta360_preview::music::RecognitionSource> = rec_slot;
        let detector_source: Arc<dyn insta360_preview::music::PresenceSource> = det_slot;
        let backend = Arc::new(AppleMusicClient::new(std::time::Duration::from_secs(10)));
        let backend_trait: Arc<dyn MusicBackend> = backend;
        let slot = MusicSlot::new();
        music_slot = Some(slot.clone());
        let service = MusicService::start(
            recognizer_source,
            detector_source,
            backend_trait,
            MusicConfig {
                playlist: cli.playlist.clone(),
                confirm_hits: cli.confirm_hits,
                absence_grace: std::time::Duration::from_secs_f64(cli.absence_grace),
                session_grace: std::time::Duration::from_secs_f64(cli.session_grace),
                command_timeout: std::time::Duration::from_secs(10),
                ..Default::default()
            },
            target_name.clone(),
            slot,
        );
        music_service = Some(service);
    }

    let window_suffix = if cli.no_recognition {
        if cli.no_detect {
            "实时预览"
        } else {
            "YOLO 实时检测"
        }
    } else {
        "人脸识别 · Apple Music"
    };
    let window_title = format!("{} · {window_suffix}", cli.device);
    let ui = match PreviewUi::new(
        mtm,
        window_title,
        capture_slot,
        detection_slot,
        recognition_slot,
        music_slot,
        target_name,
        cli.fps,
    ) {
        Ok(ui) => ui,
        Err(error) => {
            eprintln!("无法初始化界面：{error:#}");
            let mut detector_service = detector_service.take();
            let mut recognition_service = recognition_service.take();
            if let Some(service) = detector_service.as_mut() {
                service.stop();
            }
            if let Some(service) = recognition_service.as_mut() {
                service.stop();
            }
            capture_service.stop();
            std::process::exit(1);
        }
    };
    let timer = start_ui_timer(&ui);
    let event_monitor = install_event_monitor(&ui);

    let app_delegate = AppDelegate::new(mtm, move || {
        if let Some(service) = music_service.as_mut() {
            service.stop();
        }
        if let Some(service) = detector_service.as_mut() {
            service.stop();
        }
        if let Some(service) = recognition_service.as_mut() {
            service.stop();
        }
        capture_service.stop();
    });
    app.setDelegate(Some(ProtocolObject::from_ref(&*app_delegate)));

    ui.show();
    app.run();

    drop(event_monitor);
    drop(timer);
    drop(app_delegate);
    drop(ui);
}
