use std::path::PathBuf;

use clap::{Parser, ValueEnum};
use thiserror::Error;

pub const DEFAULT_DEVICE: &str = "MacBook Pro";
pub const DEFAULT_TARGET_NAME: &str = "shaofeng";
pub const DEFAULT_PLAYLIST: &str = "谢霆锋 - Viva";
pub const DEFAULT_ABSENCE_GRACE: f64 = 2.0;
pub const DEFAULT_SESSION_GRACE: f64 = 120.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Accelerator {
    Auto,
    Mps,
    Cpu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum FaceProvider {
    Auto,
    Coreml,
    Cpu,
}

/// Native macOS face-authorized Apple Music control with YOLO presence detection.
#[derive(Debug, Clone, Parser)]
#[command(name = "insta360-preview", version, about)]
pub struct Cli {
    /// Camera localized-name substring or AVFoundation video-device index.
    #[arg(long, default_value = DEFAULT_DEVICE)]
    pub device: String,

    #[arg(long, default_value_t = 1280, value_parser = parse_positive_u32)]
    pub width: u32,

    #[arg(long, default_value_t = 720, value_parser = parse_positive_u32)]
    pub height: u32,

    #[arg(long, default_value_t = 30.0, value_parser = parse_positive_f64)]
    pub fps: f64,

    /// List AVFoundation video devices and exit.
    #[arg(long)]
    pub list_devices: bool,

    /// YOLO ONNX model (YOLO26 end-to-end `[1,300,6]` and classic `[1,84,8400]` are supported).
    #[arg(long, default_value_os_t = default_model_path())]
    pub model: PathBuf,

    #[arg(long, default_value_t = 640, value_parser = parse_positive_u32)]
    pub imgsz: u32,

    #[arg(long, default_value_t = 0.25, value_parser = parse_probability)]
    pub conf: f32,

    /// Maximum YOLO analyses per second while presence is stable.
    #[arg(long, default_value_t = 2.0, value_parser = parse_positive_f64)]
    pub detection_fps: f64,

    /// Maximum YOLO analyses per second during a short presence transition.
    #[arg(long, default_value_t = 5.0, value_parser = parse_positive_f64)]
    pub detection_transition_fps: f64,

    #[arg(long, value_enum, default_value_t = Accelerator::Auto)]
    pub accelerator: Accelerator,

    /// Load YOLO through the CPU execution provider only.
    #[arg(long)]
    pub cpu_only: bool,

    #[arg(long)]
    pub no_detect: bool,

    /// Enrolled target photo. Defaults to ./references/shaofeng.jpg.
    #[arg(long, default_value_os_t = default_reference_path())]
    pub reference: PathBuf,

    #[arg(long, default_value = DEFAULT_TARGET_NAME)]
    pub target_name: String,

    #[arg(long, value_enum, default_value_t = FaceProvider::Auto)]
    pub face_provider: FaceProvider,

    /// InsightFace buffalo_l directory containing det_10g.onnx and w600k_r50.onnx.
    #[arg(long, default_value_os_t = default_insightface_dir())]
    pub face_model_dir: PathBuf,

    #[arg(long, default_value_t = 0.45, value_parser = parse_probability)]
    pub similarity: f32,

    #[arg(long, default_value_t = 5.0, value_parser = parse_positive_f64)]
    pub recognition_fps: f64,

    #[arg(long, default_value_t = 48, value_parser = parse_positive_u32)]
    pub min_face_size: u32,

    #[arg(long, default_value_t = 3, value_parser = parse_positive_u32)]
    pub confirm_hits: u32,

    #[arg(long, default_value_t = DEFAULT_ABSENCE_GRACE, value_parser = parse_positive_f64)]
    pub absence_grace: f64,

    #[arg(long, default_value_t = DEFAULT_SESSION_GRACE, value_parser = parse_positive_f64)]
    pub session_grace: f64,

    #[arg(long, default_value = DEFAULT_PLAYLIST)]
    pub playlist: String,

    #[arg(long)]
    pub no_recognition: bool,

    #[arg(long, alias = "no-audio")]
    pub no_music: bool,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum CliValidationError {
    #[error("控制音乐需要 YOLO 判断有人或无人；只预览时请同时传 --no-music 或 --no-recognition")]
    MusicRequiresDetector,
    #[error("YOLO 模型文件不存在：{0}")]
    MissingModel(String),
    #[error("目标参考照片不存在：{0}；请使用 --reference 指定照片")]
    MissingReference(String),
    #[error("人脸模型文件不存在：{0}")]
    MissingFaceModel(String),
}

impl Cli {
    pub fn controls_music(&self) -> bool {
        !self.no_music && !self.no_recognition
    }

    pub fn validate(&self) -> Result<(), CliValidationError> {
        if self.controls_music() && self.no_detect {
            return Err(CliValidationError::MusicRequiresDetector);
        }
        if !self.no_detect && !expand_home(&self.model).is_file() {
            return Err(CliValidationError::MissingModel(
                self.model.display().to_string(),
            ));
        }
        if !self.no_recognition {
            if !expand_home(&self.reference).is_file() {
                return Err(CliValidationError::MissingReference(
                    self.reference.display().to_string(),
                ));
            }
            let dir = expand_home(&self.face_model_dir);
            for name in ["det_10g.onnx", "w600k_r50.onnx"] {
                let path = dir.join(name);
                if !path.is_file() {
                    return Err(CliValidationError::MissingFaceModel(
                        path.display().to_string(),
                    ));
                }
            }
        }
        Ok(())
    }
}

pub fn expand_home(path: &std::path::Path) -> PathBuf {
    let text = path.to_string_lossy();
    if let Some(rest) = text.strip_prefix("~/") {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    path.to_path_buf()
}

pub fn default_model_path() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_default()
        .join("Projects/Archive/x5_monitor/models/yolo26x.pt")
}

pub fn default_reference_path() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1).take(4) {
            let candidate = ancestor.join("references").join("shaofeng.jpg");
            if candidate.is_file() {
                return candidate;
            }
        }
    }
    PathBuf::from("references/shaofeng.jpg")
}

pub fn default_insightface_dir() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_default()
        .join(".insightface/models/buffalo_l")
}

fn parse_positive_u32(value: &str) -> Result<u32, String> {
    let parsed: u32 = value.parse().map_err(|_| "必须为正整数".to_string())?;
    if parsed == 0 {
        Err("必须为正整数".to_string())
    } else {
        Ok(parsed)
    }
}

fn parse_positive_f64(value: &str) -> Result<f64, String> {
    let parsed: f64 = value.parse().map_err(|_| "必须为数字".to_string())?;
    if !parsed.is_finite() || parsed <= 0.0 {
        Err("必须大于 0".to_string())
    } else {
        Ok(parsed)
    }
}

fn parse_probability(value: &str) -> Result<f32, String> {
    let parsed: f32 = value.parse().map_err(|_| "必须为数字".to_string())?;
    if !parsed.is_finite() || parsed <= 0.0 || parsed > 1.0 {
        Err("必须在 (0, 1] 范围内".to_string())
    } else {
        Ok(parsed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn music_requires_detector() {
        let mut cli = Cli::parse_from(["insta360-preview"]);
        cli.no_detect = true;
        assert_eq!(
            cli.validate(),
            Err(CliValidationError::MusicRequiresDetector)
        );
    }

    #[test]
    fn probability_validation_rejects_zero_and_nan() {
        assert!(parse_probability("0").is_err());
        assert!(parse_probability("NaN").is_err());
        assert_eq!(parse_probability("0.25"), Ok(0.25));
    }
}
