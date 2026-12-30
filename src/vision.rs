//! CPU access to camera pixel buffers for model inputs. The preview never calls
//! this module: it samples the same IOSurface directly in Metal.

use std::ffi::c_void;

use anyhow::{Result, anyhow, bail};
use objc2_core_foundation::CFRetained;
use objc2_core_video::{
    CVPixelBuffer, CVPixelBufferGetBaseAddress, CVPixelBufferGetBaseAddressOfPlane,
    CVPixelBufferGetBytesPerRowOfPlane, CVPixelBufferGetHeight, CVPixelBufferGetHeightOfPlane,
    CVPixelBufferGetPixelFormatType, CVPixelBufferGetPlaneCount, CVPixelBufferGetWidth,
    CVPixelBufferGetWidthOfPlane, CVPixelBufferLockBaseAddress, CVPixelBufferLockFlags,
    CVPixelBufferUnlockBaseAddress, kCVPixelFormatType_32BGRA,
    kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
    kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
};

use crate::types::VideoFrame;

#[derive(Debug, Clone, Copy)]
pub enum PixelLayout {
    Nv12 { full_range: bool },
    Bgra,
}

pub fn pixel_layout(buffer: &CVPixelBuffer) -> Result<PixelLayout> {
    let format = CVPixelBufferGetPixelFormatType(buffer);
    if format == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange {
        Ok(PixelLayout::Nv12 { full_range: true })
    } else if format == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange {
        Ok(PixelLayout::Nv12 { full_range: false })
    } else if format == kCVPixelFormatType_32BGRA {
        Ok(PixelLayout::Bgra)
    } else {
        bail!("不支持的摄像头像素格式：0x{format:08x}")
    }
}

struct LockedPixelBuffer<'a> {
    buffer: &'a CVPixelBuffer,
}

impl<'a> LockedPixelBuffer<'a> {
    fn new(buffer: &'a CVPixelBuffer) -> Result<Self> {
        let result =
            unsafe { CVPixelBufferLockBaseAddress(buffer, CVPixelBufferLockFlags::ReadOnly) };
        if result != 0 {
            bail!("无法只读锁定摄像头像素缓冲区（CVReturn={result}）");
        }
        Ok(Self { buffer })
    }
}

impl Drop for LockedPixelBuffer<'_> {
    fn drop(&mut self) {
        unsafe {
            CVPixelBufferUnlockBaseAddress(self.buffer, CVPixelBufferLockFlags::ReadOnly);
        }
    }
}

struct Plane<'a> {
    ptr: *const u8,
    stride: usize,
    width: usize,
    height: usize,
    _marker: std::marker::PhantomData<&'a [u8]>,
}

impl Plane<'_> {
    #[inline]
    unsafe fn at(&self, x: usize, y: usize) -> u8 {
        unsafe { *self.ptr.add(y * self.stride + x) }
    }
}

struct BufferAccess<'a> {
    layout: PixelLayout,
    width: usize,
    height: usize,
    first: Plane<'a>,
    second: Option<Plane<'a>>,
}

impl<'a> BufferAccess<'a> {
    fn new(buffer: &'a CVPixelBuffer) -> Result<Self> {
        let layout = pixel_layout(buffer)?;
        let width = CVPixelBufferGetWidth(buffer);
        let height = CVPixelBufferGetHeight(buffer);
        let make_plane = |index: usize, width: usize, height: usize| -> Result<Plane<'a>> {
            let ptr = CVPixelBufferGetBaseAddressOfPlane(buffer, index) as *const u8;
            if ptr.is_null() {
                bail!("摄像头像素平面不可访问");
            }
            Ok(Plane {
                ptr,
                stride: CVPixelBufferGetBytesPerRowOfPlane(buffer, index),
                width,
                height,
                _marker: std::marker::PhantomData,
            })
        };
        match layout {
            PixelLayout::Nv12 { .. } => {
                if CVPixelBufferGetPlaneCount(buffer) < 2 {
                    bail!("NV12 像素缓冲区缺少色度平面");
                }
                let y_width = CVPixelBufferGetWidthOfPlane(buffer, 0).min(width);
                let y_height = CVPixelBufferGetHeightOfPlane(buffer, 0).min(height);
                let uv_width = CVPixelBufferGetWidthOfPlane(buffer, 1);
                let uv_height = CVPixelBufferGetHeightOfPlane(buffer, 1);
                Ok(Self {
                    layout,
                    width,
                    height,
                    first: make_plane(0, y_width, y_height)?,
                    second: Some(make_plane(1, uv_width, uv_height)?),
                })
            }
            PixelLayout::Bgra => {
                let ptr = CVPixelBufferGetBaseAddress(buffer) as *const u8;
                if ptr.is_null() {
                    bail!("BGRA 像素缓冲区不可访问");
                }
                Ok(Self {
                    layout,
                    width,
                    height,
                    first: Plane {
                        ptr,
                        stride: CVPixelBufferGetBytesPerRowOfPlane(buffer, 0),
                        width,
                        height,
                        _marker: std::marker::PhantomData,
                    },
                    second: None,
                })
            }
        }
    }

    #[inline]
    fn rgb_at(&self, x: usize, y: usize) -> [f32; 3] {
        let x = x.min(self.width.saturating_sub(1));
        let y = y.min(self.height.saturating_sub(1));
        match self.layout {
            PixelLayout::Bgra => {
                let offset = y * self.first.stride + x * 4;
                let b = unsafe { *self.first.ptr.add(offset) } as f32;
                let g = unsafe { *self.first.ptr.add(offset + 1) } as f32;
                let r = unsafe { *self.first.ptr.add(offset + 2) } as f32;
                [r, g, b]
            }
            PixelLayout::Nv12 { full_range } => {
                let luma = unsafe { self.first.at(x, y) } as f32;
                let uv = self.second.as_ref().expect("NV12 checked at construction");
                let ux = (x / 2).min(uv.width.saturating_sub(1));
                let uy = (y / 2).min(uv.height.saturating_sub(1));
                let uv_offset = uy * uv.stride + ux * 2;
                let cb = unsafe { *uv.ptr.add(uv_offset) } as f32;
                let cr = unsafe { *uv.ptr.add(uv_offset + 1) } as f32;
                if full_range {
                    let c = luma;
                    let d = cb - 128.0;
                    let e = cr - 128.0;
                    [
                        (c + 1.402 * e).clamp(0.0, 255.0),
                        (c - 0.344_136 * d - 0.714_136 * e).clamp(0.0, 255.0),
                        (c + 1.772 * d).clamp(0.0, 255.0),
                    ]
                } else {
                    let c = 1.164_383 * (luma - 16.0);
                    let d = cb - 128.0;
                    let e = cr - 128.0;
                    [
                        (c + 1.596_027 * e).clamp(0.0, 255.0),
                        (c - 0.391_762 * d - 0.812_968 * e).clamp(0.0, 255.0),
                        (c + 2.017_232 * d).clamp(0.0, 255.0),
                    ]
                }
            }
        }
    }

    /// Bilinear RGB lookup in source pixel coordinates.
    #[inline]
    fn rgb_bilinear(&self, sx: f32, sy: f32) -> [f32; 3] {
        if sx < 0.0 || sy < 0.0 || sx > (self.width - 1) as f32 || sy > (self.height - 1) as f32 {
            return [0.0, 0.0, 0.0];
        }
        let x0 = sx.floor() as usize;
        let y0 = sy.floor() as usize;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let wx = sx - x0 as f32;
        let wy = sy - y0 as f32;
        let p00 = self.rgb_at(x0, y0);
        let p10 = self.rgb_at(x1, y0);
        let p01 = self.rgb_at(x0, y1);
        let p11 = self.rgb_at(x1, y1);
        let mut out = [0.0; 3];
        for c in 0..3 {
            let top = p00[c] * (1.0 - wx) + p10[c] * wx;
            let bottom = p01[c] * (1.0 - wx) + p11[c] * wx;
            out[c] = top * (1.0 - wy) + bottom * wy;
        }
        out
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Letterbox {
    pub original_width: usize,
    pub original_height: usize,
    pub input_size: usize,
    pub resized_width: usize,
    pub resized_height: usize,
    pub pad_x: f32,
    pub pad_y: f32,
    pub scale: f32,
}

impl Letterbox {
    /// Map model-space pixel coordinates back to normalized original-frame coordinates.
    pub fn map_box(&self, mut x1: f32, mut y1: f32, mut x2: f32, mut y2: f32) -> [f32; 4] {
        for value in [&mut x1, &mut x2] {
            *value =
                ((*value - self.pad_x) / self.scale / self.original_width as f32).clamp(0.0, 1.0);
        }
        for value in [&mut y1, &mut y2] {
            *value =
                ((*value - self.pad_y) / self.scale / self.original_height as f32).clamp(0.0, 1.0);
        }
        [x1, y1, x2, y2]
    }
}

/// Convert an IOSurface-backed frame into a normalized NCHW RGB tensor while
/// letterboxing. `(value - mean) / std` is applied in the same pass.
pub fn letterbox_nchw(
    frame: &VideoFrame,
    input_size: usize,
    mean: f32,
    std: f32,
) -> Result<(Vec<f32>, Letterbox)> {
    let _lock = LockedPixelBuffer::new(&frame.pixel_buffer)?;
    let src = BufferAccess::new(&frame.pixel_buffer)?;
    Ok(letterbox_nchw_with(
        src.width,
        src.height,
        input_size,
        mean,
        std,
        |x, y| src.rgb_bilinear(x, y),
    ))
}

/// Same conversion as [`letterbox_nchw`], for an in-memory RGB8 image such as
/// the enrolled reference photo.
pub fn letterbox_nchw_rgb8(
    width: usize,
    height: usize,
    rgb: &[u8],
    input_size: usize,
    mean: f32,
    std: f32,
) -> Result<(Vec<f32>, Letterbox)> {
    if rgb.len() != width * height * 3 {
        bail!("RGB 图像数据长度不匹配");
    }
    Ok(letterbox_nchw_with(
        width,
        height,
        input_size,
        mean,
        std,
        |x, y| bilinear_rgb8(width, height, rgb, x, y),
    ))
}

fn letterbox_nchw_with<F>(
    width: usize,
    height: usize,
    input_size: usize,
    mean: f32,
    std: f32,
    sample: F,
) -> (Vec<f32>, Letterbox)
where
    F: Fn(f32, f32) -> [f32; 3],
{
    let scale = (input_size as f32 / width as f32).min(input_size as f32 / height as f32);
    let resized_width = ((width as f32 * scale).round() as usize).clamp(1, input_size);
    let resized_height = ((height as f32 * scale).round() as usize).clamp(1, input_size);
    let pad_x = (input_size - resized_width) as f32 / 2.0;
    let pad_y = (input_size - resized_height) as f32 / 2.0;
    let left = pad_x.floor() as usize;
    let top = pad_y.floor() as usize;
    let plane_size = input_size * input_size;
    let mut tensor = vec![0.0_f32; 3 * plane_size];
    // Ultralytics and InsightFace both letterbox with zero/yellow-neutral
    // outside the image. YOLO's zero is 114/255 after normalization.
    let fill = ((114.0 - mean) / std).clamp(0.0, 1.0);
    if fill != 0.0 {
        tensor.fill(fill);
    }
    let inv_scale = 1.0 / scale;
    for dy in 0..resized_height {
        let sy = ((dy as f32 + 0.5) * inv_scale - 0.5).clamp(0.0, height.saturating_sub(1) as f32);
        for dx in 0..resized_width {
            let sx =
                ((dx as f32 + 0.5) * inv_scale - 0.5).clamp(0.0, width.saturating_sub(1) as f32);
            let rgb = sample(sx, sy);
            let offset = (dy + top) * input_size + dx + left;
            tensor[offset] = (rgb[0] - mean) / std;
            tensor[plane_size + offset] = (rgb[1] - mean) / std;
            tensor[2 * plane_size + offset] = (rgb[2] - mean) / std;
        }
    }
    (
        tensor,
        Letterbox {
            original_width: width,
            original_height: height,
            input_size,
            resized_width,
            resized_height,
            pad_x,
            pad_y,
            scale,
        },
    )
}

/// Warp a frame with an affine matrix into a fixed RGB image. Used by the
/// ArcFace 112×112 alignment step.
pub fn warp_affine_rgb(
    frame: &VideoFrame,
    matrix: &[f32; 6],
    output_width: usize,
    output_height: usize,
    mean: f32,
    std: f32,
) -> Result<(Vec<f32>, [usize; 3])> {
    let _lock = LockedPixelBuffer::new(&frame.pixel_buffer)?;
    let src = BufferAccess::new(&frame.pixel_buffer)?;
    Ok(warp_chw(
        matrix,
        output_width,
        output_height,
        mean,
        std,
        |x, y| src.rgb_bilinear(x, y),
    ))
}

pub fn warp_affine_rgb8(
    width: usize,
    height: usize,
    rgb: &[u8],
    matrix: &[f32; 6],
    output_width: usize,
    output_height: usize,
    mean: f32,
    std: f32,
) -> Result<(Vec<f32>, [usize; 3])> {
    if rgb.len() != width * height * 3 {
        bail!("RGB 图像数据长度不匹配");
    }
    Ok(warp_chw(
        matrix,
        output_width,
        output_height,
        mean,
        std,
        |x, y| bilinear_rgb8(width, height, rgb, x, y),
    ))
}

fn warp_chw<F>(
    matrix: &[f32; 6],
    output_width: usize,
    output_height: usize,
    mean: f32,
    std: f32,
    sample: F,
) -> (Vec<f32>, [usize; 3])
where
    F: Fn(f32, f32) -> [f32; 3],
{
    let plane_size = output_width * output_height;
    let mut chw = vec![0.0_f32; 3 * plane_size];
    let [a, b, tx, c, d, ty] = *matrix;
    for y in 0..output_height {
        for x in 0..output_width {
            let sx = a * x as f32 + b * y as f32 + tx;
            let sy = c * x as f32 + d * y as f32 + ty;
            let rgb = sample(sx, sy);
            let offset = y * output_width + x;
            chw[offset] = (rgb[0] - mean) / std;
            chw[plane_size + offset] = (rgb[1] - mean) / std;
            chw[2 * plane_size + offset] = (rgb[2] - mean) / std;
        }
    }
    (chw, [1, output_width, output_height])
}

fn bilinear_rgb8(width: usize, height: usize, rgb: &[u8], sx: f32, sy: f32) -> [f32; 3] {
    if sx < 0.0
        || sy < 0.0
        || sx > width.saturating_sub(1) as f32
        || sy > height.saturating_sub(1) as f32
    {
        return [0.0, 0.0, 0.0];
    }
    let x0 = sx.floor() as usize;
    let y0 = sy.floor() as usize;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let wx = sx - x0 as f32;
    let wy = sy - y0 as f32;
    let pixel = |x: usize, y: usize| -> [f32; 3] {
        let offset = (y * width + x) * 3;
        [
            rgb[offset] as f32,
            rgb[offset + 1] as f32,
            rgb[offset + 2] as f32,
        ]
    };
    let p00 = pixel(x0, y0);
    let p10 = pixel(x1, y0);
    let p01 = pixel(x0, y1);
    let p11 = pixel(x1, y1);
    let mut out = [0.0; 3];
    for c in 0..3 {
        let top = p00[c] * (1.0 - wx) + p10[c] * wx;
        let bottom = p01[c] * (1.0 - wx) + p11[c] * wx;
        out[c] = top * (1.0 - wy) + bottom * wy;
    }
    out
}

/// Convert a retained frame to tightly packed RGB8 for reference-image style
/// processing and unit tests. This is never called by the preview renderer.
#[allow(dead_code)]
pub fn to_rgb8(frame: &VideoFrame) -> Result<Vec<u8>> {
    let _lock = LockedPixelBuffer::new(&frame.pixel_buffer)?;
    let src = BufferAccess::new(&frame.pixel_buffer)?;
    let mut out = Vec::with_capacity(src.width * src.height * 3);
    for y in 0..src.height {
        for x in 0..src.width {
            let [r, g, b] = src.rgb_at(x, y);
            out.extend([r as u8, g as u8, b as u8]);
        }
    }
    Ok(out)
}

#[allow(dead_code)]
fn _assert_pointer_type(_: *const c_void) {}

#[allow(dead_code)]
fn _retained_is_cloneable(buffer: &CFRetained<CVPixelBuffer>) -> CFRetained<CVPixelBuffer> {
    buffer.clone()
}

#[allow(dead_code)]
fn _ensure_error_type() -> Result<(), anyhow::Error> {
    Err(anyhow!("unreachable"))
}
