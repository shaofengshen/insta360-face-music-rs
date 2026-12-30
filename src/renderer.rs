//! Metal preview compositor. Camera IOSurfaces become MTLTextures through
//! CVMetalTextureCache; colour conversion, aspect-fit scaling and box outlines
//! are all done by the GPU without touching CPU frame buffers.

use std::{ffi::c_void, ptr::NonNull, sync::Arc, time::Instant};

use anyhow::{Result, anyhow, bail};
use objc2::{
    DefinedClass, MainThreadMarker, MainThreadOnly, rc::Retained, runtime::ProtocolObject,
};
use objc2_core_foundation::CFRetained;
use objc2_core_video::{
    CVMetalTexture, CVMetalTextureCache, CVMetalTextureGetTexture, CVPixelBufferGetPixelFormatType,
    kCVPixelFormatType_32BGRA, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
    kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
};
use objc2_foundation::{NSObjectProtocol, NSString};
use objc2_metal::{
    MTLClearColor, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLFunction, MTLLibrary, MTLPixelFormat,
    MTLPrimitiveType, MTLRenderCommandEncoder, MTLRenderPipelineDescriptor, MTLRenderPipelineState,
    MTLTexture,
};
use objc2_metal_kit::{MTKView, MTKViewDelegate};

use crate::{
    shared::{CaptureSlot, DetectionSlot, RecognitionSlot},
    types::{BOX_STALE_AFTER, ServiceState},
    vision::pixel_layout,
};

const SHADER_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VideoVertex {
    float2 position;
    float2 uv;
};

struct VideoOut {
    float4 position [[position]];
    float2 uv;
};

vertex VideoOut video_vertex(const device VideoVertex *vertices [[buffer(0)]],
                             uint vertex_id [[vertex_id]]) {
    VideoOut out;
    out.position = float4(vertices[vertex_id].position, 0.0, 1.0);
    out.uv = vertices[vertex_id].uv;
    return out;
}

fragment float4 nv12_fragment(VideoOut in [[stage_in]],
                              texture2d<float> luma [[texture(0)]],
                              texture2d<float> chroma [[texture(1)]],
                              constant float &full_range [[buffer(0)]]) {
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    float y = luma.sample(s, in.uv).r;
    float2 uv = chroma.sample(s, in.uv).rg;
    float3 rgb;
    if (full_range > 0.5) {
        float cb = uv.x - 0.5;
        float cr = uv.y - 0.5;
        rgb = float3(y + 1.402 * cr,
                     y - 0.344136 * cb - 0.714136 * cr,
                     y + 1.772 * cb);
    } else {
        float c = 1.164383 * (y - 16.0 / 255.0);
        float cb = uv.x - 0.5;
        float cr = uv.y - 0.5;
        rgb = float3(c + 1.596027 * cr,
                     c - 0.391762 * cb - 0.812968 * cr,
                     c + 2.017232 * cb);
    }
    return float4(clamp(rgb, 0.0, 1.0), 1.0);
}

fragment float4 bgra_fragment(VideoOut in [[stage_in]],
                              texture2d<float> image [[texture(0)]]) {
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    float4 color = image.sample(s, in.uv);
    return float4(color.rgb, 1.0);
}

struct OverlayVertex {
    float2 position;
    float4 color;
};

struct OverlayOut {
    float4 position [[position]];
    float4 color;
};

vertex OverlayOut overlay_vertex(const device OverlayVertex *vertices [[buffer(0)]],
                                 uint vertex_id [[vertex_id]]) {
    OverlayOut out;
    out.position = float4(vertices[vertex_id].position, 0.0, 1.0);
    out.color = vertices[vertex_id].color;
    return out;
}

fragment float4 overlay_fragment(OverlayOut in [[stage_in]]) {
    return in.color;
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct VideoVertex {
    position: [f32; 2],
    uv: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct OverlayVertex {
    position: [f32; 2],
    // Metal aligns float4 to 16 bytes. Keep the Rust and MSL struct layouts
    // identical so vertex_id advances by 32 bytes on both sides.
    _padding: [f32; 2],
    color: [f32; 4],
}

pub struct MetalRendererIvars {
    capture: Arc<CaptureSlot>,
    detector: Option<Arc<DetectionSlot>>,
    recognizer: Option<Arc<RecognitionSlot>>,
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    command_queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    nv12_pipeline: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    bgra_pipeline: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    overlay_pipeline: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    texture_cache: CFRetained<CVMetalTextureCache>,
}

objc2::define_class!(
    #[unsafe(super(objc2_foundation::NSObject))]
    #[thread_kind = MainThreadOnly]
    #[ivars = MetalRendererIvars]
    pub struct MetalRenderer;

    unsafe impl NSObjectProtocol for MetalRenderer {}

    unsafe impl MTKViewDelegate for MetalRenderer {
        #[unsafe(method(mtkView:drawableSizeWillChange:))]
        fn drawable_size_will_change(&self, _view: &MTKView, _size: objc2_core_foundation::CGSize) {
        }

        #[unsafe(method(drawInMTKView:))]
        fn draw_in_view(&self, view: &MTKView) {
            self.draw_frame(view);
        }
    }
);

impl MetalRenderer {
    pub fn new(
        mtm: MainThreadMarker,
        capture: Arc<CaptureSlot>,
        detector: Option<Arc<DetectionSlot>>,
        recognizer: Option<Arc<RecognitionSlot>>,
    ) -> Result<Retained<Self>> {
        let _ = mtm;
        let device = MTLCreateSystemDefaultDevice()
            .ok_or_else(|| anyhow!("当前 Mac 没有可用的 Metal 设备"))?;
        let source = NSString::from_str(SHADER_SOURCE);
        let library = device
            .newLibraryWithSource_options_error(&source, None)
            .map_err(|error| anyhow!("Metal 着色器编译失败：{}", error.localizedDescription()))?;
        let video_vertex = function(&library, "video_vertex")?;
        let nv12_fragment = function(&library, "nv12_fragment")?;
        let bgra_fragment = function(&library, "bgra_fragment")?;
        let overlay_vertex = function(&library, "overlay_vertex")?;
        let overlay_fragment = function(&library, "overlay_fragment")?;
        let nv12_pipeline = make_pipeline(
            &device,
            &video_vertex,
            &nv12_fragment,
            MTLPixelFormat::BGRA8Unorm,
        )?;
        let bgra_pipeline = make_pipeline(
            &device,
            &video_vertex,
            &bgra_fragment,
            MTLPixelFormat::BGRA8Unorm,
        )?;
        let overlay_pipeline = make_pipeline(
            &device,
            &overlay_vertex,
            &overlay_fragment,
            MTLPixelFormat::BGRA8Unorm,
        )?;
        let command_queue = device
            .newCommandQueue()
            .ok_or_else(|| anyhow!("无法创建 Metal 命令队列"))?;
        let mut raw_cache: *mut CVMetalTextureCache = std::ptr::null_mut();
        let status = unsafe {
            CVMetalTextureCache::create(
                None,
                None,
                &device,
                None,
                NonNull::new_unchecked(&mut raw_cache),
            )
        };
        if status != 0 || raw_cache.is_null() {
            bail!("无法创建 CoreVideo/Metal 纹理缓存（CVReturn={status}）");
        }
        let texture_cache = unsafe { CFRetained::from_raw(NonNull::new_unchecked(raw_cache)) };
        let ivars = MetalRendererIvars {
            capture,
            detector,
            recognizer,
            device: device.clone(),
            command_queue,
            nv12_pipeline,
            bgra_pipeline,
            overlay_pipeline,
            texture_cache,
        };
        let this = Self::alloc(mtm).set_ivars(ivars);
        Ok(unsafe { objc2::msg_send![super(this), init] })
    }

    pub fn device(&self) -> Retained<ProtocolObject<dyn MTLDevice>> {
        self.ivars().device.clone()
    }

    fn draw_frame(&self, view: &MTKView) {
        let Some(pass) = view.currentRenderPassDescriptor() else {
            return;
        };
        let Some(drawable) = view.currentDrawable() else {
            return;
        };
        let Some(command_buffer) = self.ivars().command_queue.commandBuffer() else {
            return;
        };
        let Some(encoder) = command_buffer.renderCommandEncoderWithDescriptor(&pass) else {
            return;
        };
        let size = view.drawableSize();
        let viewport = (size.width as f32, size.height as f32);
        let mut retained_textures: Option<VideoTextures> = None;

        let frame = self
            .ivars()
            .capture
            .frame
            .get()
            .filter(|_| self.ivars().capture.state() == ServiceState::Running);
        let content_rect = if let Some(frame) = frame.as_ref() {
            let rect = fit_rect(viewport, (frame.width as f32, frame.height as f32));
            if let Ok(Some(textures)) = self.bind_video_frame(frame, &encoder) {
                let vertices = video_quad(rect, viewport);
                unsafe {
                    encoder.setVertexBytes_length_atIndex(
                        NonNull::new_unchecked(vertices.as_ptr() as *mut c_void),
                        std::mem::size_of_val(&vertices),
                        0,
                    );
                    encoder.drawPrimitives_vertexStart_vertexCount_instanceCount(
                        MTLPrimitiveType::Triangle,
                        0,
                        vertices.len(),
                        1,
                    );
                }
                retained_textures = Some(textures);
            }
            Some(rect)
        } else {
            None
        };

        if let Some(rect) = content_rect {
            let vertices = self.overlay_vertices(viewport, rect);
            if !vertices.is_empty() {
                encoder.setRenderPipelineState(&self.ivars().overlay_pipeline);
                unsafe {
                    encoder.setVertexBytes_length_atIndex(
                        NonNull::new_unchecked(vertices.as_ptr() as *mut c_void),
                        std::mem::size_of_val(&vertices[..]),
                        0,
                    );
                    encoder.drawPrimitives_vertexStart_vertexCount_instanceCount(
                        MTLPrimitiveType::Triangle,
                        0,
                        vertices.len(),
                        1,
                    );
                }
            }
        }
        encoder.endEncoding();
        let metal_drawable = ProtocolObject::<dyn objc2_metal::MTLDrawable>::from_ref(&*drawable);
        command_buffer.presentDrawable(metal_drawable);
        command_buffer.commit();
        drop(retained_textures);
    }

    fn bind_video_frame(
        &self,
        frame: &crate::types::VideoFrame,
        encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) -> Result<Option<VideoTextures>> {
        let format = CVPixelBufferGetPixelFormatType(&frame.pixel_buffer);
        if format == kCVPixelFormatType_32BGRA {
            let texture = map_plane(
                &self.ivars().texture_cache,
                &frame.pixel_buffer,
                MTLPixelFormat::BGRA8Unorm,
                frame.width,
                frame.height,
                0,
            )?;
            encoder.setRenderPipelineState(&self.ivars().bgra_pipeline);
            unsafe { encoder.setFragmentTexture_atIndex(Some(&*texture), 0) };
            return Ok(Some(VideoTextures::Bgra(texture)));
        }
        if format == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
            || format == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
        {
            let y = map_plane(
                &self.ivars().texture_cache,
                &frame.pixel_buffer,
                MTLPixelFormat::R8Unorm,
                frame.width,
                frame.height,
                0,
            )?;
            let uv = map_plane(
                &self.ivars().texture_cache,
                &frame.pixel_buffer,
                MTLPixelFormat::RG8Unorm,
                frame.width.div_ceil(2),
                frame.height.div_ceil(2),
                1,
            )?;
            encoder.setRenderPipelineState(&self.ivars().nv12_pipeline);
            unsafe {
                encoder.setFragmentTexture_atIndex(Some(&*y), 0);
                encoder.setFragmentTexture_atIndex(Some(&*uv), 1);
            }
            let mut full_range: f32 = if format == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange {
                1.0
            } else {
                0.0
            };
            unsafe {
                encoder.setFragmentBytes_length_atIndex(
                    NonNull::new_unchecked(&mut full_range as *mut f32 as *mut c_void),
                    std::mem::size_of::<f32>(),
                    0,
                );
            }
            return Ok(Some(VideoTextures::Nv12(y, uv)));
        }
        let _ = pixel_layout(&frame.pixel_buffer)?;
        Ok(None)
    }

    fn overlay_vertices(
        &self,
        viewport: (f32, f32),
        rect: (f32, f32, f32, f32),
    ) -> Vec<OverlayVertex> {
        let mut vertices = Vec::new();
        let thickness = (rect.2 / 500.0).clamp(2.2, 4.0);
        let now = Instant::now();
        if let Some(detector) = self.ivars().detector.as_ref() {
            if detector.status().state == ServiceState::Running {
                if let Some(batch) = detector.batch.get() {
                    if now.saturating_duration_since(batch.completed_at) <= BOX_STALE_AFTER {
                        for detection in batch.detections {
                            let color =
                                hsv_color((detection.class_id as f32 * 137.508) % 360.0, 0.73, 1.0);
                            let x = rect.0 + detection.bbox[0] * rect.2;
                            let y = rect.1 + detection.bbox[1] * rect.3;
                            let w = (detection.bbox[2] - detection.bbox[0]) * rect.2;
                            let h = (detection.bbox[3] - detection.bbox[1]) * rect.3;
                            push_box(&mut vertices, viewport, x, y, w, h, thickness, color);
                        }
                    }
                }
            }
        }
        if let Some(recognizer) = self.ivars().recognizer.as_ref() {
            if recognizer.status().state == ServiceState::Running {
                if let Some(batch) = recognizer.batch.get() {
                    if now.saturating_duration_since(batch.completed_at) <= BOX_STALE_AFTER {
                        for face in batch.faces {
                            let color = if face.matched {
                                [0.208, 0.878, 0.541, 1.0]
                            } else {
                                [0.333, 0.722, 1.0, 1.0]
                            };
                            let x = rect.0 + face.bbox[0] * rect.2;
                            let y = rect.1 + face.bbox[1] * rect.3;
                            let w = (face.bbox[2] - face.bbox[0]) * rect.2;
                            let h = (face.bbox[3] - face.bbox[1]) * rect.3;
                            push_box(
                                &mut vertices,
                                viewport,
                                x,
                                y,
                                w,
                                h,
                                thickness.max(2.8),
                                color,
                            );
                        }
                    }
                }
            }
        }
        vertices
    }
}

#[allow(dead_code)] // The enum keeps mapped textures alive until the GPU draw is committed.
enum VideoTextures {
    Bgra(Retained<ProtocolObject<dyn MTLTexture>>),
    Nv12(
        Retained<ProtocolObject<dyn MTLTexture>>,
        Retained<ProtocolObject<dyn MTLTexture>>,
    ),
}

fn function(
    library: &ProtocolObject<dyn MTLLibrary>,
    name: &str,
) -> Result<Retained<ProtocolObject<dyn MTLFunction>>> {
    let name = NSString::from_str(name);
    library
        .newFunctionWithName(&name)
        .ok_or_else(|| anyhow!("Metal 库缺少着色器函数：{}", name))
}

fn make_pipeline(
    device: &ProtocolObject<dyn MTLDevice>,
    vertex: &ProtocolObject<dyn MTLFunction>,
    fragment: &ProtocolObject<dyn MTLFunction>,
    pixel_format: MTLPixelFormat,
) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
    let descriptor = MTLRenderPipelineDescriptor::new();
    descriptor.setVertexFunction(Some(vertex));
    descriptor.setFragmentFunction(Some(fragment));
    unsafe {
        descriptor
            .colorAttachments()
            .objectAtIndexedSubscript(0)
            .setPixelFormat(pixel_format);
    }
    device
        .newRenderPipelineStateWithDescriptor_error(&descriptor)
        .map_err(|error| anyhow!("Metal 管线创建失败：{}", error.localizedDescription()))
}

fn map_plane(
    cache: &CVMetalTextureCache,
    buffer: &objc2_core_video::CVPixelBuffer,
    format: MTLPixelFormat,
    width: usize,
    height: usize,
    plane: usize,
) -> Result<Retained<ProtocolObject<dyn MTLTexture>>> {
    let mut raw: *mut CVMetalTexture = std::ptr::null_mut();
    let status = unsafe {
        CVMetalTextureCache::create_texture_from_image(
            None,
            cache,
            buffer,
            None,
            format,
            width,
            height,
            plane,
            NonNull::new_unchecked(&mut raw),
        )
    };
    if status != 0 || raw.is_null() {
        bail!("无法把摄像头 CVPixelBuffer 映射为 Metal 纹理（CVReturn={status}）");
    }
    let wrapped = unsafe { CFRetained::from_raw(NonNull::new_unchecked(raw)) };
    CVMetalTextureGetTexture(&wrapped).ok_or_else(|| anyhow!("CoreVideo 没有返回 Metal 纹理"))
}

pub fn fit_rect(viewport: (f32, f32), video: (f32, f32)) -> (f32, f32, f32, f32) {
    let scale = (viewport.0 / video.0).min(viewport.1 / video.1);
    let width = video.0 * scale;
    let height = video.1 * scale;
    (
        (viewport.0 - width) / 2.0,
        (viewport.1 - height) / 2.0,
        width,
        height,
    )
}

fn video_quad(rect: (f32, f32, f32, f32), viewport: (f32, f32)) -> [VideoVertex; 6] {
    let (x, y, w, h) = rect;
    let ndc = |px: f32, py: f32| [px / viewport.0 * 2.0 - 1.0, 1.0 - py / viewport.1 * 2.0];
    let tl = ndc(x, y);
    let tr = ndc(x + w, y);
    let bl = ndc(x, y + h);
    let br = ndc(x + w, y + h);
    [
        VideoVertex {
            position: tl,
            uv: [0.0, 0.0],
        },
        VideoVertex {
            position: bl,
            uv: [0.0, 1.0],
        },
        VideoVertex {
            position: tr,
            uv: [1.0, 0.0],
        },
        VideoVertex {
            position: tr,
            uv: [1.0, 0.0],
        },
        VideoVertex {
            position: bl,
            uv: [0.0, 1.0],
        },
        VideoVertex {
            position: br,
            uv: [1.0, 1.0],
        },
    ]
}

fn push_rect(
    out: &mut Vec<OverlayVertex>,
    viewport: (f32, f32),
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    color: [f32; 4],
) {
    if x2 <= x1 || y2 <= y1 {
        return;
    }
    let ndc = |x: f32, y: f32| OverlayVertex {
        position: [x / viewport.0 * 2.0 - 1.0, 1.0 - y / viewport.1 * 2.0],
        _padding: [0.0; 2],
        color,
    };
    let tl = ndc(x1, y1);
    let tr = ndc(x2, y1);
    let bl = ndc(x1, y2);
    let br = ndc(x2, y2);
    out.extend([tl, bl, tr, tr, bl, br]);
}

#[allow(clippy::too_many_arguments)]
fn push_box(
    out: &mut Vec<OverlayVertex>,
    viewport: (f32, f32),
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    t: f32,
    color: [f32; 4],
) {
    push_rect(out, viewport, x, y, x + w, y + t, color);
    push_rect(out, viewport, x, y + h - t, x + w, y + h, color);
    push_rect(out, viewport, x, y, x + t, y + h, color);
    push_rect(out, viewport, x + w - t, y, x + w, y + h, color);
}

pub fn hsv_color(hue: f32, saturation: f32, value: f32) -> [f32; 4] {
    let c = value * saturation;
    let x = c * (1.0 - ((hue / 60.0) % 2.0 - 1.0).abs());
    let m = value - c;
    let (r, g, b) = match hue as u32 {
        0..=59 => (c, x, 0.0),
        60..=119 => (x, c, 0.0),
        120..=179 => (0.0, c, x),
        180..=239 => (0.0, x, c),
        240..=299 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    [r + m, g + m, b + m, 1.0]
}

#[allow(dead_code)]
fn _clear_color() -> MTLClearColor {
    MTLClearColor {
        red: 7.0 / 255.0,
        green: 9.0 / 255.0,
        blue: 12.0 / 255.0,
        alpha: 1.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn gpu_vertex_layouts_match_msl_alignment() {
        assert_eq!(size_of::<VideoVertex>(), 16);
        assert_eq!(offset_of!(VideoVertex, uv), 8);

        // MSL's OverlayVertex has float2 at 0, implicit padding to 16, then
        // float4 color, for a 32-byte stride.
        assert_eq!(size_of::<OverlayVertex>(), 32);
        assert_eq!(offset_of!(OverlayVertex, color), 16);
    }

    #[test]
    fn box_vertices_stay_inside_the_video_and_use_one_color() {
        let mut vertices = Vec::new();
        let color = [0.2, 0.8, 0.4, 1.0];
        push_box(
            &mut vertices,
            (1280.0, 720.0),
            100.0,
            80.0,
            200.0,
            150.0,
            3.0,
            color,
        );
        assert_eq!(vertices.len(), 24);
        assert!(vertices.iter().all(|vertex| vertex.color == color));
        assert!(vertices.iter().all(|vertex| {
            vertex.position[0] >= -1.0
                && vertex.position[0] <= 1.0
                && vertex.position[1] >= -1.0
                && vertex.position[1] <= 1.0
        }));
    }
}
