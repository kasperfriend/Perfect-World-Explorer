//! GPU compute BC1/BC3 encoder backed by `src/shaders/bc_encode.wgsl`.
//!
//! Offloads scenery atlas block compression onto the GPU compute queue whenever
//! a `wgpu::Device` is active, keeping `src/scenery_bc.rs` as the CPU fallback
//! for offline cache builds and headless tests.

use bytemuck::{Pod, Zeroable};

pub const BC_ENCODE_WGSL: &str = include_str!("shaders/bc_encode.wgsl");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuBcFormat {
    Bc1,
    Bc1Punch,
    Bc3,
}

impl GpuBcFormat {
    pub fn bytes_per_block(self) -> u64 {
        match self {
            Self::Bc1 | Self::Bc1Punch => 8,
            Self::Bc3 => 16,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    width: u32,
    height: u32,
    blocks_x: u32,
    punch_alpha: u32,
}

#[allow(dead_code)]
pub struct GpuBcEncoder {
    bind_group_layout: wgpu::BindGroupLayout,
    bc1_pipeline: wgpu::ComputePipeline,
    bc3_pipeline: wgpu::ComputePipeline,
}

#[allow(dead_code)]
impl GpuBcEncoder {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scenery-bc-encode-wgsl"),
            source: wgpu::ShaderSource::Wgsl(BC_ENCODE_WGSL.into()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scenery-bc-encode-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scenery-bc-encode-pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let bc1_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("scenery-bc1-encode"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("encode_bc1_main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let bc3_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("scenery-bc3-encode"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("encode_bc3_main"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self {
            bind_group_layout,
            bc1_pipeline,
            bc3_pipeline,
        }
    }

    /// Dispatch GPU BC compression for one RGBA8 mip level and return the
    /// encoded output storage buffer (ready for `copy_buffer_to_texture` or readback).
    pub fn encode_to_buffer(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        rgba: &[u8],
        format: GpuBcFormat,
    ) -> Result<(wgpu::Buffer, u64), String> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| "image dimensions overflow".to_string())?;
        if rgba.len() != expected || width == 0 || height == 0 {
            return Err(format!(
                "invalid RGBA input for GPU BC encode: {}x{}, {} bytes (expected {})",
                width,
                height,
                rgba.len(),
                expected
            ));
        }
        let blocks_x = width.div_ceil(4);
        let blocks_y = height.div_ceil(4);
        let out_bytes = (blocks_x as u64) * (blocks_y as u64) * format.bytes_per_block();
        let params = Params {
            width,
            height,
            blocks_x,
            punch_alpha: u32::from(matches!(format, GpuBcFormat::Bc1Punch)),
        };

        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scenery-bc-params"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&params_buf, 0, bytemuck::bytes_of(&params));

        let src_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scenery-bc-src"),
            size: rgba.len() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&src_buf, 0, rgba);

        let dst_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scenery-bc-dst"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scenery-bc-bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: src_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: dst_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("scenery-bc-encode-cmd"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("scenery-bc-encode-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(match format {
                GpuBcFormat::Bc1 | GpuBcFormat::Bc1Punch => &self.bc1_pipeline,
                GpuBcFormat::Bc3 => &self.bc3_pipeline,
            });
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(blocks_x.div_ceil(8), blocks_y.div_ceil(8), 1);
        }
        queue.submit(Some(encoder.finish()));
        Ok((dst_buf, out_bytes))
    }

    /// Dispatch GPU BC compression and copy directly into `target` at `mip_level`
    /// with zero CPU readback.
    pub fn encode_level_to_texture(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        rgba: &[u8],
        format: GpuBcFormat,
        target: &wgpu::Texture,
        mip_level: u32,
    ) -> Result<(), String> {
        let (dst_buf, _out_bytes) =
            self.encode_to_buffer(device, queue, width, height, rgba, format)?;
        let blocks_x = width.div_ceil(4);
        let blocks_y = height.div_ceil(4);
        let bytes_per_row = blocks_x * (format.bytes_per_block() as u32);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("scenery-bc-copy-to-tex"),
        });
        encoder.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer: &dst_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(blocks_y),
                },
            },
            wgpu::TexelCopyTextureInfo {
                texture: target,
                mip_level,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: blocks_x * 4,
                height: blocks_y * 4,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));
        Ok(())
    }

    /// Encode and copy an entire mip chain straight into `target` in one
    /// GPU `CommandEncoder` submit with zero CPU readback.
    pub fn encode_mips_to_texture(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        levels: &[(u32, u32, &[u8])],
        format: GpuBcFormat,
        target: &wgpu::Texture,
    ) -> Result<(), String> {
        if levels.is_empty() {
            return Err("no mip levels provided for GPU BC encode".into());
        }
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("scenery-bc-mip-chain"),
        });
        let mut keep_alive: Vec<(wgpu::Buffer, wgpu::Buffer, wgpu::Buffer, wgpu::BindGroup)> =
            Vec::with_capacity(levels.len());
        let mut copy_ops: Vec<(usize, u32, u32, u32)> = Vec::with_capacity(levels.len());

        for (mip_level, &(width, height, rgba)) in levels.iter().enumerate() {
            let expected = (width as usize)
                .checked_mul(height as usize)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| "mip dimensions overflow".to_string())?;
            if width == 0 || height == 0 || rgba.len() != expected {
                return Err(format!("invalid mip {mip_level}: {width}x{height}"));
            }
            let blocks_x = width.div_ceil(4);
            let blocks_y = height.div_ceil(4);
            let out_bytes = (blocks_x as u64) * (blocks_y as u64) * format.bytes_per_block();
            let params = Params {
                width,
                height,
                blocks_x,
                punch_alpha: u32::from(matches!(format, GpuBcFormat::Bc1Punch)),
            };
            let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scenery-bc-mip-params"),
                size: std::mem::size_of::<Params>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&params_buf, 0, bytemuck::bytes_of(&params));
            let src_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scenery-bc-mip-src"),
                size: rgba.len() as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&src_buf, 0, rgba);
            let dst_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scenery-bc-mip-dst"),
                size: out_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("scenery-bc-mip-bg"),
                layout: &self.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: params_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: src_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: dst_buf.as_entire_binding(),
                    },
                ],
            });
            let idx = keep_alive.len();
            keep_alive.push((params_buf, src_buf, dst_buf, bg));
            copy_ops.push((idx, mip_level as u32, blocks_x, blocks_y));
        }

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("scenery-bc-mip-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(match format {
                GpuBcFormat::Bc1 | GpuBcFormat::Bc1Punch => &self.bc1_pipeline,
                GpuBcFormat::Bc3 => &self.bc3_pipeline,
            });
            for &(idx, _mip, blocks_x, blocks_y) in &copy_ops {
                pass.set_bind_group(0, &keep_alive[idx].3, &[]);
                pass.dispatch_workgroups(blocks_x.div_ceil(8), blocks_y.div_ceil(8), 1);
            }
        }
        for &(idx, mip_level, blocks_x, blocks_y) in &copy_ops {
            let bytes_per_row = blocks_x * (format.bytes_per_block() as u32);
            encoder.copy_buffer_to_texture(
                wgpu::TexelCopyBufferInfo {
                    buffer: &keep_alive[idx].2,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(bytes_per_row),
                        rows_per_image: Some(blocks_y),
                    },
                },
                wgpu::TexelCopyTextureInfo {
                    texture: target,
                    mip_level,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: blocks_x * 4,
                    height: blocks_y * 4,
                    depth_or_array_layers: 1,
                },
            );
        }
        queue.submit(Some(encoder.finish()));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bc_encode_wgsl_parses_and_validates_with_naga() {
        let module =
            naga::front::wgsl::parse_str(BC_ENCODE_WGSL).expect("bc_encode.wgsl must parse");
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .expect("bc_encode.wgsl must pass naga validation");
        let entry_names: Vec<&str> = module
            .entry_points
            .iter()
            .map(|ep| ep.name.as_str())
            .collect();
        assert!(entry_names.contains(&"encode_bc1_main"));
        assert!(entry_names.contains(&"encode_bc3_main"));
    }
}

/// Global lazy GPU BC encoder for `world_objects::GpuPage::upload_with_pool`.
/// Disabled when `PW_DISABLE_GPU_BC=1`.
pub fn init_global(device: &wgpu::Device) {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        if std::env::var_os("PW_DISABLE_GPU_BC").is_some_and(|v| v == "1" || v == "true") {
            return;
        }
        let _ = GLOBAL_ENCODER.set(GpuBcEncoder::new(device));
    });
}

static GLOBAL_ENCODER: std::sync::OnceLock<GpuBcEncoder> = std::sync::OnceLock::new();

pub fn try_encode_global_mips(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    levels: &[(u32, u32, &[u8])],
    format: GpuBcFormat,
    target: &wgpu::Texture,
) -> Result<(), String> {
    let encoder = GLOBAL_ENCODER
        .get()
        .ok_or_else(|| "global GPU BC encoder not initialized".to_string())?;
    encoder.encode_mips_to_texture(device, queue, levels, format, target)
}
