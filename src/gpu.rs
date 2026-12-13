use std::sync::OnceLock;
use wgpu::util::DeviceExt;

pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_name: String,
}

static GPU_CTX: OnceLock<Option<GpuContext>> = OnceLock::new();

pub fn get_gpu() -> Option<&'static GpuContext> {
    GPU_CTX.get_or_init(|| {
        pollster::block_on(async {
            let instance = wgpu::Instance::default();
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                })
                .await?;

            let info = adapter.get_info();
            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor::default(), None)
                .await
                .ok()?;

            println!("[GPU ENGINE] Initialized Hardware Compute Backend: {} ({:?})", info.name, info.backend);
            Some(GpuContext {
                device,
                queue,
                adapter_name: info.name,
            })
        })
    })
    .as_ref()
}

// Dispatches a real WGSL GPU Compute Shader for Matrix Multiplication: C[M, N] = A[M, K] @ B[K, N]
pub fn gpu_matmul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Option<Vec<f64>> {
    let ctx = get_gpu()?;

    let a_f32: Vec<f32> = a.iter().map(|&v| v as f32).collect();
    let b_f32: Vec<f32> = b.iter().map(|&v| v as f32).collect();
    let dims: [u32; 4] = [m as u32, k as u32, n as u32, 0];

    let shader_source = r#"
        struct Dims { M: u32, K: u32, N: u32, pad: u32 };
        @group(0) @binding(0) var<uniform> dims: Dims;
        @group(0) @binding(1) var<storage, read> matA: array<f32>;
        @group(0) @binding(2) var<storage, read> matB: array<f32>;
        @group(0) @binding(3) var<storage, read_write> matC: array<f32>;

        @compute @workgroup_size(8, 8)
        fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
            let row = gid.x;
            let col = gid.y;
            if (row >= dims.M || col >= dims.N) { return; }

            var sum: f32 = 0.0;
            for (var i: u32 = 0u; i < dims.K; i = i + 1u) {
                sum = sum + matA[row * dims.K + i] * matB[i * dims.N + col];
            }
            matC[row * dims.N + col] = sum;
        }
    "#;

    let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("OMNI_MatMul_WGSL"),
        source: wgpu::ShaderSource::Wgsl(shader_source.into()),
    });

    let dims_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&dims),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let a_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&a_f32),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let b_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&b_f32),
        usage: wgpu::BufferUsages::STORAGE,
    });

    let out_size = (m * n * std::mem::size_of::<f32>()) as u64;
    let c_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: out_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: out_size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let bind_group_layout = ctx.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            },
        ],
    });

    let pipeline_layout = ctx.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[&bind_group_layout],
        push_constant_ranges: &[],
    });

    let pipeline = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: dims_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: a_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: b_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: c_buf.as_entire_binding() },
        ],
    });

    let mut encoder = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    {
        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        cpass.set_pipeline(&pipeline);
        cpass.set_bind_group(0, &bind_group, &[]);
        cpass.dispatch_workgroups((m as u32 + 7) / 8, (n as u32 + 7) / 8, 1);
    }
    encoder.copy_buffer_to_buffer(&c_buf, 0, &staging_buf, 0, out_size);
    ctx.queue.submit(Some(encoder.finish()));

    let slice = staging_buf.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    ctx.device.poll(wgpu::Maintain::Wait);

    let data = slice.get_mapped_range();
    let res_f32: &[f32] = bytemuck::cast_slice(&data);
    let res_f64: Vec<f64> = res_f32.iter().map(|&v| v as f64).collect();
    drop(data);
    staging_buf.unmap();

    Some(res_f64)
}
