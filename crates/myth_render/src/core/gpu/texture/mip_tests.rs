use super::*;
use crate::settings::{RendererInitConfig, RendererSettings};
use crate::test_support::SharedTestContext;
use myth_resources::image::{ColorSpace, ImageDimension, PixelFormat};

fn authored(
    w: u32,
    h: u32,
    d: u32,
    dim: ImageDimension,
    format: PixelFormat,
    levels: u32,
    seed: u8,
) -> Image {
    let mut data = Vec::new();
    for mip in 0..levels {
        let (mw, mh) = ((w >> mip).max(1), (h >> mip).max(1));
        let md = if dim == ImageDimension::D3 {
            (d >> mip).max(1)
        } else {
            d
        };
        for layer in 0..md {
            for y in 0..mh {
                for x in 0..mw {
                    for component in 0..format.block_copy_size() {
                        data.push(seed.wrapping_add(
                            (mip * 31 + layer * 17 + y * 7 + x * 3 + component) as u8,
                        ));
                    }
                }
            }
        }
    }
    let mut image = Image::new(w, h, d, dim, format, Some(data));
    image.mip_level_count = levels;
    image
}

#[test]
fn authored_mip_layout_preserves_legacy_base_and_partial_declared_chain() {
    let assets = AssetServer::new();
    let image = assets.images.add(authored(
        256,
        256,
        2,
        ImageDimension::D2,
        PixelFormat::Rgba8Unorm,
        8,
        2,
    ));
    let mut texture = Texture::new_2d(None, image);
    texture.view_dimension = wgpu::TextureViewDimension::D2Array;
    texture.generate_mipmaps = true;
    let texture = assets.textures.add(texture);
    let snapshot = snapshot_asset_texture(&assets, texture).unwrap();
    assert_eq!(
        snapshot.mip_count, 8,
        "authored 256..2 chain is not padded/regenerated to 1x1"
    );
    assert!(!snapshot.generate_mipmaps);
    assert!(
        !snapshot
            .usage
            .contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
    );
    let mut base = Image::new(
        4,
        4,
        1,
        ImageDimension::D2,
        PixelFormat::R8Unorm,
        Some(vec![9; 16]),
    );
    base.mip_level_count = 3;
    assert_eq!(
        cpu_authored_mip_count(&base),
        Some(1),
        "native v1 base-only allocation intent remains valid"
    );
    let mut incomplete = Image::new(
        4,
        4,
        1,
        ImageDimension::D2,
        PixelFormat::R8Unorm,
        Some(vec![9; 20]),
    );
    incomplete.mip_level_count = 3;
    assert!(cpu_authored_mip_count(&incomplete).is_none());
    let image = assets.images.add(base);
    let mut t = Texture::new_2d(None, image);
    t.generate_mipmaps = true;
    let t = assets.textures.add(t);
    let s = snapshot_asset_texture(&assets, t).unwrap();
    assert_eq!(s.mip_count, 3);
    assert!(s.generate_mipmaps);
}

fn read_level(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    mip: u32,
    extent: wgpu::Extent3d,
    bpp: u32,
) -> Vec<u8> {
    let row = extent.width * bpp;
    let padded = row.div_ceil(256) * 256;
    let size =
        u64::from(padded) * u64::from(extent.height) * u64::from(extent.depth_or_array_layers);
    let read = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("authored-mip-readback"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: mip,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &read,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(extent.height),
            },
        },
        extent,
    );
    queue.submit([encoder.finish()]);
    let (send, recv) = std::sync::mpsc::channel();
    read.slice(..)
        .map_async(wgpu::MapMode::Read, move |r| send.send(r).unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    recv.recv().unwrap().unwrap();
    let mapped = read.slice(..).get_mapped_range();
    let mut result = Vec::new();
    for layer in 0..extent.depth_or_array_layers {
        for y in 0..extent.height {
            let start = ((layer * extent.height + y) * padded) as usize;
            result.extend_from_slice(&mapped[start..start + row as usize]);
        }
    }
    result
}

/// Copies back every texel of every authored mip/slice from production
/// GpuImage::new/update_content. Expected bytes come from the original CPU
/// payload (mip-major), not the uploader's generated offset table.
#[test]
fn authored_mips_gpu_array_cube_and_volume_roundtrip_and_update() {
    let gpu = pollster::block_on(SharedTestContext::new_headless(
        &RendererInitConfig::default(),
        &RendererSettings::default(),
        1,
        1,
        None,
    ))
    .unwrap();
    for (w, h, d, dim, format, view, count) in [
        (
            7,
            5,
            2,
            ImageDimension::D2,
            PixelFormat::Rgba8Unorm,
            wgpu::TextureViewDimension::D2Array,
            3,
        ),
        (
            4,
            4,
            6,
            ImageDimension::D2,
            PixelFormat::R8Unorm,
            wgpu::TextureViewDimension::Cube,
            3,
        ),
        (
            8,
            4,
            4,
            ImageDimension::D3,
            PixelFormat::Rgba16Float,
            wgpu::TextureViewDimension::D3,
            4,
        ),
    ] {
        let assets = AssetServer::new();
        let image = authored(w, h, d, dim, format, count, 3);
        let handle = assets.images.add(authored(w, h, d, dim, format, count, 3));
        let mut t = Texture::new_2d(None, handle);
        t.view_dimension = view;
        t.color_space = ColorSpace::Linear;
        let th = assets.textures.add(t);
        let mut spec = snapshot_asset_texture(&assets, th).unwrap().physical_spec();
        spec.usage |= wgpu::TextureUsages::COPY_SRC;
        let mut resident = GpuImage::new(&gpu.device, &gpu.queue, &image, spec, 1, 1);
        let allocation = resident.id;
        let initial_generation = resident.generation_id;
        for (version, seed) in [(1, 3), (2, 121)] {
            let cpu = authored(w, h, d, dim, format, count, seed);
            if version > 1 {
                resident.update_content(&gpu.queue, &cpu, version, u64::from(version));
            }
            assert_eq!(resident.mip_level_count, count);
            assert!(resident.mipmaps_submitted());
            assert_eq!(resident.id, allocation);
            let expected = cpu.data().unwrap();
            let mut offset = 0usize;
            for level in 0..count {
                let extent = wgpu::Extent3d {
                    width: (w >> level).max(1),
                    height: (h >> level).max(1),
                    depth_or_array_layers: if dim == ImageDimension::D3 {
                        (d >> level).max(1)
                    } else {
                        d
                    },
                };
                let n = (extent.width
                    * extent.height
                    * extent.depth_or_array_layers
                    * format.block_copy_size()) as usize;
                let actual = read_level(
                    &gpu.device,
                    &gpu.queue,
                    &resident.texture,
                    level,
                    extent,
                    format.block_copy_size(),
                );
                assert_eq!(
                    actual,
                    &expected[offset..offset + n],
                    "{dim:?} {format:?} mip{level} update{version}"
                );
                offset += n;
            }
            assert_eq!(offset, expected.len());
        }
        assert_ne!(resident.generation_id, initial_generation);
    }
}

#[test]
fn authored_mips_pool_shares_content_and_never_queues_regeneration() {
    let gpu = pollster::block_on(SharedTestContext::new_headless(
        &RendererInitConfig::default(),
        &RendererSettings::default(),
        1,
        1,
        None,
    ))
    .unwrap();
    let mut rm = ResourceManager::new(gpu.device.clone(), gpu.queue.clone(), 1);
    let assets = AssetServer::new();
    let image = assets.images.add(authored(
        4,
        4,
        1,
        ImageDimension::D2,
        PixelFormat::Rgba8Unorm,
        3,
        1,
    ));
    let make = |generate| {
        let mut t = Texture::new_2d(None, image);
        t.generate_mipmaps = generate;
        t
    };
    let a = assets.textures.add(make(false));
    let b = assets.textures.add(make(true));
    for h in [a, b, a, b] {
        assert!(matches!(
            rm.prepare_texture(&assets, h),
            ResourceState::Ready
        ));
        assert!(rm.take_mipmap_requests().is_empty());
    }
    let id = rm.get_texture_image(a).unwrap().id;
    assert_eq!(rm.get_texture_image(b).unwrap().id, id);
    assets.images.update(
        image,
        authored(4, 4, 1, ImageDimension::D2, PixelFormat::Rgba8Unorm, 3, 90),
    );
    for h in [b, a] {
        assert!(matches!(
            rm.prepare_texture(&assets, h),
            ResourceState::Ready
        ));
        assert!(rm.take_mipmap_requests().is_empty());
        assert!(rm.get_texture_image(h).unwrap().mipmaps_submitted());
    }
    assert_eq!(rm.get_texture_image(a).unwrap().id, id);
}
