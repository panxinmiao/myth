//! Compile persistent Scene PhysicalMaterial bindings into immutable page PBR
//! resources. The generated assets are owned together and retire together.
use super::{PreparedTerrainCut, PreparedTerrainPatch, TerrainPage, terrain_error};
use crate::AssetServer;
use glam::{Vec3, Vec4};
use myth_core::Result;
use myth_resources::{
    ColorSpace, Image, ImageDimension, ImageHandle, Material, MaterialHandle, PhysicalFeatures,
    PixelFormat, RenderableMaterialTrait, Texture, TextureHandle, TextureSampler,
    material::{
        CanonicalMaterialBindingStamp, MaterialSettings, TerrainMaterial, TerrainMaterialTextures,
        TerrainPbrUniforms,
    },
    uniforms::{Mat3Uniform, UniformArray},
};
use myth_terrain::{
    Root, TerrainMaterialProfile, TerrainWeightAtlas, TerrainWeightSource, prepare_weight_atlas,
    stable_page_uv,
};
use std::{
    collections::BTreeMap,
    sync::{
        Arc, Weak,
        atomic::{AtomicU64, Ordering},
    },
};

/// Renderer-owned lookup table. Weak entries cannot keep abandoned allocations
/// alive; live arrays are owned by active, staging and retired page materials.
#[derive(Default)]
pub struct TerrainLayerCache {
    entries: Vec<Weak<PreparedTerrainLayers>>,
}
impl TerrainLayerCache {
    #[must_use]
    pub fn texture_bytes(&self) -> u64 {
        self.entries
            .iter()
            .filter_map(Weak::upgrade)
            .map(|layers| layers.texture_bytes)
            .sum()
    }
    #[must_use]
    pub fn cpu_bytes(&self) -> u64 {
        self.entries
            .iter()
            .filter_map(Weak::upgrade)
            .map(|layers| layers.cpu_bytes)
            .sum()
    }
}

#[derive(Clone, Copy)]
struct GeneratedMap {
    texture: TextureHandle,
    texture_identity: u64,
    image: ImageHandle,
    image_identity: u64,
}

impl GeneratedMap {
    fn is_registered(self, assets: &AssetServer) -> bool {
        assets.textures.get_version_and_identity(self.texture) == Some((1, self.texture_identity))
            && assets.images.get_version_and_identity(self.image) == Some((1, self.image_identity))
    }

    fn unregister(self, assets: &AssetServer) {
        assets
            .textures
            .remove_if_identity(self.texture, self.texture_identity);
        assets
            .images
            .remove_if_identity(self.image, self.image_identity);
    }
}

struct PreparedTerrainLayers {
    maps: [GeneratedMap; 2],
    texture_bytes: u64,
    cpu_bytes: u64,
    palette: Vec<u32>,
    dependencies: Vec<Dependency>,
    assets: AssetServer,
}
impl Drop for PreparedTerrainLayers {
    fn drop(&mut self) {
        for map in self.maps {
            map.unregister(&self.assets);
        }
    }
}

pub struct PreparedTerrainMaterial {
    pub material: MaterialHandle,
    pub textures: [TextureHandle; 3],
    pub images: [ImageHandle; 3],
    /// Per-page weight allocation; shared layer arrays are accounted separately.
    pub texture_bytes: u64,
    pub cpu_bytes: u64,
    /// New CPU texture bytes requiring upload, including newly compiled arrays.
    pub upload_bytes: u64,
    /// Additional GPU texture storage admitted by this preparation.
    pub allocated_texture_bytes: u64,
    material_registration: (MaterialHandle, u64),
    weight_map: GeneratedMap,
    checked_textures: AtomicU64,
    checked_images: AtomicU64,
    assets: AssetServer,
    layers: Arc<PreparedTerrainLayers>,
}
impl std::fmt::Debug for PreparedTerrainMaterial {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedTerrainMaterial")
            .field("material", &self.material)
            .field("texture_bytes", &self.texture_bytes)
            .finish_non_exhaustive()
    }
}
#[derive(Clone, PartialEq, Eq)]
enum Dependency {
    Material(
        MaterialHandle,
        (u32, u64),
        Option<CanonicalMaterialBindingStamp>,
    ),
    Texture(TextureHandle, (u32, u64)),
    Image(ImageHandle, (u32, u64)),
}
impl PreparedTerrainMaterial {
    /// Storage identity of the page material created for this publication.
    #[must_use]
    pub fn material_identity(&self) -> u64 {
        self.material_registration.1
    }

    /// Original identities in the same order as the public texture and image handles.
    #[must_use]
    pub fn texture_identities(&self) -> [u64; 3] {
        let [albedo, normal] = self.layers.maps;
        [
            self.weight_map.texture_identity,
            albedo.texture_identity,
            normal.texture_identity,
        ]
    }

    #[must_use]
    pub fn image_identities(&self) -> [u64; 3] {
        let [albedo, normal] = self.layers.maps;
        [
            self.weight_map.image_identity,
            albedo.image_identity,
            normal.image_identity,
        ]
    }

    /// Captured material/texture allocations and their content must still match.
    /// A false value requires a newly compiled page material before publication.
    #[must_use]
    pub fn is_current(&self) -> bool {
        self.maps_registered_in(&self.assets.textures, &self.checked_textures, |map| {
            (map.texture, map.texture_identity)
        }) && self.maps_registered_in(&self.assets.images, &self.checked_images, |map| {
            (map.image, map.image_identity)
        }) && self
            .layers
            .dependencies
            .iter()
            .all(|dependency| match dependency {
                Dependency::Material(handle, stamp, binding) => {
                    self.assets.materials.get_version_and_identity(*handle) == Some(*stamp)
                        && self.assets.materials.get(*handle).is_some_and(|material| {
                            material.as_renderable().canonical_binding_stamp() == *binding
                        })
                }
                Dependency::Texture(handle, stamp) => {
                    self.assets.textures.get_version_and_identity(*handle) == Some(*stamp)
                }
                Dependency::Image(handle, stamp) => {
                    self.assets.images.get_version_and_identity(*handle) == Some(*stamp)
                }
            })
    }
    #[must_use]
    pub fn shared_allocation_id(&self) -> usize {
        Arc::as_ptr(&self.layers) as usize
    }
    #[must_use]
    pub fn shared_texture_bytes(&self) -> u64 {
        self.layers.texture_bytes
    }
    #[must_use]
    pub fn shared_cpu_bytes(&self) -> u64 {
        self.layers.cpu_bytes
    }
    fn maps_registered_in<H: slotmap::Key, T>(
        &self,
        storage: &crate::AssetStorage<H, T>,
        checked_epoch: &AtomicU64,
        registration: impl Fn(GeneratedMap) -> (H, u64),
    ) -> bool {
        if checked_epoch.load(Ordering::Relaxed) == storage.global_version() {
            return true;
        }
        let slots = storage.read_lock();
        // Writers advance the epoch while holding the write lock. Only publish
        // the epoch read under the same guard as all three exact slot checks.
        let epoch = storage.global_version();
        for map in [self.weight_map, self.layers.maps[0], self.layers.maps[1]] {
            let (handle, identity) = registration(map);
            if !slots
                .get_loaded(handle)
                .is_some_and(|entry| entry.version == 1 && entry.identity == identity)
            {
                return false;
            }
        }
        checked_epoch.store(epoch, Ordering::Relaxed);
        true
    }

    /// The renderer checks this only while consuming a fence-completed owner.
    /// Cache lookups hold weak references and cannot prolong the allocation.
    #[must_use]
    pub fn owns_last_layer_reference(&self) -> bool {
        Arc::strong_count(&self.layers) == 1
    }
}
impl Drop for PreparedTerrainMaterial {
    fn drop(&mut self) {
        let (material, identity) = self.material_registration;
        self.assets.materials.remove_if_identity(material, identity);
        self.weight_map.unregister(&self.assets);
    }
}

struct Rgba {
    width: u32,
    height: u32,
    image: Arc<Image>,
}
struct LayerInput {
    color: Vec4,
    params: Vec4,
    uv: Vec4,
    maps: [Option<Rgba>; 4],
}

/// Standard terrain profile: opaque PhysicalMaterial base color, normal,
/// roughness and metalness. Source maps must be static RGBA8 with identity UV
/// transforms and matching dimensions. More advanced Physical extensions are
/// rejected explicitly instead of silently disappearing from the terrain.
pub fn prepare_terrain_material(
    assets: &AssetServer,
    root: &Root,
    page: &TerrainPage,
    bindings: &BTreeMap<String, MaterialHandle>,
    profile: TerrainMaterialProfile,
) -> Result<PreparedTerrainMaterial> {
    prepare_terrain_material_cached(
        assets,
        root,
        page,
        bindings,
        profile,
        &mut TerrainLayerCache::default(),
    )
}

pub fn prepare_terrain_material_cached(
    assets: &AssetServer,
    root: &Root,
    page: &TerrainPage,
    bindings: &BTreeMap<String, MaterialHandle>,
    profile: TerrainMaterialProfile,
    cache: &mut TerrainLayerCache,
) -> Result<PreparedTerrainMaterial> {
    let weights = prepare_weight_atlas(
        root,
        page.coord,
        &[TerrainWeightSource {
            coord: page.coord,
            weights: &page.weights,
        }],
        &[],
        profile,
    )
    .map_err(terrain_error)?;
    prepare_material(assets, root, page, bindings, profile, weights, cache)
}

/// Compile both temporal fields and their spatial neighbours. The cut owns all
/// source pages until this immutable atlas has been published by the renderer.
pub fn prepare_terrain_cut_material(
    assets: &AssetServer,
    cut: &PreparedTerrainCut,
    patch: &PreparedTerrainPatch,
    profile: TerrainMaterialProfile,
) -> Result<PreparedTerrainMaterial> {
    prepare_terrain_cut_material_cached(
        assets,
        cut,
        patch,
        profile,
        &mut TerrainLayerCache::default(),
    )
}

pub fn prepare_terrain_cut_material_cached(
    assets: &AssetServer,
    cut: &PreparedTerrainCut,
    patch: &PreparedTerrainPatch,
    profile: TerrainMaterialProfile,
    cache: &mut TerrainLayerCache,
) -> Result<PreparedTerrainMaterial> {
    let current: Vec<_> = cut
        .surface_pages
        .iter()
        .map(|page| TerrainWeightSource {
            coord: page.coord,
            weights: &page.weights,
        })
        .collect();
    let previous: Vec<_> = cut
        .transition_from
        .iter()
        .filter(|_| cut.morph_compatible)
        .flatten()
        .map(|page| TerrainWeightSource {
            coord: page.coord,
            weights: &page.weights,
        })
        .collect();
    let weights = prepare_weight_atlas(&cut.root, patch.coord, &current, &previous, profile)
        .map_err(terrain_error)?;
    prepare_material(
        assets,
        &cut.root,
        &patch.page,
        &cut.instance.material_bindings,
        profile,
        weights,
        cache,
    )
}

fn prepare_material(
    assets: &AssetServer,
    root: &Root,
    page: &TerrainPage,
    bindings: &BTreeMap<String, MaterialHandle>,
    profile: TerrainMaterialProfile,
    weights: TerrainWeightAtlas,
    cache: &mut TerrainLayerCache,
) -> Result<PreparedTerrainMaterial> {
    let mut dependencies = Vec::new();
    let mut inputs = Vec::new();
    for id in &weights.palette {
        let layer = root
            .layers
            .iter()
            .find(|layer| layer.id == *id)
            .ok_or_else(|| terrain_error("unknown layer ID"))?;
        let handle = *bindings.get(&layer.material_slot).ok_or_else(|| {
            terrain_error(format!("unbound material slot {}", layer.material_slot))
        })?;
        let (material, version, identity) = assets
            .materials
            .get_entry_with_identity(handle)
            .ok_or_else(|| terrain_error("material is unavailable"))?;
        let physical = material
            .as_physical()
            .ok_or_else(|| terrain_error("terrain layer binding must be PhysicalMaterial"))?;
        physical.flush_texture_transforms();
        let publication = material
            .try_read_publication()
            .ok_or_else(|| terrain_error("material publication is in progress"))?;
        let uniform = physical.uniforms();
        let defines = physical.shader_defines();
        if physical.settings() != MaterialSettings::default()
            || !PhysicalFeatures::STANDARD_PBR.contains(physical.features())
            || uniform.opacity.to_bits() != 1.0_f32.to_bits()
            || uniform.color.w.to_bits() != 1.0_f32.to_bits()
            || uniform.emissive != Vec3::ZERO
            || uniform.ior.to_bits() != 1.5_f32.to_bits()
            || uniform.specular_color != Vec3::ONE
            || uniform.specular_intensity.to_bits() != 1.0_f32.to_bits()
            || [
                "MAP_UV",
                "NORMAL_MAP_UV",
                "ROUGHNESS_MAP_UV",
                "METALNESS_MAP_UV",
            ]
            .into_iter()
            .any(|name| defines.contains(name))
            || [
                physical.emissive_map(),
                physical.ao_map(),
                physical.specular_map(),
                physical.specular_intensity_map(),
            ]
            .into_iter()
            .any(|m| m.is_some())
            || [
                uniform.map_transform,
                uniform.normal_map_transform,
                uniform.roughness_map_transform,
                uniform.metalness_map_transform,
            ]
            .into_iter()
            .any(|matrix| matrix != Mat3Uniform::IDENTITY)
        {
            return Err(terrain_error(
                "PhysicalMaterial is outside the opaque terrain base-PBR profile",
            ));
        }
        if !uniform.color.is_finite()
            || uniform.color.min_element() < 0.
            || !uniform.roughness.is_finite()
            || !(0. ..=1.).contains(&uniform.roughness)
            || !uniform.metalness.is_finite()
            || !(0. ..=1.).contains(&uniform.metalness)
            || !uniform.normal_scale.is_finite()
        {
            return Err(terrain_error("invalid terrain layer parameters"));
        }
        let handles = [
            physical.map(),
            physical.normal_map(),
            physical.roughness_map(),
            physical.metalness_map(),
        ];
        let color = uniform.color;
        let params = Vec4::new(
            uniform.roughness,
            uniform.metalness,
            uniform.normal_scale.x,
            uniform.normal_scale.y,
        );
        let binding_stamp = physical.canonical_binding_stamp();
        drop(uniform);
        drop(publication);
        dependencies.push(Dependency::Material(
            handle,
            (version, identity),
            binding_stamp,
        ));
        let mut maps = [None, None, None, None];
        for (index, handle) in handles.into_iter().enumerate() {
            if let Some(handle) = handle {
                maps[index] = Some(read_rgba(
                    assets,
                    handle,
                    if index == 0 {
                        ColorSpace::Srgb
                    } else {
                        ColorSpace::Linear
                    },
                    profile,
                    &mut dependencies,
                )?);
            }
        }
        inputs.push(LayerInput {
            color,
            params,
            uv: Vec4::from_array(
                stable_page_uv(&root.grid, page.coord, layer.uv_period_m).map_err(terrain_error)?,
            ),
            maps,
        });
    }
    let dimensions = inputs
        .iter()
        .flat_map(|layer| layer.maps.iter().flatten())
        .map(|image| (image.width, image.height))
        .next()
        .unwrap_or((1, 1));
    if inputs
        .iter()
        .flat_map(|layer| layer.maps.iter().flatten())
        .any(|image| (image.width, image.height) != dimensions)
    {
        return Err(terrain_error(
            "terrain array maps must have matching dimensions; normalize author images first",
        ));
    }
    let (width, height) = dimensions;
    let sample_count = width as usize * height as usize;
    let array_bytes = sample_count * 4 * inputs.len();
    // Static author Images are borrowed through their exact allocation Arcs.
    // Their bytes are not copied for every terrain page.
    cache.entries.retain(|entry| entry.strong_count() > 0);
    let cached = cache
        .entries
        .iter()
        .filter_map(Weak::upgrade)
        .find(|layers| {
            layers.palette == weights.palette
                && layers.dependencies == dependencies
                && Arc::ptr_eq(&layers.assets.materials, &assets.materials)
                && Arc::ptr_eq(&layers.assets.textures, &assets.textures)
                && Arc::ptr_eq(&layers.assets.images, &assets.images)
                && layers.maps.iter().all(|map| map.is_registered(assets))
        });
    if cached.is_none() && cache.entries.len() >= 64 {
        return Err(terrain_error(
            "terrain shared layer array cache exceeds 64 live allocations",
        ));
    }
    let cpu_bytes = weights.rgba.len() as u64;
    let upload_bytes = cpu_bytes
        + if cached.is_none() {
            array_bytes as u64 * 2
        } else {
            0
        };
    if upload_bytes > profile.max_preparation_bytes {
        return Err(terrain_error(
            "terrain material preparation memory budget exceeded",
        ));
    }
    let mut mip_texels = 0u64;
    let mut mip_width = width;
    let mut mip_height = height;
    loop {
        mip_texels += u64::from(mip_width) * u64::from(mip_height);
        if mip_width == 1 && mip_height == 1 {
            break;
        }
        mip_width = (mip_width / 2).max(1);
        mip_height = (mip_height / 2).max(1);
    }
    let texture_bytes = weights.rgba.len() as u64;
    let shared_texture_bytes = mip_texels * 4 * inputs.len() as u64 * 2;
    let allocated_texture_bytes = texture_bytes
        + if cached.is_none() {
            shared_texture_bytes
        } else {
            0
        };
    if allocated_texture_bytes > profile.max_page_texture_bytes {
        return Err(terrain_error("terrain page texture budget exceeded"));
    }
    let layers = if let Some(cached) = cached {
        cached
    } else {
        let mut albedo = Vec::with_capacity(array_bytes);
        let mut normal_pbr = Vec::with_capacity(array_bytes);
        for layer in &inputs {
            let maps: [Option<_>; 4] = std::array::from_fn(|index| {
                layer.maps[index].as_ref().and_then(|map| map.image.data())
            });
            for sample in 0..sample_count {
                let rgba = |index: usize, default: [u8; 4]| -> [u8; 4] {
                    maps[index].as_ref().map_or(default, |bytes| {
                        bytes[sample * 4..sample * 4 + 4]
                            .try_into()
                            .expect("validated RGBA image")
                    })
                };
                let color = rgba(0, [255; 4]);
                // Opaque albedo alpha stores linear metalness; RGB stays sRGB.
                albedo.extend_from_slice(&[color[0], color[1], color[2], rgba(3, [255; 4])[2]]);
                let normal = rgba(1, [128, 128, 255, 255]);
                normal_pbr.extend_from_slice(&[
                    normal[0],
                    normal[1],
                    normal[2],
                    rgba(2, [255; 4])[1],
                ]);
            }
        }
        let albedo_map = add_texture(
            assets,
            width,
            height,
            inputs.len() as u32,
            albedo,
            ColorSpace::Srgb,
            true,
            true,
        );
        let normal_map = add_texture(
            assets,
            width,
            height,
            inputs.len() as u32,
            normal_pbr,
            ColorSpace::Linear,
            true,
            true,
        );
        let layers = Arc::new(PreparedTerrainLayers {
            maps: [albedo_map, normal_map],
            texture_bytes: shared_texture_bytes,
            cpu_bytes: array_bytes as u64 * 2,
            palette: weights.palette.clone(),
            dependencies,
            assets: assets.clone(),
        });
        cache.entries.push(Arc::downgrade(&layers));
        layers
    };
    let mut uniforms = TerrainPbrUniforms {
        color: Vec4::ONE,
        opacity: 1.,
        roughness: 1.,
        layer_count: inputs.len() as u32,
        weight_cells: root.grid.weight_cells as f32,
        detail_start: profile.detail_fade_start_m,
        detail_end: profile.detail_fade_end_m,
        macro_strength: profile.macro_strength,
        macro_uv: Vec4::from_array(
            stable_page_uv(&root.grid, page.coord, profile.macro_period_m)
                .map_err(terrain_error)?,
        ),
        weight_fields: Vec4::new(
            weights.current_count as f32,
            weights.previous_count as f32,
            0.,
            0.,
        ),
        weight_rects: UniformArray::new([Vec4::ZERO; 32]),
        weight_meta: UniformArray::new([Vec4::ZERO; 32]),
        layer_colors: UniformArray::new([Vec4::ONE; 4]),
        layer_uv: UniformArray::new([Vec4::ZERO; 4]),
        layer_params: UniformArray::new([Vec4::ZERO; 4]),
        ..Default::default()
    };
    for (index, rect) in weights.rects.iter().enumerate() {
        uniforms.weight_rects[index] = Vec4::from_array(*rect);
        uniforms.weight_meta[index] = Vec4::new(weights.lods[index] as f32, 0., 0., 0.);
    }
    for (index, layer) in inputs.iter().enumerate() {
        uniforms.layer_colors[index] = layer.color;
        uniforms.layer_uv[index] = layer.uv;
        uniforms.layer_params[index] = layer.params;
    }
    let weight_map = add_texture(
        assets,
        weights.side,
        weights.side,
        weights.rects.len() as u32,
        weights.rgba,
        ColorSpace::Linear,
        true,
        false,
    );
    let [albedo, normal] = layers.maps;
    let (material, material_identity) =
        assets
            .materials
            .add_with_identity(Material::new_custom(TerrainMaterial::new(
                uniforms,
                TerrainMaterialTextures {
                    weights: weight_map.texture,
                    albedo_layers: albedo.texture,
                    normal_pbr_layers: normal.texture,
                },
            )));
    let prepared = PreparedTerrainMaterial {
        material,
        textures: [weight_map.texture, albedo.texture, normal.texture],
        images: [weight_map.image, albedo.image, normal.image],
        material_registration: (material, material_identity),
        checked_textures: AtomicU64::new(0),
        checked_images: AtomicU64::new(0),
        weight_map,
        texture_bytes,
        cpu_bytes,
        upload_bytes,
        allocated_texture_bytes,
        assets: assets.clone(),
        layers,
    };
    if !prepared.is_current() {
        return Err(terrain_error(
            "terrain material dependencies changed during compilation",
        ));
    }
    Ok(prepared)
}
fn read_rgba(
    assets: &AssetServer,
    handle: TextureHandle,
    space: ColorSpace,
    profile: TerrainMaterialProfile,
    dependencies: &mut Vec<Dependency>,
) -> Result<Rgba> {
    let (texture, version, identity) = assets
        .textures
        .get_entry_with_identity(handle)
        .ok_or_else(|| terrain_error("terrain texture is unavailable"))?;
    if texture.view_dimension != wgpu::TextureViewDimension::D2 || texture.color_space != space {
        return Err(terrain_error(
            "terrain source texture dimension/color space",
        ));
    }
    let (image, image_version, image_identity) = assets
        .images
        .get_entry_with_identity(texture.image)
        .ok_or_else(|| terrain_error("terrain source image is unavailable"))?;
    if image.format != PixelFormat::Rgba8Unorm
        || image.depth != 1
        || image.is_dynamic()
        || image.width == 0
        || image.height == 0
        || image.width > profile.max_texture_dimension
        || image.height > profile.max_texture_dimension
    {
        return Err(terrain_error(
            "terrain source image must be bounded static RGBA8",
        ));
    }
    let pixels = image
        .data()
        .ok_or_else(|| terrain_error("terrain image pixels are unavailable"))?;
    if pixels.len() != image.width as usize * image.height as usize * 4 {
        return Err(terrain_error("terrain source image byte length"));
    }
    drop(pixels);
    dependencies.push(Dependency::Texture(handle, (version, identity)));
    dependencies.push(Dependency::Image(
        texture.image,
        (image_version, image_identity),
    ));
    Ok(Rgba {
        width: image.width,
        height: image.height,
        image,
    })
}
#[allow(clippy::too_many_arguments)]
fn add_texture(
    assets: &AssetServer,
    width: u32,
    height: u32,
    layers: u32,
    bytes: Vec<u8>,
    space: ColorSpace,
    array: bool,
    mips: bool,
) -> GeneratedMap {
    let (image, image_identity) = assets.images.add_with_identity(Image::new(
        width,
        height,
        layers,
        ImageDimension::D2,
        PixelFormat::Rgba8Unorm,
        Some(bytes),
    ));
    let mut texture = Texture::new(
        Some("compiled terrain surface"),
        image,
        if array {
            wgpu::TextureViewDimension::D2Array
        } else {
            wgpu::TextureViewDimension::D2
        },
    );
    texture.color_space = space;
    texture.generate_mipmaps = mips;
    texture.sampler = if array && mips {
        TextureSampler::LINEAR_REPEAT
    } else {
        TextureSampler::LINEAR_CLAMP
    };
    let (texture, texture_identity) = assets.textures.add_with_identity(texture);
    GeneratedMap {
        texture,
        texture_identity,
        image,
        image_identity,
    }
}
