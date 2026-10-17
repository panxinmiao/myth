//! Explicit collision for authored bridges and cave walls. Road ground stays
//! authoritative in the terrain surface, and river water is never a floor.

use super::TerrainLinearSnapshot;
use crate::AssetServer;
use glam::{DVec3, Vec3};
use myth_core::NodeHandle;
use myth_resources::{
    CapsuleCastHit, CapsuleOverlap, CharacterCollisionBounds, CharacterCollisionQuery,
    CharacterCollisionQueryError, OrientedCapsule, TriangleMeshCollider, VerticalCapsule,
};
use myth_scene::{OriginToken, Scene, TerrainInstance};
use myth_terrain::content::ContentSuppressionSnapshot;
use myth_terrain::{Root, TerrainQueryFrame, linear_content::LinearKind};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

type QueryError = CharacterCollisionQueryError;

/// A pinned, explicitly registered collider view in one Scene coordinate frame.
/// Call `validate_scene` before every movement transaction, just like the LOD0
/// terrain collision manager's Scene handoff. Old CPU records remain readable;
/// source/owner/origin changes revoke this view for live collision.
pub struct TerrainLinearCollisionSnapshot {
    snapshot: Arc<TerrainLinearSnapshot>,
    assets: AssetServer,
    owner: NodeHandle,
    instance: TerrainInstance,
    origin: OriginToken,
    root: Arc<Root>,
    asset_identity: u64,
    frame: TerrainQueryFrame,
    valid: AtomicBool,
    max_triangles: usize,
    state: Option<ContentSuppressionSnapshot>,
}

impl TerrainLinearCollisionSnapshot {
    pub fn new(
        snapshot: Arc<TerrainLinearSnapshot>,
        assets: &AssetServer,
        scene: &Scene,
        owner: NodeHandle,
        max_triangles: usize,
    ) -> Result<Self, QueryError> {
        let (instance, frame) = capture_frame(scene, owner)?;
        let (asset, _, identity) = assets
            .terrains
            .get_entry_with_identity(instance.asset)
            .ok_or(QueryError::Unavailable)?;
        let root = asset.root.clone();
        let manifest = &snapshot.source.manifest;
        if max_triangles == 0
            || max_triangles > 131_072
            || !snapshot.is_current()
            || snapshot.instance_id != instance.instance_id.to_string()
            || manifest.dataset_id != root.dataset_id
            || manifest.terrain_grid_id != root.grid_id
            || manifest.cell_size_m != root.grid.cell_size_m
            || scene.world_origin().cell_size_m != root.grid.cell_size_m
            || !root.content_refs.iter().any(|reference| {
                reference.id == manifest.namespace && reference.sha256 == snapshot.source.revision
            })
        {
            return Err(QueryError::Unavailable);
        }
        Ok(Self {
            snapshot,
            assets: assets.clone(),
            owner,
            instance,
            origin: scene.origin_token(),
            root,
            asset_identity: identity,
            frame,
            valid: AtomicBool::new(true),
            max_triangles,
            state: None,
        })
    }
    pub fn snapshot(&self) -> &Arc<TerrainLinearSnapshot> {
        &self.snapshot
    }
    /// Capture the same application state used for drawing. A changed state
    /// creates a new collision view; disabled bridge mechanisms cannot leave
    /// invisible collision behind.
    pub fn with_state(mut self, state: ContentSuppressionSnapshot) -> Result<Self, QueryError> {
        let manifest = &self.snapshot.source.manifest;
        if state.instance_id != self.instance.instance_id
            || state.dataset_id != manifest.dataset_id
            || state.namespace.to_string() != manifest.namespace
            || state.recipe_version != manifest.version
            || state.recipe_hash != manifest.source_sha256
        {
            return Err(QueryError::Unavailable);
        }
        self.state = Some(state);
        Ok(self)
    }
    pub fn validate_scene(&self, scene: &Scene) -> Result<(), QueryError> {
        if scene.origin_token() != self.origin
            || !capture_frame(scene, self.owner)
                .is_ok_and(|(instance, frame)| instance == self.instance && frame == self.frame)
        {
            self.valid.store(false, Ordering::Release);
        }
        self.available()
    }
    fn available(&self) -> Result<(), QueryError> {
        if !self.valid.load(Ordering::Acquire)
            || !self.snapshot.is_current()
            || !self
                .assets
                .terrains
                .get_entry_with_identity(self.instance.asset)
                .is_some_and(|(asset, _, identity)| {
                    identity == self.asset_identity && Arc::ptr_eq(&asset.root, &self.root)
                })
        {
            return Err(QueryError::Unavailable);
        }
        Ok(())
    }
    fn offset(&self, base: [i64; 2], height: f64) -> DVec3 {
        let n = i128::from(self.root.grid.tile_cells);
        let axis = |index: usize| {
            ((i128::from(base[index]) + i128::from(self.frame.anchor_tile[index]) * n
                - i128::from(self.frame.origin_base_cells[index])) as f64)
                * self.root.grid.cell_size_m[index]
        };
        DVec3::new(axis(0), height - self.frame.origin_height_m, axis(1))
            + DVec3::from_array(self.frame.anchor_offset_m)
            + DVec3::from_array(self.frame.translation_m)
    }
    fn collider(
        &self,
        center: Vec3,
        capsule: OrientedCapsule,
        movement: Vec3,
    ) -> Result<TriangleMeshCollider, QueryError> {
        self.available()?;
        let bounds =
            CharacterCollisionBounds::closed_oriented_capsule_sweep(center, capsule, movement)?;
        let min = bounds.min().as_dvec3();
        let max = bounds.max().as_dvec3();
        let manifest = &self.snapshot.source.manifest;
        let span = i128::from(manifest.region_span);
        let mut required = Vec::new();
        for reference in &manifest.pages {
            let x = i128::from(reference.region.x) * span;
            let z = i128::from(reference.region.z) * span;
            let base = [
                i64::try_from(x).map_err(|_| QueryError::Unavailable)?,
                i64::try_from(z).map_err(|_| QueryError::Unavailable)?,
            ];
            let lo = self.offset(base, 0.0);
            let hi = lo
                + DVec3::new(
                    manifest.region_span as f64 * manifest.cell_size_m[0],
                    0.0,
                    manifest.region_span as f64 * manifest.cell_size_m[1],
                );
            if min.x <= hi.x && max.x >= lo.x && min.z <= hi.z && max.z >= lo.z {
                let page = self
                    .snapshot
                    .pages
                    .get(&reference.region)
                    .ok_or(QueryError::Unavailable)?;
                required.push(page);
            }
        }
        let mut triangles = Vec::new();
        for page in required {
            for mesh in &page.meshes {
                if !mesh.collidable
                    || !matches!(mesh.kind, LinearKind::Bridge | LinearKind::CaveWall)
                {
                    continue;
                }
                if let Some(state) = &self.state {
                    let object = myth_terrain::linear_content::linear_object_id(
                        &manifest.namespace,
                        &mesh.author_id,
                    )
                    .map_err(|_| QueryError::Unavailable)?;
                    if state.suppressed_ids.contains(&object) {
                        continue;
                    }
                }
                let offset = self.offset(mesh.origin_base_cell, mesh.origin_height_m);
                for indices in mesh.indices.chunks_exact(3) {
                    let triangle = [indices[0], indices[1], indices[2]].map(|index| {
                        offset + DVec3::from_array(mesh.vertices[index as usize].map(f64::from))
                    });
                    let lo = triangle[0].min(triangle[1]).min(triangle[2]);
                    let hi = triangle[0].max(triangle[1]).max(triangle[2]);
                    if lo.cmple(max).all() && hi.cmpge(min).all() {
                        if triangles.len() >= self.max_triangles {
                            return Err(QueryError::Unavailable);
                        }
                        let converted = triangle.map(DVec3::as_vec3);
                        if triangle.iter().zip(&converted).any(|(precise, local)| {
                            !local.is_finite()
                                || (*precise - local.as_dvec3()).abs().max_element() > 0.0001
                        }) {
                            return Err(QueryError::Unavailable);
                        }
                        triangles.push(converted);
                    }
                }
            }
        }
        TriangleMeshCollider::new(triangles)
    }
}

impl CharacterCollisionQuery for TerrainLinearCollisionSnapshot {
    fn vertical_capsule_overlap(
        &self,
        center: Vec3,
        capsule: VerticalCapsule,
    ) -> Result<Option<CapsuleOverlap>, QueryError> {
        self.oriented_capsule_overlap(center, capsule.into())
    }
    fn vertical_capsule_cast(
        &self,
        center: Vec3,
        capsule: VerticalCapsule,
        movement: Vec3,
    ) -> Result<Option<CapsuleCastHit>, QueryError> {
        self.oriented_capsule_cast(center, capsule.into(), movement)
    }
    fn oriented_capsule_overlap(
        &self,
        center: Vec3,
        capsule: OrientedCapsule,
    ) -> Result<Option<CapsuleOverlap>, QueryError> {
        let result = self
            .collider(center, capsule, Vec3::ZERO)?
            .oriented_capsule_overlap(center, capsule);
        self.available()?;
        result
    }
    fn oriented_capsule_cast(
        &self,
        center: Vec3,
        capsule: OrientedCapsule,
        movement: Vec3,
    ) -> Result<Option<CapsuleCastHit>, QueryError> {
        let result = self
            .collider(center, capsule, movement)?
            .oriented_capsule_cast(center, capsule, movement);
        self.available()?;
        result
    }
}

fn capture_frame(
    scene: &Scene,
    owner: NodeHandle,
) -> Result<(TerrainInstance, TerrainQueryFrame), QueryError> {
    let instance = scene
        .terrain_instance(owner)
        .ok_or(QueryError::Unavailable)?
        .clone();
    let mut translation = DVec3::ZERO;
    let mut ancestor = Some(owner);
    while let Some(handle) = ancestor {
        let node = scene.node(handle).ok_or(QueryError::Unavailable)?;
        let transform = &node.transform;
        if transform.rotation.x != 0.0
            || transform.rotation.y != 0.0
            || transform.rotation.z != 0.0
            || transform.rotation.w.abs() != 1.0
            || transform.scale != Vec3::ONE
            || !transform.position.is_finite()
        {
            return Err(QueryError::Unavailable);
        }
        translation += transform.position.as_dvec3();
        ancestor = node.parent();
    }
    let origin = scene.world_origin();
    Ok((
        instance.clone(),
        TerrainQueryFrame {
            origin_base_cells: origin.base_cells,
            origin_height_m: origin.height_m,
            anchor_tile: instance.anchor_tile,
            anchor_offset_m: instance.anchor_offset_m,
            translation_m: translation.to_array(),
        },
    ))
}
