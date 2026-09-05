//! Immutable GPU-retained quad meshes for larger diagnostic surfaces.
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

pub const MAX_RETAINED_HELPER_FACES: usize = 80_000;
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// Four aligned float4 lanes, also suitable for bounded binary display caches.
/// A face is a parallelogram; there is no triangle diagonal in wire mode.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct HelperMeshFace {
    pub origin: [f32; 4],
    pub edge_u: [f32; 4],
    pub edge_v: [f32; 4],
    pub normal: [f32; 4],
}

#[derive(Debug)]
pub struct RetainedHelperMesh {
    id: u64,
    faces: Box<[HelperMeshFace]>,
    minimum: Vec3,
    maximum: Vec3,
}
impl PartialEq for RetainedHelperMesh {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}
impl RetainedHelperMesh {
    #[must_use]
    pub fn new(faces: Vec<HelperMeshFace>) -> Option<Arc<Self>> {
        if faces.is_empty() || faces.len() > MAX_RETAINED_HELPER_FACES {
            return None;
        }
        let mut minimum = Vec3::splat(f32::INFINITY);
        let mut maximum = Vec3::splat(f32::NEG_INFINITY);
        for f in &faces {
            if [f.origin, f.edge_u, f.edge_v, f.normal]
                .iter()
                .any(|v| v.iter().any(|x| !x.is_finite()) || v[3] != 0.0)
            {
                return None;
            }
            let p = Vec3::from_slice(&f.origin);
            let u = Vec3::from_slice(&f.edge_u);
            let v = Vec3::from_slice(&f.edge_v);
            let n = Vec3::from_slice(&f.normal);
            let cross = u.cross(v).try_normalize()?;
            if (n.length_squared() - 1.0).abs() > 1e-4 || cross.dot(n).abs() < 0.9999 {
                return None;
            }
            for point in [p, p + u, p + v, p + u + v] {
                if !point.is_finite() {
                    return None;
                }
                minimum = minimum.min(point);
                maximum = maximum.max(point);
            }
        }
        Some(Arc::new(Self {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            faces: faces.into_boxed_slice(),
            minimum,
            maximum,
        }))
    }
    #[must_use]
    pub const fn id(&self) -> u64 {
        self.id
    }
    #[must_use]
    pub fn faces(&self) -> &[HelperMeshFace] {
        &self.faces
    }
    #[must_use]
    pub const fn bounds(&self) -> (Vec3, Vec3) {
        (self.minimum, self.maximum)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct HelperMeshInstance {
    pub mesh: Arc<RetainedHelperMesh>,
    pub transform: Mat4,
    /// Linear straight-alpha colour; fixed world shading is optional in shader.
    pub color: Vec4,
    pub wireframe: bool,
    pub line_width: f32,
}
impl HelperMeshInstance {
    #[must_use]
    pub fn valid(&self) -> bool {
        self.transform.is_finite()
            && self.transform.inverse().is_finite()
            && self.color.is_finite()
            && self.color.min_element() >= 0.0
            && self.color.w <= 1.0
            && self.line_width.is_finite()
            && (0.1..=64.0).contains(&self.line_width)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn immutable_identity_and_geometry_validation() {
        let face = HelperMeshFace {
            origin: [0.; 4],
            edge_u: [1., 0., 0., 0.],
            edge_v: [0., 1., 0., 0.],
            normal: [0., 0., 1., 0.],
        };
        let mesh = RetainedHelperMesh::new(vec![face]).unwrap();
        assert_eq!(mesh.id(), mesh.clone().id());
        assert_ne!(mesh.id(), RetainedHelperMesh::new(vec![face]).unwrap().id());
        assert!(RetainedHelperMesh::new(vec![]).is_none());
        assert!(
            RetainedHelperMesh::new(vec![HelperMeshFace {
                edge_v: [0.; 4],
                ..face
            }])
            .is_none()
        );
        assert!(
            RetainedHelperMesh::new(vec![HelperMeshFace {
                normal: [1., 1., 1., 0.],
                ..face
            }])
            .is_none()
        );
    }
}
