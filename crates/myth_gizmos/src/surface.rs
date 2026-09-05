//! Bounded outer surfaces of non-overlapping axis-aligned cells. This is
//! helper geometry, not a collision mesh or a replacement for source data.
use crate::GizmoBounds;
use glam::{Vec3, Vec4};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy)]
pub struct HelperSurfaceFace {
    pub corners: [Vec3; 4],
    pub normal: Vec3,
}

#[derive(Clone, Copy, Debug)]
struct Rect {
    min: [f32; 2],
    max: [f32; 2],
}

fn bits(value: f32) -> u32 {
    if value == 0.0 { 0 } else { value.to_bits() }
}

fn subtract(rect: Rect, cover: Rect, output: &mut Vec<Rect>) {
    let lo = std::array::from_fn::<_, 2, _>(|a| rect.min[a].max(cover.min[a]));
    let hi = std::array::from_fn::<_, 2, _>(|a| rect.max[a].min(cover.max[a]));
    if lo[0] >= hi[0] || lo[1] >= hi[1] {
        output.push(rect);
        return;
    }
    for (min, max) in [
        (rect.min, [lo[0], rect.max[1]]),
        ([hi[0], rect.min[1]], rect.max),
        ([lo[0], rect.min[1]], [hi[0], lo[1]]),
        ([lo[0], hi[1]], [hi[0], rect.max[1]]),
    ] {
        if min[0] < max[0] && min[1] < max[1] {
            output.push(Rect { min, max });
        }
    }
}

// Exact authored-grid adjacency: an epsilon would bridge real gaps.
#[allow(clippy::float_cmp)]
fn merge(rects: Vec<Rect>, axis: usize) -> Vec<Rect> {
    let other = 1 - axis;
    let mut groups = BTreeMap::<_, Vec<Rect>>::new();
    for r in rects {
        groups
            .entry((bits(r.min[other]), bits(r.max[other])))
            .or_default()
            .push(r);
    }
    let mut output: Vec<Rect> = Vec::new();
    for (_, mut row) in groups {
        row.sort_by(|a, b| a.min[axis].total_cmp(&b.min[axis]));
        let start = output.len();
        for r in row {
            if output.len() > start && output.last().unwrap().max[axis] == r.min[axis] {
                output.last_mut().unwrap().max[axis] = r.max[axis];
            } else {
                output.push(r);
            }
        }
    }
    output
}

/// Removes internal faces, including partial coarse/fine cell interfaces, then
/// merges adjacent coplanar rectangles. Inputs must be non-overlapping cells in
/// the same exact coordinate grid (touching boundaries are allowed). Invalid,
/// overlapping or excessive input fails closed so callers can show wire boxes.
/// No dense voxel grid is expanded. Geometry is built once when data changes.
#[must_use]
pub fn box_union_surface(
    cells: &[GizmoBounds],
    max_faces: usize,
) -> Option<Vec<HelperSurfaceFace>> {
    if cells.len() > 4096 || max_faces == 0 || max_faces > 16_384 {
        return None;
    }
    for (i, a) in cells.iter().enumerate() {
        if !a.minimum.is_finite() || !a.maximum.is_finite() || !a.minimum.cmplt(a.maximum).all() {
            return None;
        }
        for b in &cells[..i] {
            if a.minimum.cmplt(b.maximum).all() && b.minimum.cmplt(a.maximum).all() {
                return None;
            }
        }
    }
    let mut planes = BTreeMap::<(usize, u32), [Vec<Rect>; 2]>::new();
    for cell in cells {
        for axis in 0..3 {
            let u = (axis + 1) % 3;
            let v = (axis + 2) % 3;
            let rect = Rect {
                min: [cell.minimum[u], cell.minimum[v]],
                max: [cell.maximum[u], cell.maximum[v]],
            };
            for (side, value) in [cell.minimum[axis], cell.maximum[axis]]
                .into_iter()
                .enumerate()
            {
                planes.entry((axis, bits(value))).or_default()[side].push(rect);
            }
        }
    }
    let mut faces = Vec::new();
    for ((axis, value), sides) in planes {
        let u = (axis + 1) % 3;
        let v = (axis + 2) % 3;
        for side in 0..2 {
            let mut exposed = Vec::new();
            for rect in &sides[side] {
                let mut fragments = vec![*rect];
                for cover in &sides[1 - side] {
                    let mut next = Vec::new();
                    for fragment in fragments {
                        subtract(fragment, *cover, &mut next);
                    }
                    if next.len() + exposed.len() + faces.len() > max_faces {
                        return None;
                    }
                    fragments = next;
                    if fragments.is_empty() {
                        break;
                    }
                }
                exposed.extend(fragments);
                if exposed.len() + faces.len() > max_faces {
                    return None;
                }
            }
            let exposed = merge(merge(exposed, 0), 1);
            for r in exposed {
                let mut corners = [
                    [r.min[0], r.min[1]],
                    [r.max[0], r.min[1]],
                    [r.max[0], r.max[1]],
                    [r.min[0], r.max[1]],
                ]
                .map(|p| {
                    let mut point = Vec3::ZERO;
                    point[axis] = f32::from_bits(value);
                    point[u] = p[0];
                    point[v] = p[1];
                    point
                });
                if side == 0 {
                    corners.reverse();
                }
                let mut normal = Vec3::ZERO;
                normal[axis] = if side == 0 { -1.0 } else { 1.0 };
                faces.push(HelperSurfaceFace { corners, normal });
            }
        }
    }
    Some(faces)
}

/// Simple fixed-world directional contrast for editor surfaces, not lighting
/// applied to scene content. Alpha is kept separate from face orientation.
#[must_use]
pub fn helper_surface_color(rgb: Vec3, normal: Vec3, opacity: f32) -> Vec4 {
    let light = Vec3::new(-0.35, 0.8, 0.45).normalize();
    (rgb * (0.55 + 0.45 * normal.normalize_or_zero().dot(light).max(0.0))).extend(opacity)
}

#[cfg(test)]
#[allow(clippy::float_cmp)] // Integer-valued fixture areas are exact.
mod tests {
    use super::*;
    fn cell(min: [f32; 3], max: [f32; 3]) -> GizmoBounds {
        GizmoBounds {
            minimum: min.into(),
            maximum: max.into(),
        }
    }
    fn area(faces: &[HelperSurfaceFace]) -> f32 {
        faces
            .iter()
            .map(|f| {
                (f.corners[1] - f.corners[0])
                    .cross(f.corners[3] - f.corners[0])
                    .length()
            })
            .sum()
    }
    #[test]
    fn adjacent_cells_merge_to_one_box_boundary() {
        let cells = [
            cell([0., 0., 0.], [1., 1., 1.]),
            cell([1., 0., 0.], [2., 1., 1.]),
        ];
        let faces = box_union_surface(&cells, 100).unwrap();
        assert_eq!(faces.len(), 6);
        assert_eq!(area(&faces), 10.);
    }
    #[test]
    fn coarse_fine_interface_removes_only_covered_face() {
        let cells = [
            cell([0., 0., 0.], [1., 2., 2.]),
            cell([1., 0., 0.], [2., 1., 1.]),
        ];
        let faces = box_union_surface(&cells, 100).unwrap();
        assert_eq!(area(&faces), 20.);
        for f in &faces {
            assert!(
                (f.corners[1] - f.corners[0])
                    .cross(f.corners[3] - f.corners[0])
                    .dot(f.normal)
                    > 0.
            );
        }
    }
    #[test]
    fn invalid_overlap_and_budget_fail_closed() {
        let a = cell([0., 0., 0.], [1., 1., 1.]);
        assert!(box_union_surface(&[a, a], 100).is_none());
        assert!(box_union_surface(&[a], 1).is_none());
        assert!(box_union_surface(&[cell([0., 0., 0.], [f32::NAN, 1., 1.])], 100).is_none());
        assert!(box_union_surface(&[], 100).unwrap().is_empty());
    }
}
