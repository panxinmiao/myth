//! Code-only component recipes for reproducing showcase model subtrees.
//! They retain the fixed demonstration bindings without adding editor commands
//! or defining a general material/light authoring model.

use std::collections::{BTreeMap, BTreeSet};

use myth::prelude::{Mat4, Quat, Transform, Vec3};
use myth_scene_io::{
    AssetDocument, BehaviorAssetKind, BehaviorAssetReference, BehaviorOwner, LoadedScene,
    MaterialDocument, NodeDocument, Result, SceneDocument, SceneIoError, TransformDocument,
};
use showcase::editor_support::{lantern as sequence, prism as optics};
use showcase::{lantern, prism};

use crate::scene::session::EditorSession;
use crate::scene::workflow;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComponentKind {
    PrismOptics,
    LanternLighting,
}

impl ComponentKind {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::PrismOptics => "Prism glass materials and optics",
            Self::LanternLighting => "Lantern fixture lights and sequence",
        }
    }
}

/// Validate the complete selected subtree before creating any components. The
/// returned candidate is one Undo transaction; a missing source or invalid
/// runtime binding leaves the caller's original session unchanged.
pub async fn add_components(
    mut session: EditorSession,
    root_id: &str,
    kind: ComponentKind,
) -> Result<(EditorSession, LoadedScene)> {
    let subtree = Subtree::new(&session.document, root_id)?;
    let type_id = match kind {
        ComponentKind::PrismOptics => optics::TYPE_ID,
        ComponentKind::LanternLighting => sequence::TYPE_ID,
    };
    if session.document.behaviors.iter().any(|behavior| {
        behavior.type_id == type_id
            && behavior
                .node_refs
                .values()
                .any(|id| subtree.ids.contains(id))
    }) {
        return Err(invalid(
            "This subtree already has the corresponding behavior. Edit it in Scene Logic instead of adding a second controller.",
        ));
    }
    match kind {
        ComponentKind::PrismOptics => {
            for name in ["Glass_Clear", "Glass_Violet", "Glass_Amber"] {
                subtree.mesh(name)?;
            }
        }
        ComponentKind::LanternLighting => {
            for index in 0..sequence::LIGHT_COUNT {
                subtree.named(&format!("LampAnchor_{index:02}"))?;
                subtree.mesh(&format!("LampLens_{index:02}"))?;
            }
            subtree.optional_mesh("Architecture | Stage | blue-black seamless")?;
            let anchor = subtree.named("LampAnchor_22")?;
            spot_transform(subtree.local_matrices[&anchor.id])?;
        }
    }
    // Capture only newly generated resource descriptions in an empty staging
    // scene. Existing transforms, animation poses and global settings are not
    // round-tripped through runtime defaults while adding these components.
    let mut staging =
        workflow::instantiate_document(&SceneDocument::new(), &session.asset_base).await?;
    let prefix = format!("components/{}", uuid::Uuid::new_v4());
    let mut candidate = session.document.clone();
    match kind {
        ComponentKind::PrismOptics => add_prism(&mut candidate, &subtree, &mut staging, &prefix)?,
        ComponentKind::LanternLighting => {
            add_lantern(&mut candidate, &subtree, &mut staging, &prefix)?;
        }
    }
    candidate.validate()?;
    let loaded = workflow::instantiate_document(&candidate, &session.asset_base).await?;
    session.apply_document(kind.label(), candidate)?;
    session.selected = Some(root_id.into());
    Ok((session, loaded))
}

fn add_prism(
    document: &mut SceneDocument,
    subtree: &Subtree<'_>,
    staging: &mut LoadedScene,
    prefix: &str,
) -> Result<()> {
    let glass = prism::GlassMaterials::from_assets(&staging.assets);
    for (variant, enabled) in [("on", true), ("off", false)] {
        for (page, handle) in optics::PAGES.into_iter().zip(glass.handles(enabled)) {
            staging.register_material(format!("{prefix}/glass/{page}/{variant}"), handle)?;
        }
    }
    let mut behavior = optics::descriptor().create_document(BehaviorOwner::Scene)?;
    behavior.id = format!("{prefix}/prism-optics");
    for (page, name) in
        optics::PAGES
            .into_iter()
            .zip(["Glass_Clear", "Glass_Violet", "Glass_Amber"])
    {
        let id = &subtree.mesh(name)?.id;
        behavior.node_refs.insert(page.into(), id.clone());
        for variant in ["on", "off"] {
            let material = format!("{prefix}/glass/{page}/{variant}");
            behavior
                .asset_refs
                .insert(format!("{page}_{variant}"), material_ref(material));
        }
        let mesh = document
            .nodes
            .iter_mut()
            .find(|node| &node.id == id)
            .and_then(|node| node.mesh.as_mut())
            .expect("validated page mesh");
        mesh.material = format!("{prefix}/glass/{page}/on");
        mesh.cast_shadows = false;
    }
    let assets = staging.snapshot()?.assets;
    for (id, mut asset) in assets {
        let label = id.strip_prefix(&format!("{prefix}/glass/")).unwrap_or(&id);
        name_material(&mut asset, format!("Prism glass / {label}"));
        document.assets.insert(id, asset);
    }
    optics::descriptor().validate_document(&behavior)?;
    document.behaviors.push(behavior);
    Ok(())
}

fn add_lantern(
    document: &mut SceneDocument,
    subtree: &Subtree<'_>,
    staging: &mut LoadedScene,
    prefix: &str,
) -> Result<()> {
    let materials = lantern::CourtMaterials::from_assets(&staging.assets);
    for (index, handle) in materials.handles().into_iter().enumerate() {
        staging.register_material(format!("{prefix}/glow/{index:02}"), handle)?;
    }
    let mut lights = Vec::new();
    for index in 0..sequence::LIGHT_COUNT {
        let light = staging
            .scene
            .add_light(lantern::fixture_light(index, false).expect("fixture index in range"));
        staging
            .scene
            .set_name(light, &format!("Lantern light {index:02}"));
        staging
            .bindings
            .nodes
            .insert(format!("{prefix}/light/{index:02}"), light);
        lights.push((index, light));
    }
    // Use the same curve function as the live behavior for the initial settled
    // authoring view. Lens level 23 is its full-lit value at time 6.
    lantern::animate_bound(
        &mut staging.scene,
        &lights,
        &[],
        materials,
        false,
        lantern::CourtFrame {
            preset: lantern::VisualPreset::Night,
            time: 6.0,
            courtyard: true,
        },
    );
    let generated = staging.snapshot()?;
    for (id, mut asset) in generated.assets {
        let label = id.rsplit('/').next().unwrap_or(&id);
        name_material(&mut asset, format!("Lantern diffuser / level {label}"));
        document.assets.insert(id, asset);
    }
    let mut nodes: BTreeMap<_, _> = generated
        .nodes
        .into_iter()
        .map(|node| (node.id.clone(), node))
        .collect();
    let mut behavior = sequence::descriptor().create_document(BehaviorOwner::Scene)?;
    behavior.id = format!("{prefix}/lantern-sequence");
    for index in 0..sequence::LIGHT_COUNT {
        let anchor = subtree.named(&format!("LampAnchor_{index:02}"))?;
        let lens = subtree.mesh(&format!("LampLens_{index:02}"))?;
        let id = format!("{prefix}/light/{index:02}");
        let mut light = nodes.remove(&id).expect("generated fixture light");
        if index == 22 {
            light.transform = spot_transform(subtree.local_matrices[&anchor.id])?;
        }
        // Local zero puts each emitter at its authored locator. Parenting also
        // keeps them together when a user moves the whole model or one fixture.
        document
            .nodes
            .iter_mut()
            .find(|node| node.id == anchor.id)
            .expect("validated anchor")
            .children
            .push(id.clone());
        document.nodes.push(light);
        let mesh = document
            .nodes
            .iter_mut()
            .find(|node| node.id == lens.id)
            .and_then(|node| node.mesh.as_mut())
            .expect("validated diffuser mesh");
        mesh.material = format!("{prefix}/glow/23");
        mesh.cast_shadows = false;
        behavior.node_refs.insert(format!("light_{index:02}"), id);
        behavior
            .node_refs
            .insert(format!("lens_{index:02}"), lens.id.clone());
    }
    if let Some(stage) = subtree.optional_mesh("Architecture | Stage | blue-black seamless")? {
        let mesh = document
            .nodes
            .iter_mut()
            .find(|node| node.id == stage.id)
            .and_then(|node| node.mesh.as_mut())
            .expect("validated stage mesh");
        mesh.cast_shadows = false;
        mesh.receive_shadows = true;
    }
    for index in 0..sequence::MATERIAL_COUNT {
        behavior.asset_refs.insert(
            format!("glow_{index:02}"),
            material_ref(format!("{prefix}/glow/{index:02}")),
        );
    }
    sequence::descriptor().validate_document(&behavior)?;
    document.behaviors.push(behavior);
    Ok(())
}

fn material_ref(asset: String) -> BehaviorAssetReference {
    BehaviorAssetReference {
        asset,
        kind: BehaviorAssetKind::Material,
    }
}

fn name_material(asset: &mut AssetDocument, name: String) {
    if let AssetDocument::Material(MaterialDocument::Physical(material)) = asset {
        material.data.name = Some(name);
    }
}

fn spot_transform(anchor: Mat4) -> Result<TransformDocument> {
    let inverse = anchor.inverse();
    if !inverse.is_finite() {
        return Err(invalid(
            "LampAnchor_22 has a singular transform. Restore a nonzero scale before adding its spotlight.",
        ));
    }
    let target = inverse.transform_point3(Vec3::new(-0.7, 1.4, 0.6));
    if !target.is_finite() || target.length_squared() < 1.0e-12 {
        return Err(invalid(
            "LampAnchor_22 coincides with its spotlight target.",
        ));
    }
    let mut transform = Transform::new();
    let up = if target.normalize().cross(Vec3::Y).length_squared() < 1.0e-4 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    transform.look_at(target, up);
    TransformDocument::from_runtime(&transform)
}

struct Subtree<'a> {
    ids: BTreeSet<String>,
    names: BTreeMap<&'a str, Vec<&'a NodeDocument>>,
    local_matrices: BTreeMap<String, Mat4>,
}

impl<'a> Subtree<'a> {
    fn new(document: &'a SceneDocument, root: &str) -> Result<Self> {
        document.validate()?;
        let nodes: BTreeMap<_, _> = document
            .nodes
            .iter()
            .map(|node| (node.id.as_str(), node))
            .collect();
        if !nodes.contains_key(root) {
            return Err(invalid("Select the imported model's root node first."));
        }
        let mut result = Self {
            ids: BTreeSet::new(),
            names: BTreeMap::new(),
            local_matrices: BTreeMap::new(),
        };
        let mut queue = vec![(root, Mat4::IDENTITY)];
        while let Some((id, matrix)) = queue.pop() {
            let node = nodes[id];
            result.ids.insert(node.id.clone());
            result.local_matrices.insert(node.id.clone(), matrix);
            if let Some(name) = &node.name {
                result.names.entry(name).or_default().push(node);
            }
            for child in &node.children {
                let transform = &nodes[child.as_str()].transform;
                let local = Mat4::from_scale_rotation_translation(
                    Vec3::from_array(transform.scale),
                    Quat::from_array(transform.rotation),
                    Vec3::from_array(transform.translation),
                );
                queue.push((child, matrix * local));
            }
        }
        Ok(result)
    }

    fn named(&self, name: &str) -> Result<&'a NodeDocument> {
        let nodes = self.names.get(name).ok_or_else(|| invalid(format!("The selected subtree is missing '{name}'. Select its model root or create the named component first.")))?;
        if nodes.len() != 1 {
            return Err(invalid(format!(
                "The selected subtree contains multiple '{name}' nodes. Choose one model instance or give the components unique names."
            )));
        }
        Ok(nodes[0])
    }

    fn mesh(&self, name: &str) -> Result<&'a NodeDocument> {
        let node = self.named(name)?;
        if node.mesh.is_none() {
            return Err(invalid(format!(
                "'{name}' must be a renderable mesh, not an empty group."
            )));
        }
        Ok(node)
    }

    fn optional_mesh(&self, name: &str) -> Result<Option<&'a NodeDocument>> {
        self.names
            .contains_key(name)
            .then(|| self.mesh(name))
            .transpose()
    }
}

fn invalid(message: impl std::fmt::Display) -> SceneIoError {
    SceneIoError::Invalid(format!("Showcase components: {message}"))
}
