//! Bounded standard material bindings shared by tool schema and validation.
use myth_scene_io::{AssetDocument, Result, SceneDocument, TextureColorSpace, TextureDocument};
use serde::{Deserialize, Serialize};

use super::operations::invalid;

macro_rules! slots {
    ($($variant:ident => $name:literal),+ $(,)?) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
        #[serde(rename_all = "snake_case")]
        pub enum MaterialTextureSlot { $($variant),+ }
        impl MaterialTextureSlot {
            pub const NAMES: [&'static str; 18] = [$($name),+];
            #[must_use]
            pub const fn name(self) -> &'static str { match self { $(Self::$variant => $name),+ } }
        }
    };
}
slots! {
    Map => "map", NormalMap => "normal_map", RoughnessMap => "roughness_map",
    MetalnessMap => "metalness_map", EmissiveMap => "emissive_map", AoMap => "ao_map",
    SpecularMap => "specular_map", SpecularIntensityMap => "specular_intensity_map",
    ClearcoatMap => "clearcoat_map", ClearcoatRoughnessMap => "clearcoat_roughness_map",
    ClearcoatNormalMap => "clearcoat_normal_map", SheenColorMap => "sheen_color_map",
    SheenRoughnessMap => "sheen_roughness_map", IridescenceMap => "iridescence_map",
    IridescenceThicknessMap => "iridescence_thickness_map", AnisotropyMap => "anisotropy_map",
    TransmissionMap => "transmission_map", ThicknessMap => "thickness_map",
}

impl MaterialTextureSlot {
    const fn is_color(self) -> bool {
        matches!(
            self,
            Self::Map | Self::EmissiveMap | Self::SpecularMap | Self::SheenColorMap
        )
    }
}

pub(super) fn color_space(texture: &TextureDocument) -> Option<TextureColorSpace> {
    use myth::assets::native_image::NativeColorSpace;
    Some(match texture {
        TextureDocument::Image { color_space, .. } => *color_space,
        TextureDocument::Native { settings, .. } => match settings.color_space {
            NativeColorSpace::Srgb => TextureColorSpace::Srgb,
            NativeColorSpace::Linear => TextureColorSpace::Linear,
        },
        TextureDocument::Hdr { .. } => TextureColorSpace::Linear,
        TextureDocument::Gltf { slot, .. } => {
            let slot: MaterialTextureSlot =
                serde_json::from_value(serde_json::Value::String(slot.clone())).ok()?;
            if slot.is_color() {
                TextureColorSpace::Srgb
            } else {
                TextureColorSpace::Linear
            }
        }
        TextureDocument::Checkerboard { .. } => TextureColorSpace::Srgb,
        TextureDocument::Lut { .. } => return None,
    })
}

pub(super) fn validate_texture(
    document: &SceneDocument,
    id: &str,
    slot: MaterialTextureSlot,
) -> Result<()> {
    let Some(AssetDocument::Texture(texture)) = document.assets.get(id) else {
        return Err(invalid(
            "texture_id must identify an existing scene texture",
        ));
    };
    if texture.view_dimension() != wgpu::TextureViewDimension::D2 {
        return Err(invalid("material slots require a 2D texture"));
    }
    // Color inputs may encode sRGB or linear light, including HDR/native images.
    // Non-color channels must avoid sRGB decoding.
    if !slot.is_color()
        && let Some(actual) = color_space(texture)
        && actual != TextureColorSpace::Linear
    {
        return Err(invalid(format!(
            "{} requires Linear data; texture '{id}' uses {actual:?}. Import a library texture with the matching color-space setting; do not reinterpret a shared texture in place.",
            slot.name()
        )));
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::float_cmp)] // Binding must preserve authored UV values exactly.
mod tests {
    use super::*;
    use crate::{
        authoring::{EditRequest, prepare_builtin},
        scene::session::EditorSession,
    };
    use myth_scene_io::{MaterialDocument, TextureSlotDocument};
    use serde_json::json;

    fn session() -> EditorSession {
        let mut document = SceneDocument::new();
        let mut material = MaterialDocument::physical([1.0; 4], 0.4, 0.0);
        let MaterialDocument::Physical(value) = &mut material else {
            unreachable!()
        };
        value.data.textures.insert(
            "normal_map".into(),
            TextureSlotDocument {
                offset: [0.2, 0.3],
                ..Default::default()
            },
        );
        document
            .assets
            .insert("material".into(), AssetDocument::Material(material));
        for (id, color_space) in [
            ("color", TextureColorSpace::Srgb),
            ("data", TextureColorSpace::Linear),
        ] {
            document.assets.insert(
                id.into(),
                AssetDocument::Texture(TextureDocument::Image {
                    uri: format!("{id}.png"),
                    color_space,
                    mipmaps: true,
                }),
            );
        }
        EditorSession::from_document(document, std::env::temp_dir(), None).unwrap()
    }

    fn request(session: &EditorSession, slot: &str, texture: Option<&str>) -> EditRequest {
        serde_json::from_value(json!({"base_revision":session.revision(),"label":"Bind texture","operations":[{
            "op":"assign_texture","material":{"type":"id","id":"material"},"slot":slot,"texture_id":texture
        }]})).unwrap()
    }

    #[test]
    fn texture_binding_preserves_uv_and_commits_as_one_undo() {
        let mut session = session();
        let before = session.document.clone();
        let edit =
            prepare_builtin(&session, request(&session, "normal_map", Some("data"))).unwrap();
        assert_eq!(session.document, before);
        let AssetDocument::Material(MaterialDocument::Physical(material)) =
            &edit.document.assets["material"]
        else {
            panic!()
        };
        assert_eq!(material.data.textures["normal_map"].offset, [0.2, 0.3]);
        assert_eq!(
            material.data.textures["normal_map"].asset.as_deref(),
            Some("data")
        );
        session.apply_document(&edit.label, edit.document).unwrap();
        let cleared = prepare_builtin(&session, request(&session, "normal_map", None)).unwrap();
        let AssetDocument::Material(MaterialDocument::Physical(material)) =
            &cleared.document.assets["material"]
        else {
            panic!()
        };
        assert_eq!(material.data.textures["normal_map"].offset, [0.2, 0.3]);
        assert_eq!(material.data.textures["normal_map"].asset, None);
        assert!(session.undo());
        assert_eq!(session.document, before);
    }

    #[test]
    fn texture_binding_rejects_wrong_encoding_slot_and_missing_asset_atomically() {
        let mut session = session();
        session.document.assets.insert(
            "lut".into(),
            AssetDocument::Texture(TextureDocument::Lut {
                uri: "grade.cube".into(),
            }),
        );
        for (slot, texture) in [
            ("normal_map", "color"),
            ("roughness_map", "color"),
            ("map", "missing"),
            ("map", "lut"),
        ] {
            assert!(prepare_builtin(&session, request(&session, slot, Some(texture))).is_err());
        }
        let mut request = serde_json::to_value(request(&session, "map", None)).unwrap();
        request["operations"][0]["slot"] = json!("arbitrary_slot");
        assert!(serde_json::from_value::<EditRequest>(request).is_err());
        assert!(prepare_builtin(&session, self::request(&session, "map", Some("color"))).is_ok());
        assert!(prepare_builtin(&session, self::request(&session, "map", Some("data"))).is_ok());
    }
}
