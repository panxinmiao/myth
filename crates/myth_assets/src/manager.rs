use crate::AssetServer;
use myth_scene::Scene;
use slotmap::{SlotMap, new_key_type};

new_key_type! {
    pub struct SceneHandle;
}

struct ManagedScene {
    scene: Scene,
    assets: Option<AssetServer>,
}

/// Subsystem responsible for managing scene lifecycle
pub struct SceneManager {
    scenes: SlotMap<SceneHandle, ManagedScene>,
    active_scene: Option<SceneHandle>,
    #[allow(dead_code)]
    assets: AssetServer,
}

impl SceneManager {
    #[must_use]
    pub fn new(assets: AssetServer) -> Self {
        Self {
            scenes: SlotMap::with_key(),
            active_scene: None,
            assets,
        }
    }

    /// Creates a new scene and returns its handle
    pub fn create_scene(&mut self) -> SceneHandle {
        self.scenes.insert(ManagedScene {
            scene: Scene::new(),
            assets: None,
        })
    }

    /// Installs a scene with its own asset namespace without changing the active scene.
    /// The supplied server must own the asset handles referenced by the scene.
    pub fn insert_scene_with_assets(&mut self, scene: Scene, assets: AssetServer) -> SceneHandle {
        self.scenes.insert(ManagedScene {
            scene,
            assets: Some(assets),
        })
    }

    /// Removes a scene (with safety checks)
    pub fn remove_scene(&mut self, handle: SceneHandle) {
        if self.active_scene == Some(handle) {
            self.active_scene = None;
            log::warn!("Active scene was removed! Screen will be empty.");
        }
        self.scenes.remove(handle);
    }

    /// Sets the currently active scene
    pub fn set_active(&mut self, handle: SceneHandle) {
        if self.scenes.contains_key(handle) {
            self.active_scene = Some(handle);
        } else {
            log::error!("Attempted to set invalid SceneHandle as active.");
        }
    }

    /// Creates and sets a new active scene, returning its mutable reference
    pub fn create_active(&mut self) -> &mut Scene {
        let handle = self.create_scene();
        self.set_active(handle);
        self.get_scene_mut(handle).unwrap()
    }

    /// Gets the handle of the currently active scene
    #[must_use]
    pub fn active_handle(&self) -> Option<SceneHandle> {
        self.active_scene
    }

    /// Gets a reference to any scene
    #[must_use]
    pub fn get_scene(&self, handle: SceneHandle) -> Option<&Scene> {
        self.scenes.get(handle).map(|entry| &entry.scene)
    }

    /// Gets a mutable reference to any scene
    pub fn get_scene_mut(&mut self, handle: SceneHandle) -> Option<&mut Scene> {
        self.scenes.get_mut(handle).map(|entry| &mut entry.scene)
    }

    /// Gets the dedicated asset server for an installed scene, if it has one.
    #[must_use]
    pub fn scene_assets(&self, handle: SceneHandle) -> Option<&AssetServer> {
        self.scenes.get(handle)?.assets.as_ref()
    }

    /// Gets the mutable scene and its optional asset server override.
    pub fn get_scene_mut_with_assets(
        &mut self,
        handle: SceneHandle,
    ) -> Option<(&mut Scene, Option<&AssetServer>)> {
        let entry = self.scenes.get_mut(handle)?;
        Some((&mut entry.scene, entry.assets.as_ref()))
    }

    /// Gets the currently active scene
    #[must_use]
    pub fn active_scene(&self) -> Option<&Scene> {
        self.get_scene(self.active_scene?)
    }

    /// Gets the currently active scene (mutable reference)
    pub fn active_scene_mut(&mut self) -> Option<&mut Scene> {
        self.get_scene_mut(self.active_scene?)
    }

    /// Gets the active scene and its optional asset server override.
    #[must_use]
    pub fn active_scene_with_assets(&self) -> Option<(&Scene, Option<&AssetServer>)> {
        let entry = self.scenes.get(self.active_scene?)?;
        Some((&entry.scene, entry.assets.as_ref()))
    }

    /// Gets the mutable active scene and its optional asset server override.
    pub fn active_scene_mut_with_assets(&mut self) -> Option<(&mut Scene, Option<&AssetServer>)> {
        self.get_scene_mut_with_assets(self.active_scene?)
    }
}

impl Default for SceneManager {
    fn default() -> Self {
        Self::new(AssetServer::default())
    }
}
