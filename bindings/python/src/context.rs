//! Ownership and borrowing for Python engine and scene handles.

use std::cell::{Cell, Ref, RefCell, RefMut};
use std::ptr::NonNull;
use std::rc::{Rc, Weak};
use std::sync::atomic::{AtomicU64, Ordering};

use myth_engine::assets::{SceneHandle, SceneManager};
use myth_engine::{Engine, Scene};
use pyo3::exceptions::{PyReferenceError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;

thread_local! {
    static ENGINES: RefCell<Vec<(EngineId, EngineEntry)>> = const { RefCell::new(Vec::new()) };
    static CURRENT: Cell<Option<EngineId>> = const { Cell::new(None) };
}

#[derive(Clone)]
enum EngineEntry {
    Renderer(Weak<RefCell<Engine>>),
    App(Rc<RefCell<NonNull<Engine>>>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EngineId(u64);

impl EngineId {
    pub(crate) fn new() -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        Self(NEXT_ID.fetch_add(1, Ordering::Relaxed))
    }

    pub(crate) fn with_engine<R>(self, f: impl FnOnce(&mut Engine) -> R) -> PyResult<R> {
        let entry = ENGINES.with(|engines| {
            engines
                .borrow()
                .iter()
                .find(|(id, _)| *id == self)
                .map(|(_, entry)| entry.clone())
        });
        match entry {
            Some(EngineEntry::Renderer(engine)) => {
                let engine = engine.upgrade().ok_or_else(engine_unavailable)?;
                let mut engine = engine.try_borrow_mut().map_err(|_| engine_busy())?;
                Ok(f(&mut engine))
            }
            Some(EngineEntry::App(engine)) => {
                let mut ptr = engine.try_borrow_mut().map_err(|_| engine_busy())?;
                // SAFETY: with_app_engine keeps the exclusive Engine borrow alive for
                // the whole registration. The RefCell prevents reentrant access.
                Ok(f(unsafe { ptr.as_mut() }))
            }
            None => Err(engine_unavailable()),
        }
    }

    pub(crate) fn make_current(self) -> CurrentEngineGuard {
        CurrentEngineGuard(CURRENT.with(|current| current.replace(Some(self))))
    }

    pub(crate) fn require_owner(self, expected: Self, kind: &str) -> PyResult<()> {
        if self != expected {
            return Err(PyValueError::new_err(format!(
                "{kind} belongs to a different engine"
            )));
        }
        Ok(())
    }
}

pub(crate) fn current_engine_id() -> PyResult<EngineId> {
    CURRENT
        .with(Cell::get)
        .or_else(|| ENGINES.with(|engines| engines.borrow().last().map(|(id, _)| *id)))
        .ok_or_else(engine_unavailable)
}

pub(crate) struct CurrentEngineGuard(Option<EngineId>);

impl Drop for CurrentEngineGuard {
    fn drop(&mut self) {
        CURRENT.with(|current| current.set(self.0));
    }
}

struct Registration(EngineId);

impl Registration {
    fn new(id: EngineId, entry: EngineEntry) -> Self {
        ENGINES.with(|engines| engines.borrow_mut().push((id, entry)));
        Self(id)
    }
}

impl Drop for Registration {
    fn drop(&mut self) {
        let _ = ENGINES.try_with(|engines| engines.borrow_mut().retain(|(id, _)| *id != self.0));
    }
}

pub(crate) fn with_app_engine<R>(id: EngineId, engine: &mut Engine, f: impl FnOnce() -> R) -> R {
    let ptr = NonNull::from(&mut *engine);
    let _registration = Registration::new(id, EngineEntry::App(Rc::new(RefCell::new(ptr))));
    let _current = id.make_current();
    f()
}

pub(crate) struct RendererEngine {
    registration: Registration,
    engine: Rc<RefCell<Engine>>,
}

impl RendererEngine {
    pub(crate) fn new(engine: Engine) -> Self {
        let engine = Rc::new(RefCell::new(engine));
        let registration = Registration::new(
            EngineId::new(),
            EngineEntry::Renderer(Rc::downgrade(&engine)),
        );
        Self {
            registration,
            engine,
        }
    }

    pub(crate) fn id(&self) -> EngineId {
        self.registration.0
    }

    pub(crate) fn borrow(&self) -> PyResult<Ref<'_, Engine>> {
        self.engine.try_borrow().map_err(|_| engine_busy())
    }

    pub(crate) fn borrow_mut(&self) -> PyResult<RefMut<'_, Engine>> {
        self.engine.try_borrow_mut().map_err(|_| engine_busy())
    }
}

#[derive(Clone, Copy)]
pub(crate) struct AssetRef<H> {
    pub(crate) engine: EngineId,
    pub(crate) handle: H,
}

impl<H: Copy> AssetRef<H> {
    pub(crate) fn handle_for(self, engine: EngineId, kind: &str) -> PyResult<H> {
        self.engine.require_owner(engine, kind)?;
        Ok(self.handle)
    }

    pub(crate) fn with_engine<R>(self, f: impl FnOnce(&mut Engine, H) -> R) -> PyResult<R> {
        self.engine.with_engine(|engine| f(engine, self.handle))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SceneRef {
    pub(crate) engine: EngineId,
    pub(crate) handle: SceneHandle,
}

impl SceneRef {
    pub(crate) fn create(id: EngineId, engine: &mut Engine) -> Self {
        let handle = engine.scene_manager.create_scene();
        engine.scene_manager.set_active(handle);
        Self { engine: id, handle }
    }

    pub(crate) fn active(id: EngineId, engine: &Engine) -> Option<Self> {
        engine
            .scene_manager
            .active_handle()
            .map(|handle| Self { engine: id, handle })
    }

    pub(crate) fn get_mut(self, manager: &mut SceneManager) -> PyResult<&mut Scene> {
        manager
            .get_scene_mut(self.handle)
            .ok_or_else(scene_unavailable)
    }

    pub(crate) fn with_scene<R>(self, f: impl FnOnce(&mut Scene) -> R) -> PyResult<R> {
        self.engine
            .with_engine(|engine| self.get_mut(&mut engine.scene_manager).map(f))?
    }

    pub(crate) fn set_active_for(self, engine: EngineId) -> PyResult<()> {
        self.with_manager_for(engine, SceneManager::set_active)
    }

    pub(crate) fn remove_from(self, engine: EngineId) -> PyResult<()> {
        self.with_manager_for(engine, SceneManager::remove_scene)
    }

    fn with_manager_for(
        self,
        engine: EngineId,
        f: impl FnOnce(&mut SceneManager, SceneHandle),
    ) -> PyResult<()> {
        self.engine.require_owner(engine, "Scene")?;
        engine.with_engine(|engine| {
            let manager = &mut engine.scene_manager;
            if manager.get_scene(self.handle).is_none() {
                return Err(scene_unavailable());
            }
            f(manager, self.handle);
            Ok(())
        })?
    }
}

fn scene_unavailable() -> PyErr {
    PyReferenceError::new_err("Scene is no longer available")
}

fn engine_unavailable() -> PyErr {
    PyRuntimeError::new_err(
        "Engine is no longer available on this thread. Use it in its App callback or while its Renderer is initialized.",
    )
}

fn engine_busy() -> PyErr {
    PyRuntimeError::new_err("Engine is already borrowed")
}
