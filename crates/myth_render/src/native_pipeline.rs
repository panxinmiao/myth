//! Native execution of the next world update alongside the current frame's
//! extracted views. The renderer and presentation surface stay on their owner
//! thread. The worker receives exclusive ownership of the application's world.
//!
//! Publish once, extract all cameras, then release the world for the next update.
//!
//! ```no_run
//! use myth_render::{NativeFrameMode, NativeFramePipeline, Renderer, ViewInstance};
//! use myth_render::renderer::FrameTime;
//! use myth_resources::Input;
//! # use myth_assets::AssetServer;
//! # use myth_scene::{CameraSample, Scene};
//! # fn draw(renderer: &mut Renderer, scene: Scene, assets: &AssetServer,
//! #         cameras: &[CameraSample; 2]) -> myth_core::Result<Scene> {
//! let dt = 1.0 / 60.0;
//! let mut pipeline = NativeFramePipeline::new(NativeFrameMode::Pipelined, scene,
//!     move |scene, input: Input| scene.update(&input, dt))?;
//! let mut views = [ViewInstance::new(), ViewInstance::new()];
//! for tick in 0..3 {
//!     let time = FrameTime { time: tick as f32 * dt, delta_time: dt, frame_count: tick };
//!     let extracted = {
//!         let frame = pipeline.world_mut()?.publish_frame();
//!         renderer.extract_views(&frame, views.iter_mut().zip(cameras), assets, time)?
//!     };
//!     if tick < 2 {
//!         pipeline.render_views_and_update(extracted, Input::new())?;
//!     } else {
//!         extracted.render();
//!     }
//! }
//! pipeline.finish()
//! # }
//! ```

use std::sync::mpsc::{self, Receiver, SyncSender};
use std::thread::{self, JoinHandle};

use myth_core::{Error, Result};

use crate::{ExtractedView, ExtractedViews};

/// Selects how the next world update is executed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NativeFrameMode {
    /// Render the current frame, then update the world on the calling thread.
    #[default]
    Synchronous,
    /// Hand the world to one persistent worker before rendering.
    Pipelined,
}

type Update<W, I> = Box<dyn FnMut(&mut W, I) + Send>;

enum Executor<W, I> {
    Synchronous(Update<W, I>),
    Pipelined(WorldWorker<W, I>),
}

/// An explicitly driven, one-frame-ahead world update pipeline.
///
/// Use [`Self::world_mut`] to publish the scene and
/// [`Renderer::extract_views`](crate::Renderer::extract_views) to extract its views.
/// Release the publication and call [`Self::render_views_and_update`] with the
/// next tick's input. A single update can overlap rendering every extracted
/// view. The renderer and submission histories stay on the caller's thread.
/// The next access to the world waits for that update to finish. To render
/// the final frame without scheduling another update, call [`ExtractedViews::render`].
pub struct NativeFramePipeline<W, I> {
    world: Option<Box<W>>,
    executor: Executor<W, I>,
}

impl<W: Send + 'static, I: Send + 'static> NativeFramePipeline<W, I> {
    /// Takes ownership of the initial world. Only pipelined mode starts a worker.
    pub fn new(
        mode: NativeFrameMode,
        world: W,
        update: impl FnMut(&mut W, I) + Send + 'static,
    ) -> Result<Self> {
        let executor = match mode {
            NativeFrameMode::Synchronous => Executor::Synchronous(Box::new(update)),
            NativeFrameMode::Pipelined => Executor::Pipelined(WorldWorker::new(update)?),
        };
        Ok(Self {
            world: Some(Box::new(world)),
            executor,
        })
    }

    /// Waits for any outstanding update and returns the same world to the caller.
    pub fn world_mut(&mut self) -> Result<&mut W> {
        self.complete_update()?;
        Ok(self.world.as_deref_mut().expect("completed world update"))
    }

    /// Renders the extracted view and runs exactly one update with `input`.
    pub fn render_and_update(&mut self, view: ExtractedView<'_>, input: I) -> Result<()> {
        self.render_and_update_with(view, input, ExtractedView::render)
    }

    /// Like [`Self::render_and_update`], with a caller-thread render callback
    /// for operations accompanying submission, such as a readback fence.
    /// Dropping the view in this callback abandons its rendering attempt.
    pub fn render_and_update_with<'r, R>(
        &mut self,
        view: ExtractedView<'r>,
        input: I,
        render: impl FnOnce(ExtractedView<'r>) -> R,
    ) -> Result<R> {
        self.run(input, || render(view))
    }

    /// Renders every pending view in extraction order and runs one world update.
    pub fn render_views_and_update(
        &mut self,
        views: ExtractedViews<'_, '_>,
        input: I,
    ) -> Result<()> {
        self.render_views_and_update_with(views, input, ExtractedViews::render)
    }

    /// Schedules the same update while the caller drives the batch.
    /// Use [`ExtractedView::render_with_output`] and
    /// [`ExtractedViews::headless_output`] to consume individual headless
    /// outputs before the next view overwrites the target.
    pub fn render_views_and_update_with<'r, 'v, R>(
        &mut self,
        views: ExtractedViews<'r, 'v>,
        input: I,
        render: impl FnOnce(ExtractedViews<'r, 'v>) -> R,
    ) -> Result<R> {
        self.run(input, || render(views))
    }

    /// Completes the last update, joins the worker, and returns the world.
    /// Dropping a pipeline also joins the worker. Use this method when the
    /// caller needs the final world or needs to observe a worker panic.
    pub fn finish(mut self) -> Result<W> {
        self.complete_update()?;
        if let Executor::Pipelined(worker) = &mut self.executor {
            worker.stop()?;
        }
        Ok(*self.world.take().expect("completed world update"))
    }

    fn complete_update(&mut self) -> Result<()> {
        if self.world.is_none()
            && let Executor::Pipelined(worker) = &mut self.executor
        {
            self.world = Some(worker.receive()?);
        }
        Ok(())
    }

    fn run<R>(&mut self, input: I, render: impl FnOnce() -> R) -> Result<R> {
        self.complete_update()?;
        match &mut self.executor {
            Executor::Synchronous(update) => {
                let result = render();
                update(self.world.as_deref_mut().expect("local world"), input);
                Ok(result)
            }
            Executor::Pipelined(worker) => {
                worker.send(self.world.take().expect("completed world update"), input)?;
                Ok(render())
            }
        }
    }
}

struct WorldWorker<W, I> {
    requests: Option<SyncSender<(Box<W>, I)>>,
    completed: Receiver<Box<W>>,
    thread: Option<JoinHandle<()>>,
}

impl<W, I> WorldWorker<W, I> {
    fn new(mut update: impl FnMut(&mut W, I) + Send + 'static) -> Result<Self>
    where
        W: Send + 'static,
        I: Send + 'static,
    {
        let (requests, inputs) = mpsc::sync_channel::<(Box<W>, I)>(1);
        // A single world circulates. The return slot lets an in-flight update
        // finish even when the caller is shutting down without taking it back.
        let (worlds, completed) = mpsc::sync_channel(1);
        let thread = thread::Builder::new()
            .name("myth-world-update".into())
            .spawn(move || {
                while let Ok((mut world, input)) = inputs.recv() {
                    update(&mut world, input);
                    if worlds.send(world).is_err() {
                        break;
                    }
                }
            })
            .map_err(|error| {
                Error::General(format!("could not start world update worker: {error}"))
            })?;
        Ok(Self {
            requests: Some(requests),
            completed,
            thread: Some(thread),
        })
    }

    fn receive(&mut self) -> Result<Box<W>> {
        self.completed.recv().map_err(|_| self.disconnected())
    }

    fn send(&mut self, world: Box<W>, input: I) -> Result<()> {
        let sent = self
            .requests
            .as_ref()
            .is_some_and(|sender| sender.send((world, input)).is_ok());
        if sent {
            Ok(())
        } else {
            Err(self.disconnected())
        }
    }

    fn disconnected(&mut self) -> Error {
        self.stop()
            .err()
            .unwrap_or_else(|| Error::General("world update worker stopped".into()))
    }

    fn stop(&mut self) -> Result<()> {
        self.requests.take();
        if let Some(thread) = self.thread.take()
            && let Err(panic) = thread.join()
        {
            let reason = panic
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| panic.downcast_ref::<&str>().copied())
                .unwrap_or("unknown panic payload");
            return Err(Error::General(format!(
                "world update worker panicked: {reason}"
            )));
        }
        Ok(())
    }
}

impl<W, I> Drop for WorldWorker<W, I> {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn pipelined_render_overlaps_one_update_and_returns_the_same_world() {
        let (entered, updating) = mpsc::channel();
        let (release, wait_render) = mpsc::channel();
        let initial = Box::new(vec![0]);
        let address = std::ptr::from_ref(initial.as_ref());
        let mut pipeline =
            NativeFramePipeline::new(NativeFrameMode::Pipelined, initial, move |world, tick| {
                if tick == 1 {
                    entered.send(thread::current().id()).unwrap();
                    wait_render.recv_timeout(Duration::from_secs(5)).unwrap();
                }
                world.push(tick);
            })
            .unwrap();
        pipeline
            .run(1, || {
                assert_ne!(
                    updating.recv_timeout(Duration::from_secs(5)).unwrap(),
                    thread::current().id()
                );
                release.send(()).unwrap();
            })
            .unwrap();
        pipeline.run(2, || ()).unwrap();
        let world = pipeline.finish().unwrap();
        assert_eq!(world.as_slice(), [0, 1, 2]);
        assert_eq!(std::ptr::from_ref(world.as_ref()), address);
    }

    #[test]
    fn update_failure_reaches_world_access_and_idle_worker_joins() {
        let mut failed = NativeFramePipeline::new(NativeFrameMode::Pipelined, (), |_, ()| {
            panic!("failed tick");
        })
        .unwrap();
        failed.run((), || ()).unwrap();
        assert!(
            failed
                .world_mut()
                .unwrap_err()
                .to_string()
                .contains("failed tick")
        );
        let (owned, receiver) = mpsc::channel::<()>();
        let idle = NativeFramePipeline::new(NativeFrameMode::Pipelined, (), move |_, ()| {
            owned.send(()).unwrap();
        })
        .unwrap();
        drop(idle);
        assert_eq!(receiver.try_recv(), Err(mpsc::TryRecvError::Disconnected));
    }
}
