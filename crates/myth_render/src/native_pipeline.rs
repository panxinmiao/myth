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

use std::panic::{self, AssertUnwindSafe};
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError, TrySendError};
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
        join_worker(self.thread.take(), "world update worker")
    }
}

impl<W, I> Drop for WorldWorker<W, I> {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

/// A dedicated owner thread for a renderer and its view state.
///
/// At most one packet waits while another is being rendered. Packets run in
/// order. The owner state is created and destroyed on the worker and need not
/// be `Send`. Keep scene publication on the caller and send owned render data.
pub struct NativeRenderWorker<P, R> {
    requests: Option<SyncSender<RenderRequest<P, R>>>,
    thread: Option<JoinHandle<()>>,
}

struct RenderRequest<P, R> {
    packet: P,
    reply: SyncSender<Result<R>>,
}

/// The result of consuming one packet. It carries whatever receipt the render
/// callback returns. GPU completion or presentation requires a separate witness.
#[must_use]
pub struct NativeRenderReceipt<R>(Receiver<Result<R>>);

impl<R> NativeRenderReceipt<R> {
    /// Consume the renderer's result if available without waiting.
    ///
    /// `Empty` means the packet has not replied yet. `Disconnected` means the
    /// reply was lost or already consumed. Stop polling after consuming a result.
    /// The inner result is the outcome reported by the render callback.
    pub fn try_recv(&self) -> std::result::Result<Result<R>, TryRecvError> {
        self.0.try_recv()
    }

    /// Wait for the render callback result. Dropping a receipt leaves the
    /// accepted packet in the queue and never blocks the render thread.
    pub fn wait(self) -> Result<R> {
        self.0
            .recv()
            .map_err(|_| Error::General("render worker stopped before replying".into()))?
    }
}

impl<P: Send + 'static, R: Send + 'static> NativeRenderWorker<P, R> {
    /// Start the render worker and wait until its owner state is initialized.
    pub fn spawn<C>(
        initialize: impl FnOnce() -> Result<C> + Send + 'static,
        render: impl FnMut(&mut C, P) -> Result<R> + Send + 'static,
    ) -> Result<Self> {
        Self::spawn_notifying(initialize, render, || {})
    }

    /// Start a renderer and wake the caller after publishing each reply.
    ///
    /// The wake callback runs on the worker. It should return promptly, for
    /// example by posting a user event via winit's event-loop proxy. Poll
    /// outstanding receipts from that event. If rendering unwinds, the
    /// worker closes all outstanding reply channels before the final wake.
    pub fn spawn_notifying<C>(
        initialize: impl FnOnce() -> Result<C> + Send + 'static,
        mut render: impl FnMut(&mut C, P) -> Result<R> + Send + 'static,
        wake: impl Fn() + Send + 'static,
    ) -> Result<Self> {
        let (requests, pending) = mpsc::sync_channel::<RenderRequest<P, R>>(1);
        let (ready, initialized) = mpsc::sync_channel(1);
        let thread = thread::Builder::new()
            .name("myth-render".into())
            .spawn(move || {
                let mut owner = match initialize() {
                    Ok(owner) => owner,
                    Err(error) => {
                        let _ = ready.send(Err(error));
                        return;
                    }
                };
                if ready.send(Ok(())).is_err() {
                    return;
                }
                drop(ready);
                while let Ok(RenderRequest { packet, reply }) = pending.recv() {
                    let result = match panic::catch_unwind(AssertUnwindSafe(|| {
                        render(&mut owner, packet)
                    })) {
                        Ok(result) => result,
                        Err(payload) => {
                            drop(reply);
                            drop(pending);
                            wake();
                            panic::resume_unwind(payload);
                        }
                    };
                    let _ = reply.send(result);
                    drop(reply);
                    wake();
                }
            })
            .map_err(|error| Error::General(format!("could not start render worker: {error}")))?;
        let mut worker = Self {
            requests: Some(requests),
            thread: Some(thread),
        };
        match initialized.recv() {
            Ok(Ok(())) => Ok(worker),
            Ok(Err(error)) => {
                worker.stop()?;
                Err(error)
            }
            Err(_) => {
                worker.stop()?;
                Err(Error::General(
                    "render worker stopped before initialization".into(),
                ))
            }
        }
    }

    /// Submit in FIFO order, waiting for the one queue slot if necessary.
    pub fn submit(&self, packet: P) -> Result<NativeRenderReceipt<R>> {
        let (reply, result) = mpsc::sync_channel(1);
        self.requests
            .as_ref()
            .expect("running render worker")
            .send(RenderRequest { packet, reply })
            .map_err(|_| Error::General("render worker stopped before accepting packet".into()))?;
        Ok(NativeRenderReceipt(result))
    }

    /// Try to enqueue immediately, returning the packet if full or disconnected.
    pub fn try_submit(
        &self,
        packet: P,
    ) -> std::result::Result<NativeRenderReceipt<R>, TrySendError<P>> {
        let (reply, result) = mpsc::sync_channel(1);
        self.requests
            .as_ref()
            .expect("running render worker")
            .try_send(RenderRequest { packet, reply })
            .map_err(|error| match error {
                TrySendError::Full(request) => TrySendError::Full(request.packet),
                TrySendError::Disconnected(request) => TrySendError::Disconnected(request.packet),
            })?;
        Ok(NativeRenderReceipt(result))
    }

    /// Drain accepted packets, join the worker and report any worker panic.
    pub fn finish(mut self) -> Result<()> {
        self.stop()
    }
}

impl<P, R> NativeRenderWorker<P, R> {
    fn stop(&mut self) -> Result<()> {
        self.requests.take();
        join_worker(self.thread.take(), "render worker")
    }
}

impl<P, R> Drop for NativeRenderWorker<P, R> {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

fn join_worker(thread: Option<JoinHandle<()>>, name: &str) -> Result<()> {
    if let Some(thread) = thread
        && let Err(panic) = thread.join()
    {
        let reason = panic
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| panic.downcast_ref::<&str>().copied())
            .unwrap_or("unknown panic payload");
        return Err(Error::General(format!("{name} panicked: {reason}")));
    }
    Ok(())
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

    #[test]
    fn render_worker_owns_state_and_runs_one_waiting_packet_in_order() {
        use std::{cell::Cell, rc::Rc};

        let (entered, rendering) = mpsc::channel();
        let (release, ready) = mpsc::channel();
        let worker = NativeRenderWorker::spawn(
            || Ok(Rc::new(Cell::new(0))),
            move |count, packet| {
                if packet == 1 {
                    entered.send(thread::current().id()).unwrap();
                    ready.recv_timeout(Duration::from_secs(5)).unwrap();
                }
                count.set(count.get() + 1);
                Ok((count.get(), packet))
            },
        )
        .unwrap();
        let first = worker.submit(1).unwrap();
        assert_ne!(
            rendering.recv_timeout(Duration::from_secs(5)).unwrap(),
            thread::current().id()
        );
        let queued = worker.try_submit(2).unwrap();
        assert!(matches!(worker.try_submit(3), Err(TrySendError::Full(3))));
        release.send(()).unwrap();
        assert_eq!(first.wait().unwrap(), (1, 1));
        assert_eq!(queued.wait().unwrap(), (2, 2));
        let final_receipt = worker.submit(3).unwrap();
        worker.finish().unwrap();
        assert_eq!(final_receipt.wait().unwrap(), (3, 3));
    }

    #[test]
    fn render_worker_wakes_after_each_ordered_reply() {
        let (wake, events) = mpsc::channel();
        let (entered, entries) = mpsc::channel();
        let (release, gates) = mpsc::channel();
        let worker = NativeRenderWorker::spawn_notifying(
            || Ok(()),
            move |_, packet| {
                entered.send(packet).unwrap();
                gates.recv_timeout(Duration::from_secs(5)).unwrap();
                if packet == 1 {
                    Ok(packet)
                } else {
                    Err(Error::General("second render failed".into()))
                }
            },
            move || {
                let _ = wake.send(());
            },
        )
        .unwrap();

        let first = worker.try_submit(1).unwrap();
        assert_eq!(entries.recv_timeout(Duration::from_secs(5)).unwrap(), 1);
        let second = worker.try_submit(2).unwrap();
        assert!(matches!(first.try_recv(), Err(TryRecvError::Empty)));
        assert!(matches!(second.try_recv(), Err(TryRecvError::Empty)));

        release.send(()).unwrap();
        events.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(first.try_recv().unwrap().unwrap(), 1);
        assert_eq!(entries.recv_timeout(Duration::from_secs(5)).unwrap(), 2);
        assert!(matches!(second.try_recv(), Err(TryRecvError::Empty)));

        release.send(()).unwrap();
        events.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(
            matches!(second.try_recv(), Ok(Err(err)) if err.to_string().contains("second render failed"))
        );
        worker.finish().unwrap();
    }

    #[test]
    fn render_worker_wakes_after_unwind_disconnects_active_and_queued_replies() {
        let (wake, events) = mpsc::channel();
        let (entered, rendering) = mpsc::channel();
        let (release, ready) = mpsc::channel();
        let worker = NativeRenderWorker::spawn_notifying(
            || Ok(()),
            move |_, _: u32| -> Result<()> {
                entered.send(()).unwrap();
                ready.recv_timeout(Duration::from_secs(5)).unwrap();
                panic!("render callback panicked");
            },
            move || {
                let _ = wake.send(());
            },
        )
        .unwrap();

        let active = worker.try_submit(1).unwrap();
        rendering.recv_timeout(Duration::from_secs(5)).unwrap();
        let queued = worker.try_submit(2).unwrap();
        release.send(()).unwrap();

        events.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(matches!(active.try_recv(), Err(TryRecvError::Disconnected)));
        assert!(matches!(queued.try_recv(), Err(TryRecvError::Disconnected)));
        assert!(
            matches!(worker.finish(), Err(err) if err.to_string().contains("render callback panicked"))
        );
    }

    #[test]
    fn render_worker_reports_init_errors_and_drains_abandoned_receipts() {
        let failed = NativeRenderWorker::spawn(
            || Err::<(), _>(Error::General("failed renderer setup".into())),
            |_, (): ()| Ok(()),
        );
        assert!(matches!(failed, Err(err) if err.to_string().contains("failed renderer setup")));

        let (rendered, packets) = mpsc::channel();
        let worker = NativeRenderWorker::spawn(
            || Ok(()),
            move |_, packet| {
                rendered.send(packet).unwrap();
                Ok(())
            },
        )
        .unwrap();
        drop(worker.submit(1).unwrap());
        drop(worker.submit(2).unwrap());
        worker.finish().unwrap();
        assert_eq!(packets.into_iter().collect::<Vec<_>>(), [1, 2]);
    }
}
