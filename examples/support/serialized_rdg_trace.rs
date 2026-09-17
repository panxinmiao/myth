//! Focused, opt-in RDG GPU trace support for native examples.
//!
//! Every sampled frame is drained before the next one is submitted. This is
//! intentionally slower than normal rendering: it trades throughput for a
//! complete, contiguous timestamp series suitable for milestone gates.

use std::time::Duration;

use myth::prelude::*;

const GPU_DRAIN_TIMEOUT: Duration = Duration::from_mins(1);

#[derive(Debug, Clone)]
pub(crate) struct SerializedGpuSample {
    pub(crate) renderer_frame: u64,
    pub(crate) total_ns: u64,
    /// Encoder-recorded staging copies only; excludes queue-owned uploads.
    pub(crate) upload_prefix_ns: u64,
    pub(crate) pass_ns: Vec<u64>,
    pub(crate) pass_present: Vec<bool>,
}

#[derive(Debug)]
pub(crate) struct SerializedGpuTrace {
    pub(crate) samples: Vec<SerializedGpuSample>,
    pub(crate) dropped: u64,
    pub(crate) errors: u64,
}

fn drain_gpu(engine: &Engine) -> myth::Result<()> {
    let context = engine.renderer.wgpu_ctx().ok_or_else(|| {
        myth::errors::Error::General("RDG trace renderer is not initialized".into())
    })?;
    let encoder = context
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("serialized-rdg-trace-drain-fence"),
        });
    let fence = context.queue.submit(std::iter::once(encoder.finish()));
    let (completed_tx, completed_rx) = std::sync::mpsc::sync_channel(1);
    context.queue.on_submitted_work_done(move || {
        let _ = completed_tx.send(());
    });
    context
        .device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(fence),
            timeout: Some(GPU_DRAIN_TIMEOUT),
        })
        .map_err(|error| {
            myth::errors::Error::General(format!("RDG trace GPU drain failed: {error}"))
        })?;
    completed_rx
        .recv_timeout(GPU_DRAIN_TIMEOUT)
        .map_err(|error| {
            myth::errors::Error::General(format!(
                "RDG trace GPU completion callback did not arrive: {error}"
            ))
        })?;
    Ok(())
}

fn record_completed_sample(
    engine: &Engine,
    pass_names: &[&'static str],
    baseline_frame: Option<u64>,
    submitted_frames: &[u64],
    samples: &mut Vec<SerializedGpuSample>,
) -> myth::Result<()> {
    let Some(timings) = engine.renderer.latest_rdg_gpu_timings() else {
        return Ok(());
    };
    if baseline_frame.is_some_and(|baseline| timings.renderer_frame() <= baseline)
        || samples
            .last()
            .is_some_and(|sample| sample.renderer_frame == timings.renderer_frame())
    {
        return Ok(());
    }
    let expected_frame = submitted_frames
        .get(samples.len())
        .copied()
        .ok_or_else(|| {
            myth::errors::Error::General(format!(
                "RDG trace published unexpected renderer frame {}",
                timings.renderer_frame()
            ))
        })?;
    if timings.renderer_frame() != expected_frame {
        return Err(myth::errors::Error::General(format!(
            "RDG trace folded across phases: expected renderer frame {expected_frame}, received {}",
            timings.renderer_frame()
        )));
    }

    let mut pass_ns = Vec::with_capacity(pass_names.len());
    let mut pass_present = Vec::with_capacity(pass_names.len());
    for &name in pass_names {
        let matching = timings
            .passes()
            .iter()
            .filter(|pass| pass.name() == name)
            .collect::<Vec<_>>();
        pass_present.push(!matching.is_empty());
        pass_ns.push(
            matching
                .into_iter()
                .map(|pass| pass.duration_ns() as u64)
                .sum(),
        );
    }
    samples.push(SerializedGpuSample {
        renderer_frame: timings.renderer_frame(),
        total_ns: timings.gpu_total_ns() as u64,
        upload_prefix_ns: timings.upload_prefix_ns() as u64,
        pass_ns,
        pass_present,
    });
    Ok(())
}

pub(crate) fn run_serialized_gpu_trace(
    engine: &mut Engine,
    pass_names: &[&'static str],
    frames: usize,
    mut render_frame: impl FnMut(&mut Engine) -> myth::Result<()>,
) -> myth::Result<SerializedGpuTrace> {
    if frames == 0 {
        return Err(myth::errors::Error::General(
            "RDG trace requires at least one frame".into(),
        ));
    }
    if !engine.renderer.rdg_gpu_timings_supported() {
        return Err(myth::errors::Error::General(
            "RDG trace requires GPU timestamp support on the selected adapter".into(),
        ));
    }

    let _ = engine.renderer.set_rdg_gpu_timing_sample_interval(0);
    let baseline = engine.renderer.latest_rdg_gpu_timings();
    let (baseline_frame, dropped_baseline, errors_baseline) =
        baseline.map_or((None, 0, 0), |timings| {
            (
                Some(timings.renderer_frame()),
                timings.dropped_samples(),
                timings.map_errors(),
            )
        });
    let _ = engine.renderer.set_rdg_gpu_timing_sample_interval(1);

    let mut submitted_frames = Vec::with_capacity(frames);
    let mut samples = Vec::with_capacity(frames);
    for _ in 0..frames {
        render_frame(engine)?;
        let submitted = engine
            .renderer
            .latest_rdg_diagnostics()
            .and_then(|diagnostics| diagnostics.renderer_frame())
            .ok_or_else(|| {
                myth::errors::Error::General(
                    "RDG trace frame did not publish renderer diagnostics".into(),
                )
            })?;
        if let Some(previous) = submitted_frames.last()
            && submitted != previous + 1
        {
            return Err(myth::errors::Error::General(format!(
                "RDG trace submissions were discontinuous: {previous} then {submitted}"
            )));
        }
        submitted_frames.push(submitted);
        drain_gpu(engine)?;
        engine.poll_device();
        record_completed_sample(
            engine,
            pass_names,
            baseline_frame,
            &submitted_frames,
            &mut samples,
        )?;
    }

    // Stop allocating samples before the one flush frame used to publish the
    // final asynchronous map completion.
    let _ = engine.renderer.set_rdg_gpu_timing_sample_interval(0);
    render_frame(engine)?;
    drain_gpu(engine)?;
    engine.poll_device();
    record_completed_sample(
        engine,
        pass_names,
        baseline_frame,
        &submitted_frames,
        &mut samples,
    )?;

    let final_timings = engine.renderer.latest_rdg_gpu_timings().ok_or_else(|| {
        myth::errors::Error::General("RDG trace completed without timestamp results".into())
    })?;
    let dropped = final_timings
        .dropped_samples()
        .saturating_sub(dropped_baseline);
    let errors = final_timings.map_errors().saturating_sub(errors_baseline);
    if samples.len() != frames || dropped != 0 || errors != 0 {
        return Err(myth::errors::Error::General(format!(
            "RDG trace incomplete: expected {frames} samples, received {}, dropped={dropped}, errors={errors}",
            samples.len()
        )));
    }
    if samples
        .windows(2)
        .any(|pair| pair[1].renderer_frame != pair[0].renderer_frame + 1)
    {
        return Err(myth::errors::Error::General(
            "RDG trace timing results were discontinuous".into(),
        ));
    }

    Ok(SerializedGpuTrace {
        samples,
        dropped,
        errors,
    })
}

pub(crate) fn percentile(sorted: &[u64], percentile: f64) -> u64 {
    let index = ((sorted.len().saturating_sub(1)) as f64 * percentile).round() as usize;
    sorted[index]
}
