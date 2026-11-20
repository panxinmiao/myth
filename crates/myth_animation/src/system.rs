use crate::mixer::AnimationMixer;
use crate::target::AnimationTarget;
use slotmap::SlotMap;

/// Animation system.
///
/// Drives updates for all `AnimationMixer` components.
pub struct AnimationSystem;

impl AnimationSystem {
    /// Sample mixers on the current Rayon pool when there is enough independent
    /// pose work. Small batches use serial updates. Pose writes always run on
    /// the caller's thread in the original iterator order, including when
    /// several rigs target the same transform or morph weights.
    #[cfg(all(feature = "parallel_animation", not(target_arch = "wasm32")))]
    pub fn update_parallel<'a>(
        mixers: impl ExactSizeIterator<Item = &'a mut AnimationMixer>,
        target: &mut dyn AnimationTarget,
        dt: f32,
        excluded: &crate::AnimationMask,
    ) {
        use rayon::prelude::*;

        // A track count is a cheap estimate of sampling work. Mixer count alone
        // includes parked poses and does not distinguish a rig from a prop.
        const MIN_PARALLEL_TRACKS: usize = 4_096;
        let mut tracks = 0;
        let mut sampling_mixers = 0;
        let mut jobs: smallvec::SmallVec<[_; 32]> = mixers
            .map(|mixer| {
                if tracks < MIN_PARALLEL_TRACKS || sampling_mixers < 2 {
                    let count = mixer.pose_track_count(dt);
                    tracks += count;
                    sampling_mixers += usize::from(count != 0);
                }
                (mixer, false)
            })
            .collect();
        // Check the pool last so small workloads never initialize global Rayon.
        if tracks < MIN_PARALLEL_TRACKS || sampling_mixers < 2 || rayon::current_num_threads() < 2 {
            for (mixer, _) in jobs {
                mixer.update_masked(dt, target, excluded);
            }
            return;
        }

        jobs.as_mut_slice()
            .par_iter_mut()
            .for_each(|(mixer, sampled)| {
                *sampled = mixer.sample(dt, excluded);
            });
        for (mixer, sampled) in jobs {
            if sampled {
                mixer.apply_sample(target, excluded);
            }
        }
    }

    /// Updates all animation mixers against the given animation target.
    ///
    /// The caller is responsible for extracting mixers from their storage
    /// before calling this method (to avoid borrow conflicts when the
    /// target and mixer storage share the same owner).
    ///
    /// # Arguments
    /// * `mixers` - All animation mixers to update
    /// * `target` - The animation target (e.g. scene graph) to apply results to
    /// * `dt` - Delta time per frame (in seconds)
    #[inline]
    pub fn update<K: slotmap::Key>(
        mixers: &mut SlotMap<K, AnimationMixer>,
        target: &mut dyn AnimationTarget,
        dt: f32,
    ) {
        for (_handle, mixer) in mixers {
            mixer.update(dt, target);
        }
    }
}
