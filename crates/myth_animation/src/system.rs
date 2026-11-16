use crate::mixer::AnimationMixer;
use crate::target::AnimationTarget;
use slotmap::SlotMap;

/// Animation system.
///
/// Drives updates for all `AnimationMixer` components.
pub struct AnimationSystem;

impl AnimationSystem {
    /// Sample each mixer on the current Rayon pool. Apply successful samples
    /// on the caller's thread in the original iterator order, including when
    /// several rigs target the same transform or morph weights.
    #[cfg(all(feature = "parallel_animation", not(target_arch = "wasm32")))]
    pub fn update_parallel<'a>(
        mixers: impl ExactSizeIterator<Item = &'a mut AnimationMixer>,
        target: &mut dyn AnimationTarget,
        dt: f32,
        excluded: &crate::AnimationMask,
    ) {
        use rayon::prelude::*;

        let mut jobs: Vec<_> = mixers.map(|mixer| (mixer, false)).collect();
        jobs.par_iter_mut().for_each(|(mixer, sampled)| {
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
