//! Core handle types shared across the engine.

use slotmap::{Key, new_key_type};

new_key_type! {
    /// Strongly-typed handle for scene nodes.
    ///
    /// A SlotMap key providing generation tracking for safe handle reuse,
    /// lightweight (8 bytes) storage, and `Copy` semantics.
    pub struct NodeHandle;

    /// Strongly-typed handle for skeleton resources.
    ///
    /// Skeletons are shared resources that can be referenced
    /// by multiple skinned mesh instances.
    pub struct SkeletonKey;
}

impl NodeHandle {
    /// Opaque generation identity within a Scene. This does not identify a
    /// node globally across scenes or across separate engine runs.
    #[must_use]
    pub fn to_bits(self) -> u64 {
        self.data().as_ffi()
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn removed_slot_reuse_cannot_alias_a_retained_generation_identity() {
        let mut nodes = slotmap::SlotMap::<NodeHandle, ()>::with_key();
        let old = nodes.insert(());
        let identity = old.to_bits();
        assert!(nodes.remove(old).is_some());
        let replacement = nodes.insert(());
        assert!(!nodes.contains_key(old));
        assert!(nodes.contains_key(replacement));
        assert_ne!(replacement.to_bits(), identity);
    }
}
