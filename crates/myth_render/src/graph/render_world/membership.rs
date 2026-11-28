//! Apply visible mesh membership changes to the sorted dense source table. The
//! permutation is also the address change for the two parallel arrays. Retained
//! rows are moved with their facts, without looking up their assets again.

use super::*;

impl PersistentRenderWorld {
    pub(crate) fn commit_membership(
        &mut self,
        rows: &mut Vec<ExtractedRenderItem>,
        inserted: &mut Vec<ExtractedRenderItem>,
        removed: &mut [usize],
        updates: &[RenderWorldSourceUpdate],
        examined: usize,
        capture_gpu_facts: bool,
    ) {
        let domain = &mut self.active;
        let adds = inserted.len();
        let removes = removed.len();
        removed.sort_unstable();
        // Both streams come from the single node-ordered journal walk.
        debug_assert!(
            inserted
                .windows(2)
                .all(|p| node_order(p[0].node_handle) < node_order(p[1].node_handle))
        );
        let mut shadows_examined = 0usize;
        for &index in removed.iter() {
            let row = &rows[index];
            domain.node_to_source.remove(&row.node_handle);
            domain.history_nodes.remove(&row.node_handle);
            if decrement_ref_count(&mut domain.geometry_ref_counts, row.geometry) {
                domain.geometry_stamps.remove(&row.geometry);
            }
            if decrement_ref_count(&mut domain.material_ref_counts, row.material) {
                domain.material_stamps.remove(&row.material);
                domain.material_textures = None;
            }
            if domain.gpu_facts_complete {
                remove_contribution(&mut domain.synopsis, domain.contributions[index]);
            }
            if domain.shadow_caster_facts[index].bounds.is_some() {
                shadows_examined += 1;
                domain.invalidate_shadow_extrema(row.node_handle, None);
            }
        }
        let mut conflicting = false;
        for row in inserted.iter() {
            let first_geo = increment_ref_count(&mut domain.geometry_ref_counts, row.geometry);
            let geometry = geometry_authority_stamp(row, capture_gpu_facts);
            if first_geo {
                domain.geometry_stamps.insert(row.geometry, geometry);
            } else {
                conflicting |= !domain.geometry_stamps[&row.geometry].agrees_with(&geometry);
            }
            let first_mat = increment_ref_count(&mut domain.material_ref_counts, row.material);
            let material = material_authority_stamp(row, capture_gpu_facts);
            if first_mat {
                domain.material_stamps.insert(row.material, material);
                domain.material_textures = None;
            } else {
                let expected = domain
                    .material_refreshes
                    .get(&row.material)
                    .unwrap_or(&domain.material_stamps[&row.material]);
                conflicting |= !expected.agrees_with(&material);
            }
            let fact = ShadowCasterFact::from_item(row);
            domain.shadow_caster_facts.push(fact);
            if let Some(bounds) = fact.bounds {
                shadows_examined += 1;
                domain.expand_shadow_union(row.node_handle, bounds);
            }
            if domain.gpu_facts_complete {
                let contribution = ItemSynopsisContribution::from_item(row);
                add_contribution(&mut domain.synopsis, contribution);
                domain.contributions.push(contribution);
            }
        }

        domain.remap_visible_rows(rows, inserted, removed, &mut self.membership_destinations);

        if updates.is_empty() {
            domain.advance_revision();
        }
        domain.commit_transform_updates(rows, updates, examined, capture_gpu_facts);
        if !domain.last_stats.shadow_union_rebuilt {
            domain.last_stats.shadow_casters_examined = domain
                .last_stats
                .shadow_casters_examined
                .saturating_add(shadows_examined.try_into().unwrap_or(u32::MAX));
        }
        domain.last_stats.items_added = adds.try_into().unwrap_or(u32::MAX);
        domain.last_stats.items_removed = removes.try_into().unwrap_or(u32::MAX);
        domain.last_stats.items_reused = domain
            .last_stats
            .items_reused
            .saturating_sub(domain.last_stats.items_added);
        // Downstream addresses still identify dense positions. A consumer which
        // skipped this revision must recover its layout even if the length matches.
        domain.last_stats.full_rebuild_reason = RenderWorldFullRebuildReason::SourceLayoutChanged;
        if conflicting {
            domain.has_unstable_authority = true;
            domain.last_stats.asset_epoch_fallback = true;
            domain.last_stats.full_rebuild_reason =
                RenderWorldFullRebuildReason::AssetAuthorityDrift;
        }
        domain.mark_full_rebuild();
    }
}

impl RenderWorldDomain {
    fn remap_visible_rows(
        &mut self,
        rows: &mut Vec<ExtractedRenderItem>,
        inserted: &mut Vec<ExtractedRenderItem>,
        removed: &[usize],
        destinations: &mut Vec<usize>,
    ) {
        let old_len = rows.len();
        let new_len = old_len + inserted.len() - removed.len();
        let start = removed
            .first()
            .copied()
            .unwrap_or(old_len)
            .min(inserted.first().map_or(old_len, |item| {
                rows.partition_point(|row| {
                    node_order(row.node_handle) < node_order(item.node_handle)
                })
            }));
        rows.append(inserted);
        // Map each old address to its position in the ordered merge. Removed
        // records go to a disposable suffix. Each cycle moves only displaced rows.
        destinations.resize(rows.len() - start, 0);
        let mut old = start;
        let mut added = old_len;
        let mut removed_positions = removed.iter().copied().peekable();
        for target in start..new_len {
            while removed_positions.next_if_eq(&old).is_some() {
                old += 1;
            }
            let from = if old == old_len
                || (added < rows.len()
                    && node_order(rows[added].node_handle) < node_order(rows[old].node_handle))
            {
                let from = added;
                added += 1;
                from
            } else {
                let from = old;
                old += 1;
                from
            };
            destinations[from - start] = target;
            if from >= old_len || from != target {
                self.node_to_source.insert(
                    rows[from].node_handle,
                    ExtractedSourceId::from_index(target),
                );
                self.last_stats.items_relocated += u32::from(from < old_len);
            }
        }
        for (offset, &from) in removed.iter().enumerate() {
            destinations[from - start] = new_len + offset;
        }
        for slot in start..rows.len() {
            while destinations[slot - start] != slot {
                let to = destinations[slot - start];
                rows.swap(slot, to);
                self.shadow_caster_facts.swap(slot, to);
                if self.gpu_facts_complete {
                    self.contributions.swap(slot, to);
                }
                destinations.swap(slot - start, to - start);
            }
        }
        rows.truncate(new_len);
        self.shadow_caster_facts.truncate(new_len);
        self.contributions.truncate(new_len);
        // Only nodes with outstanding submitted-frame history need new addresses.
        self.history_sources.clear();
        self.history_sources.extend(
            self.history_nodes
                .iter()
                .map(|node| self.node_to_source[node]),
        );

        destinations.clear();
    }
}
