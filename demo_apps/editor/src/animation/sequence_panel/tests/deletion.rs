use super::*;

fn section(
    id: &str,
    action: &str,
    start: f32,
    fade_in: f32,
    fade_out: f32,
) -> SequenceSectionDocument {
    SequenceSectionDocument {
        id: id.into(),
        action: action.into(),
        start,
        end: start + 2.0,
        source_start: 0.0,
        source_end: None,
        speed: 1.0,
        looping: false,
        fade_in,
        fade_out,
    }
}

fn document_with_sections(sections: Vec<SequenceSectionDocument>) -> SceneDocument {
    let mut document = fixture();
    document
        .animation
        .sequences
        .get_mut("sequence-a")
        .unwrap()
        .tracks[0]
        .sections = sections;
    document.validate().unwrap();
    document
}

fn selected_state(document: &SceneDocument, section: &str) -> SequenceUiState {
    let mut state = SequenceUiState {
        revision: 17,
        ..Default::default()
    };
    state.reconcile(document);
    assert_eq!(state.draft, state.source);
    assert!(!state.has_pending_changes());
    state.track = Some("track-actor".into());
    state.section = Some(section.into());
    state
}

fn assert_applied_deletion(
    state: &mut SequenceUiState,
    source: &SceneDocument,
    expected: &SceneDocument,
) {
    assert!(state.has_pending_changes());
    assert!(state.section.is_none());
    assert_eq!(
        state.source,
        state.saved(source),
        "deletion must preserve the saved source"
    );
    let SequenceCommand::Apply {
        document,
        expected_revision,
        ..
    } = state
        .apply(source)
        .expect("deletion should leave an applicable draft")
    else {
        panic!("expected an Apply command");
    };
    assert_eq!(expected_revision, 17);
    document.validate().unwrap();
    // Comparing the entire document also protects nodes, source actions/clips,
    // other tracks and section timing from incidental changes during deletion.
    assert_eq!(*document, *expected);
    assert_eq!(document.nodes, source.nodes);
    assert_eq!(document.animation.clips, source.animation.clips);
    assert_eq!(document.animation.players, source.animation.players);
    assert!(
        state.has_pending_changes(),
        "Apply is only a proposed transaction"
    );
    state.reconcile(&document);
    assert!(!state.has_pending_changes());
}

#[test]
fn deleting_final_crossfade_section_clears_only_its_predecessors_fade_out() {
    let source = document_with_sections(vec![
        section("walk", "Walk", 0.0, 0.25, 0.5),
        section("run", "Run", 1.5, 0.5, 0.0),
    ]);
    let mut state = selected_state(&source, "run");
    state.delete_selected_section();

    let mut expected = source.clone();
    let sections = &mut expected
        .animation
        .sequences
        .get_mut("sequence-a")
        .unwrap()
        .tracks[0]
        .sections;
    sections.pop();
    sections[0].fade_out = 0.0;
    assert_eq!(
        state.draft.as_ref().unwrap().sequence.tracks[0].sections,
        *sections
    );
    assert_applied_deletion(&mut state, &source, &expected);
}

#[test]
fn deleting_middle_crossfade_section_preserves_the_next_transition_in_any_draft_order() {
    let source = document_with_sections(vec![
        section("walk", "Walk", 0.0, 0.25, 0.5),
        section("run", "Run", 1.5, 0.5, 0.5),
        section("walk-next", "Walk", 3.0, 0.5, 0.5),
        section("run-last", "Run", 4.5, 0.5, 0.0),
    ]);
    let mut expected = source.clone();
    let sections = &mut expected
        .animation
        .sequences
        .get_mut("sequence-a")
        .unwrap()
        .tracks[0]
        .sections;
    sections.remove(1);
    sections[0].fade_out = 0.0;
    sections[1].fade_in = 0.0;
    expected.validate().unwrap();

    for reverse_draft_order in [false, true] {
        let mut state = selected_state(&source, "run");
        if reverse_draft_order {
            // Moving sections can leave a draft out of chronological order;
            // Apply sorts it, so deletion must identify transitions by time.
            state.draft.as_mut().unwrap().sequence.tracks[0]
                .sections
                .reverse();
        }
        state.delete_selected_section();
        assert_applied_deletion(&mut state, &source, &expected);
    }
}

#[test]
fn deleting_a_nonoverlapping_section_preserves_standalone_fade_ins() {
    let source = document_with_sections(vec![
        section("walk", "Walk", 0.0, 0.25, 0.0),
        section("run", "Run", 4.0, 0.5, 0.0),
        section("walk-next", "Walk", 8.0, 0.75, 0.0),
    ]);
    let mut state = selected_state(&source, "run");
    state.delete_selected_section();

    let mut expected = source.clone();
    expected
        .animation
        .sequences
        .get_mut("sequence-a")
        .unwrap()
        .tracks[0]
        .sections
        .remove(1);
    assert_applied_deletion(&mut state, &source, &expected);
}

#[test]
fn deleting_a_section_only_affects_the_selected_track_in_a_draft_with_duplicate_ids() {
    let source = fixture();
    let mut state = selected_state(&source, "walk");
    // A temporarily invalid draft must still be editable for repair. Deleting
    // this instance must not remove a matching ID from a different track.
    state.draft.as_mut().unwrap().sequence.tracks[1].sections[0].id = "walk".into();
    let mut invalid = source.clone();
    invalid
        .animation
        .sequences
        .get_mut("sequence-a")
        .unwrap()
        .tracks[1]
        .sections[0]
        .id = "walk".into();
    assert!(invalid.validate().is_err());

    state.delete_selected_section();
    let draft = state.draft.as_ref().unwrap();
    assert_eq!(draft.sequence.tracks[0].sections.len(), 1);
    assert_eq!(draft.sequence.tracks[1].sections[0].id, "walk");
    let mut expected = invalid;
    expected
        .animation
        .sequences
        .get_mut("sequence-a")
        .unwrap()
        .tracks[0]
        .sections
        .remove(0);
    assert_applied_deletion(&mut state, &source, &expected);
}
