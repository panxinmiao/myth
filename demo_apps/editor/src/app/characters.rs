//! Desktop commands use the same character transactions as Agent proposals.

use super::{EditorApp, TaskResult};
use crate::assets::characters::{CharacterCommand, usage};

impl EditorApp {
    pub(super) fn character_action(&mut self, command: CharacterCommand) {
        if self.task.is_some()
            || self.modal.is_some()
            || self.review.is_some()
            || self.agent_reviewing()
            || self.preview.is_some()
            || self.viewport.is_dragging()
            || self.block_unapplied()
        {
            return;
        }
        self.finish_inspector();
        let source = self.session.clone();
        self.spawn(async move {
            let (session, loaded, _) = match command {
                CharacterCommand::Add {
                    character_id,
                    motion_id,
                } => usage::add_character(source, &character_id, motion_id.as_deref()).await?,
                CharacterCommand::ApplyMotion { target, motion_id } => {
                    usage::apply_motion(source, &target, &motion_id).await?
                }
            };
            Ok(TaskResult::Install {
                session: Box::new(session),
                loaded: Box::new(loaded),
                saved: false,
            })
        });
    }
}
