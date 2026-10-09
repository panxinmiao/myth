//! Audition only: animate the isolated asset scene without running behaviors,
//! dispatching events or changing the authoring document.

use super::{
    BoundingBox, EditorSession, Instant, LoadResult, LoadedScene, PathBuf, PreparedPreview,
    SceneDocument, Vec3,
};
use crate::assets::characters;
use crate::assets::workspace::PreviewState;

pub(super) struct MotionPlayback {
    player: String,
    action: String,
    duration: f32,
    looping: bool,
    time: f32,
    tick: Option<Instant>,
}

impl MotionPlayback {
    pub(super) fn suspend(&mut self) {
        self.tick = None;
    }

    #[expect(
        clippy::float_cmp,
        reason = "Resample only when the stored audition cursor actually changes."
    )]
    pub(super) fn advance(&mut self, loaded: &mut LoadedScene, state: &mut PreviewState) {
        let now = Instant::now();
        let dt = self.tick.replace(now).map_or(0.0, |last| {
            now.saturating_duration_since(last).as_secs_f32().min(0.1)
        });
        let restart = std::mem::take(&mut state.restart);
        let seek = state.seek.take();
        let before = self.time;
        if restart {
            self.time = 0.0;
            state.playing = true;
        } else if let Some(time) = seek.filter(|time| time.is_finite()) {
            self.time = time.clamp(0.0, self.duration);
            state.playing = false;
        } else if state.playing && self.duration > 0.0 {
            // Play after a completed Once audition starts another audition.
            if self.time >= self.duration {
                self.time = 0.0;
            }
            self.time += dt;
            if self.looping {
                self.time %= self.duration;
            } else if self.time >= self.duration {
                self.time = self.duration;
                state.playing = false;
            }
        }
        // Loading already samples the first pose, including a paused view.
        if before != self.time || restart || seek.is_some() {
            self.sample(loaded);
        }
        state.motion_time = self.time;
        state.motion_duration = self.duration;
    }

    fn sample(&self, loaded: &mut LoadedScene) {
        let Some(&player) = loaded.bindings.nodes.get(&self.player) else {
            return;
        };
        let mut mixers = std::mem::take(&mut loaded.scene.animation_mixers);
        if let Some(mixer) = mixers.get_mut(player) {
            mixer.enabled = true;
            mixer.time_scale = 1.0;
            if let Some(action) = mixer.action(&self.action) {
                action
                    .play()
                    .set_time_scale(1.0)
                    .set_weight(1.0)
                    .set_time(self.time)
                    .pause();
            }
            mixer.update(0.0, &mut loaded.scene);
            let _ = mixer.drain_events();
        }
        loaded.scene.animation_mixers = mixers;
        loaded.scene.prepare_render();
    }
}

pub(super) async fn load_character(id: &str, motion_id: Option<&str>) -> LoadResult {
    let character = characters::character(id).ok_or("Unknown character")?;
    let session = EditorSession::from_document(SceneDocument::new(), PathBuf::from("."), None)
        .map_err(|error| error.to_string())?;
    let (session, mut loaded, instance) = characters::usage::add_character(session, id, motion_id)
        .await
        .map_err(|error| error.to_string())?;
    let mut bounds = BoundingBox {
        min: Vec3::from_array(character.bounds[0]),
        max: Vec3::from_array(character.bounds[1]),
    };
    let playback = if let Some(entry) = motion_id.and_then(characters::motion) {
        // Include the complete authored root translation range in the framing,
        // not just its final displacement (a motion may return to its start).
        if let Some(clip) = instance
            .clip_id
            .as_ref()
            .and_then(|id| session.document.animation.clips.get(id))
        {
            for track in &clip.tracks {
                if track.property == myth_scene_io::AnimationProperty::Translation
                    && track
                        .source_path
                        .last()
                        .is_some_and(|name| name.eq_ignore_ascii_case("root"))
                    && let myth_scene_io::AnimationValues::Vector3(values) = &track.values
                {
                    for value in values {
                        let delta = Vec3::from_array(*value);
                        bounds = bounds.union(&BoundingBox {
                            min: Vec3::from_array(character.bounds[0]) + delta,
                            max: Vec3::from_array(character.bounds[1]) + delta,
                        });
                    }
                }
            }
        }
        Some(MotionPlayback {
            player: instance.player.ok_or("Motion has no player")?,
            action: instance.action.ok_or("Motion has no action")?,
            duration: entry.duration_seconds,
            looping: entry.default_loop,
            time: 0.0,
            tick: None,
        })
    } else {
        None
    };
    if let Some(playback) = &playback {
        playback.sample(&mut loaded);
    }
    let mut prepared = PreparedPreview::new(loaded, Some(bounds), false, true);
    prepared.motion = playback;
    Ok(prepared)
}

#[cfg(test)]
mod tests;
