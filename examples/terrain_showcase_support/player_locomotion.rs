//! Presentation only: the walk controller remains the movement authority.
//!
//! Keep every current contribution when a transition is interrupted. A
//! two-action crossfade which drops its older source mixes the missing weight
//! with the bind pose. Walk and run instead share a normalized gait phase and
//! all six contributions always form a complete, interruptible blend.
use myth::animation::{AnimationMixer, LoopMode};
use myth::app::{WalkEvents, WalkMode};
use serde_json::{Value, json};

pub const ROLES: [&str; 6] = [
    "Idle",
    "Walking_A",
    "Running_A",
    "Jump_Start",
    "Jump_Idle",
    "Jump_Land",
];
const PROFILE_ROLES: [&str; 6] = ["idle", "walk", "run", "jump_start", "airborne", "land"];

pub struct Locomotion {
    clips: [String; 6],
    durations: [f32; 6],
    weights: [f32; 6],
    targets: [f32; 6],
    walk_stride: Option<f32>,
    run_stride: Option<f32>,
    phase_offsets: [f32; 2],
    takeoff_duration: f32,
    landing_min: f32,
    landing_max: f32,
    native_timing: bool,
    native_timing_constraints: [Option<f32>; 3],
    landing_blend_out: f32,
    airborne_loop: bool,
    was_airborne: bool,
    landing_preview_active: bool,
    landing_preview_target_weight: f32,
    landing_preview_ttc: Option<f32>,
    takeoff_remaining: f32,
    landing_remaining: f32,
    landing_duration: f32,
    gait_cycles_per_second: f32,
    label: &'static str,
    transitions: u64,
    air_animations: bool,
    reset_pending: bool,
    held: bool,
}

fn smoothstep(low: f32, high: f32, value: f32) -> f32 {
    let t = ((value - low) / (high - low)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

fn option_number(profile: &Value, key: &str, low: f32, high: f32) -> Result<Option<f32>, String> {
    let Some(value) = profile["animation"].get(key) else {
        return Ok(None);
    };
    let number = value
        .as_f64()
        .map(|value| value as f32)
        .filter(|value| value.is_finite() && *value >= low && *value <= high)
        .ok_or_else(|| format!("invalid character animation.{key}"))?;
    Ok(Some(number))
}

fn option_flag(profile: &Value, key: &str, fallback: bool) -> Result<bool, String> {
    profile["animation"].get(key).map_or(Ok(fallback), |value| {
        value
            .as_bool()
            .ok_or_else(|| format!("invalid character animation.{key}"))
    })
}

impl Locomotion {
    pub fn new(profile: &Value) -> Result<Self, String> {
        let mut clips = ROLES.map(str::to_owned);
        for (index, key) in PROFILE_ROLES.iter().enumerate() {
            if let Some(value) = profile["clips"].get(key) {
                clips[index] = value
                    .as_str()
                    .filter(|name| !name.trim().is_empty())
                    .ok_or_else(|| format!("invalid character clips.{key}"))?
                    .to_owned();
            }
            if clips[..index].contains(&clips[index]) {
                return Err(format!("character clip roles share {}", clips[index]));
            }
        }
        let native_timing = option_flag(profile, "native_timing", false)?;
        let takeoff = if native_timing {
            option_number(profile, "takeoff_seconds", 0.03, 2.)?
        } else {
            option_number(profile, "takeoff_seconds", 0.08, 0.3)?
        };
        let declared_landing_min = option_number(profile, "landing_min_seconds", 0.1, 2.)?;
        let declared_landing_max = option_number(profile, "landing_max_seconds", 0.1, 2.)?;
        let landing_min = declared_landing_min.unwrap_or(0.18);
        let landing_max = declared_landing_max.unwrap_or(0.34);
        if landing_max < landing_min {
            return Err("character landing_max_seconds is below landing_min_seconds".into());
        }
        Ok(Self {
            clips,
            durations: [0.; 6],
            weights: [1., 0., 0., 0., 0., 0.],
            targets: [1., 0., 0., 0., 0., 0.],
            walk_stride: option_number(profile, "walk_meters_per_cycle", 0.2, 6.)?,
            run_stride: option_number(profile, "run_meters_per_cycle", 0.2, 8.)?,
            phase_offsets: [
                option_number(profile, "walk_phase_offset", 0., 1.)?.unwrap_or(0.),
                option_number(profile, "run_phase_offset", 0., 1.)?.unwrap_or(0.),
            ],
            takeoff_duration: takeoff.unwrap_or(0.16),
            landing_min,
            landing_max,
            native_timing,
            native_timing_constraints: [takeoff, declared_landing_min, declared_landing_max],
            landing_blend_out: option_number(profile, "landing_blend_out_seconds", 0.05, 0.4)?
                .unwrap_or(0.18),
            airborne_loop: option_flag(profile, "airborne_loop", true)?,
            was_airborne: false,
            landing_preview_active: false,
            landing_preview_target_weight: 0.,
            landing_preview_ttc: None,
            takeoff_remaining: 0.,
            landing_remaining: 0.,
            landing_duration: 0.,
            gait_cycles_per_second: 0.,
            label: ROLES[0],
            transitions: 0,
            air_animations: false,
            reset_pending: true,
            held: false,
        })
    }

    pub fn bind(&mut self, mixer: &mut AnimationMixer) -> Result<bool, String> {
        for (index, name) in self.clips.iter().enumerate() {
            if let Some(action) = mixer.get_action(name) {
                let duration = action.clip().duration;
                if !duration.is_finite() || duration <= 0. {
                    return Err(format!("character has an invalid {name} duration"));
                }
                self.durations[index] = duration;
            } else if index < 3 {
                return Err(format!("character has no {name} animation"));
            }
        }
        self.air_animations = self.durations[3..].iter().all(|duration| *duration > 0.);
        if self.native_timing && self.air_animations {
            let takeoff = self.durations[3];
            let landing = self.durations[5];
            let tolerance = 0.0001;
            if takeoff + tolerance < 0.03 || takeoff > 2. + tolerance {
                return Err("native takeoff clip duration is outside 0.03..2 seconds".into());
            }
            if landing + tolerance < 0.1 || landing > 2. + tolerance {
                return Err("native landing clip duration is outside 0.1..2 seconds".into());
            }
            if self.native_timing_constraints[0]
                .is_some_and(|declared| (declared - takeoff).abs() > tolerance)
            {
                return Err(
                    "native takeoff clip duration differs from animation.takeoff_seconds".into(),
                );
            }
            if self.native_timing_constraints[1]
                .is_some_and(|declared| landing + tolerance < declared)
                || self.native_timing_constraints[2]
                    .is_some_and(|declared| landing > declared + tolerance)
            {
                return Err(
                    "native landing clip duration is outside the declared landing bounds".into(),
                );
            }
            self.takeoff_duration = self.durations[3];
        }
        // Legacy profiles retain their measured source cadence. New characters
        // provide complete stride distances measured during asset preparation.
        self.walk_stride.get_or_insert(self.durations[1] * 0.62);
        self.run_stride.get_or_insert(self.durations[2] * 2.76);
        self.reset_mixer(mixer);
        Ok(self.air_animations)
    }

    pub fn reset(&mut self) {
        self.weights = [1., 0., 0., 0., 0., 0.];
        self.targets = self.weights;
        self.takeoff_remaining = 0.;
        self.landing_remaining = 0.;
        self.landing_duration = 0.;
        self.was_airborne = false;
        self.landing_preview_active = false;
        self.landing_preview_target_weight = 0.;
        self.landing_preview_ttc = None;
        self.gait_cycles_per_second = 0.;
        self.label = ROLES[0];
        self.transitions = 0;
        self.reset_pending = true;
    }

    fn reset_mixer(&mut self, mixer: &mut AnimationMixer) {
        mixer.stop_all();
        for (index, name) in self.clips.iter().enumerate() {
            if let Some(control) = mixer.get_control_by_name(name) {
                let control = control
                    .play()
                    .set_weight(self.weights[index])
                    .set_loop_mode(
                        if index == 3
                            || index == 5
                            || (index == 4 && self.native_timing && !self.airborne_loop)
                        {
                            LoopMode::Once
                        } else {
                            LoopMode::Loop
                        },
                    );
                if index == 3 || index == 5 || (index == 4 && self.native_timing) {
                    control.pause();
                }
            }
        }
        self.reset_pending = false;
    }

    pub fn hold(&mut self, mixer: &mut AnimationMixer, held: bool) {
        self.held = held;
        // The engine still evaluates the existing pose, but does not advance
        // time into an unrelated stride while collision ownership is pending.
        mixer.time_scale = if held { 0. } else { 1. };
    }

    pub fn uses_native_timing(&self) -> bool {
        self.native_timing
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        mixer: &mut AnimationMixer,
        dt: f32,
        speed: f32,
        vertical_speed: f32,
        mode: WalkMode,
        events: WalkEvents,
        impact_speed: f32,
        walk_speed: f32,
        run_speed: f32,
        landing_preview_ttc: Option<f32>,
    ) {
        if self.reset_pending {
            self.reset_mixer(mixer);
        }
        self.hold(mixer, false);
        let dt = dt.clamp(0., 0.1);
        let was_preview_active = self.landing_preview_active;
        self.landing_preview_ttc = landing_preview_ttc.filter(|time| {
            self.native_timing
                && self.air_animations
                && mode == WalkMode::Airborne
                && vertical_speed < 0.
                && time.is_finite()
                && (0. ..=0.12).contains(time)
        });
        self.landing_preview_target_weight = self
            .landing_preview_ttc
            .map_or(0., |time| 1. - smoothstep(0.04, 0.12, time));
        self.landing_preview_active = self.landing_preview_target_weight > 0.;
        if self.landing_preview_active && !was_preview_active {
            // Anticipation samples the authored contact pose without playing
            // recovery or manufacturing a physical LANDED event.
            if let Some(control) = mixer.get_control_by_name(&self.clips[5]) {
                control
                    .play()
                    .set_weight(self.weights[5])
                    .set_time_scale(1.)
                    .pause();
            }
        }
        let jumped = events.contains(WalkEvents::JUMPED);
        if self.air_animations
            && self.native_timing
            && (jumped || (mode == WalkMode::Airborne && !self.was_airborne))
        {
            // A fall has its own source interval. Never start it at an arbitrary
            // global scene phase or wrap back through the takeoff segment.
            if let Some(control) = mixer.get_control_by_name(&self.clips[4]) {
                control
                    .play()
                    .set_weight(self.weights[4])
                    .set_time_scale(1.)
                    .pause();
            }
            if !jumped {
                self.takeoff_remaining = 0.;
                self.landing_remaining = 0.;
            }
        }
        if self.air_animations && jumped {
            self.takeoff_remaining = self.takeoff_duration;
            self.landing_remaining = 0.;
            if let Some(control) = mixer.get_control_by_name(&self.clips[3]) {
                control
                    .play()
                    .set_weight(self.weights[3])
                    .set_time_scale(if self.native_timing {
                        1.
                    } else {
                        self.durations[3] / self.takeoff_duration
                    });
            }
        }
        if self.air_animations && events.contains(WalkEvents::LANDED) {
            self.takeoff_remaining = 0.;
            self.landing_duration = if self.native_timing {
                self.durations[5]
            } else {
                (0.12 + impact_speed * 0.018).clamp(self.landing_min, self.landing_max)
            };
            self.landing_remaining = self.landing_duration;
            if let Some(control) = mixer.get_control_by_name(&self.clips[5]) {
                // Native sources retain their full recovery duration. Legacy
                // profiles keep their existing impact-dependent timing.
                control
                    .play()
                    .set_weight(self.weights[5])
                    .set_time_scale(if self.native_timing {
                        1.
                    } else {
                        self.durations[5] / self.landing_duration
                    });
            }
        }

        let moving = smoothstep(0.04, 0.35, speed);
        let speed_span = run_speed - walk_speed;
        let running = smoothstep(
            walk_speed + speed_span * 0.05,
            run_speed - speed_span * 0.1,
            speed,
        );
        let grounded = [1. - moving, moving * (1. - running), moving * running];
        let mut targets = [grounded[0], grounded[1], grounded[2], 0., 0., 0.];
        let mut label = if moving < 0.5 {
            ROLES[0]
        } else if running < 0.5 {
            ROLES[1]
        } else {
            ROLES[2]
        };
        if self.air_animations && mode == WalkMode::Airborne {
            let progress = 1. - self.takeoff_remaining / self.takeoff_duration;
            let airborne = if self.native_timing && self.takeoff_remaining > 0. {
                let fade = (0.06 / self.takeoff_duration).min(0.35);
                smoothstep(1. - fade, 1., progress)
            } else if vertical_speed > 0. && self.takeoff_remaining > 0. {
                smoothstep(0.55, 1., progress)
            } else {
                1.
            };
            targets = [0., 0., 0., 1. - airborne, airborne, 0.];
            label = if airborne < 0.5 { ROLES[3] } else { ROLES[4] };
            if self.landing_preview_active {
                for weight in &mut targets[..5] {
                    *weight *= 1. - self.landing_preview_target_weight;
                }
                targets[5] = self.landing_preview_target_weight;
                // The character remains physically airborne throughout this
                // pre-contact blend, including when the land pose dominates.
                label = ROLES[4];
            }
        } else if self.air_animations && self.landing_remaining > 0. {
            let progress = 1. - self.landing_remaining / self.landing_duration;
            // Continue the gait underneath a moving landing, so an input which
            // already moves the capsule does not slide a full crouch forward.
            let strength = 1. - 0.45 * smoothstep(0.2, walk_speed, speed);
            let recovery = if self.native_timing {
                let fade = self.landing_blend_out.min(self.landing_duration);
                smoothstep(0., fade, self.landing_remaining)
            } else {
                1. - smoothstep(0.12, 1., progress)
            };
            let landing = strength * recovery;
            for weight in &mut targets[..3] {
                *weight *= 1. - landing;
            }
            targets[5] = landing;
            if landing > 0.04 {
                label = ROLES[5];
            }
        }
        if label != self.label {
            self.transitions += 1;
            self.label = label;
        }
        self.targets = targets;
        // This convex combination keeps every outgoing contribution, including
        // an interrupted walk/run or jump/land blend. The sum stays one.
        let fast_contact = self.native_timing
            && (self.landing_preview_active
                || was_preview_active
                || (self.landing_remaining > 0.
                    && self.landing_remaining > self.landing_duration - 0.12));
        let response = if fast_contact { 0.025 } else { 0.065 };
        let alpha = 1. - (-dt / response).exp();
        for (weight, target) in self.weights.iter_mut().zip(targets) {
            *weight += (target - *weight) * alpha;
            if *weight < 0.000_01 {
                *weight = 0.;
            }
        }
        let sum: f32 = self.weights.iter().sum();
        for weight in &mut self.weights {
            *weight /= sum;
        }

        // Read the phase actually evaluated by the engine on the preceding
        // frame. Both gaits then advance at one common cadence in the engine's
        // one normal animation update, even when Shift reverses mid-transition.
        // `speed` is the controller's actual horizontal velocity, including
        // showcase speed tuning and collision limits. Keep authored strides
        // unchanged: speeding up movement also speeds up the matching gait.
        let phase = mixer.get_action(&self.clips[1]).map_or(0., |action| {
            (action.time / self.durations[1] - self.phase_offsets[0]).rem_euclid(1.)
        });
        let stride = self.walk_stride.unwrap_or(1.) * (1. - running)
            + self.run_stride.unwrap_or(2.) * running;
        self.gait_cycles_per_second = speed / stride;
        for (index, name) in self.clips.iter().enumerate() {
            if let Some(control) = mixer.get_control_by_name(name) {
                let control = control.set_weight(self.weights[index]);
                if index == 1 || index == 2 {
                    control
                        .set_time(
                            (phase + self.phase_offsets[index - 1]).rem_euclid(1.)
                                * self.durations[index],
                        )
                        .set_time_scale(self.gait_cycles_per_second * self.durations[index])
                        .resume();
                } else if index == 5 && self.landing_preview_active {
                    control.set_time(0.).set_time_scale(1.).pause();
                } else if index == 4 && self.native_timing {
                    // Delay the independent fall clock until its first actual
                    // contribution. Once sources hold their last pose instead
                    // of replaying a nonclosed airborne interval.
                    let control = control.set_time_scale(1.);
                    if self.targets[4] > 0. {
                        control.resume();
                    } else {
                        control.pause();
                    }
                } else if index == 0 || index == 4 {
                    control.set_time_scale(1.).resume();
                }
            }
        }
        self.takeoff_remaining = (self.takeoff_remaining - dt).max(0.);
        self.landing_remaining = (self.landing_remaining - dt).max(0.);
        self.was_airborne = mode == WalkMode::Airborne;
    }

    pub fn label(&self) -> &'static str {
        self.label
    }

    pub fn clip_for_label(&self) -> &str {
        &self.clips[ROLES
            .iter()
            .position(|name| *name == self.label)
            .unwrap_or(0)]
    }

    pub fn state(&self, mixer: Option<&AnimationMixer>) -> Value {
        let actions: Vec<_> = self
            .clips
            .iter()
            .enumerate()
            .filter_map(|(index, name)| {
                let action = mixer?.get_action(name)?;
                Some(json!({
                    "role": ROLES[index], "name": name,
                    "time": action.time, "duration": action.clip().duration,
                    "time_scale": action.time_scale, "weight": action.weight,
                    "enabled": action.enabled, "paused": action.paused,
                    "loop_mode": format!("{:?}", action.loop_mode),
                }))
            })
            .collect();
        let phase = mixer
            .and_then(|mixer| mixer.get_action(&self.clips[1]))
            .map(|action| (action.time / self.durations[1] - self.phase_offsets[0]).rem_euclid(1.));
        json!({
            "weights": self.weights, "target_weights": self.targets,
            "weight_sum": self.weights.iter().sum::<f32>(), "actions": actions,
            "gait_phase": phase, "gait_cycles_per_second": self.gait_cycles_per_second,
            "walk_meters_per_cycle": self.walk_stride, "run_meters_per_cycle": self.run_stride,
            "stride_walk_speed_at_1x_mps": self.walk_stride.and_then(|stride| (self.durations[1] > 0.).then_some(stride / self.durations[1])),
            "stride_run_speed_at_1x_mps": self.run_stride.and_then(|stride| (self.durations[2] > 0.).then_some(stride / self.durations[2])),
            "walk_phase_offset": self.phase_offsets[0], "run_phase_offset": self.phase_offsets[1],
            "transition_count": self.transitions, "held": self.held,
            "native_timing": self.native_timing,
            "airborne_loop": self.airborne_loop,
            "landing_blend_out_seconds": self.landing_blend_out,
            "landing_preview_active": self.landing_preview_active,
            "landing_preview_target_weight": self.landing_preview_target_weight,
            "landing_preview_ttc_seconds": self.landing_preview_ttc,
            "takeoff_remaining": self.takeoff_remaining,
            "landing_remaining": self.landing_remaining, "landing_duration": self.landing_duration,
        })
    }
}
