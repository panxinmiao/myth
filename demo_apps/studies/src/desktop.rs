use super::{Player, Study, View};
use myth::prelude::*;
use myth::resources::{Key, MouseButton};
use std::env;

pub(super) fn selection() -> String {
    env::args().nth(1).unwrap_or_else(|| "lantern".into())
}

impl Player {
    pub(super) fn input(&mut self, engine: &Engine, dt: f32) {
        let input = &engine.input;
        if input.get_key_down(Key::R) {
            self.view = View::initial(&self.study);
            self.seconds = 0.;
            return;
        }
        if input.get_key_down(Key::Space) {
            self.view.paused = !self.view.paused;
        }
        let pressed = |k| f32::from(u8::from(input.get_key(k)));
        let change = pressed(Key::ArrowRight) - pressed(Key::ArrowLeft);
        self.view.control = (self.view.control + change * dt * 0.38).clamp(0., 1.);
        let zoom = pressed(Key::ArrowUp) - pressed(Key::ArrowDown);
        self.view.zoom =
            (self.view.zoom + zoom * dt * 0.6 + input.scroll_delta().y * 0.06).clamp(0.7, 1.75);
        if input.get_mouse_button(MouseButton::Left) {
            let delta = input.mouse_delta() / engine.size().1.max(1) as f32;
            let bound = Vec2::new(0.65, 0.82);
            self.view.pan = (self.view.pan + delta * Vec2::new(-1.6, 2.2)).clamp(-bound, bound);
        }
    }
}

const USAGE: &str = "studies [lantern|umbra|meridian|filament] [--capture DIR [FRAMES [CONTROL]]]";
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub(super) fn start() -> Result<()> {
    let name = selection();
    if name == "--help" || name == "-h" {
        println!(
            "{USAGE}\nDrag to move, arrows to adjust the scene and zoom, Space to pause, R to reset."
        );
        return Ok(());
    }
    let title = match name.as_str() {
        "lantern" => "Lantern Drift",
        "umbra" => "Umbra",
        "meridian" => "Meridian",
        "filament" => "Filament",
        _ => return Err(USAGE.into()),
    };
    let mut args = env::args().skip(2);
    if let Some(flag) = args.next() {
        if flag != "--capture" {
            return Err(USAGE.into());
        }
        let dir = args.next().ok_or(USAGE)?;
        let count = args
            .next()
            .map(|s| s.parse::<u32>())
            .transpose()?
            .unwrap_or(1);
        let control = args.next().map(|s| s.parse::<f32>()).transpose()?;
        if count == 0 || args.next().is_some() || control.is_some_and(|v| !(0.0..=1.0).contains(&v))
        {
            return Err(USAGE.into());
        }
        capture(&name, std::path::Path::new(&dir), count, control)?;
    } else {
        App::new()
            .with_title(format!("{title} · Myth Engine"))
            .run::<Player>()?;
    }
    Ok(())
}

// Capture uses the same camera and materials as the interactive player.
// Three warm-up frames allow resource uploads without advancing scene time.
fn capture(name: &str, dir: &std::path::Path, count: u32, control: Option<f32>) -> Result<()> {
    let mut engine = Engine::default();
    let (width, height) = (1920, 1080);
    pollster::block_on(engine.init_headless(width, height, None))?;
    let study = Study::new(&mut engine, name);
    let mut view = View::initial(&study);
    if let Some(control) = control {
        view.control = control;
    }
    std::fs::create_dir_all(dir)?;
    for i in -3..i64::from(count) {
        view.apply(&mut engine, &study, (i.max(0) % 360) as f32 / 30.);
        engine.update(if i <= 0 { 0. } else { 1. / 30. });
        engine.render_active_scene();
        if i >= 0 {
            let mut rgba = engine.readback_pixels()?;
            for pixel in rgba.chunks_exact_mut(4) {
                pixel[3] = 255;
            }
            image::save_buffer(
                dir.join(format!("{i:04}.png")),
                &rgba,
                width,
                height,
                image::ColorType::Rgba8,
            )?;
        }
    }
    Ok(())
}
