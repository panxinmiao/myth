use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::mpsc;
use std::time::Duration;

use egui::{Event, PointerButton, Pos2, Rect, Vec2};
use myth::prelude::{AlphaMode, PhysicalMaterial, Side};

/// A publication-lock regression must fail the test instead of hanging the runner.
fn completes_without_deadlock(test: impl FnOnce() + Send + 'static) {
    let (sender, receiver) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        let _ = sender.send(catch_unwind(AssertUnwindSafe(test)));
    });
    let result = receiver
        .recv_timeout(Duration::from_secs(10))
        .expect("material inspector failed to complete; possible nested publication-lock deadlock");
    worker.join().expect("material inspector worker failed");
    if let Err(panic) = result {
        resume_unwind(panic);
    }
}

#[derive(Default)]
struct Inspector {
    context: egui::Context,
    frame: u32,
    shapes: Vec<egui::epaint::ClippedShape>,
}

impl Inspector {
    fn frame(&mut self, material: &PhysicalMaterial, events: Vec<Event>) {
        let output = self.context.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1000.0, 600.0))),
                time: Some(f64::from(self.frame) / 60.0),
                focused: true,
                events,
                ..Default::default()
            },
            |root| {
                egui::CentralPanel::default().show_inside(root, |ui| {
                    egui::Grid::new("material_grid")
                        .num_columns(2)
                        .spacing([20.0, 4.0])
                        .show(ui, |ui| super::show(ui, material));
                });
            },
        );
        self.shapes = output.shapes;
        self.frame += 1;
    }

    fn open(&mut self, material: &PhysicalMaterial) {
        for _ in 0..3 {
            self.frame(material, Vec::new());
        }
    }

    fn text_position(&self, needle: &str) -> Pos2 {
        fn find(shape: &egui::Shape, needle: &str) -> Option<Pos2> {
            match shape {
                egui::Shape::Text(text)
                    if text.galley.text() == needle
                        || (needle == "Cutoff:" && text.galley.text().starts_with(needle)) =>
                {
                    Some(text.pos + text.galley.rect.center().to_vec2())
                }
                egui::Shape::Vec(shapes) => shapes.iter().find_map(|shape| find(shape, needle)),
                _ => None,
            }
        }

        self.shapes
            .iter()
            .rev()
            .filter_map(|shape| {
                find(&shape.shape, needle).filter(|pos| shape.clip_rect.contains(*pos))
            })
            .next()
            .unwrap_or_else(|| panic!("visible inspector control not found: {needle}"))
    }

    fn click(&mut self, material: &PhysicalMaterial, label: &str) {
        let position = self.text_position(label);
        self.frame(material, vec![Event::PointerMoved(position)]);
        for pressed in [true, false] {
            self.frame(material, vec![pointer(position, pressed)]);
        }
        self.frame(material, Vec::new());
    }

    fn increase_cutoff(&mut self, material: &PhysicalMaterial) {
        let start = self.text_position("Cutoff:");
        self.frame(material, vec![Event::PointerMoved(start)]);
        self.frame(material, vec![pointer(start, true)]);
        // Cross egui's drag threshold, then move again while the drag is active.
        for distance in [12.0, 24.0] {
            self.frame(
                material,
                vec![Event::PointerMoved(start + Vec2::new(distance, 0.0))],
            );
        }
        self.frame(material, vec![pointer(start + Vec2::new(24.0, 0.0), false)]);
        self.frame(material, Vec::new());
    }
}

fn pointer(position: Pos2, pressed: bool) -> Event {
    Event::PointerButton {
        pos: position,
        button: PointerButton::Primary,
        pressed,
        modifiers: egui::Modifiers::NONE,
    }
}

fn material(mode: AlphaMode) -> PhysicalMaterial {
    let material = PhysicalMaterial::new(glam::Vec4::new(0.2, 0.3, 0.4, 0.8));
    material.set_alpha_test(0.37);
    {
        let mut settings = material.settings_mut();
        settings.alpha_mode = mode;
        settings.side = Side::Double;
        settings.depth_test = false;
        settings.depth_write = false;
    }
    material
}

#[test]
fn masked_material_inspector_journey() {
    completes_without_deadlock(|| {
        for (mode, label) in [
            (AlphaMode::Mask, "Mask"),
            (AlphaMode::BlendMask, "Blend Mask"),
        ] {
            // Opening either existing masked mode must finish without editing it.
            eprintln!("inspector journey: open existing {label}");
            let existing = material(mode);
            existing.settings_mut().alpha_to_coverage = true;
            let before = existing.settings();
            let cutoff = existing.alpha_test();
            let mut inspector = Inspector::default();
            inspector.open(&existing);
            inspector.text_position("Cutoff:");
            inspector.text_position("A2C");
            assert_eq!(existing.settings(), before);
            assert_eq!(existing.alpha_test().to_bits(), cutoff.to_bits());

            // Use the actual combo, then keep using that inspector for both edits.
            eprintln!("inspector journey: select {label} from Opaque");
            let material = material(AlphaMode::Opaque);
            let mut expected = material.settings();
            let original_cutoff = material.alpha_test();
            let original_color = material.color();
            let mut inspector = Inspector::default();
            inspector.open(&material);
            inspector.click(&material, "Opaque");
            inspector.click(&material, label);
            expected.alpha_mode = mode;
            assert_eq!(material.settings(), expected);
            assert_eq!(material.alpha_test().to_bits(), original_cutoff.to_bits());
            inspector.text_position("Cutoff:");
            inspector.text_position("A2C");

            eprintln!("inspector journey: drag cutoff and toggle A2C for {label}");
            inspector.increase_cutoff(&material);
            let edited_cutoff = material.alpha_test();
            assert!(
                edited_cutoff > original_cutoff && edited_cutoff <= 1.0,
                "drag must publish a changed uniform, not take an unchanged-value fast path"
            );
            assert_eq!(material.settings(), expected);
            for enabled in [true, false] {
                inspector.click(&material, "A2C");
                expected.alpha_to_coverage = enabled;
                assert_eq!(material.settings(), expected);
                assert_eq!(material.alpha_test().to_bits(), edited_cutoff.to_bits());
            }
            assert_eq!(material.color(), original_color);
            eprintln!("inspector journey: completed {label}");
        }
    });
}
