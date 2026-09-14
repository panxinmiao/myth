//! Opt-in diagnostics for a local glTF model: MYTH_EDITOR_REGRESSION_GLB=path.
use myth::resources::Input;
use myth_editor::animation::preview::PreviewCommand;
use myth_editor::animation::preview::PreviewController;
use myth_editor::scene::session::EditorSession;
use myth_editor::scene::workflow;

fn bounds(loaded: &myth_scene_io::LoadedScene, root: &str) -> String {
    format!(
        "{:?}",
        loaded
            .scene
            .subtree_world_bounds(loaded.bindings.nodes[root], &loaded.assets)
    )
}

fn main() {
    let source =
        std::env::var_os("MYTH_EDITOR_REGRESSION_GLB").expect("set MYTH_EDITOR_REGRESSION_GLB");
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let session = EditorSession::new(std::env::current_dir().unwrap()).unwrap();
        let start = std::time::Instant::now();
        let (session, authored) = workflow::import(session, source.into()).await.unwrap();
        let root = session.selected.as_deref().unwrap();
        println!(
            "import={:?}; nodes={} clips={} author bounds={}",
            start.elapsed(),
            session.document.nodes.len(),
            session.document.animation.clips.len(),
            bounds(&authored, root)
        );
        let mut document = session.document.clone();
        println!(
            "pretty={} compact={} metadata={}",
            document.to_json().unwrap().len(),
            serde_json::to_vec(&document).unwrap().len(),
            serde_json::to_vec(&document.editor_metadata).unwrap().len()
        );
        document.editor_metadata.clear();
        println!(
            "without metadata pretty={} compact={}",
            document.to_json().unwrap().len(),
            serde_json::to_vec(&document).unwrap().len()
        );
        let mut preview = workflow::instantiate_preview(&session.document, &session.asset_base)
            .await
            .unwrap();
        println!("startup bounds={}", bounds(&preview, root));
        let mut controller = PreviewController::default();
        for _ in 0..60 {
            controller.advance(&mut preview, &Input::default(), 1.0 / 60.0);
        }
        preview.scene.prepare_render();
        println!("scene play bounds={}", bounds(&preview, root));
        let action = session.document.animation.players[root]
            .actions
            .keys()
            .next()
            .unwrap()
            .clone();
        controller
            .apply(
                PreviewCommand::PlayAction {
                    player: root.into(),
                    action: action.clone(),
                },
                &mut preview,
                &Input::default(),
            )
            .unwrap();
        for second in 0..=20 {
            for _ in 0..60 {
                controller.advance(&mut preview, &Input::default(), 1.0 / 60.0);
            }
            preview.scene.prepare_render();
            println!(
                "action={action:?} second={second} time={} bounds={}",
                controller.status(&preview).actions[root][&action].time,
                bounds(&preview, root)
            );
        }
    });
}
