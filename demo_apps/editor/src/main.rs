use myth::prelude::*;

#[myth::main]
fn main() -> myth::Result<()> {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("create editor task runtime");
    let _entered = runtime.enter();
    if std::env::args().any(|arg| arg == "--office-smoke-test") {
        return myth_editor::previs::office::run().map_err(myth::Error::General);
    }
    if std::env::args().any(|arg| arg == "--previs-smoke-test") {
        return myth_editor::previs::smoke::run().map_err(myth::Error::General);
    }
    if std::env::args().any(|arg| arg == "--smoke-test") {
        return myth_editor::app::smoke_test();
    }
    App::new()
        .with_title("Myth Editor")
        .with_inner_size(1440, 900)
        .with_settings(RendererSettings {
            vsync: true,
            ..Default::default()
        })
        .run::<myth_editor::app::EditorApp>()
}
