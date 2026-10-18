#![cfg(all(feature = "terrain", not(target_arch = "wasm32")))]

use myth_assets::terrain::{
    TerrainContentConfig, TerrainContentFocus, TerrainContentSnapshot, TerrainContentSource,
    TerrainContentState, TerrainContentStreamer,
};
use myth_terrain::{content::*, sha256_hex};
use std::{
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

struct Fixture {
    directory: PathBuf,
    manifest: ContentManifest,
    base: i64,
}
impl Fixture {
    fn new(kind: ContentKind, span: u32, high: bool) -> Self {
        let directory =
            std::env::temp_dir().join(format!("myth-content-stream-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&directory).unwrap();
        let base = if high { 1i64 << 45 } else { 0 };
        let manifest = ContentManifest {
            version: 1,
            dataset_id: uuid::Uuid::new_v4().to_string(),
            terrain_grid_id: uuid::Uuid::new_v4().to_string(),
            kind,
            cell_span: span,
            cell_size_m: [1.0, 1.0],
            recipe: ContentRecipe {
                namespace: uuid::Uuid::new_v4().to_string(),
                version: 1,
                seed: 3,
            },
            recipe_hash: "a".repeat(64),
            prototypes: vec![ContentPrototype {
                id: 7,
                kind,
                resource_uri: "tree.glb".into(),
                binding_slot: "tree".into(),
                interactive: kind == ContentKind::Tree,
                load_distance_m: 1.0,
            }],
            pages: vec![],
        };
        let mut value = Self {
            directory,
            manifest,
            base,
        };
        value.publish(5.0);
        value
    }
    fn publish(&mut self, height: f64) {
        self.manifest.pages.clear();
        for local in 0..4 {
            let cell = ContentCellKey {
                x: self.base / i64::from(self.manifest.cell_span) + local,
                z: 0,
            };
            let id = sha256_hex(
                format!("stable-cell-{}-{}", self.manifest.recipe.namespace, local).as_bytes(),
            );
            let page = ContentPage {
                version: 1,
                cell,
                input_digest: sha256_hex(format!("height-{height}").as_bytes()),
                instances: vec![ContentInstance {
                    object_id: id,
                    prototype_id: 7,
                    position_base_cell: [cell.x * i64::from(self.manifest.cell_span) + 2, 2],
                    offset_m: [0.25, height, 0.75],
                    normal: [0.0, 1.0, 0.0],
                    yaw_radians: 0.0,
                    scale: 1.0,
                    authored: true,
                }],
            };
            let bytes = page.to_json(&self.manifest).unwrap();
            let digest = sha256_hex(&bytes);
            let uri = format!("{digest}.cell.json");
            std::fs::write(self.directory.join(&uri), &bytes).unwrap();
            self.manifest.pages.push(ContentPageRef {
                cell,
                uri,
                sha256: digest,
                bytes: bytes.len() as u64,
                instance_count: 1,
                surface_digest: "b".repeat(64),
                input_digest: page.input_digest,
            });
        }
        std::fs::write(self.path(), self.manifest.to_json().unwrap()).unwrap();
    }
    fn path(&self) -> PathBuf {
        self.directory.join("content.json")
    }
    fn open(&self) -> Arc<TerrainContentSource> {
        tokio::runtime::Runtime::new()
            .unwrap()
            .block_on(TerrainContentSource::open(self.path()))
            .map(Arc::new)
            .unwrap()
    }
    fn focus(&self, x: i64) -> TerrainContentFocus {
        TerrainContentFocus {
            base_cells: [self.base + x, 4],
            offset_m: [0.25, 0.0],
        }
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.directory);
    }
}

fn settle(
    runtime: &mut TerrainContentStreamer,
    focus: TerrainContentFocus,
) -> Arc<TerrainContentSnapshot> {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let state = runtime.update(&[focus]).unwrap();
        assert_ne!(state, TerrainContentState::Failed, "{:?}", runtime.stats());
        if state == TerrainContentState::Ready {
            return runtime.snapshot().unwrap();
        }
        assert!(Instant::now() < deadline, "{:?}", runtime.stats());
        std::thread::sleep(Duration::from_millis(2));
    }
}
fn config(radius: f64) -> TerrainContentConfig {
    TerrainContentConfig {
        load_distance_m: Some(radius),
        unload_distance_m: Some(radius),
        ..Default::default()
    }
}

#[test]
fn independent_kind_distance_high_addresses_and_reload_preserve_baked_identity() {
    let grass = Fixture::new(ContentKind::Grass, 8, true);
    let tree = Fixture::new(ContentKind::Tree, 32, true);
    let grass_source = grass.open();
    let tree_source = tree.open();
    let mut near =
        TerrainContentStreamer::new(grass_source.clone(), "island-a".into(), config(1.0)).unwrap();
    let mut far =
        TerrainContentStreamer::new(tree_source.clone(), "island-a".into(), config(40.0)).unwrap();
    let first = settle(&mut near, grass.focus(4));
    assert_eq!(first.instance_count(), 1);
    let first_id = first.pages.values().next().unwrap().instances[0]
        .object_id
        .clone();
    let wide = settle(&mut far, tree.focus(4));
    assert_eq!(wide.instance_count(), 2);
    assert_eq!(grass_source.stats().cells_decoded, 1);
    assert_eq!(tree_source.stats().cells_decoded, 2);
    assert_eq!(
        grass_source.stats().bytes_read,
        std::fs::metadata(grass.path()).unwrap().len() + grass.manifest.pages[0].bytes
    );
    let before = tree_source.stats().requests;
    near.update(&[grass.focus(10000)]).unwrap();
    assert_eq!(near.stats().resident_pages, 0);
    assert!(!first.is_current());
    assert_eq!(tree_source.stats().requests, before);
    let again = settle(&mut near, grass.focus(4));
    assert_eq!(
        again.pages.values().next().unwrap().instances[0].object_id,
        first_id
    );
    assert_eq!(again.instance_id, "island-a");
    let mut other =
        TerrainContentStreamer::new(grass_source, "island-b".into(), config(1.0)).unwrap();
    let separate = settle(&mut other, grass.focus(4));
    assert_eq!(
        separate.pages.values().next().unwrap().instances[0].object_id,
        first_id
    );
    assert_ne!(separate.instance_id, again.instance_id);
    other.remove();
    assert!(!separate.is_current());
    assert!(again.is_current());
}

#[test]
fn resident_content_stays_visible_while_crossing_into_a_new_cell() {
    let fixture = Fixture::new(ContentKind::Grass, 8, false);
    let mut runtime =
        TerrainContentStreamer::new(fixture.open(), "moving-camera".into(), config(1.0)).unwrap();
    let cell0 = fixture.manifest.pages[0].cell;
    let cell1 = fixture.manifest.pages[1].cell;
    let first = settle(&mut runtime, fixture.focus(4));
    assert_eq!(first.pages.len(), 1);
    let retained_id = first.pages[&cell0].instances[0].object_id.clone();

    // Crossing the boundary admits cell1 while the already-visible cell0
    // remains in range. Its objects must survive the asynchronous load gap.
    assert_eq!(
        runtime.update(&[fixture.focus(8)]).unwrap(),
        TerrainContentState::Pending
    );
    assert!(
        !first.is_current(),
        "old interaction snapshot must be revoked"
    );
    assert_eq!(runtime.stats().resident_pages, 1);
    assert_eq!(runtime.stats().pending_pages, 1);
    let loading = runtime
        .snapshot()
        .expect("resident content disappeared while a neighboring cell loads");
    assert!(loading.is_current());
    assert_eq!(loading.pages.len(), 1);
    assert_eq!(loading.pages[&cell0].instances[0].object_id, retained_id);

    let deadline = Instant::now() + Duration::from_secs(10);
    let expanded = loop {
        let state = runtime.update(&[fixture.focus(8)]).unwrap();
        assert_ne!(state, TerrainContentState::Failed, "{:?}", runtime.stats());
        let visible = runtime
            .snapshot()
            .expect("resident content lost during load");
        assert!(visible.is_current());
        assert_eq!(visible.pages[&cell0].instances[0].object_id, retained_id);
        if state == TerrainContentState::Ready {
            break visible;
        }
        assert!(Instant::now() < deadline, "{:?}", runtime.stats());
        std::thread::sleep(Duration::from_millis(2));
    };
    assert_eq!(expanded.pages.len(), 2);
    assert!(expanded.pages.contains_key(&cell1));
    assert!(
        !loading.is_current(),
        "page arrival must refresh the snapshot"
    );

    // Moving farther keeps cell1 and removes cell0 without retaining stale
    // interactions or restoring objects that have left the residency radius.
    let advanced = settle(&mut runtime, fixture.focus(12));
    assert!(!expanded.is_current());
    assert_eq!(advanced.pages.len(), 1);
    assert!(advanced.pages.contains_key(&cell1));
    assert_eq!(runtime.stats().unloaded_pages, 1);
    runtime.remove();
    assert!(!advanced.is_current());
    assert!(runtime.snapshot().is_none());
    assert_eq!(runtime.stats().resident_pages, 0);
}

#[test]
fn admission_rejects_overbudget_demand_before_reading_any_cell() {
    let fixture = Fixture::new(ContentKind::Rock, 8, false);
    let source = fixture.open();
    let mut cfg = config(20.0);
    cfg.max_pages = 1;
    let mut runtime = TerrainContentStreamer::new(source.clone(), "limited".into(), cfg).unwrap();
    assert!(runtime.update(&[fixture.focus(4)]).is_err());
    assert_eq!(source.stats().requests, 1);
    assert_eq!(runtime.stats().resident_pages, 0);
    assert!(!runtime.is_pending());
    let mut cfg = config(1.0);
    cfg.max_in_flight_bytes = 1;
    let mut runtime = TerrainContentStreamer::new(source.clone(), "limited".into(), cfg).unwrap();
    assert!(runtime.update(&[fixture.focus(4)]).is_err());
    assert_eq!(source.stats().requests, 1);
}

#[test]
fn source_allocation_rebind_and_remove_invalidate_retained_snapshots() {
    let mut fixture = Fixture::new(ContentKind::Tree, 8, false);
    let source = fixture.open();
    let mut runtime = TerrainContentStreamer::new(source, "plot".into(), config(1.0)).unwrap();
    let old = settle(&mut runtime, fixture.focus(4));
    let id = old.pages.values().next().unwrap().instances[0]
        .object_id
        .clone();
    fixture.publish(24.0);
    let replacement = fixture.open();
    assert_ne!(old.source.revision, replacement.revision);
    runtime.rebind(replacement, "plot".into()).unwrap();
    assert!(!old.is_current());
    let new = settle(&mut runtime, fixture.focus(4));
    let instance = &new.pages.values().next().unwrap().instances[0];
    assert_eq!(instance.object_id, id);
    assert_eq!(instance.offset_m[1], 24.0);
    assert_eq!(
        old.pages.values().next().unwrap().instances[0].offset_m[1],
        5.0
    );
    runtime.remove();
    assert!(!new.is_current());
    assert_eq!(
        runtime.update(&[fixture.focus(4)]).unwrap(),
        TerrainContentState::Removed
    );
    assert_eq!(runtime.stats().resident_bytes, 0);
    assert!(runtime.stats().pinned_bytes > 0);
    drop(old);
    drop(new);
    runtime.poll_retired();
    assert_eq!(runtime.stats().pinned_bytes, 0);
}

#[cfg(feature = "http")]
mod http {
    use super::*;
    use std::{
        io::{BufRead, BufReader, Write},
        net::TcpListener,
        sync::atomic::{AtomicBool, AtomicUsize, Ordering},
    };
    struct State {
        stop: AtomicBool,
        delay: AtomicBool,
        corrupt: AtomicBool,
        active: AtomicUsize,
        peak: AtomicUsize,
        requests: AtomicUsize,
        ranged: AtomicUsize,
    }
    struct Server {
        url: String,
        state: Arc<State>,
        thread: Option<std::thread::JoinHandle<()>>,
    }
    impl Server {
        fn new(directory: PathBuf) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(true).unwrap();
            let url = format!("http://{}/content.json", listener.local_addr().unwrap());
            let state = Arc::new(State {
                stop: AtomicBool::new(false),
                delay: AtomicBool::new(false),
                corrupt: AtomicBool::new(false),
                active: AtomicUsize::new(0),
                peak: AtomicUsize::new(0),
                requests: AtomicUsize::new(0),
                ranged: AtomicUsize::new(0),
            });
            let control = state.clone();
            let thread = std::thread::spawn(move || {
                let mut workers = Vec::new();
                while !control.stop.load(Ordering::Acquire) {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            let state = control.clone();
                            let directory = directory.clone();
                            workers.push(std::thread::spawn(move||{
                                stream.set_nonblocking(false).unwrap();stream.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
                                let mut reader=BufReader::new(&stream);let mut first=String::new();if reader.read_line(&mut first).is_err(){return;}
                                let path=first.split_whitespace().nth(1).unwrap().trim_start_matches('/').to_string();let mut ranged=false;
                                loop {let mut line=String::new();if reader.read_line(&mut line).is_err()||line=="\r\n"||line.is_empty(){break;}if line.to_ascii_lowercase().starts_with("range: bytes=0-"){ranged=true;}}
                                drop(reader);
                                let cell=path.ends_with(".cell.json");
                                let mut bytes=std::fs::read(directory.join(path)).unwrap();
                                if cell {let active=state.active.fetch_add(1,Ordering::AcqRel)+1;state.peak.fetch_max(active,Ordering::AcqRel);state.requests.fetch_add(1,Ordering::AcqRel);if ranged{state.ranged.fetch_add(1,Ordering::AcqRel);}if state.delay.load(Ordering::Acquire){std::thread::sleep(Duration::from_millis(180));}if state.corrupt.load(Ordering::Acquire){bytes[10]^=1;}}
                                let length=bytes.len();
                                let header=if ranged{format!("HTTP/1.1 206 Partial Content\r\nContent-Length: {length}\r\nContent-Range: bytes 0-{}/{length}\r\nConnection: close\r\n\r\n",length-1)}else{format!("HTTP/1.1 200 OK\r\nContent-Length: {length}\r\nConnection: close\r\n\r\n")};
                                let _=stream.write_all(header.as_bytes());let _=stream.write_all(&bytes);let _=stream.flush();
                                if cell{state.active.fetch_sub(1,Ordering::AcqRel);}
                            }));
                        }
                        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(1))
                        }
                        Err(error) => panic!("{error}"),
                    }
                }
                for worker in workers {
                    worker.join().unwrap();
                }
            });
            Self {
                url,
                state,
                thread: Some(thread),
            }
        }
        fn open(&self) -> Arc<TerrainContentSource> {
            tokio::runtime::Runtime::new()
                .unwrap()
                .block_on(TerrainContentSource::open(self.url.clone()))
                .map(Arc::new)
                .unwrap()
        }
    }
    impl Drop for Server {
        fn drop(&mut self) {
            self.state.stop.store(true, Ordering::Release);
            self.thread.take().unwrap().join().unwrap();
        }
    }

    #[test]
    fn delayed_range_result_cannot_activate_after_same_uri_revision_rebind() {
        let mut fixture = Fixture::new(ContentKind::Tree, 8, false);
        let server = Server::new(fixture.directory.clone());
        let old = server.open();
        server.state.delay.store(true, Ordering::Release);
        let mut runtime = TerrainContentStreamer::new(old, "plot".into(), config(1.0)).unwrap();
        runtime.update(&[fixture.focus(4)]).unwrap();
        let deadline = Instant::now() + Duration::from_secs(3);
        while server.state.active.load(Ordering::Acquire) == 0 {
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        fixture.publish(33.0);
        let replacement = server.open();
        runtime.rebind(replacement, "plot".into()).unwrap();
        for index in 0..100 {
            let _ = runtime.update(&[fixture.focus(if index % 2 == 0 { 20 } else { 4 })]);
        }
        let ready = settle(&mut runtime, fixture.focus(4));
        assert!(ready.pages.values().all(|page| {
            page.instances
                .iter()
                .all(|instance| instance.offset_m[1] == 33.0)
        }));
        assert!(runtime.stats().cancelled_requests >= 1);
        assert!(runtime.stats().stale_results >= 1);
        assert_eq!(server.state.peak.load(Ordering::Acquire), 1);
        assert_eq!(
            server.state.requests.load(Ordering::Acquire),
            server.state.ranged.load(Ordering::Acquire)
        );
        runtime.remove();
        while runtime.is_pending() {
            runtime.poll_retired();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(!ready.is_current());
    }

    #[test]
    fn corrupt_cells_stop_after_finite_retries_without_partial_activation() {
        let fixture = Fixture::new(ContentKind::Rock, 8, false);
        let server = Server::new(fixture.directory.clone());
        let source = server.open();
        server.state.corrupt.store(true, Ordering::Release);
        let mut cfg = config(1.0);
        cfg.max_retries = 1;
        let mut runtime = TerrainContentStreamer::new(source, "plot".into(), cfg).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while runtime.update(&[fixture.focus(4)]).unwrap() != TerrainContentState::Failed {
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(2));
        }
        for _ in 0..100 {
            assert_eq!(
                runtime.update(&[fixture.focus(4)]).unwrap(),
                TerrainContentState::Failed
            );
        }
        assert_eq!(server.state.requests.load(Ordering::Acquire), 2);
        assert!(runtime.snapshot().is_none());
        assert_eq!(runtime.stats().resident_pages, 0);
    }
}
