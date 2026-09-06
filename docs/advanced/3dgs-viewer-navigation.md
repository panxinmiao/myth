# Gaussian Viewer and Navigation

The `gaussian_splatting_viewer` example is Myth's general-purpose inspection surface for resident assets, MGS, Streamed SOG compatibility scenes, Gaussian Packages, resident voxel collision, and experimental streamed MCS companions. It also demonstrates the camera and picking APIs that applications can reuse independently.

## Run the Viewer

```powershell
cargo run --release --example gaussian_splatting_viewer --features 3dgs-full
```

On Native, open or drop a PLY, NPZ, SPZ, SOG, MGS, loose MGS manifest, or Gaussian Package. A loose manifest can resolve sibling resources from the filesystem. Choose a `.voxel.json` or `.voxel.zip` separately when collision is required; a JSON entry expects its same-stem `.voxel.bin` sibling.

The Web Viewer accepts resident files through the browser picker, but MGS and loose Packages should be served over HTTP and launched by URL:

```text
#content=<percent-encoded Gaussian or Package URL>&voxel=<percent-encoded voxel URL>
```

A browser-picked loose manifest has no authority to read arbitrary siblings, and a browser-picked packed `.mgs` cannot use the Viewer's bounded Range transport. Hosting those assets makes the lifecycle explicit and keeps streaming behavior representative of deployment.

Switching the Gaussian source clears collision data associated with the previous scene. If First Person is active, navigation falls back to Free Flight rather than exiting.

## Camera framing that resists outliers

Traditional mesh-style fitting against the complete AABB is often a poor default for captured scenes: a small number of distant floaters can move the target or push the camera so far away that the meaningful content becomes tiny.

The Viewer derives a robust reusable frame instead:

- MGS uses spatial Region metadata and authored splat weight.
- Streamed SOG uses leaf metadata and the finest available splat count.
- Resident assets sample their content distribution rather than trusting only the outer bounds.

The robust frame determines the visual target, main content extent, full-cover extent, near/far planes, and Orbit limits. The complete bounds remain available for safe coverage, but do not automatically dictate the opening shot. If robust derivation cannot produce a finite frame, the Viewer reports the reason and falls back to asset bounds; if both fail, it retains the current camera.

The **Camera framing** panel provides three policies:

| Mode | Behavior |
| --- | --- |
| **Metric Hero** | Places the camera at a deliberate physical distance from the robust target. The default is 55 meters at one world unit per meter; both values are editable. |
| **Fit Content** | Fits the robust main-content extent. Use it for compact object-like captures. |
| **Authored** | Restores exact authored position, target, projection, and FOV from a Package view or a camera captured in the Viewer. |

**Refit camera** reapplies the current mode after adjusting scale or distance. Capturing the current camera makes **Authored** available and can be exported as a strict `.myth-gaussian-view.json` handoff when the loaded Package carries build provenance. The Viewer never edits a Build Recipe; apply the handoff with the [Myth Gaussian Toolchain](https://panxinmiao.github.io/myth-gaussian-toolchain/guide/publish-package).

## Orbit and First Person controls

The Viewer starts in Orbit and keeps First Person as one navigation mode with two constraints:

- **Collision** uses either a resident voxel companion or a Package MCS source,
  together with gravity, jumping, and Point-and-Go.
- **Free Flight** requires no collision asset and supports direct no-clip movement.

Controls:

- `Tab` enters First Person from the current Orbit position or returns to Orbit. If no safe authenticated collision spawn is available, the Viewer uses Free Flight.
- In collision mode, **Choose Walk spawn on surface** selects a safe occupied surface. For MCS, the rendered pick is only a candidate and authenticated collision confirms it. Left-click or single-finger tap sets a Point-and-Go destination; `WASD` moves manually and cancels that target; `Space` jumps.
- Hold the right mouse button for Direct look. In Free Flight, `WASD` moves and `Space`/`Q` moves up/down while Direct is active.
- `N` switches between collision and No-clip. Restoring collision is accepted only when the character capsule does not overlap solid space.
- `R` returns to the current First Person session's spawn and saved constraint.
- `Escape` is the safety release for Direct pointer capture.

Point-and-Go uses straight-line steering. It reports `Blocked` when an obstacle prevents arrival, but does not perform navmesh pathfinding.

When a Package 0.17 visual carries an MCS companion, the Viewer creates a
Package-owned `MythCollisionWalkSession`. Entering collision or choosing a
destination requests the complete current/swept capsule coverage. The camera
and controller remain unchanged while that request is pending; a terminal
stream or coverage-contract failure falls back to Free Flight instead of
treating unknown space as empty. Removing collision or replacing the Package
drops active and pending coverage leases.

## Attach a resident voxel collision companion

`WalkControls`, `FirstPersonConstraint`, and `CharacterCollisionQuery` do not depend on Gaussian features. `3dgs-voxel` adds the PlayCanvas/SplatTransform voxel 1.1 loader and its coordinate adapter.

A voxel companion is an independent collision asset and is never inferred from a Gaussian filename. Apply its render-frame adapter when connecting it to the Gaussian node:

```rust
let voxel_handle = engine
    .assets
    .load_voxel_collision_async("assets/3dgs/scene.voxel.json")
    .await?;
let voxel_asset = engine
    .assets
    .voxel_collisions
    .get(voxel_handle)
    .expect("the voxel handle has finished loading");

let voxel_to_world = gaussian_node_to_world
    * playcanvas_voxel_to_gaussian_render_local_transform();
let world_query = TransformedCollision::new(voxel_asset.as_ref(), voxel_to_world)?;

let eye = Vec3::new(0.0, 1.6, 0.0);
let mut walk = WalkControls::new(eye, eye + Vec3::NEG_Z);
walk.spawn_near_voxel(&world_query, eye, VoxelWalkSpawnPolicy::default())?;

// Enable look only after the backend confirms pointer capture.
walk.update(camera_transform, &engine.input, &world_query, look_enabled, dt)?;
```

`TransformedCollision` supports arbitrary resource rotation with uniform scale and no shear. It inverse-transforms the world-vertical capsule into a source-local oriented capsule; gravity and floor-normal classification stay in world space. Character radius, eye height, step, skin, and movement speed are application policy rather than properties of the voxel file.

Free Flight can be constructed without a collision query:

```rust
let mut first_person = WalkControls::new_free_flight(eye, eye + Vec3::NEG_Z);
first_person.update_free_flight(camera_transform, &engine.input, look_enabled, dt)?;
```

## Query CPU-readable mesh geometry

`Camera::screen_ray` converts a render-target position into a platform-independent world ray. `Scene::raycast` then provides a scene-authoritative query for CPU-readable static triangle meshes:

```rust
let outcome = scene.raycast(
    world_ray,
    &engine.assets,
    SceneRaycastOptions::default(),
);
if let Some(hit) = outcome.hit {
    println!("hit {:?} at {:?}", hit.node, hit.world_position);
}
```

The query uses Scene's cached world transforms; call `scene.update_matrix_world()` after transform edits. Its result also reports `limitations`. Skinned, morphed, non-triangle, and CPU-unavailable geometry is not silently treated as an exact miss; enable `allow_bounds` explicitly when a bounds fallback is acceptable.

CPU `Scene::raycast` does not query Gaussian fragments. Use visual picking for the rendered Gaussian image.

## Pick the submitted Gaussian image

With `3dgs` enabled, applications can queue a non-blocking pick against a subsequent submitted view. Requests are FIFO and each eligible view advances at most one request:

```rust
let request = engine.request_visual_pick(
    myth::math::UVec2::new(pixel_x, pixel_y),
    VisualPickOptions::default(),
)?;

match engine.try_resolve_visual_pick(request)? {
    VisualPickStatus::Pending => {}
    VisualPickStatus::Ready(result) => {
        if let Some(hit) = result.hit {
            println!("hit {:?} at {:?}", hit.node, hit.world_position);
        }
    }
    _ => {}
}
```

Coordinates are physical render-target pixels with a top-left origin. A Web UI must convert CSS coordinates using the canvas backing size.

The result describes a visible point in the submitted frame; it does not make the point navigable. Collision and Point-and-Go continue to use the active resident or authenticated MCS authority; a Gaussian hit supplies only an explicit candidate. Current coverage contains `VisualPickCoverage::GAUSSIAN`, not opaque meshes. With the default alpha threshold of `0.3`, `hit: None` excludes neither an opaque mesh nor a visible Gaussian below the threshold at the same pixel.

Poll every request to completion or call `cancel_visual_pick` when abandoning it.

## Related documentation

- Asset loading, MGS LOD, and deployment → [Loading and Gaussian streaming](/advanced/3dgs-streaming)
- Package views and camera handoff → [Publish a Gaussian Package](https://panxinmiao.github.io/myth-gaussian-toolchain/guide/publish-package)
