---
title: One Scene, Multiple Views
description: How Myth 0.4 shares scene data between a main view and an editor viewport while keeping separate histories for motion vectors and TAA.
date: 2026-12-05
author: Myth Engine
---

# One Scene, Multiple Views

Suppose a game renders its main view as the scene updates, while an editor
viewport draws only when it needs to refresh. Both views need the character's
current pose. When the editor viewport draws again after skipping several
updates, it also needs to know what it last drew. Myth 0.4 lets both views share
the current scene data and keep their own last submitted state.

## Update the scene once, then share the extracted data {#shared-world}

The world update advances animation and computes object transforms and joint
poses. A `SceneFrame` marks the point where those updates are published.
The renderer extracts the draw data and selects asset versions, including
meshes and materials, to form a shareable `RenderWorldFrame`. Views that read
that frame see the same object transforms, joint poses and asset versions.

```mermaid
flowchart TD
    Update["World update"] --> Scene["SceneFrame"]
    Scene --> World["RenderWorldFrame · current draw data"]
    World --> Main["Main view · camera, output and history"]
    World --> Preview["Editor viewport · camera, output and history"]
```

For example, an editor backend created through the main renderer's
`create_offscreen_view` shares its extractor. When both backends read the same
scene publication in the same resource namespace, the extractor can return the
same `RenderWorldFrame` to both. The world can prepare its next update while
the current views continue to use the versions already selected for them.

With the shared data in hand, each view computes its camera projection and
visibility, sorts transparent objects and draws to its own output target.

## Each view has its own previous frame {#per-view-history}

Temporal anti-aliasing (TAA) uses motion vectors to find where a current pixel
lands in the previous image. To calculate those vectors, the renderer needs
the camera matrices, object transforms and mesh deformation poses that produced
that image. Consider a character moving along the X axis, seen through the same
camera in both views. The main view draws every update and the viewport skips one.

| Scene update | Character position | Main view | Editor viewport |
| --- | --- | --- | --- |
| 0 | `x = 0` | Submits | Submits |
| 1 | `x = 0.25` | Submits | Skips |
| 2 | `x = 0.5` | Last submitted at `x = 0.25` | Last submitted at `x = 0` |

After update 2, both views draw the character at `x = 0.5`. In the editor's
saved image, the character is still at `x = 0`. Using the main view's previous
position of `x = 0.25` to reproject into that image can sample the wrong pixels
and cause ghosting. Myth tracks history by a stable `ViewId`, so one camera can
serve multiple views with independent histories.

## History advances after submission {#commit-history}

A persistent `ViewInstance` retains the same `ViewId` across frames. Once the
view's work reaches the GPU queue, its camera, object and deformation states
become the history for that view. Skipping a refresh, abandoning the frame
composer or failing to acquire a window output before submission leaves the
last successful state in place.

A camera cut or a change in render target size invalidates the old history. If the
editor enlarges its own offscreen target, it can start accumulating history at
the new size while the main view continues using its own history.

For code that creates views, selects outputs and reuses offscreen images, see
the [Multi-view rendering guide](../guide/render-views).
