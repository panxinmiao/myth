---
title: Building an SSA-Based Declarative Render Graph
description: A walkthrough of versioned GPU resources, optional passes and transient allocation in Myth's Render Graph.
date: 2026-04-01
author: Myth Engine
---

# Building an SSA-Based Declarative Render Graph

A rendering effect needs to tell the engine which resources it reads and
writes. Myth's Render Dependency Graph (RDG) compiles these declarations into
an order of GPU work and a plan for transient allocations. The graph uses
static single assignment (SSA) to give each written resource version one
producer. Following the handles between passes exposes dependencies to the
compiler.

## Example with an overlay and a post-processing pass

Consider an overlay that draws into the current color attachment and a
post-processing pass that samples the result. The overlay uses
`mutate_texture` to load the existing attachment and publish a new logical
version on the same physical backing. The post-processing pass reads the
newest version and creates its own output texture.

```rust
let with_overlay = graph.add_pass("Overlay", |builder| {
    let target = builder.mutate_texture(scene_color, "Scene_With_Overlay");
    (OverlayNode { target }, target)
});

let filtered = graph.add_pass("Color_Filter", |builder| {
    builder.read_texture(with_overlay);
    let output = builder.create_texture("Filtered_Color", filter_output_desc);
    (ColorFilterNode { input: with_overlay, output }, output)
});
```

The graph knows that the overlay depends on the producer of `scene_color`
and that the filter depends on the overlay. A later pass can consume
`filtered`. Keep passing the newest handle along each chain of in-place
updates. If the filter samples a texture and writes an attachment in the same
pass, use distinct physical resources for the two.

## Optional effects and dead pass elimination

Suppose an application can use either the scene color or a blurred copy as
the background for its UI. The compositor consumes the appropriate handle
in each frame. This simplified graph shows the blur route.

```mermaid
flowchart LR
    Scene["Scene color"] --> H["Horizontal blur"]
    H -->|"Blur intermediate"| V["Vertical blur"]
    V -->|"Blurred scene"| UI["UI composite"]
    UI --> Output["Frame output"]
```

When the compositor reads the scene color directly, the blur passes have no
consumer. If the app declared those passes and they have no observable
side effect or other live consumer, dead pass elimination removes them and
skips their transient allocations, preparation and recording. An output to
an external target can keep a producer live. Use `mark_side_effect` for
work with another observable effect that the graph cannot infer.

Declare each intermediate in a multi-pass effect. This lets the graph
compare its lifetime with compatible transient resources elsewhere in the
frame. For example, a blur intermediate whose last read happens before a
later effect can share a pooled allocation with that effect when their
descriptors allow it. This reuse joins unrelated logical resources across
non-overlapping lifetimes. The overlay example explicitly aliases two
versions in the same resource chain.

## Building each frame

The renderer describes the work for the current view and settings each frame.
Capacity retained between frames reduces allocations, and larger graphs may
grow that storage. Topology compilation selects live passes, derives their
order and determines which logical resources they need. Materialization
then acquires the physical resources. Preparation can resolve those
resources, and execution records the commands. For renderer-managed graphs,
the frame composer runs compilation after built-in declarations and
application hooks have completed.

A graph handle belongs to one frame attempt. Keep persistent resources in
application or renderer storage and import their handles into each graph.
Use `FrameComposer::add_custom_pass` to insert passes into an existing frame,
then publish the result through the hook's `GraphBlackboard` so the next
stage can consume it. The [custom stage example](/architecture/rendering-pipeline#_3-injecting-custom-stages)
shows how to update the scene color at `HookStage::BeforePostProcess`.

For upload rules, diagnostics and graph inspection, see the
[Render Graph reference](/architecture/render-graph).
