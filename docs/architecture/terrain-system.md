# Terrain system

Enable the `terrain` feature to load, stream and query heightfield terrains in native applications. The `myth-terrain` CLI imports height samples and cooks immutable runtime packages. Enable `scene-io` to save terrain references and resource bindings in a scene.

A terrain combines a regular XZ grid with independently readable height, coverage and material-weight pages. The renderer streams multi-resolution pages according to the camera and configured budgets. It keeps the last complete visible coverage while preparing replacements. Collision and precise terrain queries use separate LOD0 coverage. Character movement waits when the required collision coverage is unavailable.

Terrain origins are integer cell addresses. The runtime subtracts the shared origin before converting positions to local floating-point coordinates. Terrain instances support translated placement. World rebasing updates supported scene objects, character controllers and collision frames in one transaction.

Editable source snapshots, cooked pages and gameplay state have separate lifecycles. Scene files retain resource references, material and prototype bindings, instance identity and the world origin. Vegetation and linear content such as bridge surfaces stream separately. Applications store harvested or disabled object state in their own saves.

## Terrain references

The detailed terrain documentation is available in Chinese.

- [Terrain architecture](/zh/architecture/terrain-system)
- [Terrain file format](/zh/architecture/terrain-format)
- [Import and cook terrain](/zh/guide/terrain-tools)
- [Rendering, movement and world rebasing](/zh/guide/terrain-runtime)
- [Material profiles and limits](/zh/guide/terrain-materials)
- [Vegetation, roads, rivers and gameplay state](/zh/guide/terrain-content)
- [Edit and recover terrain in Myth Editor](/zh/guide/terrain-editing)
- [Run the Cedar Crossing example](/zh/guide/terrain-showcase)
