"""Type stubs for the ``myth`` Python module — bindings for Myth Engine.

Myth Engine is a high-performance 3D rendering engine built on wgpu.
These stubs provide IDE autocompletion and type checking support.
"""

from __future__ import annotations

from os import PathLike
from typing import ClassVar, Callable, Optional, Sequence, Union, overload

# ============================================================================
# Type Aliases
# ============================================================================

ColorInput = Union[str, Sequence[float]]
"""Color specification: hex string ``'#RRGGBB'``, ``[r, g, b]`` list, or ``(r, g, b)`` tuple."""

Vec2Input = Sequence[float]
"""A 2-component vector: ``[x, y]``."""

Vec3Input = Sequence[float]
"""A 3-component vector: ``[x, y, z]``."""

Vec4Input = Sequence[float]
"""A 4-component vector: ``[x, y, z, w]``."""

# ============================================================================
# Enums
# ============================================================================

class RenderPath:
    """Render pipeline path.

    - ``RenderPath.BASIC``: Forward LDR + MSAA.
    - ``RenderPath.HIGH_FIDELITY``: HDR + post-processing (bloom, SSAO, tone mapping, …).

    Can also pass legacy strings ``'basic'``, ``'hdr'``, ``'high_fidelity'``.
    """

    BASIC: RenderPath
    """Forward LDR + MSAA."""
    HIGH_FIDELITY: RenderPath
    """HDR + post-processing (bloom, SSAO, tone mapping, etc.)."""

class ClusteredShadingMode:
    """Runtime routing policy for clustered forward lighting.

    Construct with one of the factory methods:

    - ``ClusteredShadingMode.force_off()``
    - ``ClusteredShadingMode.force_on()``
    - ``ClusteredShadingMode.auto(threshold=16)``
    """

    kind: str
    threshold: Optional[int]

    @staticmethod
    def force_off() -> ClusteredShadingMode: ...
    @staticmethod
    def force_on() -> ClusteredShadingMode: ...
    @staticmethod
    def auto(threshold: int = 16) -> ClusteredShadingMode: ...

# ============================================================================
# App
# ============================================================================

class App:
    """The main myth application.

    Register ``@app.init`` and ``@app.update`` callbacks, then call ``app.run()``.

    Example::

        import myth

        app = myth.App(title="My App", render_path=myth.RenderPath.HIGH_FIDELITY)

        @app.init
        def init(ctx: myth.Engine) -> None:
            scene = ctx.create_scene()
            ...

        @app.update
        def update(ctx: myth.Engine, frame: myth.FrameState) -> None:
            ...

        app.run()
    """

    title: str
    vsync: bool

    @property
    def render_path(self) -> str:
        """Selected render path name."""
        ...
    @render_path.setter
    def render_path(self, val: Union[str, RenderPath]) -> None: ...

    @property
    def clustered_shading(self) -> ClusteredShadingMode:
        """Clustered shading routing mode."""
        ...
    @clustered_shading.setter
    def clustered_shading(self, val: Union[str, ClusteredShadingMode]) -> None: ...

    @property
    def clear_color(self) -> list[float]:
        """Default background color ``[r, g, b, a]`` for scenes created by this App."""
        ...
    @clear_color.setter
    def clear_color(self, val: Vec4Input) -> None: ...

    def __init__(
        self,
        title: str = "Myth Engine",
        render_path: Optional[Union[str, RenderPath]] = None,
        vsync: bool = True,
        clustered_shading: Optional[Union[str, ClusteredShadingMode]] = None,
        clear_color: Vec4Input = ...,
    ) -> None: ...
    def init(self, func: Callable[[Engine], None]) -> Callable[[Engine], None]:
        """Register an init callback. Typically used as a decorator ``@app.init``."""
        ...

    def update(
        self, func: Callable[[Engine, FrameState], None]
    ) -> Callable[[Engine, FrameState], None]:
        """Register a per-frame update callback. Typically used as ``@app.update``."""
        ...

    def run(self) -> None:
        """Run the event loop and re-raise any exception from an App callback."""
        ...

# ============================================================================
# Renderer — GUI-agnostic engine (for glfw, PySide, wxPython, …)
# ============================================================================

class Renderer:
    """Low-level, GUI-agnostic renderer.

    Drive the render loop with a native host window or an offscreen target.

    Example (GLFW on Windows)::

        import glfw, myth

        renderer = myth.Renderer(render_path=myth.RenderPath.HIGH_FIDELITY)
        glfw.init()
        glfw.window_hint(glfw.CLIENT_API, glfw.NO_API)
        win = glfw.create_window(1280, 720, "Hello", None, None)
        renderer.init_with_handle(glfw.get_win32_window(win), 1280, 720)

        scene = renderer.create_scene()
        # … build scene …

        while not glfw.window_should_close(win):
            glfw.poll_events()
            renderer.frame()

        renderer.dispose()
    """

    @property
    def render_path(self) -> str: ...
    @property
    def vsync(self) -> bool: ...
    @property
    def clustered_shading(self) -> ClusteredShadingMode: ...
    @clustered_shading.setter
    def clustered_shading(self, val: Union[str, ClusteredShadingMode]) -> None: ...

    def __init__(
        self,
        render_path: Optional[Union[str, RenderPath]] = None,
        vsync: bool = True,
        clustered_shading: Optional[Union[str, ClusteredShadingMode]] = None,
    ) -> None: ...
    def init_with_handle(
        self,
        window_handle: int,
        width: int,
        height: int,
        *,
        display_handle: Optional[int] = None,
    ) -> None:
        """Initialize GPU with a native platform window handle.

        Args:
            window_handle: Platform-specific integer:
                - **Windows**: HWND (``glfw.get_win32_window()``, ``int(widget.winId())``)
                - **macOS**: NSView pointer, on the application main thread
                - **Linux/X11**: X11 Window ID
            width: Initial framebuffer width in pixels.
            height: Initial framebuffer height in pixels.
            display_handle: Optional Xlib ``Display*`` for Linux/X11. Omit it
                to open an X11 connection to ``DISPLAY``.

        Keep the host window and any borrowed display alive through ``dispose()``.
        Native Wayland surfaces are unsupported by this method.
        """
        ...

    def resize(self, width: int, height: int) -> None:
        """Resize the output. Zero pauses rendering until a nonzero resize."""
        ...

    def update(self, dt: Optional[float] = None) -> None:
        """Advance engine state. If *dt* is None, auto-calculates from wall time."""
        ...

    def render(self) -> None:
        """Render one frame and present to the surface."""
        ...

    def frame(self, dt: Optional[float] = None) -> None:
        """Convenience: ``update()`` + ``render()`` in one call."""
        ...

    # ---- Scene and core asset management ----

    def create_scene(self) -> Scene:
        """Create a new scene and set it as the active scene."""
        ...

    def active_scene(self) -> Optional[Scene]:
        """Get the currently active scene."""
        ...

    def set_active_scene(self, scene: Scene) -> None:
        """Activate an existing scene owned by this renderer."""
        ...

    def remove_scene(self, scene: Scene) -> None:
        """Remove a scene and invalidate its handles. Removing the active scene clears it."""
        ...

    def load_scene(self, path: Union[str, PathLike[str]]) -> Scene:
        """Load and activate an editor scene for rendering.

        Relative assets are resolved from the scene file's directory. The
        scene keeps its own asset storage, and failures leave the previously
        active scene in place.
        """
        ...

    def load_texture(
        self, path: str, color_space: str = "srgb", generate_mipmaps: bool = True
    ) -> TextureHandle: ...
    def create_dynamic_texture(
        self,
        name: str,
        width: int,
        height: int,
        data: object,
        color_space: str = "srgb",
        generate_mipmaps: bool = False,
    ) -> TextureHandle: ...
    def load_hdr_texture(self, path: str) -> TextureHandle: ...
    def load_gltf(self, path: str) -> Object3D: ...

    def load_gaussian_ply(self, path: str) -> GaussianAsset:
        """Load a resident 3D Gaussian Splatting asset from PLY."""
        ...

    def load_gaussian_npz(self, path: str) -> GaussianAsset:
        """Load a resident 3D Gaussian Splatting asset from compressed NPZ."""
        ...

    def load_gaussian_spz(
        self,
        path: str,
        *,
        untagged_source_frame: str = "official_rub",
    ) -> GaussianAsset:
        """Load a resident SPZ v4 asset, optionally selecting a known untagged source convention.

        ``untagged_source_frame`` accepts ``"official_rub"`` or
        ``"splat_transform_raw_rdf"``. A concrete coordinate tag in the file
        always takes precedence.
        """
        ...

    def load_gaussian_sog(self, path: str) -> GaussianAsset:
        """Load a resident PlayCanvas / SuperSplat SOG v2 asset from a bundled SOG file."""
        ...

    def register_shader_template(self, name: str, source: str) -> None:
        """Register a named WGSL shader template on this renderer."""
        ...

    def add_fullscreen_post_pass(self, post_pass: FullscreenPostPass) -> None:
        """Add a reusable fullscreen post-process pass that runs every render."""
        ...

    def clear_fullscreen_post_passes(self) -> None:
        """Remove all registered fullscreen post-process passes."""
        ...

    # ---- Input injection ----

    def inject_key_down(self, key: str) -> None:
        """Inject a key-down event (e.g. ``"w"``, ``"Space"``, ``"Escape"``)."""
        ...

    def inject_key_up(self, key: str) -> None: ...
    def inject_mouse_move(self, x: float, y: float) -> None: ...
    def inject_mouse_down(self, button: int) -> None:
        """Inject mouse press. 0=left, 1=middle, 2=right."""
        ...
    def inject_mouse_up(self, button: int) -> None: ...
    def inject_scroll(self, dx: float, dy: float) -> None: ...

    # ---- Timing ----

    @property
    def time(self) -> float: ...
    @property
    def frame_count(self) -> int: ...
    @property
    def input(self) -> Input: ...

    # ---- Headless / Readback ----

    def init_headless(
        self,
        width: int,
        height: int,
        format: Optional[str] = None,
    ) -> None:
        """Initialize the renderer in headless (offscreen) mode.

        No window is created. An offscreen render target of the specified
        dimensions is allocated, suitable for server-side rendering and
        GPU readback.

        Args:
            width: Positive render target width in pixels.
            height: Positive render target height in pixels.
            format: Pixel format — ``'rgba8'`` (default) or ``'rgba16float'``
                / ``'rgba16'`` / ``'hdr'`` for HDR readback.

        Raises:
            ValueError: If a dimension is zero or the format is unsupported.
            RuntimeError: If initialization fails, including dimensions above the device limit.
        """
        ...

    def readback_pixels(self) -> bytes:
        """Read back the current render target as raw bytes.

        Returns tightly-packed pixel data (RGBA8 = 4 bytes/px,
        RGBA16Float = 8 bytes/px). Row order is top-to-bottom.
        """
        ...

    # ---- Expert Readback API ----

    def create_readback_stream(self, buffer_count: int = 3, max_stash_size: int = 64) -> ReadbackStream:
        """Create a :class:`ReadbackStream` for non-blocking readback.

        Args:
            buffer_count: Number of ring-buffer slots (default 3).
            max_stash_size: Maximum number of stashed frames before raising an error (default 64).
        """
        ...

    def poll_device(self) -> None:
        """Drive pending GPU callbacks without blocking.

        Call once per frame in a readback-stream loop so that frames
        become available via :meth:`ReadbackStream.try_recv`.
        """
        ...

    # ---- Simple Recording API ----

    def start_recording(self, buffer_count: int = 3, max_stash_size: int = 64) -> None:
        """Begin a recording session with an internal ring-buffer stream.

        Enables :meth:`render_and_record` / :meth:`try_pull_frame` /
        :meth:`flush_recording`.

        Args:
            buffer_count: Number of ring-buffer slots (default 3).
            max_stash_size: Maximum number of stashed frames before raising an error (default 64).

        Raises:
            RuntimeError: If a recording session is already active.
        """
        ...

    def render_and_record(self, dt: Optional[float] = None) -> None:
        """Update, render, and record one frame — all in a single call.

        Only a frame submitted by this call is enqueued and assigned a recording index.
        Pull completed frames with :meth:`try_pull_frame`.
        To record at a new size, flush this session and start another.

        Args:
            dt: Delta time in seconds. ``None`` = auto from wall clock.

        Raises:
            RuntimeError: If no session is active, no frame was submitted, or the
                output no longer matches the recording dimensions or format.
        """
        ...

    def try_pull_frame(self) -> Optional[dict]:
        """Return the next completed frame, or ``None``.

        The returned dict has:
          - ``"pixels"``: ``bytes`` — tightly-packed pixel data.
          - ``"frame_index"``: ``int`` — zero-based index.

        Raises:
            RuntimeError: If no recording session is active.
        """
        ...

    def flush_recording(self) -> list[dict]:
        """Block until all in-flight frames are received, then end the session.

        Returns all remaining frames as a list of dicts.
        """
        ...

    # ---- Lifecycle ----

    def dispose(self) -> None:
        """End any recording session and release all GPU resources."""
        ...

    def __enter__(self) -> Renderer: ...
    def __exit__(self, *args: object) -> bool: ...

# ============================================================================
# FullscreenPostPass
# ============================================================================

class FullscreenPostPass:
    """A reusable fullscreen post-process pass.

    The pass samples the current HDR scene color as ``t_input`` / ``s_input``
    and writes a new HDR scene color before the engine's built-in post-processing.

    Args:
        name: Debug/display label for the pass.
        shader_name: Named shader template key.
        shader_source: Optional inline WGSL template source. If omitted,
            ``shader_name`` must already be registered via
            :meth:`Engine.register_shader_template` or
            :meth:`Renderer.register_shader_template`.
        enabled: Whether the pass is active.
    """

    @property
    def name(self) -> str: ...
    @property
    def shader_name(self) -> str: ...
    enabled: bool

    def __init__(
        self,
        name: str,
        shader_name: str,
        shader_source: Optional[str] = None,
        enabled: bool = True,
    ) -> None: ...

# ============================================================================
# ReadbackStream — Expert-mode non-blocking GPU→CPU readback
# ============================================================================

class ReadbackStream:
    """High-throughput GPU→CPU readback stream.

    Created via :meth:`Renderer.create_readback_stream`. Use
    :meth:`try_submit` for real-time streaming (frame drops OK) or
    :meth:`submit_blocking` for offline recording (zero frame loss).
    Each stream matches the output size and pixel format at creation. If the
    output changes, flush pending frames and create a new stream.

    Example (real-time)::

        stream = renderer.create_readback_stream(buffer_count=3)
        buf = bytearray(stream.frame_byte_size)
        for _ in range(100):
            renderer.update()
            renderer.render()
            stream.try_submit(renderer)
            renderer.poll_device()
            idx = stream.try_recv_into(buf)
            if idx is not None:
                process(idx, buf)
        for frame in stream.flush(renderer):
            process(frame["pixels"])

    Example (offline — zero frame loss)::

        stream = renderer.create_readback_stream(buffer_count=3)
        buf = bytearray(stream.frame_byte_size)
        for _ in range(100):
            renderer.update()
            renderer.render()
            stream.submit_blocking(renderer)
            renderer.poll_device()
            idx = stream.try_recv_into(buf)
            if idx is not None:
                process(idx, buf)
        for frame in stream.flush(renderer):
            process(frame["pixels"])
    """

    @property
    def buffer_count(self) -> int:
        """Number of ring-buffer slots."""
        ...

    @property
    def frames_submitted(self) -> int:
        """Total frames submitted so far."""
        ...

    @property
    def dimensions(self) -> tuple[int, int]:
        """Render target dimensions as ``(width, height)``."""
        ...

    @property
    def frame_byte_size(self) -> int:
        """Expected byte size of one tightly-packed frame.

        Use this to pre-allocate a ``bytearray`` for :meth:`try_recv_into`.
        """
        ...

    def try_submit(self, renderer: Renderer) -> None:
        """Submit a non-blocking copy from the headless texture.

        Args:
            renderer: The :class:`Renderer` that owns the headless texture.

        Raises:
            RuntimeError: If the ring buffer is full or the source differs in size or format.
        """
        ...

    def submit_blocking(self, renderer: Renderer) -> None:
        """Submit a copy, blocking when the ring buffer is full.

        The GIL is released during the blocking wait so other threads
        can proceed. Completed frames are stashed internally.

        Args:
            renderer: The :class:`Renderer` that owns the headless texture.

        Raises:
            RuntimeError: If the source differs in size or format, or the stash reaches
                the ``max_stash_size`` passed to ``Renderer.create_readback_stream()``.
        """
        ...

    def try_recv(self) -> Optional[dict]:
        """Return the next ready frame as ``dict``, or ``None``.

        The returned dict has:
          - ``"pixels"``: ``bytes`` — tightly-packed pixel data.
          - ``"frame_index"``: ``int`` — zero-based index.
        """
        ...

    def try_recv_into(self, buffer: bytearray) -> Optional[int]:
        """Zero-allocation receive into a pre-allocated ``bytearray``.

        The buffer is automatically resized to :attr:`frame_byte_size`
        on the first successful call.

        Args:
            buffer: A writable ``bytearray``.

        Returns:
            The zero-based frame index, or ``None`` if no frame is ready.
        """
        ...

    def flush(self, renderer: Renderer) -> list[dict]:
        """Block until all in-flight frames are returned.

        The GIL is released during the blocking GPU poll.

        Args:
            renderer: The :class:`Renderer` that owns the GPU device.

        Returns:
            List of frame dicts with ``"pixels"`` and ``"frame_index"``.
        """
        ...

# ============================================================================
# Engine
# ============================================================================

class Engine:
    """Engine context, available inside ``@app.init`` and ``@app.update`` callbacks."""

    @property
    def time(self) -> float:
        """Total elapsed time since start (seconds)."""
        ...

    @property
    def frame_count(self) -> int:
        """Total number of frames rendered."""
        ...

    @property
    def input(self) -> Input:
        """Read-only input state proxy."""
        ...

    def create_scene(self) -> Scene:
        """Create a new scene and set it as the active scene."""
        ...

    def active_scene(self) -> Optional[Scene]:
        """Get the currently active scene, or ``None`` if none exists."""
        ...

    def set_active_scene(self, scene: Scene) -> None:
        """Activate an existing scene owned by this engine."""
        ...

    def remove_scene(self, scene: Scene) -> None:
        """Remove a scene and invalidate its handles. Removing the active scene clears it."""
        ...

    def load_texture(
        self,
        path: str,
        color_space: str = "srgb",
        generate_mipmaps: bool = True,
    ) -> TextureHandle:
        """Load a 2D texture from a file path.

        Args:
            path: File path to the texture image.
            color_space: ``'srgb'`` or ``'linear'``.
            generate_mipmaps: Whether to generate mip maps.
        """
        ...

    def load_hdr_texture(self, path: str) -> TextureHandle:
        """Load an HDR environment texture (e.g. ``.hdr`` files)."""
        ...

    def create_dynamic_texture(
        self,
        name: str,
        width: int,
        height: int,
        data: object,
        color_space: str = "srgb",
        generate_mipmaps: bool = False,
    ) -> TextureHandle:
        """Create a dynamic RGBA8 texture backed by a reusable CPU buffer.

        Args:
            name: Debug label for the texture asset.
            width: Texture width in pixels.
            height: Texture height in pixels.
            data: Any C-contiguous ``uint8`` buffer, such as ``bytes``,
                ``bytearray``, ``memoryview``, or ``numpy.ndarray``.
            color_space: ``'srgb'`` or ``'linear'``.
            generate_mipmaps: Whether to regenerate mipmaps after updates.
        """
        ...

    def load_gltf(self, path: str) -> Object3D:
        """Load a glTF/GLB model and instantiate it in the active scene.

        Returns the root ``Object3D`` node of the loaded model.
        """
        ...

    def register_shader_template(self, name: str, source: str) -> None:
        """Register a named WGSL shader template on the active renderer."""
        ...

    def add_fullscreen_post_pass(self, post_pass: FullscreenPostPass) -> None:
        """Add a reusable fullscreen post-process pass to the ``App`` render loop."""
        ...

    def clear_fullscreen_post_passes(self) -> None:
        """Remove all fullscreen post-process passes registered for the current ``App``."""
        ...

    def load_gaussian_ply(self, path: str) -> GaussianAsset:
        """Load a ``.ply`` file containing 3D Gaussian Splatting data."""
        ...

    def load_gaussian_npz(self, path: str) -> GaussianAsset:
        """Load a compressed ``.npz`` file containing 3D Gaussian Splatting data."""
        ...

    def load_gaussian_spz(
        self,
        path: str,
        *,
        untagged_source_frame: str = "official_rub",
    ) -> GaussianAsset:
        """Load SPZ v4 data, optionally selecting a known untagged source convention.

        ``untagged_source_frame`` accepts ``"official_rub"`` or
        ``"splat_transform_raw_rdf"``. A concrete coordinate tag in the file
        always takes precedence.
        """
        ...

    def load_gaussian_sog(self, path: str) -> GaussianAsset:
        """Load a bundled PlayCanvas / SuperSplat SOG v2 ``.sog`` asset."""
        ...

    def set_title(self, title: str) -> None:
        """Set the window title (only works when using ``App``)."""
        ...

# ============================================================================
# Scene
# ============================================================================

class Scene:
    """A scene that holds objects, lights, cameras, and environment settings.

    Obtained via ``engine.create_scene()``, ``renderer.create_scene()`` or
    ``renderer.load_scene()``.
    """

    active_camera: Optional[Object3D]
    """The active camera node. Assign ``None`` to clear the selection."""

    def create_node(self, name: Optional[str] = None) -> Object3D:
        """Create an empty root node, for example to group objects under one transform."""
        ...

    def remove_node(self, node: Object3D) -> None:
        """Remove a node and its descendants. Clear the active camera if deleted."""
        ...

    def add_mesh(
        self,
        geometry: Union[BoxGeometry, SphereGeometry, PlaneGeometry, Geometry],
        material: Union[UnlitMaterial, PhongMaterial, PhysicalMaterial, ShaderMaterial],
    ) -> Object3D:
        """Add a mesh to the scene.

        Args:
            geometry: A geometry object (BoxGeometry, SphereGeometry, etc.)
            material: A material object (UnlitMaterial, PhongMaterial, etc.)

        Returns:
            An Object3D handle for the created mesh node.
        """
        ...

    def add_camera(
        self,
        camera: Union[PerspectiveCamera, OrthographicCamera],
    ) -> Object3D:
        """Add a camera to the scene.

        Returns an Object3D node handle. Set ``scene.active_camera = node``
        to render from it.
        """
        ...

    def add_light(
        self,
        light: Union[DirectionalLight, PointLight, SpotLight, RectAreaLight],
    ) -> Object3D:
        """Add a light to the scene.

        Returns an Object3D node for the light (position it with ``.position``).
        """
        ...

    def add_gaussian_asset(self, name: str, asset: GaussianAsset) -> Object3D:
        """Add a Gaussian splatting asset to the scene.

        Returns an Object3D handle for positioning the asset.
        """
        ...

    def attach(self, child: Object3D, parent: Object3D) -> None:
        """Attach a child node to a parent node in the scene hierarchy."""
        ...

    def find_node_by_name(self, name: str) -> Optional[Object3D]:
        """Find a node by name. Returns ``None`` if not found."""
        ...

    # ---- Background & Environment ----

    def set_background_color(self, r: float, g: float, b: float) -> None:
        """Set the background to a solid color (components in 0..1)."""
        ...

    def set_environment_map(self, tex: TextureHandle) -> None:
        """Set the environment map for image-based lighting (IBL) and skybox."""
        ...

    def set_environment_intensity(self, intensity: float) -> None:
        """Set the intensity of environment lighting."""
        ...

    def set_ambient_light(self, r: float, g: float, b: float) -> None:
        """Set the ambient light color for environment lighting."""
        ...

    # ---- Post-processing ----

    def set_bloom_enabled(self, enabled: bool) -> None:
        """Enable or disable bloom."""
        ...

    def set_bloom_strength(self, strength: float) -> None:
        """Set bloom strength (e.g. 0.04)."""
        ...

    def set_bloom_radius(self, radius: float) -> None:
        """Set bloom radius (e.g. 0.005)."""
        ...

    def set_ssao_enabled(self, enabled: bool) -> None:
        """Enable or disable Screen-Space Ambient Occlusion."""
        ...

    def set_ssao_radius(self, radius: float) -> None:
        """Set SSAO sampling radius."""
        ...

    def set_ssao_bias(self, bias: float) -> None:
        """Set SSAO bias."""
        ...

    def set_ssao_intensity(self, intensity: float) -> None:
        """Set SSAO intensity."""
        ...

    def set_ssgi(
        self,
        enabled: bool,
        quality: Optional[str] = None,
        intensity: Optional[float] = None,
        max_distance: Optional[float] = None,
        thickness: Optional[float] = None,
    ) -> None:
        """Enable/disable Screen-Space Global Illumination with optional core tuning.

        Supported quality strings: ``'low'``, ``'medium'``, ``'high'``, ``'ultra'``, ``'custom'``.
        """
        ...

    def set_ssgi_enabled(self, enabled: bool) -> None:
        """Enable or disable Screen-Space Global Illumination."""
        ...

    def set_ssgi_quality(self, quality: str) -> None:
        """Set the SSGI quality preset.

        Supported values: ``'low'``, ``'medium'``, ``'high'``, ``'ultra'``, ``'custom'``.
        """
        ...

    def set_ssgi_intensity(self, intensity: float) -> None:
        """Set SSGI indirect lighting intensity."""
        ...

    def set_ssgi_max_distance(self, max_distance: float) -> None:
        """Set the maximum SSGI trace distance."""
        ...

    def set_ssgi_thickness(self, thickness: float) -> None:
        """Set the SSGI thickness rejection value."""
        ...

    def set_ssgi_max_steps(self, max_steps: int) -> None:
        """Set the SSGI trace step budget."""
        ...

    def set_ssgi_atrous_passes(self, passes: int) -> None:
        """Set the number of SSGI A-Trous denoiser passes."""
        ...

    def set_ssr(
        self,
        enabled: bool,
        quality: Optional[str] = None,
        intensity: Optional[float] = None,
        max_distance: Optional[float] = None,
        thickness: Optional[float] = None,
        spatial_radius: Optional[int] = None,
    ) -> None:
        """Enable/disable Screen-Space Reflections with optional core tuning.

        Supported quality strings: ``'low'``, ``'medium'``, ``'high'``, ``'ultra'``, ``'custom'``.
        """
        ...

    def set_ssr_enabled(self, enabled: bool) -> None:
        """Enable or disable Screen-Space Reflections."""
        ...

    def set_ssr_quality(self, quality: str) -> None:
        """Set the SSR quality preset.

        Supported values: ``'low'``, ``'medium'``, ``'high'``, ``'ultra'``, ``'custom'``.
        """
        ...

    def set_ssr_intensity(self, intensity: float) -> None:
        """Set SSR reflection intensity."""
        ...

    def set_ssr_max_distance(self, max_distance: float) -> None:
        """Set the maximum SSR trace distance."""
        ...

    def set_ssr_thickness(self, thickness: float) -> None:
        """Set the SSR thickness rejection value."""
        ...

    def set_ssr_max_steps(self, max_steps: int) -> None:
        """Set the SSR trace step budget."""
        ...

    def set_ssr_spatial_radius(self, radius: int) -> None:
        """Set the SSR spatial cleanup radius."""
        ...

    def set_tone_mapping_mode(self, mode: str) -> None:
        """Set the tone mapping mode.

        Supported modes: ``'linear'``, ``'neutral'``, ``'reinhard'``,
        ``'cineon'``, ``'aces'`` / ``'aces_filmic'``, ``'agx'`` / ``'agx_punchy'``.
        """
        ...

    def set_tone_mapping(self, mode: str, exposure: Optional[float] = None, gamma: Optional[float] = None) -> None:
        """Set tone mapping mode with optional exposure and gamma.

        This is a convenience combining ``set_tone_mapping_mode`` and
        optional exposure and gamma.

        Args:
            mode: One of ``'linear'``, ``'neutral'``, ``'reinhard'``,
                  ``'cineon'``, ``'aces'``, ``'agx'``, ``'agx_punchy'``.
            exposure: Exposure value.
            gamma: Gamma value.
        """
        ...

    def set_bloom(
        self,
        enabled: bool,
        strength: Optional[float] = None,
        radius: Optional[float] = None,
    ) -> None:
        """Enable/disable bloom with optional strength and radius.

        Args:
            enabled: Whether bloom is enabled.
            strength: Bloom strength (e.g. 0.04).
            radius: Bloom radius (e.g. 0.005).
        """
        ...

    # ---- Animation ----

    def play_animation(self, node: Object3D, name: str) -> None:
        """Play a named animation clip on a node."""
        ...

    def play_if_any_animation(self, node: Object3D) -> None:
        """Play any available animation on a node (simple convenience)."""
        ...

    def play_any_animation(self, node: Object3D) -> None:
        """Alias for ``play_if_any_animation``."""
        ...

    def list_animations(self, node: Object3D) -> list[str]:
        """List animation clip names available on a node."""
        ...

    def get_animation_mixer(self, node: Object3D) -> Optional[AnimationMixer]:
        """Get the animation mixer for a node (for advanced control)."""
        ...

# ============================================================================
# Object3D
# ============================================================================

# ============================================================================
# Component Proxy Types
# ============================================================================

# --- Camera Components ---

class PerspectiveCameraComponent:
    """Runtime proxy for a perspective camera attached to a scene node.

    Obtained via ``node.camera`` when the node carries a perspective camera.
    """

    fov: float
    """Vertical field of view in degrees."""
    aspect: float
    """Width / height aspect ratio."""
    near: float
    """Near clipping plane distance."""
    far: float
    """Range hint for renderer effects. The perspective projection has no finite far plane."""
    antialiasing: AntiAliasing
    """Anti-aliasing configuration."""

class OrthographicCameraComponent:
    """Runtime proxy for an orthographic camera attached to a scene node.

    Obtained via ``node.camera`` when the node carries an orthographic camera.
    """

    size: float
    """Orthographic view half-height."""
    near: float
    """Near clipping plane distance."""
    far: float
    """Far clipping plane distance."""
    antialiasing: AntiAliasing
    """Anti-aliasing configuration."""

AnyCameraComponent = Union[PerspectiveCameraComponent, OrthographicCameraComponent]
"""Union of all camera component proxy types."""

# --- Light Components ---

class DirectionalLightComponent:
    """Runtime proxy for a directional light attached to a scene node.

    Obtained via ``node.light`` when the node carries a directional light.
    """

    @property
    def color(self) -> list[float]:
        """Light color as ``[r, g, b]``."""
        ...
    @color.setter
    def color(self, val: ColorInput) -> None: ...

    @property
    def shadow(self) -> ShadowConfig:
        """Independent snapshot; assign the edited config back to apply changes."""
        ...
    @shadow.setter
    def shadow(self, value: Optional[ShadowConfig]) -> None:
        """None resets defaults. Use cast_shadows=False to disable shadows."""
        ...

    intensity: float
    """Light intensity in lux."""
    cast_shadows: bool
    """Whether this light casts shadows."""

class PointLightComponent:
    """Runtime proxy for a point light attached to a scene node.

    Obtained via ``node.light`` when the node carries a point light.
    """

    @property
    def color(self) -> list[float]:
        """Light color as ``[r, g, b]``."""
        ...
    @color.setter
    def color(self, val: ColorInput) -> None: ...

    @property
    def shadow(self) -> ShadowConfig:
        """Independent snapshot; assign the edited config back to apply changes."""
        ...
    @shadow.setter
    def shadow(self, value: Optional[ShadowConfig]) -> None:
        """None resets defaults. Use cast_shadows=False to disable shadows."""
        ...

    intensity: float
    """Light intensity in candela."""
    range: float
    """Maximum effective range (0 = infinite)."""
    cast_shadows: bool
    """Whether this light casts shadows."""

class SpotLightComponent:
    """Runtime proxy for a spot light attached to a scene node.

    Obtained via ``node.light`` when the node carries a spot light.
    """

    @property
    def color(self) -> list[float]:
        """Light color as ``[r, g, b]``."""
        ...
    @color.setter
    def color(self, val: ColorInput) -> None: ...

    @property
    def shadow(self) -> ShadowConfig:
        """Independent snapshot; assign the edited config back to apply changes."""
        ...
    @shadow.setter
    def shadow(self, value: Optional[ShadowConfig]) -> None:
        """None resets defaults. Use cast_shadows=False to disable shadows."""
        ...

    intensity: float
    """Light intensity in candela."""
    range: float
    """Maximum effective range."""
    inner_cone: float
    """Inner cone angle in radians."""
    outer_cone: float
    """Outer cone angle in radians."""
    cast_shadows: bool
    """Whether this light casts shadows."""

class RectAreaLightComponent:
    """Runtime proxy for a rectangular area light, obtained via ``node.light``.

    The local XY panel faces -Z. Node scaling affects its dimensions but not
    its world-space range. Invalid dimensions/range/intensity disable lighting.
    """

    @property
    def color(self) -> list[float]:
        """Linear light color as ``[r, g, b]``."""
        ...
    @color.setter
    def color(self, val: Sequence[float]) -> None: ...

    @property
    def shadow(self) -> ShadowConfig:
        """Independent snapshot; assign the edited config back to apply changes."""
        ...
    @shadow.setter
    def shadow(self, value: Optional[ShadowConfig]) -> None:
        """None resets defaults. Use cast_shadows=False to disable shadows."""
        ...

    intensity: float
    """Emitted surface radiance multiplier, not total emitted power."""
    width: float
    """Full local-space width; must be finite and positive."""
    height: float
    """Full local-space height; must be finite and positive."""
    range: float
    """Finite positive world-space cutoff from the nearest panel point."""

    cast_shadows: bool
    """Opt-in approximate CPU area shadows (default False)."""

AnyLightComponent = Union[
    DirectionalLightComponent, PointLightComponent, SpotLightComponent,
    RectAreaLightComponent,
]
"""Union of all light component proxy types."""

# --- Mesh Component ---

class MeshComponent:
    """Runtime proxy for a mesh component attached to a scene node.

    Obtained via ``node.mesh``.
    """

    visible: bool
    """Whether this mesh is visible."""
    cast_shadows: bool
    """Whether this mesh casts shadows."""
    receive_shadows: bool
    """Whether this mesh receives shadows."""
    render_order: int
    """Draw order override."""
    morph_target_influences: Sequence[float]
    """List of morph target influences (0..1)."""

# ============================================================================
# Object3D
# ============================================================================

class Object3D:
    """A 3D object (node) in the scene.

    Provides transform controls and component proxy accessors for camera,
    light, and mesh data attached to this node.
    """

    @property
    def position(self) -> list[float]:
        """Position as ``[x, y, z]``."""
        ...

    @position.setter
    def position(self, val: Vec3Input) -> None: ...
    @property
    def rotation(self) -> list[float]:
        """Euler rotation in radians as ``[x, y, z]`` (XYZ order)."""
        ...

    @rotation.setter
    def rotation(self, val: Vec3Input) -> None: ...
    @property
    def scale(self) -> list[float]:
        """Scale as ``[x, y, z]``."""
        ...

    @scale.setter
    def scale(self, val: Vec3Input) -> None: ...

    visible: bool
    """Whether this object is visible."""

    cast_shadows: bool
    """Whether this mesh casts shadows (only meaningful for mesh nodes)."""

    receive_shadows: bool
    """Whether this mesh receives shadows (only meaningful for mesh nodes)."""

    name: Optional[str]
    """Node name."""

    @property
    def rotation_euler(self) -> list[float]:
        """Euler rotation in degrees as ``[x, y, z]`` (XYZ order)."""
        ...

    @rotation_euler.setter
    def rotation_euler(self, val: Vec3Input) -> None: ...
    def set_uniform_scale(self, s: float) -> None:
        """Set uniform scale (same value for x, y, z)."""
        ...

    def rotate_x(self, angle: float) -> None:
        """Rotate around the local X axis by ``angle`` radians."""
        ...

    def rotate_y(self, angle: float) -> None:
        """Rotate around the local Y axis by ``angle`` radians."""
        ...

    def rotate_z(self, angle: float) -> None:
        """Rotate around the local Z axis by ``angle`` radians."""
        ...

    def rotate_world_x(self, angle: float) -> None:
        """Rotate around the **world** X axis by ``angle`` radians."""
        ...

    def rotate_world_y(self, angle: float) -> None:
        """Rotate around the **world** Y axis by ``angle`` radians."""
        ...

    def rotate_world_z(self, angle: float) -> None:
        """Rotate around the **world** Z axis by ``angle`` radians."""
        ...

    def look_at(self, target: Vec3Input) -> None:
        """Rotate this node to face a world-space target position."""
        ...

    # ---- Component Proxies ----

    @property
    def light(self) -> Optional[AnyLightComponent]:
        """Access the light component on this node.

        Returns a typed proxy (``DirectionalLightComponent``,
        ``PointLightComponent``, ``SpotLightComponent``, or
        ``RectAreaLightComponent``) depending
        on the light kind, or ``None`` if this node has no light.
        """
        ...

    @property
    def camera(self) -> Optional[AnyCameraComponent]:
        """Access the camera component on this node.

        Returns a typed proxy (``PerspectiveCameraComponent`` or
        ``OrthographicCameraComponent``) depending on the projection
        type, or ``None`` if this node has no camera.
        """
        ...

    @property
    def mesh(self) -> Optional[MeshComponent]:
        """Access the mesh component on this node.

        Returns a ``MeshComponent`` proxy, or ``None`` if this node
        has no mesh.
        """
        ...

# ============================================================================
# FrameState
# ============================================================================

class FrameState:
    """Per-frame state information, passed to the ``@app.update`` callback."""

    @property
    def delta_time(self) -> float:
        """Time elapsed since last frame (seconds)."""
        ...

    @property
    def elapsed(self) -> float:
        """Total time since application start (seconds)."""
        ...

    @property
    def frame_count(self) -> int:
        """Total frame count since start."""
        ...

    @property
    def dt(self) -> float:
        """Alias for ``delta_time``."""
        ...

    @property
    def time(self) -> float:
        """Alias for ``elapsed``."""
        ...

# ============================================================================
# Geometry
# ============================================================================

class BoxGeometry:
    """A box (cuboid) geometry.

    Args:
        width: Width along X axis.
        height: Height along Y axis.
        depth: Depth along Z axis.
    """

    width: float
    height: float
    depth: float

    def __init__(
        self, width: float = 1.0, height: float = 1.0, depth: float = 1.0
    ) -> None: ...

class SphereGeometry:
    """A sphere geometry.

    Args:
        radius: Sphere radius.
        width_segments: Horizontal segments.
        height_segments: Vertical segments.
    """

    radius: float
    width_segments: int
    height_segments: int

    def __init__(
        self,
        radius: float = 1.0,
        width_segments: int = 32,
        height_segments: int = 16,
    ) -> None: ...

class PlaneGeometry:
    """A plane geometry.

    Args:
        width: Width along X axis.
        height: Height along Z axis.
    """

    width: float
    height: float

    def __init__(self, width: float = 1.0, height: float = 1.0) -> None: ...

class CylinderGeometry:
    """A cylinder geometry.

    Args:
        radius: Radius for the top and bottom caps.
        height: Height along Y axis.
        radial_segments: Number of radial segments.
        height_segments: Number of vertical segments.
        open_ended: Whether to omit the caps.
    """

    radius: float
    height: float
    radial_segments: int
    height_segments: int
    open_ended: bool

    def __init__(
        self,
        radius: float = 1.0,
        height: float = 1.0,
        radial_segments: int = 32,
        height_segments: int = 1,
        open_ended: bool = False,
    ) -> None: ...

class ConeGeometry:
    """A cone geometry.

    Args:
        radius: Base radius.
        height: Height along Y axis.
        radial_segments: Number of radial segments.
        height_segments: Number of vertical segments.
        open_ended: Whether to omit the bottom cap.
    """

    radius: float
    height: float
    radial_segments: int
    height_segments: int
    open_ended: bool

    def __init__(
        self,
        radius: float = 1.0,
        height: float = 1.0,
        radial_segments: int = 32,
        height_segments: int = 1,
        open_ended: bool = False,
    ) -> None: ...

class TorusGeometry:
    """A torus geometry.

    Args:
        radius: Major radius from torus center to tube center.
        tube: Tube radius.
        radial_segments: Segments around the tube cross-section.
        tubular_segments: Segments around the main ring.
    """

    radius: float
    tube: float
    radial_segments: int
    tubular_segments: int

    def __init__(
        self,
        radius: float = 1.0,
        tube: float = 0.4,
        radial_segments: int = 16,
        tubular_segments: int = 32,
    ) -> None: ...

class Geometry:
    """A custom geometry built from raw vertex data.

    Example::

        geo = myth.Geometry()
        geo.set_positions([0, 0, 0, 1, 0, 0, 0, 1, 0])
        geo.set_indices([0, 1, 2])
    """

    def __init__(self) -> None: ...
    def set_positions(self, data: list[float]) -> None:
        """Set vertex positions as a flat list ``[x0, y0, z0, x1, y1, z1, ...]``."""
        ...

    def set_normals(self, data: list[float]) -> None:
        """Set vertex normals as a flat list ``[nx0, ny0, nz0, ...]``."""
        ...

    def set_uvs(self, data: list[float]) -> None:
        """Set UV coordinates as a flat list ``[u0, v0, u1, v1, ...]``."""
        ...

    def set_indices(self, data: list[int]) -> None:
        """Set triangle index buffer."""
        ...

# ============================================================================
# Materials
# ============================================================================

class ShaderMaterial:
    """A custom shader-driven material for advanced mesh effects.

    In ``shader_mode='body'``, ``shader_source`` is interpreted as a material
    body and runs inside the engine's standard geometry material template.
    In ``shader_mode='template'``, ``shader_source`` is treated as a full WGSL
    template. If ``shader_source`` is omitted, ``shader_name`` must refer to a
    previously registered full template.

    The generated material uniform block exposes these fields:

    - ``u_material.base_color``
    - ``u_material.accent_color``
    - ``u_material.edge_color``
    - ``u_material.emissive_color``
    - ``u_material.opacity``
    - ``u_material.alpha_test``
    - ``u_material.params0`` .. ``u_material.params3``
    - ``u_material.map_transform``

    Optional texture bindings:

    - ``t_map``
    - ``s_map``

    Args:
        shader_name: Template key or logical shader name.
        shader_source: Optional inline WGSL source.
        shader_mode: ``'body'`` or ``'template'``.
        base_color: Initial RGBA or RGB color.
        opacity: Initial opacity.
        side: Face culling mode.
        alpha_mode: Transparency mode.
        depth_write: Whether to write depth.
        depth_test: Whether to test depth.
    """

    @property
    def shader_name(self) -> str: ...
    @property
    def shader_mode(self) -> str: ...
    @property
    def base_color(self) -> list[float]: ...
    @base_color.setter
    def base_color(self, value: ColorInput) -> None: ...
    @property
    def accent_color(self) -> list[float]: ...
    @accent_color.setter
    def accent_color(self, value: ColorInput) -> None: ...
    @property
    def edge_color(self) -> list[float]: ...
    @edge_color.setter
    def edge_color(self, value: ColorInput) -> None: ...
    @property
    def emissive_color(self) -> list[float]: ...
    @emissive_color.setter
    def emissive_color(self, value: ColorInput) -> None: ...

    opacity: float
    alpha_test: float
    params0: list[float]
    params1: list[float]
    params2: list[float]
    params3: list[float]
    side: str
    alpha_mode: str
    depth_write: bool
    depth_test: bool

    def __init__(
        self,
        shader_name: str,
        shader_source: Optional[str] = None,
        shader_mode: str = "body",
        base_color: Optional[ColorInput] = None,
        opacity: float = 1.0,
        side: str = "front",
        alpha_mode: str = "opaque",
        depth_write: bool = True,
        depth_test: bool = True,
    ) -> None: ...

    @overload
    def set_map(self, tex: TextureHandle) -> None:
        """Set the optional color texture used as ``t_map`` / ``s_map``."""
        ...
    @overload
    def set_map(self, *, texture: TextureHandle) -> None: ...

    def clear_map(self) -> None:
        """Remove the optional ``map`` texture binding."""
        ...

class UnlitMaterial:
    """An unlit material with flat color.

    Args:
        color: Color — hex string ``'#ff0000'``, ``[r, g, b]`` list, or ``(r, g, b)`` tuple.
        opacity: Opacity (0.0–1.0).
        side: Face culling — ``'front'``, ``'back'``, or ``'double'``.
    """

    color: list[float]
    """Diffuse color as ``[r, g, b]``. Can be set with ``[r, g, b]``, ``(r, g, b)``, or hex string."""
    opacity: float
    """Opacity (0.0–1.0)."""

    def __init__(
        self,
        color: ColorInput = "#ffffff",
        opacity: float = 1.0,
        side: str = "front",
    ) -> None: ...
    def set_map(self, tex: TextureHandle) -> None:
        """Set the color (diffuse) texture map."""
        ...

class PhongMaterial:
    """A Blinn-Phong material with specular highlights.

    Args:
        color: Diffuse color — hex string, ``[r, g, b]`` list, or ``(r, g, b)`` tuple.
        specular: Specular color.
        emissive: Emissive color.
        shininess: Specular exponent.
        emissive_intensity: Emissive intensity multiplier.
        opacity: Opacity.
        side: Face culling.
        alpha_mode: Alpha blending mode.
        depth_write: Whether to write to depth buffer.
    """

    color: list[float]
    specular: list[float]
    """Specular highlight color as ``[r, g, b]``."""
    emissive: list[float]
    """Emissive color as ``[r, g, b]``."""
    emissive_intensity: float
    """Emissive intensity multiplier."""
    shininess: float
    opacity: float
    alpha_mode: str
    """Alpha blending mode: ``'opaque'``, ``'blend'``, or ``'mask'``."""
    depth_write: bool
    """Whether this material writes to the depth buffer."""

    def __init__(
        self,
        color: ColorInput = "#ffffff",
        specular: ColorInput = "#111111",
        emissive: ColorInput = "#000000",
        shininess: float = 30.0,
        emissive_intensity: float = 1.0,
        opacity: float = 1.0,
        side: str = "front",
        alpha_mode: str = "opaque",
        depth_write: bool = True,
    ) -> None: ...
    def set_map(self, tex: TextureHandle) -> None:
        """Set the diffuse texture map."""
        ...

    def set_normal_map(
        self, tex: TextureHandle, scale: Optional[list[float]] = None
    ) -> None:
        """Set the normal map with optional scale ``[sx, sy]`` or ``[s]`` (default ``[1, 1]``)."""
        ...

    def set_specular_map(self, tex: TextureHandle) -> None:
        """Set the specular highlight texture map."""
        ...

    def set_emissive_map(self, tex: TextureHandle) -> None:
        """Set the emissive texture map."""
        ...

class PhysicalMaterial:
    """A PBR metallic-roughness material.

    Args:
        color: Base color — hex string, ``[r, g, b]`` list, or ``(r, g, b)`` tuple.
        metalness: Metalness factor (0.0–1.0).
        roughness: Roughness factor (0.0–1.0).
        emissive: Emissive color — hex string, ``[r, g, b]`` list, or ``(r, g, b)`` tuple.
        emissive_intensity: Emissive intensity multiplier.
        opacity: Opacity.
        side: Face culling.
    """

    color: list[float]
    """Base color as ``[r, g, b]``."""
    metalness: float
    roughness: float
    emissive_intensity: float
    opacity: float
    clearcoat: float
    clearcoat_roughness: float
    transmission: float
    ior: float

    def __init__(
        self,
        color: ColorInput = "#ffffff",
        metalness: float = 0.0,
        roughness: float = 0.5,
        emissive: ColorInput = "#000000",
        emissive_intensity: float = 1.0,
        opacity: float = 1.0,
        side: str = "front",
        alpha_mode: str = "opaque",
        depth_write: bool = True,
    ) -> None: ...

    alpha_mode: str
    """Alpha blending mode: ``'opaque'``, ``'blend'``, or ``'mask'``."""
    depth_write: bool
    """Whether this material writes to the depth buffer."""

    def set_map(self, tex: TextureHandle) -> None:
        """Set the base color texture map."""
        ...

    def set_normal_map(self, tex: TextureHandle, scale: Optional[float] = None) -> None:
        """Set the normal map with optional scale."""
        ...

    def set_roughness_map(self, tex: TextureHandle) -> None:
        """Set the roughness texture map."""
        ...

    def set_metalness_map(self, tex: TextureHandle) -> None:
        """Set the metalness texture map."""
        ...

    def set_emissive_map(self, tex: TextureHandle) -> None:
        """Set the emissive texture map."""
        ...

    def set_ao_map(self, tex: TextureHandle) -> None:
        """Set the ambient occlusion texture map."""
        ...

# ============================================================================
# Camera
# ============================================================================

class AntiAliasing:
    """Anti-aliasing configuration modes."""

    @staticmethod
    def none() -> AntiAliasing:
        """No anti-aliasing. Maximum performance."""
        ...

    @staticmethod
    def msaa(samples: int = 4) -> AntiAliasing:
        """Hardware multi-sampling.

        Args:
            samples: Number of samples (e.g., 2, 4, 8). Default is 4.
        """
        ...

    @staticmethod
    def fxaa(quality: Optional[str] = None) -> AntiAliasing:
        """FXAA only. Good for low-end / Web targets.

        Args:
            quality: 'low', 'medium', 'high', or 'extreme'. Defaults to 'medium'.
        """
        ...

    @staticmethod
    def msaa_fxaa(samples: int = 4, quality: Optional[str] = None) -> AntiAliasing:
        """MSAA + FXAA. Best static image quality with zero temporal ghosting."""
        ...

    @staticmethod
    def taa(
        feedback_weight: float = 0.9, sharpen_intensity: float = 0.5
    ) -> AntiAliasing:
        """Temporal Anti-Aliasing (Recommended for PBR).

        Args:
            feedback_weight: History frame blend weight (0.0 - 1.0).
                Higher values produce smoother results but increase ghosting.
            sharpen_intensity: Contrast Adaptive Sharpening intensity (0.0 - 1.0).
        """
        ...

    @staticmethod
    def taa_fxaa(
        feedback_weight: float = 0.9,
        sharpen_intensity: float = 0.5,
        quality: Optional[str] = None,
    ) -> AntiAliasing:
        """TAA + FXAA. TAA handles temporal aliasing, FXAA provides extra smoothing."""
        ...

class PerspectiveCamera:
    """A perspective projection camera.

    Args:
        fov: Vertical field of view in degrees.
        near: Near clipping plane distance.
        far: Legacy parameter retained for compatibility. The perspective
            projection uses an infinite far plane.
        aspect: Width / height aspect ratio. ``0`` (default) = auto-detect from renderer size.
        position: Initial camera position ``[x, y, z]``.
    """

    fov: float
    aspect: float
    near: float
    far: float
    anti_aliasing: AntiAliasing
    antialiasing: AntiAliasing

    @property
    def position(self) -> list[float]: ...
    @position.setter
    def position(self, val: Vec3Input) -> None: ...

    def __init__(
        self,
        fov: float = 60.0,
        near: float = 0.1,
        far: float = 1000.0,
        aspect: float = 0.0,
        position: Vec3Input = ...,
        anti_aliasing: Optional[AntiAliasing] = None,
    ) -> None: ...

class OrthographicCamera:
    """An orthographic projection camera.

    Args:
        size: Orthographic view half-height.
        near: Near clipping plane distance.
        far: Far clipping plane distance.
        position: Initial camera position ``[x, y, z]``.
    """

    size: float
    near: float
    far: float
    anti_aliasing: AntiAliasing
    antialiasing: AntiAliasing

    @property
    def position(self) -> list[float]: ...
    @position.setter
    def position(self, val: Vec3Input) -> None: ...

    def __init__(
        self,
        size: float = 10.0,
        near: float = 0.1,
        far: float = 1000.0,
        position: Vec3Input = ...,
        anti_aliasing: Optional[AntiAliasing] = None,
    ) -> None: ...

# ============================================================================
# Lights
# ============================================================================

class ShadowFilter:
    """Per-light shadow filtering; PCSS adds variable penumbra to PCF."""

    PCF: ClassVar[ShadowFilter]
    PCSS: ClassVar[ShadowFilter]

class ShadowConfig:
    """Shared shadow settings. Light properties return an independent copy.

    Assign an edited copy back to ``light.shadow`` to apply changes. Assigning
    ``None`` resets the light kind's defaults; ``cast_shadows=False`` disables
    shadows. RectAreaLight's implicit default uses map_size=512; this explicit
    constructor defaults to map_size=2048.
    """

    filter: ShadowFilter
    bias: float
    normal_bias: float
    map_size: int
    cascade_count: int
    cascade_split_lambda: float
    max_shadow_distance: float
    light_radius: float
    """Effective PCSS source radius in world units for Point/Spot."""
    angular_radius: float
    """Effective PCSS source angular radius in radians for Directional."""
    blocker_samples: int
    filter_samples: int
    max_filter_radius: float
    """Maximum PCSS filter radius in shadow-map texels."""

    def __init__(
        self,
        *,
        filter: ShadowFilter = ShadowFilter.PCF,
        bias: float = 0.0,
        normal_bias: float = 0.02,
        map_size: int = 2048,
        cascade_count: int = 4,
        cascade_split_lambda: float = 0.5,
        max_shadow_distance: float = 100.0,
        light_radius: float = 0.1,
        angular_radius: float = 0.00465,
        blocker_samples: int = 16,
        filter_samples: int = 32,
        max_filter_radius: float = 32.0,
    ) -> None: ...

class DirectionalLight:
    """A directional light (like the sun).

    Args:
        color: Light color as ``[r, g, b]``.
        intensity: Light intensity multiplier.
        cast_shadows: Whether this light casts shadows.
        shadow: Optional configuration; None uses this light kind's defaults.
    """

    color: list[float]
    intensity: float
    cast_shadows: bool

    @property
    def shadow(self) -> ShadowConfig:
        """Independent snapshot; assign the edited config back to apply changes."""
        ...
    @shadow.setter
    def shadow(self, value: Optional[ShadowConfig]) -> None:
        """None resets defaults. Use cast_shadows=False to disable shadows."""
        ...

    def __init__(
        self,
        color: list[float] = ...,
        intensity: float = 1.0,
        cast_shadows: bool = False,
        *,
        shadow: Optional[ShadowConfig] = None,
    ) -> None: ...

class PointLight:
    """A point light that emits in all directions.

    Args:
        color: Light color as ``[r, g, b]``.
        intensity: Light intensity.
        range: Maximum range (0 = infinite).
        cast_shadows: Whether this light casts shadows.
        shadow: Optional configuration; None uses this light kind's defaults.
    """

    color: list[float]
    intensity: float
    range: float
    cast_shadows: bool

    @property
    def shadow(self) -> ShadowConfig:
        """Independent snapshot; assign the edited config back to apply changes."""
        ...
    @shadow.setter
    def shadow(self, value: Optional[ShadowConfig]) -> None:
        """None resets defaults. Use cast_shadows=False to disable shadows."""
        ...

    def __init__(
        self,
        color: list[float] = ...,
        intensity: float = 1.0,
        range: float = 10.0,
        cast_shadows: bool = False,
        *,
        shadow: Optional[ShadowConfig] = None,
    ) -> None: ...

class SpotLight:
    """A spotlight that emits in a cone shape.

    Args:
        color: Light color as ``[r, g, b]``.
        intensity: Light intensity.
        range: Maximum range.
        inner_cone: Inner cone angle in radians.
        outer_cone: Outer cone angle in radians.
        cast_shadows: Whether this light casts shadows.
        shadow: Optional configuration; None uses this light kind's defaults.
    """

    color: list[float]
    intensity: float
    range: float
    inner_cone: float
    outer_cone: float
    cast_shadows: bool

    @property
    def shadow(self) -> ShadowConfig:
        """Independent snapshot; assign the edited config back to apply changes."""
        ...
    @shadow.setter
    def shadow(self, value: Optional[ShadowConfig]) -> None:
        """None resets defaults. Use cast_shadows=False to disable shadows."""
        ...

    def __init__(
        self,
        color: list[float] = ...,
        intensity: float = 1.0,
        range: float = 10.0,
        inner_cone: float = 0.3,
        outer_cone: float = 0.5,
        cast_shadows: bool = False,
        *,
        shadow: Optional[ShadowConfig] = None,
    ) -> None: ...

class RectAreaLight:
    """Single-sided rectangular emitter in local XY, facing local -Z.

    ``color * intensity`` is linear emitted surface radiance. Enlarging the
    panel at fixed intensity increases total power. Node transforms affect the
    panel, while range remains a world-space cutoff from its nearest point.
    Non-positive/non-finite dimensions, range or intensity disable lighting.
    No visible mesh is created. Optional shadows approximate visibility from
    the panel center; PCSS softness follows world panel dimensions. At most
    four CPU area lights cast shadows. Shadows default to disabled.
    """

    color: list[float]
    intensity: float
    width: float
    height: float
    range: float

    @property
    def shadow(self) -> ShadowConfig:
        """Independent snapshot; assign the edited config back to apply changes."""
        ...
    @shadow.setter
    def shadow(self, value: Optional[ShadowConfig]) -> None:
        """None resets defaults. Use cast_shadows=False to disable shadows."""
        ...

    def __init__(
        self,
        color: Sequence[float] = ...,
        intensity: float = 1.0,
        width: float = 1.0,
        height: float = 1.0,
        range: float = 10.0,
        *,
        cast_shadows: bool = False,
        shadow: Optional[ShadowConfig] = None,
    ) -> None: ...

    cast_shadows: bool

# ============================================================================
# Texture
# ============================================================================

class TextureHandle:
    """An opaque handle to a loaded texture.

    Obtain via ``engine.load_texture()``, ``engine.load_hdr_texture()``, or
    ``engine.create_dynamic_texture()``.
    Pass to material methods like ``mat.set_map(handle)``.
    """

    def __eq__(self, other: object) -> bool: ...
    def update_data(self, data: object) -> None:
        """Update the bytes of a dynamic texture in place.

        ``data`` may be any C-contiguous ``uint8`` buffer, including
        ``bytes``, ``bytearray``, ``memoryview``, or ``numpy.ndarray``.
        """
        ...

class GaussianAsset:
    """A loaded 3D Gaussian Splatting asset.

    Load with ``Renderer.load_gaussian_*`` or ``Engine.load_gaussian_*``.
    Call ``scene.add_gaussian_asset(name, asset)`` on a scene in the same engine.
    """

    @property
    def count(self) -> int:
        """Number of Gaussian primitives in the asset."""
        ...

    @property
    def num_points(self) -> int:
        """Alias for :attr:`count`, kept for compatibility."""
        ...

    @property
    def sh_degree(self) -> int:
        """Spherical-harmonics degree (0-4)."""
        ...

    @property
    def aabb_min(self) -> list[float]:
        """Axis-aligned bounding box minimum corner as ``[x, y, z]``."""
        ...

    @property
    def aabb_max(self) -> list[float]:
        """Axis-aligned bounding box maximum corner as ``[x, y, z]``."""
        ...

    @property
    def center(self) -> list[float]:
        """Center of the asset's axis-aligned bounds as ``[x, y, z]``."""
        ...

    @property
    def scene_extent(self) -> float:
        """Half-diagonal of the asset bounding box."""
        ...

    @property
    def color_space(self) -> str:
        """KHR Gaussian colour space: ``'srgb_rec709_display'`` or ``'lin_rec709_display'``."""
        ...

    @color_space.setter
    def color_space(self, value: str) -> None: ...

    def __repr__(self) -> str: ...

# ============================================================================
# Controls
# ============================================================================

class OrbitControls:
    """Three.js-style orbit camera controls.

    Args:
        position: Initial camera position ``[x, y, z]``.
        target: Point to orbit around ``[x, y, z]``.
    """

    enable_damping: bool
    damping_factor: float
    rotate_speed: float
    zoom_speed: float
    pan_speed: float
    min_distance: float
    max_distance: float

    def __init__(
        self,
        position: list[float] = ...,
        target: list[float] = ...,
    ) -> None: ...
    def update(self, camera: Object3D, dt: float) -> None:
        """Update the orbit controls. Call every frame in ``@app.update``.

        Args:
            camera: The camera Object3D node.
            dt: Delta time in seconds (from ``frame.delta_time``).
        """
        ...

    def set_target(self, target: list[float]) -> None:
        """Set the orbit target point ``[x, y, z]``."""
        ...

    def fit(self, node: Object3D) -> None:
        """Adjust orbit position and target to frame a given node's bounding box."""
        ...

# ============================================================================
# Input
# ============================================================================

class Input:
    """Read-only input state proxy.

    Access via ``engine.input`` inside ``@app.update`` callbacks.
    """

    def key(self, name: str) -> bool:
        """Returns ``True`` if the key is currently held down.

        Key names: ``'a'``–``'z'``, ``'0'``–``'9'``, ``'Space'``, ``'Enter'``,
        ``'Escape'``, ``'Tab'``, ``'Shift'``, ``'Ctrl'``, ``'Alt'``,
        ``'ArrowUp'``, ``'ArrowDown'``, ``'ArrowLeft'``, ``'ArrowRight'``,
        ``'F1'``–``'F12'``.
        """
        ...

    def key_down(self, name: str) -> bool:
        """Returns ``True`` on the frame the key was first pressed."""
        ...

    def key_up(self, name: str) -> bool:
        """Returns ``True`` on the frame the key was released."""
        ...

    def mouse_button(self, name: str) -> bool:
        """Returns ``True`` if the mouse button is currently held.

        Button names: ``'Left'``, ``'Right'``, ``'Middle'``.
        """
        ...

    def mouse_button_down(self, name: str) -> bool:
        """Returns ``True`` on the frame the mouse button was first pressed."""
        ...

    def mouse_button_up(self, name: str) -> bool:
        """Returns ``True`` on the frame the mouse button was released."""
        ...

    def mouse_position(self) -> list[float]:
        """Current mouse position in window pixels ``[x, y]``."""
        ...

    def mouse_delta(self) -> list[float]:
        """Mouse movement delta since last frame ``[dx, dy]``."""
        ...

    def scroll_delta(self) -> list[float]:
        """Mouse scroll wheel delta since last frame ``[dx, dy]``."""
        ...

# ============================================================================
# Animation
# ============================================================================

class AnimationMixer:
    """Animation mixer attached to a node for advanced animation control.

    Obtain via ``scene.get_animation_mixer(node)``.
    """

    def list_animations(self) -> list[str]:
        """List all animation clip names available on this mixer."""
        ...

    def play(self, name: str) -> None:
        """Play an animation by name."""
        ...

    def stop(self, name: str) -> None:
        """Stop a specific animation by name."""
        ...

    def stop_all(self) -> None:
        """Stop all animations."""
        ...
