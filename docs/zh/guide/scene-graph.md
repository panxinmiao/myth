# 场景与节点系统

## 1. 心智模型

理解 Myth 的核心在于掌握它的四个协作层级。它们自上而下构成了整个引擎的运行流：

1. **App**: 负责窗口创建、上下文管理和事件循环处理。
2. **Engine**: 引擎核心载体，持有 Renderer（渲染器）、Scene Manager（场景管理器）、Asset Server（资产服务器）以及 Input State（输入状态）。
3. **Scene**: 持有 Nodes（节点）、Cameras（相机）、Lights（光源）、环境配置及动画混合器。
4. **Render Graph**: 位于最底层，每一帧都会根据当前活跃 Scene 的拓扑结构，动态组装并编译当前的渲染管线。

## 2. 节点与层级构建

### 快捷生成助手 (Spawn Helpers)

在进行原型设计或编写示例时，使用 `SceneExt` 提供的 helper 方法是最简洁的构建途径。它们会自动在资源管理器中注册几何体与材质：

```rust
let cube = scene.spawn_box(1.0, 1.0, 1.0, material, &engine.assets);
let sphere = scene.spawn_sphere(0.5, material, &engine.assets);
let ground = scene.spawn_plane(20.0, 20.0, material, &engine.assets);

```

### 空间变换与父子层级

Myth 采用实体句柄（Handle）的方式管理场景图。你可以轻松地绑定父子关系，并使用流畅的接口操作空间变换：

```rust
let parent = scene.spawn_box(1.0, 1.0, 1.0, material, &engine.assets);
let child = scene.spawn_sphere(0.35, material, &engine.assets);

// 建立父子关系
scene.attach(child, parent);

// 链式调用设置 Transform
scene.edit_node(parent).set_position(0.0, 1.0, 0.0);
scene.edit_node(child).set_position(1.0, 0.0, 0.0);

```

::: info 读取与编辑节点

* 使用 `scene.node(handle)`：只读访问节点，不会产生变更记录。
* 使用 `scene.node_mut(handle)`：取得原始可变引用，适合复杂的底层组件操作；引擎会保守地将其记录为潜在变更。
* 使用 `scene.edit_node(handle)`：提供精确记录变更的链式 API（如 `set_position`、`look_at`），适合初始化和常规逐帧编辑。
:::

## 3. 摄像机与环境控制

### 摄像机 (Camera)

渲染器会跳过没有激活摄像机的场景。典型的设置如下：

```rust
let camera = scene.add_camera(Camera::new_perspective(45.0, 16.0 / 9.0, 0.1));
scene.edit_node(camera).set_position(0.0, 2.0, 5.0).look_at(Vec3::ZERO);

// 务必将其设置为活跃相机
scene.active_camera = Some(camera);

```

### 光源 (Lights)

Myth 场景通常将一个或多个分析光源（Analytic Lights）与基于图像的光照（IBL）混合使用。

方向光（Directional Light）走全局光照路径；点光源（Point）与聚光灯（Spot）进入 RDG 管理的 local-light 路径。默认的 `ClusteredShadingMode::Auto { threshold: 32 }` 在低于 extracted local-light 阈值时使用 classic forward loop，达到阈值后启用 clustered culling。`ForceOff` 始终选择 classic shading；`ForceOn` 在至少存在一个 extracted local light 时选择 clustered shading。

```rust
// 全局方向光，投射主要阴影
scene.add_light(Light::new_directional(Vec3::ONE, 5.0));

// 局部点光源；effective mode 选择 clustered 路径时参与聚类剔除
scene.add_light(Light::new_point(Vec3::new(1.0, 0.8, 0.6), 100.0, 0.0));

```

## 4. 手动资源生命周期

如果你需要对资产的复用进行极其严格的控制，可以绕过 Spawn Helpers，直接与引擎的资源池进行交互：

```rust
// 1. 手动添加几何体与材质资源
let geo = engine.assets.geometries.add(Geometry::new_box(1.0, 1.0, 1.0));
let mat = engine.assets.materials.add(PhysicalMaterial::default());

// 2. 利用资源句柄实例化 Mesh 节点
let node = scene.add_mesh(Mesh::new(geo, mat));

```
