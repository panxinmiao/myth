# 场景保存与加载

Myth 的首个场景持久化里程碑提供独立的 `myth_scene_io` 文档层，供应用和未来的可视化编辑器共同使用。它只处理 CPU 侧数据，不需要窗口、渲染器或 GPU。总入口 crate 启用可选的 `scene-io` 后，通过 `myth::scene_io` 访问；现有的 `gltf`、`3dgs`、`http`、`debug_view` 会向该可选 crate 转发功能，但不会单独启用场景持久化。

## 编辑文档与运行时

`SceneDocument` 保存 `format: "myth-scene"`、`version: 1`、带类型的资源表、节点、有序根节点和子节点、活动相机 ID，以及场景设置。节点与资源使用文档范围内的字符串 ID；运行时句柄、组件 UUID 和派生渲染数据在加载时重新建立。

```text
SceneDocument + 外部源资源
            │ 校验、解析资源
            ▼
     独立的 LoadedScene
     scene + assets + bindings
            │ 编辑后 snapshot
            ▼
      SceneDocument JSON
```

`instantiate(asset_base).await` 返回新的 `LoadedScene`，由调用方在成功后决定是否替换当前场景。应一起保留其场景、资源服务器和绑定信息：句柄属于对应的资源存储，绑定信息记录后续保存所需的资源来源。

`snapshot()` 捕获当前受支持的编辑结果，保留已有节点 ID，并为新建的普通节点分配 ID。文档与运行时不会持续自动同步，需要保存或检查编辑结果时再生成快照。

## 最小保存与重载示例

使用总入口 crate 时启用 `scene-io`，并添加启用 `macros`、`rt-multi-thread` 的 Tokio。原生外部资源加载需要 Tokio 运行时，仅使用通用异步执行器不足以驱动这些加载器。

```rust
use std::path::Path;
use myth::{math::Vec3, scene::{Camera, Light}, scene_io::*};

#[tokio::main]
async fn main() -> Result<()> {
    let mut document = SceneDocument::new();
    document.assets.insert("geometry".into(),
        AssetDocument::Geometry(GeometryDocument::Box { size: [1.0; 3] }));
    document.assets.insert("material".into(),
        AssetDocument::Material(MaterialDocument::physical(
            [0.3, 0.6, 0.9, 1.0], 0.4, 0.1)));

    let mut object = NodeDocument::new("box");
    object.mesh = Some(MeshDocument::new("geometry", "material"));
    let mut camera = NodeDocument::new("camera");
    camera.transform.translation = [0.0, 0.0, 5.0];
    camera.camera = Some(CameraDocument::from_runtime(
        &Camera::new_perspective(60.0, 16.0 / 9.0, 0.1))?);
    let mut sun = NodeDocument::new("sun");
    sun.light = Some(LightDocument::from_runtime(
        &Light::new_directional(Vec3::ONE, 3.0))?);
    document.nodes = vec![object, camera, sun];
    document.roots = vec!["box".into(), "camera".into(), "sun".into()];
    document.active_camera = Some("camera".into());

    let mut loaded = document.instantiate(Path::new(".")).await?;
    let object = loaded.node("box").unwrap();
    loaded.scene.edit_node(object).set_position(1.0, 0.0, 0.0);
    let expected = loaded.snapshot()?;
    loaded.save_to_file("scene.myth-scene.json")?;
    drop(loaded);
    let mut reopened = SceneDocument::load_from_file("scene.myth-scene.json").await?;
    assert_eq!(reopened.snapshot()?, expected);
    Ok(())
}
```

重载会建立全新的场景和资源存储。比较的是作者保存的内容，不依赖句柄分配顺序，也不涉及 GPU 渲染。

## 版本 1 的内容范围

| 内容 | 保存的数据 |
| --- | --- |
| 层级与 Mesh | 局部 TRS、名称、可见性、根节点和子节点顺序、共享几何/材质引用、渲染顺序和阴影标志 |
| 相机与灯光 | 投影、完整抗锯齿参数、可选调试视图；四种灯光及阴影设置 |
| 环境与效果 | IBL 来源及配置、纯色/渐变/纹理/程序化天空、色调映射和 LUT、Bloom、SSAO、SSGI、SSR 及 SSSS 开关 |
| 几何与材质 | Box/Sphere/Plane 生成参数、静态 glTF 几何定位信息；Unlit/Phong/Physical 参数、纹理槽、UV 变换及导入材质覆盖 |
| 纹理 | 图片/HDR 来源、色彩空间与 mipmap 设置、棋盘纹理、glTF 纹理子资源 |
| Gaussian（`3dgs`） | PLY/MGS 来源、实例显现参数、裁剪范围、LOD 约束、原生表面/材质及投射阴影设置 |

旋转使用单位 XYZW 四元数，未特别注明的角度使用弧度。相机 `far: null` 表示透视相机的无限远平面；其他作者浮点数据要求为有限值。资源引用会检查目标是否存在且类型正确。

内置材质的参数修改可以直接捕获，包括关闭自动纹理同步时显式设置的 UV 矩阵覆盖。无法通过已登记来源重新生成的几何、图片或纹理修改，以及没有来源信息的资源句柄，会使捕获失败。需要自行构建绑定时，可通过 `resolve_assets` 获得包含资源来源和版本记录的 `ResolvedAssets`，再配合 `SceneBindings` 与 `capture_scene` 使用。

## 导入 glTF 与 Gaussian

启用 `gltf` 后，可以把静态模型放到指定的文档根节点下：

```rust
document.import_gltf("assets/model.glb", Path::new("."), "model").await?;
```

该接口导入 Myth 静态 Prefab 加载器所表达的网格层级，保留几何/材质共享，并通过原始文件定位内嵌纹理。动画、蒙皮和 Morph 内容会被拒绝。它不保证无损保存所有 glTF 扩展。资源定位使用的 `node_index` 与源文件及版本 1 导入器相关；自动重新导入、源内容版本迁移及跨源文件修改的稳定子资源标识尚未实现。

启用 `3dgs` 后，在资源表登记 `GaussianSourceDocument::Ply { uri }` 或 `::Mgs { uri }`，并让节点的 `GaussianDocument` 引用对应的逻辑 ID。`GaussianDocument::from_runtime(&instance, asset_id)` 可以捕获已配置实例的作者参数，加载时再解析新的资源句柄。

MGS 加载会等待必要的常驻/启动内容就绪，其他页面仍按引擎流式机制加载。保存的是当前显现参数，不包含负责推进动画的时钟或回调，也不固定当时的页面驻留状态。

仓库示例支持可选的 glTF 和 PLY 输入：

```powershell
cargo run -p myth_scene_io --example scene_roundtrip --features gltf,3dgs -- <output-dir> [model.glb] [gaussian.ply]
```

## 文件保存与另存为

`from_json` / `to_json` 和原生 `read_from_file` 只处理文档解析与校验，不加载外部资源。原生异步 `load_from_file` 会进一步建立新的场景和资源服务器。

`SceneDocument::save_to_file` 按文档原样写入，资源相对路径以目标文件目录为基准。`LoadedScene::save_to_file` 会先捕获当前修改，再为另存为调整资源路径；也可以单独调用 `rebase_assets(old_base, new_base)`。

原生文件读写限制 JSON 大小为 64 MiB。保存先完成校验，再写入目标目录中的临时文件并替换目标，避免校验或写入失败时截断原文件。目标目录需要预先存在。另存为尽可能保留相对路径，跨磁盘使用绝对路径，HTTP URL 保持原样。

源资源仍然是外部文件：此阶段不复制、不打包资源，也不保证只移动 JSON 就能迁移整个场景。

## 明确的边界与验收

未知版本/字段、非法层级、丢失或类型错误的引用，以及不支持的内容都会报错。版本 1 不提供迁移机制，也不作更广泛的前后兼容承诺。

动画、骨骼/蒙皮、Morph、可执行 `SceneLogic`、自定义着色器、绑定到注册表的材质 SSS/SSR 数据，以及 world-marker 批次需要后续专门的编码支持。保存场景级 SSR/SSSS 开关不代表已经支持材质注册表的持久化。渲染器设备配置、GUI 布局、选择状态和撤销历史不属于本格式。

GPU 分配、世界矩阵等派生数据、预处理环境贴图、脏标记和变更日志、时域历史、帧计数、流式驻留和编辑辅助图形批次属于临时状态，不写入文档。

首阶段的验收链路为：构建/导入 → 实例化 → 编辑 → 保存 → 释放 → 使用全新存储重载 → 比较作者参数、层级和共享关系。CPU 测试验证持久化行为，不宣称验证了 GPU 图像等价性。运行时加载可参阅[资源管线](/zh/architecture/asset-pipeline)，流式资源归属可参阅[Gaussian 运行时](/zh/architecture/gaussian-runtime)。
