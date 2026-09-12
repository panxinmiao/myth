# 矩形区域光

`RectAreaLight` 从矩形面板的一侧均匀发光，适合窗户、摄影柔光箱和灯带。
漫反射照明与 GGX 高光都会响应面板的尺寸、朝向及绕发光轴的旋转。

```rust
use myth::prelude::*;

// 颜色、辐亮度、宽、高、作用距离
let softbox = scene.add_light(Light::new_rect_area(
    Vec3::new(1.0, 0.82, 0.65), 8.0, 3.0, 1.5, 15.0,
));
scene.edit_node(softbox)
    .set_position(2.0, 4.0, 3.0)
    .look_at(Vec3::ZERO);
```

Python 提供对应的创建描述符与节点实时组件：

```python
import myth

softbox = scene.add_light(myth.RectAreaLight(
    color=[1.0, 0.82, 0.65], intensity=8.0,
    width=3.0, height=1.5, range=15.0,
))
softbox.position = [2.0, 4.0, 3.0]
softbox.look_at([0.0, 0.0, 0.0])
softbox.light.width = 4.0
```

Python 组件的 `color`、`intensity`、`width`、`height` 和 `range` 可在运行时修改。
`cast_shadows` 默认 `False`，设为 `True` 可启用主灯近似阴影。
`shadow` 配置通过修改快照并赋回的方式更新。

## 尺寸、朝向与强度

面板位于节点的局部 XY 平面，朝局部 **−Z** 发光。宽高是世界变换前的完整尺寸。
支持父节点变换、绕法线旋转和非均匀缩放。剪切产生平行四边形；镜像一个面内轴会
翻转发光面。非正或非有限的尺寸、作用距离，以及退化的世界面板，会在提取时禁用。

`intensity` 表示线性**表面辐亮度**，与线性 RGB 颜色相乘。保持强度不变时，增加
面积会增加总发光功率，因此不能直接照搬 PointLight 的强度数值。多边形积分已经
包含几何距离衰减，不再额外乘以距离平方的倒数。

`range` 必须为有限正值，表示从变换后的面板**最近点**到接收点的截止距离。
光照在接近边界时平滑衰减至零。相机与 cluster 剔除同时包含面板尺寸和作用距离，
因此中心在视锥外的大灯板仍能照亮靠近其边缘的物体。

光源组件本身不绘制可见面板。需要另建自发光网格，并同步尺寸和变换；示例包含
这种用法。本版本通过 Rust 或 Python API 创建光源，不包含 GLB 灯光导入。

## 统一直接光照

Directional、Point、Spot 和 RectArea 共用光源缓冲与直接光照遍历。
Punctual 光源计算单一入射方向，矩形光源使用 LTC 对面板进行面积积分，
最终累加到相同的材质直接漫反射与镜面反射结果中。

两张 64 × 64 半精度 LTC 查找表打包为一个 64 KiB uniform buffer，由着色器插值，
常驻于普通和 clustered 材质管线。它符合 WebGPU 的最低 uniform 绑定大小限制，
同时保留已有材质的纹理与 storage buffer 额度。纯 GPU 光源无需添加 CPU 面积光来启用着色。

GPU 生成器应使用 `scene_lighting_structs_wgsl()` 与
`size_of::<GpuLightStorage>()`，不要硬编码结构布局。矩形光源的
`light_type = 3`，`area_half_width.xyz` 与 `area_half_height.xyz` 是世界空间半轴，
W 保留为零。两个阴影索引均设为 `-1`。发光法线为
`-normalize(cross(half_width, half_height))`。矩形光源计入
`active_local_light_count`，通过现有 merge pass 与 CPU 局部光源合并。
纯 GPU 光源请选择 `ClusteredShadingMode::ForceOn`；自动模式的阈值来自 CPU 提取计数。
还应为相机设置覆盖灯阵和接收物体的有限远平面。无限远相机的 cluster 深度估计
目前只观察 CPU 光源，缺少 CPU 灯时使用有限的默认深度区间，无法从注入的 GPU
缓冲推断灯阵范围；示例显式设置远平面以避免该边界。

## 材质支持

| 材质 | 区域光响应 |
| --- | --- |
| 金属度／粗糙度 PBR | Lambert 漫反射与各向同性 GGX LTC 镜面反射 |
| Clearcoat | 独立的各向同性 GGX LTC 清漆层 |
| Phong | 漫反射，以及由 shininess 映射粗糙度的 GGX 近似 |
| Anisotropy / Iridescence | 基础各向同性 GGX 响应，尚无专用各向异性或薄膜面积积分 |
| Sheen | 基础材质响应，尚无区域光 sheen 波瓣 |
| Unlit | 不受光源影响 |
| Native Gaussian deferred | 共用基础 PBR 区域光求值 |

LTC 是对 GGX BRDF 的近似，面板跨越表面地平线时进行显式多边形裁剪。
透射仍使用现有屏幕空间／环境路径，没有新增区域光透射积分。

## 阴影与性能

区域光默认无阴影。由 CPU 管理的主灯可以选择中心投影的 PCF／PCSS 近似阴影，
最多分配 4 个区域阴影立方体；GPU 生成的光源不会自行建立阴影视图。
配置、预算及等面积圆形半影近似的边界，见 [PCF 与 PCSS 阴影](./soft-shadows)。
可见灯具网格如果会遮住代表光源位置的灯板中心，应关闭该灯具的阴影投射。

单盏区域光的着色成本高于点光，也可能覆盖更多 cluster。适合用少量区域主灯
搭配 Punctual 辅助灯；现有 cluster 索引容量限制仍然适用。

## 示例

- **Area Light Atelier**（`area_lights`）：调整柔光箱宽高、辐亮度、材质粗糙度，
  对比 Punctual 光源与 clustered 开关。
- **GPU Area Light Pavilion**（`gpu_area_lights`）：GPU 生成矩形灯阵，支持 CPU 混合
  光照和纯 GPU 模式。
- **Soft Shadow Gallery**（`soft_shadows`）：比较 CPU 主灯的 PCF／PCSS，观察灯板尺寸、
  遮挡物距离与区域光近似阴影。

```bash
cargo run --example area_lights --features egui
cargo run --example gpu_area_lights --features egui
```

## 参考与许可

Eric Heitz、Jonathan Dupuy、Stephen Hill 和 David Neubelt，
[*Real-Time Polygonal-Light Shading with Linearly Transformed Cosines*](https://eheitzresearch.wordpress.com/415-2/)，
SIGGRAPH 2016。内置查找表来自作者的
[参考实现](https://github.com/selfshadow/ltc_code)。
再分发时请保留[许可声明](/third-party/ltc-LICENSE.txt)。
