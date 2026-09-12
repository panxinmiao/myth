# PCF 与 PCSS 阴影

每盏由 CPU 管理的光源可以独立选择阴影过滤方式。`ShadowFilter::Pcf` 是默认值，
使用固定范围的 PCF 过滤。`ShadowFilter::Pcss` 搜索遮挡物，根据距离估计半影，
再使用可变范围过滤：接触处较锐利，遮挡物离接收表面越远，阴影越柔和。
两种模式共用阴影贴图，可以在同一个场景中混用。

```rust
use myth::prelude::*;
use myth::scene::light::{ShadowConfig, ShadowFilter};

let mut light = Light::new_rect_area(Vec3::ONE, 8.0, 2.0, 1.0, 15.0);
light.cast_shadows = true;
light.shadow = Some(ShadowConfig {
    filter: ShadowFilter::Pcss,
    ..ShadowConfig::for_rect_area()
});
let panel = scene.add_light(light);
scene.edit_node(panel).set_position(2.0, 4.0, 3.0).look_at(Vec3::ZERO);
```

遮挡网格需要启用 `cast_shadows`，接收网格需要启用 `receive_shadows`。
可见的自发光灯具网格与光源组件相互独立；如果灯具会遮住代表光源位置的灯板中心，
应关闭该灯具网格的阴影投射。

## 光源形状与软度

| 光源 | PCSS 光源尺寸 | 阴影投影 |
| --- | --- | --- |
| Directional | `angular_radius`，单位弧度 | 现有级联正交贴图 |
| Spot | `light_radius`，世界空间半径 | 现有透视贴图 |
| Point | `light_radius`，世界空间半径 | 现有六面立方体贴图 |
| RectArea | 从变换后的灯板推导等面积圆形半径 | 以灯板中心为原点的六面立方体贴图 |

Point 与 Spot 的尺寸是阴影所使用的有效光源尺寸，不会改变其 Punctual 光照和高光。
RectArea 的宽高与节点变换同时影响阴影软度和 LTC 照明；`light_radius` 不覆盖灯板尺寸。

PCSS 使用真实阴影投影还原距离。立方体贴图沿世界方向采样，并进行接收平面深度修正；
方向光级联按世界尺度计算软度，而不是固定 UV 半径。采样图案确定，不依赖时间历史。

PCF 与 PCSS 都使用几何接收面法线，并修正各采样点及硬件过滤覆盖范围内的比较深度，
避免倾斜表面被误判为自身的遮挡物。法线贴图继续影响材质照明，不改变阴影接收平面。
2D PCF 使用固定的 17 点过滤；Point／RectArea 的立方体 PCF 使用 17 点方向采样，
半径约为立方体面中心的 2 个 texel，不随光源尺寸变化。

PCSS 保留至少 1 个 texel 半径的抗锯齿过滤范围，以改善小于 texel 的接触半影。
该范围随分辨率缩小，不代表额外的物理光源尺寸。软阴影依然受阴影图有效分辨率限制：
很细的物体投影若仅占几个 texel，增加采样次数也无法恢复完整轮廓。

## 区域主灯的近似阴影

区域光阴影是**可选的近似方案**。构造时 `cast_shadows = false`；
`ShadowConfig::for_rect_area()` 默认 PCF，每个立方体面 512 像素。
上面的代码展示了如何启用 PCSS。

中心立方体投影覆盖掠射方向，不会把区域照明限制到聚光锥中。远平面同时包含照明范围
与灯板最大半对角线，因此大型灯板边缘附近的接收物体仍在阴影覆盖范围内。
遮挡系数乘到整个 LTC 积分结果上，不能精确重现矩形半影，也无法正确表现
“灯板部分被挡住时，只遮掉反射高光的一部分”。贴近灯板的遮挡物、很大的灯板，
尤其容易暴露中心投影近似的局限。

每帧最多为 **4 盏 CPU RectArea 光源**分配阴影立方体。按照稳定光源 ID 选择，
超出预算的区域光继续提供无阴影照明。这是少量主灯的预算，不包含 GPU 灯阵的
自动阴影调度；注入 GPU 缓冲的光源记录不会自行生成阴影视图或分配贴图槽位。

## 质量与成本

| `ShadowConfig` 字段 | 默认值 | 含义 |
| --- | --- | --- |
| `filter` | `Pcf` | 按灯选择过滤方式 |
| `light_radius` | `0.1` | Point／Spot 的有效世界空间半径 |
| `angular_radius` | `0.00465` | Directional 的光源角半径，弧度 |
| `blocker_samples` | `16` | 遮挡物搜索位置数，限制到 1–64 |
| `filter_samples` | `32` | 比较过滤位置数，限制到 1–64 |
| `max_filter_radius` | `32` | 搜索／过滤半径上限，单位为 2D texel 或立方体面中心的 texel 尺度，限制到 1–64 |

2D 搜索每个位置读取相邻 4 个原始深度并加权统计实际遮挡物；立方体搜索每个位置
gather 4 个原始深度值。增加预算可以减少采样伪影，但会增加
每像素成本。半径上限限制采样范围，很宽的软阴影可能达到这个上限。
立方体按面中心尺度换算角半径，在面边缘和角落的实际 texel 覆盖范围会变化。
PCF 忽略这些 PCSS 尺寸与采样控制。光源半径为零时回退 PCF。
已有的 `bias`、`normal_bias`、分辨率和级联设置继续生效。

阴影生成还有独立成本：一盏区域主灯需要渲染 6 个深度视图。当前立方体数组中所有
光源共用其中请求的最高分辨率，因此高分辨率的 Point 阴影也可能增加区域阴影内存。
集群光照减少着色阶段的光源求值，不减少深度贴图生成成本。建议从一两盏区域主灯开始，
辅助灯保持无阴影。

## Python

```python
panel = scene.add_light(myth.RectAreaLight(
    intensity=8.0, width=2.0, height=1.0, range=15.0,
    cast_shadows=True,
    shadow=myth.ShadowConfig(filter=myth.ShadowFilter.PCSS, map_size=512),
))
config = panel.light.shadow
config.filter_samples = 48
panel.light.shadow = config
```

`shadow` 返回配置快照，修改后需要赋回。赋值 `None` 恢复该光源类型的默认配置。
通过 `cast_shadows = False` 关闭阴影。四种光源使用相同接口。

## 示例与参考

运行 `cargo run --example soft_shadows` 打开 Soft Shadow Gallery。
示例可以比较区域、聚光和方向主灯，切换 PCF／PCSS、光源尺寸、遮挡物高度及集群模式。
默认 High 档为区域灯每面 1024、聚光／方向灯 2048 像素，使用 32 次遮挡物搜索和
64 次过滤；Standard 档将分辨率与采样预算减半。太阳使用 4 级均匀划分的 CSM。
质量档位属于示例设置，不改变引擎的默认预算。

算法采用 NVIDIA [PCSS 论文](https://developer.download.nvidia.com/shaderlibrary/docs/shadow_PCSS.pdf)
中的遮挡物搜索、半影估计和过滤三个阶段。
