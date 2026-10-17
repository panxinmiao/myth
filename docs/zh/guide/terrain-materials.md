# 地形材质配置与边界

P5 的作者输入继续使用 `TerrainInstance.material_bindings`：根文件 `layers[].material_slot` 映射到可保存的 `PhysicalMaterial`。运行时生成的 `TerrainMaterial`、权重纹理和局部层数组属于页缓存，不能写回作者场景。

## 材质与权重

每个页按 WGHT 的稳定 layer ID 查找根 layer 与材质槽，再按局部 palette 顺序编译层数组。更改根 layer 的展示顺序不改变层身份；修改 layer ID 则是内容变更。必须显式绑定每个使用的槽；缺槽、坏权重、错误色彩空间不能变成默认地面。

基础 profile 支持不透明 `PhysicalMaterial` 的颜色、albedo map、normal map、roughness map、metalness map。输入纹理要求静态 RGBA8、UV0、恒等纹理变换，并在一个页的局部 palette 中使用相同宽高。albedo 为 sRGB；normal、roughness 与 metalness 为 Linear。颜色与粗糙度/金属度因子继续参与最终计算。

当前 profile 使用默认不透明、正面绘制、深度测试和写入状态，明确拒绝其他渲染状态、高级 Physical 扩展、emissive/AO/specular maps、不同纹理尺寸、其他像素布局和动态图像。可以在上游规范化这些输入；运行时不会默默舍弃作者配置。该边界不影响既有普通 Mesh 的 PhysicalMaterial 能力。

WGHT 的 `W` 与高度网格的 `N` 独立。运行时把各层平面数据重排为 `(W+1) × (W+1)` RGBA8Unorm 数组切片，shader 使用 `(source_uv × W + 0.5)/(W+1)` 对准样本中心，再做线性过滤。每个原始样本的权重总和保持 255，未使用通道为零。当前 profile 不生成权重的隐式 GPU mip；远景读取 cooker 已生成的独立粗 LOD 权重页。

同一个 weight atlas 包含当前 cut 和 morph 之前 cut 在该 patch 上需要的源页及相邻粗页。所有源 palette 先按稳定 layer ID 取并集并重新映射 RGBA 通道。细页边缘的一个权重 texel 范围渐变到相邻粗页字段；粗页若还有更粗邻页，会先计算其边界校正，再供细页使用。多条边界交汇时连续混合，避免在影响相等的对角线上硬切来源；共享边严格采用粗侧同一字段，不重新烘焙或二次量化，内部的 `W>N` 细节不模糊。闭合边角按最粗页、整数地址顺序确定归属。

几何 morph 的同一 phase 同时混合旧、新权重场，然后计算 albedo、roughness、metalness 和 normal。opaque 与 normal prepass 使用同一个函数；深度、shadow、velocity 使用对应几何 phase。同时细化和粗化时，先用新旧 cut 的共同细分完成形状和表面过渡，再切到目标拓扑，因此拓扑切换不重新开始材质过渡。

层纹理编译为两个局部 2D 数组：sRGB albedo RGB 加线性 metalness alpha，以及 Linear normal RGB 加 roughness alpha。sRGB 转换只作用于 RGB；不透明材质不使用作者 albedo alpha。法线完整保留 XYZ 通道并应用 XY normal scale，不强行重建正 Z。数组的各层独立生成 mip，shader 在混合后重新归一化法线；极端相消时回到基准法线，避免 NaN。单页实际使用三张纹理、三个采样器，不会随四层扩展为十余套材质绑定。

`TerrainRuntimeConfig.material_lod_bias` 独立选择权重驻留：0 与几何 cut 同级，1 在几何 LOD 允许时读取更细一级的 WGHT 子页；支持范围为 0–1。它不改变高度网格、三角形或几何 LOD。额外页只请求 WGHT，独立受 `max_material_pages`、CPU、在途、请求和纹理预算限制；并保留旧新权重页完成表面过渡。域外没有虚构的权重子页，完整覆盖验证只要求 dataset 内实际表面。超过预算保留上一完整 cut，不能降成默认材料。

## 坐标、细节与绘制路径

`stable_page_uv` 从全局整数样本地址计算重复纹理的相位；以整数倍增求余处理高地址，再把页内范围交给 GPU。UV 不读取浮动原点或生成网格的临时平移。相邻页和不同 LOD 用同一地形周期；移动实例或迁移渲染原点不会使纹理相对于地形滑动。

默认宏观变化的周期为 128 m，幅度为 0.12。近景使用层法线；48–192 m 之间连续淡出细节法线。这些值由 `TerrainMaterialProfile` 配置。几何法线、法线图与宏观颜色属于外观，不改变高度查询、碰撞或地形孔洞。

地形复用现有 Physical 的 GGX、直接光、IBL 与阴影路径。opaque 与 normal prepass 调用同一 `evaluate_terrain_surface`；深度、阴影与 velocity 使用同一地形几何 LOD morph。BasicForward 和 HighFidelity 的实际验证结果以阶段验收记录为准，代码入口可编译不等于画面已验收。

## 预算与生命周期

默认每页最多 4 个活跃层，限制应用于旧、新权重场及其边界邻页的稳定 ID 并集；最多 32 个源页切片。CPU 在发布新 cut 前检查每个过渡阶段的源页、层数及覆盖；超限明确失败并保留上一完整 cut，不无限重试无法上传的候选。相邻 LOD 差和 bias 限制不替代这项实际检查。源纹理与权重纹理的边长最多 2048 texels。注意权重纹理的边长是 `W+1`，所以格式允许的 `W=2048` 超过默认 renderer profile，必须选择更大且有足够预算的 profile。超过层数或源页数不自动裁掉最小权重层。

默认每页 GPU 纹理预算为 64 MiB，计算包含层数组 mip、旧和新权重场的全部实际源页切片；不会把双场误算成一页权重。同步编译的源图副本与生成数组总预算为 128 MiB，分配前检查。它们是单页材料限制，世界流式调度还必须限制总驻留、在途、pins 和退役资源。

渲染器调用 `prepare_terrain_cut_material` 并持有返回的 `PreparedTerrainMaterial`；单页制作工具可以调用 `prepare_terrain_material`。`is_current()` 检查作者材质、纹理与图像的 allocation identity 和版本。作者数据变化后必须重新编译，不能永久使用旧 mixture。最后一个 owner 释放时，其 material、texture、image 句柄一并从 CPU 资产库移除；GPU 仍被已提交帧引用的对象由渲染器延后退役。

## 程序化规则与手绘覆盖

`compose_surface_weights` 固定制作顺序：先归一化程序化基础权重，再按 paint opacity 混合归一化的手绘覆盖，最后执行一次确定性的整数分配，使总和为 255。相同余数按输入层顺序分配；作者应以稳定 layer ID 排序后调用。运行包只保存最终 WGHT，运行时不重新执行坡度、海拔或噪声规则。

程序化规则编辑器、纹理虚拟化与任意高层数材料属于后续扩展。该工具函数用于制作流程的明确合成规则，不代表已提供交互绘制编辑器。
