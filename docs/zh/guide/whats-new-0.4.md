---
title: Myth 0.4 新特性
description: 在 Myth 0.4 候选版中体验高斯与网格的光影、流式地形、可编辑场景和多相机渲染。
---

# Myth 0.4 新特性

候选版本 `0.4.0-rc.1`。

## 让网格树干与高斯树冠共享光影

![Myth 渲染的 Memory Grove，青绿色高斯树冠与网格树干立在玄武岩展台上](/images/showcase-memory-grove.webp)

Memory Grove 将网格树干与定向高斯树冠组合在同一场景中，两者均可投射和接收阴影。

实验性的高斯渲染器支持按实例开启光照与阴影投射。对于更大的场景，MGS 和 Streamed SOG 支持随相机接近载入更精细的数据页。Packed MGS 通过 HTTP Range 请求所需字节，再按索引校验数据。预发布的 Gaussian Package 可将 MGS 视觉资产与 MCS 碰撞流绑定，让应用独立请求所需区域的碰撞数据。[运行 Memory Grove](./examples#memory-grove) · [高斯数据流式加载](../advanced/3dgs-streaming) · [碰撞流](../architecture/myth-collision-stream)

## 穿过按需加载的杉林河谷

![Myth 渲染的杉林河谷，石桥跨过河流，两岸是长满树木的山坡](/images/showcase-cedar-crossing.webp)

杉林河谷使用 512 × 512 米的地形数据集。原生地形预览按相机需求加载烘焙后的数据页，并为角色控制器提供地表与碰撞查询。

[运行杉林河谷](./examples#cedar-crossing) · [地形架构](../architecture/terrain-system)

## 把编辑器里的场景带入 Rust 应用

`.mythscene` 保存对象变换、材质改动和源素材引用。在 Rust 应用中启用 `scene-io`，即可加载保存的场景。

使用 Rust 1.92 或更新版本，在候选版源码根目录启动原生编辑器预览版。

```sh
cargo run --locked --release -p myth_editor
```

[保存和加载场景](./scene-io)

## 用多台相机观察同一帧

游戏主相机和编辑器视窗可以共用同一批网格、材质与动画姿态。三阶段帧管线先发布更新后的场景，再提取可共享的渲染世界，最后用各视图自己的相机、输出和历史数据分别渲染。RenderGraph 在剔除无用渲染通道后，为保留下来的通道准备所需资源。默认调度方式仍为同步。

[世界更新、提取与渲染](../architecture/three-stage-frame) · [RenderGraph](../architecture/render-graph)

## 调整网格提交方式与光影

- **GPU 驱动的网格提交**属于实验功能，默认关闭。选择 `Auto` 时，Myth 分别为主渲染、预通道和阴影中的各组绘制选择路径。满足条件的绘制使用 GPU 裁剪与间接绘制，其余由 CPU 直接提交。集成时可选择 `Required`，让引擎报告不支持的绘制组。[RenderGraph](../architecture/render-graph)
- **矩形面光源**可以模拟窗户和柔光箱。光源的宽、高与朝向会影响物体上的高光形状。为支持的光源开启 PCSS 后，物体与地面接触处的阴影清晰，离地越远，阴影边缘越柔和。[矩形面光源](../advanced/area-lights) · [软阴影](../advanced/soft-shadows)

## 新建项目或从 0.3 升级

[快速开始](./quick-start) · [从 0.3 升级](./upgrade-0.4)
