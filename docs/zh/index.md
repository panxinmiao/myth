---
layout: home
markdownStyles: false
description: Myth Engine 0.4：面向原生应用与 WebGPU 的 Rust 实时 3D 渲染引擎。
intro: 面向原生应用与 WebGPU 浏览器的 Rust 实时 3D 渲染引擎。
topics:
  - title: 同一场景，多个相机
    tag: RenderGraph
    path: /architecture/render-graph
  - title: 场景编辑与保存
    tag: scene-io
    path: /guide/scene-io
  - title: 流式地形（原生预览）
    tag: terrain
    path: /architecture/terrain-system
  - title: 高斯与网格混合渲染（实验性）
    tag: 3dgs
    path: /advanced/3dgs-integration
---

<script setup>
import ReleaseHome from '../.vitepress/theme/components/ReleaseHome.vue'
</script>

<ReleaseHome />
