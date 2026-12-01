<script setup lang="ts">
import { computed } from 'vue'
import { useData, withBase } from 'vitepress'

const { lang } = useData()
const zh = computed(() => lang.value === 'zh-CN')
const examples = computed(() => withBase(zh.value ? '/zh/guide/examples' : '/guide/examples'))
const gallery = withBase('/gallery/')
</script>

<template>
  <nav class="showcases" aria-labelledby="showcases-heading">
    <h2 id="showcases-heading"><a :href="examples">{{ zh ? '运行示例' : 'Run the examples' }}</a></h2>
    <ul>
      <li><a :href="gallery + '?example=showcase'" target="_self">{{ zh ? 'Cute Girl 角色肖像' : 'Cute Girl portrait' }}</a></li>
      <li><a :href="gallery + '?example=prism_folio'" target="_self">Prism Folio</a></li>
      <li><a :href="gallery + '?example=lumen_tides'" target="_self">{{ zh ? '光潮穹廊' : 'Lumen Tides' }}</a></li>
      <li><a :href="gallery + '?example=myth_orrery'" target="_self">Myth Orrery</a></li>
      <li><a :href="examples + '#bistro-night'">{{ zh ? 'Bistro 夜景' : 'Bistro Night' }}</a></li>
      <li><a :href="examples + '#memory-grove'">Memory Grove</a></li>
      <li><a :href="examples + '#cedar-crossing'">{{ zh ? '杉林河谷' : 'Cedar Crossing' }}</a></li>
    </ul>
  </nav>
</template>

<style scoped>
.showcases {
  width: var(--measure);
  margin: 0 auto;
  padding: 24px 0 clamp(32px, 4vw, 56px);
  border-top: 1px solid var(--vp-c-divider);
}
.showcases h2 { margin: 0; font-size: 1.45rem; font-weight: 600; }
.showcases ul { display: flex; flex-wrap: wrap; gap: 0 24px; margin: 8px 0 0; padding: 0; list-style: none; }
.showcases li a { display: inline-block; padding: 6px 0; color: var(--accent); }
.showcases a:hover, .showcases a:focus-visible { text-decoration: underline; text-underline-offset: 4px; }
.showcases a:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
</style>
