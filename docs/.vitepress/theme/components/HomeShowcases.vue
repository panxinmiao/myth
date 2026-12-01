<script setup lang="ts">
import { computed, ref } from 'vue'
import { useData, withBase } from 'vitepress'

const { lang } = useData()
const isChinese = computed(() => lang.value === 'zh-CN')
const examples = computed(() => withBase(isChinese.value ? '/zh/guide/examples' : '/guide/examples'))
const localLights = ref(true)
const lumenDemo = withBase('/gallery/?example=lumen_tides')

const demos = [
  {
    id: 'bistro-night',
    image: '/images/bistro-corner.webp',
    width: 2160,
    height: 1092,
    en: {
      title: 'Bistro Night',
      alt: 'A blue scooter outside a corner café, with red awnings and string lights along the street',
    },
    zh: {
      title: 'Bistro 夜景',
      alt: '蓝色踏板车停在街角咖啡馆前，红色遮篷和灯串沿街延伸',
    },
  },
  {
    id: 'memory-grove',
    image: '/images/showcase-memory-grove.webp',
    width: 960,
    height: 720,
    en: {
      title: 'Memory Grove',
      alt: 'Teal Gaussian leaves on a sculpted tree casting a shadow on a studio backdrop',
    },
    zh: {
      title: 'Memory Grove',
      alt: '青绿色高斯树叶与雕塑树干在展台上投下阴影',
    },
  },
  {
    id: 'cedar-crossing',
    image: '/images/showcase-cedar-crossing.webp',
    width: 960,
    height: 720,
    en: {
      title: 'Cedar Crossing',
      alt: 'A stone bridge across a river in the Cedar Crossing valley',
    },
    zh: {
      title: '杉林河谷',
      alt: '杉林河谷中跨越河水的石桥',
    },
  },
]

const cards = computed(() => demos.map(demo => ({
  ...demo,
  content: isChinese.value ? demo.zh : demo.en,
})))
</script>

<template>
  <section class="showcases" aria-labelledby="showcases-heading">
    <div class="showcases-inner">
      <header class="showcases-heading">
        <h2 id="showcases-heading">{{ isChinese ? '示例' : 'Showcase' }}</h2>
        <a :href="examples">{{ isChinese ? '运行示例' : 'Run the examples' }}</a>
      </header>
      <div class="material-studies">
        <figure class="study">
          <a :href="withBase('/gallery/?example=showcase')" target="_self">
            <img :src="withBase('/images/cute-girl-coast.webp')" width="1600" height="900" loading="lazy" decoding="async"
              :alt="isChinese ? '海岸光照下的角色特写，黑发边缘和脸颊映着暖光' : 'A dark-haired character by the coast, with warm light along her cheek and hair'">
            <h3>Cute Girl</h3>
          </a>
          <figcaption>
            {{ isChinese ? '切换三组灯光，观察皮肤次表面散射与发丝高光。' : 'Compare skin subsurface scattering and hair highlights under three lighting rigs.' }}
            <a :href="examples + '#cute-girl'">tcube · CC BY-NC-SA 4.0</a>
          </figcaption>
        </figure>
        <figure class="study">
          <a :href="withBase('/gallery/?example=prism_folio')" target="_self">
            <img :src="withBase('/images/prism-folio-glass.webp')" width="1056" height="594" loading="lazy" decoding="async"
              :alt="isChinese ? '三片淡紫色和琥珀色玻璃立在石墨色底座上，背景线条穿过玻璃时发生偏折' : 'Three glass pages bend a line pattern above a graphite base, tinting it violet and amber'">
            <h3>Prism Folio</h3>
          </a>
          <figcaption>
            {{ isChinese ? '转动玻璃书页，看背景线条如何折射，再切换色散观察琥珀色玻璃的边缘。' : 'Turn the glass pages to see the pattern refract, then toggle dispersion along the amber edges.' }}
          </figcaption>
        </figure>
      </div>
      <figure class="lumen-spotlight">
        <div id="lumen-comparison" class="lumen-frame">
          <img
            :src="withBase(localLights ? '/images/lumen-tides-current.webp' : '/images/lumen-tides-unlit.webp')"
            :alt="localLights
              ? (isChinese ? '金色光点照亮桥面和交错的拱肋' : 'Golden lights illuminate the bridge and its twisting ribs')
              : (isChinese ? '相同机位，光点仍然可见，桥面和拱肋仅受固定灯光照明' : 'The same view with visible motes and only fixed lighting on the bridge and ribs')"
            width="1920" height="960" loading="lazy" decoding="async"
          >
        </div>
        <figcaption class="lumen-caption">
          <div class="lumen-copy">
            <h3><a :href="lumenDemo" target="_self">{{ isChinese ? '光潮穹廊' : 'Lumen Tides' }}</a></h3>
          </div>
          <div class="light-switch" role="group" :aria-label="isChinese ? '对比 GPU 局部光照' : 'Compare GPU local lighting'">
            <button type="button" :aria-pressed="localLights" aria-controls="lumen-comparison" @click="localLights = true">
              {{ isChinese ? '开启局部光照' : 'Local lights on' }}
            </button>
            <button type="button" :aria-pressed="!localLights" aria-controls="lumen-comparison" @click="localLights = false">
              {{ isChinese ? '关闭局部光照' : 'Local lights off' }}
            </button>
          </div>
        </figcaption>
      </figure>
      <div class="showcase-grid">
        <a
          v-for="demo in cards"
          :key="demo.id"
          :href="examples + '#' + demo.id"
          class="showcase-card"
        >
          <img
            :src="withBase(demo.image)"
            :alt="demo.content.alt"
            :width="demo.width"
            :height="demo.height"
            loading="lazy"
            decoding="async"
          >
          <div class="showcase-copy">
            <h3>{{ demo.content.title }}</h3>
          </div>
        </a>
      </div>
    </div>
  </section>
</template>

<style scoped>
.showcases { width: var(--measure); margin: 0 auto; padding: clamp(38px, 4.2vw, 70px) 0 clamp(42px, 5vw, 76px); }
.showcases-heading { display: flex; align-items: baseline; flex-wrap: wrap; justify-content: space-between; gap: 10px 24px; margin-bottom: 22px; }
.showcases-heading h2 { font-size: clamp(2rem, 3.85vw, 3.8rem); line-height: 1.1; font-weight: 600; letter-spacing: -.05em; }
.showcases-heading a { color: var(--accent); text-decoration: underline; text-underline-offset: 4px; font-weight: 600; }
.material-studies { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: clamp(16px, 2vw, 30px); margin-bottom: clamp(28px, 4vw, 56px); }
.study { min-width: 0; margin: 0; }
.study > a { display: block; }
.study img { width: 100%; height: auto; aspect-ratio: 16 / 9; object-fit: cover; border-radius: 6px; }
.study h3 { margin: 12px 0 4px; font-size: clamp(1.45rem, 2.4vw, 2.2rem); line-height: 1.15; letter-spacing: -.035em; }
.study figcaption { color: var(--vp-c-text-2); line-height: 1.55; }
.study figcaption a { color: var(--accent); white-space: nowrap; text-decoration: underline; text-underline-offset: 3px; }
.study > a:hover h3 { text-decoration: underline; text-underline-offset: 4px; }
.lumen-spotlight { margin: 0 0 clamp(24px, 3vw, 44px); }
.lumen-frame { aspect-ratio: 2 / 1; overflow: hidden; border-radius: 6px; background: #141620; }
.lumen-frame img { display: block; width: 100%; height: 100%; object-fit: cover; }
.lumen-caption { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-start; gap: 16px 24px; padding-block: 18px clamp(20px, 2vw, 32px); border-bottom: 1px solid var(--vp-c-divider); }
.lumen-copy { flex: 1 1 350px; min-width: 0; }
.lumen-copy h3 { font-size: clamp(1.65rem, 2.8vw, 2.7rem); letter-spacing: -.04em; font-weight: 610; line-height: 1.12; }
.lumen-copy a { color: var(--accent); text-decoration: underline; text-underline-offset: 4px; font-weight: 600; }
.light-switch { display: inline-flex; flex-wrap: wrap; align-items: stretch; gap: 4px; padding: 3px; border: 1px solid var(--vp-c-divider); border-radius: 7px; }
.light-switch button { min-height: 44px; padding: 8px 12px; border-radius: 4px; font-weight: 600; font-size: .9375rem; color: var(--vp-c-text-1); }
.light-switch button:hover { background: var(--vp-c-bg-soft); }
.light-switch button[aria-pressed="true"] { background: var(--vp-c-text-1); color: var(--vp-c-bg); }
.light-switch button:focus-visible { position: relative; z-index: 1; outline: 3px solid var(--accent); outline-offset: 1px; }
.showcase-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: clamp(16px, 2vw, 30px); }
.showcase-card { min-width: 0; }
.showcase-card img { display: block; width: 100%; height: auto; aspect-ratio: 16 / 10; object-fit: cover; border-radius: 5px; background: var(--vp-c-bg-soft); }
.showcase-copy { padding-top: 12px; }
.showcase-copy h3 { font-size: clamp(1.25rem, 2vw, 1.75rem); font-weight: 610; line-height: 1.25; letter-spacing: -.032em; margin: 4px 0; }
.showcase-card:hover h3 { text-decoration: underline; text-underline-offset: 4px; color: var(--accent); }
.showcases a:focus-visible { outline: 3px solid var(--accent); outline-offset: 4px; }
@media (max-width: 680px) {
  .material-studies { grid-template-columns: 1fr; gap: 24px; }
  .lumen-caption { display: grid; gap: 14px; }
  .light-switch { justify-self: start; }
  .showcase-grid { grid-template-columns: 1fr; gap: 26px; }
  .showcase-card img { aspect-ratio: 2 / 1; }
}
</style>
