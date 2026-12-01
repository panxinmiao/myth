<script setup lang="ts">
import { computed } from 'vue'
import { useData, withBase } from 'vitepress'
import HomeShowcases from './HomeShowcases.vue'
import HeroVideo from './HeroVideo.vue'
import { version } from '../../../../package.json'

const { lang, frontmatter } = useData()
const zh = computed(() => lang.value === 'zh-CN')
const local = (path: string) => withBase((zh.value ? '/zh' : '') + path)
const gallery = withBase('/gallery/')
const versionLabel = computed(() => {
  if (version.includes('-rc.')) return zh.value ? '候选版本' : 'Release candidate'
  return zh.value ? '版本导览' : 'Release guide'
})
</script>

<template>
  <main class="release-home">
    <header class="cover">
      <picture>
        <source media="(max-width: 740px)" :srcset="withBase('/images/aperture-study-mobile.webp')" width="1040" height="800">
        <img class="cover-art" :src="withBase('/images/aperture-study-cover.webp')"
          :alt="zh ? '三层弯曲金属叶片围绕轴心，分别反射冷蓝与铜色的面光源。' : 'Three layers of curved metal vanes reflecting blue and copper light around a central hub.'"
          width="2400" height="1000" fetchpriority="high">
      </picture>
      <div class="cover-inner measure">
        <a class="version" :href="local('/guide/whats-new-0.4')">
          <span class="version-mark" aria-hidden="true"></span>
          {{ version }} <span class="version-line" aria-hidden="true"></span> {{ versionLabel }}
        </a>
        <h1>Myth<span>Engine</span></h1>
        <p class="intro">{{ frontmatter.intro }}</p>
        <div class="actions">
          <a class="button primary" :href="local('/guide/quick-start')">{{ zh ? '快速开始' : 'Quick start' }}</a>
          <a class="button secondary" :href="gallery" target="_self">{{ zh ? '打开在线演示' : 'Open live gallery' }}</a>
        </div>
      </div>
      <a class="art-credit" :href="local('/guide/examples#aperture-study')">
        {{ zh ? '光阑习作' : 'Aperture Study' }}
      </a>
    </header>

    <HomeShowcases />

    <section class="inside measure" aria-labelledby="inside-title">
      <div class="inside-lead">
        <h2 id="inside-title">{{ zh ? '0.4 新特性' : 'What’s new in 0.4' }}</h2>
        <a class="text-link" :href="local('/guide/whats-new-0.4')">{{ zh ? '阅读版本导览' : 'Explore the release' }}</a>
      </div>
      <div class="topic-list">
        <a v-for="topic in frontmatter.topics" :key="topic.path" :href="local(topic.path)" class="topic">
          <h3>{{ topic.title }}</h3>
          <span class="topic-feature">{{ topic.tag }}</span>
        </a>
      </div>
    </section>

    <section class="start measure" aria-labelledby="start-title">
      <div class="start-copy">
        <h2 id="start-title">{{ zh ? '渲染第一帧' : 'Render your first frame' }}</h2>
        <p>{{ zh ? '在 0.4 源码根目录运行，需 Rust 1.92+。' : 'From the 0.4 checkout, with Rust 1.92+.' }}</p>
        <pre><code>cargo run --locked --release --example hello_triangle</code></pre>
        <div class="resource-links">
          <a class="text-link" :href="local('/guide/')">{{ zh ? '开发文档' : 'Documentation' }}</a>
          <a class="text-link" :href="local('/guide/upgrade-0.4')">{{ zh ? '从 0.3 迁移' : 'Migrate from 0.3' }}</a>
          <a class="text-link" :href="local('/guide/python')">{{ zh ? 'Python 绑定' : 'Python bindings' }}</a>
        </div>
      </div>
      <a class="orrery" :href="gallery + '?example=myth_orrery'" target="_self">
        <HeroVideo />
        <span>{{ zh ? '体验 Myth Orrery' : 'Play Myth Orrery' }}</span>
      </a>
    </section>
  </main>
</template>

<style scoped>
.release-home {
  --measure: min(1232px, calc(100% - clamp(40px, 10vw, 160px)));
  --accent: var(--vp-c-brand-1);
  background: var(--vp-c-bg);
  color: var(--vp-c-text-1);
}
.measure { width: var(--measure); margin-inline: auto; }
.cover {
  position: relative;
  isolation: isolate;
  overflow: hidden;
  background: #101119;
  color: #f7f7f6;
}
.cover-art {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  object-fit: cover;
  object-position: 68% center;
  z-index: -2;
}
.cover::after {
  content: '';
  position: absolute;
  inset: 0;
  z-index: -1;
  background: linear-gradient(90deg, #101118ba, #10111838 45%, transparent 67%);
}
.cover-inner { padding-block: clamp(48px, 4.8vw, 84px) clamp(54px, 5vw, 88px); }
.version, .art-credit, .topic-feature, .orrery span {
  font-family: var(--vp-font-family-mono);
  font-size: .8rem;
  font-weight: 550;
  letter-spacing: .065em;
}
.version { color: #ffb08a; display: inline-flex; align-items: center; gap: 12px; text-transform: uppercase; }
.version-mark { display: block; width: 13px; height: 13px; border: 2px solid currentColor; border-radius: 50%; transform: skew(-18deg); }
.version-line { width: 21px; height: 1px; background: currentColor; opacity: .6; }
.cover h1 {
  margin: 28px 0 20px -.055em;
  font-size: clamp(5.5rem, 8.8vw, 9.8rem);
  font-weight: 650;
  line-height: .85;
  letter-spacing: -.077em;
}
.cover h1 span { display: block; }
.intro { max-width: min(460px, 43%); color: #e4e1e6; font-size: clamp(1.05rem, 1.35vw, 1.3rem); line-height: 1.5; text-wrap: balance; }
.actions, .resource-links { display: flex; align-items: center; flex-wrap: wrap; gap: 12px; }
.actions { margin-top: 26px; }
.button { display: inline-flex; align-items: center; justify-content: center; min-height: 44px; padding: 9px 20px; border-radius: 5px; font-size: .96rem; font-weight: 650; }
.primary { background: #ffac84; color: #28170e; }
.primary:hover { background: #ffc4a9; }
.secondary { border: 1px solid #9998a4; color: #fff; background: #15141ac9; }
.secondary:hover { background: #34343c; }
.art-credit { position: absolute; right: 2.5%; bottom: 16px; padding: 2px 8px; color: #ede7eb; background: #101118bd; font-size: .75rem; }
.art-credit:hover { text-decoration: underline; text-underline-offset: 3px; }
.inside { display: grid; grid-template-columns: .82fr 1.18fr; gap: 7%; padding: clamp(48px, 6vw, 88px) 0; border-top: 1px solid var(--vp-c-divider); }
.release-home h2 { margin: 0; font-size: clamp(2rem, 3.85vw, 3.8rem); font-weight: 600; line-height: 1.08; letter-spacing: -.05em; }
.start-copy p { color: var(--vp-c-text-2); max-width: 39ch; line-height: 1.65; margin: 18px 0; }
.inside-lead .text-link { display: inline-block; margin-top: 16px; }
.text-link { font-weight: 600; color: var(--accent); text-decoration: underline; text-underline-offset: 4px; }
.topic { padding: 18px 0; display: flex; align-items: baseline; gap: 18px; justify-content: space-between; border-bottom: 1px solid var(--vp-c-divider); }
.topic:first-child { padding-top: 0; }
.topic h3 { font-weight: 620; font-size: clamp(1.12rem, 1.65vw, 1.45rem); line-height: 1.35; letter-spacing: -.025em; }
.topic:hover h3, .orrery:hover span { color: var(--accent); text-decoration: underline; text-underline-offset: 4px; }
.topic-feature { flex-shrink: 0; color: var(--accent); }
.start { position: relative; display: grid; grid-template-columns: 1fr minmax(180px, 26%); align-items: center; gap: 5%; background: var(--vp-c-bg-soft); border: 1px solid var(--vp-c-divider); border-radius: 10px; padding: clamp(24px, 4vw, 60px); margin-bottom: 60px; }
.start-copy { min-width: 0; }
.start-copy p { max-width: 54ch; }
.start pre { white-space: pre-wrap; overflow-wrap: anywhere; background: var(--vp-c-bg); padding: 13px 16px; border-left: 3px solid var(--accent); font-size: .9rem; line-height: 1.6; }
.resource-links { gap: 10px 22px; margin-top: 18px; }
.orrery { display: block; position: relative; text-align: center; }
.orrery span { display: block; color: var(--vp-c-text-2); }
.release-home a:focus-visible { outline: 3px solid #ef825a; outline-offset: 4px; }
@media (max-width: 740px) {
  .cover-art { height: 62%; object-position: 79% 32%; }
  .cover { background: #101119; }
  .cover::after { background: linear-gradient(0deg, #101119 34%, #101119eb 42%, transparent 69%); }
  .cover-inner { padding: clamp(185px, 47vw, 295px) 0 30px; }
  .cover h1 { font-size: clamp(3.8rem, 12vw, 5.2rem); margin: 15px 0 12px; }
  .cover h1 span { display: inline; margin-left: .15em; }
  .intro { max-width: 440px; font-size: 1.03rem; }
  .actions { margin-top: 20px; }
  .art-credit { top: 10px; right: 10px; bottom: auto; }
  .inside { grid-template-columns: 1fr; gap: 30px; }
  .start { grid-template-columns: 1fr; }
  .orrery { width: min(200px, 72%); margin: 22px auto 0; }
}
@media (max-width: 380px) {
  .topic { display: block; }
  .topic-feature { display: block; margin-top: 6px; }
}
</style>
