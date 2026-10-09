import DefaultTheme from 'vitepress/theme'
import { useData } from 'vitepress'
import { defineComponent, h, watchEffect } from 'vue'
import HeroVideo from './components/HeroVideo.vue'
import LazyMermaid from './components/LazyMermaid.vue'
import './custom.css'

export default {
  extends: DefaultTheme,
  enhanceApp({ app }: { app: { component: (name: string, component: typeof LazyMermaid) => void } }) {
    app.component('LazyMermaid', LazyMermaid)
  },
  Layout: defineComponent({
    setup() {
      const { frontmatter, theme } = useData()
      watchEffect(() => {
        // VitePress resolves a separate theme config for each route. A page
        // without a translation should link to the selected locale's home.
        theme.value.i18nRouting = frontmatter.value.hasTranslation !== false
      })
      return () => h(DefaultTheme.Layout, null, {
        'nav-bar-title-after': () => frontmatter.value.showcaseVersion
          ? h('span', { class: 'myth-showcase-version' }, frontmatter.value.showcaseVersion)
          : null,
        // An engine-rendered demo video in the hero image area (right side).
        'home-hero-image': () => h(HeroVideo)
      })
    }
  })
}
