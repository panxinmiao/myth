import { existsSync } from 'node:fs'
import { resolve } from 'node:path'
import { defineConfig } from 'vitepress'
import { version } from '../../package.json'

const GITHUB_REPO = 'https://github.com/panxinmiao/myth'
const SITE_URL = process.env.DOCS_SITE_URL ?? 'https://panxinmiao.github.io/myth/'
const SOCIAL_IMAGE_URL = new URL('images/myth-040-social.jpg', SITE_URL).href
// Temporary presentation builds do not change the published engine version.
const SHOWCASE = process.env.DOCS_SHOWCASE === '1'

function normalizeBase(base: string) {
  if (!base || base === '/') return '/'
  return `/${base.replace(/^\/+|\/+$/g, '')}/`
}

const BASE = normalizeBase(process.env.DOCS_BASE ?? '/')
const publicPath = (path: string) => `${BASE}${path.replace(/^\/+/, '')}`

function pageUrl(page: string) {
  let route = page.replace(/\\/g, '/').replace(/\.md$/, '')
  if (route === 'index') route = ''
  else if (route.endsWith('/index')) route = route.slice(0, -'index'.length)
  return new URL(route, SITE_URL).href
}

function isGalleryLink(url: string) {
  const path = url.replace(/[?#].*$/, '').replace(/\\/g, '/')
  return /(?:^|\/)gallery(?:\/index)?\/?$/.test(path)
}

function isEditorLink(url: string) {
  if (/^(?:[a-z][a-z\d+.-]*:|\/\/)/i.test(url)) return false
  const path = url.replace(/[?#].*$/, '').replace(/\\/g, '/')
  return /(?:^|\/)editor(?:\/|$)/.test(path)
}

function sidebarEn() {
  return [
    {
      text: 'Get started',
      collapsed: false,
      items: [
        { text: 'Documentation overview', link: '/guide/' },
        { text: 'Introduction', link: '/guide/introduction' },
        { text: 'What’s new in 0.4', link: '/guide/whats-new-0.4' },
        { text: 'Quick Start', link: '/guide/quick-start' },
        { text: 'Upgrade from 0.3 to 0.4', link: '/guide/upgrade-0.4' },
        { text: 'Feature overview', link: '/guide/features' },
        { text: 'Run the examples', link: '/guide/examples' },
        { text: 'Python bindings', link: '/guide/python' },
      ]
    },
    {
      text: 'Scenes and assets',
      collapsed: false,
      items: [
        { text: 'Scene graph', link: '/guide/scene-graph' },
        { text: 'Assets, glTF and animation', link: '/guide/assets-animation' },
        { text: 'Saving scenes and resources', link: '/guide/scene-io' },
        { text: 'Native helpers and gizmos', link: '/gizmos' },
      ]
    },
    {
      text: 'Rendering',
      collapsed: true,
      items: [
        { text: 'Render paths and frame composition', link: '/architecture/rendering-pipeline' },
        { text: 'PBR materials', link: '/advanced/pbr-materials' },
        { text: 'Material blending, depth and sorting', link: '/advanced/material-pipeline-overrides' },
        { text: 'Clustered lighting', link: '/advanced/clustered-shading' },
        { text: 'Rectangular area lights', link: '/advanced/area-lights' },
        { text: 'PCF and PCSS shadows', link: '/advanced/soft-shadows' },
        { text: 'Post-processing', link: '/advanced/post-processing' },
        { text: 'Procedural sky and atmosphere', link: '/advanced/procedural-sky' },
        { text: 'Custom shaders and post-processing', link: '/advanced/custom-shader' },
        { text: 'Shared material buffers', link: '/advanced/shared-material-buffers' },
        { text: 'Headless and offscreen rendering', link: '/advanced/headless-rendering' },
      ]
    },
    {
      text: '3D Gaussian Splatting',
      collapsed: true,
      items: [
        { text: 'Gaussian integration', link: '/advanced/3dgs-integration' },
        { text: 'Loading and streaming', link: '/advanced/3dgs-streaming' },
        { text: 'Viewer and navigation', link: '/advanced/3dgs-viewer-navigation' },
        { text: 'Gaussian runtime', link: '/architecture/gaussian-runtime' },
        { text: 'Myth Collision Stream', link: '/architecture/myth-collision-stream' },
      ]
    },
    {
      text: 'Terrain',
      collapsed: true,
      items: [
        { text: 'Terrain system', link: '/architecture/terrain-system' },
      ]
    },
    {
      text: 'Architecture reference',
      collapsed: true,
      items: [
        { text: 'Render Graph', link: '/architecture/render-graph' },
        { text: 'Async asset pipeline', link: '/architecture/asset-pipeline' },
        { text: 'Scene persistence', link: '/architecture/scene-persistence' },
        { text: 'Material system', link: '/architecture/material-system' },
      ]
    },
  ]
}

function sidebarZh() {
  return [
    {
      text: '开始使用',
      collapsed: false,
      items: [
        { text: '文档总览', link: '/zh/guide/' },
        { text: '引擎简介', link: '/zh/guide/introduction' },
        { text: '0.4 新特性', link: '/zh/guide/whats-new-0.4' },
        { text: '快速开始', link: '/zh/guide/quick-start' },
        { text: '从 0.3 升级到 0.4', link: '/zh/guide/upgrade-0.4' },
        { text: '特性总览', link: '/zh/guide/features' },
        { text: '运行示例', link: '/zh/guide/examples' },
        { text: 'Python 绑定', link: '/zh/guide/python' },
      ]
    },
    {
      text: '场景与资源',
      collapsed: false,
      items: [
        { text: '场景与节点', link: '/zh/guide/scene-graph' },
        { text: '资产、glTF 与动画', link: '/zh/guide/assets-animation' },
        { text: '场景保存与资源管理', link: '/zh/guide/scene-io' },
      ]
    },
    {
      text: '渲染',
      collapsed: true,
      items: [
        { text: '渲染路径与帧合成', link: '/zh/architecture/rendering-pipeline' },
        { text: '多视图渲染', link: '/render-views' },
        { text: 'PBR 材质', link: '/zh/advanced/pbr-materials' },
        { text: '材质混合、深度与排序', link: '/zh/advanced/material-pipeline-overrides' },
        { text: '聚类光照', link: '/zh/advanced/clustered-shading' },
        { text: '矩形区域光', link: '/zh/advanced/area-lights' },
        { text: 'PCF 与 PCSS 阴影', link: '/zh/advanced/soft-shadows' },
        { text: '后处理', link: '/zh/advanced/post-processing' },
        { text: '程序化天空与大气', link: '/zh/advanced/procedural-sky' },
        { text: '自定义着色器与后处理', link: '/zh/advanced/custom-shader' },
        { text: '无头与离屏渲染', link: '/zh/advanced/headless-rendering' },
      ]
    },
    {
      text: '3D 高斯溅射',
      collapsed: true,
      items: [
        { text: 'Gaussian 集成', link: '/zh/advanced/3dgs-integration' },
        { text: '加载与流式传输', link: '/zh/advanced/3dgs-streaming' },
        { text: '查看器与导航', link: '/zh/advanced/3dgs-viewer-navigation' },
        { text: 'Gaussian 运行时', link: '/zh/architecture/gaussian-runtime' },
        { text: 'Myth Collision Stream', link: '/zh/architecture/myth-collision-stream' },
      ]
    },
    {
      text: '地形',
      collapsed: true,
      items: [
        { text: '地形系统', link: '/zh/architecture/terrain-system' },
        { text: '地形离线工具', link: '/zh/guide/terrain-tools' },
        { text: '运行时与原点迁移', link: '/zh/guide/terrain-runtime' },
        { text: '地形材质', link: '/zh/guide/terrain-materials' },
        { text: '地表内容、道路与河流', link: '/zh/guide/terrain-content' },
        { text: '地形编辑与恢复', link: '/zh/guide/terrain-editing' },
        { text: '杉林河谷示例', link: '/zh/guide/terrain-showcase' },
        { text: '地形文件格式参考', link: '/zh/architecture/terrain-format' },
      ]
    },
    {
      text: '架构参考',
      collapsed: true,
      items: [
        { text: '世界更新、提取与渲染', link: '/zh/architecture/three-stage-frame' },
        { text: 'Render Graph 渲染图', link: '/zh/architecture/render-graph' },
        { text: '异步资源管线', link: '/zh/architecture/asset-pipeline' },
        { text: '场景持久化', link: '/zh/architecture/scene-persistence' },
        { text: '材质系统', link: '/zh/architecture/material-system' },
      ]
    },
  ]
}

function sidebarArticlesEn() {
  return [
    {
      text: 'Articles',
      collapsed: false,
      items: [
        { text: 'All Articles', link: '/articles/' },
        { text: 'MGS and the Myth 3DGS Toolchain', link: 'https://panxinmiao.github.io/myth-gaussian-toolchain/articles/myth-gaussian-toolchain' },
        { text: 'Building an SSA-based Declarative Render Graph', link: '/articles/render-graph-design' },
      ]
    }
  ]
}

function sidebarArticlesZh() {
  return [
    {
      text: '技术文章',
      collapsed: false,
      items: [
        { text: '文章列表', link: '/zh/articles/' },
        { text: 'MGS 与 Myth 3DGS 工具链', link: 'https://panxinmiao.github.io/myth-gaussian-toolchain/zh/articles/myth-gaussian-toolchain' },
        { text: '构建基于 SSA 的声明式渲染图', link: '/zh/articles/render-graph-design' },
      ]
    }
  ]
}

const searchEn = {
  provider: 'local' as const,
  options: {
    detailedView: true as const,
    translations: {
      button: {
        buttonText: 'Search',
        buttonAriaLabel: 'Search documentation'
      },
      modal: {
        displayDetails: 'Display detailed results',
        resetButtonTitle: 'Reset search',
        backButtonTitle: 'Close search',
        noResultsText: 'No results found',
        footer: {
          selectText: 'Select',
          selectKeyAriaLabel: 'Enter',
          navigateText: 'Navigate',
          navigateUpKeyAriaLabel: 'Arrow up',
          navigateDownKeyAriaLabel: 'Arrow down',
          closeText: 'Close',
          closeKeyAriaLabel: 'Escape'
        }
      }
    }
  }
}

const searchZh = {
  provider: 'local' as const,
  options: {
    detailedView: true as const,
    translations: {
      button: {
        buttonText: '搜索',
        buttonAriaLabel: '搜索文档'
      },
      modal: {
        displayDetails: '显示详细结果',
        resetButtonTitle: '清除搜索',
        backButtonTitle: '关闭搜索',
        noResultsText: '没有找到相关结果',
        footer: {
          selectText: '选择',
          selectKeyAriaLabel: '回车键',
          navigateText: '切换结果',
          navigateUpKeyAriaLabel: '向上方向键',
          navigateDownKeyAriaLabel: '向下方向键',
          closeText: '关闭',
          closeKeyAriaLabel: 'Escape 键'
        }
      }
    }
  }
}

function getEnThemeConfig() {
  return {
    nav: [
      { text: 'Documentation', link: '/guide/', activeMatch: '^/(?:(?:guide|advanced|architecture)(?:/|$)|gizmos$)' },
      { text: 'Gallery', link: '/gallery/', target: '_self' },
      { text: 'Articles', link: '/articles/', activeMatch: '^/articles/' },
      { text: 'Myth Gaussian', link: 'https://panxinmiao.github.io/myth-gaussian-toolchain/' },
      {
        text: 'More',
        items: [
          { text: 'Examples on GitHub', link: `${GITHUB_REPO}/tree/main/examples` },
          { text: 'Python bindings', link: '/guide/python' },
          { text: 'GitHub releases', link: `${GITHUB_REPO}/releases` },
        ]
      }
    ],
    sidebar: {
      '/articles/': sidebarArticlesEn(),
      '/': sidebarEn()
    },
    outline: { label: 'On this page', level: [2, 3] as [number, number] },
    docFooter: { prev: 'Previous page', next: 'Next page' },
    lastUpdated: {
      text: 'Last updated',
      formatOptions: { dateStyle: 'medium' as const, forceLocale: true }
    },
    returnToTopLabel: 'Return to top',
    sidebarMenuLabel: 'Documentation menu',
    darkModeSwitchLabel: 'Appearance',
    lightModeSwitchTitle: 'Switch to light theme',
    darkModeSwitchTitle: 'Switch to dark theme',
    langMenuLabel: 'Change language',
    skipToContentLabel: 'Skip to content',
    notFound: {
      title: 'PAGE NOT FOUND',
      quote: 'The page may have moved. Search the docs or return home to keep exploring Myth.',
      linkLabel: 'Go to the Myth Engine home page',
      linkText: 'Take me home'
    },
    editLink: {
      pattern: `${GITHUB_REPO}/edit/main/docs/:path`,
      text: 'Edit this page on GitHub'
    },
    footer: {
      message: 'Released under the MIT / Apache-2.0 dual license',
      copyright: 'Copyright © 2026-present Pan Xinmiao'
    },
    socialLinks: [{ icon: 'github', link: GITHUB_REPO, ariaLabel: 'Myth Engine on GitHub' }],
    search: searchEn,
    externalLinkIcon: true,
    i18nRouting: true
  }
}

function getZhThemeConfig() {
  return {
    nav: [
      { text: '文档', link: '/zh/guide/', activeMatch: '^(?:/zh/(?:guide|advanced|architecture)(?:/|$)|/render-views$)' },
      { text: '在线演示', link: '/gallery/', target: '_self' },
      { text: '技术文章', link: '/zh/articles/', activeMatch: '^/zh/articles/' },
      { text: 'Myth Gaussian', link: 'https://panxinmiao.github.io/myth-gaussian-toolchain/zh/' },
      {
        text: '更多',
        items: [
          { text: 'GitHub 示例', link: `${GITHUB_REPO}/tree/main/examples` },
          { text: 'Python 绑定', link: '/zh/guide/python' },
          { text: 'GitHub 版本发布', link: `${GITHUB_REPO}/releases` },
        ]
      }
    ],
    sidebar: {
      '/zh/articles/': sidebarArticlesZh(),
      '/zh/': sidebarZh()
    },
    outline: { label: '本页大纲', level: [2, 3] as [number, number] },
    docFooter: { prev: '上一页', next: '下一页' },
    lastUpdated: {
      text: '最后更新于',
      formatOptions: { dateStyle: 'medium' as const, forceLocale: true }
    },
    returnToTopLabel: '回到顶部',
    sidebarMenuLabel: '文档导航',
    darkModeSwitchLabel: '外观',
    lightModeSwitchTitle: '切换到浅色主题',
    darkModeSwitchTitle: '切换到深色主题',
    langMenuLabel: '切换语言',
    skipToContentLabel: '跳到主要内容',
    notFound: {
      title: '页面未找到',
      quote: '页面可能已经移动。你可以搜索文档，或返回首页继续探索 Myth。',
      linkLabel: '返回 Myth Engine 首页',
      linkText: '返回首页'
    },
    editLink: {
      pattern: `${GITHUB_REPO}/edit/main/docs/:path`,
      text: '在 GitHub 上编辑此页'
    },
    footer: {
      message: '基于 MIT / Apache-2.0 双协议发布',
      copyright: 'Copyright © 2026-present Pan Xinmiao'
    },
    socialLinks: [{ icon: 'github', link: GITHUB_REPO, ariaLabel: '在 GitHub 上查看 Myth Engine' }],
    search: searchZh,
    externalLinkIcon: true,
    i18nRouting: true
  }
}

export default defineConfig({
  title: 'Myth Engine',
  description: 'A developer-focused, cross-platform Rust rendering engine for real-time 3D across native, WebGPU, and Python.',
  appearance: 'dark',
  base: BASE,
  lastUpdated: true,
  cleanUrls: true,
  // Keep editor docs unpublished until the editor is ready.
  // Excluding pages also removes them from local search and the sitemap.
  srcExclude: ['editor/**', 'zh/editor/**'],
  // Gallery is assembled into dist/ after the VitePress build.
  ignoreDeadLinks: [isGalleryLink],
  outDir: '../dist',

  vite: {
    build: {
      emptyOutDir: true
    }
  },

  head: [
    ['link', { rel: 'icon', type: 'image/svg+xml', href: publicPath('/favicon.svg') }],
    ['meta', { name: 'application-name', content: 'Myth Engine' }],
    ['meta', { name: 'theme-color', content: '#f6f6f7', media: '(prefers-color-scheme: light)' }],
    ['meta', { name: 'theme-color', content: '#1b1b1f', media: '(prefers-color-scheme: dark)' }],
    ['meta', { property: 'og:site_name', content: 'Myth Engine' }]
  ],

  sitemap: {
    hostname: SITE_URL
  },

  transformPageData(pageData, { siteConfig }) {
    const page = pageData.relativePath.replace(/\\/g, '/')
    const counterpart = page.startsWith('zh/') ? page.slice('zh/'.length) : `zh/${page}`
    pageData.frontmatter.hasTranslation = existsSync(resolve(siteConfig.srcDir, counterpart))
    if (SHOWCASE) pageData.frontmatter.showcaseVersion = version
  },

  transformHead({ page, siteConfig, pageData, title, description }) {
    if (page === '404.md' || pageData.isNotFound) {
      return [['meta', { name: 'robots', content: 'noindex, nofollow' }]]
    }

    const normalizedPage = page.replace(/\\/g, '/')
    const isZh = normalizedPage.startsWith('zh/')
    const englishPage = isZh ? normalizedPage.slice('zh/'.length) : normalizedPage
    const chinesePage = isZh ? normalizedPage : `zh/${normalizedPage}`
    const canonicalUrl = pageUrl(normalizedPage)
    const englishUrl = pageUrl(englishPage)
    const chineseUrl = pageUrl(chinesePage)
    const hasEnglish = existsSync(resolve(siteConfig.srcDir, englishPage))
    const hasChinese = existsSync(resolve(siteConfig.srcDir, chinesePage))
    const pageType = /(^|\/)(articles|releases)\//.test(normalizedPage) ? 'article' : 'website'

    const tags: Array<[string, Record<string, string>]> = [
      ['link', { rel: 'canonical', href: canonicalUrl }],
      ['meta', { property: 'og:type', content: pageType }],
      ['meta', { property: 'og:title', content: title }],
      ['meta', { property: 'og:description', content: description }],
      ['meta', { property: 'og:url', content: canonicalUrl }],
      ['meta', { property: 'og:image', content: SOCIAL_IMAGE_URL }],
      ['meta', { property: 'og:image:type', content: 'image/jpeg' }],
      ['meta', { property: 'og:image:width', content: '1200' }],
      ['meta', { property: 'og:image:height', content: '630' }],
      ['meta', { property: 'og:image:alt', content: isZh ? 'Myth Engine 0.4 星仪概念封面' : 'Myth Engine 0.4 orbital key art' }],
      ['meta', { property: 'og:locale', content: isZh ? 'zh_CN' : 'en_US' }],
      ['meta', { property: 'og:locale:alternate', content: isZh ? 'en_US' : 'zh_CN' }],
      ['meta', { name: 'twitter:card', content: 'summary_large_image' }],
      ['meta', { name: 'twitter:title', content: title }],
      ['meta', { name: 'twitter:description', content: description }],
      ['meta', { name: 'twitter:image', content: SOCIAL_IMAGE_URL }],
      ['meta', { name: 'twitter:image:alt', content: isZh ? 'Myth Engine 0.4 星仪概念封面' : 'Myth Engine 0.4 orbital key art' }]
    ]

    if (hasEnglish) {
      tags.push(['link', { rel: 'alternate', hreflang: 'en-US', href: englishUrl }])
      tags.push(['link', { rel: 'alternate', hreflang: 'x-default', href: englishUrl }])
    }
    if (hasChinese) {
      tags.push(['link', { rel: 'alternate', hreflang: 'zh-CN', href: chineseUrl }])
    }

    return tags
  },

  markdown: {
    config(md) {
      md.core.ruler.push('myth-document-links', (state) => {
        for (const block of state.tokens) {
          let hiddenLink = false
          for (const token of block.children ?? []) {
            if (token.type === 'link_open') {
              const href = token.attrGet('href') ?? ''
              // Gallery is a separate app. VitePress skips its base rewrite for targeted links.
              if (/^\/gallery(?:[/?#]|$)/.test(href)) {
                token.attrSet('href', publicPath(href))
                token.attrSet('target', token.attrGet('target') ?? '_self')
              }
              // Links to unpublished editor docs render as plain text.
              hiddenLink = isEditorLink(href)
            } else if (token.type !== 'link_close') {
              continue
            }
            if (hiddenLink) {
              const closing = token.type === 'link_close'
              token.type = 'text'
              token.tag = ''
              token.nesting = 0
              token.attrs = null
              token.content = ''
              if (closing) hiddenLink = false
            }
          }
        }
      })
      const defaultFence = md.renderer.rules.fence?.bind(md.renderer.rules)
      md.renderer.rules.fence = (tokens, idx, options, env, self) => {
        const token = tokens[idx]
        const language = token.info.trim().split(/\s+/, 1)[0]
        if (language !== 'mermaid') {
          return defaultFence ? defaultFence(tokens, idx, options, env, self) : self.renderToken(tokens, idx, options)
        }

        const id = `mermaid-${idx}`
        const graph = encodeURIComponent(token.content)
        return `<LazyMermaid id="${id}" graph="${graph}"></LazyMermaid>`
      }
    }
  },

  // VitePress discovers the local-search indexer from the global theme
  // config at build time. Locale configs below then provide translated UI.
  themeConfig: {
    search: { provider: 'local' }
  },

  locales: {
    root: {
      label: 'English',
      lang: 'en-US',
      description: 'A developer-focused, cross-platform Rust rendering engine for real-time 3D across native, WebGPU, and Python.',
      themeConfig: getEnThemeConfig()
    },
    zh: {
      label: '简体中文',
      lang: 'zh-CN',
      link: '/zh/',
      description: '面向开发者、覆盖原生平台、WebGPU 与 Python 的跨平台 Rust 实时 3D 渲染引擎。',
      themeConfig: getZhThemeConfig()
    }
  }
})
