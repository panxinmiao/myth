<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref } from 'vue'
import { useData, withBase } from 'vitepress'

const { frontmatter } = useData()
const player = ref<HTMLVideoElement>()
const allowMotion = ref(false)
const failed = ref(false)
const showVideo = ref(false)
const playing = ref(false)
let preference: MediaQueryList | undefined

function updateMotion() {
  showVideo.value = false
  playing.value = false
  allowMotion.value = !preference?.matches
}

onMounted(() => {
  if (!document.createElement('video').canPlayType('video/webm; codecs="vp9"')) return
  preference = window.matchMedia('(prefers-reduced-motion: reduce)')
  updateMotion()
  preference.addEventListener('change', updateMotion)
})
onBeforeUnmount(() => preference?.removeEventListener('change', updateMotion))

function showPoster() {
  failed.value = true
  showVideo.value = false
  playing.value = false
}

function onPlaying() {
  const video = player.value
  if (!video) return
  if (!showVideo.value) {
    // Some decoders play VP9 but discard its alpha channel. The corner of
    // the actual Orrery frame is transparent throughout the animation.
    const sample = document.createElement('canvas')
    sample.width = sample.height = 1
    const context = sample.getContext('2d')
    if (!context) return showPoster()
    try {
      context.drawImage(video, 0, 0, 1, 1, 0, 0, 1, 1)
      if (context.getImageData(0, 0, 1, 1).data[3] > 8) return showPoster()
    } catch {
      return showPoster()
    }
    showVideo.value = true
  }
  playing.value = true
}

function togglePlayback() {
  const video = player.value
  if (!video) return
  if (video.paused) video.play().catch(showPoster)
  else video.pause()
}
</script>

<template>
  <div class="home-art">
    <a class="orrery" :class="{ animated: showVideo }" :href="withBase(frontmatter.hero.sceneLink.link)"
      target="_self" :aria-label="frontmatter.hero.sceneLink.text" :title="frontmatter.hero.sceneLink.text">
      <img :src="withBase(frontmatter.hero.image.src)" :alt="frontmatter.hero.image.alt"
        width="480" height="480" fetchpriority="high">
      <video v-if="allowMotion && !failed" ref="player" :src="withBase(frontmatter.hero.motion.src)"
        width="480" height="480" muted autoplay loop playsinline aria-hidden="true" tabindex="-1"
        @playing="onPlaying" @pause="playing = false" @error="showPoster" />
    </a>
    <button v-if="showVideo" type="button" :aria-label="playing ? frontmatter.hero.motion.pause : frontmatter.hero.motion.play"
      :title="playing ? frontmatter.hero.motion.pause : frontmatter.hero.motion.play" @click="togglePlayback">
      <span aria-hidden="true" :class="playing ? 'pause-icon' : 'play-icon'" />
    </button>
  </div>
</template>

<style scoped>
.home-art { position: relative; isolation: isolate; width: 100%; margin: 0 auto; }
.home-art::before {
  content: '';
  position: absolute;
  inset: 8% 6% 2%;
  border-radius: 50%;
  background: linear-gradient(-45deg, var(--vp-c-brand-3) 30%, var(--vp-c-brand-1) 70%);
  filter: blur(80px);
  opacity: .4;
  pointer-events: none;
}
.orrery {
  position: relative;
  display: block;
  width: 100%;
  aspect-ratio: 1;
}
.orrery img, .orrery video {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  object-fit: contain;
}
.orrery video, .orrery.animated img { opacity: 0; }
.orrery.animated video { opacity: 1; }
.home-art button {
  position: absolute;
  right: 8%;
  bottom: 12%;
  display: grid;
  place-items: center;
  width: 36px;
  height: 36px;
  border-radius: 50%;
  background: var(--vp-c-bg-soft);
  color: var(--vp-c-text-2);
}
.home-art button:hover { color: var(--vp-c-brand-1); }
.home-art :is(a, button):focus-visible { outline: 2px solid var(--vp-c-brand-1); outline-offset: 2px; }
@media (hover: hover) {
  .home-art:not(:hover):not(:focus-within) button { opacity: 0; pointer-events: none; }
}
@media (prefers-reduced-motion: reduce) {
  .home-art::before { filter: blur(64px); opacity: .28; }
}
.pause-icon { width: 8px; height: 10px; border-inline: 3px solid currentColor; }
.play-icon { border-block: 5px solid transparent; border-left: 8px solid currentColor; }
</style>
