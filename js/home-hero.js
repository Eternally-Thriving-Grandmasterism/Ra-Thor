/* Home hero — still image first. Attach the muted mp4 only when motion and
 * network allow (width does not matter: phones on a fast connection get the
 * loop too). Without this script the picture remains.
 * window.rtMutedClip is the same gate the home X reel uses.
 * Contact: info@Rathor.ai
 */
(function () {
  'use strict';

  // HERO-V3-1: the canon v3 loop is the live hero. The older heroes stay in
  // /assets/art, kept unchanged for a later revert or for another page:
  // rathor-hero-thunder-stand.mp4 and .jpg, and
  // rathor-hero-living-thunder.mp4 and .jpg.
  // HERO-V3-CAPE-1: the cape canon loop is the live hero. The first v3 loop
  // (rathorai-hero-v3-loop.mp4 and -poster.jpg) stays on disk, unchanged.
  // HERO-BOSS-MODE-LOOP-1 (Mate, Dec 12 2026): the Boss Mode Grok Imagine loop is the live hero; the cape and v3 loops stay on disk, unreferenced.
  // HERO-BOSS-MODE-UNLINK-1 (PATSAGi Councils 9-0, Dec 23 2026): the Boss Mode loop is unlinked from the live Home hero,
  // retiring Mate's Dec 12 2026 choice, because its pommel and hammer head are off canon. The sealed Canon v3.4 still
  // rathorai-hero-canon34-720x960.jpg is what Home shows. The Boss Mode mp4 stays on disk, unreferenced. No loop is attached
  // until a new canon loop passes QC; the older cape and v3 loops are not used as a fallback.
  var MP4 = '';
  var POSTER = '/assets/art/rathorai-hero-canon34-720x960.jpg';

  function heroVideoAllowed(env) {
    env = env || {};
    if (env.reducedMotion) return false;
    if (env.saveData) return false;
    var kind = env.effectiveType || '';
    if (kind === 'slow-2g' || kind === '2g' || kind === '3g') return false;
    if (env.narrow) return false;
    return true;
  }

  function readEnv() {
    var reduced = false;
    var narrow = false;
    try { reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches; } catch (e1) {}
    try { narrow = window.matchMedia('(max-width: 640px)').matches; } catch (e2) {}
    var conn = navigator.connection || navigator.mozConnection || navigator.webkitConnection || null;
    return {
      reducedMotion: reduced,
      narrow: narrow,
      saveData: !!(conn && conn.saveData),
      effectiveType: conn && conn.effectiveType ? String(conn.effectiveType) : ''
    };
  }

  function silence(video) {
    video.defaultMuted = true;
    video.muted = true;
    video.volume = 0;
  }

  function releaseMutedClip(video) {
    if (!video) return;
    video.pause();
    silence(video);
    video.removeAttribute('src');
    video.removeAttribute('poster');
    var nodes = video.querySelectorAll('source');
    for (var i = 0; i < nodes.length; i++) nodes[i].parentNode.removeChild(nodes[i]);
    video.removeAttribute('data-rt-live');
    try { video.load(); } catch (e3) {}
  }

  function bindMutedClip(video, src, poster, preload) {
    if (!video || video.getAttribute('data-rt-live') === '1') return;
    silence(video);
    video.setAttribute('muted', '');
    video.autoplay = true;
    video.loop = true;
    video.playsInline = true;
    video.preload = preload || 'none';
    video.setAttribute('aria-hidden', 'true');
    video.controls = false;
    if (poster) video.poster = poster;
    var source = document.createElement('source');
    source.type = 'video/mp4';
    source.src = src;
    video.appendChild(source);
    video.setAttribute('data-rt-live', '1');
    try { video.load(); } catch (e4) {}
    var pending = video.play();
    if (pending && typeof pending.catch === 'function') pending.catch(function () {});
  }

  function pauseMutedClip(video) {
    if (!video) return;
    video.pause();
    silence(video);
  }

  function watchEnv(onChange) {
    function watch(mq) {
      if (!mq) return;
      if (typeof mq.addEventListener === 'function') mq.addEventListener('change', onChange);
      else if (typeof mq.addListener === 'function') mq.addListener(onChange);
    }
    try { watch(window.matchMedia('(prefers-reduced-motion: reduce)')); } catch (e5) {}
    try { watch(window.matchMedia('(max-width: 640px)')); } catch (e6) {}
    var conn = navigator.connection || navigator.mozConnection || navigator.webkitConnection;
    if (conn && typeof conn.addEventListener === 'function') conn.addEventListener('change', onChange);
  }

  var rtMutedClip = {
    heroVideoAllowed: heroVideoAllowed,
    readEnv: readEnv,
    silence: silence,
    bind: bindMutedClip,
    release: releaseMutedClip,
    pause: pauseMutedClip,
    watchEnv: watchEnv
  };
  if (typeof window !== 'undefined') {
    window.rtHomeHeroVideoAllowed = heroVideoAllowed;
    window.rtMutedClip = rtMutedClip;
  }
  if (typeof module !== 'undefined' && module.exports) module.exports = rtMutedClip;

  // HERO-FIT-GROK-CREDIT-1 (Dec 7, Mate: "Have the still, then animate video when loaded"):
  // the home hero shows its still first at every width, phones included. The loop is attached
  // when motion and network allow (reduced motion, saveData, slow-2g/2g/3g still keep the still),
  // and it fades in only after canplaythrough. On error, or if it is not ready within
  // HERO_READY_MS, it is released and the still stays. The shared heroVideoAllowed gate used by
  // the home X reel is unchanged; only the hero ignores the narrow-width rule.
  var HERO_READY_MS = 12000;

  function heroLoopAllowed(env) {
    var e = {};
    env = env || {};
    for (var k in env) if (Object.prototype.hasOwnProperty.call(env, k)) e[k] = env[k];
    e.narrow = false;
    return heroVideoAllowed(e);
  }
  if (typeof window !== 'undefined') window.rtHomeHeroLoopAllowed = heroLoopAllowed;
  rtMutedClip.heroLoopAllowed = heroLoopAllowed;

  function boot() {
    var figure = document.getElementById('rt-home-hero');
    if (!figure) return;
    var video = figure.querySelector('video');
    if (!video) return;
    var readyTimer = null;
    var gaveUp = false;

    function clearReady() {
      if (readyTimer) { clearTimeout(readyTimer); readyTimer = null; }
      video.removeAttribute('data-rt-ready');
    }

    function giveUp() {
      gaveUp = true;
      clearReady();
      releaseMutedClip(video);
    }

    function markReady() {
      if (video.getAttribute('data-rt-live') !== '1') return;
      if (readyTimer) { clearTimeout(readyTimer); readyTimer = null; }
      video.setAttribute('data-rt-ready', '1');
    }

    video.addEventListener('canplaythrough', markReady);
    video.addEventListener('error', giveUp, true);

    function attach() {
      if (!MP4) return; // HERO-BOSS-MODE-UNLINK-1: no live loop, the still stays
      if (gaveUp) return;
      if (video.getAttribute('data-rt-live') === '1') return;
      if (!heroLoopAllowed(readEnv())) return;
      var still = figure.querySelector('img');
      var poster = (still && still.currentSrc) ? still.currentSrc : POSTER;
      clearReady();
      bindMutedClip(video, MP4, poster, 'metadata');
      readyTimer = setTimeout(function () {
        if (video.getAttribute('data-rt-ready') !== '1') giveUp();
      }, HERO_READY_MS);
    }

    function sync() {
      if (heroLoopAllowed(readEnv())) attach();
      else { clearReady(); releaseMutedClip(video); }
    }

    video.addEventListener('volumechange', function () {
      if (!video.muted || video.volume !== 0) silence(video);
    });

    watchEnv(sync);

    if (!heroLoopAllowed(readEnv())) {
      releaseMutedClip(video);
      return;
    }
    function afterPaint() {
      if (window.requestAnimationFrame) {
        window.requestAnimationFrame(function () { window.requestAnimationFrame(sync); });
      } else {
        sync();
      }
    }
    afterPaint();
  }

  if (typeof document === 'undefined' || !document.getElementById) return;
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();
})();
