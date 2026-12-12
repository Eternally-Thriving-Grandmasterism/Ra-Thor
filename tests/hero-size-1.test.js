/* HERO-SIZE-1: static check of the landing hero sizing rules.
 * HERO-FIT-GROK-CREDIT-1 (Dec 7, Mate: "Have the still, then animate video when loaded"): the hero is a stage.
 * The still shows first at every width, whole (object-fit: contain), the loop fades in only after canplaythrough,
 * and the sides of a stage wider than the art show a blurred copy of the same poster in house colours. */
var fs = require('fs'), path = require('path'), assert = require('assert');
var root = path.join(__dirname, '..');
var html = fs.readFileSync(path.join(root, 'index.html'), 'utf8');
var js = fs.readFileSync(path.join(root, 'js/home-hero.js'), 'utf8');
assert(!/min\(72vw, 16\.5rem\)/.test(html), 'old 16.5rem cap must be gone');
assert(html.indexOf('width: min(90vw, calc(min(55svh, 100svh - 330px) * 784 / 1168));') === -1, 'old small 55svh phone cap must be gone');
assert(html.indexOf('minmax(0, min(44%, calc(min(78vh, 46rem) * 640 / 954)))') === -1, 'old narrow desktop column must be gone');
assert(html.indexOf('max-height: calc(100svh - 300px);') !== -1, 'phone stage height leaves room for the nav and the wordmark');
assert(html.indexOf('max-height: min(calc(100svh - 180px), 60rem);') !== -1, 'side-by-side stage height rule');
assert(html.indexOf('grid-template-columns: minmax(0, 0.85fr) minmax(0, 1.15fr);') !== -1, 'side-by-side column rule');
assert(html.indexOf('@media (max-width: 639.98px), (max-width: 959.98px) and (orientation: portrait) {') !== -1, 'phones and portrait tablets stack, figure first');
assert(html.indexOf('width: min(calc(100vw - 4rem), 84rem);') !== -1, 'wide screens let the hero row grow past the page column');
// CANON-V34-HOME-HERO-1 (Mate, Dec 11 2026, 11:38 PM ET: "Finish Rathor.ai website art here ..."): the home hero is the Canon v3.4 master still (assets/art/rathorai-hero-canon34-720x960.jpg, a straight resize of A10), with no video until a v3.4 loop passes the canon gate; the cape loop files stay on disk, unreferenced.
assert(/aspect-ratio: 720 \/ 960;/.test(html) && !/aspect-ratio: 768 \/ 1152;/.test(html), 'stage and art use the 3:4 Canon v3.4 still ratio');
assert(/object-fit: contain;/.test(html), 'art is never cropped');
assert(/border-radius: 1\.15rem;/.test(html), 'rounded corners kept');
assert(/rgba\(240, 211, 106, 0\.38\)/.test(html), 'gold border kept');
assert(html.indexOf("background: url('/assets/art/rathorai-hero-canon34-720x960.jpg') center / cover no-repeat;") !== -1, 'side fill is a blurred copy of the same poster');
assert(/filter: blur\(\d+px\)/.test(html), 'side fill is blurred');
assert(html.indexOf('container-name: rthero;') !== -1 && html.indexOf('@container rthero (min-aspect-ratio: 756 / 960)') !== -1, 'edge feather only when the stage is wider than the art');
assert(html.indexOf('video[data-rt-live="1"][data-rt-ready="1"] { opacity: 1; }') !== -1, 'video fades in only when ready');
assert(/video\[data-rt-live="1"\] \{\s*z-index: 2;\s*opacity: 0;\s*transition: opacity 0\.9s ease;/.test(html), 'video starts transparent and fades');
assert(js.indexOf("video.addEventListener('canplaythrough', markReady);") !== -1, 'ready means canplaythrough');
assert(js.indexOf("video.addEventListener('error', giveUp, true);") !== -1, 'a failed load keeps the still');
assert(/var HERO_READY_MS = \d+;/.test(js) && js.indexOf('giveUp();') !== -1, 'a slow load keeps the still');
var api = require(path.join(root, 'js/home-hero.js'));
assert(api.heroLoopAllowed({ reducedMotion: false, narrow: true, saveData: false, effectiveType: '4g' }) === true, 'phones get the loop on a fast connection');
assert(api.heroLoopAllowed({ reducedMotion: true, narrow: true, saveData: false, effectiveType: '4g' }) === false, 'reduced motion keeps the still');
assert(api.heroLoopAllowed({ reducedMotion: false, narrow: true, saveData: true, effectiveType: '4g' }) === false, 'saveData keeps the still');
assert(api.heroLoopAllowed({ reducedMotion: false, narrow: false, saveData: false, effectiveType: '3g' }) === false, '3g keeps the still');
assert(api.heroVideoAllowed({ reducedMotion: false, narrow: true, saveData: false, effectiveType: '4g' }) === false, 'the shared reel gate still skips narrow screens');
console.log('hero-size-1 ok');
