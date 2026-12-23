/* RATHOR-HERO-LANDING-1: portrait hero on index.html only.
 * RATHOR-HERO-LT-1: Home plays Living Thunder. The older portrait stays on disk.
 * HERO-VIDEO-2: Home plays Thunder Stand. Living Thunder stays on disk as the backup.
 * HERO-V3-1: Home plays the canon v3 loop. Thunder Stand and Living Thunder stay on disk, byte-identical.
 * Still image is the default. The mp4 is attached by js/home-hero.js.
 */
var fs = require('fs');
var path = require('path');
var root = path.join(__dirname, '..');

function assert(cond, msg) {
  if (!cond) throw new Error(msg);
}

function read(rel) {
  return fs.readFileSync(path.join(root, rel), 'utf8');
}

var mp4 = path.join(root, 'assets/art/hero-home-rathor.mp4');
var poster784 = path.join(root, 'assets/art/hero-home-rathor-poster-784.webp');
var poster480 = path.join(root, 'assets/art/hero-home-rathor-poster-480.webp');
assert(fs.existsSync(mp4), 'older mp4 must stay on disk');
assert(fs.existsSync(poster784), 'older 784 poster must stay on disk');
assert(fs.existsSync(poster480), 'older 480 poster must stay on disk');
assert(fs.statSync(mp4).size === 1071652, 'older mp4 must stay the supplied 1071652-byte file');
assert(fs.statSync(poster784).size === 157794, 'older 784 poster must stay the supplied 157794-byte file');
assert(fs.statSync(poster480).size === 68096, 'older 480 poster must stay the supplied 68096-byte file');

var liveMp4 = path.join(root, 'assets/art/rathor-hero-living-thunder.mp4');
var livePoster = path.join(root, 'assets/art/rathor-hero-living-thunder.jpg');
assert(fs.existsSync(liveMp4), 'living thunder backup mp4 must stay on disk');
assert(fs.existsSync(livePoster), 'living thunder backup poster must stay on disk');
assert(fs.statSync(liveMp4).size === 5654960, 'living thunder mp4 must stay the supplied 5654960-byte file');
assert(fs.statSync(livePoster).size === 119992, 'living thunder poster is the 640×720 re-encode');
assert(fs.statSync(livePoster).size < 120000, 'living thunder poster stays under 120 KB');

var standMp4 = path.join(root, 'assets/art/rathor-hero-thunder-stand.mp4');
var standPoster = path.join(root, 'assets/art/rathor-hero-thunder-stand.jpg');
assert(fs.existsSync(standMp4), 'thunder stand mp4 must exist');
assert(fs.existsSync(standPoster), 'thunder stand poster must exist');
assert(fs.statSync(standMp4).size === 5603173, 'thunder stand mp4 must stay the 5603173-byte silent loop-crossfaded web encode');
assert(fs.statSync(standMp4).size <= 6 * 1024 * 1024, 'thunder stand mp4 stays at or under 6 MB');
assert(fs.statSync(standPoster).size === 294462, 'thunder stand poster is the 640×954 Canon v3.4 HM1-HM5 encode (PR #119, Dec 22 2026)');
assert(fs.statSync(standPoster).size < 300000, 'thunder stand poster stays under 300 KB (budget raised from 150 KB for the 294462-byte Canon v3.4 HM1-HM5 file, PR #119, Dec 22 2026)');

// HERO-V3-1: the canon v3 hero media are new files, so the cache-first service worker never serves a stale copy under an old name.
var v3Mp4 = path.join(root, 'assets/art/rathorai-hero-v3-loop.mp4');
var v3Poster = path.join(root, 'assets/art/rathorai-hero-v3-loop-poster.jpg');
assert(fs.existsSync(v3Mp4), 'v3 loop mp4 must exist');
assert(fs.existsSync(v3Poster), 'v3 loop poster must exist');
assert(fs.statSync(v3Mp4).size === 3639165, 'v3 loop mp4 must be the 3639165-byte silent H.264 yuv420p faststart encode with the Created with Grok comment and description tags');
assert(fs.statSync(v3Mp4).size <= 6 * 1024 * 1024, 'v3 loop mp4 stays at or under 6 MB');
assert(fs.statSync(v3Poster).size === 139801, 'v3 loop poster is the 640x954 4:2:0 encode with the Created with Grok XMP');
assert(fs.statSync(v3Poster).size < 150000, 'v3 loop poster stays under 150 KB');
// HERO-V3-CAPE-1: the cape canon loop (Mate, Dec 7: "New website hero" / "This is now Canon") is new files too; the first v3 loop above stays on disk, unreferenced.
var capeMp4 = path.join(root, 'assets/art/rathorai-hero-cape-loop.mp4');
var capePoster = path.join(root, 'assets/art/rathorai-hero-cape-loop-poster.jpg');
assert(fs.existsSync(capeMp4), 'cape loop mp4 must exist');
assert(fs.existsSync(capePoster), 'cape loop poster must exist');
assert(fs.statSync(capeMp4).size === 3572443, 'cape loop mp4 must be the 3572443-byte silent 768x1152 H.264 yuv420p faststart forward-then-reverse encode, re-muxed (video not re-encoded) with the original Grok Imagine Signature comment tag and the description "Hero image and video: Created with Grok"');
assert(fs.statSync(capeMp4).size <= 6 * 1024 * 1024, 'cape loop mp4 stays at or under 6 MB');
assert(fs.statSync(capePoster).size === 127080, 'cape loop poster is the 640x960 4:2:0 encode of loop frame 0 with the Created with Grok XMP (DigitalSourceType trainedAlgorithmicMedia)');
assert(fs.statSync(capePoster).size < 150000, 'cape loop poster stays under 150 KB');
var v3Sha = require('crypto');
function v3Hash(f) { return v3Sha.createHash('sha256').update(fs.readFileSync(f)).digest('hex'); }
assert(v3Hash(v3Mp4) === 'b0879641127804021fecbaec4cacc59a529aaf6ba2c2084d1c60c482400989be', 'v3 loop mp4 must stay byte-identical');
assert(v3Hash(v3Poster) === '61e53a96b03040f19792c5d77f8423922d7350d073e7a7ee57f6e1d09fb54be6', 'v3 loop poster must stay byte-identical');
assert(v3Hash(capeMp4) === 'c2a63773cfd333482d48a0cd6a97717785e94f79f2b78be0916006b4d3b18d4b', 'cape loop mp4 must stay byte-identical');
assert(v3Hash(capePoster) === 'a1df4807c2ba313ff3024156d9cfc3b44e43c29b60d3add217935a0404f5bdf8', 'cape loop poster must stay byte-identical');
// HERO-V3-CAPE-1 provenance (Legal Mate, Dec 7): keep the Grok Imagine Signature tag word for word, say what the media is in the
// description, keep the untouched original (with its C2PA manifest) as an asset, and mark the poster trainedAlgorithmicMedia.
// No new C2PA manifest is created here: signing needs Autonomicity's own certificate (Sherif's call).
var GROK_SIGNATURE = 'Signature: 2C+B8IZ9xK2kDIHtZuejzdcY4s0NsC1c59yv4N6qF+Hj4yiULONEF7Zs3NaRpZSQgyJURjJ0wCweYFLfdNZG7fmYb6dAUjl8x+x/fLObDCA=';
var capeBytes = fs.readFileSync(capeMp4);
assert(capeBytes.indexOf(Buffer.from(GROK_SIGNATURE)) !== -1, 'cape loop mp4 keeps the original Grok Imagine Signature tag word for word');
assert(capeBytes.indexOf(Buffer.from('Hero image and video: Created with Grok')) !== -1, 'cape loop mp4 description says "Hero image and video: Created with Grok"');
assert(capeBytes.indexOf(Buffer.from('c2pa')) === -1, 'the re-muxed loop carries no C2PA manifest (none is claimed; the original is hosted untouched)');
var capeOrig = path.join(root, 'assets/art/provenance/rathorai-hero-cape-grok-original.mp4');
assert(fs.existsSync(capeOrig), 'the untouched Grok original must exist under assets/art/provenance/');
assert(fs.statSync(capeOrig).size === 10884728, 'the Grok original is the 10884728-byte file Mate attached, untouched');
assert(fs.statSync(capeOrig).size <= 15 * 1024 * 1024, 'the Grok original stays at or under 15 MB');
assert(v3Hash(capeOrig) === '4380ef4375ae830db16e0374ec584988e81751c97143b1849950afe4a295b028', 'the Grok original must stay byte-identical (sha256 of the attachment)');
var origBytes = fs.readFileSync(capeOrig);
assert(origBytes.indexOf(Buffer.from('c2pa')) !== -1 && origBytes.indexOf(Buffer.from('jumb')) !== -1, 'the Grok original still carries its C2PA (JUMBF) manifest');
assert(origBytes.indexOf(Buffer.from(GROK_SIGNATURE)) !== -1, 'the Grok original still carries its Signature tag');
assert(fs.readFileSync(capePoster).toString('latin1').indexOf('<Iptc4xmpExt:DigitalSourceType>http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia</Iptc4xmpExt:DigitalSourceType>') !== -1, 'cape poster XMP DigitalSourceType is trainedAlgorithmicMedia');
assert(fs.readFileSync(capePoster).toString('latin1').indexOf('<photoshop:Credit>Created with Grok</photoshop:Credit>') !== -1, 'cape poster XMP Credit stays Created with Grok');

assert(!fs.existsSync(path.join(root, 'assets/art/hero-home-crownstone-768.webp')), 'crownstone 768 is unreferenced and must be removed');
assert(!fs.existsSync(path.join(root, 'assets/art/hero-home-crownstone-1168.webp')), 'crownstone 1168 is unreferenced and must be removed');

var html = read('index.html');
assert(html.indexOf('hero-home-crownstone') === -1, 'index must not reference crownstone');
assert(html.indexOf('hero-home-rathor') === -1, 'index must stop referencing the older hero');
assert(html.indexOf('rathor-hero-thunder-stand') === -1, 'index.html must not point at the older thunder stand hero');
assert(html.indexOf('rathorai-hero-v3-loop.mp4') === -1 && html.indexOf('rathorai-hero-cape-loop.mp4') === -1 && html.indexOf('rathorai-hero-boss-mode-loop.mp4') === -1, 'index.html must not embed the mp4 url (js/home-hero.js attaches it)');
assert(html.indexOf('rathor-hero-living-thunder') === -1, 'index.html must not point at the living thunder backup');
assert(html.indexOf('/js/home-hero.js') !== -1, 'index must load home-hero.js');
assert(html.indexOf('id="hero-headline"') !== -1, 'h1 must stay');
assert(html.indexOf('class="hero-bolt"') !== -1, 'bolt must stay');
assert(html.indexOf('id="fusion-hero"') !== -1, 'fusion paragraph must stay');
assert(html.indexOf('id="rathor-hero-install"') !== -1, 'install button must stay');
// RATHORAI-COPY-1 (Sherif t702u, Dec 7 2026): the name is never explained through Thor; the old 'Ra (source light) + Thor (mercy thunder)' line is gone.
// Council meaning line (Sherif's delegation t706u, Legal Mate audit R2, Dec 7 2026).
assert(html.indexOf('RATHOR.AI — Source Light, Mercy Thunder, Ethical Creative Intelligence. A name for shared thriving — a purpose under construction, not a finished world.') !== -1, 'fusion copy must stay');
assert(!/Thor \(mercy thunder\)/i.test(html), 'no Thor etymology line on the home page');

var heroStart = html.indexOf('id="rt-home-hero"');
var heroEnd = html.indexOf('</figure>', heroStart);
assert(heroStart !== -1 && heroEnd > heroStart, 'home hero figure must exist');
var hero = html.slice(heroStart, heroEnd);
assert(hero.indexOf('fetchpriority="high"') !== -1, 'still image must be fetchpriority high');
// CANON-V34-HOME-HERO-1 (Mate, Dec 11 2026, 11:38 PM ET: "Finish Rathor.ai website art here ..."): the home hero is the
// Canon v3.4 master still (straight resize of A10). No v3.4 loop has passed the canon gate, so the figure carries no video;
// js/home-hero.js finds no video and attaches nothing. The cape loop and poster stay on disk (pinned above), unreferenced here.
assert(hero.indexOf('/assets/art/rathorai-hero-canon34-720x960.jpg') !== -1, 'Canon v3.4 still must be in the figure');
assert(hero.indexOf('rathorai-hero-cape-loop-poster.jpg') === -1 && hero.indexOf('rathorai-hero-v3-loop-poster.jpg') === -1, 'the older v3 and cape posters are no longer in the figure');
assert(hero.indexOf('width="720"') !== -1 && hero.indexOf('height="960"') !== -1, 'img must set the 720x960 still width and height');
// A11Y-HOME-LEFTOVERS-1 (PATSAGi Councils, Dec 13 2026, Band A): alt shortened to one plain sentence of 125 characters or fewer.
var heroAlt = hero.match(/\balt="([^"]*)"/);
assert(heroAlt, 'hero img must have an alt');
assert(heroAlt[1] === 'RATHOR.AI, a black-and-gold armored guardian with an Eye-of-Horus halo, holds his hammer and shield under gold lightning.', 'alt text must describe the Canon v3.4 master');
assert(heroAlt[1].indexOf('shield') !== -1 && heroAlt[1].indexOf('hammer') !== -1, 'v3.4 alt names the shield and the hammer');
assert(!/thor|marvel|mjolnir|asgard|avengers|god of|winged|lightning-marked/i.test(heroAlt[1].replace(/Rathor\.ai/gi, '')), 'v3.4 alt must not use Thor, Marvel, hammer-god, winged-helm or lightning-hammer wording');
// HERO-BOSS-MODE-LOOP-1 (Mate, Dec 12 2026, 2:45 PM ET: "Use this it's great, my Dear Brilliant Legendary Mate!"): the Boss Mode Grok Imagine loop is the hero video; the Canon v3.4 still stays the poster and the first paint.
var video = hero.match(/<video\b[^>]*>\s*/);
assert(video, 'video shell must be in the figure');
assert(video[0].indexOf('muted') !== -1 && video[0].indexOf('autoplay') !== -1 && video[0].indexOf('loop') !== -1 && video[0].indexOf('playsinline') !== -1, 'video must be muted, autoplay, loop and playsinline');
assert(video[0].indexOf('preload="metadata"') !== -1, 'video preload must be metadata');
assert(video[0].indexOf('poster="/assets/art/rathorai-hero-canon34-720x960.jpg"') !== -1, 'video must use the Canon v3.4 still as its poster');
assert(video[0].indexOf('aria-hidden="true"') !== -1 && video[0].indexOf('controls') === -1, 'video is aria-hidden and has no controls');
var bossMp4 = path.join(root, 'assets/art/rathorai-hero-boss-mode-loop.mp4');
assert(fs.existsSync(bossMp4), 'Boss Mode loop mp4 must exist');
assert(fs.statSync(bossMp4).size === 3337183, 'Boss Mode loop mp4 must be the 3337183-byte silent 832x1104 H.264 High yuv420p faststart encode (13.67 s, 1.4 s crossfade baked in)');
assert(fs.statSync(bossMp4).size <= 4 * 1024 * 1024, 'Boss Mode loop mp4 stays at or under 4 MB');
assert(hero.indexOf('video/mp4') === -1, 'static figure must not include an mp4 source');
assert(html.indexOf('aspect-ratio: 720 / 960') !== -1 && html.indexOf('aspect-ratio: 768 / 1152') === -1, 'frame must match the 3:4 Canon v3.4 still');
assert(html.indexOf('aspect-ratio: 896 / 1008') === -1, 'old 8:9 frame must be gone');
assert(html.indexOf('object-fit: contain') !== -1, 'portrait must not stretch');

var order = ['id="hero-headline"', 'class="hero-bolt"', 'id="rt-home-hero"', 'id="fusion-hero"', 'id="rathor-hero-install"'];
var at = -1;
order.forEach(function (token) {
  var next = html.indexOf(token);
  assert(next > at, token + ' must stay in order');
  at = next;
});

var js = read('js/home-hero.js');
assert(js.indexOf('hero-home-rathor') === -1, 'script must stop naming the older hero');
// Sealed Home still layered loop (Dec 23 2026): the live hero loop is the corrected sealed-still layered loop; the Boss Mode, cape and v3 loops stay on disk, unreferenced, with no fallback.
assert(js.indexOf("var MP4 = '/assets/art/rathorai-home-hero-loop-sealed-still-layered-corrected-720x960.mp4';") !== -1, 'script must name the sealed-still layered loop mp4');
assert(js.indexOf("rathorai-hero-boss-mode-loop.mp4") === -1, 'script must not attach the Boss Mode mp4');
assert(js.indexOf("'/assets/art/rathorai-hero-cape-loop") === -1 && js.indexOf("'/assets/art/rathorai-hero-v3-loop") === -1, 'script must not fall back to the older cape or v3 loops');
var layeredMp4 = path.join(root, 'assets/art/rathorai-home-hero-loop-sealed-still-layered-corrected-720x960.mp4');
assert(fs.existsSync(layeredMp4), 'sealed-still layered loop mp4 must exist');
assert(require('crypto').createHash('sha256').update(fs.readFileSync(layeredMp4)).digest('hex') === 'e61f563cf6d5a38c606e8fb94af2b66bda97f3ff5630cc06a1c08d4fddc2a918', 'sealed-still layered loop mp4 must be the accepted delivery copy byte for byte');
assert(js.indexOf("var POSTER = '/assets/art/rathorai-hero-canon34-720x960.jpg';") !== -1, 'script must name the Canon v3.4 still as the poster');
assert(js.indexOf("'/assets/art/rathor-hero-thunder-stand") === -1, 'script must not load the older thunder stand hero');
assert(js.indexOf('rathor-hero-living-thunder.mp4 and .jpg') !== -1, 'script must name the living thunder backup in a comment');
assert(js.indexOf("'/assets/art/rathor-hero-living-thunder") === -1, 'script must not load the backup');
assert(js.indexOf("bindMutedClip(video, MP4, poster, 'metadata')") !== -1, 'hero bind must preload metadata');
assert(js.indexOf("video.preload = preload || 'none'") !== -1, 'shared clip bind must keep none as the default');
assert(js.indexOf('slow-2g') !== -1 && js.indexOf("'2g'") !== -1 && js.indexOf("'3g'") !== -1, 'script must skip slow connections');
assert(js.indexOf('saveData') !== -1, 'script must honor saveData');
assert(js.indexOf('prefers-reduced-motion') !== -1, 'script must honor reduced motion');
assert(js.indexOf('max-width: 640px') !== -1, 'script must skip narrow viewports');
assert(js.indexOf('video.muted = true') !== -1 && js.indexOf('video.volume = 0') !== -1, 'script must keep the video silent');
assert(js.indexOf('video.pause()') !== -1, 'script must pause when the video is not allowed');
assert(js.indexOf('still.currentSrc') !== -1, 'poster must reuse the still that already loaded');

var api = require(path.join(root, 'js/home-hero.js'));
function deny(env, label) {
  assert(api.heroVideoAllowed(env) === false, label);
}
function allow(env, label) {
  assert(api.heroVideoAllowed(env) === true, label);
}
deny({ reducedMotion: true, narrow: false, saveData: false, effectiveType: '4g' }, 'reduced motion blocks video');
deny({ reducedMotion: false, narrow: false, saveData: true, effectiveType: '4g' }, 'saveData blocks video');
deny({ reducedMotion: false, narrow: false, saveData: false, effectiveType: 'slow-2g' }, 'slow-2g blocks video');
deny({ reducedMotion: false, narrow: false, saveData: false, effectiveType: '2g' }, '2g blocks video');
deny({ reducedMotion: false, narrow: false, saveData: false, effectiveType: '3g' }, '3g blocks video');
deny({ reducedMotion: false, narrow: true, saveData: false, effectiveType: '4g' }, 'narrow viewport blocks video');
allow({ reducedMotion: false, narrow: false, saveData: false, effectiveType: '4g' }, '4g wide allows video');
allow({ reducedMotion: false, narrow: false, saveData: false, effectiveType: '' }, 'unknown network allows video');

['sw.js', 'public/sw.js', 'offline.html', 'pilot.html'].forEach(function (rel) {
  var text = read(rel);
  assert(text.indexOf('hero-home-rathor') === -1, rel + ' must not list the older hero media');
  assert(text.indexOf('rathor-hero-living-thunder') === -1, rel + ' must not list the living thunder media');
  assert(text.indexOf('rathor-hero-thunder-stand') === -1, rel + ' must not list the thunder stand media');
  assert(text.indexOf('rathorai-hero-v3-loop') === -1 && text.indexOf('rathorai-hero-cape-loop') === -1, rel + ' must not list the v3 hero media (not precached)');
});

['employ.html', 'chat.html', 'privacy.html', 'contact.html', 'Launch-Ra-Thor.html'].forEach(function (rel) {
  var page = read(rel);
  assert(page.indexOf('hero-home-rathor') === -1, rel + ' must keep its own hero');
  assert(page.indexOf('rt-art-hero') !== -1, rel + ' must keep its hero figure');
});

var repoHits = [];
function walk(dir) {
  fs.readdirSync(dir, { withFileTypes: true }).forEach(function (ent) {
    if (ent.name === '.git' || ent.name === 'node_modules') return;
    var full = path.join(dir, ent.name);
    if (ent.isDirectory()) {
      walk(full);
      return;
    }
    if (!/\.(html|js|json|css|md|webmanifest)$/.test(ent.name)) return;
    var text = fs.readFileSync(full, 'utf8');
    if (path.relative(root, full) === 'tests/hero-home-rathor.test.js') return;
    if (text.indexOf('hero-home-crownstone') !== -1) repoHits.push(path.relative(root, full));
  });
}
walk(root);
assert(repoHits.length === 0, 'crownstone must be unreferenced, still named in ' + repoHits.join(', '));

console.log('hero-home-rathor.test.js ok');
