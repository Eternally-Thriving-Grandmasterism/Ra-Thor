/* LOOP-XFADE-1: runtime crossfade for opted-in looping videos.
 * Static checks: the helper exists and is small, has the reduced-motion and
 * Save-Data guards, exactly seven clips opt in (three X-reel + four session
 * reels, Lead Mate council rulings 6:55 PM ET 2026-11-23), the landing hero is
 * not opted in and stays byte-identical, and the session reels differ from
 * main only by the added attribute (mp4s, hrefs and home-x-reel.js locked). */
var fs = require('fs');
var path = require('path');
var crypto = require('crypto');
var root = path.join(__dirname, '..');

function assert(cond, msg) { if (!cond) throw new Error(msg); }
function read(rel) { return fs.readFileSync(path.join(root, rel)); }
function sha(buf) { return crypto.createHash('sha256').update(buf).digest('hex'); }

var js = read('js/loop-xfade.js').toString('utf8');
assert(js.length < 6144, 'helper stays tiny (' + js.length + ' bytes)');
assert(js.indexOf('prefers-reduced-motion: reduce') !== -1, 'reduced-motion guard');
assert(js.indexOf('saveData') !== -1, 'Save-Data guard');
assert(js.indexOf('IntersectionObserver') !== -1, 'pauses and drops the clone off-screen');
assert(js.indexOf('pointer-events:none') !== -1, 'clone never takes clicks');
assert(js.indexOf('video[loop][data-loop-xfade]') !== -1, 'opt-in only, looping videos only');
assert(!/\brequire\(|\bimport\b/.test(js), 'no dependencies');
assert(js.indexOf('visibilitychange') !== -1, 'hidden tab drops the clone');
assert(js.indexOf('readyState < 3') !== -1, 'fade only when the clone can play');
assert(js.indexOf('inset:0;width:100%;height:100%') !== -1, 'clone fills the frame like the original');
assert(js.indexOf('setTimeout(done, 1000)') !== -1, 'swap never hangs on a missed seeked');
assert((js.match(/createElement\('video'\)/g) || []).length === 1, 'one clone factory');

var html = read('index.html').toString('utf8');
var tags = html.match(/<video\b[^>]*>/g) || [];
var opted = tags.filter(function (t) { return t.indexOf('data-loop-xfade') !== -1; });
assert(opted.length === 6, 'exactly six opted-in videos, got ' + opted.length);
opted.forEach(function (t) { assert(/\bloop\b/.test(t), 'opted-in video must loop'); });
var reelAt = html.indexOf('<section id="rt-x-reel"');
var reel = html.slice(reelAt, html.indexOf('</section>', reelAt));
assert((reel.match(/data-loop-xfade/g) || []).length === 2, 'the opt-ins are the X-reel clips');
assert(html.indexOf('<script src="/js/loop-xfade.js" defer></script>') !== -1, 'home page loads the helper with defer');

var heroAt = html.indexOf('id="rt-home-hero"');
var hero = html.slice(heroAt, html.indexOf('</figure>', heroAt));
assert(hero.indexOf('data-loop-xfade') === -1, 'landing hero has its crossfade baked into the mp4');
// RATHORAI-HERO-V3-1: hero markup re-pinned for the canon v3 figure (unparked; new alt and v3 poster).
// HERO-V3-CAPE-1: re-pinned for the cape canon poster, its 640x960 size and the cape alt.
// CANON-V34-HOME-HERO-1 (Mate, Dec 11 2026, 11:38 PM ET: "Finish Rathor.ai website art here ..."): the home hero is the Canon v3.4 master still (assets/art/rathorai-hero-canon34-720x960.jpg, a straight resize of A10), with no video until a v3.4 loop passes the canon gate; the cape loop files stay on disk, unreferenced. Re-pinned for the new still, its 720x960 size, the v3.4 alt and no video.
// A11Y-HOME-LEFTOVERS-1 (PATSAGi Councils, Dec 13 2026, Band A): hero markup re-pinned for the shorter v3.4 alt (alt text only).
assert(sha(hero) === 'c7388f415e4f679286b0a5e13f54ccfd5033a2cdea981f0ad5e4f40bfe642d0e', 'hero markup byte-identical');

// HERO-BOSS-MODE-LOOP-1 (Mate, Dec 12 2026, 2:45 PM ET: "Use this it's great"): re-pinned for the Boss Mode loop; the figure gains one muted video shell (no data-loop-xfade, the crossfade is baked into the mp4).

// Hash of each session-card block on main 90fc7a14; the only change allowed is the attribute.
// RATHORAI-COPY-1: handshake and xsession re-pinned after the card titles and subtitle moved to RATHOR.AI / Rathor.ai (text only; reels, posters, hrefs and JS unchanged).
// CANON-V34-HOME-CARD3-1 (Mate, Dec 13 2026, t422u): build and employ re-pinned for the v3.4 poster alts (alt text only; reels, hrefs and JS unchanged).
// LM-93-X-LOOP-V35 (Mate, Dec 13 2026): xsession re-pinned for the v35 poster src only (alt, href, reel wiring unchanged).
// A11Y-HANDSHAKE-XSESSION-ALT-1 (PATSAGi Councils, Dec 13 2026, Band A): handshake and xsession re-pinned for the v3.4 poster alts (alt text only; reels, posters, hrefs and JS unchanged).
// LM-94-EMPLOY-LOOP-V35 (Mate, Dec 14 2026): employ re-pinned for the v35 poster src only (alt, href, reel wiring unchanged); handshake unchanged.
var CARDS = {
  handshake: ['676109efa953bdaf0ff44233a1cc8567c78cafd6da0949b1f1daed41b9914a08', 'grok-cta', 'https://grok.com/share/c2hhcmQtMi1jb3B5_1f46e31d-9fe1-4982-a5e6-5a27e7517052'],
  xsession: ['57f71491eb213759c0d9beffec565feb4e917d617dc0eece34b7460007e50f55', 'x-cta', '/go-x.html'],
  build: ['b11cca6dd25f30f67420c76b04268ed50254850d2bccc2e293479746e1ebcff5', 'vibe-cta', 'https://grok.com/share/c2hhcmQtMi1jb3B5_d08e02c6-9ceb-4e2a-b166-6dde971abcc0'],
  employ: ['cae6b7f9d36d412ad5ebef079cca9fcb30f3516ab61e1ba658b6b0699006bb8e', 'employ-cta', '/employ.html']
};
Object.keys(CARDS).forEach(function (k) {
  var a = html.lastIndexOf('<div class="card-hover', html.indexOf('data-rt-reel="' + k + '"'));
  var b = html.indexOf('</div>\n        <div class="card-hover', a);
  var e = b === -1 ? html.indexOf('See how to employ →</a>', a) + 29 : b;
  var card = html.slice(a, e);
  var vids = card.match(/<video\b[^>]*>/g) || [];
  assert(vids.length === 1 && vids[0].indexOf(' data-loop-xfade') !== -1, k + ' session reel is opted in');
  assert(sha(card.split(' data-loop-xfade').join('')) === CARDS[k][0], k + ' session card differs from main only by data-loop-xfade');
  var ctaAt = card.indexOf('id="' + CARDS[k][1] + '"');
  var ctaTag = card.slice(card.lastIndexOf('<', ctaAt), card.indexOf('>', ctaAt) + 1);
  assert(ctaTag.indexOf('href="' + CARDS[k][2] + '"') !== -1, k + ' href unchanged');
});

var FILES = {
  'js/home-x-reel.js': '3fa3799c264601e3b1aa233f93e6bc48a9ac4e44e4417b39e319c9d1b672f391',
  'js/home-hero.js': 'ba0b9c924ff76abcaa219b86c0e2032e43bc9c66964020b5cdeff476309531c1',
  'assets/art/rathor-hero-thunder-stand.mp4': 'b9016229c3f1c4bd4654d9cae90d219346ae45ae18cab12b12e06a891c9b9f23',
  'assets/art/reel-grok-handshake.mp4': '984e4a96f88a464d561d6279d0ca71c30d5ae77858c3f226d4b02a7d669fddf1',
  'assets/art/reel-grok-x.mp4': '893e9f8ec3cf932d10b9bd2957654395cf1e4e268aef9897de8bcd8ace42549d',
  'assets/art/reel-grok-build.mp4': '524970b0752e6050c36c6acf7cfd9608c90e745bd6521c35eb3227f0cb89622f',
  // LM-91 (Dec 13 2026): Canon v3.4 session-card loops; the older card mp4s stay pinned, unreferenced.
  'assets/art/reel-grok-employ.mp4': '4cea95bc3619c66a751b2b6317242475e34aa26769313d95f7cad12c95d8ddba',
  'assets/art/reel-grok-handshake-v34.mp4': 'ef8e2a67e81fe417772414579e6ae1dff8417c9544029fa6d69415bb5ca160b1',
  'assets/art/reel-grok-x-v34.mp4': 'e7ea0db9d27e768eac3cb6ae5817ae59b9289044b10891d0e8b83e1c2d08f71e',
  // LM-93: Mate's Grok Imagine loop for the Continue on X card (muted, no audio track, letterboxed 960x644; M20 trim: source frames 55-303 kept, 0.5 s loop crossfade, 9.875 s).
  'assets/art/reel-grok-x-v35.mp4': '76e0ac281595083ab9fe60d6f627e0dbe80dffc130450b7c824eac166d9937e7',
  'assets/art/reel-grok-x-v35-poster.webp': '4b452357157e2afd5c00c351b4bf027d2b210423c59217e2552a361c3c6edcaa',
  // Mate (Dec 17 2026, "Just use this"): Grok Imagine v40 loops (muted, no audio track, letterboxed 960x644, 0.5 s seamless-loop crossfade, 7.54 s) + v40 2D posters.
  'assets/art/reel-grok-handshake-v40.mp4': '93d5f6de7a0d5ba821669363f8a3aaed7a4158c9ff630c9dec4e25ec1a7e3bf3',
  'assets/art/reel-grok-handshake-v40-poster.webp': 'a384ed6a66709d8b5fd79a87a3d05aca8335e91384a0d93d62459eaba7f2c433',
  'assets/art/reel-grok-x-v40.mp4': 'b65f6787c26230717db9f6184f6c31fa399905dfada4464efac36347a08e2922',
  'assets/art/reel-grok-x-v40-poster.webp': '75631e3ef8ceb23c6fe48766be062b4e6439b4eda509530e237c682a27819dcc',
  // LM-94: canon remake of the How to employ card loop (Grok Imagine image-to-video from the v3.4 card still; muted, no audio track, letterboxed 960x644, 10 s seamless loop, deterministic gold grade + speck recolour under the Dec 11 local-fix policy).
  'assets/art/reel-grok-employ-v35.mp4': 'b01797b0df134a2e047982d3e3b38c8dd906dc307ea8ef647da99e6c9bf79a49',
  'assets/art/reel-grok-employ-v35-poster.webp': '0c911f41d065629b2d0968a6d21665024cb8c8af3aad9dd7d04a072747224b23',
  'assets/art/reel-grok-build-v34.mp4': '7635ab6e078d5d8de15f1bf6d4bf23f6f5c74a920db285ba0da1baa485b6873b',
  'assets/art/reel-grok-employ-v34.mp4': '64983d95dc4f9916263f6fa365af5e136e6da096ac4021ccf75d7e925ab96d3b',
  'assets/art/reel-sentinel-architecture.mp4': 'c0355b1e5ad0382b0220f6e2e33b54185d6ea01e6c2a1af5b6b6a49734f47c4e',
  'assets/art/reel-tolc-heart.mp4': '38c09559c3afffda7aee42e1ebec99d827d19ae117fb2d8ed25113a425343768',
  'assets/art/reel-rathor-winged-hammer.mp4': '5061aa72c0b649cab2c8c7da0ccef053006cca27c01da09f64f21bacb88e7789',
  // Canon HM-SCALE-LOCK (Mate Gate C, Dec 26 2026): 4 new 3:2 hand-inked 2D landing-card posters & sealed-still seamless loops (zero "grok" in filenames).
  'assets/art/card-live-session-poster.webp': 'ecbc7ae5bf173a0f24e8db00b54c7c0b022798c670e354dc7b067249e13aa4d7',
  'assets/art/card-live-session.mp4': 'a6ec1855944af11cc104a891d21c7ae50c5096cbf6e41992024c52f55ab5c09e',
  'assets/art/card-continue-x-poster.webp': '4d8bebb3c097b6ecf564204d86a0a045a97f478059459ab111d875afe64b7f4b',
  'assets/art/card-continue-x.mp4': 'ccde2c41411da28bbdfa2edff8f80efd8057e3471d59425d262cd46f963a7351',
  'assets/art/card-forge-build-poster.webp': '5157923605eb90b84844b43c39ee4d7a09cf6c0ffcbb4491b31c5654bfd71df4',
  'assets/art/card-forge-build.mp4': 'be5048c89b26f9cfb6f46158c88b1e2826a8adb57f2d79dd43acfa22386ebe67',
  'assets/art/card-employ-poster.webp': '9c2dbaec6b2c9a934597db407ddf2f59e62939875d7caee05b8f615008aeb6fe',
  'assets/art/card-employ.mp4': 'ba714bf388f6b52324d0fb8c608927dedc67a6149fc4d427bce2e20ed5905c23'
};
Object.keys(FILES).forEach(function (f) {
  assert(sha(read(f)) === FILES[f], f + ' must stay byte-identical');
});

console.log('loop-xfade-1: ok (6 opted in, hero untouched, session reels attribute-only)');
