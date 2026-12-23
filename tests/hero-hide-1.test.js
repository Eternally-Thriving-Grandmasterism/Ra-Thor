// RATHORAI-HERO-HIDE-1: the character hero and the winged-hammer reel were parked in <template> elements
// (not deleted, art files untouched).
// RATHORAI-HERO-V3-1 (WRAR-43): the canon v3 hero figure is unparked. The old Thunder Stand art and the winged-hammer
// reel stay parked or on disk, byte-identical, and the winged-hammer reel is still parked in its template.
var fs = require('fs');
var path = require('path');
var crypto = require('crypto');
var root = path.join(__dirname, '..');
function assert(c, m) { if (!c) throw new Error(m); }
var html = fs.readFileSync(path.join(root, 'index.html'), 'utf8');

function outsideTemplates(src) { return src.replace(/<template[\s\S]*?<\/template>/g, ''); }
var live = outsideTemplates(html);

// The hero figure is live (not in a template) and shows the canon v3 poster; the old hero art is not live.
assert(html.indexOf('<template id="rt-home-hero-parked">') === -1, 'the hero is no longer parked in a template');
assert(live.indexOf('id="rt-home-hero"') !== -1, 'the hero figure is live');
// CANON-V34-HOME-HERO-1 (Mate, Dec 11 2026, 11:38 PM ET: "Finish Rathor.ai website art here ..."): the home hero is the Canon v3.4 master still (assets/art/rathorai-hero-canon34-720x960.jpg, a straight resize of A10), with no video until a v3.4 loop passes the canon gate; the cape loop files stay on disk, unreferenced.
assert(live.indexOf('/assets/art/rathorai-hero-canon34-720x960.jpg') !== -1, 'the live hero uses the Canon v3.4 still');
assert(live.indexOf('rathor-hero-thunder-stand') === -1, 'no live thunder-stand art on the home page');
assert(live.indexOf('class="rt-home-hero-layout"') !== -1, 'layout no longer uses the bolt-only class');
assert(live.indexOf('rt-hero-bolt-only') === -1, 'no live bolt-only layout class');
assert(/<h1 id="hero-headline"[^>]*>RATHOR\.AI™<\/h1>\s*<span class="hero-bolt"/.test(live), 'wordmark with the bolt stays');

// Retired (Dec 22 2026): the parked winged-hammer reel template is removed from index.html; its art files stay on disk, byte-identical and unreferenced.
assert(html.indexOf('rt-x-reel-parked-hammer') === -1 && html.indexOf('data-rt-reel="hammer"') === -1 && html.indexOf('reel-rathor-winged-hammer') === -1, 'parked hammer reel template is removed');
assert(live.indexOf('data-rt-reel="hammer"') === -1 && live.indexOf('reel-rathor-winged-hammer') === -1, 'no live hammer reel');
assert(live.indexOf('class="rt-x-reel-grid rt-reel-two"') !== -1, 'reel grid is the two-reel grid');
['sentinel', 'tolc'].forEach(function (k) { assert(live.indexOf('data-rt-reel="' + k + '"') !== -1, 'lattice reel stays: ' + k); });
// LM-275 (PATSAGi Councils 9-0, Dec 23 2026): the four session-card reel-grok-* figures (videos and posters) are unlinked; the files stay on disk, unreferenced.
['handshake', 'xsession', 'build', 'employ'].forEach(function (k) { assert(live.indexOf('data-rt-reel="' + k + '"') === -1, 'session-card reel is unlinked: ' + k); });
assert(live.indexOf('reel-grok-') === -1, 'no live reel-grok-* media on the home page');

// Art files stay byte-identical (parked, not changed).
var pins = {
  'assets/art/rathor-hero-thunder-stand.jpg': 'bb249a13c817456ba195f954a0065c94e36521c8953534d13cb709f5ff09eac1', // HM1-HM5 site art (PR #119, Dec 22 2026): re-pinned to the verified Canon v3.4 file
  'assets/art/rathor-hero-thunder-stand.mp4': 'b9016229c3f1c4bd4654d9cae90d219346ae45ae18cab12b12e06a891c9b9f23',
  'assets/art/reel-rathor-winged-hammer.mp4': '5061aa72c0b649cab2c8c7da0ccef053006cca27c01da09f64f21bacb88e7789',
  'assets/art/reel-rathor-winged-hammer-poster.webp': 'de2964f6e48e13dd12f6294fc9760d6175b24661aed293bc43d92f1ed8f8efe1'
};
Object.keys(pins).forEach(function (rel) {
  assert(crypto.createHash('sha256').update(fs.readFileSync(path.join(root, rel))).digest('hex') === pins[rel], rel + ' must stay byte-identical');
});
// Grok Imagine terms (Legal Mate, Dec 7): a visible plain-text "Created with Grok" credit.
// HERO-FIT-GROK-CREDIT-1 (Sherif, relayed via Mate, Dec 7): the credit moved out of the live hero figure into the site footer,
// same wording, plain text, not deleted. Legal Mate signs off on the footer spot before merge.
var figS = live.indexOf('id="rt-home-hero"');
var figE = live.indexOf('</figure>', figS);
var fig = live.slice(figS, figE);
assert(fig.indexOf('Created with Grok') === -1, 'the hero figure no longer carries the Created with Grok credit');
var footS = live.indexOf('<footer');
var footE = live.indexOf('</footer>', footS);
assert(footS !== -1 && footE !== -1, 'the home page has a site footer');
var foot = live.slice(footS, footE);
// HERO-V3-CAPE-1 provenance (Legal Mate, Dec 7): on this branch the words "Created with Grok" in the footer credit link to the
// untouched Grok Imagine original (with its C2PA manifest). The visible wording stays "Hero image and video: Created with Grok".
// FOOTER-CREDIT-CLEANUP-1 (Councils ruling Dec 12 2026, 9:53 AM ET; held for Legal Mate): the cape video left the home page, so the credit reads "Hero image: Created with Grok", plain text, no link.
// HERO-BOSS-MODE-LOOP-1 (Legal Mate PASS, Dec 12 2026): the Boss Mode loop is on the home page again, so the credit reads "Hero image and video: Created with Grok", plain text, no link, footer only.
// LM-91 (Legal Mate PASS WITH CHANGES, Dec 13 2026): the credit also covers the card posters and card videos.
var CREDIT_HTML = '<p class="rt-grok-credit rt-grok-credit-footer">Hero image, card posters and card videos: Created with Grok and Grok Imagine.</p>';
assert(foot.indexOf(CREDIT_HTML) !== -1, 'the site footer carries the plain-text credit "Hero image, card posters and card videos: Created with Grok and Grok Imagine."');
var creditTexts = (live.match(/<(?:p|figcaption) class="rt-grok-credit[^"]*">[\s\S]*?<\/(?:p|figcaption)>/g) || []).map(function (s) { return s.replace(/<[^>]+>/g, ''); });
assert(creditTexts.length === 1 && creditTexts[0] === 'Hero image, card posters and card videos: Created with Grok and Grok Imagine.', 'exactly one visible Grok credit element on the home page, reading "Hero image, card posters and card videos: Created with Grok and Grok Imagine."');
// Mate, Dec 7, 8:16 PM ET: keep the noise in the footer. Nothing new between the hero figure and the line under it.
var afterFig = live.slice(figE, live.indexOf('id="fusion-hero"', figE));
assert(afterFig.indexOf('Created with Grok') === -1, 'no Grok credit line below the hero frame');
assert(live.indexOf('.rt-grok-credit {') !== -1, 'the credit has its own style');
assert((CREDIT_HTML.match(/<a /g) || []).length === 0, 'the footer credit is plain text with no link (<a count 0)');
assert(fs.existsSync(path.join(root, 'assets/art/provenance/rathorai-hero-cape-grok-original.mp4')), 'the untouched cape Grok original stays archived under assets/art/provenance/');
assert(fs.existsSync(path.join(root, 'assets/art/provenance/rathorai-hero-boss-mode-grok-original.mp4')), 'the untouched Boss Mode Grok original is archived under assets/art/provenance/');

console.log('hero-hide-1: ok');
