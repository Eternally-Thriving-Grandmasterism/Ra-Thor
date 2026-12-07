// RATHORAI-HERO-HIDE-1: the character hero and the winged-hammer reel are parked in <template> elements
// (not deleted, art files untouched); the home hero is the RATHOR.AI wordmark with the bolt, and the
// reel grid keeps its two lattice reels. Restore = move the figures out of the templates.
var fs = require('fs');
var path = require('path');
var crypto = require('crypto');
var root = path.join(__dirname, '..');
function assert(c, m) { if (!c) throw new Error(m); }
var html = fs.readFileSync(path.join(root, 'index.html'), 'utf8');

function outsideTemplates(src) { return src.replace(/<template[\s\S]*?<\/template>/g, ''); }
var live = outsideTemplates(html);

assert(/<template id="rt-home-hero-parked">[\s\S]*id="rt-home-hero"[\s\S]*<\/template>/.test(html), 'hero figure is parked in a template');
assert(live.indexOf('rathor-hero-thunder-stand') === -1, 'no live thunder-stand art on the home page');
assert(live.indexOf('id="rt-home-hero"') === -1, 'no live hero figure');
assert(live.indexOf('class="rt-home-hero-layout rt-hero-bolt-only"') !== -1, 'layout uses the bolt-only class');
assert(/<h1 id="hero-headline"[^>]*>RATHOR\.AI™<\/h1>\s*<span class="hero-bolt"/.test(live), 'wordmark with the bolt stays');

assert(/<template id="rt-x-reel-parked-hammer">[\s\S]*data-rt-reel="hammer"[\s\S]*<\/template>/.test(html), 'hammer reel is parked in a template');
assert(live.indexOf('data-rt-reel="hammer"') === -1 && live.indexOf('reel-rathor-winged-hammer') === -1, 'no live hammer reel');
assert(live.indexOf('class="rt-x-reel-grid rt-reel-two"') !== -1, 'reel grid is the two-reel grid');
['sentinel', 'tolc'].forEach(function (k) { assert(live.indexOf('data-rt-reel="' + k + '"') !== -1, 'lattice reel stays: ' + k); });
['handshake', 'xsession', 'build', 'employ'].forEach(function (k) { assert(live.indexOf('data-rt-reel="' + k + '"') !== -1, 'session-card reel stays: ' + k); });

// Art files stay byte-identical (parked, not changed).
var pins = {
  'assets/art/rathor-hero-thunder-stand.jpg': 'cf747cd6ee9ca5093e60ce21b4c76071121ac89aa0a9881e37c0648eac7b4d52',
  'assets/art/rathor-hero-thunder-stand.mp4': 'b9016229c3f1c4bd4654d9cae90d219346ae45ae18cab12b12e06a891c9b9f23',
  'assets/art/reel-rathor-winged-hammer.mp4': '5061aa72c0b649cab2c8c7da0ccef053006cca27c01da09f64f21bacb88e7789',
  'assets/art/reel-rathor-winged-hammer-poster.webp': 'bc2cedb917761c58382a16bf96c4e92d51607519653d7139b982389b6c3b1c64'
};
Object.keys(pins).forEach(function (rel) {
  assert(crypto.createHash('sha256').update(fs.readFileSync(path.join(root, rel))).digest('hex') === pins[rel], rel + ' must stay byte-identical');
});
console.log('hero-hide-1: ok');
