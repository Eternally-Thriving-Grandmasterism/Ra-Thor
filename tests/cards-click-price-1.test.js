/* CARDS-CLICK-PRICE-1: the five Plans checkout tiles are whole-card
 * clickable. The existing buy anchor stays byte-exact; the house cover
 * is applied in CSS on a[data-golive-link] inside .rt-price-choice.
 * Contact: info@Rathor.ai
 */
'use strict';
var fs = require('fs');
var path = require('path');
var assert = require('assert');
var root = path.join(__dirname, '..');
function read(rel) { return fs.readFileSync(path.join(root, rel), 'utf8'); }

var css = read('css/rathor-theme.css');
var plans = read('plans.html');
var supporters = read('supporters.html');

var ANCHORS = {
  PAYLINK_100: 'https://buy.stripe.com/bJe28qbty6QM7cR3rH8N200',
  PAYLINK_400: 'https://buy.stripe.com/cNifZg1SY8YUbt73rH8N201',
  PAYLINK_SP_1M: 'https://buy.stripe.com/dRm6oG1SYfni68N1jz8N202',
  PAYLINK_SP_3M: 'https://buy.stripe.com/14AbJ0apu2Aw7cR1jz8N203',
  PAYLINK_SP_12M: 'https://buy.stripe.com/4gMdR80OU5MI54Jfap8N204'
};

Object.keys(ANCHORS).forEach(function (id) {
  var url = ANCHORS[id];
  var open = '<a class="rt-btn-ghost" href="' + url + '" rel="noopener" target="_blank" data-golive-link="' + id + '" data-checkout-href="' + url + '"';
  var page = id.indexOf('PAYLINK_SP_') === 0 ? supporters : plans;
  assert.strictEqual(page.split(open).length, 2, (id.indexOf('PAYLINK_SP_') === 0 ? 'supporters.html' : 'plans.html') + ' must keep ' + id + ' byte-exact');
});

function tiles() {
  var re = /<div class="[^"]*\brt-price-choice\b[^"]*"[^>]*>[\s\S]*?<\/div>/g;
  var out = [];
  var m;
  while ((m = re.exec(plans))) out.push(m[0]);
  re.lastIndex = 0;
  while ((m = re.exec(supporters))) out.push(m[0]);
  return out;
}

var found = tiles();
assert.strictEqual(found.length, 5, 'plans.html must have exactly five .rt-price-choice checkout tiles');

var ids = Object.keys(ANCHORS);
found.forEach(function (html, i) {
  var id = ids[i];
  assert(/\bcard-link\b/.test(html), id + ' tile must use .card-link');
  assert(/\brt-plan-choice\b/.test(html), id + ' tile must use the shared .rt-plan-choice highlight');
  assert(/\brt-card-uniform\b/.test(html), id + ' tile must keep .rt-card-uniform');
  assert(html.indexOf('data-golive-link="' + id + '"') !== -1, id + ' tile must carry its own buy anchor');
  var links = html.match(/<a\b/g) || [];
  assert.strictEqual(links.length, 1, id + ' tile must have exactly one link (the buy anchor)');
  assert(!/\bstretched-link\b/.test(html),
    id + ' tile must not add a stretched-link class that would change GOLIVE bytes');
});

assert(/\.card-link\.rt-price-choice\s+a\[data-golive-link\]::after\s*\{[^}]*content:\s*""[^}]*position:\s*absolute[^}]*inset:\s*0[^}]*z-index:\s*1/.test(css),
  'the buy-anchor ::after must cover the tile (absolute, inset 0) and sit above the title and body (z-index 1)');
assert(/\.card-link\.rt-price-choice\s+a\[data-golive-link\]\s*\{[^}]*position:\s*static/.test(css),
  'the buy anchor must stay position: static so the cover uses the tile as its containing block');
assert(/\.card-link\.rt-price-choice\s+:has\(a\[data-golive-link\]\)\s*\{[^}]*position:\s*static/.test(css),
  'wrappers between the tile and the buy anchor must be position: static');

['filter: none', 'transform: none', 'perspective: none', 'backdrop-filter: none', 'will-change: auto', 'contain: none'].forEach(function (prop) {
  var idx = css.indexOf('CARDS-CLICK-PRICE-1');
  var block = css.slice(idx, css.indexOf('CARD-POLISH-1', idx));
  assert(block.indexOf(prop + ' !important') !== -1,
    'price-tile containing-block guard must set ' + prop + ' !important');
});

assert(/user-select:\s*none/.test(css) && /-webkit-user-select:\s*none/.test(css),
  'price-tile text must set user-select: none and -webkit-user-select: none');
assert(/-webkit-touch-callout:\s*none/.test(css),
  'price-tile text must set -webkit-touch-callout: none');
assert(/-webkit-tap-highlight-color:\s*transparent/.test(css),
  'price-tile text must set -webkit-tap-highlight-color: transparent');

var hoverMedia = (function mediaBlocks(src) {
  var re = /@media[^{]+\{/g;
  var blocks = [];
  var m;
  while ((m = re.exec(src))) {
    if (!/\(\s*hover\s*:\s*hover\s*\)/.test(m[0])) continue;
    var start = m.index + m[0].length;
    var depth = 1;
    var i = start;
    while (i < src.length && depth) {
      if (src[i] === '{') depth++;
      else if (src[i] === '}') depth--;
      i++;
    }
    blocks.push(src.slice(start, i - 1));
  }
  return blocks;
})(css);
assert(hoverMedia.some(function (block) {
  return /\.rt-plan-choice:hover/.test(block);
}), 'price tiles share .rt-plan-choice:hover inside @media (hover: hover)');

assert(/html\[data-theme\]\s+\.card-link\.rt-price-choice:has\(a\[data-golive-link\]:focus-visible\)/.test(css),
  'price tiles must show the shared highlight on the buy anchor :focus-visible');
assert(css.indexOf('outline: var(--rt-plan-choice-ring)') !== -1 &&
  css.indexOf('box-shadow: var(--rt-plan-choice-glow)') !== -1,
  'price-tile :focus-visible must use the shared ring and glow');

console.log('cards-click-price-1: five checkout tiles are whole-card links; GOLIVE anchors byte-exact');
