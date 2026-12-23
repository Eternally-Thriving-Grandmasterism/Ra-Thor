/* PLANS-CARD-STATE-1: the three Plans chooser cards and the two
 * landing Plans cards share one highlight class. Hover is gated
 * behind @media (hover: hover). Contact: info@Rathor.ai
 */
'use strict';
var fs = require('fs');
var path = require('path');
var assert = require('assert');
var root = path.join(__dirname, '..');
function read(rel) { return fs.readFileSync(path.join(root, rel), 'utf8'); }

var css = read('css/rathor-theme.css');
var plans = read('plans.html');
var home = read('index.html');
var supporters = read('supporters.html');

assert(plans.indexOf('rt-plans-business-card') === -1,
  'plans.html must not pre-highlight one chooser card with rt-plans-business-card');
assert(!/\.rt-plans-business-card\s*\{/.test(plans) && !/\.rt-plans-business-card\s*\{/.test(css),
  'the old one-card outline rule must be gone');

var choose = plans.match(/<section id="choose"[\s\S]*?<\/section>/);
assert(choose, 'plans.html must keep #choose');
var chooseCards = choose[0].match(/class="[^"]*\bcard-link\b[^"]*"/g) || [];
assert.strictEqual(chooseCards.length, 3, '#choose must have three clickable cards');
chooseCards.forEach(function (cls, i) {
  assert(/\brt-plan-choice\b/.test(cls), 'chooser card ' + (i + 1) + ' must use the shared rt-plan-choice class');
  assert(/\brt-card-uniform\b/.test(cls), 'chooser card ' + (i + 1) + ' must keep rt-card-uniform');
});
assert.strictEqual((choose[0].match(/class="stretched-link/g) || []).length, 3,
  'each chooser card keeps a stretched-link');
assert(!/\bid=["'][^"']+["']/.test(choose[0].replace(/<section id="choose"/, '<section ')),
  'chooser cards have no ids that would pre-highlight via :target');

var homePlans = home.match(/<section id="plans"[\s\S]*?<\/section>/);
assert(homePlans, 'index.html must keep #plans');
var homeCards = homePlans[0].match(/class="[^"]*\bcard-link\b[^"]*"/g) || [];
assert.strictEqual(homeCards.length, 2, 'landing Plans section has two clickable cards');
homeCards.forEach(function (cls, i) {
  assert(/\brt-plan-choice\b/.test(cls), 'landing Plans card ' + (i + 1) + ' must use the shared rt-plan-choice class');
  assert(!/\bcard-hover\b/.test(cls), 'landing Plans card ' + (i + 1) + ' must not use a separate card-hover highlight');
});
assert.strictEqual((homePlans[0].match(/class="stretched-link/g) || []).length, 2,
  'each landing Plans card keeps a stretched-link');

assert(/\.rt-plan-choice\s*\{/.test(css), 'css/rathor-theme.css must define .rt-plan-choice');
assert(/--rt-plan-choice-ring:/.test(css) && /--rt-plan-choice-glow:/.test(css),
  'highlight colour, width and glow must live on shared custom properties');

function mediaBlocks(src, query) {
  var re = /@media[^{]+\{/g;
  var blocks = [];
  var m;
  while ((m = re.exec(src))) {
    if (!query.test(m[0])) continue;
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
}

var hoverMedia = mediaBlocks(css, /\(\s*hover\s*:\s*hover\s*\)/);
assert(hoverMedia.length >= 1, 'css must contain @media (hover: hover)');
assert(hoverMedia.some(function (block) {
  return /\.card-link:hover/.test(block);
}), 'the shared .card-link:hover ring must sit inside @media (hover: hover)');
assert(hoverMedia.some(function (block) {
  return /\.rt-plan-choice:hover/.test(block);
}), 'the .rt-plan-choice:hover highlight must sit inside @media (hover: hover)');

var unGatedPlanHover = css.replace(/@media\s*\(\s*hover\s*:\s*hover\s*\)\s*\{[\s\S]*?\n\}/g, '');
assert(!/\.rt-plan-choice:hover/.test(unGatedPlanHover),
  'no .rt-plan-choice:hover rule may apply outside @media (hover: hover)');

assert(/html\[data-theme\]\s+\.card-link\.rt-plan-choice:has\(\.stretched-link:focus-visible\)/.test(css),
  'plan-choice cards must show the shared highlight on :focus-visible');
assert(css.indexOf('outline: var(--rt-plan-choice-ring)') !== -1 &&
  css.indexOf('box-shadow: var(--rt-plan-choice-glow)') !== -1,
  'hover and :focus-visible must both use the shared ring and glow variables');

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

console.log('plans-card-state-1: shared rt-plan-choice class, hover gated by (hover: hover), five Payment Links unchanged');
