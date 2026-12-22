/* PLANS-PAGE-1: new English Plans page with Business and Supporter
 * side by side. The five pinned Payment Links appear byte-exact, the
 * landing no longer hosts the Buy buttons, the Supporter block moved to supporters.html (SUPPORTERS-SPLIT-1),
 * plans.html keeps a #supporter-pass pointer to supporters.html, and plans.html is not
 * added to sw.js or any precache list.
 * Contact: info@Rathor.ai
 */
'use strict';
var fs = require('fs');
var path = require('path');
var assert = require('assert');
var root = path.join(__dirname, '..');
function read(rel) { return fs.readFileSync(path.join(root, rel), 'utf8'); }

var plans = read('plans.html');
var home = read('index.html');
var licence = read('licence.html');
var sw = read('sw.js');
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
  if (id.indexOf('PAYLINK_SP_') === 0) {
    assert.strictEqual(supporters.split(open).length, 2, 'supporters.html must carry ' + id + ' exactly once, byte-exact');
    assert.strictEqual(plans.split(open).length, 1, 'plans.html must no longer carry ' + id + ' (moved to supporters.html)');
  } else {
    assert.strictEqual(plans.split(open).length, 2, 'plans.html must carry ' + id + ' exactly once, byte-exact');
  }
});

assert(plans.indexOf('src="/js/checkout-proxy-1.js"') !== -1, 'plans.html must load the unchanged checkout-proxy-1.js');
assert(plans.indexOf('src="/js/family-nav-2026-08-22.js"') !== -1, 'plans.html must load the shared nav and footer');
assert(supporters.indexOf('src="/js/checkout-proxy-1.js"') !== -1, 'supporters.html must load the unchanged checkout-proxy-1.js');
assert(supporters.indexOf('src="/js/family-nav-2026-08-22.js"') !== -1, 'supporters.html must load the shared nav and footer');

var spPlans = supporters.match(/<section id="supporter-pass"[\s\S]*?<\/section>/);
assert(spPlans, 'supporters.html must carry #supporter-pass');
var spAlias = plans.match(/<section id="supporter-pass"[\s\S]*?<\/section>/);
assert(spAlias, 'plans.html keeps the #supporter-pass anchor for older links');
assert(spAlias[0].indexOf('href="/supporters.html#supporter-pass"') !== -1, 'plans.html #supporter-pass points to supporters.html');
assert(plans.indexOf('href="/supporters.html"') !== -1, 'plans.html cross-links to supporters.html');
assert(supporters.indexOf('href="/plans.html"') !== -1, 'supporters.html cross-links to plans.html');
assert(home.indexOf('buy.stripe.com') === -1, 'landing Buy buttons have moved off index.html');
assert(spPlans[0].indexOf('data-rt-supporter-disclosure') !== -1, 'disclosure sits inside #supporter-pass');
assert(spPlans[0].indexOf('73 Kingmount Cres') !== -1, 'seller address sits inside #supporter-pass');
assert(spPlans[0].indexOf('href="/supporter-terms.html"') !== -1, 'supporter-terms link sits inside #supporter-pass');
assert(spPlans[0].indexOf('href="/privacy.html"') !== -1, 'privacy link sits inside #supporter-pass');

var biz = plans.match(/<section id="business"[\s\S]*?<\/section>/);
assert(biz, 'plans.html must carry #business');
assert(biz[0].indexOf('href="/terms-of-sale.html"') !== -1, 'terms-of-sale.html link sits in #business');
assert(biz[0].indexOf('href="/privacy.html"') !== -1, 'privacy.html link sits in #business');
assert(biz[0].indexOf('<li>• Paid once. You can renew anytime by buying a new licence; nothing renews automatically.</li>') !== -1, '#business keeps the paid-once bullet itself');
assert(biz[0].indexOf('The person buying must be 18 or older and able to bind the organisation.') !== -1, '#business keeps the licence.html 18+ line');
assert(biz[0].indexOf('href="/pilot.html"') !== -1, '#business links the pilot');
assert(biz[0].indexOf('mailto:info@Rathor.ai') !== -1, '#business carries the business email');
assert(biz[0].indexOf('tel:+16504447224') !== -1 && biz[0].indexOf('tel:+14169047332') !== -1, '#business carries the business phones');
assert(biz[0].indexOf('data-golive-link="PAYLINK_100"') !== -1 && biz[0].indexOf('data-golive-link="PAYLINK_400"') !== -1, 'licence Buy anchors sit in #business');
assert(biz[0].indexOf('PAYLINK_SP_') === -1, 'Supporter Buy anchors do not sit in #business');

assert(plans.indexOf('id="business"') < plans.indexOf('id="supporter-pass"'), '#business comes before #supporter-pass');
assert(plans.indexOf('id="plans-top"') !== -1, 'plans.html has #plans-top');
assert(plans.indexOf('id="choose"') !== -1, 'plans.html has #choose');
assert(plans.indexOf('id="free"') !== -1, 'plans.html has #free');
assert(plans.indexOf('id="questions"') !== -1, 'plans.html has #questions');
assert(!/\bclass="[^"]*\bfaq-accordion\b/.test(plans) && plans.indexOf('faq-accordion') === -1, 'plans.html must not use the faq-accordion class (science-map-lock injectFaq hook)');
var questions = plans.match(/<section id="questions"[\s\S]*?<\/section>/);
assert(questions, 'plans.html must carry #questions as a section');
assert.strictEqual((questions[0].match(/<details>/g) || []).length, 4, '#questions must have exactly 4 FAQ items');
assert(plans.indexOf('id="contact"') !== -1, 'plans.html has #contact');
assert(!/\bid=["']compare["']/.test(plans) && plans.indexOf('#compare') === -1, 'plans.html has no #compare table');

assert(plans.indexOf('>Commercial &amp; Free Use Licenses</h1>') !== -1, 'H1 is Commercial & Free Use Licenses');
assert(sw.indexOf('plans.html') === -1 && sw.indexOf('/plans.html') === -1, 'plans.html is absent from sw.js');

assert(plans.indexOf('lang="en"') !== -1, 'plans.html is English');
assert(plans.indexOf('discord.gg/nFRczVx5xQ') === -1, 'community Discord invite is not hardcoded on plans.html');
assert(plans.indexOf('discord.gg/neUQMsTn6A') === -1, 'Supporter Discord invite stays in the terms, not this page (the landing block has no invite URL)');

['index.html', 'licence.html', 'sw.js', 'PUBLIC_CLAIM.lock.md', 'js/chat.js', 'js/checkout-proxy-1.js'].forEach(function (f) {
  /* Presence check only: this card must not be the source of edits to these files.
     Byte-identity of the locked files is asserted by art-uplift-3 and licence-self-serve-lock. */
  assert(fs.existsSync(path.join(root, f)), f + ' must remain in the repo');
});

console.log('plans-page-1: five anchors byte-exact, disclosure in #supporter-pass, paid-once bullet and terms/privacy in #business, #business before #supporter-pass, no faq-accordion, exactly 4 FAQ items, no #compare, absent from sw.js');
