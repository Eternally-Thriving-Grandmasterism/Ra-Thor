/* HOME-PLANS-ENTRY-1: the landing page has no Stripe Buy buttons.
 * Buyers are pointed to the Plans page. The #supporter-pass alias stays.
 * Contact: info@Rathor.ai
 */
'use strict';
var fs = require('fs');
var path = require('path');
var assert = require('assert');
var root = path.join(__dirname, '..');
function read(rel) { return fs.readFileSync(path.join(root, rel), 'utf8'); }

var home = read('index.html');
assert(home.indexOf('buy.stripe.com') === -1, 'index.html must not carry buy.stripe.com links');
assert(home.indexOf('data-golive-link') === -1, 'index.html must not carry Payment Link Buy buttons');
assert(home.indexOf('data-checkout-href') === -1, 'index.html must not carry data-checkout-href Buy buttons');

var plans = home.match(/<section id="plans"[\s\S]*?<\/section>/);
assert(plans, 'index.html must have a #plans section');
assert(plans[0].indexOf('href="/plans.html"') !== -1, 'Plans section links to /plans.html');
assert(plans[0].indexOf('href="/plans.html#business"') !== -1, 'Plans section links to /plans.html#business');
assert(plans[0].indexOf('href="/supporters.html#supporter-pass"') !== -1, 'Plans section Supporter Pass card links to /supporters.html#supporter-pass');
assert(home.indexOf('href="/plans.html#supporter-pass"') === -1 && home.indexOf('href="/#supporter-pass"') === -1, 'index.html no longer routes Supporter Pass through Plans or the Home alias');
assert(home.indexOf('<a href="/supporters.html#supporter-pass" class="hover:text-amber-200">Supporter Pass</a>') !== -1, 'Home footer Supporter Pass link points to /supporters.html#supporter-pass');
assert(plans[0].indexOf('id="supporter-pass"') !== -1, 'Plans section keeps the #supporter-pass alias');
assert(plans[0].indexOf('Commercial licence') !== -1 && plans[0].indexOf('Supporter Pass') !== -1,
  'Plans section presents the commercial licence and the Supporter Pass as equals');
assert((plans[0].match(/class="[^"]*\bcard-link\b/g) || []).length === 2, 'Plans section has two clickable cards');
assert((plans[0].match(/class="stretched-link/g) || []).length === 2, 'each Plans card has a stretched-link');
assert(!/US\s*\$\s*\d/.test(plans[0]) && plans[0].indexOf('buy.stripe.com') === -1,
  'Plans section does not restate prices or carry Buy links');

var supporters = read('supporters.html');
assert(supporters.indexOf('You can buy a Supporter Pass on the <a href="#supporter-pass" class="text-amber-300 underline">Supporter Pass section</a> above.') !== -1,
  'supporters.html names list points to the Supporter Pass section on the same page');

assert(supporters.indexOf('https://buy.stripe.com/dRm6oG1SYfni68N1jz8N202') !== -1, 'pinned Supporter Payment Links live on supporters.html');
assert(read('plans.html').indexOf('PAYLINK_SP_') === -1, 'Supporter Payment Links are no longer on plans.html');
assert(read('plans.html').indexOf('https://buy.stripe.com/bJe28qbty6QM7cR3rH8N200') !== -1, 'pinned licence Payment Links stay on plans.html');

console.log('home-plans-entry-1: no Buy links on index.html, Plans section points to /plans.html, supporters.html line exact');
