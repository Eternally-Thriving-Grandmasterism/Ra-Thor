/* PLANS-NAV-1 / NAV-TRIM-1: Plans sits after Employ in the six-link top nav,
 * and in every footer Directory with the licence / contact group.
 * English label, no new i18n key (same pattern as Whitepaper).
 * Contact: info@Rathor.ai
 */
'use strict';
var fs = require('fs');
var path = require('path');
var assert = require('assert');
var root = path.join(__dirname, '..');
function read(rel) { return fs.readFileSync(path.join(root, rel), 'utf8'); }

var nav = read('js/family-nav-2026-08-22.js');
var links = nav.slice(nav.indexOf('var LINKS = ['), nav.indexOf('];', nav.indexOf('var LINKS = [')) + 2);
assert(links.indexOf("{ href: '/plans.html', label: 'Plans' }") !== -1, 'top nav LINKS must include Plans');

var employAt = links.indexOf("{ href: '/employ.html', label: 'Employ' }");
var plansAt = links.indexOf("{ href: '/plans.html', label: 'Plans' }");
var paperAt = links.indexOf("{ href: '/docs/WHITEPAPER_v4.3.html', label: 'Whitepaper' }");
assert(employAt !== -1 && plansAt !== -1 && paperAt !== -1, 'Employ, Plans and Whitepaper must all be in LINKS');
assert(plansAt < employAt && employAt < paperAt, 'Plans must sit before Employ, and Employ before Whitepaper, in the top nav (COMICS-SALES-NAV-1)');
assert((links.match(/href:/g) || []).length === 7, 'top nav is the seven-link bar (COMICS-SALES-NAV-1)');
assert(links.indexOf("{ href: '/pilot.html'") === -1, 'Pilot is not in the trimmed top nav');

var navKey = nav.slice(nav.indexOf('var NAV_KEY = {'), nav.indexOf('};', nav.indexOf('var NAV_KEY = {')));
assert(navKey.indexOf("/plans.html") === -1, 'Plans follows the Whitepaper pattern: no new i18n nav key');

var footerStart = nav.indexOf('  function siteFooter() {');
var footerEnd = nav.indexOf('\n  }\n', footerStart);
assert(footerStart !== -1 && footerEnd !== -1, 'siteFooter() not found');
var footer = nav.slice(footerStart, footerEnd);
assert(footer.indexOf("'<a href=\"/plans.html\">Plans</a>'") !== -1, 'JS fallback footer must include an unhooked Plans link');
var plansFoot = footer.indexOf("'<a href=\"/plans.html\">Plans</a>'");
var licenceFoot = footer.indexOf("'<a href=\"/licence.html\"'");
var contactFoot = footer.indexOf("'<a href=\"/contact.html\"'");
assert(plansFoot !== -1 && licenceFoot !== -1 && contactFoot !== -1, 'footer still has Plans, Licence and Contact');
assert(contactFoot < plansFoot && plansFoot < licenceFoot, 'Plans sits in the footer with the licence / contact group, immediately before Licence');

var home = read('index.html');
var homeFoot = home.match(/<footer[\s\S]*?<\/footer>/);
assert(homeFoot, 'index.html must have a static footer');
assert(/<a href="\/plans.html"[^>]*>Plans<\/a>/.test(homeFoot[0]), 'index.html static footer must include Plans');
var homePlans = homeFoot[0].indexOf('href="/plans.html"');
var homeLicence = homeFoot[0].indexOf('href="/licence.html"');
assert(homePlans !== -1 && homeLicence !== -1 && homePlans < homeLicence, 'index.html footer puts Plans immediately before Licence');

var pages = fs.readdirSync(root).filter(function (f) { return /\.html$/.test(f); });
var withNav = pages.filter(function (f) {
  return read(f).indexOf('/js/family-nav-2026-08-22.js') !== -1;
});
assert(withNav.indexOf('plans.html') !== -1, 'plans.html must load the shared nav');
assert(withNav.indexOf('pilot.html') !== -1, 'pilot.html must load the shared nav so Plans appears there too');
assert(withNav.indexOf('chat.html') !== -1, 'chat.html must load the shared nav');
assert(withNav.length >= 20, 'expected the shared nav on the public pages, found ' + withNav.length);

withNav.forEach(function (f) {
  var html = read(f);
  assert(html.indexOf('/js/family-nav-2026-08-22.js') !== -1, f + ' must load family-nav');
  /* No second family-nav script, and no static family pill bar that would double the header. */
  assert((html.match(/family-nav-2026-08-22\.js/g) || []).length === 1, f + ' must load family-nav once');
  assert(!/id="rt-family-nav"/.test(html), f + ' must not hard-code a second family nav');
});

assert(read('sw.js').indexOf('plans.html') === -1, 'PLANS-NAV-1 must not add plans.html to sw.js');

console.log('plans-nav-1: Plans after Employ in the six-link top nav, Plans in both footers before Licence, ' + withNav.length + ' pages load the shared nav once, sw.js untouched');
