/* RATHORAI-RENAME-1 (RATHORAI-CLOSE-1, 2026-12-07): content guard for the Ra-Thor → Rathor.ai rename.
 * Allowed old-name spots: repo URLs (…/Eternally-Thriving-Grandmasterism/Ra-Thor…), the /Launch-Ra-Thor.html path,
 * the marks list "RATHORAI / Ra-Thor", and the dated "(formerly Ra-Thor…" history mentions.
 */
var fs = require('fs');
var path = require('path');
var vm = require('vm');
var root = path.join(__dirname, '..');
function assert(cond, msg) { if (!cond) throw new Error(msg); }
function read(rel) { return fs.readFileSync(path.join(root, rel), 'utf8'); }
function pack(lang) {
  var ctx = { window: {} };
  vm.runInNewContext(read('i18n/' + lang + '.js'), ctx);
  return ctx.window.translations[lang];
}
function stripAllowed(s) {
  return s
    .replace(/Eternally-Thriving-Grandmasterism\/Ra-Thor/g, '')
    .replace(/\/Launch-Ra-Thor\.html/g, '')
    .replace(/RATHORAI \/ Ra-Thor/g, '')
    .replace(/\(formerly Ra-Thor/g, '');
}

/* 1. English runtime pack: no old name outside the allowed spots. */
var en = pack('en');
Object.keys(en).forEach(function (k) {
  assert(String(en[k]).indexOf('Ra-Thor') === -1 || stripAllowed(String(en[k])).indexOf('Ra-Thor') === -1,
    'en.js ' + k + ' still says Ra-Thor outside a repo URL, the Launch path, the marks list or a formerly line');
});

/* 2. Every pack's licenceLead names Rathor.ai only. */
fs.readdirSync(path.join(root, 'i18n')).filter(function (f) { return /^[a-z]{2}\.js$/.test(f); }).forEach(function (f) {
  var lang = f.slice(0, 2);
  var p = pack(lang);
  assert(typeof p.licenceLead === 'string', lang + ' has licenceLead');
  assert(p.licenceLead.indexOf('Ra-Thor') === -1, lang + ' licenceLead still says Ra-Thor');
});

/* 3. Owner line: exact text with ™, never ® on any Rathor form. */
var OWNER = 'RATHOR.AI\u2122 is a trademark of Autonomicity Games Inc.';
assert(read('index.html').indexOf(OWNER) !== -1, 'index.html carries the exact owner line');
assert(String(en.footerTrademarksText).indexOf(OWNER) !== -1, 'en.js footerTrademarksText carries the exact owner line');
var NO_R = /(RATHOR\.AI|Rathor\.ai|RATHORAI)\s*(\u00ae|&reg;)/;
['index.html', 'licence.html', 'comics.html', 'docs/WHITEPAPER_v4.2.html', 'i18n/en.js'].forEach(function (rel) {
  assert(!NO_R.test(read(rel)), rel + ' must not put ® on a Rathor form');
});

/* 4. v4.2 is a dated record with a banner that links the current paper. */
var v42 = read('docs/WHITEPAPER_v4.2.html');
var b = v42.indexOf('class="rt-doc-banner"');
assert(b !== -1, 'v4.2 banner exists');
var banner = v42.slice(b, v42.indexOf('</p>', b));
assert(banner.indexOf('Earlier version, kept for the record. Ra-Thor is now Rathor.ai; see') !== -1, 'v4.2 banner wording');
assert(banner.indexOf('href="/docs/WHITEPAPER_v4.3.html"') !== -1, 'v4.2 banner links v4.3');
assert(v42.indexOf(OWNER) !== -1, 'v4.2 carries the current owner line');

/* 5. Privacy repository sentence. */
assert(read('privacy.html').indexOf('part of the public Rathor.ai site and its source repository') !== -1, 'privacy.html repository sentence');

/* 6. Hero alts and the docs cover alt carry no old name. */
function heroAlt(html, page) {
  var s = html.indexOf('<figure class="rt-art-hero');
  assert(s !== -1, page + ' hero figure');
  var fig = html.slice(s, html.indexOf('</figure>', s));
  var m = fig.match(/\balt="([^"]*)"/);
  assert(m, page + ' hero alt');
  return m[1];
}
['Launch-Ra-Thor.html', 'briefing.html', 'chat.html', 'employ.html', 'examples.html', 'pilot.html',
 'sovereign-shard.html', 'web-forge.html', 'go-x.html'].forEach(function (page) {
  assert(heroAlt(read(page), page).indexOf('Ra-Thor') === -1, page + ' hero alt still says Ra-Thor');
});
var gen = require(path.join(root, 'scripts/docs-pretty/build.js'));
var build = read('scripts/docs-pretty/build.js');
var cover = build.match(/var COVER_ALT = '([^']*)';/);
assert(cover && cover[1].indexOf('Ra-Thor') === -1, 'COVER_ALT has no Ra-Thor');
gen.DOCS.forEach(function (d) {
  assert(heroAlt(read(d.html), d.html).indexOf('Ra-Thor') === -1, d.html + ' cover alt still says Ra-Thor');
});

console.log('rathorai-rename-1: ok');
