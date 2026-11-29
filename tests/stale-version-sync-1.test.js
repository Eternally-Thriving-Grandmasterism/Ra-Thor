/* STALE-VERSION-SYNC-1: public pages name the current licence (AG-SML v1.2),
 * and the privacy pages name the browser storage the code actually uses.
 * Historical mentions are allowlisted by file + marker text.
 * Contact: info@Rathor.ai
 */
'use strict';
var fs = require('fs');
var path = require('path');
var assert = require('assert');
var root = path.join(__dirname, '..');
function read(rel) { return fs.readFileSync(path.join(root, rel), 'utf8'); }

// 1. Licence version: walk the public surface (HTML served by Pages, llms.txt, i18n and locale packs).
var SKIP_DIRS = { '.git': 1, node_modules: 1, crates: 1, target: 1, tests: 1, fixtures: 1, 'src-tauri': 1, fuzz: 1, benches: 1 };
function walk(dir, out) {
  fs.readdirSync(path.join(root, dir), { withFileTypes: true }).forEach(function (ent) {
    var rel = dir ? dir + '/' + ent.name : ent.name;
    if (ent.isDirectory()) { if (!SKIP_DIRS[ent.name]) walk(rel, out); }
    else if (/\.html$/.test(ent.name)) out.push(rel);
  });
  return out;
}
var files = walk('', []);
files.push('llms.txt');
fs.readdirSync(path.join(root, 'i18n')).forEach(function (f) { if (/\.(js|json)$/.test(f)) files.push('i18n/' + f); });
fs.readdirSync(path.join(root, 'locales')).forEach(function (f) { if (/\.json$/.test(f)) files.push('locales/' + f); });
// Runtime JS whose header names the licence (updated by this card).
['js/live_frame_bridge.js', 'one-organism-launch.js', 'mercy-motion-vision-engine.js'].forEach(function (f) { files.push(f); });

var STALE = /(AG-SML\)?\s*v?1\.[01]\b|Sovereign Mercy Licen[cs]e\s*(\(AG-SML\)\s*)?v1\.[01]\b)/;
// Clearly historical lines that may keep an older number.
var ALLOW = [
  { file: 'docs/WHITEPAPER_v4.2.html', marker: 'not the current license stamp' }
];
var stale = [];
files.forEach(function (rel) {
  if (!fs.existsSync(path.join(root, rel))) return;
  read(rel).split('\n').forEach(function (line, i) {
    if (!STALE.test(line)) return;
    var ok = ALLOW.some(function (a) { return a.file === rel && line.indexOf(a.marker) !== -1; });
    if (!ok) stale.push(rel + ':' + (i + 1));
  });
});
assert.deepStrictEqual(stale, [], 'current-licence AG-SML v1.0/v1.1 left on public pages: ' + stale.join(', '));
assert(files.indexOf('privacy.html') !== -1 && files.indexOf('docs/FAQ.html') !== -1, 'walk covers root and docs pages');
assert(read('docs/archive/root-dirs/research/public-engagement-shard/alexandrian-universal-knowledge-dashboard.html').indexOf('AG-SML v1.2') !== -1, 'archive dashboard footer names v1.2');

// 2. Storage evidence in code (what the privacy text must describe).
var chat = read('js/chat.js');
assert(/const STORE_KEY = 'rathor-lattice-sessions-v2'/.test(chat) && /localStorage\.setItem\(STORE_KEY/.test(chat), 'chat sessions live in localStorage');
assert(/caches\.open\(/.test(chat) && /webllm\/model/.test(chat), 'downloaded WebLLM model files live in Cache Storage');
assert(/indexedDB\.databases\(\)/.test(chat) && /purgeIndexedDbModel/.test(chat), 'chat touches IndexedDB only to purge old WebLLM entries');
assert(/caches\.open\(CACHE\)/.test(read('sw.js')), 'service worker keeps the site shell in Cache Storage');
assert(/sessionStorage\.setItem\(/.test(read('js/pwa-install.js')), 'install hints use sessionStorage');
// Council nits (Sherif OK 11:20 PM ET 2026-11-28): each named setting is a real localStorage key.
var pwa = read('js/pwa-install.js');
assert(/DISMISS_KEY = 'rathor-pwa-install-dismissed'/.test(pwa) && /localStorage\.setItem\(DISMISS_KEY/.test(pwa), 'install-prompt dismissal is durable localStorage');
assert(/KEY = 'rathor-theme'/.test(read('js/rathor-theme.js')) && /localStorage\.setItem\(KEY/.test(read('js/rathor-theme.js')), 'theme in localStorage');
assert(/localStorage\.setItem\('rathor-lang'/.test(read('js/i18n-chrome.js')), 'language in localStorage');
assert(/localStorage\.setItem\(WEBLLM_MODEL_KEY/.test(chat) && /localStorage\.setItem\(SETTINGS_KEY/.test(chat) && /localStorage\.setItem\(BACKEND_KEY/.test(chat), 'model, voice and local-server settings in localStorage');
assert(/navigator\.storage\.estimate\(\)/.test(chat) && /navigator\.storage\.persist\(\)/.test(chat), 'chat calls storage.estimate and storage.persist');
var sw = read('sw.js');
['/privacy.html', '/css/rathor-theme.css', '/js/chat.js', '/fonts/cinzel/Cinzel-Regular.woff2', '/icons/ra-thor-icon-192.png', '/manifest.json'].forEach(function (u) {
  assert(sw.indexOf("'" + u + "'") !== -1, 'sw.js PRECACHE lists ' + u);
});
assert(/req\.destination === 'image'/.test(sw), 'sw.js caches images at runtime');

// 3. Privacy pages name those mechanisms and no longer say chat never touches IndexedDB.
function plain(s) { return s.replace(/<[^>]+>/g, '').replace(/\*\*/g, '').replace(/\\"/g, '"'); }
var pages = { 'privacy.html': read('privacy.html'), 'docs/Legal/privacy.md': read('docs/Legal/privacy.md') };
var en = read('i18n/en.js');
var enData5 = (en.match(/"privacyData5": "(.*)",\n/) || [])[1];
assert(enData5, 'en.js privacyData5 present');
pages['i18n/en.js privacyData5'] = enData5;
Object.keys(pages).forEach(function (k) {
  var t = plain(pages[k]);
  ['localStorage', 'Cache Storage', 'sessionStorage', 'IndexedDB only to remove model files left by older versions', 'The service worker keeps a copy of the site’s main pages and its CSS, JavaScript, fonts, images and other site files in Cache Storage',
   'Settings are also kept in localStorage, such as theme, language, chosen model, voice and local-server settings, and whether you dismissed the install prompt',
   'may check how much storage space this site uses and ask the browser to keep this site’s stored data'].forEach(function (needle) {
    assert(t.indexOf(needle) !== -1, k + ' must mention: ' + needle);
  });
  assert(t.indexOf('does not write IndexedDB') === -1, k + ' must drop the old IndexedDB line');
  assert(t.indexOf('Small settings (') === -1 && t.indexOf('copy of the site’s own pages in Cache Storage') === -1, k + ' must drop the pre-nit wording');
});
assert(read('privacy.html').indexOf('Last Updated: 2026-11-28') !== -1 && read('docs/Legal/privacy.md').indexOf('**Last Updated:** 2026-11-28') !== -1, 'privacy dates set to 2026-11-28');
// The privacy.md source keeps "not" in bold; check the raw text too.
assert(read('docs/Legal/privacy.md').indexOf('does **not** write IndexedDB') === -1, 'privacy.md drops the old IndexedDB line');

// 4. The legacy architecture note points readers to the current policy.
var legacy = read('docs/detail-rathorai-sovereign-privacy-first-core-architecture.md');
assert(legacy.indexOf('> **Archived design note (2026-11-28).**') === 0 && legacy.indexOf('https://rathor.ai/privacy.html') !== -1, 'legacy privacy note carries the archived banner and the canonical link');

console.log('stale-version-sync-1: ok (' + files.length + ' public files scanned)');
