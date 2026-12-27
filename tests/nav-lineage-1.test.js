// NAV-TRIM-1: the shared top nav is the six-link bar
// Home · Chat · Employ · Plans · Whitepaper · Contact.
// Pilot, Moments, Examples, Lineage and Privacy live in every shared footer,
// and Lineage is first in the footer's Learn cluster.
// NAV-I18N-CHROME-1: packs still translate navExamples and navLineage (footer hooks),
// remaining top-bar links carry data-i18n, and a non-chrome page applies them.
'use strict';
const fs = require('fs');
const path = require('path');
const assert = require('assert');
const vm = require('vm');
const root = path.join(__dirname, '..');
function read(rel) { return fs.readFileSync(path.join(root, rel), 'utf8'); }
const nav = read('js/family-nav-2026-08-22.js');
const links = nav.slice(nav.indexOf('var LINKS = ['), nav.indexOf('];', nav.indexOf('var LINKS = [')) + 2);
// COMICS-SALES-NAV-1 (Dec 21 2026, draft): Comics joins the top bar right after Home.
const ORDER = [
  { href: '/', label: 'Home' },
  { href: '/comics.html', label: 'Comics', highlight: true },
  { href: '/plans.html', label: 'Plans' },
  // SUPPORTERS-NAV-1 (Dec 25 2026, draft): Supporters joins the top bar right beside Plans.
  { href: '/supporters.html', label: 'Supporters' },
  { href: '/employ.html', label: 'Employ' },
  { href: '/chat.html', label: 'Chat' },
  { href: '/docs/WHITEPAPER_v4.3.html', label: 'Whitepaper' },
  // LINEAGE-NAV-2 (Dec 27 2026, draft): Lineage joins the top bar after Whitepaper, before Contact.
  { href: '/lineage.html', label: 'Lineage' },
  { href: '/contact.html', label: 'Contact' }
];
ORDER.forEach(function (item, i) {
  const needle = "{ href: '" + item.href + "', label: '" + item.label + "'";
  assert.ok(links.indexOf(needle) !== -1, 'top nav LINKS must include ' + item.label);
  if (i > 0) {
    const prev = "{ href: '" + ORDER[i - 1].href + "', label: '" + ORDER[i - 1].label + "'";
    assert.ok(links.indexOf(prev) < links.indexOf(needle), item.label + ' must follow ' + ORDER[i - 1].label);
  }
});
assert.strictEqual((links.match(/href:/g) || []).length, 9, 'top nav is exactly nine links (LINEAGE-NAV-2)');

const MOVED = [
  { href: '/pilot.html', label: 'Pilot' },
  { href: '/micro-moment.html', label: 'Moments' },
  { href: '/examples.html', label: 'Examples' },
  { href: '/privacy.html', label: 'Privacy' }
];
MOVED.forEach(function (item) {
  assert.ok(links.indexOf(item.href) === -1, item.label + ' must not remain in the top bar');
});

for (const gone of ['Launch-Ra-Thor', 'sovereign-shard', 'web-forge']) {
  assert.ok(links.indexOf('/' + gone + '.html') === -1, gone + ' lives under Examples, not the top bar');
  assert.ok(nav.indexOf('<a href="/' + gone + '.html"') !== -1, gone + ' stays in the fallback footer');
  assert.ok(read('examples.html').indexOf('href="/' + gone + '.html"') !== -1, 'examples.html links ' + gone);
}

const footerStart = nav.indexOf('  function siteFooter() {');
const footerEnd = nav.indexOf('\n  }\n', footerStart);
assert.ok(footerStart !== -1 && footerEnd !== -1, 'siteFooter() not found');
const footer = nav.slice(footerStart, footerEnd);
assert.ok(footer.indexOf("'<a href=\"/lineage.html\"' + fk('navLineage') + '>Lineage</a>'") !== -1, 'fallback footer hooks navLineage');
assert.ok(footer.indexOf("'<a href=\"/examples.html\"' + fk('navExamples') + '>Examples</a>'") !== -1, 'fallback footer hooks navExamples');
assert.ok(footer.indexOf("'<a href=\"/pilot.html\"' + fk('navPilot') + '>Pilot</a>'") !== -1, 'fallback footer hooks navPilot');
assert.ok(footer.indexOf("'<a href=\"/micro-moment.html\"' + fk('homeMoments') + '>Micro-moments</a>'") !== -1, 'fallback footer keeps Moments');
assert.ok(footer.indexOf("'<a href=\"/privacy.html\"' + fk('navPrivacy') + '>Privacy</a>'") !== -1, 'fallback footer hooks navPrivacy');

function learnFirst(html, where) {
  const lineage = html.indexOf('href="/lineage.html"') !== -1 ? html.indexOf('href="/lineage.html"') : html.indexOf("href=\\\"/lineage.html\\\"");
  const lineageAlt = html.search(/href="\/lineage\.html"/);
  const lin = html.search(/href=\\?"\/lineage\.html\\?"/);
  assert.ok(lin !== -1, where + ' must include Lineage');
  const cluster = [
    html.search(/href=\\?"\/science-watches\.html\\?"/),
    html.search(/href=\\?"\/constellation-week\.html\\?"/),
    html.search(/github\.com\/Eternally-Thriving-Grandmasterism\/Ra-Thor/)
  ].filter(function (i) { return i !== -1; });
  cluster.forEach(function (i) {
    assert.ok(lin < i, where + ': Lineage must be first in the Learn cluster');
  });
}
learnFirst(footer, 'JS fallback footer');

const homeFoot = read('index.html').match(/<footer[\s\S]*?<\/footer>/);
assert.ok(homeFoot, 'index.html must have a static footer');
MOVED.forEach(function (item) {
  const href = item.href;
  assert.ok(homeFoot[0].indexOf('href="' + href + '"') !== -1, 'index.html footer must include ' + item.label);
  assert.ok(footer.indexOf('href="' + href + '"') !== -1, 'JS fallback footer must include ' + item.label);
});
learnFirst(homeFoot[0], 'index.html footer');

assert.ok(nav.indexOf("a.setAttribute('data-i18n', navKey)") !== -1, 'top bar links carry data-i18n');
const PUBLIC = ['index.html', 'chat.html', 'employ.html', 'pilot.html', 'Launch-Ra-Thor.html',
  'micro-moment.html', 'sovereign-shard.html', 'web-forge.html', 'contact.html', 'privacy.html',
  'licence.html', 'lineage.html', 'examples.html', 'science-watches.html', 'constellation-week.html', 'briefing.html', 'go-x.html', 'plans.html'];
for (const f of PUBLIC) {
  const html = read(f);
  assert.ok(/\/js\/family-nav-2026-08-22\.js/.test(html), f + ' must load family-nav (six-link bar)');
}
const en = read('i18n/en.js');
assert.ok(/"navLineage": "Lineage"/.test(en), 'en navLineage key');
assert.ok(/"navExamples": "Examples"/.test(en), 'en navExamples key');

const chrome = read('js/i18n-chrome.js');
assert.ok(/navExamples:\s*1/.test(chrome), 'chrome allowlist includes navExamples');
assert.ok(/navLineage:\s*1/.test(chrome), 'chrome allowlist includes navLineage');
assert.ok(chrome.indexOf("'/examples.html': 'navExamples'") !== -1, 'chrome stamps examples');
assert.ok(chrome.indexOf("'/lineage.html': 'navLineage'") !== -1, 'chrome stamps lineage');

const RTL = { ar: 1, fa: 1, he: 1 };
const RTL_RE = /[\u0590-\u08FF\uFB1D-\uFDFF\uFE70-\uFEFF]/;
function loadPack(lang) {
  const sandbox = { window: { translations: {} } };
  vm.createContext(sandbox);
  vm.runInContext(fs.readFileSync(path.join(root, 'i18n/' + lang + '.js'), 'utf8'), sandbox, { filename: lang + '.js' });
  return sandbox.window.translations[lang];
}
const packs = fs.readdirSync(path.join(root, 'i18n')).filter((f) => /^[a-z]{2}\.js$/.test(f)).sort();
assert.strictEqual(packs.length, 23, 'expected 23 locale packs');
const enPack = loadPack('en');
assert.strictEqual(enPack.navExamples, 'Examples');
assert.strictEqual(enPack.navLineage, 'Lineage');
for (const file of packs) {
  const lang = file.slice(0, 2);
  const pack = loadPack(lang);
  assert.strictEqual(typeof pack.navExamples, 'string', lang + ' navExamples');
  assert.strictEqual(typeof pack.navLineage, 'string', lang + ' navLineage');
  assert.ok(pack.navExamples.trim() !== '' && pack.navLineage.trim() !== '', lang + ' labels must be non-empty');
  if (lang !== 'en') {
    assert.notStrictEqual(pack.navExamples, enPack.navExamples, lang + ' navExamples must not stay English');
    assert.notStrictEqual(pack.navLineage, enPack.navLineage, lang + ' navLineage must not stay English');
  }
  if (RTL[lang]) {
    assert.ok(RTL_RE.test(pack.navExamples), lang + ' navExamples must be RTL script');
    assert.ok(RTL_RE.test(pack.navLineage), lang + ' navLineage must be RTL script');
  }
}

const siteLabels = {
  en: ['Examples', 'Lineage'],
  ar: ['الأمثلة', 'النسب'],
  es: ['Ejemplos', 'Linaje'],
  fr: ['Exemples', 'Lignée'],
  nl: ['Voorbeelden', 'Afstamming'],
  de: ['Beispiele', 'Abstammung'],
  zh: ['示例', '谱系'],
  ja: ['実例', '系譜'],
  pt: ['Exemplos', 'Linhagem'],
  ru: ['Примеры', 'Родословная'],
  hi: ['उदाहरण', 'वंश']
};
const site = read('ra-thor-website-1.html');
for (const lang of Object.keys(siteLabels)) {
  const m = site.match(new RegExp('^\\s+' + lang + ': (\\{.*\\}),?\\s*$', 'm'));
  assert.ok(m, 'ra-thor-website-1.html dictionary has ' + lang);
  const obj = JSON.parse(m[1]);
  assert.strictEqual(obj.navExamples, siteLabels[lang][0], lang + ' website navExamples');
  assert.strictEqual(obj.navLineage, siteLabels[lang][1], lang + ' website navLineage');
}

function makeEl(tag) {
  return {
    tagName: tag,
    id: '',
    href: '',
    textContent: '',
    innerHTML: '',
    className: '',
    style: {},
    children: [],
    _attrs: {},
    classList: {
      add() {},
      remove() {},
      contains() { return false; },
      toggle() {}
    },
    setAttribute(k, v) {
      this._attrs[k] = String(v);
      if (k === 'id') this.id = String(v);
    },
    getAttribute(k) {
      if (k in this._attrs) return this._attrs[k];
      if (k === 'href') return this.href || null;
      return null;
    },
    removeAttribute(k) { delete this._attrs[k]; },
    appendChild(child) { this.children.push(child); return child; },
    insertBefore(child) { this.children.unshift(child); return child; },
    querySelector() { return null; },
    querySelectorAll(sel) {
      if (sel === 'a[data-i18n]') return this.children.filter((c) => c._attrs && c._attrs['data-i18n']);
      if (sel === 'a[href]') return this.children.filter((c) => c.tagName === 'a' || c.href);
      return [];
    },
    addEventListener() {}
  };
}
(function applyOnFamilyNavOnlyPage() {
  const fr = loadPack('fr');
  const store = { 'rathor-lang': 'fr' };
  const ids = {};
  const body = makeEl('body');
  const htmlEl = makeEl('html');
  const head = makeEl('head');
  function remember(node) {
    if (node && node.id) ids[node.id] = node;
    return node;
  }
  const origAppend = body.appendChild;
  body.appendChild = function (child) { origAppend.call(this, child); return remember(child); };
  const origInsert = body.insertBefore;
  body.insertBefore = function (child) { origInsert.call(this, child); return remember(child); };
  head.appendChild = function (child) { return child; };
  const win = {
    RT_LANG_HIDE: false,
    document: {
      documentElement: htmlEl,
      head: head,
      body: body,
      readyState: 'complete',
      getElementById(id) { return ids[id] || null; },
      querySelector() { return null; },
      querySelectorAll() { return []; },
      createElement(tag) { return makeEl(tag); },
      addEventListener() {}
    },
    localStorage: {
      getItem(k) { return Object.prototype.hasOwnProperty.call(store, k) ? store[k] : null; },
      setItem(k, v) { store[k] = String(v); },
      removeItem(k) { delete store[k]; }
    },
    navigator: { standalone: false },
    matchMedia() { return { matches: false }; },
    dispatchEvent() {},
    location: { pathname: '/micro-moment.html' },
    addEventListener() {},
    translations: { en: enPack, fr: fr }
  };
  win.window = win;
  const src = nav.replace('window.RT_LANG_HIDE = true;', 'window.RT_LANG_HIDE = false;');
  vm.runInNewContext(src, win);
  const bar = ids['rt-family-nav'];
  assert.ok(bar, 'family nav mounted on a page without i18n-chrome');
  const byKey = {};
  const hrefs = [];
  bar.querySelectorAll('a[href]').forEach((a) => { hrefs.push(a.href); });
  bar.querySelectorAll('a[data-i18n]').forEach((a) => { byKey[a.getAttribute('data-i18n')] = a; });
  assert.strictEqual(hrefs.length, 9, 'mounted top bar has exactly nine links (LINEAGE-NAV-2)');
  assert.ok(!byKey.navExamples && !byKey.navPilot && !byKey.navMoments && !byKey.navPrivacy,
    'trimmed links must not stay on the top bar');
  assert.strictEqual(byKey.navChat && byKey.navChat.textContent, 'Chat' === fr.navChat ? 'Chat' : fr.navChat);
  assert.strictEqual(byKey.navEmploy && byKey.navEmploy.textContent, fr.navEmploy);
  assert.strictEqual(byKey.navContact && byKey.navContact.textContent, fr.navContact);
  assert.strictEqual(byKey.navChat.getAttribute('data-i18n'), 'navChat');
  assert.strictEqual(byKey.navEmploy.getAttribute('data-i18n'), 'navEmploy');
  assert.strictEqual(byKey.navContact.getAttribute('data-i18n'), 'navContact');
  const ar = loadPack('ar');
  win.translations.ar = ar;
  win.rtApplyFooterI18n('ar');
  assert.strictEqual(byKey.navChat.textContent, ar.navChat);
  assert.strictEqual(byKey.navEmploy.textContent, ar.navEmploy);
  assert.strictEqual(byKey.navContact.textContent, ar.navContact);
  assert.strictEqual(byKey.navChat.getAttribute('dir'), 'rtl');
  assert.strictEqual(byKey.navEmploy.getAttribute('dir'), 'rtl');
  assert.strictEqual(byKey.navContact.getAttribute('dir'), 'rtl');
  assert.strictEqual(bar.getAttribute('dir'), 'ltr');
  win.rtApplyFooterI18n('en');
  assert.strictEqual(byKey.navChat.textContent, 'Chat');
  assert.strictEqual(byKey.navEmploy.textContent, 'Employ');
  assert.strictEqual(byKey.navContact.textContent, 'Contact');
})();

console.log('nav-lineage-1: six-link bar, five moved links in both footers, Lineage first in the Learn cluster');
