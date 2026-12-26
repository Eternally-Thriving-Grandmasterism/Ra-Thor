/* DIR-SETTERS-1: site-lock must not flip html[dir] from the language code.
 *
 * Pages that load site-lock-2026-08-22.js without i18n-chrome.js (micro-moment,
 * sovereign-shard, web-forge) used to set html[dir]=rtl for ar/fa/he even when the
 * applied strings were English, so English text was laid out right-to-left.
 * html[dir] belongs to i18n-chrome.js. Node only; minimal DOM stub, no dependencies.
 */
var fs = require('fs');
var path = require('path');
var vm = require('vm');
var src = fs.readFileSync(path.join(__dirname, '..', 'js/site-lock-2026-08-22.js'), 'utf8');

function assert(cond, msg) { if (!cond) throw new Error(msg); }

function makeEl(tag, attrs, text) {
  var a = Object.assign({}, attrs || {});
  var el = {
    tagName: tag, id: a.id || '', textContent: text || '', innerHTML: text || '', className: '',
    style: {}, children: [], hidden: false,
    classList: { _s: {}, add: function (c) { this._s[c] = 1; }, remove: function (c) { delete this._s[c]; }, contains: function (c) { return !!this._s[c]; }, toggle: function () {} },
    getAttribute: function (n) { return Object.prototype.hasOwnProperty.call(a, n) ? a[n] : null; },
    setAttribute: function (n, v) { a[n] = String(v); if (n === 'id') el.id = String(v); },
    hasAttribute: function (n) { return Object.prototype.hasOwnProperty.call(a, n); },
    removeAttribute: function (n) { delete a[n]; },
    appendChild: function (c) { el.children.push(c); return c; },
    insertAdjacentHTML: function () {}, addEventListener: function () {},
    querySelector: function () { return null; }, querySelectorAll: function () { return []; },
    closest: function () { return null; }
  };
  return el;
}

function run(lang) {
  var html = makeEl('html', { lang: 'en', dir: 'ltr' });
  var h1 = makeEl('h1', { 'data-i18n': 'headline' }, 'x');
  var faqQ = makeEl('span', { id: 'faq-q1', 'data-i18n': 'faqQ1' }, 'x');
  var faq = makeEl('section', { id: 'faq' });
  faq.textContent = '';
  var byId = { faq: faq, 'faq-q1': faqQ };
  var i18nEls = [h1, faqQ];
  var document = {
    readyState: 'complete', documentElement: html, head: makeEl('head'), body: makeEl('body'),
    addEventListener: function () {},
    getElementById: function (id) { return byId[id] || null; },
    createElement: function (t) { return makeEl(t); },
    querySelector: function () { return null; },
    querySelectorAll: function (sel) { return sel.indexOf('data-i18n') !== -1 ? i18nEls : []; }
  };
  var store = { 'rathor-lang': lang };
  var window = {
    document: document,
    translations: { en: { headline: 'RATHOR.AI', faqQ1: 'What is this?' } },
    localStorage: { getItem: function (k) { return store[k] || null; }, setItem: function (k, v) { store[k] = v; }, removeItem: function (k) { delete store[k]; } },
    addEventListener: function () {}
  };
  window.window = window;
  var ctx = vm.createContext({ window: window, document: document, localStorage: window.localStorage, navigator: { language: lang }, setTimeout: function () {}, console: console });
  vm.runInContext(src, ctx, { filename: 'site-lock-2026-08-22.js' });
  assert(typeof window.applyLockI18n === 'function', 'site-lock must expose applyLockI18n');
  faq.textContent = 'What is this?';
  window.applyLockI18n(lang);
  faq.textContent = faqQ.textContent;
  return { htmlDir: html.getAttribute('dir'), htmlLang: html.getAttribute('lang'), faqDir: faq.getAttribute('dir'), headline: h1.textContent };
}

['ar', 'he', 'fa'].forEach(function (lang) {
  var r = run(lang);
  assert(r.headline === 'RATHOR.AI', lang + ': English fallback string should be applied');
  assert(r.htmlDir !== 'rtl', lang + ': html[dir] must not flip to rtl on English fallback text (got ' + r.htmlDir + ')');
  assert(r.faqDir !== 'rtl', lang + ': FAQ must not flip to rtl on English text (got ' + r.faqDir + ')');
});

var en = run('en');
assert(en.htmlDir === 'ltr', 'en: html[dir] stays ltr');

console.log('dir-setters-1: ok (site-lock leaves html[dir] to i18n-chrome for ar/he/fa English fallback)');
