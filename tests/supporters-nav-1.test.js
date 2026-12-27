/* SUPPORTERS-NAV-1 (Dec 25 2026, draft for Mate's review): the shared top bar adds
 * Supporters right beside Plans, linking /supporters.html (English label, same pattern
 * as Plans and Whitepaper: no new i18n nav key). The shared bar is one wrapping pill row
 * on desktop and mobile, so the same LINKS list serves both. On /supporters.html the
 * Supporters pill gets the active state (aria-current="page"); Plans stays inactive there.
 * Top bar is Home, Comics, Plans, Supporters, Employ, Chat, Whitepaper, Contact.
 */
'use strict';
var fs = require('fs');
var path = require('path');
var assert = require('assert');
var vm = require('vm');
var root = path.join(__dirname, '..');
function read(rel) { return fs.readFileSync(path.join(root, rel), 'utf8'); }

var nav = read('js/family-nav-2026-08-22.js');
var links = nav.slice(nav.indexOf('var LINKS = ['), nav.indexOf('];', nav.indexOf('var LINKS = [')) + 2);
var entries = links.match(/\{ href: '[^']+', label: '[^']+' \}/g) || [];
var labels = entries.map(function (e) { return /label: '([^']+)'/.exec(e)[1]; });
assert.deepStrictEqual(labels, ['Home', 'Comics', 'Plans', 'Supporters', 'Employ', 'Chat', 'Whitepaper', 'Lineage', 'Contact'],
  'top nav order is Home, Comics, Plans, Supporters, Employ, Chat, Whitepaper, Contact');
assert(links.indexOf("{ href: '/supporters.html', label: 'Supporters' }") !== -1, 'Supporters links to /supporters.html');
var navKey = nav.slice(nav.indexOf('var NAV_KEY = {'), nav.indexOf('};', nav.indexOf('var NAV_KEY = {')));
assert(navKey.indexOf('/supporters.html') === -1, 'Supporters follows the Plans pattern: no new i18n nav key');
assert(fs.existsSync(path.join(root, 'supporters.html')), 'supporters.html exists');

function makeEl(tag) {
  return {
    tagName: tag, id: '', href: '', textContent: '', innerHTML: '', className: '', style: {}, children: [], _attrs: {},
    classList: { add: function () {}, remove: function () {}, contains: function () { return false; }, toggle: function () {} },
    setAttribute: function (k, v) { this._attrs[k] = String(v); if (k === 'id') this.id = String(v); },
    getAttribute: function (k) { if (k in this._attrs) return this._attrs[k]; if (k === 'href') return this.href || null; return null; },
    removeAttribute: function (k) { delete this._attrs[k]; },
    appendChild: function (c) { this.children.push(c); return c; },
    insertBefore: function (c) { this.children.unshift(c); return c; },
    querySelector: function () { return null; },
    querySelectorAll: function () { return []; },
    addEventListener: function () {}
  };
}

function mount(pathname) {
  var ids = {};
  var body = makeEl('body');
  function remember(n) { if (n && n.id) ids[n.id] = n; return n; }
  var a1 = body.appendChild; body.appendChild = function (c) { a1.call(this, c); return remember(c); };
  var a2 = body.insertBefore; body.insertBefore = function (c) { a2.call(this, c); return remember(c); };
  var head = makeEl('head'); head.appendChild = function (c) { return c; };
  var win = {
    document: {
      documentElement: makeEl('html'), head: head, body: body, readyState: 'complete',
      getElementById: function (id) { return ids[id] || null; },
      querySelector: function () { return null; },
      querySelectorAll: function () { return []; },
      createElement: function (t) { return makeEl(t); },
      addEventListener: function () {}
    },
    localStorage: { getItem: function () { return null; }, setItem: function () {}, removeItem: function () {} },
    navigator: { standalone: false },
    matchMedia: function () { return { matches: false }; },
    dispatchEvent: function () {},
    location: { pathname: pathname },
    addEventListener: function () {}
  };
  win.window = win;
  vm.runInNewContext(nav, win);
  var bar = ids['rt-family-nav'];
  assert(bar, 'family nav mounted on ' + pathname);
  return bar.children.filter(function (c) { return c.tagName === 'a'; });
}

function byLabel(anchors, label) {
  var hit = anchors.filter(function (a) { return a.textContent === label; });
  assert.strictEqual(hit.length, 1, 'exactly one ' + label + ' pill');
  return hit[0];
}

['/supporters.html', '/plans.html', '/index.html', '/'].forEach(function (p) {
  var anchors = mount(p);
  assert.deepStrictEqual(anchors.map(function (a) { return a.textContent; }),
    ['Home', 'Comics', 'Plans', 'Supporters', 'Employ', 'Chat', 'Whitepaper', 'Lineage', 'Contact'],
    'mounted top bar order on ' + p);
  var sup = byLabel(anchors, 'Supporters');
  var plans = byLabel(anchors, 'Plans');
  assert.strictEqual(sup.href, '/supporters.html', 'Supporters pill href on ' + p);
  assert.strictEqual(anchors.indexOf(sup), anchors.indexOf(plans) + 1, 'Supporters sits right beside Plans on ' + p);
  // Same default pill style as Plans (NAV-UNIFORM-1).
  if (p !== '/supporters.html' && p !== '/plans.html') {
    assert.strictEqual(sup.style.cssText, plans.style.cssText, 'Supporters shares the default Plans pill style on ' + p);
  }
  if (p === '/supporters.html') {
    assert.strictEqual(sup.getAttribute('aria-current'), 'page', 'Supporters is active on /supporters.html');
    assert.strictEqual(plans.getAttribute('aria-current'), null, 'Plans is not active on /supporters.html');
  } else {
    assert.strictEqual(sup.getAttribute('aria-current'), null, 'Supporters is not active on ' + p);
  }
  if (p === '/plans.html') {
    assert.strictEqual(plans.getAttribute('aria-current'), 'page', 'Plans stays active on /plans.html');
  }
});

console.log('supporters-nav-1: Supporters sits right beside Plans in the shared top bar, links /supporters.html, and is active only on /supporters.html');
