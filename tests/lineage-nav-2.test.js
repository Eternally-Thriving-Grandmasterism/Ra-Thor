/* LINEAGE-NAV-2 (Dec 27 2026, draft for Mate's review): the shared top bar adds
 * Lineage after Whitepaper and before Contact, linking /lineage.html (English label,
 * same pattern as Plans, Supporters and Whitepaper). The shared bar is one wrapping
 * pill row on desktop and mobile, so the same LINKS list serves both. On /lineage.html
 * the Lineage pill gets the active state (aria-current="page").
 * Top bar is Home, Comics, Plans, Supporters, Employ, Chat, Whitepaper, Lineage, Contact.
 */
'use strict';
var fs = require('fs');
var path = require('path');
var assert = require('assert');
var vm = require('vm');
var root = path.join(__dirname, '..');
function read(rel) { return fs.readFileSync(path.join(root, rel), 'utf8'); }

var ORDER = ['Home', 'Comics', 'Plans', 'Supporters', 'Employ', 'Chat', 'Whitepaper', 'Lineage', 'Contact'];
var nav = read('js/family-nav-2026-08-22.js');
var links = nav.slice(nav.indexOf('var LINKS = ['), nav.indexOf('];', nav.indexOf('var LINKS = [')) + 2);
var entries = links.match(/\{ href: '[^']+', label: '[^']+' \}/g) || [];
var labels = entries.map(function (e) { return /label: '([^']+)'/.exec(e)[1]; });
assert.deepStrictEqual(labels, ORDER, 'top nav order is ' + ORDER.join(', '));
assert(links.indexOf("{ href: '/lineage.html', label: 'Lineage' }") !== -1, 'Lineage links to /lineage.html');
var navKey = nav.slice(nav.indexOf('var NAV_KEY = {'), nav.indexOf('};', nav.indexOf('var NAV_KEY = {')));
assert(navKey.indexOf('/lineage.html') === -1, 'Lineage follows the Plans pattern: no new i18n nav key');
assert(fs.existsSync(path.join(root, 'lineage.html')), 'lineage.html exists');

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

['/lineage.html', '/contact.html', '/plans.html', '/supporters.html', '/index.html', '/'].forEach(function (p) {
  var anchors = mount(p);
  assert.deepStrictEqual(anchors.map(function (a) { return a.textContent; }), ORDER, 'mounted top bar order on ' + p);
  var lin = byLabel(anchors, 'Lineage');
  var paper = byLabel(anchors, 'Whitepaper');
  var contact = byLabel(anchors, 'Contact');
  assert.strictEqual(lin.href, '/lineage.html', 'Lineage pill href on ' + p);
  assert.strictEqual(anchors.indexOf(lin), anchors.indexOf(paper) + 1, 'Lineage sits right after Whitepaper on ' + p);
  assert.strictEqual(anchors.indexOf(contact), anchors.indexOf(lin) + 1, 'Contact sits right after Lineage on ' + p);
  // Same default pill style as the other links (NAV-UNIFORM-1).
  if (p !== '/lineage.html') {
    assert.strictEqual(lin.style.cssText, paper.style.cssText, 'Lineage shares the default Whitepaper pill style on ' + p);
    assert.strictEqual(lin.getAttribute('aria-current'), null, 'Lineage is not active on ' + p);
  } else {
    assert.strictEqual(lin.getAttribute('aria-current'), 'page', 'Lineage is active on /lineage.html');
    assert.strictEqual(paper.getAttribute('aria-current'), null, 'Whitepaper is not active on /lineage.html');
    assert.strictEqual(contact.getAttribute('aria-current'), null, 'Contact is not active on /lineage.html');
  }
});

console.log('lineage-nav-2: Lineage sits after Whitepaper and before Contact in the shared top bar, links /lineage.html, and is active only on /lineage.html');
