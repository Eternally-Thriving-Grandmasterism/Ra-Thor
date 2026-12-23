/* CHECKOUT-PROXY-1: the five Buy buttons keep their pinned hrefs, carry
 * data-checkout-href identical to href, and js/checkout-proxy-1.js intercepts
 * clicks only under the Google Translate proxy, opening the unmodified
 * Payment Link. On rathor.ai the handler does not intercept.
 */
'use strict';
var fs = require('fs');
var path = require('path');
var vm = require('vm');
var assert = require('assert');
var root = path.join(__dirname, '..');
function read(rel) { return fs.readFileSync(path.join(root, rel), 'utf8'); }

var GOLIVE = {
  'licence.html': {
    PAYLINK_100: 'https://buy.stripe.com/bJe28qbty6QM7cR3rH8N200',
    PAYLINK_400: 'https://buy.stripe.com/cNifZg1SY8YUbt73rH8N201'
  },
  'plans.html': {
    PAYLINK_100: 'https://buy.stripe.com/bJe28qbty6QM7cR3rH8N200',
    PAYLINK_400: 'https://buy.stripe.com/cNifZg1SY8YUbt73rH8N201'
  },
  'supporters.html': {
    PAYLINK_SP_1M: 'https://buy.stripe.com/dRm6oG1SYfni68N1jz8N202',
    PAYLINK_SP_3M: 'https://buy.stripe.com/14AbJ0apu2Aw7cR1jz8N203',
    PAYLINK_SP_12M: 'https://buy.stripe.com/4gMdR80OU5MI54Jfap8N204'
  }
};
var ALL_URLS = [];
Object.keys(GOLIVE).forEach(function (f) {
  Object.keys(GOLIVE[f]).forEach(function (id) {
    if (ALL_URLS.indexOf(GOLIVE[f][id]) === -1) ALL_URLS.push(GOLIVE[f][id]);
  });
});
assert.strictEqual(ALL_URLS.length, 5, 'five pinned Payment Links');

Object.keys(GOLIVE).forEach(function (f) {
  var html = read(f);
  assert(html.indexOf('src="/js/checkout-proxy-1.js"') !== -1, f + ' must load checkout-proxy-1.js');
  Object.keys(GOLIVE[f]).forEach(function (id) {
    var url = GOLIVE[f][id];
    var re = new RegExp(
      '<a class="rt-btn-ghost" href="' + url.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') +
      '" rel="noopener" target="_blank" data-golive-link="' + id +
      '" data-checkout-href="' + url.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '"'
    );
    assert(re.test(html), f + ' ' + id + ': data-checkout-href must match href');
    assert((html.split('data-checkout-href="' + url + '"').length - 1) === 1, f + ' ' + id + ' appears once');
  });
});

var src = read('js/checkout-proxy-1.js');
var optin = read('js/google-translate-optin.js');
var underLine = 'return /\\.translate\\.goog$/i.test(location.hostname || \'\');';
assert(src.indexOf(underLine) !== -1, 'checkout-proxy uses the same underProxy hostname check as google-translate-optin.js');
assert(optin.indexOf(underLine) !== -1, 'google-translate-optin.js still has underProxy()');
assert(src.indexOf("addEventListener('click'") !== -1 && src.indexOf(', true)') !== -1, 'capture-phase click handler');
assert(src.indexOf("var w = window.open('', '_blank');") !== -1, 'target=_blank opens a blank tab then assigns location');
assert(src.indexOf('w.opener = null') !== -1, 'clears opener on the new tab');
assert(src.indexOf('window.top.location.href = url') !== -1, 'falls back to the top window');
assert(src.indexOf("window.open(url, '_blank', 'noopener')") === -1, 'does not call window.open with noopener features');
ALL_URLS.forEach(function (u) {
  assert(src.indexOf(u) !== -1, 'handler allowlist includes ' + u);
});

function loadHandler(hostname, opts) {
  opts = opts || {};
  var opened = [];
  var topHref = { value: 'https://' + hostname + '/licence.html', sets: 0 };
  var tabHref = { value: '', sets: 0, opener: 'set' };
  var listeners = [];
  var sandbox = {
    window: null,
    document: {
      addEventListener: function (type, fn, cap) { listeners.push({ type: type, fn: fn, cap: cap }); }
    },
    location: { hostname: hostname, href: 'https://' + hostname + '/licence.html' },
    URL: URL,
    encodeURIComponent: encodeURIComponent,
    decodeURIComponent: decodeURIComponent
  };
  var topLoc = {};
  Object.defineProperty(topLoc, 'href', {
    get: function () { return topHref.value; },
    set: function (v) { topHref.value = v; topHref.set = true; topHref.sets++; },
    configurable: true
  });
  sandbox.window = sandbox;
  sandbox.window.top = { location: topLoc };
  sandbox.window.location = sandbox.location;
  sandbox.window.open = function (url, name, feat) {
    opened.push({ url: url, name: name, feat: feat });
    var features = String(feat == null ? '' : feat);
    if (opts.blockOpen || /noopener/i.test(features)) return null;
    var stub = { opener: 'set' };
    var loc = {};
    Object.defineProperty(loc, 'href', {
      get: function () { return tabHref.value; },
      set: function (v) { tabHref.value = v; tabHref.set = true; tabHref.sets++; },
      configurable: true
    });
    stub.location = loc;
    Object.defineProperty(stub, 'opener', {
      get: function () { return tabHref.opener; },
      set: function (v) { tabHref.opener = v; },
      configurable: true
    });
    return stub;
  };
  vm.createContext(sandbox);
  vm.runInContext(src, sandbox, { filename: 'checkout-proxy-1.js' });
  return { sandbox: sandbox, listeners: listeners, opened: opened, topHref: topHref, tabHref: tabHref };
}

function click(h, href, dataHref, absHref, target) {
  if (target === undefined) target = '_blank';
  var a = {
    getAttribute: function (n) {
      if (n === 'href') return href;
      if (n === 'data-checkout-href') return dataHref == null ? '' : dataHref;
      if (n === 'target') return target;
      return null;
    },
    href: absHref || href,
    closest: function (sel) { return sel === 'a' ? a : null; }
  };
  var ev = {
    target: a,
    preventDefault: function () { ev.prevented = true; },
    stopPropagation: function () { ev.stopped = true; }
  };
  h.listeners.forEach(function (l) {
    if (l.type === 'click' && l.cap === true) l.fn(ev);
  });
  return ev;
}

function navCount(h) {
  return (h.topHref.sets || 0) + (h.tabHref.sets || 0);
}

var PIN = ALL_URLS[0];
var rewrittenHref = 'https://translate.google.com/website?sl=en&tl=ar&u=' + encodeURIComponent(PIN);

var direct = loadHandler('rathor.ai');
var evDirect = click(direct, PIN, PIN, PIN);
assert(!evDirect.prevented, 'rathor.ai: click is not intercepted');
assert.strictEqual(direct.opened.length, 0, 'rathor.ai: window.open is not used');
assert(!direct.topHref.set && !direct.tabHref.set, 'rathor.ai: no navigation');
assert.strictEqual(navCount(direct), 0, 'rathor.ai: exactly zero navigations');

var proxy = loadHandler('rathor-ai.translate.goog');
assert(proxy.sandbox.window.__rtCheckoutProxyUnder(), 'underProxy is true on translate.goog');
assert(proxy.listeners.length === 1 && proxy.listeners[0].cap === true, 'one capture listener');

var evAttr = click(proxy, rewrittenHref, PIN, rewrittenHref);
assert(evAttr.prevented && evAttr.stopped, 'tab opened: rewritten href is intercepted when data-checkout-href is intact');
assert.strictEqual(proxy.opened.length, 1, 'tab opened: one window.open');
assert.strictEqual(proxy.opened[0].url, '', 'tab opened: opens a blank tab first');
assert.strictEqual(proxy.opened[0].name, '_blank', 'tab opened: new tab');
assert.strictEqual(proxy.tabHref.value, PIN, 'tab opened: assigns the unmodified Payment Link');
assert.strictEqual(proxy.tabHref.opener, null, 'tab opened: opener cleared');
assert(!proxy.topHref.set, 'tab opened: top.location is not set');
assert.strictEqual(navCount(proxy), 1, 'tab opened: exactly one navigation');

var blocked = loadHandler('rathor-ai.translate.goog', { blockOpen: true });
var evBlocked = click(blocked, rewrittenHref, PIN, rewrittenHref);
assert(evBlocked.prevented && evBlocked.stopped, 'tab blocked: click is intercepted');
assert.strictEqual(blocked.opened.length, 1, 'tab blocked: one window.open attempt');
assert(!blocked.tabHref.set, 'tab blocked: no tab navigation');
assert.strictEqual(blocked.topHref.value, PIN, 'tab blocked: top.location gets the unmodified Payment Link');
assert.strictEqual(blocked.topHref.sets, 1, 'tab blocked: top.location set once');
assert.strictEqual(navCount(blocked), 1, 'tab blocked: exactly one navigation');

var recover = loadHandler('rathor-ai.translate.goog');
var rewritten = 'https://translate.google.com/website?sl=en&tl=ar&hl=en-US&u=' + encodeURIComponent(PIN);
var evRewritten = click(recover, rewritten, rewritten, rewritten);
assert(evRewritten.prevented, 'proxy: intercepts even if data-checkout-href is also rewritten');
assert.strictEqual(recover.tabHref.value, PIN, 'proxy: recovers the unmodified URL from the Google website wrapper');
assert.strictEqual(navCount(recover), 1, 'rewritten wrapper: exactly one navigation');

var goog = loadHandler('rathor-ai.translate.goog');
var googHost = 'https://buy-stripe-com.translate.goog/bJe28qbty6QM7cR3rH8N200?_x_tr_sl=en&_x_tr_tl=ar&_x_tr_hl=en-US';
var evGoog = click(goog, googHost, googHost, googHost);
assert(evGoog.prevented, 'proxy: intercepts buy-stripe-com.translate.goog');
assert.strictEqual(goog.tabHref.value, PIN, 'proxy: reconstructs the Payment Link from the translate.goog host');
assert.strictEqual(navCount(goog), 1, 'translate.goog host: exactly one navigation');

var other = loadHandler('rathor-ai.translate.goog');
var evOther = click(other, 'https://rathor.ai/privacy.html', '', 'https://rathor.ai/privacy.html');
assert(!evOther.prevented, 'proxy: non-checkout links are left alone');
assert.strictEqual(other.opened.length, 0, 'proxy: no open for a non-checkout link');
assert.strictEqual(navCount(other), 0, 'non-checkout: exactly zero navigations');

console.log('checkout-proxy-1: five hrefs match data-checkout-href, one navigation per click (tab opened, tab blocked, rathor.ai not intercepted)');
