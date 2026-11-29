/* js/checkout-proxy-1.js
 * CHECKOUT-PROXY-1: under Google's translate.goog proxy, Buy buttons
 * open the exact, unmodified Payment Link in a new tab (or the top window).
 * On rathor.ai the href is left alone — this file does not intercept.
 * Workspace 14.15.6 · info@Rathor.ai
 */
(function () {
  'use strict';
  if (window.__rtCheckoutProxy) return;
  window.__rtCheckoutProxy = true;

  /* Same hostname check as js/google-translate-optin.js underProxy(). */
  function underProxy() {
    try { return /\.translate\.goog$/i.test(location.hostname || ''); } catch (e) { return false; }
  }

  var PAY_HOST = ['buy', 'stripe', 'com'].join('.');
  var ALLOWED = [
    'https://buy.stripe.com/bJe28qbty6QM7cR3rH8N200',
    'https://buy.stripe.com/cNifZg1SY8YUbt73rH8N201',
    'https://buy.stripe.com/dRm6oG1SYfni68N1jz8N202',
    'https://buy.stripe.com/14AbJ0apu2Aw7cR1jz8N203',
    'https://buy.stripe.com/4gMdR80OU5MI54Jfap8N204'
  ];
  var ALLOWED_SET = {};
  for (var i = 0; i < ALLOWED.length; i++) ALLOWED_SET[ALLOWED[i]] = 1;

  function allowedOf(raw) {
    if (!raw) return '';
    var s = String(raw);
    if (ALLOWED_SET[s]) return s;
    var j;
    for (j = 0; j < ALLOWED.length; j++) {
      if (s.indexOf(ALLOWED[j]) !== -1) return ALLOWED[j];
      try {
        if (s.indexOf(encodeURIComponent(ALLOWED[j])) !== -1) return ALLOWED[j];
      } catch (e1) {}
    }
    var u;
    try { u = new URL(s, (location && location.href) || undefined); } catch (e2) { return pathMatch(s); }
    if (u.hostname === PAY_HOST) {
      var direct = 'https://' + PAY_HOST + u.pathname;
      if (ALLOWED_SET[direct]) return direct;
    }
    var dest = u.searchParams && (u.searchParams.get('u') || u.searchParams.get('url'));
    if (dest && ALLOWED_SET[dest]) return dest;
    if (dest) {
      try { dest = decodeURIComponent(dest); } catch (e3) {}
      if (ALLOWED_SET[dest]) return dest;
    }
    if (/\.translate\.goog$/i.test(u.hostname)) {
      var path = u.pathname || '';
      var recon = 'https://' + PAY_HOST + path;
      if (ALLOWED_SET[recon]) return recon;
    }
    return pathMatch(s);
  }

  function pathMatch(s) {
    if (!s) return '';
    var k, path;
    for (k = 0; k < ALLOWED.length; k++) {
      path = ALLOWED[k].slice(('https://' + PAY_HOST).length);
      if (path && s.indexOf(path) !== -1 &&
          (/translate\.goog/i.test(s) || /translate\.google\.com/i.test(s))) {
        return ALLOWED[k];
      }
    }
    return '';
  }

  function originalCheckoutUrl(a) {
    if (!a || !a.getAttribute) return '';
    return allowedOf(a.getAttribute('data-checkout-href')) ||
      allowedOf(a.getAttribute('href')) ||
      allowedOf(a.href) ||
      '';
  }

  function go(url, a) {
    var target = (a && a.getAttribute && a.getAttribute('target')) || '';
    if (target === '_blank') {
      var w = window.open('', '_blank');
      if (w) {
        try { w.opener = null; } catch (e) {}
        w.location.href = url;
      } else {
        window.top.location.href = url;
      }
    } else {
      window.top.location.href = url;
    }
  }

  document.addEventListener('click', function (e) {
    if (!underProxy()) return;
    var t = e.target;
    var a = t && t.closest ? t.closest('a') : null;
    if (!a) return;
    var url = originalCheckoutUrl(a);
    if (!url) return;
    e.preventDefault();
    if (e.stopPropagation) e.stopPropagation();
    go(url, a);
  }, true);

  window.__rtCheckoutProxyOriginal = originalCheckoutUrl;
  window.__rtCheckoutProxyUnder = underProxy;
})();
