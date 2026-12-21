/* ============================================================================
 *  LIVING_THUNDER_LINKS  —  AMAZON BUY-LINK SWITCH  (edit ONLY this block)
 * ============================================================================
 *  Used by:  rathor.ai/comics.html  and  acitygames.com/comics.html
 *  Files:    rathor.ai      -> /js/living-thunder-links.js
 *            acitygames.com -> /js/living-thunder-links.js
 *            (keep both copies identical)
 *
 *  HOW TO GO LIVE (about 10 seconds):
 *    1. Copy the live Amazon product URL for each edition, e.g.
 *         https://www.amazon.ca/dp/XXXXXXXXXX
 *    2. Replace the matching  '#coming-soon'  below with that URL, in quotes.
 *    3. Commit. The button switches by itself from the Coming Soon notice to
 *       "Buy on Amazon.ca" (or "Buy on Amazon.com").
 *
 *  WHILE A VALUE IS '#coming-soon' (or empty):
 *    the button stays a real, clickable placeholder link. Clicking it shows:
 *    "Coming soon on Amazon.ca & Amazon.com — currently in final Amazon KDP review"
 *
 *  RULES: never paste a guessed or placeholder ASIN. Only https://www.amazon.ca/
 *  and https://www.amazon.com/ URLs are accepted; anything else stays Coming Soon.
 * ========================================================================== */
window.LIVING_THUNDER_LINKS = {
  season1KindleCa:    '#coming-soon',
  season1PaperbackCa: '#coming-soon',
  season1KindleUs:    '#coming-soon',
  season1PaperbackUs: '#coming-soon',
  seriesUrl:          '#coming-soon'
};
/* ======================= END OF AMAZON BUY-LINK SWITCH ======================= */

(function () {
  var L = window.LIVING_THUNDER_LINKS || {};
  var SOON_TEXT = 'Coming soon on Amazon.ca & Amazon.com — currently in final Amazon KDP review';
  function ok(u, host) {
    return typeof u === 'string' && u.indexOf('https://' + host + '/') === 0 && u.length > ('https://' + host + '/').length;
  }
  function setLink(a, href, text, live) {
    a.textContent = text;
    a.setAttribute('href', href);
    if (live) {
      a.setAttribute('target', '_blank');
      a.setAttribute('rel', 'noopener');
      a.removeAttribute('data-lt-soon');
      a.classList.remove('lt-btn-soon', 'sf-btn-soon');
      a.classList.add('lt-btn-live');
    } else {
      a.removeAttribute('target');
      a.removeAttribute('rel');
      a.setAttribute('data-lt-soon', '1');
    }
  }
  function wire(card) {
    var ca = L[card.getAttribute('data-lt-ca')];
    var us = L[card.getAttribute('data-lt-us')];
    var primary = card.querySelector('[data-lt-primary]');
    var usLink = card.querySelector('[data-lt-us-link]');
    var caOk = ok(ca, 'www.amazon.ca');
    var usOk = ok(us, 'www.amazon.com');
    if (!primary) return;
    if (caOk) setLink(primary, ca, 'Buy on Amazon.ca', true);
    else if (usOk) setLink(primary, us, 'Buy on Amazon.com', true);
    else setLink(primary, '#coming-soon', 'Coming Soon on Amazon', false);
    if (usLink) {
      if (caOk && usOk) {
        setLink(usLink, us, 'Buy on Amazon.com (US$)', true);
        usLink.hidden = false;
      } else {
        usLink.hidden = true;
      }
    }
  }
  var timer = null;
  var TOAST_CSS = 'position:fixed;left:50%;bottom:1.2rem;transform:translateX(-50%);z-index:9999;box-sizing:border-box;width:max-content;max-width:min(92vw,34rem);padding:0.9rem 2.8rem 0.9rem 1.1rem;border-radius:0.8rem;border:2px solid #f0d36a;background:#1d1748;color:#f2edff;font:600 0.98rem/1.45 Inter,system-ui,sans-serif;box-shadow:0 10px 30px rgba(0,0,0,0.55);text-align:center;';
  var CLOSE_CSS = 'position:absolute;top:50%;right:0.35rem;transform:translateY(-50%);display:inline-flex;align-items:center;justify-content:center;width:2rem;height:2rem;min-width:2rem;min-height:2rem;margin:0;padding:0;background:none;border:0;border-radius:999px;box-shadow:none;color:#f0d36a;-webkit-text-fill-color:#f0d36a;font:700 1.5rem/1 Inter,system-ui,sans-serif;cursor:pointer;';
  function hideSoon() {
    if (timer) { clearTimeout(timer); timer = null; }
    var n = document.getElementById('coming-soon');
    if (n) n.style.display = 'none';
  }
  function notice() {
    var n = document.getElementById('coming-soon');
    if (!n) {
      n = document.createElement('div');
      n.id = 'coming-soon';
      n.setAttribute('role', 'status');
      n.setAttribute('aria-live', 'polite');
      var msg = document.createElement('span');
      msg.className = 'lt-coming-soon-text';
      n.appendChild(msg);
    }
    if (!n.parentNode) document.body.appendChild(n);
    /* COMING-SOON-CLOSE-1 (Dec 21 2026): both comics pages pre-render #coming-soon, so the
       toast layout and the close button are applied to the existing box as well. */
    var shown = n.style.display;
    n.style.cssText = TOAST_CSS;
    n.style.display = shown || 'none';
    var close = n.querySelector('button.lt-coming-soon-close');
    if (!close) {
      close = document.createElement('button');
      close.type = 'button';
      close.className = 'lt-coming-soon-close';
      close.setAttribute('aria-label', 'Close');
      close.textContent = '\u00d7';
      close.addEventListener('click', function (ev) {
        ev.preventDefault();
        ev.stopPropagation();
        hideSoon();
      });
      n.appendChild(close);
    }
    close.style.cssText = CLOSE_CSS;
    return n;
  }
  function showSoon() {
    var n = notice();
    var msg = n.querySelector('.lt-coming-soon-text');
    if (msg) msg.textContent = SOON_TEXT;
    n.style.display = 'block';
    if (timer) clearTimeout(timer);
    timer = setTimeout(function () { timer = null; hideSoon(); }, 8000);
  }
  function boot() {
    var cards = document.querySelectorAll('[data-lt-ca]');
    for (var i = 0; i < cards.length; i++) wire(cards[i]);
    var series = document.querySelectorAll('[data-lt-series]');
    for (var j = 0; j < series.length; j++) {
      if (ok(L.seriesUrl, 'www.amazon.ca') || ok(L.seriesUrl, 'www.amazon.com')) {
        setLink(series[j], L.seriesUrl, 'View the series on Amazon', true);
        series[j].hidden = false;
      } else {
        series[j].hidden = true;
      }
    }
    document.addEventListener('click', function (ev) {
      var a = ev.target && ev.target.closest ? ev.target.closest('a[data-lt-soon]') : null;
      if (!a) return;
      ev.preventDefault();
      showSoon();
    });
    if (location.hash === '#coming-soon') showSoon();
    /* Same-page jump to #coming-soon (no reload) shows the notice again. */
    window.addEventListener('hashchange', function () {
      if (location.hash === '#coming-soon') showSoon();
    });
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();
})();
