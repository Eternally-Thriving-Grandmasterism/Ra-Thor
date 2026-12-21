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
  function notice() {
    var n = document.getElementById('coming-soon');
    if (!n) {
      n = document.getElementById('coming-soon') || document.createElement('div');
      n.id = 'coming-soon';
      n.setAttribute('role', 'status');
      n.setAttribute('aria-live', 'polite');
      n.style.cssText = 'position:fixed;left:50%;bottom:1.2rem;transform:translateX(-50%);z-index:9999;max-width:min(92vw,34rem);padding:0.9rem 2.6rem 0.9rem 1.1rem;border-radius:0.8rem;border:2px solid #f0d36a;background:#1d1748;color:#f2edff;font:600 0.98rem/1.45 Inter,system-ui,sans-serif;box-shadow:0 10px 30px rgba(0,0,0,0.55);text-align:center;';
      var close = document.createElement('button');
      close.type = 'button';
      close.setAttribute('aria-label', 'Close notice');
      close.textContent = '\u00d7';
      close.style.cssText = 'position:absolute;top:0.25rem;right:0.5rem;background:none;border:0;color:#f0d36a;font-size:1.4rem;line-height:1;cursor:pointer;';
      close.addEventListener('click', function () { n.style.display = 'none'; });
      var msg = document.createElement('span');
      msg.className = 'lt-coming-soon-text';
      n.appendChild(msg);
      n.appendChild(close);
      if (!n.parentNode) document.body.appendChild(n);
    }
    return n;
  }
  var timer = null;
  function showSoon() {
    var n = notice();
    n.querySelector('.lt-coming-soon-text').textContent = SOON_TEXT;
    n.style.display = 'block';
    if (timer) clearTimeout(timer);
    timer = setTimeout(function () { n.style.display = 'none'; }, 8000);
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
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();
})();
