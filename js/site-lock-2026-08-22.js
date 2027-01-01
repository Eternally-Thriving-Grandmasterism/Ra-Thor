/**
 * Ra-Thor site lock 2026-08-22
 * 2026-09-23: product-path cards stay on chrome pack keys. Do not restamp English.
 * 2026-12-15: DIR-SETTERS-1, html[dir] left to i18n-chrome.js (no lang-code flip).
 * Contact: info@Rathor.ai.
 */
(function () {
  'use strict';
  function ready(fn) {
    if (document.readyState !== 'loading') fn();
    else document.addEventListener('DOMContentLoaded', fn);
  }
  function lockKey(el) {
    var key = el.getAttribute('data-i18n') || el.getAttribute('data-lock-i18n');
    if (key) return key;
    var id = el.id || '';
    if (/^faq-q\d+$/.test(id)) return 'faqQ' + id.slice(5);
    if (/^faq-a\d+$/.test(id)) return 'faqA' + id.slice(5);
    return null;
  }
  function applyLockI18n(lang) {
    try { lang = lang || localStorage.getItem('rathor-lang') || 'en'; } catch (e) { lang = 'en'; }
    if (typeof window.rtApplyChromeI18n === 'function') {
      window.rtApplyChromeI18n(lang);
      stampPathCards();
      return;
    }
    var packs = window.translations || {};
    var t = packs[lang] || packs.en;
    var en = packs.en || {};
    if (!t && !en) return;
    document.querySelectorAll('[data-i18n], [data-lock-i18n]').forEach(function (el) {
      var key = lockKey(el);
      if (!key) return;
      var val = (t && t[key] !== undefined) ? t[key] : en[key];
      if (val === undefined) return;
      if (el.hasAttribute('data-i18n-html') || key.indexOf('faqA') === 0 || key.indexOf('footer') === 0) el.innerHTML = val;
      else el.textContent = val;
    });
    var kicker = document.querySelector('.kicker');
    if (kicker && (t.kicker || en.kicker)) kicker.textContent = t.kicker || en.kicker;
    var honesty = document.getElementById('rt-honesty');
    if (honesty) honesty.hidden = !!(t && t.kicker && lang && lang !== 'en');
    var rtlLang = (lang === 'ar' || lang === 'fa' || lang === 'he');
    document.documentElement.setAttribute('lang', lang || 'en');
    /* DIR-SETTERS-1: html[dir] is left to i18n-chrome.js, which flips it only when most
       applied strings are actually RTL. Do not set it here from the language code alone. */
    var faqSection = document.getElementById('faq');
    if (faqSection) {
      var rtl = rtlLang && /[\u0590-\u08FF\uFB1D-\uFDFF\uFE70-\uFEFF]/.test(faqSection.textContent || '');
      if (rtl) { faqSection.classList.add('rtl'); faqSection.setAttribute('dir', 'rtl'); }
      else { faqSection.classList.remove('rtl'); faqSection.setAttribute('dir', 'ltr'); }
    }
    stampPathCards();
  }
  function expandLangButtons() {
    var sel = document.getElementById('lang-selector');
    if (!sel || sel.getAttribute('data-expanded') === '1') return;
    [['it','Italiano'],['ko','한국어'],['uk','Українська'],['pl','Polski'],['tr','Türkçe'],['vi','Tiếng Việt'],['id','Bahasa Indonesia'],['sv','Svenska'],['th','ไทย'],['el','Ελληνικά'],['fa','فارسی'],['he','עברית']].forEach(function (pair) {
      if (sel.querySelector('[data-lang="' + pair[0] + '"]')) return;
      var b = document.createElement('button');
      b.setAttribute('data-lang', pair[0]);
      b.className = 'lang-tab px-5 sm:px-6 py-3 rounded-3xl border border-amber-300 text-amber-300 text-sm sm:text-base';
      b.textContent = pair[1];
      sel.appendChild(b);
    });
    sel.setAttribute('data-expanded', '1');
  }
  function loadPackB(lang) {
    return new Promise(function (resolve) {
      if (!lang) { resolve(); return; }
      var s = document.createElement('script');
      s.src = '/i18n/' + lang + '.js?v=20260924a';
      s.onload = function () { resolve(); };
      s.onerror = function () { resolve(); };
      document.head.appendChild(s);
    });
  }
  function bindLangSelector() {
    var sel = document.getElementById('lang-selector');
    if (!sel || sel.getAttribute('data-rt-bound') === '1') return;
    sel.setAttribute('data-rt-bound', '1');
    sel.addEventListener('click', function (e) {
      var btn = e.target.closest('[data-lang]');
      if (!btn) return;
      var lang = btn.getAttribute('data-lang');
      if (typeof window.switchLanguage === 'function') {
        window.switchLanguage(lang);
      } else if (typeof window.switchContactLang === 'function') {
        window.switchContactLang(lang);
      }
      try { localStorage.setItem('rathor-lang', lang); } catch (err) {}
    });
  }
  function hookLanguageSwitch() {
    if (window.__rathorLockHooked) return;
    window.__rathorLockHooked = true;
    var orig = window.switchLanguage;
    window.switchLanguage = async function (lang) {
      await loadPackB(lang);
      if (typeof orig === 'function') await orig(lang);
      applyLockI18n(lang);
    };
    window.applyLockI18n = applyLockI18n;
  }
  function bootScript(needle, src, immediately) {
    if (document.querySelector('script[src*="' + needle + '"]')) return;
    var s = document.createElement('script');
    s.src = src;
    if (!immediately) s.defer = true;
    (document.head || document.documentElement).appendChild(s);
  }
  function wireSessionCards() {
    var map = {'grok-title':'grokTitle','grok-subtitle':'grokSubtitle','grok-cta':'grokCta','x-title':'xCardTitle','x-subtitle':'xSubtitle','x-cta':'xCta','vibe-title':'vibeTitle','vibe-subtitle':'vibeSubtitle','vibe-cta':'vibeCta'};
    Object.keys(map).forEach(function (id) {
      var el = document.getElementById(id);
      if (el) el.setAttribute('data-i18n', map[id]);
    });
  }
  function stampPair(sel, titleKey, bodyKey) {
    var a = document.querySelector(sel);
    if (!a) return;
    var ps = a.querySelectorAll('p');
    if (ps[0] && !ps[0].getAttribute('data-i18n')) ps[0].setAttribute('data-i18n', titleKey);
    if (ps[1] && !ps[1].getAttribute('data-i18n')) ps[1].setAttribute('data-i18n', bodyKey);
  }
  function stampPathCards() {
    var root = document.getElementById('product-paths');
    if (!root) return;
    stampPair('#product-paths a[href*="Powrush-MMO"]', 'pathPlayTitle', 'pathPlayBody');
    stampPair('#product-paths a[href^="mailto:info@Rathor.ai"]', 'pathLicenseTitle', 'pathLicenseBody');
    stampPair('#product-paths a[href$="/Rathorai"]', 'pathInspectTitle', 'pathInspectBody');
    stampPair('#product-paths a[href="/chat.html"]', 'pathOfflineTitle', 'pathOfflineBody');
    var wrap = document.getElementById('wrap-ew2');
    if (wrap) {
      wrap.setAttribute('target', '_blank');
      wrap.setAttribute('rel', 'noopener noreferrer');
      stampPair('#wrap-ew2', 'pathWrapTitle', 'pathWrapBody');
    }
  }
  ready(function () {
    var kicker = document.querySelector('.kicker');
    if (kicker) kicker.setAttribute('data-i18n', 'kicker');
    var fusion = document.getElementById('fusion-hero');
    if (fusion) fusion.setAttribute('data-i18n', 'fusion');
    wireSessionCards();
    stampPathCards();
    expandLangButtons();
    bindLangSelector();
    if (!document.getElementById('living-surfaces')) {
      var cta = document.getElementById('rathor-v14-cta');
      if (cta) {
        cta.insertAdjacentHTML('afterend',
          '<section id="living-surfaces" class="max-w-4xl mx-auto px-6 pb-8">' +
          '<h2 class="text-2xl sm:text-3xl font-semibold tracking-tight text-center mb-6 text-white" data-i18n="surfacesTitle">Try it on this device</h2>' +
          '<div class="grid sm:grid-cols-2 gap-4">' +
          '<a href="/chat.html" class="card-hover rt-card-uniform block rounded-2xl p-5"><p class="font-semibold text-amber-100" data-i18n="surfaceChat">Offline Lattice Chat</p><p class="text-xs text-white/60 mt-2" data-i18n="surfaceChatNote">Private sessions on this device. Optional passphrase. No account. No backend we control.</p></a>' +
          '<a href="/Launch-Ra-Thor.html" class="card-hover rt-card-uniform block rounded-2xl p-5"><p class="font-semibold text-amber-100" data-i18n="surfaceMap">Launch map</p><p class="text-xs text-white/60 mt-2" data-i18n="surfaceMapNote">Public map of Chat, Shard, Forge, and research cards.</p></a>' +
          '<a href="/sovereign-shard.html" class="card-hover rt-card-uniform block rounded-2xl p-5"><p class="font-semibold text-amber-100" data-i18n="surfaceShard">Sovereign Shard</p><p class="text-xs text-white/60 mt-2" data-i18n="surfaceShardNote">Local demonstration of the TOLC 8 mercy checks on this device.</p></a>' +
          '<a href="/docs/WHITEPAPER_v4.3.html" class="card-hover rt-card-uniform block rounded-2xl p-5"><p class="font-semibold text-amber-100" data-i18n="homeSurfacePaper">Read the whitepaper</p><p class="text-xs text-white/60 mt-2" data-i18n="homeSurfacePaperNote">Current plain-language paper. Earlier versions are kept as history.</p></a>' +
          '<a href="https://github.com/Eternally-Thriving-Grandmasterism/Rathorai" target="_blank" rel="noopener" class="card-hover rt-card-uniform block rounded-2xl p-5"><p class="font-semibold text-amber-100" data-i18n="surfaceRepo">Explore the code on GitHub</p><p class="text-xs text-white/60 mt-2" data-i18n="surfaceRepoNote">Source, councils, conductor, and public fixtures.</p></a>' +
          '</div></section>');
      }
    }
    hookLanguageSwitch();
    window.addEventListener('load', function () {
      expandLangButtons();
      bindLangSelector();
      hookLanguageSwitch();
      wireSessionCards();
      stampPathCards();
      try {
        var savedLang = localStorage.getItem('rathor-lang') || 'en';
        loadPackB(savedLang).then(function () { applyLockI18n(savedLang); });
      } catch (e) { applyLockI18n('en'); }
    });
    bootScript('pwa-install', '/js/pwa-install.js', true);
    bootScript('family-nav-2026-08-22', '/js/family-nav-2026-08-22.js');
    bootScript('science-map-lock', '/js/science-map-lock.js');
    bootScript('watch-footer-lock', '/js/watch-footer-lock.js');
    console.info('[Ra-Thor] site-lock-2026-09-22 product-path destination copy');
  });
})();
