/* js/pwa-install.js — restore the Aug-8 lattice install that Chrome accepted
 * Workspace 14.15.6 · TOLC 8 · info@Rathor.ai
 * Capture beforeinstallprompt → warm banner → event.prompt() on tap.
 */
(function () {
  'use strict';

  var DISMISS_KEY = 'rathor-pwa-install-dismissed';
  var DISMISS_DAYS = 14;
  window.__rtPwa = window.__rtPwa || { ev: null };
  var deferredPrompt = window.__rtPwa.ev || null;
  var bannerEl = null;
  var knownInstalled = false;
  var labelMode = 'install';

  function currentLang() {
    try { return localStorage.getItem('rathor-lang') || 'en'; } catch (e) { return 'en'; }
  }

  function packText(key, fallback) {
    var packs = window.translations || {};
    var pack = packs[currentLang()] || {};
    var en = packs.en || {};
    var val = pack[key];
    if (val != null && String(val) !== '') return String(val);
    if (en[key] != null && String(en[key]) !== '') return String(en[key]);
    return fallback;
  }

  function installLabel() {
    return packText('installCta', 'Install Rathor.ai');
  }

  function speak(opts) {
    if (typeof window.rathorSay === 'function') {
      window.rathorSay(opts);
      return;
    }
    var note = document.getElementById('rathor-pwa-status');
    if (note && opts) {
      note.textContent = ((opts.title ? opts.title + ' — ' : '') + (opts.body || '')).trim();
    }
  }

  function ua() { return navigator.userAgent || ''; }
  function isStandalone() {
    return (
      (window.matchMedia && window.matchMedia('(display-mode: standalone)').matches) ||
      window.navigator.standalone === true ||
      (document.referrer && document.referrer.indexOf('android-app://') !== -1)
    );
  }
  function isIos() {
    if (/iphone|ipad|ipod/i.test(ua())) return true;
    // iPadOS 13+ reports a desktop Mac UA; a touch-capable "MacIntel" is an iPad.
    return navigator.platform === 'MacIntel' && (navigator.maxTouchPoints || 0) > 1;
  }
  function isEmbedded() {
    var s = ua();
    if (/\bwv\b/.test(s) || /WebView/i.test(s)) return true;
    if (/Grok\/|TwitterAndroid|FBAN|FBAV|Instagram|Line\/|WhatsApp/i.test(s)) return true;
    try { if (window.self !== window.top) return true; } catch (e) { return true; }
    return false;
  }
  function wasDismissedRecently() {
    try {
      var raw = localStorage.getItem(DISMISS_KEY);
      if (!raw) return false;
      var ts = parseInt(raw, 10);
      return !isNaN(ts) && Date.now() - ts < DISMISS_DAYS * 24 * 60 * 60 * 1000;
    } catch (e) { return false; }
  }
  function markDismissed() {
    try { localStorage.setItem(DISMISS_KEY, String(Date.now())); } catch (e) {}
  }
  var braveFlag = /Brave/i.test(ua());
  var HINT_WAIT_MS = 5000;
  var HINT_ONCE_KEY = 'rathor-pwa-hint-shown';
  var FF_NOWIN = 'Firefox on this system can’t install web apps yet. Bookmark rathor.ai (Ctrl/⌘+D), or open it in Chrome or Edge — or on a Mac, in Safari → File → Add to Dock.';
  // Manual steps per browser (no beforeinstallprompt there). Sources: research note 2026-10-31.
  var STEPS = {
    'firefox-win': { name: 'Firefox', title: 'Firefox: pin to taskbar',
      html: '<p>Click the <strong>Add tab to taskbar</strong> icon at the right of the address bar (Firefox 143+ on Windows).</p>',
      body: 'Firefox: click the Add tab to taskbar icon at the right of the address bar.' },
    'firefox-nowin': { name: 'Firefox', title: '', html: '<p>' + FF_NOWIN + '</p>', body: FF_NOWIN },
    'safari-mac': { name: 'Safari', title: 'Safari: add to Dock',
      html: '<p>In Safari choose <strong>File → Add to Dock</strong> (or <strong>Share → Add to Dock</strong>).</p>',
      body: 'Safari: File → Add to Dock.' },
    'ios': { name: 'Safari', title: 'Add to Home Screen',
      html: '<p>Tap <strong>Share</strong> → <strong>Add to Home Screen</strong> and keep <em>Open as Web App</em> on.</p>' +
        '<p class="mt-2 text-white/60 text-xs">Chrome or Edge on iPhone/iPad: tap the <strong>Share</strong> icon in the address bar, then <strong>Add to Home Screen</strong>.</p>',
      body: 'Share → Add to Home Screen. That is the install path on iPhone and iPad.' },
    'samsung': { name: 'Samsung Internet', title: 'Samsung Internet install',
      html: '<p>Tap the install icon in the address bar, or <strong>≡ → Add page to → Home screen</strong>.</p>',
      body: 'Samsung Internet: install icon in the address bar, or ≡ → Add page to → Home screen.' },
    'edge-android': { name: 'Edge', title: 'Edge install',
      html: '<p>Use Edge’s menu <strong>… → Add to phone</strong> (or <strong>Add to Home screen</strong>).</p>',
      body: 'Edge menu … → Add to phone.' },
    'opera-android': { name: 'Opera', title: 'Opera install',
      html: '<p>Use Opera’s menu <strong>⋮ → Add to → Home screen</strong>.</p>',
      body: 'Opera menu ⋮ → Add to → Home screen.' }
  };
  function detectBrave() {
    try {
      if (navigator.brave && typeof navigator.brave.isBrave === 'function') {
        navigator.brave.isBrave().then(function (v) { if (v) braveFlag = true; }).catch(function () {});
      }
    } catch (e) {}
  }
  function browserKind() {
    var s = ua();
    var android = /Android/i.test(s);
    if (isIos()) return 'ios';
    if (/Firefox/i.test(s)) return android ? 'firefox-android' : (/Windows/i.test(s) ? 'firefox-win' : 'firefox-nowin');
    if (!android) {
      if (/Macintosh/i.test(s) && /Safari\//.test(s) && !/Chrome|Chromium|CriOS|Edg|OPR/i.test(s)) return 'safari-mac';
      return 'chromium';
    }
    if (/SamsungBrowser\//i.test(s)) return 'samsung';
    if (/EdgA\//i.test(s)) return 'edge-android';
    if (/OPR\//i.test(s)) return 'opera-android';
    if (braveFlag || (navigator.brave && typeof navigator.brave.isBrave === 'function')) return 'brave';
    return 'chromium';
  }
  function browserName() {
    var k = browserKind();
    if (STEPS[k]) return STEPS[k].name;
    if (k === 'brave') return 'Brave';
    if (k === 'firefox-android') return 'Firefox';
    if (/Edg\//.test(ua())) return 'Edge';
    if (/OPR\//.test(ua())) return 'Opera';
    return 'Chrome';
  }
  window.__rtPwa.kind = browserKind;
  function chromeIntent() {
    return 'intent://rathor.ai/#Intent;scheme=https;package=com.android.chrome;S.browser_fallback_url=https%3A%2F%2Frathor.ai%2F;end';
  }

  function registerServiceWorker() {
    if (!('serviceWorker' in navigator)) return;
    function go() {
      navigator.serviceWorker.register('/sw.js', { scope: '/' }).catch(function () {});
    }
    if (document.readyState === 'complete') go();
    else window.addEventListener('load', go);
  }

  function hideBanner() {
    if (!bannerEl) return;
    bannerEl.style.opacity = '0';
    var el = bannerEl;
    bannerEl = null;
    setTimeout(function () { if (el && el.parentNode) el.parentNode.removeChild(el); }, 280);
  }

  function writeInstallCta(node, label) {
    if (!node) return;
    if (node.id === 'rathor-pwa-install-btn') {
      node.textContent = label;
      return;
    }
    var span = node.querySelector('[data-i18n="installCta"]');
    if (!span) {
      node.innerHTML = '<i class="fa-solid fa-download" aria-hidden="true"></i> <span data-i18n="installCta"></span>';
      span = node.querySelector('[data-i18n="installCta"]');
    }
    if (span) span.textContent = label;
  }

  function setButtons(label, disabled) {
    var usePack = label === 'Install Rathor.ai';
    if (usePack) {
      label = installLabel();
      labelMode = 'install';
    } else if (label === 'Installed' || label === 'Already installed') {
      labelMode = 'locked';
    }
    var nodes = document.querySelectorAll('#rathor-hero-install, #rathor-lattice-install, #rathor-pwa-install-btn, [data-rt-pwa-install]');
    for (var i = 0; i < nodes.length; i++) {
      nodes[i].disabled = !!disabled;
      if (usePack) writeInstallCta(nodes[i], label);
      else if (nodes[i].id === 'rathor-pwa-install-btn') nodes[i].textContent = label;
      else nodes[i].textContent = label;
    }
    var note = document.getElementById('rathor-pwa-status');
    if (note && !disabled) {
      note.textContent = knownInstalled
        ? 'Already on this device. Use the home-screen icon — nothing new to install.'
        : (deferredPrompt
          ? browserName() + ' is ready. One tap opens the system install sheet.'
          : (browserKind() === 'chromium'
            ? 'When ' + browserName() + ' is ready it will offer a system sheet — or use the menu Install app.'
            : (STEPS[browserKind()] ? STEPS[browserKind()].body
              : 'Use your browser menu ⋮ to add Rathor.ai to your home screen.')));
    }
    if (note && disabled && (label === 'Installed' || label === 'Already installed')) {
      note.textContent = isStandalone()
        ? 'You are inside the installed app. Offline-ready. No store.'
        : 'Rathor.ai is already on this device.';
    }
  }

  function firePrompt() {
    var ev = deferredPrompt || (window.__rtPwa && window.__rtPwa.ev);
    if (!ev || typeof ev.prompt !== 'function') return false;
    deferredPrompt = null;
    if (window.__rtPwa) window.__rtPwa.ev = null;
    try { ev.prompt(); } catch (e) { return false; }
    speak({
      title: 'System sheet opened',
      body: browserName() + ' is asking whether to install Rathor.ai on this device. Accept or cancel there.',
      ms: 3000
    });
    if (ev.userChoice) {
      ev.userChoice.then(function (choice) {
        hideBanner();
        markDismissed();
        if (choice && choice.outcome === 'accepted') {
          knownInstalled = true;
          setButtons('Installed', true);
          speak({
            title: 'Installed',
            body: browserName() + ' added Rathor.ai to this device. Look for the gold thunder icon on your home screen.',
            tone: 'ok',
            ms: 3000
          });
        } else {
          setButtons('Install Rathor.ai', false);
          speak({
            title: 'Install cancelled',
            body: 'Nothing was added. Tap Install again anytime — no store account is required.',
            tone: 'hold',
            ms: 3000
          });
        }
      }).catch(function () {});
    }
    return true;
  }

  function showBanner() {
    if (bannerEl || isStandalone() || wasDismissedRecently()) return;
    bannerEl = document.createElement('div');
    bannerEl.id = 'rathor-pwa-banner';
    bannerEl.setAttribute('role', 'dialog');
    bannerEl.className =
      'fixed bottom-4 left-4 right-4 sm:left-auto sm:right-6 sm:max-w-sm z-[9999] ' +
      'bg-zinc-950/95 border border-amber-300/40 rounded-2xl shadow-2xl ' +
      'p-4 sm:p-5 backdrop-blur-md';
    bannerEl.innerHTML =
      '<div class="flex items-start gap-3">' +
      '  <img src="/icons/ra-thor-icon-192.png" alt="" width="48" height="48" class="rounded-xl shrink-0 w-12 h-12 object-cover border border-amber-300/30" />' +
      '  <div class="flex-1 min-w-0">' +
      '    <p class="text-amber-300 font-semibold text-sm sm:text-base leading-snug" data-i18n="installCta">Install Rathor.ai</p>' +
      '    <p class="text-white/60 text-xs sm:text-sm mt-1 leading-relaxed">Home-screen icon. Offline lattice. No store.</p>' +
      '    <div class="flex flex-wrap gap-2 mt-3">' +
      '      <button type="button" id="rathor-pwa-install-btn" class="px-4 py-2 rounded-xl bg-amber-400 text-black text-sm font-semibold"></button>' +
      '      <button type="button" id="rathor-pwa-dismiss-btn" class="px-4 py-2 rounded-xl border border-white/20 text-white/70 text-sm">Not now</button>' +
      '    </div>' +
      '  </div>' +
      '  <button type="button" id="rathor-pwa-close-btn" aria-label="Dismiss" class="text-white/40 text-lg leading-none shrink-0 px-1">×</button>' +
      '</div>';
    document.body.appendChild(bannerEl);
    var bannerLabel = installLabel();
    var bannerTitle = bannerEl.querySelector('[data-i18n="installCta"]');
    if (bannerTitle) bannerTitle.textContent = bannerLabel;
    var bannerInstall = document.getElementById('rathor-pwa-install-btn');
    if (bannerInstall) bannerInstall.textContent = bannerLabel;
    speak({
      title: 'Install ready',
      body: browserName() + ' can add Rathor.ai to this device. Accept opens the system sheet — no store.',
      ms: 3000
    });
    var inst = document.getElementById('rathor-pwa-install-btn');
    if (inst) inst.addEventListener('click', function () { triggerInstall(); });
    function dismiss() {
      markDismissed();
      hideBanner();
      speak({
        title: 'Install postponed',
        body: 'Nothing was added. The reminder stays hidden for 14 days. Tap the download glyph anytime.',
        tone: 'hold',
        ms: 3000
      });
    }
    var d = document.getElementById('rathor-pwa-dismiss-btn');
    var x = document.getElementById('rathor-pwa-close-btn');
    if (d) d.addEventListener('click', dismiss);
    if (x) x.addEventListener('click', dismiss);
  }

  function showHint(html) {
    hideBanner();
    var hint = document.createElement('div');
    hint.id = 'rathor-pwa-banner';
    hint.setAttribute('data-kind', 'hint');
    hint.className =
      'fixed bottom-4 left-4 right-4 sm:left-auto sm:right-6 sm:max-w-sm z-[9999] ' +
      'bg-zinc-950 border border-amber-300/40 rounded-2xl p-4 text-sm text-white/80';
    hint.innerHTML = html +
      '<button type="button" class="mt-3 text-amber-400 underline text-xs" id="rathor-ios-hint-ok">Got it</button>';
    document.body.appendChild(hint);
    bannerEl = hint;
    var ok = document.getElementById('rathor-ios-hint-ok');
    if (ok) ok.addEventListener('click', hideBanner);
    setTimeout(function () { if (bannerEl === hint) hideBanner(); }, 16000);
  }

  function triggerInstall() {
    if (isStandalone()) {
      knownInstalled = true;
      setButtons('Already installed', true);
      speak({
        title: 'Already installed',
        body: 'You are already inside the home-screen app. This is Rathor.ai on this device — no store, no extra download.',
        tone: 'ok',
        ms: 3000
      });
      return;
    }
    if (knownInstalled) {
      setButtons('Already installed', true);
      speak({
        title: 'Already on this device',
        body: 'Use the Rathor.ai home-screen icon, or Chrome ⋮ → Rathor.ai. The browser page is the same lattice.',
        tone: 'ok',
        ms: 3000
      });
      return;
    }
    if (isEmbedded()) {
      speak({
        title: 'Open in your browser',
        body: 'This in-app view cannot install a real app. Chrome, Brave or Firefox can.',
        tone: 'hold',
        ms: 3000
      });
      showHint(
        '<p class="text-amber-300 font-semibold mb-1">Open in your browser (Chrome, Brave or Firefox)</p>' +
        '<p>This in-app view cannot create a real app.</p>' +
        '<a href="' + chromeIntent() + '" class="mt-3 inline-flex px-4 py-2 rounded-xl bg-amber-400 text-black text-sm font-semibold">Open rathor.ai in Chrome</a>'
      );
      return;
    }
    if (isIos()) { showBrowserSteps(); return; }
    if (firePrompt()) return;
    if (browserKind() !== 'chromium') { showBrowserSteps(); return; }
    speak({
      title: 'Sheet not ready yet',
      body: 'Stay on this page a few seconds, then tap Install again — or Chrome menu Install app.',
      tone: 'hold',
      ms: 3000
    });
    showHint(
      '<p class="text-amber-300 font-semibold mb-1">Chrome install</p>' +
      '<p>Stay on this page a few seconds, then tap Install again — or use Chrome’s menu <strong>⋮ → Install app</strong> (not Add to Home screen).</p>'
    );
  }

  function showBrowserSteps() {
    var kind = browserKind();
    if (kind === 'brave') {
      speak({ title: 'Brave install', body: 'Brave menu ⋮ → Add to Home screen / Install app.', tone: 'hold', ms: 3000 });
      showHint(
        '<p class="text-amber-300 font-semibold mb-1">Brave install</p>' +
        '<p>Use Brave’s menu <strong>⋮ → Add to Home screen / Install app</strong>.</p>' +
        '<p class="mt-2 text-white/60 text-xs">Tip: if no icon appears, allow home-screen shortcuts for Brave in Android <strong>Settings → Apps → Brave</strong>.</p>'
      );
      return;
    }
    var st = STEPS[kind];
    if (kind === 'firefox-nowin') {
      showHint(st.html);
      return;
    }
    if (st) {
      speak({ title: kind === 'ios' ? 'iPhone / iPad' : st.title, body: st.body, tone: 'hold', ms: 3000 });
      showHint('<p class="text-amber-300 font-semibold mb-1">' + st.title + '</p>' + st.html);
      return;
    }
    speak({ title: 'Firefox install', body: 'Firefox menu ⋮ → Install (or Add app to Home screen).', tone: 'hold', ms: 3000 });
    showHint(
      '<p class="text-amber-300 font-semibold mb-1">Firefox install</p>' +
      '<p>Use Firefox’s menu <strong>⋮ → Install</strong> (or <strong>Add app to Home screen</strong>).</p>'
    );
  }

  function scheduleBrowserHint() {
    setTimeout(function () {
      if (deferredPrompt || (window.__rtPwa && window.__rtPwa.ev)) return;
      if (knownInstalled || bannerEl || isStandalone() || isEmbedded() || isIos() || wasDismissedRecently()) return;
      if (browserKind() === 'chromium' || browserKind() === 'firefox-nowin') return;
      // Automatic hint: once per session. Never writes the 14-day dismiss key
      // (that would also hide a real install banner from a later beforeinstallprompt).
      try {
        if (sessionStorage.getItem(HINT_ONCE_KEY) === '1') return;
        sessionStorage.setItem(HINT_ONCE_KEY, '1');
      } catch (e) {}
      showBrowserSteps();
    }, HINT_WAIT_MS);
  }

  function wire(el) {
    if (!el || el.getAttribute('data-rt-pwa-wired') === '1') return;
    el.setAttribute('data-rt-pwa-wired', '1');
    el.addEventListener('click', function (e) { e.preventDefault(); triggerInstall(); });
  }

  window.addEventListener('beforeinstallprompt', function (e) {
    e.preventDefault();
    deferredPrompt = e;
    window.__rtPwa.ev = e;
    setButtons('Install Rathor.ai', false);
    if (bannerEl && bannerEl.getAttribute('data-kind') === 'hint') {
      // A real install sheet is now available: replace the manual steps right away.
      var old = bannerEl;
      bannerEl = null;
      if (old.parentNode) old.parentNode.removeChild(old);
      if (!wasDismissedRecently() && !isStandalone()) showBanner();
      return;
    }
    setTimeout(function () {
      if (!wasDismissedRecently() && !isStandalone()) showBanner();
    }, 2500);
  });

  window.addEventListener('appinstalled', function () {
    deferredPrompt = null;
    if (window.__rtPwa) window.__rtPwa.ev = null;
    knownInstalled = true;
    hideBanner();
    markDismissed();
    setButtons('Installed', true);
    speak({
      title: 'Installed',
      body: 'Done. ' + browserName() + ' placed Rathor.ai on this device. Open it from the home screen next time.',
      tone: 'ok',
      ms: 3000
    });
  });

  document.addEventListener('rt-chrome-i18n', function () {
    if (labelMode !== 'install') return;
    writeInstallCta(document.getElementById('rathor-hero-install'), installLabel());
    var extras = document.querySelectorAll('[data-rt-pwa-install]');
    for (var i = 0; i < extras.length; i++) writeInstallCta(extras[i], installLabel());
    var bannerBtn = document.getElementById('rathor-pwa-install-btn');
    if (bannerBtn && !bannerBtn.disabled) bannerBtn.textContent = installLabel();
  });

  detectBrave();
  window.rathorTriggerPWAInstall = triggerInstall;
  registerServiceWorker();

  function greetStandalone() {
    if (!isStandalone()) return;
    knownInstalled = true;
    setButtons('Already installed', true);
    try {
      if (sessionStorage.getItem('rathor-hf-standalone') === '1') return;
      sessionStorage.setItem('rathor-hf-standalone', '1');
    } catch (e) {}
    speak({
      title: 'Already installed',
      body: 'You opened the home-screen app. Offline-ready. Nothing left this device.',
      tone: 'ok',
      ms: 3000
    });
  }

  function probeRelatedApps() {
    if (!navigator.getInstalledRelatedApps) return;
    try {
      navigator.getInstalledRelatedApps().then(function (apps) {
        if (apps && apps.length) {
          knownInstalled = true;
          if (!isStandalone()) {
            setButtons('Already installed', false);
            try {
              if (sessionStorage.getItem('rathor-hf-related') === '1') return;
              sessionStorage.setItem('rathor-hf-related', '1');
            } catch (e) {}
            speak({
              title: 'Already on this device',
              body: 'Chrome reports Rathor.ai is installed. Use the home-screen icon — nothing new to add.',
              tone: 'ok',
              ms: 3000
            });
          }
        }
      }).catch(function () {});
    } catch (e) {}
  }

  function mount() {
    greetStandalone();
    probeRelatedApps();
    if (isStandalone()) return;
    wire(document.getElementById('rathor-hero-install'));
    wire(document.getElementById('rathor-lattice-install'));
    var extras = document.querySelectorAll('[data-rt-pwa-install]');
    for (var i = 0; i < extras.length; i++) wire(extras[i]);
    if (!knownInstalled) setButtons('Install Rathor.ai', false);
    scheduleBrowserHint();
  }
  if (document.body) mount();
  else document.addEventListener('DOMContentLoaded', mount);
})();
