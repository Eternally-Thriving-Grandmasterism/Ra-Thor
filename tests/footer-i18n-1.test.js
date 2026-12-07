/* FOOTER-I18N-1: the shared fallback footer (js/family-nav-2026-08-22.js siteFooter())
 * follows the chosen language using EXISTING pack keys only.
 * Checks: the inserted footer elements carry the pack keys, those keys exist in all
 * 23 packs, pack bytes stay pinned (sha256 moved with the mercy-check wording), English footer
 * hooks stay unchanged, and /pilot.html gets no hooks. */
var fs = require('fs');
var path = require('path');
var vm = require('vm');
var crypto = require('crypto');
var root = path.join(__dirname, '..');

function assert(cond, msg) {
  if (!cond) throw new Error(msg);
}
function read(rel) {
  return fs.readFileSync(path.join(root, rel), 'utf8');
}

var src = read('js/family-nav-2026-08-22.js');
var start = src.indexOf('  function siteFooter() {');
var end = src.indexOf('\n  }\n', start);
assert(start !== -1 && end !== -1, 'siteFooter() not found');
var footer = src.slice(start, end);

// 1. Every translatable footer element carries its pack key, next to its original English.
var EXPECT = [
  ['footerTrademarksTitle', "'<h4' + fk('footerTrademarksTitle') + '>Trademarks</h4>'"],
  ['footerTrademarksText', "'<p class=\"rt-legal\"' + fk('footerTrademarksText') + '>AlphaProMega® is a registered trademark of Sherif Botros in Canada. Powrush® and Autonomicity Games Inc.® are registered trademarks of Autonomicity Games Inc. in Canada. The Autonomicity Games logo is a trademark of Autonomicity Games Inc. RATHOR.AI™ is a trademark of Autonomicity Games Inc. <br>Grok is a trademark of xAI. X is a trademark of X Corp.</p>'"],
  ['footerPrivacyTitle', "'<h4' + fk('footerPrivacyTitle') + '>Privacy</h4>'"],
  ['homeFooterPrivacy', "'<p class=\"rt-legal\"' + fk('homeFooterPrivacy') + '>The site itself collects no personal data. Computations stay in your browser. No cookies, tracking, or analytics we control. Optional third-party services follow their own policies; licence purchases are covered on the Privacy page.</p>'"],
  ['footerWorkspaceTitle', "'<h4' + fk('footerWorkspaceTitle') + '>Workspace</h4>'"],
  ['homeFooterWorkspace', "'<p class=\"rt-legal\"' + fk('homeFooterWorkspace') + '>v14.15.6 · AG-SML v1.2 · TOLC 8 · Capable · Bounded · Corrigible</p>'"],
  ['footerFamilyTitle', "'<h4' + fk('footerFamilyTitle') + '>Directory</h4>'"],
  ['navHome', "'<a href=\"/\"' + fk('navHome') + '>Home</a>'"],
  ['employTitle', "'<a href=\"/employ.html\"' + fk('employTitle') + '>How to employ</a>'"],
  ['navPilot', "'<a href=\"/pilot.html\"' + fk('navPilot') + '>Pilot</a>'"],
  ['homeLaunchMap', "'<a href=\"/Launch-Ra-Thor.html\"' + fk('homeLaunchMap') + '>Launch map</a>'"],
  ['homeMoments', "'<a href=\"/micro-moment.html\"' + fk('homeMoments') + '>Micro-moments</a>'"],
  ['surfaceShard', "'<a href=\"/sovereign-shard.html\"' + fk('surfaceShard') + '>Sovereign Shard</a>'"],
  ['navContact', "'<a href=\"/contact.html\"' + fk('navContact') + '>Contact</a>'"],
  ['navPrivacy', "'<a href=\"/privacy.html\"' + fk('navPrivacy') + '>Privacy</a>'"],
  ['navExamples', "'<a href=\"/examples.html\"' + fk('navExamples') + '>Examples</a>'"],
  ['navLicence', "'<a href=\"/licence.html\"' + fk('navLicence') + '>Rathor.ai Commercial Licence</a>'"],
  ['navLineage', "'<a href=\"/lineage.html\"' + fk('navLineage') + '>Lineage</a>'"],
  ['homeMonorepo', "rel=\"noopener\"' + fk('homeMonorepo') + '>Source on GitHub</a>'"]
];
EXPECT.forEach(function (pair) {
  assert(footer.indexOf(pair[1]) !== -1, 'footer element for ' + pair[0] + ' is missing its hook or its English changed');
});
var hooked = (footer.match(/fk\('([A-Za-z0-9]+)'\)/g) || []).map(function (s) { return s.slice(4, -2); });
assert(hooked.length === EXPECT.length, 'unexpected hook count: ' + hooked.length);
// Lines without a matching pack key stay English and unhooked.
['<a href="/chat.html">Lattice Chat</a>', '<a href="/web-forge.html">Web-Forge</a>',
 '<div>© 2026 Sherif Samy Botros — sole steward of Autonomicity Games Inc. & AlphaProMega Air Foundation. TOLC 8.'
].forEach(function (s) { assert(footer.indexOf(s) !== -1, 'unkeyed line changed: ' + s); });
// No data-i18n in the fallback footer: the chrome/essay/site-lock appliers must never touch it.
assert(footer.indexOf('data-i18n') === -1, 'siteFooter() must not use data-i18n');

// 2. The applier is wired and pilot is excluded.
assert(src.indexOf("var FOOTER_I18N = here !== '/pilot.html';") !== -1, 'pilot guard missing');
assert(/return FOOTER_I18N \? ' data-rt-footer-i18n="' \+ key \+ '"' : '';/.test(src), 'fk() must emit nothing on pilot');
assert(src.indexOf("document.addEventListener('rt-chrome-i18n'") !== -1, 'footer does not follow rt-chrome-i18n');
assert(/ensureFollowStrip\(\);\n\s+bootFooterI18n\(\);/.test(src), 'bootFooterI18n() not called from mount()');
assert(read('pilot.html').indexOf('data-rt-footer-i18n') === -1, 'pilot.html must not carry footer hooks');

// 3. Every key exists, non-empty, in all 23 packs.
var files = fs.readdirSync(path.join(root, 'i18n')).filter(function (f) { return /^[a-z]{2}\.js$/.test(f); }).sort();
assert(files.length === 23, 'expected 23 packs, found ' + files.length);
var sb = { window: { translations: {} } };
vm.createContext(sb);
files.forEach(function (f) { vm.runInContext(read('i18n/' + f), sb, { filename: f }); });
var T = sb.window.translations;
files.forEach(function (f) {
  var lang = f.slice(0, 2);
  assert(T[lang], lang + ': pack did not register');
  EXPECT.concat([['followTitle'], ['swatchTitle']]).forEach(function (pair) {
    var v = T[lang][pair[0]];
    assert(typeof v === 'string' && v.trim() !== '', lang + ': missing key ' + pair[0]);
  });
});

// 4. Fingerprints are pinned to the i18n pack text after LLMS-NO-GATE-WORDING-1 (#702, main e6e85a37).
// Hashes updated by PRIVACY-DATE-1: privacyUpdated → 2026-10-22, employStamp → 22 Oct 2026, swatchStamp date stripped.
// MODEL-NOTICES-1: licenceFaqQuote and faqA16 carry the same English §1B parenthetical in every pack.
// WP-FAQ-LINK-1: faqA22 links /docs/WHITEPAPER_v4.2.html (label v4.2) in every pack.
// LINKS-FIX-1: English homeMonorepo is "Source on GitHub". Other packs keep their existing translations.
// HOME-ORDER-1: every pack gains standaloneTitle (the home heading that replaced "Start here").
// WHITEPAPER-V43-1: every pack's current-paper mentions move v4.2 → v4.3 (faqA22 link, homePaperLink, weekLine*, homeSurfacePaper);
// English faqA22 label drops "(living cover)"; English homeSurfacePaperNote names v4.3 as current (other packs untouched). No new keys.
// LICENCE-SELF-SERVE-1: privacy and licence keys (homeFooterPrivacy, footerPrivacyText, footerComplianceText, faqA19, privacy*, licence*)
// set to the same new English in every pack (translations pending); browsing still collects no personal data.
// STALE-VERSION-SYNC-1: privacyUpdated date digits → 2026-11-28 in every pack; English privacyData5, privacyRight1 and privacyRight2
// name the storage the code uses (localStorage, sessionStorage, Cache Storage; IndexedDB only for clean-up). Other packs: date digits only.
// TM-MARKS-1: English footerTrademarksText marks registered names with ® and adds RATHOR.AI™; every pack drops the Ra-Thor "application pending" parenthetical; English adds "in Canada" to the registered marks.
// ALPHAPROMEGA-ATTRIB-1 (v3): English footerTrademarksText keeps the AlphaProMega® sentence but names the registered owner per CIPO TMA1115328 (Sherif Botros) instead of AlphaProMega Media Inc.; other packs never carried it.
// LOGO-TM-1: English footerTrademarksText says "Powrush® and Autonomicity Games® are registered trademarks of Autonomicity Games Inc. in Canada. The Autonomicity Games logo is a trademark of Autonomicity Games Inc." (no ® on the logo); other packs unchanged.
// TM-REGISTER-1: English footerTrademarksText says "Powrush® and Autonomicity Games Inc.® are registered trademarks of Autonomicity Games Inc. in Canada." (was "Autonomicity Games®"); logo sentence and other packs unchanged.
// RATHORAI-COPY-1: owner line "RATHOR.AI™ is a trademark of Autonomicity Games Inc." replaces the Ra-Thor™ sentence (English and all 22 packs, name only);
// every pack's headline is RATHOR.AI™ and its fusion line is the English council meaning line (Legal Mate audit R2/R3/R9, Dec 7 2026).
var PACKS = {
  'ar.js': '8c634cdd8afb5fbc748181736657a08b11ee664723e087d33f903c6083dd2046',
  'de.js': '3ccb85ec0eaaba9468a84ea237e9fe6468947d58c8240f6891c80911a24c0eec',
  'el.js': 'abc166b60c2aca23bc9e88145c238218b95f1b4e81395e0ab6627b58550fba2e',
  'en.js': 'c794ea23cacb5ed73800614c85c696e5f5d79597261524952e75b3876c6bf0c6',
  'es.js': '16ce564395773a4d7d140c64642d454e1b698de5c4e2bb29e00210f3c02652e1',
  'fa.js': 'b7f51152d7a310957c48b20c228ae689daf1c8b0aed34163a3bee3d56c15bf78',
  'fr.js': 'd21031d44d824f6e5a72d2225e6d980e4546070942f2e9e37673c3812a0b1b0a',
  'he.js': 'c78b3f2364e4b08e5f01cbbe42b6e26e97b8594d89b4850963a70f7e5eec22db',
  'hi.js': 'cdd7da30a556459c5e97613060f1777ef2c27e18b64b4289f096e27a48cd3d46',
  'id.js': 'd96929189518f212fa9747c7443942d1d7be7e273908f7f29f09ea75b5dd6dcd',
  'it.js': '9d1fae98a5840e22b197493714e84b6f31d7e71f83b7bd834e72ea2928cd6ac0',
  'ja.js': 'a1e2869352065e1341505a0bd18aa7316780fb42ecefb4c5a56c729403aace6b',
  'ko.js': '1f12c9a3a173d5452f84030e84b8655e19a3674b9ae8bded14624c5c16e45fbe',
  'nl.js': '6df9015f83f9866775993814fc12c91231ab91a71d621402fe722a4918b88285',
  'pl.js': 'daf27ae8401186f13ed25dfa2df5a9cc66e6832ddb78420cb6719ea43d75089c',
  'pt.js': '5dfc8253fa27fc09b6cc4983686b4bdae207ecdb25017e3711fa8134de571625',
  'ru.js': '6005519a89c8d61f79421347d2871686dbe0f7f96db5649db0ec828db139feea',
  'sv.js': '78621fd1172a539f5a149bc1dce5361e2960c4e0160d49fb86895360e0e5a73f',
  'th.js': 'd1fe4ae66b98a32756200e56a5cc50f917c2663d33baaa82259788707e4155d7',
  'tr.js': '297856bfc1e1a7978752389651b04d0f263e317271a2de01d0e5017654459e52',
  'uk.js': '3469754354d1b317fb50803ab33357201a66746dee872d6f3eede15915f50be8',
  'vi.js': 'aed8b5891b17b1bc66cc03265a4a6fade16bf21ffe8e0e14e8b0ef2ca485167a',
  'zh.js': 'acf6a2aa9b5c9a052060e85bb70f049087a6bd43e8bfa3940ee595b7c256be0b',
};
assert(Object.keys(PACKS).length === 23, 'pack manifest must list 23 packs');
files.forEach(function (f) {
  var h = crypto.createHash('sha256').update(fs.readFileSync(path.join(root, 'i18n', f))).digest('hex');
  assert(PACKS[f] === h, 'pack changed: i18n/' + f);
});

// 5. XAI-LINE-1: the footer and every pack keep the trademark credit and carry no xAI-independence disclaimer.
assert(footer.indexOf('Grok is a trademark of xAI. X is a trademark of X Corp.') !== -1, 'footer must keep the trademark credit');
assert(!/independent|affiliated|endorsed/i.test(footer), 'footer must not carry an xAI-independence disclaimer');
files.forEach(function (f) {
  var p = T[f.slice(0, 2)];
  assert((p.footerTrademarksText.match(/<br>/g) || []).length === 1, f + ': footerTrademarksText must be the two trademark lines only');
  assert(!('faqQ18' in p) && !('faqA18' in p), f + ': the xAI-affiliation FAQ must be gone');
});

console.log('footer-i18n-1: ' + EXPECT.length + ' footer hooks, keys in all ' + files.length + ' packs, packs pinned, pilot excluded');
