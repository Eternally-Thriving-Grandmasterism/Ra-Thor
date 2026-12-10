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
// ECI-COPY-1 (Mate t267u, Dec 10 2026): every pack's fusion line reads "Source Light, Mercy Thunder, Ethical Creative Intelligence." (was "source light, mercy thunder, creative ethical intelligence."); English only, no translated text touched.
var PACKS = {
  'ar.js': 'e8cc9f633d00c8f2d9323dd66f657ff23f4697e9d45c240f2fb25b81ed4d9060',
  'de.js': 'a620de3f1de0efc69ed445ac6d78d83aa9b17f2c6139abf0c8b2d2c7844cf7a8',
  'el.js': 'f579e8500c1a11e7ebbe9d0431d74e35ef7405f42d816a2ba98dd54a810b889a',
  'en.js': '3855b7598b1dd39b4da4f35afb97f24279878f105fc5be0725e61809286a4593',
  'es.js': '003f4977db5a7a02085f2d874ba02d89ef1482039dcd823fd4f2a1f98d40c4e1',
  'fa.js': 'bdb0c5c0faf901d539ae369e634ce4f8a0d7c5564c135dea507ba6fee76a9cfb',
  'fr.js': '497052a6e000dddc75d15bf7387b7391aa334a4fca3261070c6611b30bdae00d',
  'he.js': '5d2fd17ffafa2f0f11a3a24783cd400994293ae57724bbcb319420199d4d7287',
  'hi.js': '3ec45b56b907292d7c8a77af515cd4e60f4ffb6c99d79ffb0cedcfc084b31eb2',
  'id.js': 'd342d1aa0158eab04a86a645eea66627ee3e12833dd6a78a0b47e7c0d04ed52c',
  'it.js': '075a9599406bf878841560da29e5e53c44a921839ecd32a59894523260ea79c6',
  'ja.js': '3b70a5ab5b0c7459cfe548c1d3416324d03ba9282dd835a9174497c8698440b2',
  'ko.js': 'dd53a06c1daeffe1597c581556b9ae4f493e4c1cf0b6b92755a3a62293104aca',
  'nl.js': 'e5035028b556705751e43c3b66ba5b82c5cca437f68e6c3f288ec7e36040c957',
  'pl.js': 'd3c8de851ed08ccda558bbefe44ba7222a5a5f7d18821b102bd784e297b4aee8',
  'pt.js': '083f49d9203a87ec4f34ada50add3b0f5129b65cb08297c53f4ec20646ccb7f6',
  'ru.js': '8aaa6b8011a431d766063449e53df71f1e2eae7550fcdd222880843bd0427081',
  'sv.js': '825fe1bf44d14858f27a0b35f466cb1d572459ff8277772f57b3d5ee34019018',
  'th.js': '719bb760ae521cbf06f438d2d532800ede3174cd604b9048d8accea33a8acd22',
  'tr.js': '9562b4b39494fd121af64faa5b4f96ff08b1acc4918fc24ea7ce8be15a465f28',
  'uk.js': '79c82c82024587587fa3743c696ffc28038a12c3a2e5efdfcd67580c3f9cc7b4',
  'vi.js': '255bf79d9d80758a9ba73d5f350a7ffd492849fbdf4d5ea852cd9b26b0326713',
  'zh.js': '6255c3525857f5e908be6c7a10a5ab372711e1c8ad684897402a67a564b080bf',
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
