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
  ['footerTrademarksText', "'<p class=\"rt-legal\"' + fk('footerTrademarksText') + '>AlphaProMega® is a registered trademark of AlphaProMega Media Inc. Powrush®, Autonomicity Games® and the Autonomicity Games logo are registered trademarks of Autonomicity Games Inc. Ra-Thor™ (application pending) and RATHOR.AI™ are trademarks of Autonomicity Games Inc. <br>Grok is a trademark of xAI. X is a trademark of X Corp.</p>'"],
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
  ['navLicence', "'<a href=\"/licence.html\"' + fk('navLicence') + '>Ra-Thor Commercial Licence</a>'"],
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
// TM-MARKS-1: English footerTrademarksText marks registered names with ® and adds RATHOR.AI™. Other packs untouched.
var PACKS = {
  'ar.js': '0ccb06b70e95dd950492f7842d51cf90d5f6866155c9c61d31d342d64496e191',
  'de.js': 'bf529ed5f2212f0fc45dcdf796cd6000491d621f43950ec8dd71577cf4252a9a',
  'el.js': 'f34c5512eb0169873fc57e7c62adba736937965ed6040d1c66880c9ca958805d',
  'en.js': 'd2252f50ca51a5e7b84401fc34aca947047a49147dad7fd5bcc3d16f72eed7b8',
  'es.js': 'b9ae28da03f8d03a637098d9b65dd1be1199e1313d740116ef272e6a70c9bede',
  'fa.js': '88aac8b2151c7da100de24885faa2364b46f83d66259e1f87c2f8c0c95b95022',
  'fr.js': '07e5c8afb375fea92dab13c1f54c0e28b5177552409dd370c10a2905fa48932e',
  'he.js': 'f8fb68684157cd92cdfe8b0f3a62c55764a38002b380463cb17c3a04527bb452',
  'hi.js': 'ebb878168b4f799c1d44c8d255b97c32a35afe2528954b9c12a4966c49d0e844',
  'id.js': '9bc960035e4370600847cbe7dbf05b323983e95f8453fda4a501ccfe6116c579',
  'it.js': 'f13380f62c121549daabaa6859f442bc000d5ce0f4f2c5808d64d834fb22a760',
  'ja.js': '2c6ca617b3c4f1df7757744f17bd0d1c27ad6f1a0d9c18a5b2533a5f31b9fa0b',
  'ko.js': '6f5427a01ac88fdf034720607b1d085194cbdbac67c328ca805490cd16e06266',
  'nl.js': '0ac292837104257bac43df430012aeb7b384f7df60778288a02ebaa0a1c94028',
  'pl.js': '4537cc399e4eaf183051b27d2938f272563b36763e492b76d167b1ae064c83cc',
  'pt.js': 'bf2eb9f405d511f93872addab22c3e2c81de2e1818861a4956b7e76f11427a23',
  'ru.js': 'd466bfe7c60d1a247bfd1182f7fd5e9dc92ff085dd8f1aa72704317ec9cac84c',
  'sv.js': '4a9e693b75cc6a6af1825b2925af73a9f799e0a551bbcf6e3bc77132a8ce70d1',
  'th.js': '1fb74d6bd91a98050e0ef8b49332ea1796442c342ce81748fa9fd4214937b69b',
  'tr.js': '42b4dde80ccbaf56b7d2f08e0a4144353bad3864a4636bb075d1ba4679233763',
  'uk.js': '2f8eb5170f302591bfd471bfb0f67f27ae38d4bf45ba9fc39890db44e448356c',
  'vi.js': 'b859b0fc870bac6648e35c694db2f6d12375d4fddc4419bd08018630e755cd95',
  'zh.js': '71ae35e0fcb1c33053910fdf97df3f8d44762df8aa1f34b75397f1386fa5ee53',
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
