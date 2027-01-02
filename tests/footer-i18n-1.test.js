/* FOOTER-I18N-1: the shared fallback footer (js/family-nav-2026-08-22.js siteFooter())
 * follows the chosen language using EXISTING pack keys only.
 * Checks: the inserted footer elements carry the pack keys, those keys exist in all
 * FOOTER-COPYRIGHT-AGI-1 (RATHOR.AI + PATSAGi Councils ruling, Dec 12 2026, 9:53 AM ET): homeCopyright in all 23 packs and the fallback footer line now open with "© 2026 Autonomicity Games Inc."; packs re-pinned.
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
 '<div>© 2026 Autonomicity Games Inc. TOLC 8.' /* FOOTER-COPYRIGHT-AGI-1 (Councils ruling Dec 12 2026, 9:53 AM ET) */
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
// MONOREPO-LINK-RATHORAI-1 (Mate, Jan 1 2027, 6:41 PM ET): every pack re-pinned after its public monorepo and GitHub issues links moved from Ra-Thor to Rathorai; link targets only, no wording changed.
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
  'ar.js': 'af8ec9a7634c1ad1eec8d38f5fdad39a7f404c219d998d8ac3f4c26b44823118',
  'de.js': 'a019ae12d575c2b7b7c62dc5322deb80bb68194190c1ddbb368ab45eba593b14',
  'el.js': '772460318acb801900a7359ea5118caa701d66fd5822119b05bbc9734d6a52d4',
  'en.js': '10ec4ff720d08b36d85a2b5cb05869034b24e7945b0b04d2506455a6e603a9d9',
  'es.js': '9e0ea7236cdd77acbe8bc3baae9c4720f93848f356c5de0edb4e0f45dd8cfedd',
  'fa.js': 'a4162a8999186c610a6aac39416d611c728c04341bb1157298b351ec841fc3df',
  'fr.js': 'e0d7ecfe9150863a1168f161e5c3516129355ad7346b96ca8cdf180fc05e36c7',
  'he.js': 'd600814e0c3ab8a0e82205430a997986efa5774322e93be952d760675f4d039e',
  'hi.js': '7210949f36fd75324d5eb7790ee0c4cef42ba74e6868870080d97b26336ee2f6',
  'id.js': 'f8cbd89d59b7cd5cf21a07a16283d4563e46051d7b63cd0c78a98ffc9bb338d7',
  'it.js': 'b9d4dfafeb0aacef1a57b68e484a7c76935fb275e3d4e467a21420f0dc3eff2b',
  'ja.js': 'ee90e2fab38e7f3c818241a75e0dd29ff85f428c6960ec0bceaafa69da77664b',
  'ko.js': 'f65aedbf2771496dae063310b93ae95372a62cca028c9d96e87ad837c47ea97e',
  'nl.js': '6b62ba10b0f4da1422190a3d42a856ad701be92c342405bdb31d41c46762d014',
  'pl.js': 'd72d904f9ccbadac972b8bd1f97f5b6f1fc2bdb1966eb06078226daa3b6e71e3',
  'pt.js': '30597bf021db02061be9e54b5917c457af19f3d7f9ccaf3e94e0ec0806a00c37',
  'ru.js': '1a8ab7388330a3dd915e58697904f40ba736d8da13c8efe7547f4d12368dd9f2',
  'sv.js': '1231b96fb07262bb37001bdc3eefa0f49342421e48e412683c40128145e67ea2',
  'th.js': '6f194f04ec23b1772f3e1544c4d47d6e47e755de4a4322dc10f6d1f24de18917',
  'tr.js': '32e1ffea146c887b5703823ad2f0ba65c4600cefd58c4f56724838f942b6cab2',
  'uk.js': '09e832352d76d9f2deb701c2a2c6b25e7cbfa70c12aefe204fa1480dd73342ab',
  'vi.js': '0d5f66daf251941aa52458bda1403eb46abc57b136719460c591d9172fd48266',
  'zh.js': 'efe7188b304d711cc25b9fd664a8202f525816b7649d9fbe676d81b49de5d297',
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
