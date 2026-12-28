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
  'ar.js': 'f7a849e89619d1302e63e14bf8750ccc2fea4402878f717bb125e1e78e8fb404',
  'de.js': '4966e4c6200445590919edbe5a1d14dc0c4505733c75ef0ba2e16bf9c020e1c9',
  'el.js': '3648237e30bae9730be5eab3ee14a88365248356e5afa87145e978706655fa78',
  'en.js': '8597ef9066e664b678e125552afa820e617ed6818b8e481826f6e51879b9e003', // LLMS-GROK-5 (Lead Mate follow-up under Mate's Dec 27 10:44 PM ET ask; Bot 5 nit): re-pinned for briefLead2 and employA5, now "A human reviews anything filed, sold, or used for public legal, medical or financial claims, or claims about real people." instead of "Outputs are drafts. A human reviews them before filing, sale, or public claims."; other keys unchanged. LLMS-GROK-6 (Lead Mate follow-up under Mate's Dec 27 10:44 PM ET ask; Legal Mate review): re-pinned again for contactGuideNote, now "A human reviews anything filed, sold, or used for public legal, medical or financial claims, or claims about real people. This is not a certified legal product."; other keys unchanged.
  'es.js': '7c8183a1afdff9726658134dd260e54494cc36ca6b8f9f3bf47ab1245d6b8053',
  'fa.js': '646d3bf3bdfe296dd37c22a56a74b3352cc09e620c666304f2b2dcfcf02ee1b9',
  'fr.js': 'e5fc05d9c611141832bbe11bd8a6738e143de622a40aadbad1d1a56db2d5740d',
  'he.js': '293d097b81a00a7bbcfffcfd85e3af4799be95c5bb1bb3641c343584baa75b4c',
  'hi.js': 'bc5ccdb940db3dbb4e4d7afbf8559e34bd2ff8a9412141ba7eb7306fdae6f307',
  'id.js': '55e2091d6a1c4688f713087945557dd648219f188cc5b46e412cc5c77142a96b',
  'it.js': '616ec3b83311ecd41fa146fc4e75d6a620706bd34fb01dbdc577dfee2dbda8b1',
  'ja.js': '0d917b40e24c6a2990b87dc3d6d4cf8b9f9c241f5dd75a0ccd151674c2663a01',
  'ko.js': '5259d60aacfd563334c30e90d208b26644d4edd4013fd1faa6c7092532725b20',
  'nl.js': '5caff3940898a16ae92c97c94b61d7122febd6fcffe210c6055ffd8a13e8279b',
  'pl.js': '9d68a4d4b8b4eeb6a563d70e9d7f65bdb88ab3994b8d0078f9baf9df28856f75',
  'pt.js': '9b76eb243bbb157cbdedbf343531ce4dd68f83e8a59414820cbab0a8ecc88082',
  'ru.js': 'cb1fbbbf7db9a399753c787a5bd9a287b5f14fbb94c39f925b49d23118efd206',
  'sv.js': '578fb98380444ea50e873132e0d9769474776da5be15c9fc1faa24e96d58f888',
  'th.js': 'acda38023229229556574ee0d2002741c0d5d82125e33a44c24dd8a679cba029',
  'tr.js': 'a2aa93df13ab0fe981980518fba3f872db561a992a09f60118c78e9a60bedbdd',
  'uk.js': '7cbfdad4f732c6e33a70cc1a42c61a242f5479fca040ad39e7105f5b3619e338',
  'vi.js': '548ea4472b807711d6ebb43663a9630a9ccf589b1ac0835a6a64441b2104445a',
  'zh.js': '183216c85c116cc23da955450567eef30d5176de72ac880dd70b7350fbed1b64',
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
