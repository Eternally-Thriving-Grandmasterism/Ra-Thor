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
  'ar.js': 'dffe64ab58d1e44aa44f62af8fc237c2b1289aa94c037f9222d9ef7a55569fd3',
  'de.js': 'a85bcbc99d56122a4f9609f7fb1a0da6b7dae25b035558775fd706dd81aa57ae',
  'el.js': '29d32d54e8f71d1162a90b4019e74bc86b9b513369aff088a6f843dde701caf7',
  'en.js': '535ac096c040346e11396afa79f2c18afda8409bad027f5c1b33bda1da4796b9',
  'es.js': 'b6ad923542d920b0910a0a3fa9379f606a0566a8766e79df59df4bec217f75ae',
  'fa.js': '445e69efc491c8bdc9fe6898cdcb45db84a651f3cf8f719c73d417c31d70f996',
  'fr.js': 'cd84dcd0f1ad23dfedd0342c907222682803838f02418fb42925265f11545724',
  'he.js': '4c1f3bcdc9ced6252a5f7c196d9748dde9398a92932307cd617c0a931916b98c',
  'hi.js': '6ada7e14aeef08150ef768231e11a97ab34ef328f61a5b8b2d7847d9684528a7',
  'id.js': '892187c456703d34fcf1e3e35e53a6a438798bd405cde4bc32b8034669e2a62f',
  'it.js': '9be85dbbd1ead859a944acf9e5cfafef26627d895f88deb41f53b35438490976',
  'ja.js': 'c839ce6fcff0ebda24f5072647230f0e611def7b5b55b5091d35d6e9f93c4e95',
  'ko.js': 'c214ba97efe943604b4905ef6fcec83fd51968b369671124100ce70f42826610',
  'nl.js': '518fc0cc3939c5db8a9b59391ebb7cae0d13da6bfcd159503dd5f53f8bc73ef8',
  'pl.js': '6d77bf93e8c510987b62389c56867bfdadd62493ad71d7dced80ef9ec367a27e',
  'pt.js': '4e8466105c7bb41e8bfdbd4eee2c7b2886981a17ba85c7dfa52f7e93afb2c901',
  'ru.js': '3fa0e04429de56bbfd79ca166c71f9ae8f435600a6cf2c72d4adb0835f9ebd4e',
  'sv.js': 'bf61541b0eb98b63c5f50c12ffea08ab13f3b4adb64db0d082895eec5b9979bc',
  'th.js': 'f73ce65ff5547415d7d54f5558c8ec30e3a2bf5b05ca6e198ee46b10d3fdc01e',
  'tr.js': 'e620f2f0b350f58fd059d81140909c8445d828b2eef40481560bd175b38f25f5',
  'uk.js': '4ee877c4fa1978ae050a6d6022a9ef1c9351ca2909e93f76f4768793018800f9',
  'vi.js': '8b2315d09c4ee107f3b5d449355b2a38dac6e79de7b36a29a25f59ab826f855e',
  'zh.js': 'e20a2f6feed6c4f83a19d3096f832c890e833bc77045f51e2151209161375569',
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
