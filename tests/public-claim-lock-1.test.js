/* PUBLIC-CLAIM-LOCK-1: locks the wording lines of PUBLIC_CLAIM.lock.md.
 * Contact: info@Rathor.ai
 * If you change the lock file on purpose, update this test and the byte pins in
 * art-uplift-2 and art-uplift-3 in the same PR, and get a legal PASS first. */
var fs = require('fs');
var path = require('path');
var root = path.join(__dirname, '..');
function assert(cond, msg) { if (!cond) throw new Error(msg); }
var s = fs.readFileSync(path.join(root, 'PUBLIC_CLAIM.lock.md'), 'utf8');
function has(line) { assert(s.indexOf(line) !== -1, 'PUBLIC_CLAIM.lock.md must keep: ' + line); }
function lacks(text, why) { assert(s.indexOf(text) === -1, 'PUBLIC_CLAIM.lock.md must not contain "' + text + '" (' + why + ')'); }

/* Positioning line */
has('RATHOR.AI\u2122 is **source-available research software** from Autonomicity Games Inc.');
lacks('inspectable research software', 'positioning is source-available');
lacks('Ra-Thor is', 'running copy uses RATHOR.AI');

/* Comics copyright and publisher */
has('Autonomicity Games Inc. publishes and sells the RATHOR.AI\u2122: Living Thunder comics (\u00a9 2026 Autonomicity Games Inc.).');
lacks('copyright Sherif Botros', 'comics copyright is held by Autonomicity Games Inc.');

/* Licence grant stays v1.2 */
has('Living public grant is **AG-SML v1.2**.');
var vers = s.match(/AG-SML v\d+(?:\.\d+)*/g) || [];
vers.forEach(function (v) {
  assert(v === 'AG-SML v1.2' || /v1\.0 as a freeze/.test(s), 'unexpected licence version: ' + v);
});

/* Non-certification lines stay */
has('**Not** a lawyer, law firm, certified legal product, or \u201clegal team.\u201d');
has('**Not** ISO/IEC 42001 certified, EU AI Act conformant, or AGSi-warrantied.');
has('**Contact:** info@Rathor.ai');

/* No registered-mark symbol on the brand names in this file */
assert(!/(RATHOR\.AI|AlphaProMega|Powrush|Autonomicity Games Inc\.?)\s*\u00ae/.test(s), 'no \u00ae on RATHOR.AI, AlphaProMega, Powrush or Autonomicity Games Inc.');

console.log('public-claim-lock-1: source-available line, RATHOR.AI name, comics copyright, AG-SML v1.2 and non-certification lines locked');
