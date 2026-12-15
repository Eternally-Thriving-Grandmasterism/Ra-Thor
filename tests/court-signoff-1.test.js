/* COURT-SIGNOFF-1: unit tests for scripts/court-signoff-check.js (no network). Contact: info@Rathor.ai */
'use strict';
var assert = require('assert');
var c = require('../scripts/court-signoff-check.js');
var H = 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', OLD = 'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb';
function cm(id, t, body, assoc) { return { id: id, created_at: '2026-12-15T10:0' + t + ':00Z', body: body, author_association: assoc || 'OWNER' }; }
function go(seat, sha, v) { return 'COURT: ' + seat + ' | PR#7 | ' + sha + ' | ' + (v || 'GO'); }

/* all four GO -> pass */
var all = ['Steward', 'Bot 5', 'Bot 4', 'Legal'].map(function (s, i) { return cm(i + 1, i, go(s, H)); });
assert.strictEqual(c.evaluate(all, 7, H).pass, true, 'four GO lines pass');
/* several lines in one comment, with other text around */
assert.strictEqual(c.evaluate([cm(1, 1, 'checked.\n' + all.map(function (x) { return x.body; }).join('\n') + '\nthanks')], 7, H).pass, true, 'lines inside one comment');
/* missing seat */
var r = c.evaluate(all.slice(0, 3), 7, H);
assert.strictEqual(r.pass, false); assert.strictEqual(r.seats[3].state, 'MISSING');
/* HOLD is not GO, and the latest line wins in both directions */
r = c.evaluate(all.concat([cm(9, 9, go('Legal', H, 'HOLD'))]), 7, H);
assert.strictEqual(r.pass, false); assert.strictEqual(r.seats[3].state, 'HOLD');
r = c.evaluate([cm(1, 1, go('Legal', H, 'HOLD')), cm(2, 2, go('Legal', H))].concat(all.slice(0, 3)), 7, H);
assert.strictEqual(r.pass, true, 'a later GO replaces an earlier HOLD');
/* stale SHA */
r = c.evaluate(all.slice(0, 3).concat([cm(8, 8, go('Legal', OLD))]), 7, H);
assert.strictEqual(r.seats[3].state, 'STALE'); assert.strictEqual(r.pass, false);
/* wrong PR number is ignored */
r = c.evaluate(all.slice(0, 3).concat([cm(8, 8, 'COURT: Legal | PR#8 | ' + H + ' | GO')]), 7, H);
assert.strictEqual(r.seats[3].state, 'MISSING');
/* malformed lines do not count: short SHA, wrong seat, lowercase verdict, extra text */
['COURT: Legal | PR#7 | ' + H.slice(0, 12) + ' | GO', 'COURT: Counsel | PR#7 | ' + H + ' | GO', 'COURT: Legal | PR#7 | ' + H + ' | go', 'COURT: Legal | PR#7 | ' + H + ' | GO please'].forEach(function (b) {
  assert.strictEqual(c.evaluate(all.slice(0, 3).concat([cm(8, 8, b)]), 7, H).seats[3].state, 'MISSING', b);
});
/* comments from outsiders do not count */
assert.strictEqual(c.evaluate(all.slice(0, 3).concat([cm(8, 8, go('Legal', H), 'NONE')]), 7, H).seats[3].state, 'MISSING');
/* ordering by time, not by array order */
r = c.evaluate([cm(2, 5, go('Legal', H)), cm(1, 1, go('Legal', H, 'HOLD'))].concat(all.slice(0, 3)), 7, H);
assert.strictEqual(r.pass, true);
assert.ok(/RESULT: PASS/.test(c.render(c.evaluate(all, 7, H), 7, H)));
assert.ok(/NOT READY/.test(c.render(c.evaluate([], 7, H), 7, H)));
console.log('court-signoff-1: GO/HOLD, latest line wins, stale SHA, wrong PR, malformed lines, trusted authors, ordering');
