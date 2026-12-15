#!/usr/bin/env node
/* Sign-off check (report-only). Contact: info@Rathor.ai
 *
 * Passes only if each seat (Steward, Bot 5, Bot 4, Legal) has a sign-off line on the PR in the exact format
 *   COURT: <seat> | PR#<n> | <40-char head SHA> | GO
 * whose PR number and SHA match the PR's current head. HOLD counts as not GO.
 * The latest line per seat wins (by comment time, then position in the comment).
 * Only comments by the owner, a member or a collaborator count.
 *
 * Usage: GITHUB_TOKEN=... GITHUB_REPOSITORY=owner/repo PR_NUMBER=n node scripts/court-signoff-check.js [--strict]
 * Without --strict the exit code is always 0 (report only). With --strict it is 1 when not every seat is GO. */
'use strict';

var SEATS = ['Steward', 'Bot 5', 'Bot 4', 'Legal'];
var LINE = /^COURT:\s*(Steward|Bot 5|Bot 4|Legal)\s*\|\s*PR#(\d+)\s*\|\s*([0-9a-fA-F]{40})\s*\|\s*(GO|HOLD)\s*$/;
var TRUSTED = { OWNER: 1, MEMBER: 1, COLLABORATOR: 1 };

/* comments: [{id, created_at, body, author_association}] ; returns {pass, seats:[{seat, state, detail}]} */
function evaluate(comments, prNumber, headSha) {
  var head = String(headSha || '').toLowerCase();
  var latest = {};
  var ordered = comments.slice().sort(function (a, b) {
    var ta = Date.parse(a.created_at) || 0, tb = Date.parse(b.created_at) || 0;
    return ta !== tb ? ta - tb : (a.id || 0) - (b.id || 0);
  });
  ordered.forEach(function (c) {
    if (!TRUSTED[c.author_association]) return;
    String(c.body || '').split(/\r?\n/).forEach(function (raw) {
      var m = LINE.exec(raw.trim());
      if (!m || parseInt(m[2], 10) !== prNumber) return;
      latest[m[1]] = { sha: m[3].toLowerCase(), verdict: m[4], commentId: c.id };
    });
  });
  var seats = SEATS.map(function (seat) {
    var l = latest[seat];
    if (!l) return { seat: seat, ok: false, state: 'MISSING', detail: 'no sign-off line yet' };
    if (l.sha !== head) return { seat: seat, ok: false, state: 'STALE', detail: l.verdict + ' on ' + l.sha.slice(0, 10) + ', not the current head ' + head.slice(0, 10) };
    if (l.verdict !== 'GO') return { seat: seat, ok: false, state: 'HOLD', detail: 'HOLD on the current head' };
    return { seat: seat, ok: true, state: 'GO', detail: 'GO on the current head' };
  });
  return { pass: seats.every(function (s) { return s.ok; }), seats: seats };
}

function render(result, prNumber, headSha) {
  var out = ['### Sign-off check (report-only)', '', 'PR #' + prNumber + ' head ' + headSha, '',
    '| Seat | State | Detail |', '| --- | --- | --- |'];
  result.seats.forEach(function (s) { out.push('| ' + s.seat + ' | ' + s.state + ' | ' + s.detail + ' |'); });
  out.push('', result.pass ? '**RESULT: PASS** (all four seats GO on the current head)' : '**RESULT: NOT READY** (report only; this does not block merging)');
  out.push('', 'Line format: `COURT: <seat> | PR#<n> | <40-char head SHA> | GO` (seats: ' + SEATS.join(', ') + '). Report-only until about Jan 15, 2027.');
  return out.join('\n');
}

async function api(url, token) {
  var res = await fetch(url, { headers: { Authorization: 'Bearer ' + token, Accept: 'application/vnd.github+json', 'X-GitHub-Api-Version': '2022-11-28', 'User-Agent': 'court-signoff-check' } });
  if (!res.ok) throw new Error('GitHub API ' + res.status + ' for ' + url);
  return res.json();
}

async function main() {
  var token = process.env.GITHUB_TOKEN, repo = process.env.GITHUB_REPOSITORY, pr = parseInt(process.env.PR_NUMBER, 10);
  if (!token || !repo || !pr) throw new Error('GITHUB_TOKEN, GITHUB_REPOSITORY and PR_NUMBER are required');
  var base = (process.env.GITHUB_API_URL || 'https://api.github.com') + '/repos/' + repo;
  var prData = await api(base + '/pulls/' + pr, token);
  var comments = [], page = 1, batch;
  do {
    batch = await api(base + '/issues/' + pr + '/comments?per_page=100&page=' + page, token);
    comments = comments.concat(batch);
    page++;
  } while (batch.length === 100 && page <= 20);
  var result = evaluate(comments, pr, prData.head.sha);
  var text = render(result, pr, prData.head.sha);
  console.log(text);
  if (process.env.GITHUB_STEP_SUMMARY) require('fs').appendFileSync(process.env.GITHUB_STEP_SUMMARY, text + '\n');
  if (process.argv.indexOf('--strict') !== -1 && !result.pass) process.exit(1);
}

module.exports = { evaluate: evaluate, render: render, SEATS: SEATS, LINE: LINE };

if (require.main === module) {
  main().catch(function (e) { console.error(e.message); process.exit(process.argv.indexOf('--strict') !== -1 ? 1 : 0); });
}
