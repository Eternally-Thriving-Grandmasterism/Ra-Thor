/* EMPLOY-SEED-SKILLS-1: public bot-team seat skills under skills/ra-thor-bot-team/
 * follow how the council actually runs (genericized), and docs/EMPLOY_BOT_TEAM.md
 * does not contradict them. One vote vocabulary: COURT / Dual / Core VOTE / HOLD.
 * Contact: info@Rathor.ai
 */
'use strict';
var fs = require('fs');
var path = require('path');
var assert = require('assert');
var root = path.join(__dirname, '..');
function read(rel) { return fs.readFileSync(path.join(root, rel), 'utf8'); }

var DIR = 'skills/ra-thor-bot-team';
var SEATS = ['lead', 'reviewer', 'paths', 'core', 'steward', 'council-pr-gates'];

/* (a) layout */
assert(fs.existsSync(path.join(root, DIR, 'README.md')), DIR + '/README.md must exist');
var skills = {};
SEATS.forEach(function (seat) {
  var rel = DIR + '/' + seat + '/SKILL.md';
  assert(fs.existsSync(path.join(root, rel)), rel + ' must exist');
  var t = read(rel);
  assert(/^---\nname: ra-thor-bot-team-[a-z-]+\ndescription: /.test(t), rel + ' must open with name/description frontmatter');
  assert(t.indexOf('name: ra-thor-bot-team-' + seat + '\n') !== -1, rel + ' frontmatter name must be ra-thor-bot-team-' + seat);
  skills[seat] = t;
});
var readme = read(DIR + '/README.md');
var playbook = read('docs/EMPLOY_BOT_TEAM.md');
var seedAll = readme + '\n' + SEATS.map(function (s) { return skills[s]; }).join('\n');

/* (b) no owner, product or internal strings */
var BANNED = [
  /Sherif/i, /Stripe/i, /Discord/i, /\btokens?\b/i, /Cursor/i, /Grok/i, /cloud agent/i,
  /\bthe box\b/i, /QUEUE\.md/, /LOG\.md/, /\bAHP\b/, /ESACHECK/i, /AGSi/i, /plugin/i,
  /Powrush/i, /PATSAGi/i, /\bMate\b/, /handbook/i, /parked/i, /cheapest capable model/i,
  /APM_GITHUB/i, /gh[opsu]_[A-Za-z0-9]/
];
var FILES = { 'README.md': readme, 'docs/EMPLOY_BOT_TEAM.md': playbook };
SEATS.forEach(function (s) { FILES[s + '/SKILL.md'] = skills[s]; });
Object.keys(FILES).forEach(function (f) {
  BANNED.forEach(function (re) {
    assert(!re.test(FILES[f]), f + ' must not contain ' + re);
  });
});
/* Only the public Ra-Thor repo URL may appear. */
(seedAll.match(/github\.com\/[^\s)"']+/g) || []).forEach(function (u) {
  assert(u.indexOf('github.com/Eternally-Thriving-Grandmasterism/Ra-Thor') === 0, 'unexpected repo URL ' + u);
});
/* Court names: noted once in the README, nowhere else in the seed. */
assert.strictEqual(readme.split('\n').filter(function (l) { return /Hands|Clerk/.test(l); }).length, 1,
  'README must note Hands/Clerk court names on exactly one line');
assert(/Hands = Reviewer \(builder\) and Clerk = Paths/.test(readme), 'README must map Hands/Clerk once');
SEATS.forEach(function (s) {
  assert(!/Hands|Clerk/.test(skills[s]), s + '/SKILL.md must use public names only');
});
assert(!/Hands|Clerk/.test(playbook), 'playbook must use public names only');
/* Legal and domain-lead stay out of card 1. */
assert(!fs.existsSync(path.join(root, DIR, 'legal')), 'legal seat is out of card 1');
assert(!fs.existsSync(path.join(root, DIR, 'domain-lead')), 'domain-lead seat is out of card 1');

/* (c) public names */
['Lead', 'Reviewer', 'Paths', 'Core', 'Steward'].forEach(function (n) {
  assert(new RegExp('\\b' + n + '\\b').test(readme), 'README must name ' + n);
  assert(new RegExp('\\b' + n + '\\b').test(playbook), 'playbook must name ' + n);
});
assert(/# Lead seat/.test(skills.lead) && /# Reviewer seat/.test(skills.reviewer) && /# Paths seat/.test(skills.paths) &&
  /# Core seat/.test(skills.core) && /# Steward seat/.test(skills.steward), 'each seat skill is titled with its public name');

/* (d) playbook and skills agree */
assert(!/Opens exactly \*\*one draft PR\*\* per card/.test(playbook), 'playbook must not say the Lead opens the one draft PR');
assert(playbook.indexOf('the Reviewer (builder) opens the one draft PR for each card') !== -1, 'playbook: builder opens the PR');
assert(skills.lead.indexOf('the Reviewer (builder) opens the one draft PR for each card') !== -1, 'lead skill: builder opens the PR');
assert(/Does not merge: Core does the pinned squash merge\./.test(skills.lead), 'lead skill: Lead does not merge');
assert(!/ACCEPT\|AMEND @/.test(playbook) && !/· (ACCEPT|AMEND) @/.test(playbook), 'playbook must not use ACCEPT|AMEND votes');
assert(playbook.indexOf('`ACCEPT|AMEND` is no longer used.') !== -1, 'playbook must note the old vocabulary mapping');
assert(!/ACCEPT|AMEND/.test(seedAll), 'seed skills use one vocabulary only');

var BOTH = [
  'one draft PR', 'COURT', 'Dual', 'GREEN', 'YELLOW', 'HOLD', 'RED', 'Core VOTE', 'HEARTBEAT', 'PRE-PATH',
  'pinned squash', 'exact head', 'Flags only', 'Names each change as a card',
  'never writes code, merges, pushes, or opens PRs'
];
BOTH.forEach(function (p) {
  var lp = p.toLowerCase();
  assert(playbook.toLowerCase().indexOf(lp) !== -1, 'playbook must say: ' + p);
  assert(seedAll.toLowerCase().indexOf(lp) !== -1, 'seed skills must say: ' + p);
});
assert(/Reviewer · COURT GREEN\|YELLOW\|HOLD\|RED/.test(playbook) && /Reviewer · COURT GREEN\|YELLOW\|HOLD\|RED/.test(skills.reviewer), 'COURT line agrees');
assert(/Paths · Dual GREEN\|YELLOW\|HOLD\|RED/.test(playbook) && /Paths · Dual GREEN\|YELLOW\|HOLD\|RED/.test(skills.paths), 'Dual line agrees');
assert(/Core · VOTE GREEN\|YELLOW\|HOLD\|RED/.test(playbook) && /Core · VOTE GREEN\|YELLOW\|HOLD\|RED/.test(skills.core), 'Core VOTE line agrees');
assert(/Never merges or squashes/.test(skills.reviewer) && /Never merges or squashes/.test(playbook), 'builder never merges');
assert(/never writes code, push(es)?, opens? PRs,? or merges?/i.test(skills.paths) && /Never writes code, pushes, opens PRs, or merges/.test(playbook), 'Paths never writes code');
assert(/Does not write the code/.test(skills.core) && /Does not write the code/.test(playbook), 'Core does not write the code');
assert(/stall-only relay and watchdog/i.test(skills.steward) && /stall-only relay and watchdog/i.test(playbook), 'Steward stall-only');
assert(/never(\*\*)? merges/.test(playbook.slice(playbook.indexOf('## Stall watchdog'))), 'watchdog never merges');

/* Core HOLD 7250987335: the gate as the council actually runs it. */
var GATE_FILES = { 'README.md': readme, 'docs/EMPLOY_BOT_TEAM.md': playbook,
  'core/SKILL.md': skills.core, 'council-pr-gates/SKILL.md': skills['council-pr-gates'], 'paths/SKILL.md': skills.paths };
Object.keys(GATE_FILES).forEach(function (f) {
  var t = GATE_FILES[f];
  /* Dual GREEN required; a Dual YELLOW does not merge; COURT / Core YELLOW may stand. */
  assert(/Dual YELLOW does not merge|Dual YELLOW does not\b|a Dual YELLOW does not/.test(t), f + ' must say a Dual YELLOW does not merge');
  assert(/Dual GREEN/.test(t), f + ' must require a Dual GREEN');
  /* Fresh Dual after COURT and Core VOTE on the same head. */
  assert(/fresh/i.test(t) && /after COURT and Core VOTE|greater than the last COURT and Core VOTE/.test(t), f + ' must require a fresh Dual after COURT and Core VOTE');
  assert(!/once CI is green/.test(t), f + ' must not make CI the only Dual condition');
  assert(!/GREEN or YELLOW votes/.test(t), f + ' must not merge on any GREEN-or-YELLOW set');
  assert(!/docs-only changes don't/i.test(t) && !/Core VOTE where needed/.test(t) && !/Core VOTE\*\* on those surfaces/.test(t) &&
    !/Core also posts Core VOTE on runtime/.test(t), f + ' must not exempt any card from Core VOTE');
});
[readme, playbook, skills.core, skills['council-pr-gates']].forEach(function (t, i) {
  assert(/Core VOTE\*{0,2},? on every card|Core VOTE on every card|on every card, docs included/.test(t), 'gate file ' + i + ' must put Core VOTE on every card');
  assert(/verification run on the org's own host|runs a verification on the org's own host/.test(t), 'gate file ' + i + ' must name the host verification run for code cards');
});
assert(/A COURT or Core VOTE YELLOW may stand at merge/.test(readme) && /A COURT or Core VOTE YELLOW may stand at merge/.test(playbook), 'COURT / Core YELLOW may stand');
assert(/COURT and Core VOTE are on that same head \(GREEN or YELLOW\)/.test(skills.core), 'core skill allows COURT / Core YELLOW');
assert(/COURT and Core VOTE are GREEN or YELLOW/.test(skills['council-pr-gates']), 'gates skill allows COURT / Core YELLOW');
assert(/Core VOTE on every card, docs included\. For code cards, where do I run the verification before Core VOTE\? \(the org's own host\)/.test(skills.core),
  'core setup asks where the verification runs');
/* Order: COURT, then Core VOTE, then a fresh Dual; an earlier Dual does not count. */
function ordered(t, a, b, c) { var i = t.indexOf(a), j = t.indexOf(b, i + 1), k = t.indexOf(c, j + 1); return i !== -1 && j !== -1 && k !== -1; }
assert(ordered(playbook, 'in order: COURT', 'then Core VOTE', 'then a fresh Dual'), 'playbook merge step lists COURT, Core VOTE, fresh Dual');
assert(ordered(readme, 'COURT, then Core VOTE', 'then a fresh Dual GREEN', 'does not count'), 'README vote order');
assert(ordered(skills['council-pr-gates'], 'first the Reviewer posts COURT', 'then Core posts Core VOTE', 'last, Paths posts a fresh Dual'), 'gates skill vote order');
assert(/then asks Core for Core VOTE and, after it, Paths for a fresh Dual/.test(skills.reviewer), 'reviewer asks in order');
[playbook, readme, skills.paths, skills['council-pr-gates']].forEach(function (t, i) {
  assert(/An earlier Dual, or one posted before Core VOTE, does not count\./.test(t), 'file ' + i + ' must void an earlier Dual');
});
/* Re-heads: a new commit, never a rebase. */
[playbook, readme, skills.reviewer, skills['council-pr-gates']].forEach(function (t, i) {
  assert(/A re-head is a new commit, never a rebase/.test(t), 'file ' + i + ' must say re-heads are a new commit, never a rebase');
});
assert(playbook.indexOf('Reject into an Apply') === -1 && playbook.indexOf("No seat may turn another seat's RED or HOLD into a GREEN.") !== -1,
  'playbook uses the four-colour no-flip rule');
assert(/--match-head-commit <full head sha>/.test(skills.core) && /Any push to the PR branch voids every vote/.test(readme), 'pin and push-voids kept');

/* Lines kept byte-for-byte. */
var LINE = 'Organizations license via **info@Rathor.ai**. Small organisations can buy a self-serve 12-month commercial licence on the Plans page: https://rathor.ai/plans.html. No license key is sent; the terms of sale are the licence.';
assert.strictEqual(playbook.trimEnd().split('\n').pop(), LINE, 'playbook last line stays verbatim');
assert(playbook.indexOf('No fake approvals or scores. Gaps are flagged, never filled in. Inspectable research software. It makes no capability, safety, or scaling claims.') !== -1, 'honesty line kept');
assert(playbook.indexOf('[`PUBLIC_CLAIM.lock.md`](../PUBLIC_CLAIM.lock.md)') !== -1, 'lock reference kept');
['Payments and licensing conversations', 'Publishing (site, email, social)', 'Pricing and commercial outreach',
  'New public claims', 'Locked paths and files'].forEach(function (o) {
  assert(playbook.indexOf(o) !== -1, 'owner-only list keeps ' + o);
});
assert(/## Five-step setup \(summary\)\n\n1\. [^\n]+\n2\. [^\n]+\n3\. [^\n]+\n4\. [^\n]+\n5\. [^\n]+\n/.test(playbook), 'five-step setup kept');

console.log('employ-seed-skills-1: ' + SEATS.length + ' seat skills, public names, one vote vocabulary, playbook in sync');
