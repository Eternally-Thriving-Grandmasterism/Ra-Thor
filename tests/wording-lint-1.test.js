/* WORDING-LINT-1: scans only the lines a PR adds or changes in non-archive public files.
 * Contact: info@Rathor.ai
 *
 * Diff base, in order: WORDING_LINT_BASE (any ref or SHA); on a pull_request run the merge
 * commit's first parent (HEAD^1); otherwise the merge base of HEAD and origin/main (or main),
 * including uncommitted changes. On main, or when no base is available (shallow clone, no git),
 * the scan is skipped and the test passes. It never scans whole files, only changed lines.
 *
 * Rules (changed lines only):
 *  1. new "Ra-Thor" in copy (use RATHOR.AI). Paths, URLs, links, code spans and history lines are exempt.
 *  2. a trademark sign (TM) on AlphaProMega, Powrush or Autonomicity Games Inc. (they are registered marks and take the registered sign).
 *  3. RATHOR.AI with a registered-mark sign, or a file whose changed lines name RATHOR.AI but never carry the trademark sign once.
 *  4. "independent of xAI" style disclaimers.
 *  5. AGI claims (a line that denies the claim, e.g. "no AGI claims", is fine).
 *  6. competitor names.
 *  7. AG-SML versions other than v1.2.
 * Exempt: docs/archive/**, code and test trees, history files, and the TOLC / Sentinel pink reel cards. */
'use strict';
var fs = require('fs');
var path = require('path');
var cp = require('child_process');
var root = path.join(__dirname, '..');

var REG = '(?:\\u00ae|&reg;|&#174;|&#xae;|\\(R\\))';
var TM = '(?:\\u2122|&trade;|&#8482;|<sup>\\s*TM\\s*</sup>)';

var COMPETITORS = /\b(OpenAI|ChatGPT|Anthropic|Midjourney|Perplexity AI|DeepSeek|Google Gemini|Gemini Pro|Claude (?:AI|\d|Opus|Sonnet|Haiku|Code)|Microsoft Copilot|GitHub Copilot|Mistral AI|Meta AI|Llama ?\d)\b/;
var XAI_DISCLAIMER = new RegExp('(?:independent\\s+(?:of|from)|not\\s+(?:affiliated\\s+with|endorsed\\s+by|sponsored\\s+by|part\\s+of|owned\\s+by|from)|unaffiliated\\s+with|no\\s+affiliation\\s+(?:with|to))\\s+(?:Grok\\s*(?:/|and|or|&amp;)\\s*)?xAI|\\bnot\\s+xAI\\b', 'i');
var NEGATION = /\b(no|not|never|without|nor|neither|doesn't|does not|don't|do not|isn't|is not|disclaim\w*)\b/i;

function isExemptPath(rel) {
  if (!/\.(md|html|txt)$/i.test(rel)) return true;
  if (/^docs\/archive\//.test(rel)) return true;
  if (/^(tests|crates|scripts|\.github|node_modules|fixtures|third-party|target|assets|fuzz|benches|src|src-tauri|k8s|infra|grafana|prometheus|telemetry|wrappers|workers|api|i18n|locales)\//.test(rel)) return true;
  if (/^(CHANGELOG|RELEASE_NOTES|LICENSE|THIRD_PARTY_NOTICES|COMMERCIAL)/i.test(path.basename(rel))) return true;
  if (/reel-(tolc-heart|sentinel)/i.test(rel)) return true;
  return false;
}

function isHistoryLine(line) {
  if (/\b(formerly|previously|was named|renamed|used to be|(?:is )?now (?:called|named|is|RATHOR|Rathor)|earlier version|legacy name|kept for the record)\b/i.test(line)) return true;
  if (/^\s*(?:[-*|]\s*)?(?:\*\*)?(?:v?\d+\.\d+(?:\.\d+)?|20\d\d-\d\d-\d\d)\b/.test(line)) return true;
  if (/reel-(tolc-heart|sentinel)|tolc-heart|sentinel-architecture/i.test(line)) return true;
  return false;
}

/* Remove text that is a path, URL, link target, attribute URL or code span. */
function stripNonCopy(line) {
  return line
    .replace(/\[[^\]]*\]\([^)]*\)/g, ' ')
    .replace(/<a\s[^>]*>.*?<\/a>/g, ' ')
    .replace(/https?:\/\/[^\s)"'<>]+/g, ' ')
    .replace(/\b(?:href|src|srcset|content|data-[\w-]+|id|class|name|for)=("[^"]*"|'[^']*')/g, ' ')
    .replace(/<a\s[^>]*>/g, ' ')
    .replace(/`[^`]*`/g, ' ')
    .replace(/[\w.@-]*[\/][\w.\/@-]*/g, ' ');
}

/* Returns [{rule, msg}] for one changed line. */
function lintLine(raw) {
  var out = [];
  if (isHistoryLine(raw)) return out;
  var s = stripNonCopy(raw);
  if (/\bRa-Thor\b/.test(s)) out.push({ rule: 'ra-thor', msg: 'write RATHOR.AI, not Ra-Thor, in copy' });
  if (new RegExp('(?:AlphaProMega|Powrush|Autonomicity Games Inc\\.?)\\s*' + TM, 'i').test(s)) out.push({ rule: 'tm-on-registered', msg: 'AlphaProMega, Powrush and Autonomicity Games Inc. are registered marks: use the registered sign, not the trademark sign' });
  if (new RegExp('RATHOR\\.AI\\s*' + REG).test(s)) out.push({ rule: 'rathor-reg', msg: 'RATHOR.AI takes the trademark sign, never the registered mark' });
  if (XAI_DISCLAIMER.test(s)) out.push({ rule: 'xai-disclaimer', msg: '"independent of xAI" style disclaimers are not used' });
  if (/\b(AGI|artificial general intelligence)\b/i.test(s) && !NEGATION.test(s)) out.push({ rule: 'agi-claim', msg: 'no AGI claims' });
  if (COMPETITORS.test(s)) out.push({ rule: 'competitor', msg: 'do not name competitors in public copy' });
  var re = /AG-SML[\s-]*v?(\d+(?:\.\d+)*)/gi, m;
  while ((m = re.exec(s))) { if (m[1] !== '1.2') out.push({ rule: 'ag-sml-version', msg: 'only AG-SML v1.2 may be named, found v' + m[1] }); }
  return out;
}

/* Per-file trademark-sign check: changed lines name RATHOR.AI as copy, but the file never carries the sign. */
function needsTm(addedLines, fileText) {
  var names = addedLines.some(function (l) {
    if (isHistoryLine(l)) return false;
    return /(^|[^\w./@-])RATHOR\.AI(?![\w./-])/.test(stripNonCopy(l));
  });
  if (!names) return false;
  return !new RegExp('RATHOR\\.AI\\s*' + TM).test(fileText);
}

function git(args) {
  var r = cp.spawnSync('git', args, { cwd: root, encoding: 'utf8', maxBuffer: 64 * 1024 * 1024 });
  return r.status === 0 ? r.stdout : null;
}

function resolveBase() {
  if (process.env.WORDING_LINT_BASE) {
    var b = git(['rev-parse', '--verify', process.env.WORDING_LINT_BASE + '^{commit}']);
    return b ? b.trim() : null;
  }
  if (process.env.GITHUB_EVENT_NAME === 'pull_request') {
    var parents = git(['rev-list', '--parents', '-n', '1', 'HEAD']);
    if (parents) {
      var p = parents.trim().split(/\s+/);
      if (p.length === 3) return p[1];
    }
  }
  var refs = ['origin/main', 'main'];
  for (var i = 0; i < refs.length; i++) {
    var mb = git(['merge-base', 'HEAD', refs[i]]);
    if (mb) return mb.trim();
  }
  return null;
}

/* Parse "git diff -U0" into { file: [{line, text}] } for added lines. */
function parseDiff(diff) {
  var files = {}, cur = null, n = 0;
  diff.split('\n').forEach(function (l) {
    var f = /^\+\+\+ b\/(.+)$/.exec(l);
    if (f) { cur = f[1]; files[cur] = files[cur] || []; return; }
    if (/^\+\+\+ /.test(l)) { cur = null; return; }
    var h = /^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@/.exec(l);
    if (h) { n = parseInt(h[1], 10); return; }
    if (cur && l.charAt(0) === '+') { files[cur].push({ line: n, text: l.slice(1) }); n++; }
  });
  return files;
}

function scan(files) {
  var problems = [];
  Object.keys(files).forEach(function (rel) {
    if (isExemptPath(rel)) return;
    var added = files[rel];
    added.forEach(function (a) {
      lintLine(a.text).forEach(function (p) { problems.push(rel + ':' + a.line + ' [' + p.rule + '] ' + p.msg + ' :: ' + a.text.trim().slice(0, 140)); });
    });
    var full = ''; try { full = fs.readFileSync(path.join(root, rel), 'utf8'); } catch (e) { return; }
    if (needsTm(added.map(function (a) { return a.text; }), full)) problems.push(rel + ' [rathor-tm] changed lines name RATHOR.AI but the file never writes RATHOR.AI with the trademark sign');
  });
  return problems;
}

module.exports = { lintLine: lintLine, needsTm: needsTm, parseDiff: parseDiff, scan: scan, isExemptPath: isExemptPath };

if (require.main === module) {
  var assert = require('assert');
  function rules(l) { return lintLine(l).map(function (p) { return p.rule; }).join(','); }
  var R = '\u00ae', T = '\u2122';

  /* Rule self-checks (flag) */
  assert.strictEqual(rules('Ra-Thor is a lattice.'), 'ra-thor');
  assert.strictEqual(rules('Powrush' + T + ' launches soon'), 'tm-on-registered');
  assert.strictEqual(rules('AlphaProMega ' + T), 'tm-on-registered');
  assert.strictEqual(rules('Autonomicity Games Inc.' + T), 'tm-on-registered');
  assert.strictEqual(rules('Powrush&trade; ships'), 'tm-on-registered');
  assert.strictEqual(rules('RATHOR.AI' + R + ' is here'), 'rathor-reg');
  assert.strictEqual(rules('RATHOR.AI is independent of xAI.'), 'xai-disclaimer');
  assert.strictEqual(rules('We are not affiliated with xAI.'), 'xai-disclaimer');
  assert.strictEqual(rules('RATHOR.AI reaches AGI soon'), 'agi-claim');
  assert.strictEqual(rules('Better than ChatGPT at planning'), 'competitor');
  assert.strictEqual(rules('Licensed under AG-SML v1.0'), 'ag-sml-version');
  /* Rule self-checks (exempt) */
  assert.strictEqual(rules('See [Ra-Thor repo](https://github.com/Eternally-Thriving-Grandmasterism/Ra-Thor)'), '');
  assert.strictEqual(rules('Open docs/Ra-Thor-notes.md or `Ra-Thor/src`'), '');
  assert.strictEqual(rules('<a href="https://x.com/Ra-Thor">follow</a>'), '');
  assert.strictEqual(rules('Ra-Thor is now RATHOR.AI' + T), '');
  assert.strictEqual(rules('Powrush' + R + ', AlphaProMega' + R + ' and Autonomicity Games Inc.' + R), '');
  assert.strictEqual(rules('RATHOR.AI' + T + ' by Autonomicity Games Inc.' + R), '');
  assert.strictEqual(rules('- 2026-09-01 Ra-Thor shipped v14'), '');
  assert.strictEqual(rules('No AGI claims are made.'), '');
  assert.strictEqual(rules('Licensed under AG-SML v1.2'), '');
  assert.strictEqual(rules('<img src="assets/art/reel-tolc-heart.mp4" alt="Ra-Thor heart">'), '');
  /* Trademark sign once per file */
  assert.strictEqual(needsTm(['RATHOR.AI is here'], 'RATHOR.AI is here'), true);
  assert.strictEqual(needsTm(['RATHOR.AI is here'], 'RATHOR.AI' + T + ' ... RATHOR.AI is here'), false);
  assert.strictEqual(needsTm(['see https://rathor.ai/RATHOR.AI/x'], 'x'), false);
  /* Paths and diff parsing */
  assert.strictEqual(isExemptPath('docs/archive/a.md'), true);
  assert.strictEqual(isExemptPath('tests/a.test.js'), true);
  assert.strictEqual(isExemptPath('docs/NEVC.md'), false);
  assert.strictEqual(isExemptPath('index.html'), false);
  var d = parseDiff('diff --git a/x.md b/x.md\n--- a/x.md\n+++ b/x.md\n@@ -1,0 +5,2 @@\n+a\n+b\n@@ -9 +20 @@\n-old\n+c\n');
  assert.deepStrictEqual(d['x.md'].map(function (a) { return a.line + ':' + a.text; }), ['5:a', '6:b', '20:c']);
  assert.deepStrictEqual(scan({ 'docs/archive/a.md': [{ line: 1, text: 'Ra-Thor' }] }), []);

  /* Scan the changed lines */
  var base = resolveBase();
  if (!base) {
    console.log('wording-lint-1: rules ok; no diff base available (main, shallow clone or no git): scan skipped, pass');
  } else {
    var diff = git(['diff', '-U0', '--no-color', '--no-renames', '--diff-filter=AM', base]);
    if (diff === null) {
      console.log('wording-lint-1: rules ok; git diff unavailable: scan skipped, pass');
    } else {
      var problems = scan(parseDiff(diff));
      if (problems.length) {
        console.error('wording-lint-1: ' + problems.length + ' problem(s) on changed lines:');
        problems.forEach(function (p) { console.error('  ' + p); });
        process.exit(1);
      }
      console.log('wording-lint-1: rules ok; changed lines vs ' + base.slice(0, 10) + ' are clean');
    }
  }
}
