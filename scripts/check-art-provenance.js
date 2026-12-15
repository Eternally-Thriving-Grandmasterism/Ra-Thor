#!/usr/bin/env node
/* Art provenance check. Contact: info@Rathor.ai
 *
 * For art files changed in a PR (under assets/ or icons/, extensions below), recompute their SHA-256 and compare with
 * any provenance JSON (assets/art/provenance/*.provenance.json) that lists the file. Fails on a mismatch.
 * Also validates the format of every provenance JSON that the PR adds or changes, and fails when a changed
 * file's recorded gate verdict is FAIL. Skips cleanly (exit 0) when no art changed or no diff base is available.
 * A changed art file with no JSON entry is a warning only.
 * The qc_gate itself is not run here; only recorded verdicts and hashes are checked.
 *
 * Diff base: ART_PROVENANCE_BASE, else on a pull_request run the merge commit's first parent (HEAD^1),
 * else the merge base with origin/main (or main). */
'use strict';
var fs = require('fs');
var path = require('path');
var crypto = require('crypto');
var cp = require('child_process');
var root = path.join(__dirname, '..');

var FORMAT = 'rathor-art-provenance/1';
var ART_EXT = /\.(webp|jpe?g|png|gif|avif|mp4|webm|mov)$/i;
var PROV_DIR = 'assets/art/provenance';
var ART_ROOTS = /^(assets|icons)\//;
function isArtPath(f) { return ART_ROOTS.test(f) && ART_EXT.test(f); }
var PROV_FILE = /\.provenance\.json$/;
var VERDICTS = ['PASS', 'FAIL', 'NOT_RUN'];

function sha256File(file) {
  var h = crypto.createHash('sha256'), fd = fs.openSync(file, 'r'), buf = Buffer.alloc(1 << 20), n;
  try { while ((n = fs.readSync(fd, buf, 0, buf.length, null)) > 0) h.update(buf.subarray(0, n)); } finally { fs.closeSync(fd); }
  return h.digest('hex');
}

/* Returns an array of problems (strings); empty when the JSON object is well formed. */
function validate(json, name) {
  var p = [];
  if (!json || typeof json !== 'object') return [name + ': not a JSON object'];
  if (json.format !== FORMAT) p.push(name + ': "format" must be "' + FORMAT + '"');
  if (!json.sealed_manifest || typeof json.sealed_manifest.name !== 'string' || !json.sealed_manifest.name) p.push(name + ': "sealed_manifest.name" is required');
  if (json.sealed_manifest && json.sealed_manifest.sha256 !== undefined && !/^[0-9a-f]{64}$/.test(json.sealed_manifest.sha256)) p.push(name + ': "sealed_manifest.sha256" must be 64 lowercase hex characters');
  if (!json.gate || VERDICTS.indexOf(json.gate.verdict) === -1) p.push(name + ': "gate.verdict" must be one of ' + VERDICTS.join(', '));
  if (json.gate && json.gate.verdict !== 'NOT_RUN' && !/^\d{4}-\d{2}-\d{2}$/.test(json.gate.date || '')) p.push(name + ': "gate.date" (YYYY-MM-DD) is required unless the verdict is NOT_RUN');
  if (!Array.isArray(json.files) || !json.files.length) p.push(name + ': "files" must be a non-empty array');
  else json.files.forEach(function (f, i) {
    if (!f || typeof f.path !== 'string' || !ART_ROOTS.test(f.path) || f.path.indexOf('..') !== -1) p.push(name + ': files[' + i + '].path must be a repo path under assets/ or icons/');
    if (!f || !/^[0-9a-f]{64}$/.test(f.sha256 || '')) p.push(name + ': files[' + i + '].sha256 must be 64 lowercase hex characters');
  });
  return p;
}

/* index: {repoPath: [{json, sha256, verdict}]} from parsed provenance docs [{name, json}] */
function buildIndex(docs) {
  var idx = {};
  docs.forEach(function (d) {
    if (validate(d.json, d.name).length) return;
    d.json.files.forEach(function (f) { (idx[f.path] = idx[f.path] || []).push({ json: d.name, sha256: f.sha256, verdict: d.json.gate.verdict }); });
  });
  return idx;
}

/* changedArt: repo paths that exist now. hashOf(path) -> hex. Returns {errors, warnings, checked}. */
function checkArt(changedArt, index, hashOf) {
  var errors = [], warnings = [], checked = 0;
  changedArt.forEach(function (rel) {
    var entries = index[rel];
    if (!entries) { warnings.push(rel + ': no provenance JSON lists this file'); return; }
    var actual = hashOf(rel);
    entries.forEach(function (e) {
      checked++;
      if (e.sha256 !== actual) errors.push(rel + ': SHA-256 ' + actual + ' does not match ' + e.sha256 + ' recorded in ' + e.json);
      if (e.verdict === 'FAIL') errors.push(rel + ': recorded gate verdict in ' + e.json + ' is FAIL');
    });
  });
  return { errors: errors, warnings: warnings, checked: checked };
}

function git(args) {
  var r = cp.spawnSync('git', args, { cwd: root, encoding: 'utf8', maxBuffer: 64 * 1024 * 1024 });
  return r.status === 0 ? r.stdout : null;
}
function resolveBase() {
  if (process.env.ART_PROVENANCE_BASE) { var b = git(['rev-parse', '--verify', process.env.ART_PROVENANCE_BASE + '^{commit}']); return b ? b.trim() : null; }
  if (process.env.GITHUB_EVENT_NAME === 'pull_request') {
    var parents = git(['rev-list', '--parents', '-n', '1', 'HEAD']);
    if (parents) { var p = parents.trim().split(/\s+/); if (p.length === 3) return p[1]; }
  }
  var refs = ['origin/main', 'main'];
  for (var i = 0; i < refs.length; i++) { var mb = git(['merge-base', 'HEAD', refs[i]]); if (mb) return mb.trim(); }
  return null;
}

function readProvenanceDocs() {
  var dir = path.join(root, PROV_DIR), docs = [], bad = [];
  if (!fs.existsSync(dir)) return { docs: docs, bad: bad };
  fs.readdirSync(dir).filter(function (f) { return PROV_FILE.test(f); }).sort().forEach(function (f) {
    var rel = PROV_DIR + '/' + f;
    try { docs.push({ name: rel, json: JSON.parse(fs.readFileSync(path.join(root, rel), 'utf8')) }); }
    catch (e) { bad.push(rel + ': invalid JSON (' + e.message + ')'); }
  });
  return { docs: docs, bad: bad };
}

function main() {
  var base = resolveBase();
  if (!base) { console.log('art-provenance: no diff base available (main, shallow clone or no git): skipped'); return 0; }
  var out = git(['diff', '--name-only', '--no-renames', '--diff-filter=AM', base]);
  if (out === null) { console.log('art-provenance: git diff unavailable: skipped'); return 0; }
  var changed = out.split('\n').filter(Boolean);
  var art = changed.filter(function (f) { return isArtPath(f) && fs.existsSync(path.join(root, f)); });
  var changedJson = changed.filter(function (f) { return f.indexOf(PROV_DIR + '/') === 0 && PROV_FILE.test(f); });
  if (!art.length && !changedJson.length) { console.log('art-provenance: no art or provenance JSON changed: skipped'); return 0; }

  var loaded = readProvenanceDocs(), errors = loaded.bad.slice();
  loaded.docs.forEach(function (d) { if (changedJson.indexOf(d.name) !== -1) errors = errors.concat(validate(d.json, d.name)); });
  var index = buildIndex(loaded.docs);
  /* Files named by a changed JSON are checked too, so a JSON-only change cannot record a wrong hash. */
  var toCheck = art.slice();
  loaded.docs.forEach(function (d) {
    if (changedJson.indexOf(d.name) === -1 || validate(d.json, d.name).length) return;
    d.json.files.forEach(function (f) { if (toCheck.indexOf(f.path) === -1 && fs.existsSync(path.join(root, f.path))) toCheck.push(f.path); else if (!fs.existsSync(path.join(root, f.path))) errors.push(d.name + ': ' + f.path + ' does not exist'); });
  });
  var res = checkArt(toCheck, index, function (rel) { return sha256File(path.join(root, rel)); });
  errors = errors.concat(res.errors);
  res.warnings.forEach(function (w) { console.log('warning: ' + w); });
  if (errors.length) { errors.forEach(function (e) { console.error('ERROR: ' + e); }); return 1; }
  console.log('art-provenance: ok (' + art.length + ' changed art file(s), ' + res.checked + ' hash(es) verified, ' + changedJson.length + ' JSON file(s) validated)');
  return 0;
}

module.exports = { isArtPath: isArtPath, validate: validate, buildIndex: buildIndex, checkArt: checkArt, sha256File: sha256File, FORMAT: FORMAT, ART_EXT: ART_EXT };
if (require.main === module) process.exit(main());
