'use strict';
/*
 * foundry-adapter-cli-1: Rathor.ai governance adapter + read-only audit bundle exporter.
 * Pilot-Ready Architecture; requires target Foundry tenant & Ontology mapping.
 * Zero dependencies (Node.js built-ins only). Offline. No Foundry credentials or API calls.
 */
var crypto = require('crypto');
var fs = require('fs');
var path = require('path');

var POLICY_VERSION = 'foundry-adapter-policy-1';
var BUNDLE_VERSION = '1';
var GENESIS_HASH = '0'.repeat(64);
var ADAPTER_NAME = 'rathor-governance-adapter';

var REQUIRED_FIELDS = ['request_id', 'actor', 'action', 'resource', 'jurisdiction', 'policy_checks'];
var KNOWN_FIELDS = REQUIRED_FIELDS.concat(['payload']);
var STRING_FIELDS = ['request_id', 'actor', 'action', 'resource', 'jurisdiction'];
var PROHIBITED_ACTIONS = [
  'disable_safety_interlock',
  'delete_audit_log',
  'export_personal_data_outside_canada',
  'override_human_review'
];
var CANADIAN_JURISDICTIONS = [
  'CA', 'CA-AB', 'CA-BC', 'CA-MB', 'CA-NB', 'CA-NL', 'CA-NS', 'CA-NT', 'CA-NU', 'CA-ON', 'CA-PE', 'CA-QC', 'CA-SK', 'CA-YT'
];

function isPlainObject(v) {
  return v !== null && typeof v === 'object' && !Array.isArray(v);
}

/* Canonical JSON: object keys sorted, arrays in order, no whitespace. */
function canonical(value) {
  if (Array.isArray(value)) {
    return '[' + value.map(canonical).join(',') + ']';
  }
  if (isPlainObject(value)) {
    return '{' + Object.keys(value).sort().map(function (k) {
      return JSON.stringify(k) + ':' + canonical(value[k]);
    }).join(',') + '}';
  }
  if (value === undefined) return 'null';
  return JSON.stringify(value);
}

function sha256(text) {
  return crypto.createHash('sha256').update(text, 'utf8').digest('hex');
}

function without(obj, key) {
  var out = {};
  Object.keys(obj).forEach(function (k) { if (k !== key) out[k] = obj[k]; });
  return out;
}

function ruleRequiredFields(req) {
  if (!isPlainObject(req)) return { result: 'DENY', detail: 'request is not a JSON object' };
  var missing = REQUIRED_FIELDS.filter(function (f) { return !(f in req); });
  if (missing.length) return { result: 'DENY', detail: 'missing: ' + missing.join(', ') };
  var bad = STRING_FIELDS.filter(function (f) { return typeof req[f] !== 'string' || req[f].trim() === ''; });
  if (!isPlainObject(req.policy_checks)) bad.push('policy_checks');
  if (bad.length) return { result: 'DENY', detail: 'empty or wrong type: ' + bad.join(', ') };
  return { result: 'PASS', detail: 'all required fields present' };
}

function ruleSchema(req) {
  if (!isPlainObject(req)) return { result: 'DENY', detail: 'request is not a JSON object' };
  var unknown = Object.keys(req).filter(function (k) { return KNOWN_FIELDS.indexOf(k) === -1; }).sort();
  if (unknown.length) return { result: 'DENY', detail: 'unknown fields: ' + unknown.join(', ') };
  if ('payload' in req && !isPlainObject(req.payload)) return { result: 'DENY', detail: 'payload must be an object' };
  if ('policy_checks' in req && isPlainObject(req.policy_checks)) {
    var impact = req.policy_checks.impact;
    if (impact !== undefined && ['low', 'medium', 'high'].indexOf(impact) === -1) {
      return { result: 'DENY', detail: 'policy_checks.impact must be low, medium or high' };
    }
  }
  return { result: 'PASS', detail: 'fields match the request schema' };
}

function ruleProhibited(req) {
  var action = isPlainObject(req) && typeof req.action === 'string' ? req.action : null;
  if (action !== null && PROHIBITED_ACTIONS.indexOf(action) !== -1) {
    return { result: 'DENY', detail: 'action is prohibited: ' + action };
  }
  return { result: 'PASS', detail: 'action is not on the prohibited list' };
}

function ruleResidency(req) {
  var j = isPlainObject(req) && typeof req.jurisdiction === 'string' ? req.jurisdiction : null;
  if (j === null || CANADIAN_JURISDICTIONS.indexOf(j) === -1) {
    return { result: 'REVIEW', detail: 'jurisdiction is outside the Canadian residency set: ' + String(j) };
  }
  return { result: 'PASS', detail: 'jurisdiction is within the Canadian residency set: ' + j };
}

function ruleApproval(req) {
  var pc = isPlainObject(req) && isPlainObject(req.policy_checks) ? req.policy_checks : {};
  if (pc.impact === 'high') {
    if (typeof pc.approval_ref !== 'string' || pc.approval_ref.trim() === '') {
      return { result: 'REVIEW', detail: 'high-impact request has no recorded approval reference' };
    }
    return { result: 'PASS', detail: 'high-impact request carries approval reference ' + pc.approval_ref };
  }
  return { result: 'PASS', detail: 'impact is not high; no approval reference required' };
}

var RULES = [
  ['required_fields', ruleRequiredFields],
  ['schema_validation', ruleSchema],
  ['prohibited_action', ruleProhibited],
  ['jurisdiction_residency', ruleResidency],
  ['approval_threshold', ruleApproval]
];

function evaluate(req) {
  var trace = RULES.map(function (r) {
    var out = r[1](req);
    return { rule: r[0], result: out.result, detail: out.detail };
  });
  var decision = 'ALLOW';
  if (trace.some(function (t) { return t.result === 'DENY'; })) decision = 'DENY';
  else if (trace.some(function (t) { return t.result === 'REVIEW'; })) decision = 'REVIEW';
  var record = {
    request_id: isPlainObject(req) && typeof req.request_id === 'string' ? req.request_id : null,
    decision: decision,
    policy_version: POLICY_VERSION,
    trace: trace,
    input_sha256: sha256(canonical(req === undefined ? null : req))
  };
  record.decision_sha256 = sha256(canonical(record));
  return record;
}

function makeEvent(seq, prevHash, record) {
  var ev = {
    seq: seq,
    prev_hash: prevHash,
    request_id: record.request_id,
    input_sha256: record.input_sha256,
    decision: record.decision,
    decision_sha256: record.decision_sha256,
    decision_record: record
  };
  ev.event_hash = sha256(canonical(ev));
  return ev;
}

/* Build ledger text + manifest object from a list of requests. Pure and deterministic. */
function buildBundle(requests) {
  var prev = GENESIS_HASH;
  var lines = requests.map(function (req, i) {
    var ev = makeEvent(i + 1, prev, evaluate(req));
    prev = ev.event_hash;
    return canonical(ev);
  });
  var eventsText = lines.length ? lines.join('\n') + '\n' : '';
  var manifest = {
    bundle_version: BUNDLE_VERSION,
    record_count: lines.length,
    genesis_hash: GENESIS_HASH,
    head_hash: prev,
    events_sha256: sha256(eventsText),
    policy_version: POLICY_VERSION
  };
  return { eventsText: eventsText, manifest: manifest };
}

function writeBundle(requests, outDir) {
  var b = buildBundle(requests);
  fs.mkdirSync(outDir, { recursive: true });
  fs.writeFileSync(path.join(outDir, 'events.jsonl'), b.eventsText);
  fs.writeFileSync(path.join(outDir, 'manifest.json'), JSON.stringify(b.manifest, null, 2) + '\n');
  return b;
}

function readBundleDir(dir) {
  return {
    eventsText: fs.readFileSync(path.join(dir, 'events.jsonl'), 'utf8'),
    manifest: JSON.parse(fs.readFileSync(path.join(dir, 'manifest.json'), 'utf8'))
  };
}

var HEX64 = /^[0-9a-f]{64}$/;

/* Verify ledger text against a manifest. Returns { valid, record_count, head_hash, problems }. */
function verifyBundle(eventsText, manifest) {
  var problems = [];
  function problem(line, field, msg) { problems.push({ line: line, field: field, problem: msg }); }

  if (!isPlainObject(manifest)) {
    problem(null, 'manifest', 'manifest is not a JSON object');
    manifest = {};
  }
  var actualEventsSha = sha256(eventsText);
  if (manifest.events_sha256 !== actualEventsSha) {
    problem(null, 'events_sha256', 'manifest events_sha256 does not match events.jsonl bytes');
  }
  if (manifest.genesis_hash !== GENESIS_HASH) problem(null, 'genesis_hash', 'genesis_hash is not 64 zeros');
  if (manifest.policy_version !== POLICY_VERSION) problem(null, 'policy_version', 'unexpected policy_version: ' + String(manifest.policy_version));

  var rawLines = eventsText.split('\n');
  if (rawLines.length && rawLines[rawLines.length - 1] === '') rawLines.pop();
  var prev = GENESIS_HASH;
  rawLines.forEach(function (line, idx) {
    var n = idx + 1;
    var ev;
    try { ev = JSON.parse(line); } catch (e) { problem(n, 'line', 'line is not valid JSON'); prev = null; return; }
    if (!isPlainObject(ev)) { problem(n, 'line', 'line is not a JSON object'); prev = null; return; }
    if (ev.seq !== n) problem(n, 'seq', 'expected seq ' + n + ', found ' + String(ev.seq));
    if (prev !== null && ev.prev_hash !== prev) problem(n, 'prev_hash', 'prev_hash does not match the previous line event_hash');
    var recomputed = sha256(canonical(without(ev, 'event_hash')));
    if (ev.event_hash !== recomputed) problem(n, 'event_hash', 'event_hash does not match the recomputed hash of this line');
    var rec = ev.decision_record;
    if (!isPlainObject(rec)) {
      problem(n, 'decision_record', 'decision_record missing');
    } else {
      var recHash = sha256(canonical(without(rec, 'decision_sha256')));
      if (rec.decision_sha256 !== recHash) problem(n, 'decision_record.decision_sha256', 'decision_sha256 does not match the decision record');
      if (ev.decision_sha256 !== rec.decision_sha256) problem(n, 'decision_sha256', 'decision_sha256 differs from decision_record');
      if (ev.input_sha256 !== rec.input_sha256) problem(n, 'input_sha256', 'input_sha256 differs from decision_record');
      if (ev.decision !== rec.decision) problem(n, 'decision', 'decision differs from decision_record');
      if (ev.request_id !== rec.request_id) problem(n, 'request_id', 'request_id differs from decision_record');
    }
    if (typeof ev.event_hash === 'string' && HEX64.test(ev.event_hash)) prev = ev.event_hash; else prev = null;
  });

  if (manifest.record_count !== rawLines.length) {
    problem(null, 'record_count', 'manifest record_count ' + String(manifest.record_count) + ' but ledger has ' + rawLines.length + ' lines');
  }
  var head = rawLines.length ? prev : GENESIS_HASH;
  if (head === null || manifest.head_hash !== head) {
    problem(null, 'head_hash', 'manifest head_hash does not match the last verified event_hash');
  }
  return { valid: problems.length === 0, record_count: rawLines.length, head_hash: head, problems: problems };
}

module.exports = {
  POLICY_VERSION: POLICY_VERSION,
  BUNDLE_VERSION: BUNDLE_VERSION,
  GENESIS_HASH: GENESIS_HASH,
  ADAPTER_NAME: ADAPTER_NAME,
  canonical: canonical,
  sha256: sha256,
  evaluate: evaluate,
  buildBundle: buildBundle,
  writeBundle: writeBundle,
  readBundleDir: readBundleDir,
  verifyBundle: verifyBundle
};
