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

var SUPPORTED_BUNDLE_VERSIONS = [BUNDLE_VERSION];
var POLICY_DIR = path.join(__dirname, 'policies');
var POLICY_PACK_FORMAT = 'rathor-policy-pack-1';
var DEFAULT_POLICY_PACK = 'default-governance';
var BUILTIN_NAME = /^[a-z0-9][a-z0-9-]{0,63}$/;
var SIGNATURE_FILE = 'signature.json';
var IMPACTS = ['low', 'medium', 'high'];

/* The built-in default policy: exactly the foundry-adapter-policy-1 ruleset. */
var DEFAULT_POLICY = Object.freeze({
  name: DEFAULT_POLICY_PACK,
  policy_version: POLICY_VERSION,
  prohibited_actions: PROHIBITED_ACTIONS.slice(),
  allowed_jurisdictions: CANADIAN_JURISDICTIONS.slice(),
  outside_result: 'REVIEW',
  impacts_requiring_approval: ['high']
});

function policyError(msg) {
  var e = new Error(msg);
  e.code = 'POLICY_PACK_INVALID';
  return e;
}

function stringList(v, field, allowedValues) {
  if (!Array.isArray(v) || v.length === 0) throw policyError(field + ' must be a non-empty array');
  v.forEach(function (x) {
    if (typeof x !== 'string' || x.trim() === '') throw policyError(field + ' must contain only non-empty strings');
    if (allowedValues && allowedValues.indexOf(x) === -1) throw policyError(field + ' has unknown value: ' + x);
  });
  if (new Set(v).size !== v.length) throw policyError(field + ' has duplicate entries');
  return v.slice();
}

function onlyKeys(obj, allowed, where) {
  var extra = Object.keys(obj).filter(function (k) { return allowed.indexOf(k) === -1; }).sort();
  if (extra.length) throw policyError(where + ' has unknown fields: ' + extra.join(', '));
}

/* Validate a parsed policy pack object. Throws (fail-closed) on any problem. */
function validatePolicyPack(pack, label) {
  label = label || 'policy pack';
  if (!isPlainObject(pack)) throw policyError(label + ' is not a JSON object');
  onlyKeys(pack, ['policy_pack_format', 'name', 'policy_version', 'description', 'prohibited_actions', 'residency', 'approval'], label);
  if (pack.policy_pack_format !== POLICY_PACK_FORMAT) throw policyError(label + ' policy_pack_format must be ' + POLICY_PACK_FORMAT);
  if (typeof pack.name !== 'string' || !BUILTIN_NAME.test(pack.name)) throw policyError(label + ' name must match ' + BUILTIN_NAME);
  if (typeof pack.policy_version !== 'string' || pack.policy_version.trim() === '') throw policyError(label + ' policy_version must be a non-empty string');
  if ('description' in pack && typeof pack.description !== 'string') throw policyError(label + ' description must be a string');
  if (!isPlainObject(pack.residency)) throw policyError(label + ' residency must be an object');
  onlyKeys(pack.residency, ['allowed_jurisdictions', 'outside_result'], label + ' residency');
  if (['REVIEW', 'DENY'].indexOf(pack.residency.outside_result) === -1) throw policyError(label + ' residency.outside_result must be REVIEW or DENY');
  if (!isPlainObject(pack.approval)) throw policyError(label + ' approval must be an object');
  onlyKeys(pack.approval, ['impacts_requiring_approval'], label + ' approval');
  return Object.freeze({
    name: pack.name,
    policy_version: pack.policy_version,
    prohibited_actions: stringList(pack.prohibited_actions, label + ' prohibited_actions'),
    allowed_jurisdictions: stringList(pack.residency.allowed_jurisdictions, label + ' residency.allowed_jurisdictions'),
    outside_result: pack.residency.outside_result,
    impacts_requiring_approval: stringList(pack.approval.impacts_requiring_approval, label + ' approval.impacts_requiring_approval', IMPACTS)
  });
}

function readPolicyFile(file, label) {
  var text;
  try { text = fs.readFileSync(file, 'utf8'); } catch (e) { throw policyError('cannot read ' + label + ': ' + e.code); }
  var pack;
  try { pack = JSON.parse(text); } catch (e) { throw policyError(label + ' is not valid JSON'); }
  return validatePolicyPack(pack, label);
}

function listPolicyPacks() {
  if (!fs.existsSync(POLICY_DIR)) return [];
  return fs.readdirSync(POLICY_DIR).filter(function (f) { return f.endsWith('.json'); }).map(function (f) {
    return f.slice(0, -5);
  }).filter(function (n) { return BUILTIN_NAME.test(n); }).sort().map(function (n) {
    var p = readPolicyFile(path.join(POLICY_DIR, n + '.json'), 'built-in policy pack ' + n);
    return { name: n, policy_version: p.policy_version };
  });
}

/* Load a built-in pack by name (e.g. "canadian-residency") or a JSON file path.
   null/undefined returns the built-in default policy. Throws on any problem (fail-closed). */
function loadPolicyPack(policyRef) {
  if (policyRef === undefined || policyRef === null || policyRef === '') return DEFAULT_POLICY;
  if (typeof policyRef !== 'string') throw policyError('policy reference must be a string');
  if (policyRef.indexOf('..') !== -1 || policyRef.indexOf('\0') !== -1) {
    throw policyError('policy reference must not contain ".." (path traversal rejected): ' + policyRef);
  }
  var looksLikePath = policyRef.indexOf('/') !== -1 || policyRef.indexOf('\\') !== -1 || /\.json$/i.test(policyRef);
  if (!looksLikePath) {
    if (!BUILTIN_NAME.test(policyRef)) throw policyError('invalid built-in policy pack name: ' + policyRef);
    var file = path.join(POLICY_DIR, policyRef + '.json');
    if (path.dirname(file) !== POLICY_DIR) throw policyError('policy pack name escapes the policies directory');
    if (!fs.existsSync(file)) {
      throw policyError('unknown policy pack: ' + policyRef + ' (built-in packs: ' + listPolicyPacks().map(function (p) { return p.name; }).join(', ') + ')');
    }
    return readPolicyFile(file, 'built-in policy pack ' + policyRef);
  }
  return readPolicyFile(path.resolve(policyRef), 'policy file ' + policyRef);
}

/* Known policy versions: default plus every built-in pack. Custom packs add theirs via verify options. */
function knownPolicyVersions() {
  var v = [POLICY_VERSION];
  listPolicyPacks().forEach(function (p) { if (v.indexOf(p.policy_version) === -1) v.push(p.policy_version); });
  return v;
}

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

function ruleProhibited(req, policy) {
  var action = isPlainObject(req) && typeof req.action === 'string' ? req.action : null;
  if (action !== null && policy.prohibited_actions.indexOf(action) !== -1) {
    return { result: 'DENY', detail: 'action is prohibited: ' + action };
  }
  return { result: 'PASS', detail: 'action is not on the prohibited list' };
}

function ruleResidency(req, policy) {
  var j = isPlainObject(req) && typeof req.jurisdiction === 'string' ? req.jurisdiction : null;
  if (j === null || policy.allowed_jurisdictions.indexOf(j) === -1) {
    return { result: policy.outside_result, detail: 'jurisdiction is outside the Canadian residency set: ' + String(j) };
  }
  return { result: 'PASS', detail: 'jurisdiction is within the Canadian residency set: ' + j };
}

function ruleApproval(req, policy) {
  var pc = isPlainObject(req) && isPlainObject(req.policy_checks) ? req.policy_checks : {};
  var impacts = policy.impacts_requiring_approval;
  if (impacts.indexOf(pc.impact) !== -1) {
    if (typeof pc.approval_ref !== 'string' || pc.approval_ref.trim() === '') {
      return { result: 'REVIEW', detail: pc.impact + '-impact request has no recorded approval reference' };
    }
    return { result: 'PASS', detail: pc.impact + '-impact request carries approval reference ' + pc.approval_ref };
  }
  if (impacts.length === 1 && impacts[0] === 'high') return { result: 'PASS', detail: 'impact is not high; no approval reference required' };
  return { result: 'PASS', detail: 'impact does not require an approval reference under this policy (' + impacts.join(', ') + ')' };
}

var RULES = [
  ['required_fields', ruleRequiredFields],
  ['schema_validation', ruleSchema],
  ['prohibited_action', ruleProhibited],
  ['jurisdiction_residency', ruleResidency],
  ['approval_threshold', ruleApproval]
];

function evaluate(req, policy) {
  policy = policy || DEFAULT_POLICY;
  var trace = RULES.map(function (r) {
    var out = r[1](req, policy);
    return { rule: r[0], result: out.result, detail: out.detail };
  });
  var decision = 'ALLOW';
  if (trace.some(function (t) { return t.result === 'DENY'; })) decision = 'DENY';
  else if (trace.some(function (t) { return t.result === 'REVIEW'; })) decision = 'REVIEW';
  var record = {
    request_id: isPlainObject(req) && typeof req.request_id === 'string' ? req.request_id : null,
    decision: decision,
    policy_version: policy.policy_version,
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
function buildBundle(requests, policy) {
  policy = policy || DEFAULT_POLICY;
  var prev = GENESIS_HASH;
  var lines = requests.map(function (req, i) {
    var ev = makeEvent(i + 1, prev, evaluate(req, policy));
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
    policy_version: policy.policy_version
  };
  return { eventsText: eventsText, manifest: manifest };
}

function writeBundle(requests, outDir, policy) {
  var b = buildBundle(requests, policy);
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
/* options (optional): { policyVersions: [extra accepted policy_version strings] } */
function verifyBundle(eventsText, manifest, options) {
  options = options || {};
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
  if (!('bundle_version' in manifest)) problem(null, 'bundle_version', 'bundle_version is missing');
  else if (SUPPORTED_BUNDLE_VERSIONS.indexOf(manifest.bundle_version) === -1) {
    problem(null, 'bundle_version', 'unsupported bundle_version: ' + JSON.stringify(manifest.bundle_version) + ' (supported: ' + SUPPORTED_BUNDLE_VERSIONS.join(', ') + ')');
  }
  if (manifest.genesis_hash !== GENESIS_HASH) problem(null, 'genesis_hash', 'genesis_hash is not 64 zeros');
  var accepted = knownPolicyVersions().concat(options.policyVersions || []);
  if (accepted.indexOf(manifest.policy_version) === -1) problem(null, 'policy_version', 'unexpected policy_version: ' + String(manifest.policy_version));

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


/* ---------- Customer-keyed Ed25519 bundle signatures (optional) ----------
 * Keys are supplied by the caller as PEM file paths and are held and managed
 * solely by the operator/customer. Signing gives cryptographic integrity and
 * key-holder attestation, not compliance certification. Key material is never
 * logged or written into a bundle.
 */
function keyError(msg) {
  var e = new Error(msg);
  e.code = 'KEY_ERROR';
  return e;
}

function publicKeyFingerprint(publicKey) {
  var der = publicKey.export({ type: 'spki', format: 'der' });
  return crypto.createHash('sha256').update(der).digest('hex');
}

/* Deterministic bytes signed: canonical JSON of the manifest fields that bind the bundle. */
/* eventsText (optional): when given, events_sha256 is recomputed from the actual
   events.jsonl bytes, so a changed ledger breaks the signature even if manifest.json is untouched. */
function signedPayload(manifest, eventsText) {
  if (!isPlainObject(manifest)) throw keyError('manifest is not a JSON object');
  return Buffer.from(canonical({
    bundle_version: manifest.bundle_version,
    policy_version: manifest.policy_version,
    record_count: manifest.record_count,
    genesis_hash: manifest.genesis_hash,
    head_hash: manifest.head_hash,
    events_sha256: eventsText === undefined ? manifest.events_sha256 : sha256(eventsText)
  }), 'utf8');
}

function loadPrivateKey(keyPath) {
  var st;
  try { st = fs.statSync(keyPath); } catch (e) { throw keyError('cannot read private key file ' + keyPath + ': ' + e.code); }
  if (!st.isFile()) throw keyError('private key path is not a regular file: ' + keyPath);
  if (process.platform !== 'win32' && (st.mode & 0o077) !== 0) {
    throw keyError('Refusing private key with loose permissions (' + (st.mode & 0o777).toString(8) + '); run chmod 600 ' + keyPath);
  }
  var pem;
  try { pem = fs.readFileSync(keyPath); } catch (e) { throw keyError('cannot read private key file ' + keyPath + ': ' + e.code); }
  var key;
  try { key = crypto.createPrivateKey(pem); } catch (e) { throw keyError('private key file is not a readable PEM private key'); }
  finally { pem = null; }
  if (key.asymmetricKeyType !== 'ed25519') throw keyError('private key must be Ed25519, found ' + String(key.asymmetricKeyType));
  return key;
}

function checkPrivateKey(keyPath) { loadPrivateKey(keyPath); return true; }

function loadPublicKey(keyPath) {
  var pem;
  try { pem = fs.readFileSync(keyPath); } catch (e) { throw keyError('cannot read public key file ' + keyPath + ': ' + e.code); }
  var key;
  try { key = crypto.createPublicKey(pem); } catch (e) {
    try { key = crypto.createPublicKey(crypto.createPrivateKey(pem)); } catch (e2) { throw keyError('public key file is not a readable PEM public key'); }
    throw keyError('--verify-key must be a public key, not a private key');
  }
  if (key.asymmetricKeyType !== 'ed25519') throw keyError('public key must be Ed25519, found ' + String(key.asymmetricKeyType));
  return key;
}

/* Sign a written bundle's manifest. Writes <dir>/signature.json. Returns the signature object. */
function signBundle(dir, privateKeyPath) {
  var key = loadPrivateKey(privateKeyPath);
  var manifest = JSON.parse(fs.readFileSync(path.join(dir, 'manifest.json'), 'utf8'));
  var payload = signedPayload(manifest, fs.readFileSync(path.join(dir, 'events.jsonl'), 'utf8'));
  var pub = crypto.createPublicKey(key);
  var sig = {
    algorithm: 'ed25519',
    public_key_sha256: publicKeyFingerprint(pub),
    signed_payload_sha256: crypto.createHash('sha256').update(payload).digest('hex'),
    signature_base64: crypto.sign(null, payload, key).toString('base64')
  };
  fs.writeFileSync(path.join(dir, SIGNATURE_FILE), JSON.stringify(sig, null, 2) + '\n');
  return sig;
}

/* Check signature.json in dir against the manifest. options: { verifyKey, requireSignature }.
   Returns { checked, valid, problems: [{field, problem}] }. */
function verifySignature(dir, manifest, options) {
  options = options || {};
  var problems = [];
  function problem(field, msg) { problems.push({ field: field, problem: msg }); }
  var sigPath = path.join(dir, SIGNATURE_FILE);
  var present = fs.existsSync(sigPath);
  if (!present && !options.requireSignature) return { checked: false, valid: true, problems: [] };
  if (!present) {
    problem(SIGNATURE_FILE, '--require-signature is set but the bundle has no signature.json');
    return { checked: true, valid: false, problems: problems };
  }
  if (!options.verifyKey) {
    problem('--verify-key', present && options.requireSignature
      ? '--require-signature is set but no --verify-key was supplied'
      : 'bundle has signature.json but no --verify-key was supplied');
    return { checked: true, valid: false, problems: problems };
  }
  var sig;
  try { sig = JSON.parse(fs.readFileSync(sigPath, 'utf8')); } catch (e) {
    problem(SIGNATURE_FILE, 'signature.json is not valid JSON');
    return { checked: true, valid: false, problems: problems };
  }
  if (!isPlainObject(sig)) {
    problem(SIGNATURE_FILE, 'signature.json is not a JSON object');
    return { checked: true, valid: false, problems: problems };
  }
  var pub;
  try { pub = loadPublicKey(options.verifyKey); } catch (e) {
    problem('--verify-key', e.message);
    return { checked: true, valid: false, problems: problems };
  }
  if (sig.algorithm !== 'ed25519') problem('algorithm', 'unsupported signature algorithm: ' + String(sig.algorithm));
  var fp = publicKeyFingerprint(pub);
  if (sig.public_key_sha256 !== fp) problem('public_key_sha256', 'signature public_key_sha256 does not match the supplied --verify-key');
  var payload;
  var eventsText;
  try { eventsText = fs.readFileSync(path.join(dir, 'events.jsonl'), 'utf8'); } catch (e) {
    problem('events.jsonl', 'cannot read events.jsonl to recompute the signed payload');
    return { checked: true, valid: false, problems: problems };
  }
  try { payload = signedPayload(manifest, eventsText); } catch (e) { problem('manifest', e.message); return { checked: true, valid: false, problems: problems }; }
  var payloadSha = crypto.createHash('sha256').update(payload).digest('hex');
  if (sig.signed_payload_sha256 !== payloadSha) problem('signed_payload_sha256', 'signed_payload_sha256 does not match the payload recomputed from manifest.json');
  var sigBytes = null;
  if (typeof sig.signature_base64 !== 'string' || !/^[A-Za-z0-9+/]+={0,2}$/.test(sig.signature_base64)) {
    problem('signature_base64', 'signature_base64 is missing or not base64');
  } else {
    sigBytes = Buffer.from(sig.signature_base64, 'base64');
    if (sigBytes.length !== 64) problem('signature_base64', 'signature is not 64 bytes');
  }
  if (sigBytes && sigBytes.length === 64) {
    var okSig = false;
    try { okSig = crypto.verify(null, payload, pub, sigBytes); } catch (e) { okSig = false; }
    if (!okSig) problem('signature_base64', 'Ed25519 signature does not verify against the recomputed payload and --verify-key');
  }
  return { checked: true, valid: problems.length === 0, problems: problems, public_key_sha256: fp };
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
  verifyBundle: verifyBundle,
  SUPPORTED_BUNDLE_VERSIONS: SUPPORTED_BUNDLE_VERSIONS,
  DEFAULT_POLICY: DEFAULT_POLICY,
  SIGNATURE_FILE: SIGNATURE_FILE,
  loadPolicyPack: loadPolicyPack,
  listPolicyPacks: listPolicyPacks,
  validatePolicyPack: validatePolicyPack,
  knownPolicyVersions: knownPolicyVersions,
  signedPayload: signedPayload,
  signBundle: signBundle,
  checkPrivateKey: checkPrivateKey,
  verifySignature: verifySignature,
  publicKeyFingerprint: publicKeyFingerprint
};
