#!/usr/bin/env node
/* rathor-mcp-stdio-1: zero-dependency tests for the Rathor.ai stdio MCP server.
   Ephemeral Ed25519 keys are generated in the OS temp dir only (mode 0600) and removed afterwards. */
'use strict';
var assert = require('assert');
var crypto = require('crypto');
var fs = require('fs');
var os = require('os');
var path = require('path');
var cp = require('child_process');

var serverPath = path.join(__dirname, 'server.js');
var server = require(serverPath);
var lib = require(path.join(__dirname, '..', 'foundry-adapter', 'lib.js'));
var fixtures = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'foundry-adapter', 'fixtures', 'sample-requests.json'), 'utf8')).requests;
var tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'rathor-mcp-test-'));
var checks = 0;
function ok(cond, msg) { assert(cond, msg); checks++; }

var savedRoot = process.env.RATHOR_MCP_ALLOW_ROOT;
delete process.env.RATHOR_MCP_ALLOW_ROOT;

var nextId = 0;
function call(method, params) {
  var msg = { jsonrpc: '2.0', id: ++nextId, method: method };
  if (params !== undefined) msg.params = params;
  return server.handleMessage(msg);
}
function tool(name, args) {
  var r = call('tools/call', { name: name, arguments: args });
  assert(r && r.result && Array.isArray(r.result.content), 'tools/call ' + name + ' returned a tool result: ' + JSON.stringify(r));
  return { isError: r.result.isError, body: JSON.parse(r.result.content[0].text), type: r.result.content[0].type };
}
function makeKey(name) {
  var kp = crypto.generateKeyPairSync('ed25519');
  var priv = path.join(tmp, name + '.priv.pem');
  var pub = path.join(tmp, name + '.pub.pem');
  fs.writeFileSync(priv, kp.privateKey.export({ type: 'pkcs8', format: 'pem' }), { mode: 0o600 });
  fs.chmodSync(priv, 0o600);
  fs.writeFileSync(pub, kp.publicKey.export({ type: 'spki', format: 'pem' }));
  return { priv: priv, pub: pub, kp: kp };
}
function copyDir(src, dst) {
  fs.mkdirSync(dst, { recursive: true });
  fs.readdirSync(src).forEach(function (f) { fs.copyFileSync(path.join(src, f), path.join(dst, f)); });
}

/* ---------- Protocol ---------- */
var init = call('initialize', { protocolVersion: '2024-11-05', capabilities: {}, clientInfo: { name: 't', version: '0' } });
ok(init.result.protocolVersion === '2024-11-05', 'initialize echoes 2024-11-05');
ok(init.result.serverInfo.name === 'rathor-mcp' && init.result.serverInfo.version === '0.1.0', 'serverInfo');
ok(init.result.capabilities && init.result.capabilities.tools && typeof init.result.capabilities.tools === 'object', 'tools capability');
ok(init.jsonrpc === '2.0' && init.id === nextId, 'initialize response envelope');
ok(call('initialize', { protocolVersion: '1999-01-01' }).result.protocolVersion === '2024-11-05', 'unsupported protocol falls back to 2024-11-05');
ok(server.handleMessage({ jsonrpc: '2.0', method: 'notifications/initialized' }) === null, 'notifications/initialized gets no response');
ok(server.handleMessage({ jsonrpc: '2.0', method: 'notifications/cancelled', params: { requestId: 1 } }) === null, 'other notifications get no response');
var ping = call('ping');
ok(ping.result && Object.keys(ping.result).length === 0, 'ping returns {}');
var list = call('tools/list');
var names = list.result.tools.map(function (t) { return t.name; }).sort();
ok(JSON.stringify(names) === JSON.stringify(['rathor_evaluate_action', 'rathor_list_policies', 'rathor_replay_demo', 'rathor_verify_audit_bundle']), 'tools/list returns 4 tools: ' + names);
list.result.tools.forEach(function (t) {
  ok(t.inputSchema && t.inputSchema.type === 'object' && typeof t.description === 'string', t.name + ' has description and object inputSchema');
});
ok(call('no/such/method').error.code === -32601, 'unknown method -> -32601');
ok(server.handleMessage('{not json').error.code === -32700, 'malformed JSON -> -32700');
ok(server.handleMessage('[1,2]').error.code === -32600, 'batch array -> -32600');
ok(server.handleMessage('"str"').error.code === -32600, 'non-object -> -32600');
ok(server.handleMessage({ id: 1, method: 'ping' }).error.code === -32600, 'missing jsonrpc -> -32600');
ok(server.handleMessage({ jsonrpc: '2.0', id: {}, method: 'ping' }).error.code === -32600, 'object id -> -32600');
ok(call('tools/call', {}).error.code === -32602, 'tools/call without name -> -32602');
ok(call('tools/call', { name: 'nope' }).error.code === -32602, 'unknown tool -> -32602');
ok(call('tools/call', { name: 'rathor_list_policies', arguments: [] }).error.code === -32602, 'array arguments -> -32602');
ok(call('tools/list', 'bad').error.code === -32602, 'non-object tools/list params -> -32602');

/* ---------- Policies ---------- */
var lp = tool('rathor_list_policies', {});
ok(!lp.isError && lp.type === 'text', 'list policies ok');
var packNames = lp.body.policies.map(function (p) { return p.name; }).sort();
ok(JSON.stringify(packNames) === JSON.stringify(['canadian-residency', 'default-governance', 'strict-safety']), 'all 3 packs listed: ' + packNames);
lp.body.policies.forEach(function (p) {
  ok(typeof p.description === 'string' && p.description.length > 0 && p.rule_count === 5, p.name + ' has description and rule count');
});
ok(tool('rathor_list_policies', { x: 1 }).isError, 'list policies rejects unknown args');

/* ---------- Evaluate ---------- */
var allowReq = fixtures[0], reviewReq = fixtures[1], denyReq = fixtures[2];
var ev = tool('rathor_evaluate_action', { action: allowReq });
ok(!ev.isError && ev.body.decision === 'ALLOW' && ev.body.policy === 'default-governance', 'default allow: ' + JSON.stringify(ev.body.decision));
ok(/^[0-9a-f]{64}$/.test(ev.body.input_sha256) && /^[0-9a-f]{64}$/.test(ev.body.decision_sha256), 'canonical hashes returned');
ok(ev.body.decision_sha256 === lib.evaluate(allowReq).decision_sha256, 'decision hash matches lib');
ok(Array.isArray(ev.body.matched_rules) && ev.body.matched_rules.length === 0 && ev.body.trace.length === 5, 'allow has no matched (non-PASS) rules');
ev = tool('rathor_evaluate_action', { action: reviewReq, policy: 'default-governance' });
ok(ev.body.decision === 'REVIEW' && ev.body.matched_rules.some(function (r) { return r.rule === 'approval_threshold'; }), 'default review (escalate) on high impact without approval');
ev = tool('rathor_evaluate_action', { action: denyReq });
ok(ev.body.decision === 'DENY' && ev.body.matched_rules.some(function (r) { return r.rule === 'prohibited_action'; }), 'default deny on prohibited action');
var outside = Object.assign({}, allowReq, { jurisdiction: 'US-NY' });
ok(tool('rathor_evaluate_action', { action: outside }).body.decision === 'REVIEW', 'default: outside jurisdiction -> REVIEW');
ok(tool('rathor_evaluate_action', { action: outside, policy: 'canadian-residency' }).body.decision === 'DENY', 'canadian-residency: outside jurisdiction -> DENY');
ok(tool('rathor_evaluate_action', { action: allowReq, policy: 'canadian-residency' }).body.decision === 'ALLOW', 'canadian-residency allow');
var medReq = Object.assign({}, allowReq, { policy_checks: { impact: 'medium', approval_ref: null, data_classification: 'operational' } });
ok(tool('rathor_evaluate_action', { action: medReq, policy: 'default-governance' }).body.decision === 'ALLOW', 'default: medium impact allowed');
ok(tool('rathor_evaluate_action', { action: medReq, policy: 'strict-safety' }).body.decision === 'REVIEW', 'strict-safety: medium impact -> REVIEW');
var monReq = Object.assign({}, allowReq, { action: 'disable_monitoring' });
ok(tool('rathor_evaluate_action', { action: monReq, policy: 'strict-safety' }).body.decision === 'DENY', 'strict-safety: disable_monitoring -> DENY');
ok(tool('rathor_evaluate_action', { action: monReq, policy: 'canadian-residency' }).body.decision === 'ALLOW', 'canadian-residency: disable_monitoring not prohibited');
ok(tool('rathor_evaluate_action', { action: reviewReq, policy: 'strict-safety' }).body.decision === 'REVIEW', 'strict-safety review');
['default-governance', 'canadian-residency', 'strict-safety'].forEach(function (p) {
  var r = tool('rathor_evaluate_action', { action: denyReq, policy: p });
  ok(!r.isError && r.body.decision === 'DENY' && r.body.policy === p, p + ' denies prohibited action');
});
['../default-governance', '..', 'policies/default-governance', '/etc/passwd', 'default-governance.json', '..\\x', 'no-such-pack', 'Default-Governance'].forEach(function (p) {
  var r = tool('rathor_evaluate_action', { action: allowReq, policy: p });
  ok(r.isError && /policy/.test(r.body.error), 'policy rejected: ' + JSON.stringify(p));
});
ok(tool('rathor_evaluate_action', { action: allowReq, policy: 5 }).isError, 'non-string policy rejected');
ok(tool('rathor_evaluate_action', {}).isError, 'missing action rejected');
ok(tool('rathor_evaluate_action', { action: 'str' }).isError, 'non-object action rejected');
ok(tool('rathor_evaluate_action', { action: { request_id: 'x' } }).body.decision === 'DENY', 'malformed request is DENY (fail closed), not a crash');

/* ---------- Replay demo ---------- */
var rp = tool('rathor_replay_demo', {});
ok(!rp.isError && rp.body.head_hash === 'ad48534d9f00cca66c168c07d990890b72bc893282f0f0996ae30d11ea515171', 'replay default head hash: ' + rp.body.head_hash);
ok(rp.body.event_count === 3 && rp.body.deterministic && rp.body.verified && rp.body.ok, 'replay 3 events, deterministic, verified');
ok(rp.body.decision_counts.ALLOW === 1 && rp.body.decision_counts.REVIEW === 1 && rp.body.decision_counts.DENY === 1, 'replay decision counts: ' + JSON.stringify(rp.body.decision_counts));
ok(rp.body.policy === 'default-governance', 'replay default policy');
var rp2 = tool('rathor_replay_demo', { policy: 'strict-safety' });
ok(!rp2.isError && rp2.body.policy === 'strict-safety' && rp2.body.head_hash !== rp.body.head_hash && /^[0-9a-f]{64}$/.test(rp2.body.head_hash), 'replay strict-safety differs deterministically');
ok(tool('rathor_replay_demo', { policy: 'strict-safety' }).body.head_hash === rp2.body.head_hash, 'replay strict-safety repeatable');
ok(tool('rathor_replay_demo', { policy: '../x' }).isError, 'replay traversal policy rejected');
var leftovers = fs.readdirSync(os.tmpdir()).filter(function (f) { return f.indexOf('rathor-mcp-replay-') === 0; });
ok(leftovers.length === 0, 'replay temp dirs cleaned up: ' + leftovers.length);

/* ---------- Verify audit bundle ---------- */
var key = makeKey('k1');
var other = makeKey('k2');
var unsignedDir = path.join(tmp, 'unsigned');
lib.writeBundle(fixtures, unsignedDir);
var signedDir = path.join(tmp, 'signed');
lib.writeBundle(fixtures, signedDir);
lib.signBundle(signedDir, key.priv);

var v = tool('rathor_verify_audit_bundle', { bundle_dir: unsignedDir });
ok(!v.isError && v.body.valid === true && v.body.record_count === 3 && v.body.head_hash === rp.body.head_hash, 'valid unsigned bundle: ' + JSON.stringify(v.body.problems));
ok(v.body.signature.present === false && v.body.signature.checked === false, 'unsigned bundle signature not checked');
v = tool('rathor_verify_audit_bundle', { bundle_dir: signedDir, verify_key_path: key.pub, require_signature: true });
ok(!v.isError && v.body.valid === true && v.body.signature.valid === true, 'valid signed bundle with require_signature: ' + JSON.stringify(v.body));
v = tool('rathor_verify_audit_bundle', { bundle_dir: signedDir, verify_key_path: key.pub });
ok(!v.isError && v.body.valid === true, 'valid signed bundle without require flag');
v = tool('rathor_verify_audit_bundle', { bundle_dir: signedDir, verify_key_path: other.pub });
ok(!v.isError && v.body.valid === false, 'wrong public key fails closed');

var tamperedDir = path.join(tmp, 'tampered');
copyDir(unsignedDir, tamperedDir);
var lines = fs.readFileSync(path.join(tamperedDir, 'events.jsonl'), 'utf8').split('\n');
var ev1 = JSON.parse(lines[1]);
ev1.decision = ev1.decision === 'ALLOW' ? 'DENY' : 'ALLOW';
lines[1] = lib.canonical(ev1);
fs.writeFileSync(path.join(tamperedDir, 'events.jsonl'), lines.join('\n'));
v = tool('rathor_verify_audit_bundle', { bundle_dir: tamperedDir });
ok(!v.isError && v.body.valid === false && v.body.problems.length > 0, 'tampered bundle fails closed');

var tamperedSigned = path.join(tmp, 'tampered-signed');
copyDir(signedDir, tamperedSigned);
var m = JSON.parse(fs.readFileSync(path.join(tamperedSigned, 'manifest.json'), 'utf8'));
fs.writeFileSync(path.join(tamperedSigned, 'manifest.json'), JSON.stringify(m));
// change ledger and keep signature: signature must fail
fs.writeFileSync(path.join(tamperedSigned, 'events.jsonl'), lines.join('\n'));
v = tool('rathor_verify_audit_bundle', { bundle_dir: tamperedSigned, verify_key_path: key.pub, require_signature: true });
ok(!v.isError && v.body.valid === false, 'tampered signed bundle fails closed');

v = tool('rathor_verify_audit_bundle', { bundle_dir: unsignedDir, require_signature: true, verify_key_path: key.pub });
ok(v.isError && /signature\.json/.test(v.body.error), 'require_signature on unsigned bundle fails closed: ' + JSON.stringify(v.body));
var strippedDir = path.join(tmp, 'stripped');
copyDir(signedDir, strippedDir);
fs.rmSync(path.join(strippedDir, 'signature.json'));
v = tool('rathor_verify_audit_bundle', { bundle_dir: strippedDir, require_signature: true, verify_key_path: key.pub });
ok(v.isError && v.body.error, 'stripped signature with require_signature fails closed');
v = tool('rathor_verify_audit_bundle', { bundle_dir: signedDir, require_signature: true });
ok(v.isError && /verify_key_path/.test(v.body.error), 'require_signature without key fails closed');
v = tool('rathor_verify_audit_bundle', { bundle_dir: signedDir });
ok(!v.isError && v.body.valid === false, 'signed bundle without key fails closed');

v = tool('rathor_verify_audit_bundle', { bundle_dir: signedDir, verify_key_path: key.priv, require_signature: true });
ok(v.isError && /private key/.test(v.body.error), 'private PKCS8 PEM rejected: ' + JSON.stringify(v.body));
var rsa = crypto.generateKeyPairSync('rsa', { modulusLength: 2048 });
var rsaPriv = path.join(tmp, 'rsa.priv.pem');
fs.writeFileSync(rsaPriv, rsa.privateKey.export({ type: 'pkcs1', format: 'pem' }), { mode: 0o600 });
v = tool('rathor_verify_audit_bundle', { bundle_dir: signedDir, verify_key_path: rsaPriv });
ok(v.isError && /private key/.test(v.body.error), 'RSA private PEM rejected');
var ec = crypto.generateKeyPairSync('ec', { namedCurve: 'prime256v1' });
var ecPriv = path.join(tmp, 'ec.priv.pem');
fs.writeFileSync(ecPriv, ec.privateKey.export({ type: 'sec1', format: 'pem' }));
v = tool('rathor_verify_audit_bundle', { bundle_dir: signedDir, verify_key_path: ecPriv });
ok(v.isError && /private key/.test(v.body.error), 'EC private PEM rejected');
var encPriv = path.join(tmp, 'enc.priv.pem');
fs.writeFileSync(encPriv, key.kp.privateKey.export({ type: 'pkcs8', format: 'pem', cipher: 'aes-256-cbc', passphrase: 'test-only' }), { mode: 0o600 });
v = tool('rathor_verify_audit_bundle', { bundle_dir: signedDir, verify_key_path: encPriv });
ok(v.isError && /private key/.test(v.body.error), 'encrypted private PEM rejected');

ok(tool('rathor_verify_audit_bundle', { bundle_dir: 42 }).isError, 'non-string bundle_dir rejected');
ok(tool('rathor_verify_audit_bundle', {}).isError, 'missing bundle_dir rejected');
ok(tool('rathor_verify_audit_bundle', { bundle_dir: tmp + '/unsigned/../unsigned' }).isError, '.. segment in bundle_dir rejected');
ok(tool('rathor_verify_audit_bundle', { bundle_dir: '../' + path.basename(tmp) + '/unsigned' }).isError, 'leading .. rejected');
v = tool('rathor_verify_audit_bundle', { bundle_dir: signedDir, verify_key_path: tmp + '/x/../k1.pub.pem' });
ok(v.isError && /\.\./.test(v.body.error), '.. segment in verify_key_path rejected');
ok(tool('rathor_verify_audit_bundle', { bundle_dir: signedDir, verify_key_path: 7 }).isError, 'non-string verify_key_path rejected');
ok(tool('rathor_verify_audit_bundle', { bundle_dir: signedDir, require_signature: 'yes' }).isError, 'non-boolean require_signature rejected');
ok(tool('rathor_verify_audit_bundle', { bundle_dir: path.join(tmp, 'does-not-exist') }).isError, 'missing bundle dir rejected');
ok(tool('rathor_verify_audit_bundle', { bundle_dir: path.join(unsignedDir, 'manifest.json') }).isError, 'file as bundle_dir rejected');
ok(tool('rathor_verify_audit_bundle', { bundle_dir: unsignedDir, bogus: 1 }).isError, 'unknown argument rejected');

/* RATHOR_MCP_ALLOW_ROOT */
var rootDir = path.join(tmp, 'allowed-root');
fs.mkdirSync(rootDir);
var insideBundle = path.join(rootDir, 'bundle');
copyDir(signedDir, insideBundle);
fs.copyFileSync(key.pub, path.join(rootDir, 'k.pub.pem'));
fs.symlinkSync(signedDir, path.join(rootDir, 'escape-link'));
fs.symlinkSync(key.pub, path.join(rootDir, 'outside-key.pem'));
process.env.RATHOR_MCP_ALLOW_ROOT = rootDir;
v = tool('rathor_verify_audit_bundle', { bundle_dir: insideBundle, verify_key_path: path.join(rootDir, 'k.pub.pem'), require_signature: true });
ok(!v.isError && v.body.valid === true, 'allow root: inside paths allowed: ' + JSON.stringify(v.body));
v = tool('rathor_verify_audit_bundle', { bundle_dir: signedDir });
ok(v.isError && /outside/.test(v.body.error), 'allow root: outside bundle blocked');
v = tool('rathor_verify_audit_bundle', { bundle_dir: insideBundle, verify_key_path: key.pub });
ok(v.isError && /outside/.test(v.body.error), 'allow root: outside key blocked');
v = tool('rathor_verify_audit_bundle', { bundle_dir: path.join(rootDir, 'escape-link') });
ok(v.isError && /outside/.test(v.body.error), 'allow root: symlink escaping root blocked');
v = tool('rathor_verify_audit_bundle', { bundle_dir: insideBundle, verify_key_path: path.join(rootDir, 'outside-key.pem') });
ok(v.isError && /outside/.test(v.body.error), 'allow root: key symlink escaping root blocked');
v = tool('rathor_verify_audit_bundle', { bundle_dir: rootDir + '-sibling' });
ok(v.isError, 'allow root: prefix sibling blocked');
process.env.RATHOR_MCP_ALLOW_ROOT = path.join(tmp, 'missing-root');
ok(tool('rathor_verify_audit_bundle', { bundle_dir: insideBundle }).isError, 'allow root: unresolvable root fails closed');
if (savedRoot === undefined) delete process.env.RATHOR_MCP_ALLOW_ROOT; else process.env.RATHOR_MCP_ALLOW_ROOT = savedRoot;

/* ---------- Bundle-internal symlink escape and non-regular files ---------- */
var escRoot = path.join(tmp, 'esc-root');
fs.mkdirSync(escRoot);
var outsideDir = path.join(tmp, 'esc-outside');
fs.mkdirSync(outsideDir);
var secretManifest = path.join(outsideDir, 'secret-manifest.json');
fs.writeFileSync(secretManifest, 'SECRET-OUTSIDE-MANIFEST not json\n');
var outsideEvents = path.join(outsideDir, 'events.jsonl');
fs.copyFileSync(path.join(signedDir, 'events.jsonl'), outsideEvents);
var outsideSig = path.join(outsideDir, 'signature.json');
fs.copyFileSync(path.join(signedDir, 'signature.json'), outsideSig);
function escBundle(name, file, target) {
  var d = path.join(escRoot, name);
  copyDir(signedDir, d);
  if (file) { fs.rmSync(path.join(d, file)); fs.symlinkSync(target, path.join(d, file)); }
  return d;
}
var escManifest = escBundle('m', 'manifest.json', secretManifest);
var escEvents = escBundle('e', 'events.jsonl', outsideEvents);
var escSig = escBundle('s', 'signature.json', outsideSig);
var escDangling = escBundle('d', 'manifest.json', path.join(outsideDir, 'does-not-exist.json'));
var escInsideTarget = path.join(escRoot, 'inside-manifest.json');
fs.copyFileSync(path.join(signedDir, 'manifest.json'), escInsideTarget);
var escInside = escBundle('i', 'manifest.json', escInsideTarget);
fs.copyFileSync(key.pub, path.join(escRoot, 'k.pub.pem'));
var escKey = path.join(escRoot, 'k.pub.pem');
process.env.RATHOR_MCP_ALLOW_ROOT = escRoot;
[['manifest.json', escManifest], ['events.jsonl', escEvents], ['signature.json', escSig]].forEach(function (c) {
  var rr = tool('rathor_verify_audit_bundle', { bundle_dir: c[1], verify_key_path: escKey, require_signature: true });
  var txt = JSON.stringify(rr.body);
  ok(rr.isError && /outside RATHOR_MCP_ALLOW_ROOT/.test(rr.body.error) && rr.body.error.indexOf(c[0]) !== -1, 'bundle-internal symlink ' + c[0] + ' to outside root rejected: ' + txt);
  ok(txt.indexOf('SECRET-OUT') === -1 && txt.indexOf('Unexpected token') === -1, 'no outside content leaked for ' + c[0]);
});
v = tool('rathor_verify_audit_bundle', { bundle_dir: escDangling });
ok(v.isError && /cannot be resolved/.test(v.body.error), 'dangling bundle-internal symlink rejected: ' + JSON.stringify(v.body));
v = tool('rathor_verify_audit_bundle', { bundle_dir: escInside, verify_key_path: escKey, require_signature: true });
ok(!v.isError && v.body.valid === true, 'bundle-internal symlink to a file inside the root still allowed: ' + JSON.stringify(v.body));
if (savedRoot === undefined) delete process.env.RATHOR_MCP_ALLOW_ROOT; else process.env.RATHOR_MCP_ALLOW_ROOT = savedRoot;

// Non-regular files
var dirManifest = path.join(tmp, 'dir-manifest');
copyDir(unsignedDir, dirManifest);
fs.rmSync(path.join(dirManifest, 'manifest.json'));
fs.mkdirSync(path.join(dirManifest, 'manifest.json'));
v = tool('rathor_verify_audit_bundle', { bundle_dir: dirManifest });
ok(v.isError && /not a regular file/.test(v.body.error), 'directory named manifest.json rejected: ' + JSON.stringify(v.body));
v = tool('rathor_verify_audit_bundle', { bundle_dir: signedDir, verify_key_path: tmp });
ok(v.isError && /not a regular file/.test(v.body.error), 'directory as verify_key_path rejected: ' + JSON.stringify(v.body));
v = tool('rathor_verify_audit_bundle', { bundle_dir: path.join(unsignedDir, 'events.jsonl') });
ok(v.isError && /not a directory/.test(v.body.error), 'file as bundle_dir rejected');

var fifoBundle = path.join(tmp, 'fifo-bundle');
copyDir(unsignedDir, fifoBundle);
fs.rmSync(path.join(fifoBundle, 'events.jsonl'));
var mk1 = cp.spawnSync('mkfifo', [path.join(fifoBundle, 'events.jsonl')]);
var fifoKey = path.join(tmp, 'fifo-key.pem');
var mk2 = cp.spawnSync('mkfifo', [fifoKey]);
var haveFifo = mk1.status === 0 && mk2.status === 0;
if (haveFifo) {
  var t0 = Date.now();
  var fifoRun = cp.spawnSync(process.execPath, ['-e',
    'var s=require(' + JSON.stringify(serverPath) + ');' +
    'console.log(JSON.stringify(s.handleMessage({jsonrpc:"2.0",id:1,method:"tools/call",params:{name:"rathor_verify_audit_bundle",arguments:{bundle_dir:' + JSON.stringify(fifoBundle) + '}}})));' +
    'console.log(JSON.stringify(s.handleMessage({jsonrpc:"2.0",id:2,method:"tools/call",params:{name:"rathor_verify_audit_bundle",arguments:{bundle_dir:' + JSON.stringify(signedDir) + ',verify_key_path:' + JSON.stringify(fifoKey) + '}}})));'
  ], { encoding: 'utf8', timeout: 5000 });
  ok(fifoRun.status === 0 && !fifoRun.signal, 'FIFO checks return without hanging (' + (Date.now() - t0) + ' ms, signal ' + fifoRun.signal + ')');
  var fl = fifoRun.stdout.split('\n').filter(Boolean).map(function (l) { return JSON.parse(l); });
  fl.forEach(function (x) {
    var b = JSON.parse(x.result.content[0].text);
    ok(x.result.isError === true && /not a regular file/.test(b.error), 'FIFO rejected as non-regular file: ' + JSON.stringify(b));
  });
  ok(fl.length === 2, 'both FIFO probes answered');
} else {
  console.log('mkfifo unavailable; FIFO checks skipped');
}

/* ---------- Spawned stdio process ---------- */
function runChild(inputBuf, env) {
  return new Promise(function (resolve) {
    var child = cp.spawn(process.execPath, [serverPath], { env: Object.assign({}, process.env, env || {}), stdio: ['pipe', 'pipe', 'pipe'] });
    var out = [], err = [];
    child.stdout.on('data', function (c) { out.push(c); });
    child.stderr.on('data', function (c) { err.push(c); });
    child.on('close', function (code) { resolve({ code: code, stdout: Buffer.concat(out).toString('utf8'), stderr: Buffer.concat(err).toString('utf8') }); });
    child.stdin.on('error', function () {});
    child.stdin.end(inputBuf);
  });
}

(async function () {
  try {
    var msgs = [
      { jsonrpc: '2.0', id: 1, method: 'initialize', params: { protocolVersion: '2024-11-05', capabilities: {}, clientInfo: { name: 'test', version: '0' } } },
      { jsonrpc: '2.0', method: 'notifications/initialized' },
      { jsonrpc: '2.0', id: 2, method: 'ping' },
      { jsonrpc: '2.0', id: 3, method: 'tools/list' },
      { jsonrpc: '2.0', id: 4, method: 'tools/call', params: { name: 'rathor_list_policies', arguments: {} } },
      { jsonrpc: '2.0', id: 5, method: 'tools/call', params: { name: 'rathor_evaluate_action', arguments: { action: denyReq, policy: 'strict-safety' } } },
      { jsonrpc: '2.0', id: 6, method: 'tools/call', params: { name: 'rathor_replay_demo', arguments: {} } },
      { jsonrpc: '2.0', id: 7, method: 'tools/call', params: { name: 'rathor_verify_audit_bundle', arguments: { bundle_dir: signedDir, verify_key_path: key.pub, require_signature: true } } },
      { jsonrpc: '2.0', id: 8, method: 'unknown/method' },
      { jsonrpc: '2.0', id: 9, method: 'tools/call', params: {} }
    ];
    var payload = msgs.map(function (m) { return JSON.stringify(m); }).join('\n') + '\n{broken json\n\n';
    var res = await runChild(payload);
    ok(res.code === 0, 'child exits 0 on stdin EOF: ' + res.code);
    var outLines = res.stdout.split('\n').filter(function (l) { return l !== ''; });
    var parsed = outLines.map(function (l) { return JSON.parse(l); });
    parsed.forEach(function (p) { ok(p.jsonrpc === '2.0' && ('result' in p || 'error' in p), 'stdout line is JSON-RPC 2.0'); });
    var ids = parsed.map(function (p) { return p.id; });
    ok(JSON.stringify(ids) === JSON.stringify([1, 2, 3, 4, 5, 6, 7, 8, 9, null]), 'responses for every request, none for notification: ' + JSON.stringify(ids));
    ok(parsed[0].result.serverInfo.name === 'rathor-mcp', 'child initialize');
    ok(parsed[2].result.tools.length === 4, 'child tools/list');
    ok(JSON.parse(parsed[3].result.content[0].text).policies.length === 3, 'child list policies');
    ok(JSON.parse(parsed[4].result.content[0].text).decision === 'DENY', 'child evaluate');
    ok(JSON.parse(parsed[5].result.content[0].text).head_hash === 'ad48534d9f00cca66c168c07d990890b72bc893282f0f0996ae30d11ea515171', 'child replay head hash');
    ok(JSON.parse(parsed[6].result.content[0].text).valid === true, 'child verify signed bundle');
    ok(parsed[7].error.code === -32601, 'child unknown method');
    ok(parsed[8].error.code === -32602, 'child invalid params');
    ok(parsed[9].error.code === -32700, 'child parse error');
    ok(res.stderr === '', 'no stderr noise on normal run: ' + JSON.stringify(res.stderr));

    // Oversized frame: > 1 MiB without newline in pieces, then newline, then a valid ping.
    var big = Buffer.concat([Buffer.from('{"jsonrpc":"2.0","id":10,"method":"ping","pad":"'), Buffer.alloc(1024 * 1024 + 10, 0x61), Buffer.from('"}\n'), Buffer.from('{"jsonrpc":"2.0","id":11,"method":"ping"}\n')]);
    var bigRes = await runChild(big);
    var bigLines = bigRes.stdout.split('\n').filter(Boolean).map(function (l) { return JSON.parse(l); });
    ok(bigLines.length === 2, 'oversized frame yields one error then recovers: ' + bigLines.length);
    ok(bigLines[0].error && (bigLines[0].error.code === -32600 || bigLines[0].error.code === -32700), 'oversized frame rejected with -32600/-32700');
    ok(bigLines[1].id === 11 && bigLines[1].result, 'server continues after oversized frame');

    // Exactly at limit boundary: a frame just under 1 MiB is accepted.
    var padLen = 1024 * 1024 - JSON.stringify({ jsonrpc: '2.0', id: 12, method: 'ping', pad: '' }).length;
    var near = JSON.stringify({ jsonrpc: '2.0', id: 12, method: 'ping', pad: 'a'.repeat(padLen) });
    ok(Buffer.byteLength(near) === 1024 * 1024, 'near-limit frame is exactly 1 MiB');
    var nearRes = await runChild(near + '\n');
    var nearLines = nearRes.stdout.split('\n').filter(Boolean).map(function (l) { return JSON.parse(l); });
    ok(nearLines.length === 1 && nearLines[0].id === 12 && nearLines[0].result, '1 MiB frame accepted');

    // CRLF line endings and a final line without trailing newline.
    var crlf = await runChild('{"jsonrpc":"2.0","id":13,"method":"ping"}\r\n{"jsonrpc":"2.0","id":14,"method":"ping"}');
    var crlfLines = crlf.stdout.split('\n').filter(Boolean).map(function (l) { return JSON.parse(l); });
    ok(crlfLines.length === 2 && crlfLines[0].id === 13 && crlfLines[1].id === 14, 'CRLF and unterminated final line handled');

    // stdout purity: every byte of stdout parses as JSON-RPC.
    ok(res.stdout.split('\n').filter(Boolean).every(function (l) { try { JSON.parse(l); return true; } catch (e) { return false; } }), 'zero stdout pollution');

    console.log('rathor-mcp-stdio-1: ' + checks + ' checks passed');
    fs.rmSync(tmp, { recursive: true, force: true });
  } catch (err) {
    console.error(err);
    fs.rmSync(tmp, { recursive: true, force: true });
    process.exit(1);
  }
})();
