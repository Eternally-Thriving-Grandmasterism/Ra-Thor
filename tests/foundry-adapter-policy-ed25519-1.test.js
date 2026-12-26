/* foundry-adapter-policy-ed25519-1: declarative JSON policy packs, customer-keyed Ed25519
   bundle signatures, manifest bundle_version check and HTTP 413 on oversized bodies.
   Ephemeral Ed25519 keys are generated in the OS temp dir only (mode 0600) and removed afterwards. */
'use strict';
var assert = require('assert');
var crypto = require('crypto');
var fs = require('fs');
var os = require('os');
var path = require('path');
var cp = require('child_process');
var http = require('http');

var root = path.join(__dirname, '..');
var toolDir = path.join(root, 'tools', 'foundry-adapter');
var lib = require(path.join(toolDir, 'lib.js'));
var cli = require(path.join(toolDir, 'cli.js'));
var fixturesFile = path.join(toolDir, 'fixtures', 'sample-requests.json');
var fixtures = JSON.parse(fs.readFileSync(fixturesFile, 'utf8')).requests;
var tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'foundry-adapter-policy-test-'));
var checks = 0;
function ok(cond, msg) { assert(cond, msg); checks++; }
function throws(fn, re, msg) {
  var threw = null;
  try { fn(); } catch (e) { threw = e; }
  ok(threw && re.test(threw.message), msg + (threw ? ' (got: ' + threw.message + ')' : ' (did not throw)'));
}
function run(args) {
  return cp.spawnSync(process.execPath, [path.join(toolDir, 'cli.js')].concat(args), { encoding: 'utf8' });
}
function makeKey(name, mode) {
  var kp = crypto.generateKeyPairSync('ed25519');
  var priv = path.join(tmp, name + '.priv.pem');
  var pub = path.join(tmp, name + '.pub.pem');
  fs.writeFileSync(priv, kp.privateKey.export({ type: 'pkcs8', format: 'pem' }), { mode: 0o600 });
  fs.chmodSync(priv, mode === undefined ? 0o600 : mode);
  fs.writeFileSync(pub, kp.publicKey.export({ type: 'spki', format: 'pem' }));
  return { priv: priv, pub: pub };
}
function copyDir(src, dst) {
  fs.mkdirSync(dst, { recursive: true });
  fs.readdirSync(src).forEach(function (f) { fs.copyFileSync(path.join(src, f), path.join(dst, f)); });
}
function writeJson(file, obj) { fs.writeFileSync(file, JSON.stringify(obj, null, 2) + '\n'); }

// 1) Policy packs: built-ins load, default is identical to no policy.
var names = lib.listPolicyPacks().map(function (p) { return p.name; });
ok(names.join(',') === 'canadian-residency,default-governance,strict-safety', 'three built-in packs listed: ' + names);
var def = lib.loadPolicyPack('default-governance');
var ca = lib.loadPolicyPack('canadian-residency');
var strict = lib.loadPolicyPack('strict-safety');
ok(def.policy_version === 'foundry-adapter-policy-1', 'default pack keeps policy version foundry-adapter-policy-1');
var probes = fixtures.concat([
  Object.assign({}, fixtures[0], { jurisdiction: 'US-NY' }),
  Object.assign({}, fixtures[0], { policy_checks: { impact: 'medium', approval_ref: null } }),
  Object.assign({}, fixtures[0], { action: 'disable_monitoring' }),
  Object.assign({}, fixtures[0], { extra: 1 }),
  { request_id: 'SYN-X' }
]);
ok(probes.every(function (r) { return JSON.stringify(lib.evaluate(r)) === JSON.stringify(lib.evaluate(r, def)); }), 'default-governance pack gives byte-identical decision records to no --policy');
ok(lib.buildBundle(fixtures, def).manifest.head_hash === lib.buildBundle(fixtures).manifest.head_hash, 'default pack keeps the default head_hash');
ok(lib.buildBundle(fixtures).manifest.head_hash === 'ad48534d9f00cca66c168c07d990890b72bc893282f0f0996ae30d11ea515171', 'default head_hash unchanged from #109');
var usReq = Object.assign({}, fixtures[0], { jurisdiction: 'US-NY' });
ok(lib.evaluate(usReq).decision === 'REVIEW' && lib.evaluate(usReq, ca).decision === 'DENY', 'canadian-residency denies outside-Canada jurisdiction');
var medReq = Object.assign({}, fixtures[0], { policy_checks: { impact: 'medium', approval_ref: null } });
ok(lib.evaluate(medReq).decision === 'ALLOW' && lib.evaluate(medReq, strict).decision === 'REVIEW', 'strict-safety sends unapproved medium impact to review');
var monReq = Object.assign({}, fixtures[0], { action: 'disable_monitoring' });
ok(lib.evaluate(monReq).decision === 'ALLOW' && lib.evaluate(monReq, strict).decision === 'DENY', 'strict-safety prohibits extra actions');
ok(lib.evaluate(medReq, strict).policy_version === 'foundry-adapter-policy-strict-safety-1', 'decision records carry the pack policy_version');

// custom JSON policy file
var customFile = path.join(tmp, 'custom-policy.json');
writeJson(customFile, { policy_pack_format: 'rathor-policy-pack-1', name: 'custom-ops', policy_version: 'custom-ops-1', prohibited_actions: ['reroute_water_supply'], residency: { allowed_jurisdictions: ['CA-ON'], outside_result: 'DENY' }, approval: { impacts_requiring_approval: ['high'] } });
var custom = lib.loadPolicyPack(customFile);
ok(custom.policy_version === 'custom-ops-1' && lib.evaluate(fixtures[1], custom).decision === 'DENY', 'custom JSON policy file loads and applies');
var cdir = path.join(tmp, 'custom-bundle');
var cx = run(['export', fixturesFile, '--out', cdir, '--policy', customFile]);
ok(cx.status === 0, 'export with custom policy file');
ok(run(['verify', cdir]).status !== 0, 'custom policy_version is not accepted without --policy');
ok(run(['verify', cdir, '--policy', customFile]).status === 0, 'custom policy_version accepted with matching --policy');
var cadir = path.join(tmp, 'ca-bundle');
ok(run(['export', fixturesFile, '--out', cadir, '--policy', 'canadian-residency']).status === 0 && run(['verify', cadir]).status === 0, 'built-in pack bundle verifies');

// invalid / malformed / traversal
var badFile = path.join(tmp, 'bad.json');
fs.writeFileSync(badFile, '{ not json');
throws(function () { lib.loadPolicyPack(badFile); }, /not valid JSON/, 'malformed policy JSON rejected');
var missingFile = path.join(tmp, 'missing.json');
writeJson(missingFile, { policy_pack_format: 'rathor-policy-pack-1', name: 'x', prohibited_actions: ['a'], residency: { allowed_jurisdictions: ['CA'], outside_result: 'DENY' }, approval: { impacts_requiring_approval: ['high'] } });
throws(function () { lib.loadPolicyPack(missingFile); }, /policy_version/, 'policy missing required field rejected');
var extraField = path.join(tmp, 'extra.json');
writeJson(extraField, Object.assign(JSON.parse(fs.readFileSync(customFile, 'utf8')), { surprise: true }));
throws(function () { lib.loadPolicyPack(extraField); }, /unknown fields/, 'policy with unknown field rejected');
var badOutside = path.join(tmp, 'outside.json');
var bo = JSON.parse(fs.readFileSync(customFile, 'utf8')); bo.residency.outside_result = 'ALLOW';
writeJson(badOutside, bo);
throws(function () { lib.loadPolicyPack(badOutside); }, /outside_result/, 'outside_result ALLOW rejected');
throws(function () { lib.loadPolicyPack('no-such-pack'); }, /unknown policy pack/, 'unknown built-in name rejected');
throws(function () { lib.loadPolicyPack('../default-governance'); }, /path traversal/, 'path traversal pack name rejected');
throws(function () { lib.loadPolicyPack('../../etc/passwd'); }, /path traversal/, 'deep path traversal rejected');
throws(function () { lib.loadPolicyPack('Default_Governance'); }, /invalid built-in policy pack name/, 'odd pack name rejected');
var pe = run(['evaluate', fixturesFile, '--policy', '../x']);
ok(pe.status === 2 && /path traversal/.test(pe.stderr), 'CLI rejects traversal policy with exit 2');
ok(run(['evaluate', fixturesFile, '--policy', badFile]).status === 2, 'CLI rejects malformed policy with exit 2');
var pl = run(['policies']);
ok(pl.status === 0 && /canadian-residency/.test(pl.stdout) && /strict-safety/.test(pl.stdout), 'policies subcommand lists packs');

// 2) Ed25519 sign + verify happy path (0600 key in temp dir).
var k1 = makeKey('k1');
var k2 = makeKey('k2');
ok((fs.statSync(k1.priv).mode & 0o777) === 0o600, 'ephemeral private key is 0600');
var sdir = path.join(tmp, 'signed');
var ex = run(['export', fixturesFile, '--out', sdir, '--sign-key', k1.priv]);
ok(ex.status === 0 && fs.existsSync(path.join(sdir, 'signature.json')), 'signed export writes signature.json');
ok(!/PRIVATE KEY/.test(ex.stdout + ex.stderr), 'export output contains no key material');
var sig = JSON.parse(fs.readFileSync(path.join(sdir, 'signature.json'), 'utf8'));
ok(sig.algorithm === 'ed25519' && /^[0-9a-f]{64}$/.test(sig.public_key_sha256) && /^[0-9a-f]{64}$/.test(sig.signed_payload_sha256) && Buffer.from(sig.signature_base64, 'base64').length === 64, 'signature.json fields');
ok(Object.keys(sig).sort().join(',') === 'algorithm,public_key_sha256,signature_base64,signed_payload_sha256', 'signature.json has exactly the four fields');
var m = JSON.parse(fs.readFileSync(path.join(sdir, 'manifest.json'), 'utf8'));
ok(Object.keys(m).sort().join(',') === 'bundle_version,events_sha256,genesis_hash,head_hash,policy_version,record_count' && m.head_hash === lib.buildBundle(fixtures).manifest.head_hash, 'signing leaves manifest and head_hash unchanged');
var v = run(['verify', sdir, '--verify-key', k1.pub, '--require-signature']);
ok(v.status === 0 && /Signature: VALID/.test(v.stdout), 'signed bundle verifies with the matching public key');
var v2 = run(['verify', sdir, '--verify-key', k1.pub]);
ok(v2.status === 0, 'signed bundle verifies with --verify-key alone');

// 3) Loose private key permissions rejected.
if (process.platform !== 'win32') {
  var loose = makeKey('loose', 0o644);
  var ldir = path.join(tmp, 'loose-bundle');
  var lx = run(['export', fixturesFile, '--out', ldir, '--sign-key', loose.priv]);
  ok(lx.status === 1 && /Refusing private key with loose permissions/.test(lx.stderr) && /chmod 600/.test(lx.stderr), '0644 private key rejected');
  ok(!fs.existsSync(ldir), 'no bundle written when the key is refused');
  var grp = makeKey('grp', 0o620);
  ok(run(['export', fixturesFile, '--out', path.join(tmp, 'grp-bundle'), '--sign-key', grp.priv]).status === 1, 'group-writable private key rejected');
}

// 4) Wrong key and tampering.
var wk = run(['verify', sdir, '--verify-key', k2.pub]);
ok(wk.status === 1 && /public_key_sha256 does not match/.test(wk.stdout), 'wrong public key rejected');
var tEv = path.join(tmp, 't-events'); copyDir(sdir, tEv);
var evRaw = fs.readFileSync(path.join(tEv, 'events.jsonl'), 'utf8');
fs.writeFileSync(path.join(tEv, 'events.jsonl'), evRaw.replace('SYN-CA-0002', 'SYN-CA-0092'));
var tv = run(['verify', tEv, '--verify-key', k1.pub]);
ok(tv.status === 1 && /signature \[signed_payload_sha256\]/.test(tv.stdout) && /does not verify/.test(tv.stdout), 'tampered events.jsonl fails signature: ' + tv.stdout);
var tMan = path.join(tmp, 't-manifest'); copyDir(sdir, tMan);
var mm = JSON.parse(fs.readFileSync(path.join(tMan, 'manifest.json'), 'utf8')); mm.record_count = 4;
writeJson(path.join(tMan, 'manifest.json'), mm);
var mv = run(['verify', tMan, '--verify-key', k1.pub]);
ok(mv.status === 1 && /Signature: INVALID/.test(mv.stdout), 'tampered manifest.json fails signature');
var tSig = path.join(tmp, 't-sig'); copyDir(sdir, tSig);
var ss = JSON.parse(fs.readFileSync(path.join(tSig, 'signature.json'), 'utf8'));
var sb = Buffer.from(ss.signature_base64, 'base64'); sb[0] ^= 0x01; ss.signature_base64 = sb.toString('base64');
writeJson(path.join(tSig, 'signature.json'), ss);
var sv = run(['verify', tSig, '--verify-key', k1.pub]);
ok(sv.status === 1 && /Ed25519 signature does not verify/.test(sv.stdout), 'tampered signature.json rejected');
var tAlg = path.join(tmp, 't-alg'); copyDir(sdir, tAlg);
var sa = JSON.parse(fs.readFileSync(path.join(tAlg, 'signature.json'), 'utf8')); sa.algorithm = 'none';
writeJson(path.join(tAlg, 'signature.json'), sa);
ok(run(['verify', tAlg, '--verify-key', k1.pub]).status === 1, 'algorithm other than ed25519 rejected');
var tBad = path.join(tmp, 't-badjson'); copyDir(sdir, tBad);
fs.writeFileSync(path.join(tBad, 'signature.json'), '{nope');
ok(run(['verify', tBad, '--verify-key', k1.pub]).status === 1, 'malformed signature.json rejected');

// 5) Fail-closed --require-signature and signed bundle without key.
var udir = path.join(tmp, 'unsigned');
ok(run(['export', fixturesFile, '--out', udir]).status === 0 && !fs.existsSync(path.join(udir, 'signature.json')), 'unsigned export writes no signature.json');
ok(run(['verify', udir]).status === 0, 'unsigned bundle still verifies as before');
var r1 = run(['verify', udir, '--require-signature', '--verify-key', k1.pub]);
ok(r1.status === 1 && /no signature\.json/.test(r1.stdout), '--require-signature fails on unsigned bundle');
var r2 = run(['verify', sdir, '--require-signature']);
ok(r2.status === 1 && /no --verify-key/.test(r2.stdout), '--require-signature fails without --verify-key');
var r3 = run(['verify', sdir]);
ok(r3.status === 1 && /no --verify-key/.test(r3.stdout), 'signed bundle without --verify-key fails closed');
ok(run(['verify', sdir, '--verify-key', path.join(tmp, 'nope.pem')]).status === 1, 'unreadable --verify-key fails closed');

// replay with signing
var rp = run(['replay', '--sign-key', k1.priv]);
ok(rp.status === 0 && /signature: VALID/.test(rp.stdout) && /tampered signature: INVALID/.test(rp.stdout) && /REPLAY OK/.test(rp.stdout), 'signed replay OK and catches tamper');
var rp0 = run(['replay']);
ok(rp0.status === 0 && /head_hash=ad48534d9f00cca66c168c07d990890b72bc893282f0f0996ae30d11ea515171/.test(rp0.stdout), 'default replay unchanged');

// 6) manifest.bundle_version checks.
var bv = path.join(tmp, 'bv'); copyDir(udir, bv);
var bm = JSON.parse(fs.readFileSync(path.join(bv, 'manifest.json'), 'utf8')); bm.bundle_version = '2';
writeJson(path.join(bv, 'manifest.json'), bm);
var bvr = run(['verify', bv]);
ok(bvr.status === 1 && /unsupported bundle_version/.test(bvr.stdout), 'unsupported bundle_version fails verify');
delete bm.bundle_version; writeJson(path.join(bv, 'manifest.json'), bm);
var bvm = run(['verify', bv]);
ok(bvm.status === 1 && /bundle_version is missing/.test(bvm.stdout), 'missing bundle_version fails verify');
bm.bundle_version = 1; writeJson(path.join(bv, 'manifest.json'), bm);
ok(run(['verify', bv]).status === 1, 'numeric bundle_version fails verify');

// 7) HTTP 413 on >1 MiB body, and server keeps serving.
function rawPost(port, url, body) {
  return new Promise(function (resolve, reject) {
    var req = http.request({ host: '127.0.0.1', port: port, method: 'POST', path: url, headers: { 'content-type': 'application/json' } }, function (res) {
      var chunks = [];
      res.on('data', function (c) { chunks.push(c); });
      res.on('end', function () { resolve({ status: res.statusCode, body: Buffer.concat(chunks).toString('utf8') }); });
    });
    req.on('error', reject);
    req.end(body);
  });
}
var server = cli.createServer(strict);
server.listen(0, '127.0.0.1', async function () {
  try {
    var port = server.address().port;
    var big = JSON.stringify({ request_id: 'x', pad: 'a'.repeat(1024 * 1024 + 10) });
    var bigRes = await rawPost(port, '/v1/governance/evaluate', big);
    ok(bigRes.status === 413 && /body_too_large/.test(bigRes.body), 'oversized body gets HTTP 413: ' + bigRes.status);
    var after = await rawPost(port, '/v1/governance/evaluate', JSON.stringify(monReq));
    ok(after.status === 200 && JSON.parse(after.body).decision === 'DENY', 'server still serves after 413 and applies serve policy');
    var med = await rawPost(port, '/v1/governance/evaluate', JSON.stringify(medReq));
    ok(JSON.parse(med.body).policy_version === 'foundry-adapter-policy-strict-safety-1', 'serve uses the selected policy');
    console.log('foundry-adapter-policy-ed25519-1: ' + checks + ' checks passed');
    server.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  } catch (err) {
    console.error(err);
    server.close();
    fs.rmSync(tmp, { recursive: true, force: true });
    process.exit(1);
  }
});
