/* foundry-adapter-cli-1: governance adapter + read-only audit bundle exporter.
   Checks deterministic evaluation (ALLOW / REVIEW / DENY), hash-chain integrity,
   manifest verification, tamper detection, replay determinism and the loopback HTTP endpoints. */
'use strict';
var assert = require('assert');
var fs = require('fs');
var os = require('os');
var path = require('path');
var cp = require('child_process');
var http = require('http');

var root = path.join(__dirname, '..');
var toolDir = path.join(root, 'tools', 'foundry-adapter');
var lib = require(path.join(toolDir, 'lib.js'));
var cli = require(path.join(toolDir, 'cli.js'));
var fixtures = JSON.parse(fs.readFileSync(path.join(toolDir, 'fixtures', 'sample-requests.json'), 'utf8')).requests;
var tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'foundry-adapter-test-'));
var checks = 0;
function ok(cond, msg) { assert(cond, msg); checks++; }

function run(args) {
  return cp.spawnSync(process.execPath, [path.join(toolDir, 'cli.js')].concat(args), { encoding: 'utf8' });
}

function request(method, port, url, body) {
  return new Promise(function (resolve, reject) {
    var data = body === undefined ? null : JSON.stringify(body);
    var req = http.request({ host: '127.0.0.1', port: port, method: method, path: url, headers: data ? { 'content-type': 'application/json' } : {} }, function (res) {
      var chunks = [];
      res.on('data', function (c) { chunks.push(c); });
      res.on('end', function () { resolve({ status: res.statusCode, body: JSON.parse(Buffer.concat(chunks).toString('utf8')) }); });
    });
    req.on('error', reject);
    if (data) req.write(data);
    req.end();
  });
}

// 1) Deterministic evaluation across all three outcomes.
var decisions = fixtures.map(function (r) { return lib.evaluate(r); });
ok(fixtures.length === 3, 'three synthetic fixtures');
ok(decisions[0].decision === 'ALLOW', 'fixture 1 is ALLOW');
ok(decisions[1].decision === 'REVIEW', 'fixture 2 is REVIEW');
ok(decisions[2].decision === 'DENY', 'fixture 3 is DENY');
decisions.forEach(function (d) {
  ok(d.trace.length === 5, 'five-rule trace');
  ok(/^[0-9a-f]{64}$/.test(d.input_sha256) && /^[0-9a-f]{64}$/.test(d.decision_sha256), 'sha256 hex fields');
});
var reordered = JSON.parse(JSON.stringify(fixtures[0]));
var shuffled = {};
Object.keys(reordered).reverse().forEach(function (k) { shuffled[k] = reordered[k]; });
ok(lib.evaluate(shuffled).decision_sha256 === decisions[0].decision_sha256, 'key order does not change the decision hash');
ok(lib.evaluate({ request_id: 'SYN-X' }).decision === 'DENY', 'missing required fields are denied');
ok(lib.evaluate(Object.assign({}, fixtures[0], { jurisdiction: 'US-NY' })).decision === 'REVIEW', 'non-Canadian jurisdiction goes to review');
ok(lib.evaluate(Object.assign({}, fixtures[0], { extra: 1 })).decision === 'DENY', 'unknown field is denied');

// 2) Hash-chain integrity and manifest.
var dirA = path.join(tmp, 'a');
var bA = lib.writeBundle(fixtures, dirA);
var lines = fs.readFileSync(path.join(dirA, 'events.jsonl'), 'utf8').trim().split('\n').map(JSON.parse);
ok(lines[0].prev_hash === '0'.repeat(64), 'first prev_hash is genesis');
ok(lines[1].prev_hash === lines[0].event_hash && lines[2].prev_hash === lines[1].event_hash, 'chain links');
ok(bA.manifest.head_hash === lines[2].event_hash && bA.manifest.record_count === 3, 'manifest head and count');
ok(bA.manifest.events_sha256 === lib.sha256(fs.readFileSync(path.join(dirA, 'events.jsonl'), 'utf8')), 'manifest events_sha256');
var manifestKeys = Object.keys(bA.manifest).sort().join(',');
ok(manifestKeys === 'bundle_version,events_sha256,genesis_hash,head_hash,policy_version,record_count', 'manifest fields');

// 3) Manifest verification via CLI.
var v = run(['verify', dirA]);
ok(v.status === 0 && /VALID/.test(v.stdout), 'verify exits 0 on a valid bundle');

// 4) Tamper detection: mutating a byte fails and pinpoints the line.
var raw = fs.readFileSync(path.join(dirA, 'events.jsonl'), 'utf8');
var dirB = path.join(tmp, 'b');
fs.mkdirSync(dirB);
fs.writeFileSync(path.join(dirB, 'events.jsonl'), raw.replace('pump-station-east-2', 'pump-station-east-3') === raw ? raw.replace('SYN-CA-0002', 'SYN-CA-0092') : raw);
fs.copyFileSync(path.join(dirA, 'manifest.json'), path.join(dirB, 'manifest.json'));
ok(fs.readFileSync(path.join(dirB, 'events.jsonl'), 'utf8') !== raw, 'tamper changed a byte');
var vt = run(['verify', dirB]);
ok(vt.status !== 0 && /line 2/.test(vt.stdout), 'tampered bundle fails and names line 2: ' + vt.stdout);
var evs = raw.trim().split('\n').map(JSON.parse);
evs[1].decision = 'ALLOW';
var res = lib.verifyBundle(evs.map(lib.canonical).join('\n') + '\n', bA.manifest);
ok(!res.valid && res.problems.some(function (p) { return p.line === 2 && p.field === 'decision'; }), 'changed decision on line 2 is pinpointed');
var swapped = [raw.trim().split('\n')[1], raw.trim().split('\n')[0], raw.trim().split('\n')[2]].join('\n') + '\n';
ok(!lib.verifyBundle(swapped, bA.manifest).valid, 'reordered lines fail');

// 5) Replay determinism.
var r1 = run(['replay']);
var r2 = run(['replay']);
ok(r1.status === 0 && r2.status === 0, 'replay exits 0');
var h1 = (r1.stdout.match(/head_hash=([0-9a-f]{64})/) || [])[1];
var h2 = (r2.stdout.match(/head_hash=([0-9a-f]{64})/) || [])[1];
ok(h1 && h1 === h2 && h1 === bA.manifest.head_hash, 'replay head_hash identical across runs');
ok(/TAMPERED/.test(r1.stdout) && /REPLAY OK/.test(r1.stdout), 'replay shows tamper detection');

// 6) Export CLI.
var dirC = path.join(tmp, 'c');
var ex = run(['export', path.join(toolDir, 'fixtures', 'sample-requests.json'), '--out', dirC]);
ok(ex.status === 0 && fs.existsSync(path.join(dirC, 'manifest.json')), 'export writes bundle');

// 7) Loopback HTTP endpoints.
var server = cli.createServer();
server.listen(0, '127.0.0.1', async function () {
  try {
    var port = server.address().port;
    ok(server.address().address === '127.0.0.1', 'server bound to loopback');
    var h = await request('GET', port, '/v1/health');
    ok(h.status === 200 && h.body.status === 'ok' && h.body.policy_version === lib.POLICY_VERSION, 'health endpoint');
    var e = await request('POST', port, '/v1/governance/evaluate', fixtures[2]);
    ok(e.status === 200 && e.body.decision === 'DENY' && e.body.decision_sha256 === decisions[2].decision_sha256, 'evaluate endpoint matches CLI');
    var bundle = { manifest: bA.manifest, events: lines };
    var vv = await request('POST', port, '/v1/audit/verify', bundle);
    ok(vv.status === 200 && vv.body.valid === true, 'verify endpoint accepts the valid bundle');
    var bad = await request('POST', port, '/v1/governance/evaluate', undefined);
    ok(bad.status === 400 && bad.body.error === 'invalid_json', 'invalid JSON body is 400');
    var nf = await request('GET', port, '/v1/nope');
    ok(nf.status === 404 && nf.body.error === 'not_found', 'unknown endpoint 404');
    console.log('foundry-adapter-cli-1: ' + checks + ' checks passed');
    server.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  } catch (err) {
    console.error(err);
    server.close();
    process.exit(1);
  }
});
