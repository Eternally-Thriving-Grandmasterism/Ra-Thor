#!/usr/bin/env node
'use strict';
/*
 * foundry-adapter-cli-1 command line.
 * Pilot-Ready Architecture; requires target Foundry tenant & Ontology mapping.
 *
 *   node tools/foundry-adapter/cli.js evaluate <requests.json>
 *   node tools/foundry-adapter/cli.js export <requests.json> --out <dir>
 *   node tools/foundry-adapter/cli.js verify <dir>
 *   node tools/foundry-adapter/cli.js replay [--keep <dir>]
 *   node tools/foundry-adapter/cli.js serve [--port 8787] [--policy <name-or-path>]
 *   node tools/foundry-adapter/cli.js policies
 *
 * Optional policy packs: --policy <built-in name | policy.json> on evaluate, export, replay, serve.
 * Optional customer-keyed Ed25519 signatures: --sign-key <private.pem> on export, replay;
 *   --verify-key <public.pem> [--require-signature] on verify.
 */
var fs = require('fs');
var os = require('os');
var path = require('path');
var http = require('http');
var crypto = require('crypto');
var lib = require('./lib');

var FIXTURES = path.join(__dirname, 'fixtures', 'sample-requests.json');
var MAX_BODY = 1024 * 1024;

function usage() {
  return [
    'Rathor.ai governance adapter (local, offline). Pilot-Ready Architecture; requires target Foundry tenant & Ontology mapping.',
    '',
    'Usage:',
    '  node tools/foundry-adapter/cli.js evaluate <requests.json>',
    '  node tools/foundry-adapter/cli.js export <requests.json> --out <dir>',
    '  node tools/foundry-adapter/cli.js verify <dir>',
    '  node tools/foundry-adapter/cli.js replay [--keep <dir>]',
    '  node tools/foundry-adapter/cli.js serve [--port 8787] [--policy <name-or-path>]   (loopback 127.0.0.1 only)',
    '  node tools/foundry-adapter/cli.js policies',
    '',
    'Options:',
    '  --policy <name-or-path>     built-in policy pack name or JSON policy file (evaluate, export, replay, serve)',
    '  --sign-key <private.pem>    sign the exported bundle with a caller-held Ed25519 private key (export, replay)',
    '  --verify-key <public.pem>   Ed25519 public key used to check signature.json (verify)',
    '  --require-signature         fail verify unless a valid signature.json and --verify-key are present (verify)'
  ].join('\n');
}

function readRequests(file) {
  var data = JSON.parse(fs.readFileSync(file, 'utf8'));
  if (Array.isArray(data)) return data;
  if (data && Array.isArray(data.requests)) return data.requests;
  return [data];
}

function opt(args, name) {
  var i = args.indexOf(name);
  return i !== -1 && i + 1 < args.length ? args[i + 1] : null;
}

function flag(args, name) { return args.indexOf(name) !== -1; }

var VALUE_OPTS = ['--out', '--keep', '--port', '--policy', '--sign-key', '--verify-key'];
var BOOL_OPTS = ['--require-signature'];

/* Validate flags for a command. Returns an error string or null. */
function checkFlags(args, allowed) {
  for (var i = 0; i < args.length; i++) {
    var a = args[i];
    if (a.indexOf('--') !== 0) continue;
    if (allowed.indexOf(a) === -1) return 'Unknown or unsupported option for this command: ' + a;
    if (VALUE_OPTS.indexOf(a) !== -1) {
      if (i + 1 >= args.length || args[i + 1].indexOf('--') === 0) return a + ' needs a value';
      i++;
    }
  }
  return null;
}

function positional(args) {
  var out = [];
  for (var i = 0; i < args.length; i++) {
    if (VALUE_OPTS.indexOf(args[i]) !== -1) { i++; continue; }
    if (BOOL_OPTS.indexOf(args[i]) !== -1) continue;
    out.push(args[i]);
  }
  return out;
}

/* Load --policy or the default. Returns policy, or null after printing the error. */
function policyFromArgs(args) {
  try { return lib.loadPolicyPack(opt(args, '--policy')); } catch (e) {
    console.error('Policy error: ' + e.message);
    return null;
  }
}

function printVerify(label, res) {
  if (res.valid) {
    console.log(label + ': VALID (' + res.record_count + ' records, head ' + res.head_hash.slice(0, 16) + '...)');
  } else {
    console.log(label + ': TAMPERED / INVALID (' + res.problems.length + ' problem(s))');
    res.problems.forEach(function (p) {
      console.log('  - ' + (p.line === null ? 'manifest' : 'line ' + p.line) + ' [' + p.field + ']: ' + p.problem);
    });
  }
}

function cmdEvaluate(args) {
  var bad = checkFlags(args, ['--policy']);
  if (bad) { console.error(bad); return 2; }
  var file = positional(args)[0];
  if (!file) { console.error(usage()); return 2; }
  var policy = policyFromArgs(args);
  if (!policy) return 2;
  var out = readRequests(file).map(function (r) { return lib.evaluate(r, policy); });
  console.log(JSON.stringify(out, null, 2));
  return 0;
}

function cmdExport(args) {
  var bad = checkFlags(args, ['--out', '--policy', '--sign-key']);
  if (bad) { console.error(bad); return 2; }
  var file = positional(args)[0];
  var outDir = opt(args, '--out');
  if (!file || !outDir || file.indexOf('--') === 0) { console.error(usage()); return 2; }
  var policy = policyFromArgs(args);
  if (!policy) return 2;
  var signKey = opt(args, '--sign-key');
  if (signKey) {
    try { lib.checkPrivateKey(signKey); } catch (e) { console.error('Signing failed: ' + e.message); return 1; }
  }
  var b = lib.writeBundle(readRequests(file), outDir, policy);
  console.log('Wrote ' + path.join(outDir, 'events.jsonl') + ' and ' + path.join(outDir, 'manifest.json'));
  console.log('record_count=' + b.manifest.record_count + ' head_hash=' + b.manifest.head_hash);
  if (signKey) {
    var sig;
    try { sig = lib.signBundle(outDir, signKey); } catch (e) {
      console.error('Signing failed: ' + e.message);
      try { fs.rmSync(path.join(outDir, lib.SIGNATURE_FILE), { force: true }); } catch (e2) { /* ignore */ }
      return 1;
    }
    console.log('Wrote ' + path.join(outDir, lib.SIGNATURE_FILE) + ' (ed25519, public_key_sha256=' + sig.public_key_sha256 + ')');
  }
  return 0;
}

function cmdVerify(args) {
  var bad = checkFlags(args, ['--policy', '--verify-key', '--require-signature']);
  if (bad) { console.error(bad); return 2; }
  var dir = positional(args)[0];
  if (!dir) { console.error(usage()); return 2; }
  var extra = [];
  if (opt(args, '--policy')) {
    var policy = policyFromArgs(args);
    if (!policy) return 2;
    extra.push(policy.policy_version);
  }
  var b;
  try { b = lib.readBundleDir(dir); } catch (e) { console.error('Cannot read bundle in ' + dir + ': ' + e.message); return 2; }
  var res = lib.verifyBundle(b.eventsText, b.manifest, { policyVersions: extra });
  printVerify('Bundle ' + dir, res);
  var sig = lib.verifySignature(dir, b.manifest, { verifyKey: opt(args, '--verify-key'), requireSignature: flag(args, '--require-signature') });
  if (sig.checked) {
    if (sig.valid) console.log('Signature: VALID (ed25519, public_key_sha256 ' + sig.public_key_sha256.slice(0, 16) + '...)');
    else {
      console.log('Signature: INVALID (' + sig.problems.length + ' problem(s))');
      sig.problems.forEach(function (p) { console.log('  - signature [' + p.field + ']: ' + p.problem); });
    }
  }
  return res.valid && sig.valid ? 0 : 1;
}

function cmdPolicies() {
  var packs = lib.listPolicyPacks();
  console.log('Built-in policy packs (tools/foundry-adapter/policies/):');
  packs.forEach(function (p) { console.log('  ' + p.name + '  ' + p.policy_version + (p.name === 'default-governance' ? '  (default)' : '')); });
  return 0;
}

function cmdReplay(args) {
  var bad = checkFlags(args, ['--keep', '--policy', '--sign-key']);
  if (bad) { console.error(bad); return 2; }
  var policy = policyFromArgs(args);
  if (!policy) return 2;
  var signKey = opt(args, '--sign-key');
  var t0 = process.hrtime.bigint();
  var keep = opt(args, '--keep');
  var work = keep || fs.mkdtempSync(path.join(os.tmpdir(), 'rathor-audit-replay-'));
  var requests = readRequests(FIXTURES);

  console.log('Rathor.ai governance adapter: local replay (policy ' + policy.policy_version + ')');
  console.log('Pilot-Ready Architecture; requires target Foundry tenant & Ontology mapping.');
  console.log('');
  console.log('1) Evaluate ' + requests.length + ' synthetic sample requests');
  requests.forEach(function (r) {
    var d = lib.evaluate(r, policy);
    var flags = d.trace.filter(function (t) { return t.result !== 'PASS'; }).map(function (t) { return t.rule + ': ' + t.detail; });
    console.log('   ' + String(d.request_id) + '  ' + d.decision.padEnd(6) + '  ' + (flags.length ? flags.join('; ') : 'all 5 rules PASS'));
  });

  var bundleDir = path.join(work, 'bundle');
  var b1 = lib.writeBundle(requests, bundleDir, policy);
  var signed = null;
  if (signKey) {
    try { signed = lib.signBundle(bundleDir, signKey); } catch (e) {
      console.error('Signing failed: ' + e.message);
      if (!keep) fs.rmSync(work, { recursive: true, force: true });
      return 1;
    }
    console.log('   signed with caller-supplied Ed25519 key: signature.json (public_key_sha256=' + signed.public_key_sha256 + ')');
  }
  console.log('');
  console.log('2) Export hash-chained audit bundle to ' + bundleDir);
  console.log('   record_count=' + b1.manifest.record_count + ' head_hash=' + b1.manifest.head_hash);

  var again = lib.buildBundle(readRequests(FIXTURES), policy);
  var same = again.manifest.head_hash === b1.manifest.head_hash && again.eventsText === b1.eventsText;
  console.log('   second run head_hash=' + again.manifest.head_hash + ' (' + (same ? 'identical: deterministic' : 'DIFFERENT') + ')');

  console.log('');
  console.log('3) Verify the exported bundle');
  var rb = lib.readBundleDir(bundleDir);
  var v1 = lib.verifyBundle(rb.eventsText, rb.manifest, { policyVersions: [policy.policy_version] });
  printVerify('   original', v1);
  var sigOk = true;
  if (signed) {
    var pubPath = path.join(work, 'replay-public.pem');
    var pubKey = crypto.createPublicKey(crypto.createPrivateKey(fs.readFileSync(signKey)));
    fs.writeFileSync(pubPath, pubKey.export({ type: 'spki', format: 'pem' }));
    var sv = lib.verifySignature(bundleDir, rb.manifest, { verifyKey: pubPath, requireSignature: true });
    sigOk = sv.valid;
    console.log(sv.valid ? '   signature: VALID (ed25519)' : '   signature: INVALID ' + sv.problems.map(function (p) { return p.problem; }).join('; '));
    fs.rmSync(pubPath, { force: true });
  }

  console.log('');
  console.log('4) Tamper test: change one decision in line 2 from its recorded value');
  var tamperDir = path.join(work, 'bundle-tampered');
  fs.mkdirSync(tamperDir, { recursive: true });
  var lines = rb.eventsText.split('\n');
  var ev = JSON.parse(lines[1]);
  var before = ev.decision;
  ev.decision = before === 'ALLOW' ? 'DENY' : 'ALLOW';
  lines[1] = lib.canonical(ev);
  fs.writeFileSync(path.join(tamperDir, 'events.jsonl'), lines.join('\n'));
  fs.copyFileSync(path.join(bundleDir, 'manifest.json'), path.join(tamperDir, 'manifest.json'));
  if (signed) fs.copyFileSync(path.join(bundleDir, lib.SIGNATURE_FILE), path.join(tamperDir, lib.SIGNATURE_FILE));
  console.log('   line 2 decision ' + before + ' -> ' + ev.decision);
  var tb = lib.readBundleDir(tamperDir);
  var v2 = lib.verifyBundle(tb.eventsText, tb.manifest, { policyVersions: [policy.policy_version] });
  printVerify('   tampered', v2);
  if (signed) {
    var tv = lib.verifySignature(tamperDir, tb.manifest, { verifyKey: (function () {
      var pp = path.join(work, 'replay-public.pem');
      var pk = crypto.createPublicKey(crypto.createPrivateKey(fs.readFileSync(signKey)));
      fs.writeFileSync(pp, pk.export({ type: 'spki', format: 'pem' }));
      return pp;
    })() });
    console.log('   tampered signature: ' + (tv.valid ? 'VALID' : 'INVALID (' + tv.problems.map(function (p) { return p.field; }).join(', ') + ')'));
    if (tv.valid) sigOk = false;
  }

  var ms = Number(process.hrtime.bigint() - t0) / 1e6;
  console.log('');
  var ok = v1.valid && !v2.valid && same && sigOk;
  console.log((ok ? 'REPLAY OK' : 'REPLAY FAILED') + ' in ' + ms.toFixed(0) + ' ms');
  if (!keep) fs.rmSync(work, { recursive: true, force: true });
  return ok ? 0 : 1;
}

function send(res, status, obj) {
  var body = JSON.stringify(obj, null, 2) + '\n';
  res.writeHead(status, { 'content-type': 'application/json; charset=utf-8', 'content-length': Buffer.byteLength(body) });
  res.end(body);
}

/* Reads the body up to MAX_BODY. Resolves { tooLarge: true } as soon as the cap is
   exceeded, without buffering the rest, so the caller can answer 413 cleanly. */
function readBody(req) {
  return new Promise(function (resolve, reject) {
    var chunks = [];
    var size = 0;
    var done = false;
    req.on('data', function (c) {
      if (done) return;
      size += c.length;
      if (size > MAX_BODY) {
        done = true;
        chunks = [];
        req.pause();
        resolve({ tooLarge: true });
        return;
      }
      chunks.push(c);
    });
    req.on('end', function () { if (!done) { done = true; resolve({ text: Buffer.concat(chunks).toString('utf8') }); } });
    req.on('error', function (e) { if (!done) { done = true; reject(e); } });
  });
}

function createServer(policy) {
  policy = policy || lib.DEFAULT_POLICY;
  var server = http.createServer(function (req, res) {
    var url = (req.url || '').split('?')[0];
    if (req.method === 'GET' && url === '/v1/health') {
      return send(res, 200, { status: 'ok', adapter: lib.ADAPTER_NAME, policy_version: policy.policy_version });
    }
    if (req.method === 'POST' && (url === '/v1/governance/evaluate' || url === '/v1/audit/verify')) {
      return readBody(req).then(function (r) {
        if (r.tooLarge) {
          var body413 = JSON.stringify({ error: 'body_too_large', message: 'Request body exceeds the 1 MiB limit' }, null, 2) + '\n';
          res.writeHead(413, { 'content-type': 'application/json; charset=utf-8', 'content-length': Buffer.byteLength(body413), 'connection': 'close' });
          res.end(body413, function () { req.destroy(); });
          return;
        }
        var text = r.text;
        var body;
        try { body = JSON.parse(text); } catch (e) { return send(res, 400, { error: 'invalid_json', message: 'Body is not valid JSON' }); }
        if (url === '/v1/governance/evaluate') return send(res, 200, lib.evaluate(body, policy));
        if (!body || typeof body !== 'object' || !body.manifest || !Array.isArray(body.events)) {
          return send(res, 400, { error: 'invalid_bundle', message: 'Body needs manifest and events' });
        }
        var text2 = body.events.length ? body.events.map(lib.canonical).join('\n') + '\n' : '';
        return send(res, 200, lib.verifyBundle(text2, body.manifest, { policyVersions: [policy.policy_version] }));
      }).catch(function (e) {
        send(res, e.status || 400, { error: e.status === 413 ? 'body_too_large' : 'bad_request', message: e.message });
      });
    }
    send(res, 404, { error: 'not_found', message: 'No such endpoint' });
  });
  return server;
}

function cmdServe(args) {
  var bad = checkFlags(args, ['--port', '--policy']);
  if (bad) { console.error(bad); return 2; }
  var policy = policyFromArgs(args);
  if (!policy) return 2;
  var port = Number(opt(args, '--port') || 8787);
  var server = createServer(policy);
  server.listen(port, '127.0.0.1', function () {
    console.log('Rathor.ai governance adapter listening on http://127.0.0.1:' + server.address().port + ' (loopback only)');
  });
  return null;
}

function main(argv) {
  var cmd = argv[0];
  var args = argv.slice(1);
  switch (cmd) {
    case 'evaluate': return cmdEvaluate(args);
    case 'export': return cmdExport(args);
    case 'verify': return cmdVerify(args);
    case 'replay': return cmdReplay(args);
    case 'serve': return cmdServe(args);
    case 'policies': return cmdPolicies();
    default:
      console.log(usage());
      return cmd === undefined || cmd === '--help' || cmd === '-h' ? 0 : 2;
  }
}

if (require.main === module) {
  var code = main(process.argv.slice(2));
  if (code !== null) process.exitCode = code;
}

module.exports = { createServer: createServer, main: main, FIXTURES: FIXTURES };
