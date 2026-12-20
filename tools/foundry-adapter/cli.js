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
 *   node tools/foundry-adapter/cli.js serve [--port 8787]
 */
var fs = require('fs');
var os = require('os');
var path = require('path');
var http = require('http');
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
    '  node tools/foundry-adapter/cli.js serve [--port 8787]   (loopback 127.0.0.1 only)'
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
  var file = args[0];
  if (!file) { console.error(usage()); return 2; }
  var out = readRequests(file).map(lib.evaluate);
  console.log(JSON.stringify(out, null, 2));
  return 0;
}

function cmdExport(args) {
  var file = args[0];
  var outDir = opt(args, '--out');
  if (!file || !outDir || file.indexOf('--') === 0) { console.error(usage()); return 2; }
  var b = lib.writeBundle(readRequests(file), outDir);
  console.log('Wrote ' + path.join(outDir, 'events.jsonl') + ' and ' + path.join(outDir, 'manifest.json'));
  console.log('record_count=' + b.manifest.record_count + ' head_hash=' + b.manifest.head_hash);
  return 0;
}

function cmdVerify(args) {
  var dir = args[0];
  if (!dir) { console.error(usage()); return 2; }
  var b;
  try { b = lib.readBundleDir(dir); } catch (e) { console.error('Cannot read bundle in ' + dir + ': ' + e.message); return 2; }
  var res = lib.verifyBundle(b.eventsText, b.manifest);
  printVerify('Bundle ' + dir, res);
  return res.valid ? 0 : 1;
}

function cmdReplay(args) {
  var t0 = process.hrtime.bigint();
  var keep = opt(args, '--keep');
  var work = keep || fs.mkdtempSync(path.join(os.tmpdir(), 'rathor-audit-replay-'));
  var requests = readRequests(FIXTURES);

  console.log('Rathor.ai governance adapter: local replay (policy ' + lib.POLICY_VERSION + ')');
  console.log('Pilot-Ready Architecture; requires target Foundry tenant & Ontology mapping.');
  console.log('');
  console.log('1) Evaluate ' + requests.length + ' synthetic sample requests');
  requests.forEach(function (r) {
    var d = lib.evaluate(r);
    var flags = d.trace.filter(function (t) { return t.result !== 'PASS'; }).map(function (t) { return t.rule + ': ' + t.detail; });
    console.log('   ' + String(d.request_id) + '  ' + d.decision.padEnd(6) + '  ' + (flags.length ? flags.join('; ') : 'all 5 rules PASS'));
  });

  var bundleDir = path.join(work, 'bundle');
  var b1 = lib.writeBundle(requests, bundleDir);
  console.log('');
  console.log('2) Export hash-chained audit bundle to ' + bundleDir);
  console.log('   record_count=' + b1.manifest.record_count + ' head_hash=' + b1.manifest.head_hash);

  var again = lib.buildBundle(readRequests(FIXTURES));
  var same = again.manifest.head_hash === b1.manifest.head_hash && again.eventsText === b1.eventsText;
  console.log('   second run head_hash=' + again.manifest.head_hash + ' (' + (same ? 'identical: deterministic' : 'DIFFERENT') + ')');

  console.log('');
  console.log('3) Verify the exported bundle');
  var rb = lib.readBundleDir(bundleDir);
  var v1 = lib.verifyBundle(rb.eventsText, rb.manifest);
  printVerify('   original', v1);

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
  console.log('   line 2 decision ' + before + ' -> ' + ev.decision);
  var tb = lib.readBundleDir(tamperDir);
  var v2 = lib.verifyBundle(tb.eventsText, tb.manifest);
  printVerify('   tampered', v2);

  var ms = Number(process.hrtime.bigint() - t0) / 1e6;
  console.log('');
  var ok = v1.valid && !v2.valid && same;
  console.log((ok ? 'REPLAY OK' : 'REPLAY FAILED') + ' in ' + ms.toFixed(0) + ' ms');
  if (!keep) fs.rmSync(work, { recursive: true, force: true });
  return ok ? 0 : 1;
}

function send(res, status, obj) {
  var body = JSON.stringify(obj, null, 2) + '\n';
  res.writeHead(status, { 'content-type': 'application/json; charset=utf-8', 'content-length': Buffer.byteLength(body) });
  res.end(body);
}

function readBody(req) {
  return new Promise(function (resolve, reject) {
    var chunks = [];
    var size = 0;
    req.on('data', function (c) {
      size += c.length;
      if (size > MAX_BODY) { reject(Object.assign(new Error('too large'), { status: 413 })); req.destroy(); return; }
      chunks.push(c);
    });
    req.on('end', function () { resolve(Buffer.concat(chunks).toString('utf8')); });
    req.on('error', reject);
  });
}

function createServer() {
  return http.createServer(function (req, res) {
    var url = (req.url || '').split('?')[0];
    if (req.method === 'GET' && url === '/v1/health') {
      return send(res, 200, { status: 'ok', adapter: lib.ADAPTER_NAME, policy_version: lib.POLICY_VERSION });
    }
    if (req.method === 'POST' && (url === '/v1/governance/evaluate' || url === '/v1/audit/verify')) {
      return readBody(req).then(function (text) {
        var body;
        try { body = JSON.parse(text); } catch (e) { return send(res, 400, { error: 'invalid_json', message: 'Body is not valid JSON' }); }
        if (url === '/v1/governance/evaluate') return send(res, 200, lib.evaluate(body));
        if (!body || typeof body !== 'object' || !body.manifest || !Array.isArray(body.events)) {
          return send(res, 400, { error: 'invalid_bundle', message: 'Body needs manifest and events' });
        }
        var text2 = body.events.length ? body.events.map(lib.canonical).join('\n') + '\n' : '';
        return send(res, 200, lib.verifyBundle(text2, body.manifest));
      }).catch(function (e) {
        send(res, e.status || 400, { error: e.status === 413 ? 'body_too_large' : 'bad_request', message: e.message });
      });
    }
    send(res, 404, { error: 'not_found', message: 'No such endpoint' });
  });
}

function cmdServe(args) {
  var port = Number(opt(args, '--port') || 8787);
  var server = createServer();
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
