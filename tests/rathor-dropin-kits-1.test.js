#!/usr/bin/env node
/* rathor-dropin-kits-1: zero-dependency checks for the Claude and Cursor drop-in kits in kits/. */
'use strict';
var fs = require('fs');
var os = require('os');
var path = require('path');
var cp = require('child_process');
var readline = require('readline');

var ROOT = path.join(__dirname, '..');
var KITS = path.join(ROOT, 'kits');
var EXPECTED_HEAD = 'ad48534d9f00cca66c168c07d990890b72bc893282f0f0996ae30d11ea515171';
var TOOLS = ['rathor_list_policies', 'rathor_evaluate_action', 'rathor_verify_audit_bundle', 'rathor_replay_demo'];
var JSON_TEMPLATES = [
  'kits/claude/claude_desktop_config.example.json',
  'kits/claude/mcp.example.json',
  'kits/cursor/mcp.example.json'
];
var NOTICE_FILES = ['kits/README.md', 'kits/claude/README.md', 'kits/cursor/README.md'];

var passed = 0;
var failed = 0;
function check(name, cond, detail) {
  if (cond) { passed++; console.log('ok   ' + name); }
  else { failed++; console.log('FAIL ' + name + (detail ? ' -- ' + detail : '')); }
}
function read(rel) { return fs.readFileSync(path.join(ROOT, rel), 'utf8'); }
function isObj(v) { return v !== null && typeof v === 'object' && !Array.isArray(v); }

function walk(dir, out) {
  fs.readdirSync(dir).sort().forEach(function (n) {
    var p = path.join(dir, n);
    var st = fs.lstatSync(p);
    if (st.isDirectory()) walk(p, out);
    else out.push(p);
  });
  return out;
}

/* 1. JSON templates */
var parsed = {};
JSON_TEMPLATES.forEach(function (rel) {
  var cfg = null;
  try { cfg = JSON.parse(read(rel)); } catch (e) { check(rel + ' parses as JSON', false, e.message); return; }
  check(rel + ' parses as JSON', true);
  parsed[rel] = cfg;
  var srv = isObj(cfg) && isObj(cfg.mcpServers) ? cfg.mcpServers.rathor : null;
  check(rel + ' has mcpServers.rathor', isObj(srv));
  if (!isObj(srv)) return;
  check(rel + ' command is "node"', srv.command === 'node', JSON.stringify(srv.command));
  check(rel + ' args reference tools/rathor-mcp/server.js',
    Array.isArray(srv.args) && srv.args.length === 1 && typeof srv.args[0] === 'string' &&
    srv.args[0].replace(/\\/g, '/').endsWith('tools/rathor-mcp/server.js'));
  check(rel + ' env.RATHOR_MCP_ALLOW_ROOT present',
    isObj(srv.env) && typeof srv.env.RATHOR_MCP_ALLOW_ROOT === 'string' && srv.env.RATHOR_MCP_ALLOW_ROOT.length > 0);
});
(function () {
  var d = parsed['kits/claude/claude_desktop_config.example.json'];
  var s = d && d.mcpServers && d.mcpServers.rathor;
  check('desktop template uses scrubbed absolute placeholders',
    !!s && s.args[0] === '/ABS/PATH/TO/Ra-Thor/tools/rathor-mcp/server.js' && s.env.RATHOR_MCP_ALLOW_ROOT === '/ABS/PATH/TO/AUDIT_BUNDLES');
  ['kits/claude/mcp.example.json', 'kits/cursor/mcp.example.json'].forEach(function (rel) {
    var c = parsed[rel];
    var e = c && c.mcpServers && c.mcpServers.rathor;
    check(rel + ' uses project-relative paths',
      !!e && e.args[0] === './tools/rathor-mcp/server.js' && e.env.RATHOR_MCP_ALLOW_ROOT === './audit-bundles');
  });
})();

/* 2. Audit every file under kits/ */
var kitFiles = fs.existsSync(KITS) ? walk(KITS, []) : [];
check('kits/ exists and has files', kitFiles.length >= 8, 'found ' + kitFiles.length);
var PERSONAL = ['/home/', '/Users/', '/workspace/', 'C:\\Users\\'];
var SECRETS = ['BEGIN PRIVATE KEY', 'sk_', 'ghp_', 'xoxb-'];
kitFiles.forEach(function (p) {
  var rel = path.relative(ROOT, p).replace(/\\/g, '/');
  var text = fs.readFileSync(p, 'utf8');
  PERSONAL.forEach(function (bad) { check(rel + ' has no personal path ' + JSON.stringify(bad), text.indexOf(bad) === -1); });
  SECRETS.forEach(function (bad) { check(rel + ' has no secret marker ' + bad, text.indexOf(bad) === -1); });
  check(rel + ' has no RATHOR.AI\u00AE', text.indexOf('RATHOR.AI\u00AE') === -1 && !/RATHOR\.AI\s*\(R\)/i.test(text));
  check(rel + ' has no AGI claim', !/\bAGI\b/i.test(text) && !/artificial general intelligence/i.test(text));
  check(rel + ' does not say "universal MCP server"', !/universal MCP server/i.test(text));
  check(rel + ' does not mention xAI', !/\bxAI\b/.test(text));
});
NOTICE_FILES.forEach(function (rel) {
  var text = fs.existsSync(path.join(ROOT, rel)) ? read(rel) : '';
  check(rel + ' has exact trademark line', text.indexOf('RATHOR.AI\u2122 is a trademark of Autonomicity Games Inc.') !== -1);
  check(rel + ' attributes Claude to Anthropic, PBC', text.indexOf('Claude is a trademark of Anthropic, PBC') !== -1);
  check(rel + ' attributes Cursor to Anysphere, Inc.', text.indexOf('Cursor is a trademark of Anysphere, Inc.') !== -1);
  check(rel + ' attributes Model Context Protocol and Node.js', text.indexOf('Model Context Protocol (MCP) and Node.js are trademarks of their respective owners') !== -1);
  check(rel + ' has non-endorsement wording', /independent compatibility templates and are not affiliated with, endorsed by, or partnered with Anthropic, PBC or Anysphere, Inc\./.test(text));
  check(rel + ' has non-certification wording', text.indexOf('not legal, regulatory or compliance certification') !== -1);
  check(rel + ' has key-custody wording', /held and managed solely by the operator or customer/.test(text));
  check(rel + ' recommends require_signature: true', text.indexOf('`require_signature: true`') !== -1);
  check(rel + ' says "stdio MCP server"', text.indexOf('stdio MCP server') !== -1);
  check(rel + ' says "read-only on your files"', text.indexOf('read-only on your files') !== -1);
  check(rel + ' notes replay demo temp directory', /`rathor_replay_demo` creates and deletes a temporary bundle directory/.test(text));
});

/* 3. Cursor rule frontmatter */
(function () {
  var rel = 'kits/cursor/rathor-governance.mdc';
  var text = fs.existsSync(path.join(ROOT, rel)) ? read(rel) : '';
  var m = /^---\r?\n([\s\S]*?)\r?\n---\r?\n/.exec(text);
  check(rel + ' has YAML frontmatter', !!m);
  if (!m) return;
  var fm = {};
  m[1].split(/\r?\n/).forEach(function (line) {
    var i = line.indexOf(':');
    if (i > 0) fm[line.slice(0, i).trim()] = line.slice(i + 1).trim();
  });
  check(rel + ' frontmatter has description', typeof fm.description === 'string' && fm.description.length > 0);
  check(rel + ' frontmatter alwaysApply: false', fm.alwaysApply === 'false');
  TOOLS.forEach(function (t) { check(rel + ' mentions ' + t, text.indexOf(t) !== -1); });
  check(rel + ' recommends require_signature: true', text.indexOf('require_signature: true') !== -1);
})();
(function () {
  var rel = 'kits/claude/CLAUDE.snippet.md';
  var text = fs.existsSync(path.join(ROOT, rel)) ? read(rel) : '';
  TOOLS.forEach(function (t) { check(rel + ' mentions ' + t, text.indexOf(t) !== -1); });
  check(rel + ' recommends require_signature: true', text.indexOf('require_signature: true') !== -1);
})();

/* 4. End-to-end stdio smoke test from each project-level template */
function smoke(rel) {
  return new Promise(function (resolve) {
    var cfg;
    try { cfg = JSON.parse(read(rel)); } catch (e) { check(rel + ' smoke: template parses', false); return resolve(); }
    var srv = cfg.mcpServers && cfg.mcpServers.rathor;
    if (!srv) { check(rel + ' smoke: template has rathor server', false); return resolve(); }
    var tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'rathor-kits-'));
    var env = Object.assign({}, process.env, srv.env || {}, { RATHOR_MCP_ALLOW_ROOT: tmp });
    var cmd = srv.command === 'node' ? process.execPath : srv.command;
    var child = cp.spawn(cmd, srv.args, { cwd: ROOT, env: env, stdio: ['pipe', 'pipe', 'pipe'] });
    var pending = {};
    var nextId = 1;
    var stderr = '';
    var badStdout = 0;
    child.stderr.on('data', function (d) { stderr += d; });
    var rl = readline.createInterface({ input: child.stdout });
    rl.on('line', function (line) {
      if (!line.trim()) return;
      var msg;
      try { msg = JSON.parse(line); } catch (e) { badStdout++; return; }
      if (msg && msg.id !== undefined && pending[msg.id]) { var f = pending[msg.id]; delete pending[msg.id]; f(msg); }
    });
    function send(obj) { child.stdin.write(JSON.stringify(obj) + '\n'); }
    function request(method, params) {
      return new Promise(function (res, rej) {
        var id = nextId++;
        var timer = setTimeout(function () { delete pending[id]; rej(new Error('timeout waiting for ' + method)); }, 20000);
        pending[id] = function (m) { clearTimeout(timer); res(m); };
        send({ jsonrpc: '2.0', id: id, method: method, params: params || {} });
      });
    }
    function toolJson(m) {
      var r = m && m.result;
      if (!r || !Array.isArray(r.content) || !r.content[0]) return null;
      try { return { isError: r.isError === true, body: JSON.parse(r.content[0].text) }; } catch (e) { return null; }
    }
    (async function () {
      try {
        var init = await request('initialize', { protocolVersion: '2024-11-05', capabilities: {}, clientInfo: { name: 'rathor-kits-test', version: '0' } });
        check(rel + ' smoke: initialize returns rathor-mcp', !!(init.result && init.result.serverInfo && init.result.serverInfo.name === 'rathor-mcp'), JSON.stringify(init));
        send({ jsonrpc: '2.0', method: 'notifications/initialized' });
        var list = await request('tools/list');
        var names = list.result && Array.isArray(list.result.tools) ? list.result.tools.map(function (t) { return t.name; }) : [];
        TOOLS.forEach(function (t) { check(rel + ' smoke: tools/list includes ' + t, names.indexOf(t) !== -1, names.join(',')); });
        check(rel + ' smoke: tools/list has exactly 4 tools', names.length === 4, String(names.length));
        var rep = toolJson(await request('tools/call', { name: 'rathor_replay_demo', arguments: {} }));
        check(rel + ' smoke: rathor_replay_demo succeeds', !!rep && !rep.isError, JSON.stringify(rep));
        check(rel + ' smoke: replay head_hash is ' + EXPECTED_HEAD, !!rep && !!rep.body && rep.body.head_hash === EXPECTED_HEAD, rep && rep.body && rep.body.head_hash);
        var pol = toolJson(await request('tools/call', { name: 'rathor_list_policies', arguments: {} }));
        check(rel + ' smoke: rathor_list_policies returns 3 packs', !!pol && !pol.isError && !!pol.body.policies && pol.body.policies.length === 3);
        check(rel + ' smoke: stdout is clean JSON-RPC', badStdout === 0, 'bad lines ' + badStdout);
      } catch (e) {
        check(rel + ' smoke: completed without error', false, e.message + ' stderr: ' + stderr.slice(0, 300));
      } finally {
        child.stdin.end();
        var kill = setTimeout(function () { child.kill('SIGKILL'); }, 3000);
        child.on('exit', function (code) {
          clearTimeout(kill);
          check(rel + ' smoke: server exits cleanly on stdin close', code === 0, 'code ' + code);
          try { fs.rmSync(tmp, { recursive: true, force: true }); } catch (e) {}
          resolve();
        });
      }
    })();
  });
}

(async function () {
  await smoke('kits/claude/mcp.example.json');
  await smoke('kits/cursor/mcp.example.json');
  console.log('\n' + passed + ' passed, ' + failed + ' failed');
  process.exit(failed ? 1 : 0);
})();
