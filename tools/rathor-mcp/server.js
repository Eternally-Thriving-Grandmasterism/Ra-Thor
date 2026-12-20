#!/usr/bin/env node
'use strict';
/*
 * rathor-mcp-stdio-1: universal Model Context Protocol (MCP) server over stdio.
 * Exposes the local Rathor.ai governance adapter (tools/foundry-adapter) as MCP tools.
 * Zero dependencies (Node.js built-ins only). Offline. No network listeners.
 *
 *   node tools/rathor-mcp/server.js
 *
 * Transport: newline-delimited JSON-RPC 2.0 on stdin/stdout. Diagnostics go to stderr only.
 * Optional: RATHOR_MCP_ALLOW_ROOT=<dir> confines bundle and key paths read by
 * rathor_verify_audit_bundle to that directory (symlinks resolved).
 */
var fs = require('fs');
var os = require('os');
var path = require('path');
var lib = require('../foundry-adapter/lib.js');

var SERVER_NAME = 'rathor-mcp';
var SERVER_VERSION = '0.1.0';
var PROTOCOL_VERSION = '2024-11-05';
var SUPPORTED_PROTOCOL_VERSIONS = ['2024-11-05', '2025-03-26', '2025-06-18'];
var MAX_FRAME_BYTES = 1024 * 1024;
var POLICY_DIR = path.join(__dirname, '..', 'foundry-adapter', 'policies');
var FIXTURES = path.join(__dirname, '..', 'foundry-adapter', 'fixtures', 'sample-requests.json');
var DEFAULT_POLICY_PACK = 'default-governance';
var BUILTIN_NAME = /^[a-z0-9][a-z0-9-]{0,63}$/;
var PRIVATE_PEM = /-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----/;
var EVALUATION_RULES = ['required_fields', 'schema_validation', 'prohibited_action', 'jurisdiction_residency', 'approval_threshold'];

var HONESTY = 'Local governance evaluation and audit verification only; not legal, regulatory or compliance certification.';

function rpcError(code, message, data) {
  var e = { code: code, message: message };
  if (data !== undefined) e.data = data;
  return e;
}

/* Tool-level failure: reported to the caller as a tool result with isError: true. */
function toolError(msg) {
  var e = new Error(msg);
  e.toolError = true;
  return e;
}

function isPlainObject(v) { return v !== null && typeof v === 'object' && !Array.isArray(v); }

function checkArgs(args, allowed, required) {
  if (args === undefined || args === null) args = {};
  if (!isPlainObject(args)) throw toolError('arguments must be a JSON object');
  var extra = Object.keys(args).filter(function (k) { return allowed.indexOf(k) === -1; }).sort();
  if (extra.length) throw toolError('unknown argument(s): ' + extra.join(', '));
  (required || []).forEach(function (k) {
    if (!(k in args)) throw toolError('missing required argument: ' + k);
  });
  return args;
}

/* Only built-in pack names are accepted: no paths, no "..", no separators. */
function resolvePolicy(name) {
  if (name === undefined || name === null || name === '') name = DEFAULT_POLICY_PACK;
  if (typeof name !== 'string') throw toolError('policy must be a built-in policy pack name (string)');
  if (name.indexOf('..') !== -1 || /[\/\\\0]/.test(name) || !BUILTIN_NAME.test(name)) {
    throw toolError('invalid policy pack name (path traversal or path characters rejected): ' + JSON.stringify(name));
  }
  var names = lib.listPolicyPacks().map(function (p) { return p.name; });
  if (names.indexOf(name) === -1) throw toolError('unknown policy pack: ' + name + ' (built-in packs: ' + names.join(', ') + ')');
  try { return { name: name, policy: lib.loadPolicyPack(name) }; } catch (e) { throw toolError('policy pack error: ' + e.message); }
}

/* ---------- Path guardrails for rathor_verify_audit_bundle ---------- */

function hasTraversal(p) {
  return p.split(/[\/\\]/).some(function (seg) { return seg === '..'; });
}

/* Resolve symlinks of the deepest existing ancestor, then re-append the missing tail. */
function realResolve(p) {
  var abs = path.resolve(p);
  var tail = [];
  var cur = abs;
  for (;;) {
    try {
      var real = fs.realpathSync(cur);
      return tail.length ? path.join.apply(path, [real].concat(tail.reverse())) : real;
    } catch (e) {
      var parent = path.dirname(cur);
      if (parent === cur) return abs;
      tail.push(path.basename(cur));
      cur = parent;
    }
  }
}

function insideRoot(root, target) {
  var rel = path.relative(root, target);
  return rel === '' || (rel.indexOf('..') !== 0 && !path.isAbsolute(rel) && rel.split(path.sep)[0] !== '..');
}

function guardPath(value, label, mustExist) {
  if (typeof value !== 'string' || value.trim() === '') throw toolError(label + ' must be a non-empty string path');
  if (value.indexOf('\0') !== -1) throw toolError(label + ' must not contain NUL bytes');
  if (hasTraversal(value)) throw toolError(label + ' must not contain ".." path segments (path traversal rejected)');
  var resolved = path.resolve(value);
  var allowRoot = process.env.RATHOR_MCP_ALLOW_ROOT;
  if (allowRoot !== undefined && allowRoot !== '') {
    var root;
    try { root = fs.realpathSync(allowRoot); } catch (e) { throw toolError('RATHOR_MCP_ALLOW_ROOT is set but cannot be resolved; refusing access (fail closed)'); }
    if (!insideRoot(root, realResolve(resolved))) {
      throw toolError(label + ' is outside RATHOR_MCP_ALLOW_ROOT; access refused');
    }
  }
  if (mustExist && !fs.existsSync(resolved)) throw toolError(label + ' does not exist: ' + value);
  return resolved;
}

function allowRootReal() {
  var allowRoot = process.env.RATHOR_MCP_ALLOW_ROOT;
  if (allowRoot === undefined || allowRoot === '') return null;
  try { return fs.realpathSync(allowRoot); } catch (e) { throw toolError('RATHOR_MCP_ALLOW_ROOT is set but cannot be resolved; refusing access (fail closed)'); }
}

/* lstat without following symlinks. Returns null when the entry does not exist. */
function lstatOrNull(p) {
  try { return fs.lstatSync(p); } catch (e) {
    if (e && e.code === 'ENOENT') return null;
    throw toolError('cannot inspect ' + p + ': ' + (e && e.code));
  }
}

/* Check a file that will be read. When present (including as a symlink), it must resolve,
   stay inside RATHOR_MCP_ALLOW_ROOT when that is set, and be a regular file (no directories,
   FIFOs, sockets or devices, which could block or mislead reads). Never reads the content.
   Returns true when the entry exists. */
function checkReadableFile(filePath, label, required) {
  var lst = lstatOrNull(filePath);
  if (!lst) {
    if (required) throw toolError(label + ' does not exist');
    return false;
  }
  var real;
  try { real = fs.realpathSync(filePath); } catch (e) {
    throw toolError(label + ' cannot be resolved (broken symlink or unreadable path); access refused');
  }
  var root = allowRootReal();
  if (root !== null && !insideRoot(root, real)) {
    throw toolError(label + ' resolves outside RATHOR_MCP_ALLOW_ROOT; access refused');
  }
  var st;
  try { st = fs.statSync(real); } catch (e) { throw toolError(label + ' cannot be inspected; access refused'); }
  if (!st.isFile()) throw toolError(label + ' is not a regular file; access refused');
  return true;
}

function rejectPrivateKeyPem(keyPath) {
  var text;
  try { text = fs.readFileSync(keyPath, 'utf8'); } catch (e) { throw toolError('cannot read verify_key_path: ' + e.code); }
  if (PRIVATE_PEM.test(text)) {
    throw toolError('verify_key_path must be an Ed25519 public key PEM; a private key PEM was supplied and is rejected');
  }
}

/* ---------- Tools ---------- */

function listPolicies() {
  return lib.listPolicyPacks().map(function (p) {
    var pack = JSON.parse(fs.readFileSync(path.join(POLICY_DIR, p.name + '.json'), 'utf8'));
    return {
      name: p.name,
      policy_version: p.policy_version,
      description: typeof pack.description === 'string' ? pack.description : '',
      default: p.name === DEFAULT_POLICY_PACK,
      rule_count: EVALUATION_RULES.length,
      rules: EVALUATION_RULES.slice(),
      prohibited_action_count: pack.prohibited_actions.length,
      allowed_jurisdiction_count: pack.residency.allowed_jurisdictions.length,
      outside_jurisdiction_result: pack.residency.outside_result,
      impacts_requiring_approval: pack.approval.impacts_requiring_approval.slice()
    };
  });
}

var TOOLS = [
  {
    name: 'rathor_list_policies',
    description: 'List the built-in Rathor.ai governance policy packs (read-only).',
    inputSchema: { type: 'object', properties: {}, additionalProperties: false },
    handler: function (args) {
      checkArgs(args, [], []);
      return { policies: listPolicies(), default_policy: DEFAULT_POLICY_PACK, note: HONESTY };
    }
  },
  {
    name: 'rathor_evaluate_action',
    description: 'Evaluate one structured action request against a built-in policy pack. Returns the decision (ALLOW, REVIEW or DENY), the rule trace and canonical SHA-256 hashes.',
    inputSchema: {
      type: 'object',
      properties: {
        action: {
          type: 'object',
          description: 'The governance request: request_id, actor, action, resource, jurisdiction (strings) and policy_checks (object), optional payload (object).'
        },
        policy: { type: 'string', description: 'Built-in policy pack name. Default: default-governance.', enum: undefined }
      },
      required: ['action'],
      additionalProperties: false
    },
    handler: function (args) {
      args = checkArgs(args, ['action', 'policy'], ['action']);
      if (!isPlainObject(args.action)) throw toolError('action must be a JSON object (the governance request)');
      var pol = resolvePolicy(args.policy);
      var rec = lib.evaluate(args.action, pol.policy);
      return {
        decision: rec.decision,
        request_id: rec.request_id,
        policy: pol.name,
        policy_version: rec.policy_version,
        matched_rules: rec.trace.filter(function (t) { return t.result !== 'PASS'; }),
        trace: rec.trace,
        input_sha256: rec.input_sha256,
        decision_sha256: rec.decision_sha256,
        note: HONESTY
      };
    }
  },
  {
    name: 'rathor_verify_audit_bundle',
    description: 'Verify a Rathor.ai audit bundle directory (events.jsonl + manifest.json, optional signature.json). Optionally check a customer-held Ed25519 signature with verify_key_path (public key PEM only); set require_signature: true to fail closed when the signature is missing.',
    inputSchema: {
      type: 'object',
      properties: {
        bundle_dir: { type: 'string', description: 'Path to the audit bundle directory.' },
        verify_key_path: { type: 'string', description: 'Path to the Ed25519 public key PEM. Private key PEMs are rejected.' },
        require_signature: { type: 'boolean', description: 'Fail closed unless a valid signature.json and verify_key_path are present. Recommended whenever signatures are used, to guard against signature stripping.' }
      },
      required: ['bundle_dir'],
      additionalProperties: false
    },
    handler: function (args) {
      args = checkArgs(args, ['bundle_dir', 'verify_key_path', 'require_signature'], ['bundle_dir']);
      if ('require_signature' in args && typeof args.require_signature !== 'boolean') throw toolError('require_signature must be a boolean');
      if ('verify_key_path' in args && args.verify_key_path !== null && typeof args.verify_key_path !== 'string') throw toolError('verify_key_path must be a string path');
      var requireSig = args.require_signature === true;
      var dir = guardPath(args.bundle_dir, 'bundle_dir', false);
      var st;
      try { st = fs.statSync(dir); } catch (e) { throw toolError('bundle_dir does not exist or cannot be read: ' + args.bundle_dir); }
      if (!st.isDirectory()) throw toolError('bundle_dir is not a directory: ' + args.bundle_dir);
      var keyPath = null;
      if (typeof args.verify_key_path === 'string' && args.verify_key_path !== '') {
        keyPath = guardPath(args.verify_key_path, 'verify_key_path', true);
        checkReadableFile(keyPath, 'verify_key_path', true);
        rejectPrivateKeyPem(keyPath);
      }
      if (requireSig && !keyPath) throw toolError('require_signature is true but verify_key_path was not supplied (fail closed)');
      // Bundle-internal entries are checked individually: symlinks inside an allowed bundle
      // must not reach files outside RATHOR_MCP_ALLOW_ROOT, and non-regular files are refused.
      checkReadableFile(path.join(dir, 'events.jsonl'), 'bundle file events.jsonl', false);
      checkReadableFile(path.join(dir, 'manifest.json'), 'bundle file manifest.json', false);
      var sigPresent = checkReadableFile(path.join(dir, lib.SIGNATURE_FILE), 'bundle file signature.json', false);
      if (requireSig && !sigPresent) throw toolError('require_signature is true but the bundle has no signature.json (fail closed; possible signature stripping)');
      var b;
      try { b = lib.readBundleDir(dir); } catch (e) { throw toolError('cannot read bundle in bundle_dir: ' + e.message); }
      var res = lib.verifyBundle(b.eventsText, b.manifest, {});
      var sig = lib.verifySignature(dir, b.manifest, { verifyKey: keyPath, requireSignature: requireSig });
      var valid = res.valid && sig.valid;
      return {
        valid: valid,
        bundle_valid: res.valid,
        record_count: res.record_count,
        head_hash: res.head_hash,
        problems: res.problems,
        signature: {
          present: sigPresent,
          checked: sig.checked,
          valid: sig.checked ? sig.valid : null,
          public_key_sha256: sig.public_key_sha256 || null,
          problems: sig.problems,
          require_signature: requireSig
        },
        note: HONESTY + ' An Ed25519 signature shows integrity and attestation by the holder of the customer-held key only. Callers using signatures should pass require_signature: true to guard against signature stripping.'
      };
    }
  },
  {
    name: 'rathor_replay_demo',
    description: 'Run the deterministic built-in sample replay (3 synthetic requests) with an optional built-in policy pack in a temporary directory that is always removed. Returns head_hash, event_count and decision counts.',
    inputSchema: {
      type: 'object',
      properties: { policy: { type: 'string', description: 'Built-in policy pack name. Default: default-governance.' } },
      additionalProperties: false
    },
    handler: function (args) {
      args = checkArgs(args, ['policy'], []);
      var pol = resolvePolicy(args.policy);
      var data = JSON.parse(fs.readFileSync(FIXTURES, 'utf8'));
      var requests = Array.isArray(data) ? data : data.requests;
      var work = fs.mkdtempSync(path.join(os.tmpdir(), 'rathor-mcp-replay-'));
      try {
        var bundleDir = path.join(work, 'bundle');
        var b = lib.writeBundle(requests, bundleDir, pol.policy);
        var again = lib.buildBundle(requests, pol.policy);
        var rb = lib.readBundleDir(bundleDir);
        var v = lib.verifyBundle(rb.eventsText, rb.manifest, { policyVersions: [pol.policy.policy_version] });
        var counts = { ALLOW: 0, REVIEW: 0, DENY: 0 };
        requests.forEach(function (r) { var d = lib.evaluate(r, pol.policy).decision; counts[d] = (counts[d] || 0) + 1; });
        var deterministic = again.manifest.head_hash === b.manifest.head_hash && again.eventsText === b.eventsText;
        return {
          ok: v.valid && deterministic,
          policy: pol.name,
          policy_version: pol.policy.policy_version,
          head_hash: b.manifest.head_hash,
          event_count: b.manifest.record_count,
          decision_counts: counts,
          deterministic: deterministic,
          verified: v.valid,
          note: HONESTY
        };
      } finally {
        fs.rmSync(work, { recursive: true, force: true });
      }
    }
  }
];

TOOLS.forEach(function (t) {
  if (t.inputSchema.properties && 'policy' in t.inputSchema.properties) {
    t.inputSchema.properties.policy.enum = ['default-governance', 'canadian-residency', 'strict-safety'];
  }
});

function toolList() {
  return TOOLS.map(function (t) { return { name: t.name, description: t.description, inputSchema: t.inputSchema }; });
}

function findTool(name) {
  for (var i = 0; i < TOOLS.length; i++) if (TOOLS[i].name === name) return TOOLS[i];
  return null;
}

function toolResult(obj, isError) {
  return { content: [{ type: 'text', text: JSON.stringify(obj, null, 2) }], isError: !!isError };
}

/* ---------- JSON-RPC dispatch ---------- */

function handleRequest(msg) {
  var method = msg.method;
  var params = msg.params;
  switch (method) {
    case 'initialize': {
      var requested = isPlainObject(params) && typeof params.protocolVersion === 'string' ? params.protocolVersion : null;
      return {
        protocolVersion: requested && SUPPORTED_PROTOCOL_VERSIONS.indexOf(requested) !== -1 ? requested : PROTOCOL_VERSION,
        capabilities: { tools: {} },
        serverInfo: { name: SERVER_NAME, version: SERVER_VERSION },
        instructions: 'Rathor.ai local governance tools. ' + HONESTY
      };
    }
    case 'ping':
      return {};
    case 'tools/list':
      if (params !== undefined && params !== null && !isPlainObject(params)) throw rpcError(-32602, 'Invalid params: params must be an object');
      return { tools: toolList() };
    case 'tools/call': {
      if (!isPlainObject(params)) throw rpcError(-32602, 'Invalid params: params must be an object');
      if (typeof params.name !== 'string') throw rpcError(-32602, 'Invalid params: name must be a string');
      if (params.arguments !== undefined && params.arguments !== null && !isPlainObject(params.arguments)) {
        throw rpcError(-32602, 'Invalid params: arguments must be an object');
      }
      var tool = findTool(params.name);
      if (!tool) throw rpcError(-32602, 'Invalid params: unknown tool: ' + params.name);
      try {
        return toolResult(tool.handler(params.arguments || {}), false);
      } catch (e) {
        if (e && e.toolError) return toolResult({ error: e.message }, true);
        process.stderr.write('rathor-mcp: internal tool error in ' + tool.name + ': ' + (e && e.message) + '\n');
        return toolResult({ error: 'internal tool error' }, true);
      }
    }
    default:
      if (typeof method === 'string' && method.indexOf('notifications/') === 0) return undefined;
      throw rpcError(-32601, 'Method not found: ' + String(method));
  }
}

/* Handle one parsed message object, or a raw line string. Returns a response object,
   or null when no response should be sent (notifications). Synchronous. */
function handleMessage(input) {
  var msg = input;
  if (typeof input === 'string' || Buffer.isBuffer(input)) {
    try { msg = JSON.parse(String(input)); } catch (e) {
      return { jsonrpc: '2.0', id: null, error: rpcError(-32700, 'Parse error') };
    }
  }
  if (Array.isArray(msg)) return { jsonrpc: '2.0', id: null, error: rpcError(-32600, 'Invalid Request: batch requests are not supported') };
  if (!isPlainObject(msg)) return { jsonrpc: '2.0', id: null, error: rpcError(-32600, 'Invalid Request: message must be a JSON object') };
  var hasId = Object.prototype.hasOwnProperty.call(msg, 'id');
  var id = hasId ? msg.id : null;
  var idOk = !hasId || id === null || typeof id === 'string' || (typeof id === 'number' && isFinite(id));
  if (msg.jsonrpc !== '2.0' || typeof msg.method !== 'string' || !idOk) {
    return { jsonrpc: '2.0', id: idOk ? id : null, error: rpcError(-32600, 'Invalid Request') };
  }
  var isNotification = !hasId;
  if (isNotification) {
    // Notifications never get a response. notifications/initialized and notifications/cancelled are accepted silently.
    return null;
  }
  try {
    var result = handleRequest(msg);
    if (result === undefined) result = {};
    return { jsonrpc: '2.0', id: id, result: result };
  } catch (e) {
    if (e && typeof e.code === 'number' && typeof e.message === 'string' && !(e instanceof Error)) {
      return { jsonrpc: '2.0', id: id, error: e };
    }
    process.stderr.write('rathor-mcp: internal error: ' + (e && e.message) + '\n');
    return { jsonrpc: '2.0', id: id, error: rpcError(-32603, 'Internal error') };
  }
}

/* Newline-delimited framing with a hard 1 MiB per-frame cap. Oversized frames are
   discarded up to the next newline and answered with an error, so memory stays bounded. */
function startStdioServer(input, output) {
  input = input || process.stdin;
  output = output || process.stdout;
  var chunks = [];
  var size = 0;
  var dropping = false;
  var oversizedReported = false;

  function send(obj) { output.write(JSON.stringify(obj) + '\n'); }
  function frameError(code, message) { send({ jsonrpc: '2.0', id: null, error: rpcError(code, message) }); }

  function processLine(lineBuf) {
    var line = lineBuf.toString('utf8');
    if (line.charCodeAt(line.length - 1) === 13) line = line.slice(0, -1);
    if (line.trim() === '') return;
    var resp = handleMessage(line);
    if (resp) send(resp);
  }

  input.on('data', function (chunk) {
    var buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
    var start = 0;
    while (start <= buf.length) {
      var nl = buf.indexOf(10, start);
      var end = nl === -1 ? buf.length : nl;
      var piece = buf.subarray(start, end);
      if (dropping) {
        if (nl === -1) return;
        dropping = false;
        oversizedReported = false;
      } else {
        if (size + piece.length > MAX_FRAME_BYTES) {
          chunks = []; size = 0;
          if (!oversizedReported) { frameError(-32600, 'Invalid Request: frame exceeds the 1 MiB limit'); oversizedReported = true; }
          if (nl === -1) { dropping = true; return; }
          oversizedReported = false;
        } else {
          if (piece.length) { chunks.push(piece); size += piece.length; }
          if (nl !== -1) {
            var lineBuf = chunks.length === 1 ? chunks[0] : Buffer.concat(chunks, size);
            chunks = []; size = 0;
            try { processLine(lineBuf); } catch (e) {
              process.stderr.write('rathor-mcp: internal error: ' + (e && e.message) + '\n');
              frameError(-32603, 'Internal error');
            }
          }
        }
      }
      if (nl === -1) return;
      start = nl + 1;
      if (start > buf.length) return;
    }
  });
  // A final frame without a trailing newline is processed when stdin closes.
  input.on('end', function () {
    if (dropping || size === 0) { chunks = []; size = 0; return; }
    var lineBuf = chunks.length === 1 ? chunks[0] : Buffer.concat(chunks, size);
    chunks = []; size = 0;
    try { processLine(lineBuf); } catch (e) {
      process.stderr.write('rathor-mcp: internal error: ' + (e && e.message) + '\n');
      frameError(-32603, 'Internal error');
    }
  });
  input.on('error', function (e) { process.stderr.write('rathor-mcp: stdin error: ' + e.message + '\n'); });
  return input;
}

if (require.main === module) {
  startStdioServer();
}

module.exports = {
  handleMessage: handleMessage,
  TOOLS: TOOLS,
  startStdioServer: startStdioServer,
  MAX_FRAME_BYTES: MAX_FRAME_BYTES,
  PROTOCOL_VERSION: PROTOCOL_VERSION
};
