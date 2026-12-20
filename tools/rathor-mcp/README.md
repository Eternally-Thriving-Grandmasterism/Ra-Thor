# RATHOR.AI stdio MCP server (`tools/rathor-mcp/`)

RATHOR.AI™ is a trademark of Autonomicity Games Inc. Model Context Protocol (MCP) and Node.js are trademarks of their respective owners. Claude is a trademark of Anthropic, PBC, and Cursor is a trademark of Anysphere, Inc. Naming them describes compatibility only and does not state or imply any partnership, certification or endorsement.

A small, offline, zero-dependency Model Context Protocol server that speaks JSON-RPC 2.0 over standard input and output (newline-delimited JSON). It exposes the local Rathor.ai governance adapter in `tools/foundry-adapter/` as four read-only MCP tools, so any MCP client can list policy packs, evaluate an action, verify an audit bundle and run the deterministic sample replay. It opens no network port, makes no network calls and holds no credentials.

## Requirements

- Node.js 18 or newer (uses built-in modules only; nothing to install, no `node_modules`).

## Run

```bash
node tools/rathor-mcp/server.js
```

The server reads one JSON-RPC message per line on stdin and writes one response per line on stdout. Diagnostics, if any, go to stderr only. Each input frame is capped at 1 MiB; a larger frame is discarded and answered with a JSON-RPC error (`-32600`) without growing memory.

## Generic client configuration

Most MCP clients accept an `mcpServers` entry like this (use absolute paths):

```json
{
  "mcpServers": {
    "rathor": {
      "command": "node",
      "args": ["/absolute/path/to/Ra-Thor/tools/rathor-mcp/server.js"],
      "env": {
        "RATHOR_MCP_ALLOW_ROOT": "/absolute/path/to/allowed/audit/bundles"
      }
    }
  }
}
```

Drop-in configuration kits for specific clients are planned as a separate change.

## Protocol

| Method | Response |
| --- | --- |
| `initialize` | `protocolVersion` (echoes a supported version, otherwise `2024-11-05`), `capabilities: { tools: {} }`, `serverInfo: { name: "rathor-mcp", version: "0.1.0" }` |
| `notifications/initialized` | none (notification) |
| `ping` | `{}` |
| `tools/list` | the four tools with JSON Schema `inputSchema` |
| `tools/call` | `{ content: [{ type: "text", text: "<JSON>" }], isError }` |

Errors use standard JSON-RPC 2.0 codes: `-32700` parse error, `-32600` invalid request, `-32601` method not found, `-32602` invalid params (including an unknown tool name), `-32603` internal error. Bad tool arguments are returned as a tool result with `isError: true`.

## Tools

| Tool | Arguments | Returns |
| --- | --- | --- |
| `rathor_list_policies` | none | The built-in policy packs in `tools/foundry-adapter/policies/` (`default-governance`, `canadian-residency`, `strict-safety`) with description, policy version and rule counts. |
| `rathor_evaluate_action` | `action` (object, required), `policy` (built-in pack name, optional, default `default-governance`) | `decision` (`ALLOW`, `REVIEW` or `DENY`), `matched_rules`, full `trace`, `input_sha256`, `decision_sha256`. Only built-in pack names are accepted; paths, `..`, `/` and unknown names are rejected. |
| `rathor_verify_audit_bundle` | `bundle_dir` (required), `verify_key_path` (optional, Ed25519 public key PEM), `require_signature` (optional boolean) | Bundle validity, `record_count`, `head_hash`, problems, and signature status. |
| `rathor_replay_demo` | `policy` (optional) | Runs the built-in sample fixture (`tools/foundry-adapter/fixtures/sample-requests.json`) in a temporary directory that is always removed. Returns `head_hash`, `event_count`, `decision_counts` and `policy`. The default policy gives head hash `ad48534d9f00cca66c168c07d990890b72bc893282f0f0996ae30d11ea515171`. |

## Security notes

- **Path confinement.** If `RATHOR_MCP_ALLOW_ROOT` is set, `bundle_dir` and `verify_key_path` must resolve inside that directory. Paths are resolved with `fs.realpathSync`, so a symlink inside the root that points outside it is refused. If the root cannot be resolved, access is refused (fail closed). Paths containing `..` segments are always rejected. Set this variable whenever the server is exposed to an automated client.
- **Public keys only.** `verify_key_path` must be a public key PEM. Private key PEMs (PKCS#8, encrypted PKCS#8, EC and RSA private keys) are rejected before any key parsing.
- **Signature stripping.** A bundle whose `signature.json` was deleted looks like an unsigned bundle. Callers that rely on Ed25519 signatures should pass `require_signature: true`; verification then fails closed when `signature.json` is missing or `verify_key_path` is omitted.
- **Key custody.** Signing keys are generated, held and managed solely by the operator or customer. This server never creates, stores or transmits keys.

## Tests

```bash
node tools/rathor-mcp/test.js
node tests/run-node-tests.js
```

`tests/rathor-mcp-stdio-1.test.js` runs the same suite from the repository test runner used in CI.

## Honesty and scope

This is a local governance evaluation and audit-verification tool. Its decisions and verification results are not legal, regulatory or compliance certification. An Ed25519 signature shows integrity and attestation by the holder of the customer-held key only.
