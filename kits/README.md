# RATHOR.AI DROP-IN KITS

RATHOR.AI™ is a trademark of Autonomicity Games Inc.

Drop-in configuration templates that connect Claude Desktop, Claude Code and Cursor to the Rathor.ai stdio MCP server (`tools/rathor-mcp/server.js`) for local governance checks and audit-bundle verification.

## What is in this folder

| Path | Purpose |
| --- | --- |
| `kits/claude/README.md` | Setup guide for Claude Desktop and Claude Code. |
| `kits/claude/claude_desktop_config.example.json` | Template for the Claude Desktop `claude_desktop_config.json` (absolute paths). |
| `kits/claude/mcp.example.json` | Template for a project-level Claude Code `.mcp.json` (paths relative to the project root). |
| `kits/claude/CLAUDE.snippet.md` | Short governance snippet to paste into your own `CLAUDE.md`. |
| `kits/cursor/README.md` | Setup guide for Cursor. |
| `kits/cursor/mcp.example.json` | Template for a project-level Cursor `.cursor/mcp.json`. |
| `kits/cursor/rathor-governance.mdc` | Cursor rule that tells the agent when to call the Rathor.ai tools. |

## How the kits work

Both kits launch the same stdio MCP server:

```bash
node tools/rathor-mcp/server.js
```

The client starts that process and talks to it over local standard input and output (newline-delimited JSON-RPC 2.0). There is no network port, no network call and no npm install. The server exposes four tools:

| Tool | Use |
| --- | --- |
| `rathor_list_policies` | List the built-in policy packs (`default-governance`, `canadian-residency`, `strict-safety`). |
| `rathor_evaluate_action` | Evaluate one structured action against a built-in policy pack (`ALLOW`, `REVIEW` or `DENY`). |
| `rathor_verify_audit_bundle` | Verify a local audit bundle directory, optionally checking a customer-held Ed25519 signature. |
| `rathor_replay_demo` | Run the built-in deterministic sample replay and return its `head_hash`. |

The server is read-only on your files: it does not modify policy packs, audit bundles or keys. One temporary exception: `rathor_replay_demo` creates and deletes a temporary bundle directory in the operating system's temp folder while it runs.

## 60-second quickstart

1. Check Node.js is 18 or newer: `node --version`. No npm install is needed.
2. From the Ra-Thor repository root, create a folder for audit bundles: `mkdir -p audit-bundles`.
3. Copy the template for your client:
   - Claude Desktop: copy `kits/claude/claude_desktop_config.example.json` to your Claude Desktop configuration file and replace the `/ABS/PATH/TO/...` placeholders with absolute paths.
   - Claude Code: `cp kits/claude/mcp.example.json .mcp.json`
   - Cursor: `mkdir -p .cursor/rules && cp kits/cursor/mcp.example.json .cursor/mcp.json && cp kits/cursor/rathor-governance.mdc .cursor/rules/`
4. Restart or reload the client, then ask: "Use rathor_replay_demo and report the head_hash." The default policy returns `ad48534d9f00cca66c168c07d990890b72bc893282f0f0996ae30d11ea515171`.

See `kits/claude/README.md` and `kits/cursor/README.md` for step-by-step instructions.

## RATHOR_MCP_ALLOW_ROOT

Set `RATHOR_MCP_ALLOW_ROOT` in the server's `env` to the directory that holds your audit bundles and public verification keys. When it is set, `rathor_verify_audit_bundle` refuses any `bundle_dir` or `verify_key_path` (and any bundle file or key reached through a symlink) that resolves outside that directory, and refuses access if the directory cannot be resolved. Best practice: always set it when an automated client can call the server, point it at a dedicated folder, and keep private signing keys outside it (verification only ever needs the public key PEM).

## Tests

```bash
node tests/rathor-dropin-kits-1.test.js
node tests/run-node-tests.js
```

The kit test parses the three JSON templates, audits every file under `kits/` for personal paths, key material and wording, checks the Cursor rule frontmatter, and starts the server from each project-level template to run `initialize`, `tools/list` and `rathor_replay_demo`.

## Notices

RATHOR.AI™ is a trademark of Autonomicity Games Inc. Model Context Protocol (MCP) and Node.js are trademarks of their respective owners. Claude is a trademark of Anthropic, PBC, and Cursor is a trademark of Anysphere, Inc. These kits are independent compatibility templates and are not affiliated with, endorsed by, or partnered with Anthropic, PBC or Anysphere, Inc.; naming Claude, Cursor or MCP describes compatibility only.

Rathor.ai tooling is local governance evaluation and audit-verification tooling. Its decisions, verification results and Ed25519 signatures are not legal, regulatory or compliance certification. Signing keys are generated, held and managed solely by the operator or customer; the server never creates, stores or transmits keys, and no keys are included in these kits. Callers verifying signed bundles should pass `require_signature: true` to guard against signature stripping (a bundle whose `signature.json` was deleted otherwise looks like an unsigned bundle).
