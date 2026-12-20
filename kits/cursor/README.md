# RATHOR.AI CURSOR DROP-IN KIT

RATHOR.AI™ is a trademark of Autonomicity Games Inc.

This kit connects Cursor to the Rathor.ai stdio MCP server (`tools/rathor-mcp/server.js`) so the Cursor agent can list policy packs, evaluate actions, verify audit bundles and run the sample replay locally, guided by a project rule.

## Requirements

- Node.js 18 or newer on your `PATH` (`node --version`). Nothing to install with npm.
- A local copy of the Ra-Thor repository opened as the project (or a project that contains it at `./tools/rathor-mcp/server.js`).

## Setup

1. From the project root, copy the templates:
   ```bash
   mkdir -p .cursor/rules audit-bundles
   cp kits/cursor/mcp.example.json .cursor/mcp.json
   cp kits/cursor/rathor-governance.mdc .cursor/rules/rathor-governance.mdc
   ```
2. The MCP template uses paths relative to the project root: `./tools/rathor-mcp/server.js` and `RATHOR_MCP_ALLOW_ROOT: "./audit-bundles"`. Adjust them if your layout differs. If `.cursor/mcp.json` already exists, merge the `"rathor"` entry into its `mcpServers` object.
3. Open Cursor Settings, go to the MCP / Tools section, and enable the `rathor` server (reload the window if it does not appear).
4. The rule file uses `alwaysApply: false`, so attach it when needed by mentioning `@rathor-governance` in a chat, or set `alwaysApply: true` if your team wants it on every request.

## Quick verification

1. In the MCP settings, confirm `rathor` shows four tools: `rathor_list_policies`, `rathor_evaluate_action`, `rathor_verify_audit_bundle` and `rathor_replay_demo`.
2. Ask: "@rathor-governance Use rathor_replay_demo and report the head_hash." The default policy returns `ad48534d9f00cca66c168c07d990890b72bc893282f0f0996ae30d11ea515171`.
3. Ask: "Use rathor_list_policies." You should see `default-governance`, `canadian-residency` and `strict-safety`.
4. From a terminal, `node tests/rathor-dropin-kits-1.test.js` checks the templates and runs the same server handshake.

## Scope

The server is read-only on your files. `rathor_replay_demo` creates and deletes a temporary bundle directory while it runs. Always set `RATHOR_MCP_ALLOW_ROOT` to the folder holding your audit bundles.

## Notices

RATHOR.AI™ is a trademark of Autonomicity Games Inc. Model Context Protocol (MCP) and Node.js are trademarks of their respective owners. Claude is a trademark of Anthropic, PBC, and Cursor is a trademark of Anysphere, Inc. These kits are independent compatibility templates and are not affiliated with, endorsed by, or partnered with Anthropic, PBC or Anysphere, Inc.; naming Claude, Cursor or MCP describes compatibility only.

Rathor.ai tooling is local governance evaluation and audit-verification tooling. Its decisions, verification results and Ed25519 signatures are not legal, regulatory or compliance certification. Signing keys are generated, held and managed solely by the operator or customer; the server never creates, stores or transmits keys, and no keys are included in these kits. Callers verifying signed bundles should pass `require_signature: true` to guard against signature stripping (a bundle whose `signature.json` was deleted otherwise looks like an unsigned bundle).
