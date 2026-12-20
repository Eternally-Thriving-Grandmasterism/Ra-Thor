# RATHOR.AI CLAUDE DROP-IN KIT

RATHOR.AI™ is a trademark of Autonomicity Games Inc.

This kit connects Claude Desktop and Claude Code to the Rathor.ai stdio MCP server (`tools/rathor-mcp/server.js`) so Claude can list policy packs, evaluate actions, verify audit bundles and run the sample replay locally.

## Requirements

- Node.js 18 or newer on your `PATH` (`node --version`). Nothing to install with npm.
- A local copy of the Ra-Thor repository.

## Claude Desktop

1. Locate the Claude Desktop configuration file for your operating system:
   - macOS: the `Claude/claude_desktop_config.json` file in your user Library's Application Support folder.
   - Windows: the `Claude\claude_desktop_config.json` file in your roaming application data folder.
   - Linux: the `Claude/claude_desktop_config.json` file in your user configuration folder.
2. Copy the contents of `kits/claude/claude_desktop_config.example.json` into that file. If the file already has an `mcpServers` object, add the `"rathor"` entry next to your other servers.
3. Replace `/ABS/PATH/TO/Ra-Thor/tools/rathor-mcp/server.js` with the absolute path to `tools/rathor-mcp/server.js` in your Ra-Thor copy, and `/ABS/PATH/TO/AUDIT_BUNDLES` with the absolute path to the folder that holds your audit bundles.
4. Fully quit and restart Claude Desktop. The Rathor.ai tools should appear in the tools menu.

## Claude Code

1. From your project root (the Ra-Thor repository root, or a project that contains it), copy the template:
   ```bash
   cp kits/claude/mcp.example.json .mcp.json
   mkdir -p audit-bundles
   ```
2. The template uses paths relative to the project root: `./tools/rathor-mcp/server.js` and `RATHOR_MCP_ALLOW_ROOT: "./audit-bundles"`. Adjust them if your layout differs.
3. Start Claude Code in the project and approve the `rathor` server when prompted. Run `/mcp` to confirm the server is connected.
4. Optional: paste `kits/claude/CLAUDE.snippet.md` into your project's `CLAUDE.md` so Claude knows when to call each tool.

## Example prompts

- "Use rathor_list_policies and summarise the built-in policy packs."
- "Use rathor_evaluate_action with policy canadian-residency on this action: `{\"request_id\": \"SYN-CA-0001\", \"actor\": \"grid-operations-scheduler\", \"action\": \"schedule_maintenance_window\", \"resource\": \"substation-north-feeder-3\", \"jurisdiction\": \"CA-ON\", \"policy_checks\": {\"impact\": \"low\", \"approval_ref\": null, \"data_classification\": \"operational\"}}`. Report the decision and matched rules."
- "Use rathor_replay_demo and tell me the head_hash. The default policy should give `ad48534d9f00cca66c168c07d990890b72bc893282f0f0996ae30d11ea515171`."
- "Use rathor_verify_audit_bundle on `audit-bundles/my-bundle` with `verify_key_path` set to my public key PEM and `require_signature: true`, and report whether it is valid."

## Scope

The server is read-only on your files. `rathor_replay_demo` creates and deletes a temporary bundle directory while it runs. Always set `RATHOR_MCP_ALLOW_ROOT` to the folder holding your audit bundles.

## Notices

RATHOR.AI™ is a trademark of Autonomicity Games Inc. Model Context Protocol (MCP) and Node.js are trademarks of their respective owners. Claude is a trademark of Anthropic, PBC, and Cursor is a trademark of Anysphere, Inc. These kits are independent compatibility templates and are not affiliated with, endorsed by, or partnered with Anthropic, PBC or Anysphere, Inc.; naming Claude, Cursor or MCP describes compatibility only.

Rathor.ai tooling is local governance evaluation and audit-verification tooling. Its decisions, verification results and Ed25519 signatures are not legal, regulatory or compliance certification. Signing keys are generated, held and managed solely by the operator or customer; the server never creates, stores or transmits keys, and no keys are included in these kits. Callers verifying signed bundles should pass `require_signature: true` to guard against signature stripping (a bundle whose `signature.json` was deleted otherwise looks like an unsigned bundle).
