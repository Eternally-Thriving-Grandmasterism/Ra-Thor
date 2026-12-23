## RATHOR.AI GOVERNANCE CHECKS (CLAUDE SNIPPET)

RATHOR.AI™ is a trademark of Autonomicity Games Inc.

When the `rathor` stdio MCP server is connected, use its tools as follows:

- `rathor_list_policies`: call first when you need to know which built-in policy pack applies (`default-governance`, `canadian-residency`, `strict-safety`).
- `rathor_evaluate_action`: call before proposing or carrying out an action that touches governed infrastructure, data or operations. Pass the structured action and, when relevant, the policy pack name. Report the `decision` (`ALLOW`, `REVIEW` or `DENY`) and `matched_rules` exactly as returned; do not override a `DENY` or treat a `REVIEW` as approved.
- `rathor_verify_audit_bundle`: call when asked to check an audit bundle. Pass `bundle_dir`, and for signed bundles pass `verify_key_path` (the public key PEM only) with `require_signature: true` to guard against signature stripping.
- `rathor_replay_demo`: call to confirm the server is working; the default policy returns head hash `ad48534d9f00cca66c168c07d990890b72bc893282f0f0996ae30d11ea515171`.

The server is read-only on your files (`rathor_replay_demo` creates and deletes a temporary bundle directory). Never ask for, read or paste private signing keys; operators hold their own Ed25519 keys. Results are local governance evaluation and audit verification only, not legal, regulatory or compliance certification.

Claude is a trademark of Anthropic, PBC, and Model Context Protocol is a trademark of its respective owners. This snippet is an independent compatibility template and is not affiliated with, endorsed by, or partnered with Anthropic, PBC.
