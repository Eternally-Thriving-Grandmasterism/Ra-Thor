# Rathor.ai governance adapter and audit bundle exporter (local CLI)

> **Pilot-Ready Architecture; requires target Foundry tenant & Ontology mapping.**

A small, offline, zero-dependency Node.js tool. It evaluates structured governance requests with fixed rules, writes a tamper-evident SHA-256 hash-chained audit bundle, verifies that bundle, and replays the whole flow in one command. It makes no network calls, holds no credentials, and does not connect to Foundry or AIP. The matching contract is the Stage 1 governance adapter contract proposed for `docs/integrations/` in a separate change.

## Live demo (under 2 minutes)

```bash
node tools/foundry-adapter/cli.js replay
```

The replay evaluates three synthetic Canadian infrastructure scenarios (one `ALLOW`, one `REVIEW`, one `DENY`), exports the bundle, runs it a second time to show the same `head_hash`, verifies it, then changes one decision and shows the verifier catch it and name the line.

## Commands

| Command | What it does |
|---|---|
| `node tools/foundry-adapter/cli.js evaluate <requests.json>` | Prints the decision, rule-by-rule trace, `input_sha256` and `decision_sha256` for each request. |
| `node tools/foundry-adapter/cli.js export <requests.json> --out <dir>` | Writes `events.jsonl` and `manifest.json` into `<dir>`. Read-only on the input. |
| `node tools/foundry-adapter/cli.js verify <dir>` | Recomputes every hash link and the manifest values. Exit 0 if valid; otherwise non-zero and lists each changed line and field. |
| `node tools/foundry-adapter/cli.js replay [--keep <dir>]` | Full demo above. `--keep` keeps the exported and tampered bundles. |
| `node tools/foundry-adapter/cli.js serve [--port 8787]` | Optional local HTTP mode on `127.0.0.1` only: `GET /v1/health`, `POST /v1/governance/evaluate`, `POST /v1/audit/verify`. |

## Files

- `lib.js`: canonical JSON, SHA-256, the five policy rules, bundle builder and verifier.
- `cli.js`: command line and loopback HTTP mode.
- `fixtures/sample-requests.json`: three synthetic requests. No real people, organisations or clients.
- `tests/foundry-adapter-cli-1.test.js`: automated checks, run by `node tests/run-node-tests.js`.

## Bundle format

- `events.jsonl`: one canonical JSON object per line with `seq`, `prev_hash` (64 zeros on the first line), `request_id`, `input_sha256`, `decision`, `decision_sha256`, `decision_record` and `event_hash`. `event_hash` is the SHA-256 of the canonical JSON of the line without `event_hash`.
- `manifest.json`: `bundle_version`, `record_count`, `genesis_hash`, `head_hash`, `events_sha256` (SHA-256 of the exact `events.jsonl` bytes) and `policy_version`.
- Canonical JSON means object keys sorted, arrays kept in order, and no whitespace.

## Honesty line

No live Foundry or AIP connector exists yet. This tool is local reference code for a paid pilot discussion, not a partnership, certification or production integration.
