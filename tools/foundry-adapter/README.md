# Rathor.ai governance adapter and audit bundle exporter (local CLI)

> **Pilot-Ready Architecture; requires target Foundry tenant & Ontology mapping.**

RATHOR.AI™ is a trademark of Autonomicity Games Inc. Palantir, Foundry and AIP are trademarks of their respective owners. This tool does not state or imply any partnership, certification or endorsement.

A small, offline, zero-dependency Node.js tool. It evaluates structured governance requests with fixed rules or a declarative JSON policy pack, writes a tamper-evident SHA-256 hash-chained audit bundle, verifies that bundle, can optionally sign a bundle with a caller-held Ed25519 key, and replays the whole flow in one command. It makes no network calls, holds no credentials, and does not connect to Foundry or AIP. The matching contract is the Stage 1 governance adapter contract proposed for `docs/integrations/` in a separate change.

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
| `node tools/foundry-adapter/cli.js serve [--port 8787]` | Optional local HTTP mode on `127.0.0.1` only: `GET /v1/health`, `POST /v1/governance/evaluate`, `POST /v1/audit/verify`. A request body over 1 MiB gets HTTP `413 Payload Too Large`. |
| `node tools/foundry-adapter/cli.js policies` | Lists the built-in JSON policy packs and their policy versions. |

`--policy <name-or-path>` works on `evaluate`, `export`, `replay` and `serve` (a built-in pack name such as `canadian-residency`, or a path to a JSON policy file). `export` and `replay` accept `--sign-key <private.pem>`. `verify` accepts `--verify-key <public.pem>`, `--require-signature` and `--policy <name-or-path>` (needed only to verify a bundle made with a custom policy file).

## Policy packs

`policies/` holds three JSON policy packs (JSON only, no YAML):

| Pack | Policy version | What it changes |
|---|---|---|
| `default-governance` | `foundry-adapter-policy-1` | Same rules as the built-in default. Output and `head_hash` are identical to running without `--policy`. |
| `canadian-residency` | `foundry-adapter-policy-canadian-residency-1` | A jurisdiction outside the Canadian set (`CA`, `CA-AB`, `CA-BC`, `CA-MB`, `CA-NB`, `CA-NL`, `CA-NS`, `CA-NT`, `CA-NU`, `CA-ON`, `CA-PE`, `CA-QC`, `CA-SK`, `CA-YT`) is `DENY` instead of `REVIEW`. |
| `strict-safety` | `foundry-adapter-policy-strict-safety-1` | Adds prohibited actions (`bypass_maintenance_lockout`, `disable_monitoring`, `modify_safety_threshold`, `bulk_export_operational_data`) and requires a recorded approval reference for medium-impact as well as high-impact requests. |

The loader validates each pack and fails closed: malformed JSON, missing or mistyped fields, unknown fields, an unknown pack name, or a reference containing `..` is rejected with exit code 2. `verify` accepts the default policy version and the built-in pack versions, plus the version of a custom pack named with `--policy`.

## Optional Ed25519 bundle signatures

```bash
node tools/foundry-adapter/cli.js export requests.json --out bundle --sign-key /secure/path/audit-signing.pem
node tools/foundry-adapter/cli.js verify bundle --verify-key /secure/path/audit-signing.pub.pem --require-signature
```

- Keys are passed only as PEM file paths supplied by the caller. No key is bundled, committed or logged, and no private key is written into a bundle.
- On POSIX systems a private key file that is readable or writable by group or others (looser than `0600`) is refused: `Refusing private key with loose permissions (...); run chmod 600 <path>`.
- The signature covers a deterministic canonical JSON payload of `bundle_version`, `policy_version`, `record_count`, `genesis_hash`, `head_hash` and `events_sha256`, where `events_sha256` is recomputed from the actual `events.jsonl` bytes. It is written to `signature.json` with `algorithm` (`ed25519`), `public_key_sha256` (SHA-256 of the public key in SPKI DER form), `signed_payload_sha256` and `signature_base64`. Unsigned bundles are unchanged: they contain only `events.jsonl` and `manifest.json`.
- `verify` checks `signature.json` whenever it is present or `--require-signature` is set. It fails (exit 1) and names the problem if `--require-signature` is set and `signature.json` or `--verify-key` is missing, if a signed bundle is checked without `--verify-key`, if the public key fingerprint differs, or if the manifest, ledger or signature was changed.
- `verify` also checks `manifest.bundle_version` and fails if it is missing or not a supported version (`1`).

**Key custody.** Signing keys are generated, held and managed solely by the operator or customer. This tool never creates, stores or transmits keys for anyone. An Ed25519 signature provides cryptographic integrity and attestation that the holder of that key signed the bundle. It is not a compliance certification.

## Files

- `lib.js`: canonical JSON, SHA-256, the five policy rules, the JSON policy pack loader, bundle builder, verifier and Ed25519 sign/verify.
- `policies/`: three built-in JSON policy packs.
- `cli.js`: command line and loopback HTTP mode.
- `fixtures/sample-requests.json`: three synthetic requests. No real people, organisations or clients.
- `tests/foundry-adapter-cli-1.test.js` and `tests/foundry-adapter-policy-ed25519-1.test.js`: automated checks, run by `node tests/run-node-tests.js`.

## Bundle format

- `events.jsonl`: one canonical JSON object per line with `seq`, `prev_hash` (64 zeros on the first line), `request_id`, `input_sha256`, `decision`, `decision_sha256`, `decision_record` and `event_hash`. `event_hash` is the SHA-256 of the canonical JSON of the line without `event_hash`.
- `manifest.json`: `bundle_version`, `record_count`, `genesis_hash`, `head_hash`, `events_sha256` (SHA-256 of the exact `events.jsonl` bytes) and `policy_version`.
- Canonical JSON means object keys sorted, arrays kept in order, and no whitespace.

## Honesty line

No live Foundry or AIP connector exists yet. This tool is local reference code for a paid pilot discussion, not a partnership, certification or production integration.
