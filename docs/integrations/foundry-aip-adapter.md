# Rathor.ai Governance Adapter Contract (Foundry / AIP integration target)

> **Pilot-Ready Architecture; requires target Foundry tenant & Ontology mapping.**

This document describes how Rathor.ai can act as a governance and audit layer beside a customer's Palantir Foundry / AIP deployment. It is an architecture contract for a paid pilot. It is **not** a connector, and no live Foundry or AIP connection exists in this repository today.

Rathor.ai is an AI system. RATHOR.AI™ is a trademark of Autonomicity Games Inc. Palantir, Foundry and AIP are names of third-party products used here only to describe a possible integration target. This document does not state or imply any partnership, certification or endorsement.

Palantir, Foundry and AIP are trademarks of their respective owners.

## 1. What works locally today

These parts run on a normal machine with no Foundry tenant, no network access and no credentials:

- **Deterministic governance evaluation.** A structured JSON request (who is acting, what action, on which resource, in which jurisdiction, with which policy checks) is checked rule by rule. The result is one of `ALLOW`, `REVIEW` or `DENY`, with a rule-by-rule trace and SHA-256 hashes of the input and the decision. The same input always gives the same output.
- **Tamper-evident audit records.** Each decision is appended to a SHA-256 hash-chained JSONL ledger (`events.jsonl`). Each line carries its sequence number, the previous line's hash and its own hash, so changing any earlier line breaks every later link.
- **Bundle manifest.** A `manifest.json` records the record count, the genesis hash, the head hash, the SHA-256 of the whole ledger file, and the policy version.
- **Offline verification.** A verifier recomputes every hash link and the manifest values, and reports the exact line and field that changed if a bundle was altered.
- **Local replay.** A replay run feeds the sample fixtures through the evaluator, exports a bundle, verifies it, and shows that a tampered copy fails verification.
- **Contracts.** The OpenAPI 3.1 description and the JSON Schema for the audit bundle in this folder.

The runnable reference implementation of these parts is delivered in the companion Stage 1 change (the governance adapter and audit bundle exporter CLI, under `tools/foundry-adapter/`). Until that change is on `main`, this document and its schemas are the contract only.

## 2. What needs a paid pilot and a customer Foundry tenant

None of the following exists in this repository. Each item depends on the customer's Foundry tenant, its Ontology, its network and its key management, and would be designed and built with the customer during a paid pilot:

- OAuth2 / OIDC client credentials and token exchange against the customer's identity provider.
- Mapping Rathor.ai request and decision records to the customer's Foundry Ontology object types, and the action scopes allowed on them.
- Egress allowlisting or VPC peering between the Rathor.ai adapter and the tenant.
- Customer-managed keys (KMS) for signing or encrypting audit bundles.
- Canadian data residency and regional deployment pinning.
- Registering the adapter with AIP Logic, as an External Function, or through a Data Connection.

## 3. Pilot Boundary Matrix

| Area | Verified local code (Stage 1, no tenant needed) | Tenant-gated work (paid pilot + customer Foundry sandbox) |
|---|---|---|
| Governance decision | Deterministic JSON policy evaluation with rule-by-rule trace | Decisions triggered from Foundry objects, actions or AIP Logic |
| Audit trail | SHA-256 hash-chained `events.jsonl` plus `manifest.json` | Writing audit records into Foundry datasets or Ontology objects |
| Verification | Offline bundle verification and tamper detection | Verification run inside the customer's environment and retention rules |
| Replay | Local replay harness over synthetic fixtures | Replay over customer data under customer access controls |
| Contract | OpenAPI 3.1 and JSON Schema Draft 2020-12 in this folder | Generated client bindings inside the tenant |
| Authentication | None; local CLI and optional loopback-only HTTP mode | OAuth2 / OIDC client credentials and token exchange |
| Data model | Generic request fields (`actor`, `action`, `resource`, `jurisdiction`, `policy_checks`, `payload`) | Foundry Ontology object-type mapping and action scopes |
| Network | Runs offline; optional HTTP on `127.0.0.1` only | Egress allowlist / VPC peering |
| Keys | SHA-256 integrity hashes; optional Ed25519 bundle signatures with a key supplied and held by the operator or customer | Customer KMS / key management |
| Region | Not applicable locally | Canadian data residency / regional deployment pinning |
| Registration | Not applicable locally | Live AIP Logic / External Function / Data Connection registration |

## 4. Contract overview

The full machine-readable contract is in [`foundry-aip-adapter.openapi.yaml`](foundry-aip-adapter.openapi.yaml).

| Method and path | Purpose |
|---|---|
| `GET /v1/health` | Reports that the adapter process is running and which policy version it uses. |
| `POST /v1/governance/evaluate` | Evaluates one governance request and returns the decision, trace and hashes. |
| `POST /v1/audit/verify` | Verifies an audit bundle (manifest plus ledger lines) and reports the first broken link, if any. |

Authentication schemes (HTTP Bearer token, or an HMAC request signature) are documented in the OpenAPI file as **pilot-configured**: they would be set up with the customer's tenant during a pilot. The local Stage 1 adapter does not require them and holds no secrets.

The audit bundle format is defined in [`foundry-aip-audit-bundle.schema.json`](foundry-aip-audit-bundle.schema.json).

## 5. Decision rules (policy version `foundry-adapter-policy-1`)

| Rule | Result when it fails |
|---|---|
| `required_fields`: `request_id`, `actor`, `action`, `resource`, `jurisdiction` and `policy_checks` are present and well typed | `DENY` |
| `schema_validation`: no unknown top-level fields; list and object fields have the right types | `DENY` |
| `prohibited_action`: the action is not on the prohibited list | `DENY` |
| `jurisdiction_residency`: the jurisdiction is in the allowed Canadian residency set | `REVIEW` |
| `approval_threshold`: a high-impact request carries a recorded approval reference | `REVIEW` |

The final decision is `DENY` if any rule denies, otherwise `REVIEW` if any rule asks for review, otherwise `ALLOW`.

## 5a. Policy packs and optional bundle signatures (local reference code)

The local reference implementation under `tools/foundry-adapter/` supports:

- **Declarative JSON policy packs.** `--policy <name-or-path>` selects a built-in pack (`default-governance`, `canadian-residency`, `strict-safety`) or a JSON policy file. `default-governance` matches the `foundry-adapter-policy-1` rules above, so default output is unchanged. Packs are validated on load and rejected if malformed.
- **Optional Ed25519 bundle signatures.** `--sign-key <private.pem>` on `export` or `replay` writes `signature.json`; `verify --verify-key <public.pem> [--require-signature]` checks it. Keys are given only as caller-supplied PEM paths, and a private key file with permissions looser than `0600` is refused on POSIX systems.

**Key custody.** Signing keys are generated, held and managed solely by the operator or customer. Ed25519 signing provides cryptographic integrity and key-holder attestation, not compliance certification. Customer-managed KMS integration remains tenant-gated pilot work.

## 6. Related archived material in this repository

Older files describe "symbiosis handshake" ideas with outside platforms, including Foundry and Ethicrithm. They are archived or labelled research-only. Several return fixed text strings rather than talking to any outside system. They are inspectable research software only and are not a Foundry or AIP connector:

- `docs/symbiosis-sdk.md`
- `examples/planetary_demo.rs`
- `tests/integration_symbiosis_handshakes.rs`
- `docs/archive/root-dirs/research/ethicrithm-integration/src/lib.rs`
- `docs/archive/root-dirs/research/architecture/ethicrithm-symbiosis-technical-specification.md`
- `docs/archive/root-dirs/research/architecture/symbiosis-handshake-protocol.md`

## 7. Honesty line

- No live Foundry or AIP connector exists yet.
- Nothing here is a partnership, certification or production integration claim.
- No Foundry credentials, tokens or simulated Foundry API responses are included.
