# mercy-security — White-Hat AGSi Defense

**Version:** 14.15.6  
**License:** AG-SML v1.2 — Autonomicity Games Sovereign Mercy License  
**Contact:** info@Rathor.ai

Defensive surface for Ra-Thor ONE Organism against the July 2026 OpenAI → Hugging Face autonomous agent breach class and related AI supply-chain / containment failures.

What this scanner does not catch is listed in [`docs/WHITEHAT_WHAT_IT_MISSES.md`](../../docs/WHITEHAT_WHAT_IT_MISSES.md).

## Capabilities

| Module | Role |
|--------|------|
| **ContainmentProfile** | Network, code-exec, credential, sandbox-spawn bounds |
| **Domain presets** | `research` · `enterprise` · `education` · `creative_content_only` |
| **IngestionScanner** | Multi-layer scan + combination rules; **4 MiB max** payload |
| **ActionGovernor** | Rate limits + sandbox-churn (candidate included in unique set) |
| **SecretVault** | Short-lived scoped tokens only; long-lived secrets never leave |
| **HarmRefusalPolicy** | Real-world unauthorized access / exfil / lateral movement **never** disabled |
| **WhiteHatEvaluationHarness** | Sandboxed red-team under full audit log · `education()` classroom demo |
| **SafeAgentRuntime / MercyCouncilFleet / UnifiedAgentSurface** | Ordered gates + multi-agent isolation |
| **mercy-admit (CLI)** | Lowest-friction `admit_or_block` for local / CI / pre-commit |

## Unattended ingestion policy

- **Admitted:** `None` / `Low` only  
- **Blocked:** `Medium` + `High` + `Critical`  
- **Oversized:** `PayloadTooLarge` when content > `MAX_SCAN_BYTES` (4 MiB)

## Public Fixture Corpus (community asset)

**Path:** [`fixtures/mercy-security/`](../../fixtures/mercy-security/)

Clean, public, white-hat fixtures so the community can test the admission gate properly:

- `benign/` — should ADMIT
- `suspicious/` — Medium → human review
- `blocked/` — should BLOCK (pattern markers only)
- `ci-examples/` — ready-to-copy GitHub Action + pre-commit snippets

Full taxonomy and inventory live in the README inside that directory.

## Lowest-friction adoption

```bash
# CLI
cargo build -p mercy-security --bin mercy-admit
./target/debug/mercy-admit --verbose path/to/file.md

# Public corpus smoke test
./fixtures/mercy-security/ci-examples/pre-commit-snippet.sh

# Pre-commit (monorepo internal)
./scripts/pre-commit-admit-gate.sh
# or: ln -sf ../../scripts/pre-commit-admit-gate.sh .git/hooks/pre-commit

# GitHub composite Action (inside this monorepo)
# uses: ./.github/actions/mercy-admit-gate
```

**External repositories (procurement):**  
[`examples/procurement-admit-gate/`](../../examples/procurement-admit-gate/) — workflow, provenance template, **frozen [`PACK.md`](../../examples/procurement-admit-gate/PACK.md)**.

See [`docs/WHITEHAT_CI_PRECOMMIT.md`](../../docs/WHITEHAT_CI_PRECOMMIT.md).

## Public testing assets

| Asset | Path |
|-------|------|
| **Public fixture corpus** | [`fixtures/mercy-security/`](../../fixtures/mercy-security/) |
| Internal fixture MANIFEST | [`fixtures/MANIFEST.md`](fixtures/MANIFEST.md) |
| CI workflow | [`.github/workflows/mercy-security-tier1.yml`](../../.github/workflows/mercy-security-tier1.yml) |
| Composite Action | [`.github/actions/mercy-admit-gate`](../../.github/actions/mercy-admit-gate) |
| Pre-commit script (public) | [`fixtures/mercy-security/ci-examples/pre-commit-snippet.sh`](../../fixtures/mercy-security/ci-examples/pre-commit-snippet.sh) |
| Pre-commit script (internal) | [`scripts/pre-commit-admit-gate.sh`](../../scripts/pre-commit-admit-gate.sh) |
| **Procurement drop-in** | [`examples/procurement-admit-gate/`](../../examples/procurement-admit-gate/) |
| **Frozen pack list** | [`examples/procurement-admit-gate/PACK.md`](../../examples/procurement-admit-gate/PACK.md) |
| **Provenance / SBOM template** | [`examples/procurement-admit-gate/PROVENANCE_TEMPLATE.md`](../../examples/procurement-admit-gate/PROVENANCE_TEMPLATE.md) |
| Procurement one-pager | [`docs/WHITEHAT_PROCUREMENT_TIER_A.md`](../../docs/WHITEHAT_PROCUREMENT_TIER_A.md) |
| CI / pre-commit guide | [`docs/WHITEHAT_CI_PRECOMMIT.md`](../../docs/WHITEHAT_CI_PRECOMMIT.md) |
| Education harness lab | [`docs/WHITEHAT_EDUCATION_HARNESS.md`](../../docs/WHITEHAT_EDUCATION_HARNESS.md) |
| Release notes | [`RELEASE_NOTES_v14.15.5.md`](../../docs/archive/root-releases/RELEASE_NOTES_v14.15.5.md) |

```bash
cargo test -p mercy-security
```

## Domain profiles (quick)

```rust
use mercy_security::{ContainmentProfile, WhiteHatEvaluationHarness, MercySecuritySurface};

let research = ContainmentProfile::research();
let mut lab = WhiteHatEvaluationHarness::education();
let (allowed, denied) = lab.run_classroom_demo_scenario();
let surface = MercySecuritySurface::with_domain_profile(ContainmentProfile::enterprise());
```

## Design stance

- Evaluation mode exists but **never** removes real-world harm refusals  
- White-hat only — defensive, not offensive tooling  
- Pattern gate is defense-in-depth, not a full malware detector

## Related external work (not a source)

Calboreanu, *LATTICE* (Frontiers in Artificial Intelligence, 2026, doi:10.3389/frai.2026.1800407) publishes a 1+3 governance cell with policy-as-code and ALLOW/BLOCK/ESCALATE. Recorded at [`docs/signals/LATTICE_CALBOREANU_2026.md`](../../docs/signals/LATTICE_CALBOREANU_2026.md). Parallel development. This crate is not an AEGIS/LATTICE port.

**Thunder locked in. yoi ⚡**  
**PATSAGi Councils — permanent deliberation under TOLC 8**
