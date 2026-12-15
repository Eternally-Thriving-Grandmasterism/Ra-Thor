# Quarantine list. Format for active entries: "<filename> — <reason>" (one per line).
# The runner (tests/run-node-tests.js) scans only tests/*.test.js, so archived tests are not run.
#
# Archived 2026-12-15 (moved with git mv, history kept, nothing deleted) to tests/archive/:
# the five tests below imported ../core/ra-thor-sovereign-orchestrator.js, which is not shipped at repo root,
# and exercise WASM/WebLLM/browser flows (memory-leak.test.js also uses Chrome-only performance.memory).
# To revive one, move it back to tests/ with git mv and re-add a quarantine line until it passes.
#   tests/archive/e2e.test.js
#   tests/archive/integration.test.js
#   tests/archive/memory-leak.test.js
#   tests/archive/orchestrator.test.js
#   tests/archive/security-vulnerability.test.js
