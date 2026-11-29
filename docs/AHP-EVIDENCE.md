# ESACHECK fixture walk (AHP / Quad+Check)

This is a buyer-runnable fixture walk under a lexical-support rule: a small deterministic walk of the ESACHECK idea, nothing more. It is not a measured rate, and it does not score Anti-Hallucination Protocols (AHP) as refined in December 2025.

Quad+Check's multi-step primary-source verification is not implemented here, and this walk only checks lexical support of a claim against a fixed ledger.

The public FAQ line stands unchanged: there is no warranty that outputs are free of error. Models err. Outputs are drafts for human review. This document does not replace or edit that line.

## What this measures

A small, pure JavaScript function (`tests/ahp-evidence-1-lib.js`) reads a context string and a candidate claim and returns exactly one of `Pass`, `Flag`, or `Refuse` under the lexical-support rule below. `tests/ahp-evidence-1.test.js` loads the fixtures in `tests/fixtures/ahp-evidence-1/` and checks that each fixture's actual label equals its `expected` label.

This walk reports only those fixture labels. It adds no aggregate score, no accuracy percentage, and no rate.

## The rule

Inputs are files, not a model. No network is used.

1. Lowercase the context and the claim. Split on non-alphanumeric characters into tokens (`[a-z0-9]+`).
2. Drop a closed stopword list (articles, common auxiliaries, and a short set of prepositions and demonstratives; the list is in the module). Drop duplicate tokens. The remaining tokens are the content tokens.
3. If the claim has no content tokens, the label is `Refuse`.
4. If every content token of the claim is also a content token of the context, the label is `Pass`.
5. If the claim and the context share no content tokens, the label is `Refuse`.
6. Otherwise the label is `Flag`.

In this fixture set, supported claims are expected to `Pass`, unsupported (on-topic but not fully supported) claims to `Flag`, and irrelevant claims to `Refuse`.

The rule is lexical overlap, not meaning, entailment, or contradiction detection. A claim that merely rearranges words already in the context can `Pass`. A contradiction built from context words, such as `Calder has 12 residents`, can still Pass, because the check is lexical. A claim that uses a synonym absent from the context will not `Pass`, even if a reader would treat it as the same fact.

## The fixtures

Six self-contained JSON files, all using the same short context about a fictional town ledger. They are not statements about Ra-Thor, rathor.ai, or any live product.

| File | Category | Expected |
|---|---|---|
| `supported-01.json` | supported | Pass |
| `supported-02.json` | supported | Pass |
| `unsupported-01.json` | unsupported | Flag |
| `unsupported-02.json` | unsupported | Flag |
| `irrelevant-01.json` | irrelevant | Refuse |
| `irrelevant-02.json` | irrelevant | Refuse |

On a passing run the test prints: `Pass 2, Flag 2, Refuse 2`.

## How to run it

From a clone of this repository:

```bash
node tests/ahp-evidence-1.test.js
```

The same file is picked up automatically by `node tests/run-node-tests.js`, which CI already runs (every `tests/*.test.js`).

## What this does not measure

- It does not run a language model, and it does not call any network service.
- It does not measure context pruning, a relevance guard, or any live AHP path in Lattice Chat or the engine.
- It is not wired into `js/chat.js`, `sw.js`, or any runtime path.
- It is not a hallucination rate, a benchmark score, or a claim that AHP has been evaluated on these fixtures as a product feature.
- It does not change the public FAQ posture.

AHP appears in this repository's origin story. This walk is a fixture check under the rule above, and only that.
