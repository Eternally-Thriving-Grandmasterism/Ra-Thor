# Art provenance files

A provenance file records the sealed manifest SHA-256s and the gate verdict for art files. It is a small JSON file named
`<slug>.provenance.json` in this folder (`assets/art/provenance/`). CI (`art provenance`, path-filtered to `assets/**` and `icons/**`)
recomputes the SHA-256 of every art file a PR changes and fails when it does not match a JSON file that lists it.

```json
{
  "format": "rathor-art-provenance/1",
  "sealed_manifest": { "name": "example-manifest-name", "sha256": "<64 hex, optional: hash of the manifest file itself>" },
  "gate": { "verdict": "PASS", "date": "2026-12-15", "notes": "free text, optional" },
  "files": [
    { "path": "assets/art/example.webp", "sha256": "<64 lowercase hex of the file>" }
  ]
}
```

Rules:
- `gate.verdict` is `PASS`, `FAIL` or `NOT_RUN`. `PASS` and `FAIL` need `gate.date`. A `FAIL` verdict on a changed file fails CI.
- `files[].path` is a repo path under `assets/` or `icons/`. `sha256` is lowercase hex.
- Changed art with no JSON entry only produces a warning. The qc_gate itself is **not** run in CI; this check only compares hashes and recorded verdicts.
- Do not rewrite a file's bytes after sealing. If the art changes, regenerate it, re-run the gate, and update the JSON in the same PR.
- Files already in this folder (the original Grok videos) are kept as they are.
