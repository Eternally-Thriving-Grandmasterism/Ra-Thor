# Rathor.ai site art: Canon v3.4 rollout (staging)

Status: page heroes, card thumbnails and docs cover wired (see "Wired" below); home hero still open.

Mate, Dec 11, 2026, 12:52 PM ET: "Canon v3.4 Turnaround V3 and specs are officially approved — lock it and start the comic art rebuild (starting with cheap roughs for review) and site rollout."

Canon v3.4 is the Master A10 hero plus the Turnaround V3 sheet. The canon lock, 3D spec, QC gate and turnaround live in the private comic repo (`production/CANON_V3_4/`). This folder only holds web-ready art for rathor.ai.

## Why the files are staged and not wired in

The site tests pin the hero pictures and the page markup byte for byte: every `hero-*` and `thumb-*` file in `assets/art/` must be referenced by a page, `index.html`, `js/home-hero.js` and `sw.js` are locked, and the old stems must be removed when a hero is replaced. Putting new heroes straight into `assets/art/` would fail those tests, and wiring them in means a deliberate re-pin. So this change only adds the new files under `assets/canon-v3.4/`, with new names that cannot collide with a cached old file. The wiring is a separate change.

## Files (all from Master A10, each one checked with the canon QC gate and the manual 16-point checklist)

`assets/canon-v3.4/home/`
- `rathor-canon34-hero-720x960.jpg`, `rathor-canon34-hero-1200x1600.webp`: home hero still. A straight resize of the approved master, nothing redrawn.
- `rathor-canon34-og-1200x630.png`: social card (master figure, RATHOR.AI™ wordmark and the existing tagline, "rathor.ai · Autonomicity Games Inc.").

`assets/canon-v3.4/heroes/` (each hero in `-1280.webp` and `-768.webp`; cards also in `thumb-…-720.webp` and `-480.webp`)

| page | new stem | replaces stem | card thumbnail |
|---|---|---|---|
| `Launch-Ra-Thor.html` | `hero-launch-lattice-terrace-canon34` | `hero-launch-lattice-terrace` | yes |
| `briefing.html` | `hero-briefing-bridge-landing-canon34` | `hero-briefing-bridge-landing` | no |
| `chat.html` | `hero-chat-library-counsel-canon34` | `hero-chat-library-counsel-eyes2` | yes |
| `employ.html` | `hero-employ-commission-hall-canon34` | `hero-employ-commission-hall` | yes |
| `web-forge.html` | `hero-forge-anvil-lattice-canon34` | `hero-forge-anvil-lattice` | yes |
| `sovereign-shard.html` | `hero-shard-guardian-sanctum-canon34` | `hero-shard-guardian-sanctum` | yes |
| `pilot.html` | `hero-pilot-scoped-workbench-canon34` | `hero-pilot-scoped-workbench` | no |
| `examples.html` | `hero-examples-workbench-canon34` | `hero-examples-workbench-c3` | no |
| docs cover hero (whitepaper pages) | files named `hero-docs-…-canon34` in `assets/canon-v3.4/heroes/` | the current docs cover stem (not repeated here: the hero tests forbid naming it outside the doc pages) | no |
| go-x hero | `hero-gox-storm-signal-canon34` | `hero-gox-storm-signal` | no |

Heroes with no Ra-Thor figure (contact, legal, lineage, moment, privacy, science, thanks, updates, supply depot, Powrush card) were not redrawn.

## What the new art follows
Obsidian-black plate with bright polished gold; helm with two stepped zigzag gold horn plates and bolt emblems; radiant halo with a gold Eye of Horus; green eye slits and green Eyes of Horus on both pauldrons; chest sun orb with wings; upright hammer in the right hand with ONE pair of gold wings above the band and an ankh pommel in a U cradle; tower wall-shield with the detailed Tree of Life and three Norse braids; quilted cape with a Greek-key hem. Scene props avoid brown, blue, teal and pink; lightning is gold and stays behind the figure.

## Still open (needs a decision or more work)
- **Home hero loop:** the old cape-loop video is the pre-v3.4 look. Two image-to-video tries failed the canon gate (horn plates drifted); a slow-zoom loop made from the master also failed the gate's geometry checks. Until a loop passes, the home hero should be the still only (`js/home-hero.js` would stop attaching the old loop).
- **Reel posters** (`reel-grok-employ`, `reel-grok-handshake`, `reel-grok-x`, `reel-rathor-winged-hammer`) are posters of recorded X clips and show older looks; they belong to the clips.
- **Icons** (`icons/ra-thor-icon-*.png`, `thunder-favicon-*`, `ra-thor-splash-*`) are the lightning-bolt logo marks. Logo shapes are never altered, so they are left alone.
- **Comic cover preview** (`assets/comics/rathor-living-thunder-01-cover-800.webp`) follows the comic art rebuild, which starts with cheap roughs for review.
- **`assets/canon/rathor-hammer-reference.webp`** and the Hammer section of `docs/ART-CANON.md` describe the older bronze-iron look; they are history until the owner says otherwise.
- **Footer:** the trademark line already matches (AlphaProMega® owned by Sherif Botros in Canada; Powrush® and Autonomicity Games Inc.® registered to Autonomicity Games Inc.; RATHOR.AI™ unregistered). The home page copyright line reads "© 2026 Sherif (AlphaProMega) Botros (sole steward) of Autonomicity Games Inc. & AlphaProMega Air Foundation." while the comic line reads "© 2026 Autonomicity Games Inc."; which one the home footer should carry is the owner's call (it is also locked by the footer tests and language packs).

## Revisions
- **Dec 11, 2026, 1:28 PM ET (owner review):** "The black background seems empty for this page, but the rest are excellent!" The sovereign-shard hero and its two thumbnails (`hero-shard-guardian-sanctum-canon34-1280.webp`, `-768.webp`, `thumb-shard-guardian-sanctum-canon34-720.webp`, `-480.webp`) were rebuilt. The empty black sky is replaced by a vaulted obsidian-and-gold sanctum (carved pillars and arches, a starlit near-black sky with a deep royal-purple tint, a black floor with gold inlay, and a pale white-gold crystal with a faint emerald inner glow on a carved pedestal). The figure is smaller in frame so the whole halo and Eye sit inside the hero and both thumbnails. All four files pass the canon gate (automated checks plus the manual checklist). The 1280 hero is lossless WebP (about 1.1 MB) because lossy WebP shifted dark gold edges to copper and failed the palette check; the 768 hero and the thumbnails are WebP quality 92.

## Wired (CANON-V34-SITE-ART-WIRE-1, Dec 11, 2026)
Mate, Dec 11, 2026, 11:38 PM ET: "Finish Rathor.ai website art here and wrap up the acitygames.com PR #54 and Powrush.com PR #25 palette PRs too."

The ten page heroes, the five card thumbnails and the docs cover above are now copied into `assets/art/` under their `-canon34` stems and wired into `Launch-Ra-Thor.html`, `briefing.html`, `chat.html`, `employ.html`, `web-forge.html`, `sovereign-shard.html`, `pilot.html`, `examples.html`, `go-x.html` and the five docs pages (the four built docs plus the dated `docs/WHITEPAPER_v4.2.html`). The replaced older-look files are removed, alts describe the v3.4 figure, and the hero tests are re-pinned deliberately. The home hero, social card and footer are separate changes.
