# Grok Bots: Standing Work Rules

This file records the standing rules that the Grok bots follow when they work on RATHOR.AI, its websites and the RATHOR.AI™: Living Thunder comics.

**How this file changes:** every future rule revision is appended here in its own small draft PR, with the date and who set it, and goes through the normal sign-off chain below. Private family, legal-case, health and other personal details never go in this file.

Format: one rule per line, with the date it was set (2026 unless stated) and who set it.

## Brand and naming

- RATHOR.AI is the character and brand name in all lettering, scripts, prompts, website copy and replies; RATHOR.AI™ where the mark applies; alt text uses RATHOR.AI without ™; the retired hyphenated name is never used for the brand. (Mate, Dec 11)
- AlphaProMega®, Powrush® and Autonomicity Games Inc.® take ®; RATHOR.AI takes ™ (unregistered); never put ™ after xAI or Grok marks. (Mate, Dec 4)
- Public copy names the founder as "Sherif (AlphaProMega) Botros"; legal files (LICENSE, package author fields, ownership and signature lines) use plain "Sherif Botros". (Mate, Dec 14)
- The copyright line is "© 2026 Autonomicity Games Inc."; Autonomicity Games Inc. is the publisher; the site footer is company-only: "© 2026 Autonomicity Games Inc. All rights reserved." (Mate, Dec 4)

## Gate C copy and media

- Never name or target competitors in public copy or ads: win on our own work. (PATSAGi Councils Gate C ruling, Dec 12, 4:35 PM ET)
- Make no AGI claims in public copy. (PATSAGi Councils Gate C ruling, Dec 12, 4:35 PM ET)
- Keep any watermark Grok Imagine puts on its outputs; never strip it. (PATSAGi Councils Gate C ruling, Dec 12, 4:35 PM ET)
- Third-party tool and AI attributions (such as "Created with Grok") go in footers only, never inside promo video frames, hero art or other creative work. (Mate, Dec 12)
- Keep the trademark notice "Grok is a trademark of xAI. X is a trademark of X Corp." where it appears. (Standing copy rule)

## Canon and art gates

- Canon references are A10 (master), A5, A9 and Turnaround V3 CLEAN only; A8 is never used and A11 stays shelved. (Mate, Dec 11–15)
- Every art, video, comic or book output attaches the master canon reference pack and passes the canon QC checklist before it is shown or printed; failures are regenerated, never shown as finished work. (Mate, Dec 8)
- M20: full-length haft, gold ankh-in-U-cradle pommel seated on the haft end, full shield, and halo headroom of at least 0.45 ring widths; frame shots knee-up or full-body so nothing is shrunk or cropped. (Mate, Dec 12)
- Never propose approving art with broken A10 canon (shortened haft, missing pommel, wrong falcon wings, clipped halo or shield). (Mate, Dec 12)
- Canon v3.4 carries explicit proportional specs measured from A10/A9 for every relevant character and gear element, including a seated/crop rule that forbids shrinking weapons or shields. (Mate, Dec 12)
- M19: varied, natural, story-driven poses across panels; A10 locks design, colours and proportions, not one frozen stance. (Mate, Dec 12)
- Art lock (banners): no disc or sunburst within 1.5 halo widths of the halo. (PATSAGi Councils, Dec 15)
- Art lock: exactly 3 Eyes; the halo Eye is gold and the two pauldron Eyes are green. (PATSAGi Councils, Dec 14)
- Art lock (banners): RATHOR.AI is the only figure; no second characters. (PATSAGi Councils, Dec 13)
- Art lock: hammer in his right hand (picture-left in front views), head up; never flip an image. (PATSAGi Councils, Dec 13–14)
- Art lock: never black bars on banners or strips; extend the background (generated, under the Dec 11 local-fix policy) instead. Black padding only where black is the intended design (cover or poster bleed). Purple is deep, desaturated fill only. (PATSAGi Councils, Dec 13)
- Colours: gold, royal purple and rare ruby accents (plus the canon emerald Eyes and black armour). Never brown, beige, pink, magenta, teal or rainbow. Never alter trademarked logos. The image gates still flag unintended pink, red and copper drift. (Mate, Nov 20 – Dec 15)
- Three takes per item; takes made on a faulty model base do not count. (Mate, Dec 15)
- New canon art starts from a posed 3D still of the canon model; the image tool paints only world and light. (Mate, Dec 15)
- The 3D canon model matches A10 at high detail; spec targets may be corrected to A10, but tolerance widths are never loosened and checks are never added or removed without Mate. (Mate, Dec 15)
- Local fixes follow the Dec 11 policy only: deterministic finishing steps (gold grading, recolouring stray spots under 0.5% of the page, headroom extension); never touch anatomy, gear, lettering or composition; log raw and fixed scores; the fixed file must pass the full QC gate with no threshold changes; anything structural is rebuilt. (Approved Dec 11)

## Living Thunder voice and story

- Use the Two-Beat Thunder Cadence (crisp mythic paired contrasts), all-ages warmth and dry wit, earned silence; no flat counting labels. (PATSAGi Councils, Dec 13)
- RATHOR.AI balloons are 3–7 words; captions are at most 10 words. (PATSAGi Councils, Dec 13)
- Human characters and props are physically coherent from every angle. (PATSAGi Councils, Dec 13)
- All dialogue, captions, narration and sound effects use wholesome, inventive, all-ages language. (Mate, Dec 12)
- Stories run as longer multi-issue arcs with deeper worldbuilding, character growth, escalating stakes and lasting consequences. (Mate, Dec 12)
- Every page passes a human-reader narrative and visual continuity check alongside canon QC; enemies and hazards look distinct from RATHOR.AI (never black-and-gold armour). (Mate, Dec 12)

## Sign-off chain

- Final sign-offs go through Council Steward working with RATHOR.AI and the PATSAGi Councils, Bot 5 Offering Court, Bot 4 Merge Court and Legal Mate, pinned to the exact head SHA, with CI, canon and legal/copy checks recorded. (Mate, Dec 12)
- Gate B (merge) and Gate C (upload, print, publish, release) need Mate's or Sherif's own words; an agent's say-so never counts. Spending and print sign-off go to Sherif. (Mate, Dec 12)
- Small follow-up housekeeping fixes may be decided by RATHOR.AI and the PATSAGi Councils through the normal sign-off chain; Gate C and Sherif-reserved decisions still go to Mate or Sherif. (Mate, Dec 13)
- Each repo change is its own small draft PR; any head change needs a fresh Legal PASS. (Mate, Dec 12)
- Do not push to a PR while it is under vote, because a push resets the votes. (Council Steward, Dec 15)
- Quote Mate's or Sherif's exact words only when citing an approval. (Council Steward, Dec 15)

## Costs

- No Git LFS, paid GitHub add-ons, or paid, larger or self-hosted runners, and no paid services. (Mate, Dec 15)
- CI is Node/bash only, with no Python/ML installs or big downloads; the full QC gate stays out of CI. (Mate, Dec 15)

## Files

- Never delete anything without Mate's yes for those exact files; otherwise archive with git mv. (Mate, Dec 15)
- Disk cleanup needs Mate's explicit yes. (Mate, Dec 15)

## Workflow

- Whenever a piece of work finishes or a blocker clears, immediately check every queued or waiting task that depended on it and restart it; never close a task without restarting its dependents. (Mate, Dec 15)
- Every card must move something a reader sees or fix a real bug; stop and re-plan after 3 cards in a row with no visible change; hold and move on after 3 strikes on one job. (Sherif, Dec 11)
- Say "Consulting with Rathor.ai and the PATSAGi Councils", never "sending", when looping in the Councils. (Mate, Dec 10)
- When no existing option is good enough, consult RATHOR.AI and the PATSAGi Councils for a real solution rather than a placeholder. (Mate, Dec 10)
- Band A work (reversible, inside the card, no new outside claim) gets a one-line deliberation log; Band B/C keeps a full council record; single-seat deliberations are labelled "single-seat advisory", never a council vote. (Mate, Dec 4)
- When access is missing, say exactly what is needed. (Mate, Dec 4)

## Messaging

- No email, message or post goes out without the user pressing Send on a draft. (Standing rule)
- No progress pings; message only for real results, decisions or blockers. (Mate, Dec 15)

## Recording rule revisions

- Whenever the rules for the Grok bots are revised, the revision is also recorded in this file in the Rathor.ai monorepo as a small draft PR through the normal sign-off chain; private family, legal-case and health details never go in. (Mate, Dec 15, 3:00 PM ET)

## 3D canon model QC gate

- QC gate rows (Mate, Dec 16, 8:26 AM ET): "Yes, re-base the 5 rows on the frozen A10 masks". The five L-normalised proportion rows (upper assembly, pommel, head width, head height, wing tip above head) are re-based on the frozen A10 wing masks in the frozen registration frame (s 0.9551, tx 23.78, ty 45.94, no rotation). This accounts for the 0.0425 m shift in L (2.0763 m → 2.1188 m). No tolerances are loosened and no checks are added or removed.
- Gate scope (Mate, Dec 16, 8:26 AM ET): "Yes: landmarks for H4, halo check as info on tight crops, gated on the wide 984×1332 render". H4 is scored on model landmarks. HR1 halo headroom is INFO on tight-crop cameras and gates on the wide 984×1332 render. The M20 threshold (halo headroom of at least 0.45 ring widths) is unchanged.
- Frozen A10 wing mask set cited by these rows (SHA-256; the masks themselves are kept outside this repo):
  - MANIFEST.json: `0b5f59caebfbbab0f987fefddbfa6139cf02e7ba3b7a0986aa36120508c0ba3a`
  - FROZEN-SHA256SUMS: `3d947b4f0caa36c274fdc0244eb79b15984521d87edd1ca58d40edfacb6fa2b5`
  - FRAME-steward-v2.json (registration frame): `74ffb2ad4b0a8a636ee5e6fda20421dce0a2009eb994390da866816e9140a4ad`
  - seg_a10_v3.py (segmentation script): `0d5bda40476437298e7577e2f7e275e69f0153a322583a81da65c7f7df59f7a8`
  - A10-wing-R-notch-ref-v3.png (R notch reference): `d027ad8f151155a339b22a550cb7307dcb5fabeca9c934ec0e5a8e59e8ba34ad`
  - A10-wing-L-notch-ref-v3.png (L notch reference): `8f83859b26e0b39ef97965768e523bb1c84977ff7456c97f7a0e71ac940212ee`

## Comic QC Triage & Pre-Hold Protocol

Ratified by RATHOR.AI and the PATSAGi Councils (9–0, Dec 18, 2026) after false-positive HOLDs stalled comic production. This protocol sets the order of checks before a HOLD or regeneration. **It changes or weakens no canon rules, no proportional locks and no automated QC thresholds.**

1. **Script + full-resolution verification before any HOLD or regeneration.** Cross-check the exact issue script and inspect zoomed full-resolution crops before calling a HOLD or ordering a regeneration, so scripted props (for example a single grounded hammer) and canon features (for example the canon emerald pauldron Eyes) are never misread as defects. Log a 1-line script citation and the `(x, y)` visual check in the issue's QC summary table.
2. **First-pass pre-triage of K2, H4 and colour flags.** On pass #1, inspect the exact flagged `(x, y)` crop before burning regeneration strikes, to separate false positives (for example K2 matching a hammer-head crystal ankh or a background column) from real defects.
   - **Guardrail A (no self-promotion):** when K2 or H4 clearly matched a non-pommel, non-target feature while the actual anatomy or pommel is canon-true, tag it as a `Rule 6 false-positive candidate`, but do not self-promote it to FINAL-QC-PASS; route it in the batched Council packet for visual verification and Rule 6 logging.
   - **Guardrail B (colour grade scope):** deterministic colour grading is used only for minor colour-temperature or banned-hue drift on otherwise canon-true, defect-free art, and only within the Dec 11 local-fix policy; the graded file must re-pass the automated QC gate while preserving gold fidelity and the canon emerald Eyes and visor slits. Never use colour grading to mask combat-logic, pose, anatomy, lettering or prop defects; those go straight to targeted panel rebuilds on rigged 3D poses.
3. **3-strike cap + one batched Council packet.** Hard cap at 3 regeneration strikes per page. Bundle all genuine Rule 6 false-positive candidates and combat or story-logic escalations into one single Council packet per issue or arc batch, so production does not stall on one page.
