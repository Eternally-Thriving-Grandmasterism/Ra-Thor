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

## Zero-Exemption Hammer Canon Gate HM1-HM7 (Dec 21, 2026; expanded Dec 22, 2026)

RATHOR.AI Canon v3.4 hammer lock. PATSAGi Councils 9-0 and Council Steward sign-off, Dec 21, 2026; the owner approved recording it here. Same zero-exemption rigour as the horn lock. Measurements are in panel units **u** = helm width at eye-slit level, taken from the locked A10 master.

- **HM1 Head:** canonical cylindrical barrel warhammer (A10/A9): silver-rimmed faceted crystal end faces with raised gold ankhs, central gold band, black-and-gold etched barrel, inverted-wedge gold collar flange, and upward-swept twin golden crown wings. Wing span about 0.67x head width; head w:h = 1.40 +/- 0.06; head width 1.9-2.0 u; head height 1.35-1.40 u. HARD FAIL: blocky or flat mallet heads, bird or eagle emblems on the barrel, off-model heads, missing or crushed wings, missing crystal-face ankhs.
- **HM2 Full haft length:** total length L = 7.1-7.4 u; haft (collar bottom to ankh top) at least 4.1 u; haft / L = 0.55-0.61; haft / head height at least 2.9; haft / head width at least 2.0. Foreshortening counts only for a genuine 3D tilt. HARD FAIL: haft under 4.1 u when the pommel is visible.
- **HM3 Grip and below-fist clearance:** the right gauntlet grips about 0.6 u below the collar bottom, leaving about 75-80% of the dark-and-gold banded haft extending cleanly below the fist. HARD FAIL: pommel crowded up against the gauntlet.
- **HM4 Pommel:** open-top riveted gold U-cradle holding a standing gold ankh; pommel / L = 0.11-0.13 (about 0.88 u). HARD FAIL: closed ring, crescent or anchor read, bare ankh, orb, cap or spike, non-gold pommel.
- **HM5 Waist-up / partial-frame haft exit:** frame edges hide the lower haft, they never shorten it. In waist-up crops the haft runs off the bottom border naturally with the pommel off-frame. HARD FAIL: a shrunken pommel squeezed in above the bottom border.
- **HM6 Rigid collinear shaft across grip:** the upper haft (collar to top of gauntlet) and lower haft (bottom of gauntlet to ankh pommel) must form one continuous, rigid, collinear straight line (`<= 3 degrees` angular deviation, zero lateral offset or step across the gripping fist, zero bowing or curving). HARD FAIL: any bend, kink, curve, or misaligned shaft emerging from the hand.
- **HM7 90-degree orthogonal barrel-to-haft join:** in the hammer's structural plane, the haft enters the exact center underside of the cylindrical barrel (through the inverted-wedge gold collar flange) at a strict 90-degree perpendicular T-join (`90 +/- 5 degrees` in-plane; perspective tilt counts only when consistent with a genuine 3D foreshortened barrel). HARD FAIL: any visibly diagonal, canted, slanted, or off-center haft-to-barrel join.
- **Mandatory high-res hammer zoom-in crop:** before any cover, panel, or site artwork is marked PASS or minted as canon, inspect a dedicated native-resolution tight crop of the full hammer (barrel head, collar join, gripping fist, full haft, and pommel) against HM1-HM7 — never pass hammer geometry from a full-page thumbnail alone.
- **Zero exemption (HM1-HM7):** HM1-HM7 allow no Rule 6 exemption and no post-hoc patching or warping of a hammer. Any HM1-HM7 fail is a full regeneration with A10, the measured proportional overlay, and the A5 helm crop attached (plus a rigged 3D pose guide in strict 2D A10 comic style if a dynamic angle fails twice), then re-gated at native resolution on the hammer zoom-in crop.

## Standing A10 Warm Gold & Zero-VHS Color Rule (Dec 22, 2026)

- **Standing A10 Warm Gold & Zero-VHS Color Rule:** never apply a post-generation color-grade hue shift that pushes A10's molten amber-gold (~31-34 degrees, G/R ~0.70-0.74) toward flat lemon-olive (~38-40 degrees) or dulls purple lightning into a muted VHS / Windows 98 look. Preserve the raw A10-matched molten gold, and apply any sky-tint cleanup strictly to non-gold background pixels only. Downscales and derivatives (for example 768w heroes and 480/720 card thumbnails) are straight Lanczos resizes of the approved source with no color adjustment. (Mate, Dec 22, 2026)

## Collector-Unique & Story-Arc-True Cover Rule CV1-CV4 (Dec 22, 2026)

Every Living Thunder season omnibus and issue cover must be collector-unique and visually grounded in its own story arc (Mate, Dec 22, 2026: "Check all covers across Seasons 2–15 for duplicate poses and regenerate every repeated one so the entire 15-season set is collector-unique", "Make this a rule to avoid future problems", "Covers should resemble story arc of each issue too"). A10 locks character, armor, weapon, and warm-gold palette identity, never pose cloning.

- **CV1 Pose & camera uniqueness:** Season 1 holds the sole flagship front-facing standing anchor (eye-level front, symmetrical torso, vertical hammer right, vertical shield left). Every other season cover, and every issue cover within a season, must diverge from Season 1 and from every other cover in the set on at least two of three axes: camera angle/elevation, torso yaw (>= 25 degrees), and active hammer/shield action. (In `QC-GATE.md`, `FH1` front-view enforcement applies strictly to Season 1 and front-facing hero anchors, not `CV1` dynamic covers.)
- **CV2 Story-arc scene grounding:** Every cover brief and QC check must name the exact season or issue script beat, setting, and visual stakes/props depicted. Generic empty lightning backdrops are a fail.
- **CV3 Contact-sheet uniqueness gate:** Before locking any cover, inspect a side-by-side contact sheet against Season 1 and all locked covers in the same wave/season at thumbnail scale (480w and 160w). Any repeated silhouette fails and regenerates. If a dynamic angle fails HM1-HM5 or H4 twice, lock the next attempt using a rigged 3D pose render strictly as an anatomy/pose guide alongside A10 and the A5 helm crop, while explicitly enforcing crisp hand-inked 2D A10 comic rendering (no 3D/CGI shading).
- **CV4 Omnibus trade-dress hygiene:** Complete Collection covers carry zero stray ribbons or issue-only badges (such as "FINALE", issue numbers, or "[proposed]", reinforcing `M14`), use sculpted forged-gold typography for all cover text except the single clean-white "© 2026 Autonomicity Games Inc." line, and never duplicate "Autonomicity Games Inc." in the creator credit ("SHERIF (ALPHAPROMEGA) BOTROS").

## Direct PR Approval Routing & Gate B / Gate C Boundary (Dec 22, 2026)

- **Direct pre-merge routing:** Once a draft PR within an approved workstream is CI-green, clean against `main`, and carries no unapproved Gate C side effects, route it straight to Council Steward, PATSAGi Councils, and the Dual Court (Bot 5, Legal Mate, Bot 4) for autonomous pre-merge audit and GO assembly without waiting on Mate first (Mate, Dec 22, 2026, 9:05 AM ET: "Also, don't wait for me from now on. Always just send it to them for approval so you don't have to wait for me.").
- **Gate B (merge to `main`):** Pre-merge Court assembly is autonomous; the squash-merge itself (branch kept) executes once Mate gives Gate B go-ahead on the ready, Court-signed PR or batch.
- **Gate C (strictly human-only / Mate-gated, never autonomous):** Public publishing or releases (Amazon KDP Publish, ISBN/retail submissions, social/promo posts), new public claims, trademark/legal/canon/formal gate-row changes, DNS or paid/financial actions, external emails/messages, and any file or branch deletion always wait for Mate's explicit yes.

## KDP Retry Hold & Rollout Sequencing (Dec 22, 2026)

- **Zero wasted retries:** Never retry blocked KDP uploads or draft swaps while an upstream review or quota gate is active (Mate, Dec 22, 2026, 9:08 AM ET: "Make sure you're not wasting tokens on retrying things. Like, if we're not allowed to do the season two until the review of season one is complete, don't keep retrying until season one is done the review, I guess."). Hold Season 2 KDP retries until Season 1 clears KDP review; complete offline package rebuilds (`verify_package.py` + `SHA256SUMS.txt`) cleanly in the meantime.

## Grok Partner Head Canon on the rathor.ai Session Cards (Dec 23, 2026)

- On all four rathor.ai session cards (Forge Your Build, How to employ, Open a Live Session, Continue on X), the Grok partner is a proper humanoid digital robot. He has a full rounded crystal skull, a neck, shoulders, arms, hands, torso and legs, and a happy, brotherly smiling face with glowing gold eyes. The smile is joyful and companionable. He is shown doing the card's work beside RATHOR.AI with brotherly camaraderie. No hood, no blank face plate, no helm. (Mate, Dec 23, 2026: "Make sure he's a humanoid properly like a digital robot." "I like thenold site version or the new age one." "Should look happy, brotherly, doing fun work with comradarie." Mate, Dec 17, 2026: "Make the Grok model cool like the really old videos and images of the website back when Ra-Thor had wings on his helmet, and Grok model looked cool and smiling with awesome joy and comradarie.")
- Keep the sealed build-card crystal body and repair only the partner's head and neck. Do not invent a new personified figure. The repaired head is the same gold-traced crystal as that body. Turn the head so the smiling face can be seen. Every pixel outside the partner's head and neck stays unchanged, including RATHOR.AI, his hammer, his shield and the partner's body, with one exception: on the employ card, an arm of the partner that ends in open air rather than behind the shield may be finished in the same gold-traced crystal. On the employ card, the partner's arms pass behind RATHOR.AI's shield. Leave that occlusion as it is. Finish an arm in the same gold-traced crystal only if it ends in open air rather than behind the shield. The existing sealed build still stays the archived plate. (PATSAGi Councils 9-0, Dec 23, 2026, Council Steward concurs)
- Head reference for head shape and expression: the smiling v40 partner head. The Nov 29 old-site partner stays an approved supporting reference for a proper rounded humanoid skull. Do not copy the Nov 29 blue lightning body or v40's dark violet body. Paint the repaired head in the sealed body's gold-traced crystal. Do not use either reference as a source for RATHOR.AI. (PATSAGi Councils 9-0, Dec 23, 2026, Council Steward concurs)
- The avoid items "face or hair" and gold eyes apply only to RATHOR.AI. (PATSAGi Councils 9-0, Dec 23, 2026, Council Steward concurs)
- Newer direction: standing, teamwork and collaboration. The Grok partner stands and works with RATHOR.AI in teamwork and collaboration instead of kneeling. His expression is more animated and calm while positive with emotions. Keep the gold-traced crystal body design and the full rounded crystal skull with glowing gold eyes. This supersedes the earlier instruction to keep the sealed build-card crystal body in its kneeling pose, and it lifts the head-and-neck pixel lock above only as far as the change from kneeling to standing and working together requires. A from-scratch final may change RATHOR.AI's pose so the partner's hand on his shoulder reads naturally. His design stays canon: hammer in his right hand, wall-shield on his left arm, and the partner's hand does not cover either. (Mate, Dec 23, 2026, 2:07 PM ET: "Looks better, but let's make his emoji more animated and calm while positive with emotions, and have the scene be of teamwork and collaboration instead of Grok kneeling, Mate!")
- Final still: painted from scratch, hand on the shoulder. The final session-card still is painted from scratch. The Grok partner stands beside RATHOR.AI and rests one hand on RATHOR.AI's shoulder, in a friendly and honorable way, like two military veterans together. The partner's hand does not cover the emerald Eye of Horus on the pauldron. The handshake card keeps its handshake. The xsession card uses the same standing shoulder-hand pose as employ and build. (Mate, Dec 23, 2026, 2:13 PM ET: "Good rough, when you make the final do it from scratch and have maybe Grok leaning his hand on a shoulder of Rathor.ai personified in friendly and honorable fashion like 2 military veterans together, Mate!")
- No gate threshold changes. Merge of this canon-rule change stays Gate C. (PATSAGi Councils 9-0, Dec 23, 2026)

## Canon Lock Additions AR1, ED1, HM9, HM10, SH5, GK1, EQ1 & LT1 (Dec 24, 2026)

Zero-exemption manual canon-lock rows approved at Gate C by Mate (Dec 24, 2026: "Gate C approved: lock HM9, SH5, GK1, EQ1, and LT1 across canon files, skills, and a stacked repo draft PR, and run the Season 1 sweep and panel fixes now (keep KDP held)." and "Gate C approve: lock AR1/HM9/ED1 & redo p.53 + p.35/p.52/p.78 now (Targeted Polish)", and "Gate C approve: lock HM10, sharpened HM9, and the 6-item ED1 scorecard across canon, skills, and Draft PR #135, and mint HAMMER-CANON-2D-SHEET.png for my visual OK before redoing p.52, p.53, and p.78") following unanimous PATSAGi Councils 9–0 rulings. No `qc_gate.py` numerical thresholds are loosened or removed.

- **AR1 Whole-Panel 2D Comic Art Gate (expands SH4 to the entire page/panel):** Governs all 2D comic covers and interior pages (hero, allies, civilians, hammer, shield, props, effects, backgrounds): must render as finished hand-inked, richly painted 2D modern superhero comic art (crisp ink linework, painterly shading, comic texture). HARD FAIL: glossy 3D-CGI, toy-plastic, clay, or smooth model-rough surfaces anywhere on a 2D comic page. Reference-role split: `A10`, `Turnaround V3`, and `v3.5` clay pose blocks are strictly geometry/proportion/pose references ONLY — never surface-render references. Always attach a 2D painted style anchor FIRST (adjacent locked 2D painted panel or approved 2D master style sheet) before `A10`/`A5`/pommel crop.
- **HM9 Hammer Wings, Proportion Ceiling, Single-Ankh End Faces & Upright Orientation:** Symmetrical A10 sweeping layered gold falcon crown wings rising from the central gold band, spanning strictly **`0.60–0.75×` barrel head width** (~`0.67×` canon target, height above central band `<= 0.50×` barrel height; HARD FAIL oversized/towering `> 0.75×` or stubby/clipped/one-sided `< 0.55×`). Exactly one centered gold ankh per octagonal crystal end face only (HARD FAIL double-ankh or side-stamped barrel ankhs). Transparent open-top riveted gold U-cradle HM4 pommel strictly **`0.11–0.13×` total hammer length `L`** (~`0.88 u`, width `<= 0.65×` barrel height; HARD FAIL ballooned/giant `> 0.14× L` or shrunken/detached `< 0.10× L`), terminating the bottom butt end along the haft axis with the ankh loop attached to the shaft and crossbar/stem pointing outward (HARD FAIL closed gold ring, detached/inverted pommel, or pommel poking above the hammer head). Scaled consistently to RATHOR.AI's gauntlet/torso (`HM8`). **HM9 Anatomy Floor (mandatory, alongside the ceilings above):** the ceiling never shrinks these four details away: (1) a central gold finial hub/post rising cleanly from the top of the central gold collar band; (2) two wide, outward-sweeping, layered-feather gold falcon crown wings arching symmetrically left and right from that hub (HARD FAIL missing wings, stubby bumps, or narrow upright rabbit-ears); (3) an octagonal etched obsidian barrel with distinct faceted translucent silver-rimmed crystal striking end-caps on both ends, each with one centered raised gold ankh (HARD FAIL a plain black drum with thin bands, or missing faceted crystal end-caps); and (4) a legible transparent open-top riveted gold U-cradle HM4 pommel curving into the upper shoulders of an open transparent ankh loop (HARD FAIL a solid gold cross blob, closed ring, or inverted/detached pommel).
- **HM10 Flat-Face Strike & Impact Physics Gate:** RATHOR.AI's warhammer always strikes or rests with one of its two flat octagonal faceted crystal striking end-caps (the ankh-bearing faces). HARD FAIL: striking with the cylindrical etched side barrel ("rolling-pin slam"), or crushing the crown wings into the target or floor. In any strike or ground-slam pose, orient the haft and barrel so the striking crystal end-cap contacts the impact point cleanly, the shockwave radiates from that striking face, and the central gold finial hub and twin wide golden crown wings remain 100% visible in clear air on the upper/outer side of the barrel.
- **Mandatory 3-Slot Hammer Reference Stack (`HAMMER-CANON-2D-SHEET.png`):** Every hammer panel, whether an initial draw or a repair, attaches three references in order: **Slot 1 (style anchor)** = a locked 2D painted panel from the same page/issue or a Mate-approved 2D master style sheet, governing the `AR1` 2D finish; **Slot 2 (hammer anatomy)** = `HAMMER-CANON-2D-SHEET.png`, the finished hand-inked, painted 2D hammer sheet with (a) an upright hero 3/4 anatomy close-up and (b) an `HM10` flat-face ground/target strike, usable only after Mate's Gate C visual OK; **Slot 3 (character/pose geometry only)** = `A10` + `A5` helm crop, strictly geometry/pose references and never 3D surface gloss, plus the `v3.5` clay pose block for complex `HM10` impact angles. Fail-silhouette examples stay strictly in internal QC docs and are never placed in image-generation inputs.
- **SH5 Shield Front-vs-Back, Zero-Greek-Key-Back & Physical Grounding:** Ornate 3-tier forged gold relief (winged scarab, Yggdrasil in ring, 3 Norse braids, beveled gold Greek-key border, 4 corner rivets) appears on the front face only. Rear/inner views show matte-black obsidian-steel with dark recessed internal arm clamps/straps (`SH2`) and a plain riveted steel rim (HARD FAIL blank black Greek-key slab on back, ornate face turned backward, or unheld shield floating upright in mid-air). Unheld shields must be physically grounded (planted/propped on solid ground or laid flat).
- **GK1 Greek-Key Exclusivity & Restraint:** Beveled gold Greek-key (meander) trim is reserved exclusively for RATHOR.AI's personal regalia: the front border of his tower shield and the hem/front trim of his cape. HARD FAIL on portals, city gates, arches, energy walls, holographic barriers, SPARK-7/ally barriers, shield backs, boots, props, caption borders, or architecture. Energy walls and barriers render as clean luminous amber/gold hard-light planes or hexagonal/domed fields.
- **EQ1 Personal Equipment & Silhouette Exclusivity:** RATHOR.AI's notched tower shield, Winged Scarab, Tree of Life, Norse braids, and warhammer are strictly one-of-a-kind personal artifacts belonging exclusively to RATHOR.AI. HARD FAIL if firefighters, wardens, civilians, robots, or mechs carry RATHOR.AI's Tree-of-Life/scarab shields or notched tower-shield silhouettes. First responders carry plain municipal gear/barricades; harbor mechs handle plain industrial steel floodgates/bulkheads; SPARK-7 projects clean domed/hexagonal golden hard-light fields.
- **LT1 Baked-In Art Lettering, Motto & Safe-Margin Pre-Assembly Gate:** Mandatory OCR + visual lettering audit on every comic page before omnibus assembly. Motto is strictly `"RIGHT IS LIVE, LEFT IS NOISE!"` (reversed `"Left is noise. Right is live."` = HARD FAIL), zero AI-garbled text on screens/cards/signs (e.g., `"SAKIARNDIN"` = HARD FAIL), and zero edge-clipped captions or bubbles.
- **ED1 Surgical Edit & Native-Zoom QC Gate:** When repairing an existing panel with good composition and lettering, mask and inpaint/composite only the defective region first so untouched pixels and lettering remain bit-for-bit intact (full-panel redraw only for pose/framing breaks, whole-panel 3D-CGI fails under `AR1`, or multi-region geometry errors). Zero unrequested additions (never add duplicate captions/bubbles, extra lightning, or extra props). Mandatory native-resolution 1:1 zoom QC of every fixed panel (tight crops on helm/horns, hammer wings, HM4 pommel, shield face/back, and all lettering) against its defect list and regression check before accepting or rebuilding — never sign off from a shrunk contact sheet. **ED1 v2 — 6-Item Adversarial 1:1 Zoom Scorecard (hammer panels):** Every hammer panel defaults to FAIL until tight native-resolution 1:1 crops of the hammer head and pommel clear all six binary YES/NO checks, each with literal observed evidence: (1) `HM10`: a flat crystal end-cap strikes or rests cleanly (never a side-barrel rolling-pin slam) and the crown wings are in clear air; (2) `HM1`/`HM9`: central gold finial post plus two wide outward-sweeping layered-feather gold wings spanning `0.60–0.75×` barrel width (no missing, stubby, or rabbit-ear wings); (3) `HM1`/`HM9`: octagonal obsidian barrel with faceted translucent silver-rimmed crystal end-caps and one centered gold ankh per visible end face (not a plain black drum); (4) `HM2`/`HM3`/`HM8`: full-scale banded haft (`>= 4.1 u` full-body, or a clean bottom-edge exit on waist-up `HM5`), gauntlet `~0.6 u` below the collar, scaled naturally to hand and body; (5) `HM4`/`HM9`: bottom haft end along the haft axis, `0.11–0.13× L`, open-top riveted gold U-cradle curving into the upper shoulders of an open transparent ankh loop (not a solid cross blob or closed ring); (6) `AR1`/`ED1`/`LT1`: finished hand-inked, painted 2D comic finish matching adjacent panels (zero 3D-CGI gloss) and zero unrequested text, lightning, or artifacts. Any single NO = automatic HARD FAIL with zero override. No hammer panel may be labeled PASS or placed on a proof sheet before clearing all six; grade from 1:1 crops only, and use a separate reviewer pass from the generator whenever feasible.
- **Merge gate:** Merge of this canon-rule change stays Gate C (Dual Court + Council Steward + Mate's explicit merge approval).
