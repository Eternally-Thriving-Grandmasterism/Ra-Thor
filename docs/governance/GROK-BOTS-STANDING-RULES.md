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

## Transparent-Ankh HM4, HM8 Full-Body Hammer Length, SH1-SH3 Shield-Arm Biomechanics, SH4 Painted Forged-Relief Shield Gate & Rear Shield Harness Canon (Dec 22, 2026)

Recorded Dec 23, 2026, aligned with the local canon-lock QC gate (`QC-GATE.md`). These are manual rows checked by the reviewer on native-resolution zoom crops. **No gate threshold is loosened, and HM1-HM7 and the H4 horn rules stay in force unchanged.** Numbering stays distinct: **HM4** transparent-ankh pommel, **HM8** full-body hammer length, **SH1** bent-elbow shield carry, **SH2** rear / rear-3/4 shield-arm readability plus the Rear Shield Harness Canon, **SH3** shield scale, **SH4** 2D painted forged-relief shield gate. SH4 is its own gate and is not folded into SH1-SH3.

- **Transparent-ankh HM4 pommel (Mate, Dec 23, 2026, 2:30 PM ET):** the openings inside the standing gold ankh loop and inside the riveted gold U-cradle of the RATHOR.AI warhammer pommel are transparent, so the background shows through them, in 3D rigs, comics, covers, and video. The two cradle arms rise and close in against the handle, so the cradle meets the shaft at one fixed size, style and shape, always perfectly to spec and canon. The oval at the top of the standing ankh is the ankh's own loop and is required; do not add a separate gold band over the top of the ankh loop. The pommel stays 12% of L (pommel / L = 0.11-0.13, about 0.88 u). This replaces the Dec 22 solid-backed pommel and its solid recessed dark obsidian-steel backing core. (Mate, Dec 23, 2026, 2:30 PM ET: "Change canon for hilt ankh to be transparent, because it keeps happening, and maybe make the open U close af the handle, so we always have it reach the same size, style, shape and all perfectly to spec and canon, Mate!") The other existing HM4 hard fails stay in force (a separate gold band over the ankh loop, crescent or anchor read, bare ankh, orb, cap or spike, non-gold pommel). HARD FAIL: a solid backing or opaque fill inside the ankh loop or the U-cradle interior, or a separate gold band that joins the two U-cradle arms over the top of the ankh loop.
- **HM8 Full-Body Hammer Length (Mate, Dec 22, 2026):** total RATHOR.AI warhammer length L is strictly 1.00-1.10x hero height H (canon 1.07xH, haft/head-h 2.9-3.8, zero polearm drift). In full-body standing shots with boots visible, the transparent-ankh HM4 pommel must terminate visibly near shin/ankle/boot level, fully inside the frame and above the bottom border or plaque. HM5 bottom-border shaft exit applies only to waist-up or mid-thigh crops, never to full-body standing shots. HARD FAIL: L > 1.10xH; haft / head-h > 4.2 (polearm/spear drift); in a full-body shot the shaft runs past knees/boots into the bottom border or the pommel is off-frame.
- **SH1 Natural bent-elbow shield carry (Mate, Dec 22, 2026):** RATHOR.AI's shield-carrying left arm must show a natural heroic bent elbow (~25-65 degrees; guard/ready ~35-50 degrees) and a clearly visible armored forearm engaging the shield, aligned naturally with the shield axis. HARD FAIL: the arm awkwardly hidden, or hanging straight down while the shield hovers stiffly behind the shoulder or cape.
- **SH2 Rear / rear-3/4 shield-arm readability (Mate, Dec 22, 2026):** in rear / rear-3/4 views, keep the cape clear of the left elbow and vambrace so the armored left shoulder, upper arm, elbow, and forearm engaging the shield, and the internal dark obsidian-steel and gold rear shield mounts, read cleanly and look physically grounded. HARD FAIL: the cape swallowing the left arm, or the front crest facing backward. The Rear Shield Harness Canon below applies.
- **SH3 Shield scale lock (Mate, Dec 22, 2026):** tower shield height is locked to the A10/v3.5 canon proportion (~0.70x hero height H; pass band 0.68-0.72xH; v3.5 spec 0.700 H); never oversized into a door-sized slab. HARD FAIL: a shield oversized beyond ~0.75xH or shrunk well below canon. A proposed 0.50-0.55xH value conflicts with the locked A10/v3.5 measurements and is NOT adopted.
- **SH4 2D Painted Forged-Relief Shield Gate (PATSAGi Councils 9-0 and Mate, Dec 22, 2026):** on all 2D RATHOR.AI comic covers, panels, and website heroes, the Tree of Life tower shield must render in painted 2D A10 forged metallic relief: hand-inked obsidian plate, beveled cast-gold Greek-key border, volumetric lighting, and sculpted raised scarab / Tree-of-Life / braid relief. Zero-exemption HARD FAIL: flat 3D-mockup, clay, or CAD shields, or flat line-art or vector overlays.
- **Rear Shield Harness Canon (Mate, Dec 22, 2026):** when RATHOR.AI's shield is seen from behind, its mounting harness must be canon-matched sleek dark obsidian-steel and gold forearm clamps/straps mounted strictly inside the recessed inner back face of the shield, well inside the outer gold rim on every side. Never off-canon medieval brown leather belts or oversized buckles, and never wrapping over, around, or past the outer gold rim of the shield. HARD FAIL: any of these; regenerate, with no patching exemption.
- **Zero exemption:** transparent-ankh HM4, HM8, SH1-SH3, SH4, and Rear Shield Harness fails are regenerated (HM8 together with HM1-HM7 from A10, the measured proportional overlay, A5, and the v3.5 pose block), never patched, warped, or stretched. The mandatory high-res hammer zoom-in crop also checks the transparent-ankh HM4 pommel interior and HM8.
