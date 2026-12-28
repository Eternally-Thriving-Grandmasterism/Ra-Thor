# RATHOR.AI™ canon v2.8: no hammer wings

Date: Dec 28, 2026, 5:58 AM ET

Mate: "Remove the hammer wings from canon, they're coming out different sometimes."

## Rule

Canon v2.8 is v2.7 LOCKED minus the hammer's dorsal 5-feather gold wings and their hub/collar knob.

- The hammer has no wings, feathers, wing hub or knob. The top of the head is the bare barrel with its gold centre band.
- Any wing or knob on the hammer is a known misfire and a FAIL.
- Everything else stays as in v2.7 LOCKED / HM-SCALE-LOCK v6: head 2.48u x 1.52u, gold centre band, double-stepped silver bezels, 8-fold step-cut obsidian-crystal caps with one upright gold ankh each, 2.0 degree outward grip angle, haft ratios, and the open HM4 pommel cradle.
- Chest falcon wings, knee wings, shield scarab wings and halo flank horns are not hammer wings and are unchanged.

## Scale landmark

Total hammer length L is measured from the top of the barrel to the pommel bottom, never from wing tips. On the hero proof the labelled total L changes from about 6.5u (wing tips) to about 6.1u (barrel top). No numeric gate limit changed.

## Supersedes

Canon v2.8 supersedes every hammer-wing requirement on `main` (base `3c54ffbb`). Under v2.8 a wingless hammer passes, and any wing, feather, wing hub or knob on the hammer FAILS. Every non-wing part of the rules listed below stays in force. Line numbers are on `main` at `3c54ffbb`.

### docs/governance/GROK-BOTS-STANDING-RULES.md

- **L91** (QC gate rows): "wing tip above head" is one of the five L-normalised proportion rows "re-based on the frozen A10 wing masks". The frozen A10 wing mask set is listed at L93–L99. The wing-tip row and the hammer-wing masks no longer apply. The other four proportion rows stay in force.
- **L105, HM1 Head**: "upward-swept twin golden crown wings", and "HARD FAIL: ... missing or crushed wings". A missing wing is no longer a fail; any wing on the hammer is a fail. The rest of HM1 stays in force, including the crystal-face ankhs.
- **L150** (Dec 24 history): "Those earlier wing-removal, head-ankh-removal, pommel-only-ankh, wingless, and Option C `1.90:1` directions are historical only. They are superseded for the hammer by Mate's Gate C Path A decision below." The Path A restoration of the wings is itself superseded by v2.8. The head-ankh part stays in force.
- **L152** (Path A permanent hammer canon): "keep the original A10 winged + head-ankh hammer" and "restores the A10 sweeping gold falcon crown wings". The winged part is superseded; the head-ankh part and the rest of Path A stay in force.
- **L155, HM9 v3**: "A10 Winged Crown", the "+Z dorsal 5-feather continuous cast-gold V-fan wing slab" (the Path A crown wings), and "HARD FAIL missing, crushed, or bloated wings". The wing slab, its span and tip-height bands, and those wing fails are superseded. The end-cap ankhs, HM4 pommel and the non-wing proportions stay in force.
- **L156, HM10**: "the forged-gold centre collar band with the +Z dorsal 5-feather continuous cast-gold V-fan wing slab stays visible on the upper/dorsal side of the barrel". The wing-slab part is superseded; the flat-face strike rule stays in force.
- **L157, 3-slot reference stack**: "with the +Z dorsal 5-feather continuous cast-gold V-fan wing slab on the flush sphere hub", and "does not override ... the +Z 5-feather wing slab, or the sphere hub". The wing and hub parts are superseded; the reference stack order and the end-cap ankhs stay in force, with the v2.8 wingless sheets as the hammer reference.
- **L158, Single-Mesh 4-View projection lock**: "+Z dorsal 5-feather continuous cast-gold V-fan wing slab on the flush `0.140 × B_D` sphere hub". The wing and hub parts are superseded; the single-mesh projection lock stays in force, projected from the v2.8 wingless mesh.
- **L159, HM11**: "+Z 5-feather wing slab", and "HARD FAIL any view or panel whose head size, end-caps, head ankhs, winged center band, haft, or pommel differ from the single v3.5 mesh". The wing-slab part is superseded; the cross-view coherence rule stays in force, judged against the v2.8 wingless mesh.
- **L164, ED1**: "the A10 winged hammer crown band", "(2) A10 Winged Crown ... +Z dorsal 5-feather continuous cast-gold V-fan wing slab on the flush `0.140 × B_D` sphere hub", and "HARD FAIL missing, crushed, or bloated wings". The wing and hub parts are superseded; the rest of ED1 stays in force, with the 1:1 zoom crop checking the bare barrel top instead of the winged crown.
- **L165, Dec 25 lock**: "This Dec 25 lock keeps Path A (winged crown, one upright gold ankh on each `±X` crystal face, transparent `HM4` pommel)", and "so the wings, hub, collar, grip rings, and pommel stay balanced". The winged-crown part is superseded; the head ankhs, HM4 pommel and the non-wing proportions stay in force.
- **L166** (barrel sub-item of the Dec 25 lock): describes the barrel, centre collar band and end-cap ankhs and names no wing. It stays in force unchanged.
- **L167**: "**+Z dorsal 5-feather wing crown:** continuous cast-gold V-fan wing slab ... welded ... into a flush `0.140 × B_D` sphere hub". This wing-crown and hub item is superseded in full.
- **L171, HM12**: "`+Z` is the ONLY legal mounting datum for the 5-feather gold wing slab and sphere hub". The wing and hub mount is superseded; the 3-axis datum and CAD gate stay in force.
- **L172, ED3**: "`+Z` wing centroid drift `<= 0.05 × B_D`, and `+Z` wing mask overlap `>= 0.80`". The wing centroid and wing-mask checks are superseded; the whole-hammer silhouette IoU `>= 0.88`, the broadside-flip fail and the wireframe overlay proof stay in force.
- **L173, ED2 / ED1 v3.1**: "including the unified +Z wing slab, sphere hub, centre collar band, both crystal-face ankhs, 8 grip rings, and transparent `HM4` pommel". The wing slab and sphere hub drop out of that 1:1 zoom check; the other listed parts stay in force.

### docs/ART-CANON-V3.4-ROLLOUT.md

- **L37**: "upright hammer in the right hand with ONE pair of gold wings above the band and an ankh pommel in a U cradle". The "ONE pair of gold wings above the band" part is superseded; the rest of the description stays in force, except where later canon changed it.

### Length landmark

Total hammer length L is now measured from the barrel top to the pommel bottom: about 6.1u, where it was about 6.5u when measured from the wing tips. No numeric gate limit changed.

## Reference files (local canon folder)

The v2.7-LOCKED base and the v2.8 masters below are local production-kit files, not stored in this repo.

- RATHORAI-3D-MASTER-v2.8-LOCKED.blend
- RATHORAI-MODEL-SHEET-v2.8-LOCKED.jpg
- HM-SCALE-LOCK-MASTER-SHEET-v2.8.jpg
- HM-SCALE-LOCK-HERO-PROOF-v2.8.jpg
- HM-SCALE-LOCK-34-HAMMER-v2.8.png
- HM-SCALE-OVERLAY-TEMPLATE-v2.8.png
- RATHORAI-v2.8-LOCKED-PAGE-EXPORT-1728x2304.png

The v2.7 files and the winged v6 hammer sheets are kept in canon/superseded/.

Issue 1 pages and covers are not redrawn by this record.
