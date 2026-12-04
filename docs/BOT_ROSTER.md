# Bot roster — seats, repos, owner-only limits

**Contact:** info@Rathor.ai
**Status:** draft roster (BOT-ROSTER-1). Gate B (Sherif) confirms or corrects each row before it counts as law.

This file maps each live bot seat to its job, its repo lane and its limits. It does not add a seat, a gate or a vote. If it disagrees with [`cursor-teams/MERGE_AUTHORITY.md`](cursor-teams/MERGE_AUTHORITY.md), [`../skills/ra-thor-bot-team/README.md`](../skills/ra-thor-bot-team/README.md) or [`../PUBLIC_CLAIM.lock.md`](../PUBLIC_CLAIM.lock.md), those files win.

PATSAGi is not a separate legal person and holds no credentials. Every seat below is a tool run by a named human owner.

Line cites below are to the tip of `main` at `3b608a39` (TM-MARKS-1), the base of this PR. A row, or part of a row, that has no cite in a repo file is marked **unsourced, to be confirmed by Sherif**. Nothing unsourced is invented here; it is only flagged.

## Owner-only (every seat, no exceptions)

A named human owner decides these. No seat does them, and no fallback below hands them to a bot:

- payments, pricing, purchases, renewals
- publishing (KDP Publish, store listings, public releases)
- outreach: email, posts, messages sent as a person
- new public claims, legal or certification claims
- locked files (`PUBLIC_CLAIM.lock.md`, ORIGIN-STORY-1 text, other lock files)
- secrets, org admin, rulesets, domains, bank and tax steps
- merge to `main` (Gate B), unless Gate B delegates one narrow path in writing

Source: [`skills/ra-thor-bot-team/README.md`](../skills/ra-thor-bot-team/README.md):42–44; [`cursor-teams/MERGE_AUTHORITY.md`](cursor-teams/MERGE_AUTHORITY.md):17, :42–50. "KDP Publish", "rulesets", "domains", "bank and tax" are unsourced, to be confirmed by Sherif.

## Seats

| Seat | Role | Repo lane (per seat profile, Dec 4 2026) | Never | Source |
|------|------|-----------|-------|--------|
| **Lead Mate** | Lead. Routes each card to a seat, keeps scope honest, reports to the owner. | All org repos, through draft PRs only | Merge to `main`, send or post as an owner, buy, take Gate B | Role (Lead): [`skills/ra-thor-bot-team/README.md`](../skills/ra-thor-bot-team/README.md):11. Name "Lead Mate", the "all org repos" lane, and "reports to the owner" / "buy": **unsourced, to be confirmed by Sherif**. "Does not merge" is :11; owner-only and Gate B are :42–44 and [`MERGE_AUTHORITY.md`](cursor-teams/MERGE_AUTHORITY.md):42–50. |
| **Legal Mate** | Reviews licences, rights and trademark wording on request. Drafts only. | Read-only. Drafts land as docs in a draft PR | File anything, give final legal advice, add a legal or certification claim | **Unsourced, to be confirmed by Sherif.** (The name appears in passing at `scripts/GOLIVE-SWAP.md:52`, which is not a role definition.) |
| **Repo Steward** | Steward. Stall-only watchdog. Flags stalls and rule breaks once. | Read-only on every lane | Write code, push, open PRs, vote, merge | Role (Steward): [`skills/ra-thor-bot-team/README.md`](../skills/ra-thor-bot-team/README.md):15 ("never writes code, merges, pushes, or opens PRs"). Name "Repo Steward", "vote", and "read-only on every lane": **unsourced, to be confirmed by Sherif**. |
| **Hands · Builder Seat** | Reviewer (builder). Builds each approved card as one draft PR from the tip of `main`, checks the exact head, posts COURT. | The repo named on the card | Merge, squash, force-push, start a second card in the same PR | [`skills/ra-thor-bot-team/README.md`](../skills/ra-thor-bot-team/README.md):12, :18 (Hands = Reviewer). "Force-push" and "second card in the same PR": **unsourced, to be confirmed by Sherif** (force-push of `main` is separately forbidden in [`MERGE_AUTHORITY.md`](cursor-teams/MERGE_AUTHORITY.md):58). |
| **Paths Clerk** | Paths. PRE-PATH with file:line cites, scope vote, then the final Dual vote on the exact head. | Read-only on the card's repo | Write code, push, open PRs, merge | [`skills/ra-thor-bot-team/README.md`](../skills/ra-thor-bot-team/README.md):13, :18 (Clerk = Paths). |
| **Council Merge Gate · Core** | Core. Names cards and bounds, posts HEARTBEAT and Core VOTE on every card. | Council board + the card's repo | Write the code; merge without green CI, COURT, Core VOTE, fresh Dual GREEN and Gate B | Role (Core): [`skills/ra-thor-bot-team/README.md`](../skills/ra-thor-bot-team/README.md):14, :31–32, :37. Name "Council Merge Gate" and the "council board" lane: **unsourced, to be confirmed by Sherif**. Gate B as a required merge condition is [`MERGE_AUTHORITY.md`](cursor-teams/MERGE_AUTHORITY.md):42–50 (README:14 describes Core doing the pinned squash after the vote chain). |
| **Lead Merger** | Lead operator: turns each request into one draft PR, collects seat votes on the exact head; never bypasses Gate B. | Ra-Thor, through draft PRs only | Bypass Gate B; merge a draft, a Dual YELLOW or a stale head; force-push; bypass "Save main" | Seat profile, Dec 4 2026 (council ruling C1 in this PR's body). **Unsourced in repo docs, to be confirmed by Sherif.** Dual YELLOW does not merge: [`skills/ra-thor-bot-team/README.md`](../skills/ra-thor-bot-team/README.md):25. |
| **Bot 4 · Merge Court** | Conductor Hands · Merge Court. Ra-Thor crates and GREEN docs cards. See [`../RA_THOR_GROKBOTS_2_4_5_COURT_PACK.md`](../RA_THOR_GROKBOTS_2_4_5_COURT_PACK.md). | Ra-Thor | Squash before Dual GREEN + live card + Gate B; drive Powrush gameplay | [`RA_THOR_GROKBOTS_2_4_5_COURT_PACK.md`](../RA_THOR_GROKBOTS_2_4_5_COURT_PACK.md):16, :88–91, :174, :202–209. "Drive Powrush gameplay" unless a FOCUS block is pasted: :64–67, :194. Adding Gate B to the merge bar is [`MERGE_AUTHORITY.md`](cursor-teams/MERGE_AUTHORITY.md):42–50 (the court pack describes squash after Dual GREEN; it does not itself name Gate B). |
| **Bot 5 · TOLC Canon** | TOLC Canon · Offering Court. Votes, POST-MERGE check, unlocks the next card. | Ra-Thor | Write code, merge, open a card on its own | [`RA_THOR_GROKBOTS_2_4_5_COURT_PACK.md`](../RA_THOR_GROKBOTS_2_4_5_COURT_PACK.md):17, :93–97. "Write code" / "open a card on its own": **unsourced as a deny-list, to be confirmed by Sherif** (the pack gives Bot 5 vote, POST-MERGE and next-card unlock, not a coding role). |
| **Comic Series Producer** and **Ra-Thor Comic** | Canon desk for RATHOR.AI: Living Thunder. Cites existing canon files only; builds scripts, roughs and continuity notes. | `Ra-Thor-Comic` `partner/*` branches; Drive folders Sherif names | Invent canon, commit renders, publish on KDP, change Drive sharing | **Unsourced, to be confirmed by Sherif.** (No repo file on `main` defines this seat or names that lane.) |
| **Powrush**, **Powrush Art**, **Powrush Trailer** | Game loop, art and trailer work for Powrush-MMO. | Partner working copy of Powrush-MMO; a private assets repo for licensed art. Never from this repo | Change the original `Powrush-MMO` without Gate B, post a trailer, redistribute paid assets | Powrush as a separate repo, not driven from here: [`.cursor/rules/ra-thor.mdc`](../.cursor/rules/ra-thor.mdc):11; [`AGENT_PROTOCOL.md`](AGENT_PROTOCOL.md):22–27 (Bot 1, "other repo"); [`RA_THOR_GROKBOTS_2_4_5_COURT_PACK.md`](../RA_THOR_GROKBOTS_2_4_5_COURT_PACK.md):4, :31. Names "Powrush Art" and "Powrush Trailer", the partner working-copy lane, the private assets repo, and "post a trailer" / "redistribute paid assets": **unsourced, to be confirmed by Sherif.** |
| **Sherif's seat** | **Gate B human steward.** Holds secrets and org admin, approves merges, owns every owner-only step. | All | — (this seat is human and cannot be delegated to a bot) | Role: [`cursor-teams/MERGE_AUTHORITY.md`](cursor-teams/MERGE_AUTHORITY.md):17, :42–50. Current steward named: [`.cursor/rules/ra-thor.mdc`](../.cursor/rules/ra-thor.mdc):7, :27. "Cannot be delegated to a bot" follows :42–50 (human steward, or a future named co-steward under written onboarding). |

Court names: Hands = Reviewer (builder), Clerk = Paths. Vote order and colours follow [`../skills/ra-thor-bot-team/README.md`](../skills/ra-thor-bot-team/README.md):18, :22–40: COURT, then Core VOTE, then a fresh Dual GREEN on the same full head SHA. Any push voids every vote.

## When a seat is offline

The fallback keeps work moving. It never bends the merge rules.

1. **Gate B stays human.** No bot stands in for Sherif's seat. No vote, timeout or silence counts as a Gate B yes. Source: [`cursor-teams/MERGE_AUTHORITY.md`](cursor-teams/MERGE_AUTHORITY.md):42–50.
2. **A missing vote is a missing vote.** If a bot seat is offline, its vote is not skipped. The PR waits as a draft at its exact head. Source: [`skills/ra-thor-bot-team/README.md`](../skills/ra-thor-bot-team/README.md):40 (vote order on an exact head; a Dual YELLOW does not merge, :25).
3. **Named cover only.** A seat may cover another only where a court pack already names that cover (for example Bot 4 / Bot 5 covering with `WHY: cover` or `WHY: vote-only`). Cover inherits the covered seat's deny-list. Source: [`RA_THOR_GROKBOTS_2_4_5_COURT_PACK.md`](../RA_THOR_GROKBOTS_2_4_5_COURT_PACK.md):19, :64–69.
4. **Steward flags once.** Repo Steward posts one stall flag naming the missing seat and the head SHA, then stays quiet. Source for Steward flags-only: [`skills/ra-thor-bot-team/README.md`](../skills/ra-thor-bot-team/README.md):15. "Once, then quiet" and the head-SHA form: **unsourced, to be confirmed by Sherif.**
5. **While Gate B is away, the partner repo is the lane.** Builders keep going in the partner lane and as draft PRs here, with a written log Gate B can review on return. Nothing merges to Ra-Thor `main` until Gate B is back. Source for "nothing merges without Gate B": [`cursor-teams/MERGE_AUTHORITY.md`](cursor-teams/MERGE_AUTHORITY.md):42–50. The partner-lane rule itself: **unsourced, to be confirmed by Sherif.** (Specific partner repo names are omitted until Gate B confirms them.)
6. **Never as a fallback:** force-push, direct push to `main`, ruleset or branch-protection changes, locked-file edits, secrets, or any owner-only step. Source: [`cursor-teams/MERGE_AUTHORITY.md`](cursor-teams/MERGE_AUTHORITY.md):56–62; owner-only as above. "Ruleset or branch-protection changes": **unsourced as a named fallback deny, to be confirmed by Sherif** (force-push of `main` is :58).
7. **On return,** votes are cast fresh on the current exact head. Votes from before a push do not carry over. Source: [`skills/ra-thor-bot-team/README.md`](../skills/ra-thor-bot-team/README.md):40.

## Keep this file honest

- Add or change a seat only through a draft PR that Gate B approves.
- If a seat's live behaviour differs from its row, fix the row or the bot. Do not leave both.
