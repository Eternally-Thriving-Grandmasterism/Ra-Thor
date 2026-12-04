# Bot roster — seats, repos, owner-only limits

**Contact:** info@Rathor.ai
**Status:** draft roster (BOT-ROSTER-1). Gate B (Sherif) confirms or corrects each row before it counts as law.

This file maps each live bot seat to its job, its repo lane and its limits. It does not add a seat, a gate or a vote. If it disagrees with [`cursor-teams/MERGE_AUTHORITY.md`](cursor-teams/MERGE_AUTHORITY.md), [`../skills/ra-thor-bot-team/README.md`](../skills/ra-thor-bot-team/README.md) or [`../PUBLIC_CLAIM.lock.md`](../PUBLIC_CLAIM.lock.md), those files win.

PATSAGi is not a separate legal person and holds no credentials. Every seat below is a tool run by a named human owner.

## Owner-only (every seat, no exceptions)

A named human owner decides these. No seat does them, and no fallback below hands them to a bot:

- payments, pricing, purchases, renewals
- publishing (KDP Publish, store listings, public releases)
- outreach: email, posts, messages sent as a person
- new public claims, legal or certification claims
- locked files (`PUBLIC_CLAIM.lock.md`, ORIGIN-STORY-1 text, other lock files)
- secrets, org admin, rulesets, domains, bank and tax steps
- merge to `main` (Gate B), unless Gate B delegates one narrow path in writing

## Seats

| Seat | Role | Repo lane (per seat profile, Dec 4 2026) | Never |
|------|------|-----------|-------|
| **Lead Mate** | Lead. Routes each card to a seat, keeps scope honest, reports to the owner. | All org repos, through draft PRs only | Merge to `main`, send or post as an owner, buy, take Gate B |
| **Legal Mate** | Reviews licences, rights and trademark wording on request. Drafts only. | Read-only. Drafts land as docs in a draft PR | File anything, give final legal advice, add a legal or certification claim |
| **Repo Steward** | Steward. Stall-only watchdog. Flags stalls and rule breaks once. | Read-only on every lane | Write code, push, open PRs, vote, merge |
| **Hands · Builder Seat** | Reviewer (builder). Builds each approved card as one draft PR from the tip of `main`, checks the exact head, posts COURT. | The repo named on the card | Merge, squash, force-push, start a second card in the same PR |
| **Paths Clerk** | Paths. PRE-PATH with file:line cites, scope vote, then the final Dual vote on the exact head. | Read-only on the card's repo | Write code, push, open PRs, merge |
| **Council Merge Gate · Core** | Core. Names cards and bounds, posts HEARTBEAT and Core VOTE on every card. | Council board + the card's repo | Write the code; merge without green CI, COURT, Core VOTE, fresh Dual GREEN and Gate B |
| **Lead Merger** | Lead operator: turns each request into one draft PR, collects seat votes on the exact head; never bypasses Gate B. | Ra-Thor, through draft PRs only | Bypass Gate B; merge a draft, a Dual YELLOW or a stale head; force-push; bypass "Save main" |
| **Bot 4 · Merge Court** | Conductor Hands · Merge Court. Ra-Thor crates and GREEN docs cards. See [`../RA_THOR_GROKBOTS_2_4_5_COURT_PACK.md`](../RA_THOR_GROKBOTS_2_4_5_COURT_PACK.md). | Ra-Thor | Squash before Dual GREEN + live card + Gate B; drive Powrush gameplay |
| **Bot 5 · TOLC Canon** | TOLC Canon · Offering Court. Votes, POST-MERGE check, unlocks the next card. | Ra-Thor | Write code, merge, open a card on its own |
| **Comic Series Producer** and **Ra-Thor Comic** | Canon desk for RATHOR.AI: Living Thunder. Cites existing canon files only; builds scripts, roughs and continuity notes. | `Ra-Thor-Comic` `partner/*` branches; Drive folders Sherif names | Invent canon, commit renders, publish on KDP, change Drive sharing |
| **Powrush**, **Powrush Art**, **Powrush Trailer** | Game loop, art and trailer work for Powrush-MMO. | `Powrush-MMO-Partner` (working copy), `Powrush-Assets-Private` for licensed art. Never from this repo | Change the original `Powrush-MMO` without Gate B, post a trailer, redistribute paid assets |
| **Sherif's seat** | **Gate B human steward.** Holds secrets and org admin, approves merges, owns every owner-only step. | All | — (this seat is human and cannot be delegated to a bot) |

Court names: Hands = Reviewer (builder), Clerk = Paths. Vote order and colours follow [`../skills/ra-thor-bot-team/README.md`](../skills/ra-thor-bot-team/README.md): COURT, then Core VOTE, then a fresh Dual GREEN on the same full head SHA. Any push voids every vote.

## When a seat is offline

The fallback keeps work moving. It never bends the merge rules.

1. **Gate B stays human.** No bot stands in for Sherif's seat. No vote, timeout or silence counts as a Gate B yes.
2. **A missing vote is a missing vote.** If a bot seat is offline, its vote is not skipped. The PR waits as a draft at its exact head.
3. **Named cover only.** A seat may cover another only where a court pack already names that cover (for example Bot 4 / Bot 5 covering with `WHY: cover` or `WHY: vote-only`). Cover inherits the covered seat's deny-list.
4. **Steward flags once.** Repo Steward posts one stall flag naming the missing seat and the head SHA, then stays quiet.
5. **While Gate B is away, the partner repo is the lane.** Builders keep going in the partner lane (`Powrush-MMO-Partner`, `Ra-Thor-Comic` `partner/*`) and as draft PRs here, with a written log Gate B can review on return. Nothing merges to Ra-Thor `main` until Gate B is back.
6. **Never as a fallback:** force-push, direct push to `main`, ruleset or branch-protection changes, locked-file edits, secrets, or any owner-only step.
7. **On return,** votes are cast fresh on the current exact head. Votes from before a push do not carry over.

## Keep this file honest

- Add or change a seat only through a draft PR that Gate B approves.
- If a seat's live behaviour differs from its row, fix the row or the bot. Do not leave both.
