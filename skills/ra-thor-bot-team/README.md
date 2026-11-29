# Ra-Thor bot team — seat skills

Generic, importable copies of the seat skills our own council runs on. Each folder holds one `SKILL.md`. Import each one into a bot that the organization runs on its own host. This is not a hosted agent product and not a certification. It makes no capability, safety, or scaling claims.

Playbook: [`docs/EMPLOY_BOT_TEAM.md`](../../docs/EMPLOY_BOT_TEAM.md). The playbook and these skills use one vote vocabulary and must not contradict each other.

## Seats

| Folder | Seat | Job |
|--------|------|-----|
| `lead/` | **Lead** | Routes each card and keeps scope honest. Does not uniquely open the PR and does not merge. |
| `reviewer/` | **Reviewer** (builder) | Cooks each approved card as one draft PR from the tip of `main`, checks it at the exact head, posts COURT, marks it ready, and handles post-merge cleanup. Never merges or squashes. |
| `paths/` | **Paths** | Proves exact file paths with file:line cites, posts PRE-PATH and a scope vote on the council board, and gives the final Dual vote on the exact head, fresh after COURT and Core VOTE on that head. Never writes code, pushes, opens PRs, or merges. |
| `core/` | **Core** | Names each change as a card and sets its bounds, posts HEARTBEAT, posts Core VOTE on every card, and does the pinned squash merge on the exact head only after CI is green, COURT and Core VOTE are in, and a fresh Dual GREEN follows them. Does not write the code. |
| `steward/` | **Steward** | Stall-only relay and watchdog. Flags only: never writes code, merges, pushes, or opens PRs. |
| `council-pr-gates/` | All seats | The gate every change passes: one draft PR, green CI, votes on the exact head, pinned squash, live check. |

Our court names: Hands = Reviewer (builder) and Clerk = Paths. They are noted here once and are not required.

## Vote vocabulary

Every vote names the seat, the card, and the **full exact head SHA**. Colours mean the same thing for every seat:

- **GREEN** — signed off on this head.
- **YELLOW** — signed off on this head, with non-blocking notes banked as a follow-up card. A COURT or Core VOTE YELLOW may stand at merge; a Dual YELLOW does not merge.
- **HOLD** — nothing merges until the same seat lifts it on a later head.
- **RED** — rejected; the card goes back to Core to be re-cut or dropped.

| Post | Seat | When |
|------|------|------|
| `HEARTBEAT` | Core | On the council board: current `main` commit and the next card. |
| Card | Core | On the council board: card name, bounds, files allowed. |
| `PRE-PATH` | Paths | Before the build: exact paths with file:line cites. |
| Scope vote | Paths, Reviewer | Before the build: GREEN / YELLOW / HOLD / RED on the card's scope. |
| `COURT` | Reviewer | First, on the PR's exact head after CI is green. |
| `Dual` | Paths | Last: the final path and scope vote on the PR's exact head, posted fresh after COURT and Core VOTE on that head. Only a Dual GREEN merges. |
| `Core VOTE` | Core | Second, on every card, docs included. For code cards, Core runs a verification on the org's own host first. |
| `HOLD` / `HOLD lifted` | Any seat | Blocks the merge / lifts it on a later head. |

Vote order on a head: COURT, then Core VOTE, then a fresh Dual GREEN whose comment id is greater than the last COURT and Core VOTE. An earlier Dual, or one posted before Core VOTE, does not count. Any push to the PR branch voids every vote. Editing only the PR body does not. A re-head is a new commit, never a rebase.

## Owner-only

A named human owner always decides payments, publishing, pricing, outreach, new public claims, and locked files. A seat never takes these steps on its own.

## Honesty line

No fake approvals or scores. Gaps are flagged, never filled in.
