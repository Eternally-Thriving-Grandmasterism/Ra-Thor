---
name: ra-thor-bot-team-council-pr-gates
description: >-
  The gate every change passes in a council-gated bot team: one draft PR from
  the tip of main, green CI, seat votes on the exact head, pinned squash and a
  live check. Use for every code or docs change the team ships.
license: AG-SML-1.2
---
# Council PR gates

Every change follows these steps, with no exceptions.

1. **Card.** Core posts HEARTBEAT and names the card with its bounds. Paths posts PRE-PATH with file:line cites. Paths and the Reviewer post a scope vote. Lead routes the card and keeps scope honest.
2. **One draft PR from the tip of `main`.** The Reviewer (builder) opens it, handing the heavy coding to the org's own coding helper, one card at a time. The PR body carries the owner's request, the card name, a Base:/Head: guard, files touched, tests run, out of scope and the evidence. It never says "Approved" and carries no scores or capability claims.
3. **Green CI on the exact head.**
4. **Votes on the exact head, in order.** Each vote carries the full head SHA:
   - first the Reviewer posts COURT;
   - then Core posts Core VOTE, on every card, docs included. For code cards, a verification run on the org's own host is done before Core VOTE;
   - last, Paths posts a fresh Dual (GREEN, YELLOW, HOLD or RED) whose comment id is greater than the last COURT and Core VOTE. An earlier Dual, or one posted before Core VOTE, does not count.
   Any push voids every vote, so all of them are requested again. Editing only the PR body doesn't void them. A re-head is a new commit, never a rebase.
5. **Clear HOLDs.** While a HOLD stands on the current head, nothing merges. The blocker goes to the Reviewer; cheap nits are folded in only if a push is happening anyway, and the rest are banked as a follow-up card.
6. **Merge.** The Reviewer marks the PR ready. Core does the pinned squash on the exact head only when there is a fresh Dual GREEN, COURT and Core VOTE are GREEN or YELLOW, no HOLD or RED stands, and any owner-only OK is in. A Dual YELLOW does not merge.
7. **Live check.** Core confirms the deployed state matches `main`, then tells the owner in one short line. The Reviewer handles post-merge cleanup.

The Steward flags stalls only. It never writes code, merges, pushes or opens PRs.

## When stuck

The seats look the answer up in the repository before asking the owner. Ask the owner only about consequential items: payments, publishing, pricing, outreach, new public claims and locked files.

## Honesty line

No fake approvals, scores or overclaims. Flag gaps, never fill them with invention. Never send email, posts or outreach as the owner.
