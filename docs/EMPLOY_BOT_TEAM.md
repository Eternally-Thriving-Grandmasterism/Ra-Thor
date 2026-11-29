# Governed bot team — organization playbook

**Workspace:** 14.15.6  
**Contact:** info@Rathor.ai  
**Public surface:** [employ.html](https://rathor.ai/employ.html) (Organizations · governed bot team)  
**Lock:** [`PUBLIC_CLAIM.lock.md`](../PUBLIC_CLAIM.lock.md)

Inspectable research software with **Mercy-Checks**. This playbook is for an organization that already has a repo, a human owner, and permission to run bots against GitHub. It is not a hosted agent product or a certification. It makes no capability, safety, or scaling claims.

Capable · Bounded · Corrigible.

---

## Roles

### Lead bot

- Receives each work card (slice).
- Keeps scope honest and routes the task to the right council seat.
- Does not open the PR itself: the Reviewer (builder) opens the one draft PR for each card.
- Does not merge, publish, price, or change locked files without the human owner. Core does the pinned squash merge.

### Council seats (three bots)

Each seat votes on its lane only. No seat may turn another seat's RED or HOLD into a GREEN.

| Seat | Votes on |
|------|-----------|
| **Reviewer** (builder) | The change itself: slice scope, honesty, wording, and whether gaps are flagged instead of invented. Cooks each approved card as **one draft PR** from the tip of `main`, checks it at the exact head, posts **COURT**, marks it ready, and handles post-merge cleanup. Never merges or squashes. |
| **Paths** | Which files and paths the PR touches — proof that the diff stays inside the named slice. Posts **PRE-PATH** (file:line cites) and a scope vote on the council board, then the final **Dual** vote on the exact head, fresh after COURT and Core VOTE on that head. Never writes code, pushes, opens PRs, or merges. |
| **Core** | Runtime, workflows, service worker, manifest, keys, security, public API, and public AI-read text (including `llms.txt`-class surfaces). Names each change as a card and sets its bounds, posts **HEARTBEAT**, posts **Core VOTE** on every card (docs included; for code cards after a verification run on the org's own host), and does the **pinned squash** on the exact head only after CI is green and the other seats have signed off. Does not write the code. |

### Steward (optional)

A stall-only relay and watchdog. **Flags only**: it never writes code, merges, pushes, or opens PRs.

Importable seat skills for all five roles: [`skills/ra-thor-bot-team/`](../skills/ra-thor-bot-team/README.md).

### Human owner

Always human, always owner-only:

- Payments and licensing conversations  
- Publishing (site, email, social)  
- Pricing and commercial outreach  
- New public claims (anything that would touch `PUBLIC_CLAIM.lock.md` or equivalent)  
- Locked paths and files the org has declared off-limits to bots  

---

## PR body format

Every draft PR from the Reviewer (builder) should carry:

1. **Card name** — the slice id (for example `EMPLOY-BOT-TEAM-1`).
2. **Scope** — what this PR is allowed to do, in plain language.
3. **Files touched** — list or table of paths.
4. **Tests run** — exact commands and pass/fail (for example `node tests/run-node-tests.js`, rc=0).
5. **Out of scope** — what this PR explicitly did **not** do.

No fake green checks. If a test was not run, say so.

---

## Vote format

One line per seat, on the **exact PR head SHA** being voted on. One vocabulary for every seat:

```text
Reviewer · COURT GREEN|YELLOW|HOLD|RED — <card> @ <full head sha>
Paths · Dual GREEN|YELLOW|HOLD|RED — <card> @ <full head sha>
Core · VOTE GREEN|YELLOW|HOLD|RED — <card> @ <full head sha>
Reason: …
```

- **GREEN** — signed off on this head.
- **YELLOW** — signed off on this head, with non-blocking notes banked as a follow-up card. A COURT or Core VOTE YELLOW may stand at merge; a Dual YELLOW does not merge.
- **HOLD** — nothing merges until the same seat lifts it on a later head (see HOLD handling).
- **RED** — rejected; the card goes back to Core to be re-cut or dropped.

Every PR gets all three, in this order on the same exact head: the Reviewer posts **COURT**, then Core posts **Core VOTE**, then Paths posts a fresh **Dual** whose comment id is greater than the last COURT and Core VOTE. An earlier Dual, or one posted before Core VOTE, does not count. Before the build, Core posts **HEARTBEAT** and the card, Paths posts **PRE-PATH**, and Paths and the Reviewer post a scope vote with the same four colours.

Examples:

```text
Reviewer · COURT GREEN — EMPLOY-BOT-TEAM-1 @ abc123…def
Reason: Scope matches the card; gaps named in PR body.

Paths · Dual HOLD — EMPLOY-BOT-TEAM-1 @ abc123…def
Reason: Touches sw.js; card did not list LOCK bump — add to files touched or revert sw change.
```

Earlier versions of this playbook used `ACCEPT|AMEND`. They map as: `ACCEPT` → **GREEN** (or **YELLOW** with non-blocking notes); `AMEND` → **HOLD** when the change is needed before merge, or **YELLOW** when it can wait for a follow-up card. **RED** is new. `ACCEPT|AMEND` is no longer used.

---

## Vote-request format

When the Reviewer (or Lead) asks seats to vote (or re-vote), post:

```text
Vote request — PR #<number> @ <full head sha>
CI: <green|red> on this head
Since last vote: <short list of commits or “initial head”>
```

Seats reply with the vote format above as PR comments (or as threaded replies the org documents).

---

## Mercy-Checks merge process

1. **One draft PR** from the tip of `main`, opened by the Reviewer (builder) for a card Core named.
2. **Green CI** on the exact PR head commit.
3. **Seat votes** posted on that exact head SHA, in order: COURT, then Core VOTE, then a fresh Dual.
4. **Any new push** to the PR branch voids prior votes — seats vote again. A re-head is a new commit, never a rebase.
5. **Pinned squash** by Core, on the exact head SHA that holds a fresh Dual GREEN after COURT and Core VOTE (each GREEN or YELLOW), with no HOLD or RED standing. A Dual YELLOW does not merge.
6. **Live check** — after merge, confirm the change is really on the site (URL or check named in the card).

Nothing merges while votes are stale or CI is red on the head.

---

## HOLD handling

Any seat may post:

```text
HOLD @ <full head sha>
Reason: …
```

While a HOLD stands on the current head, **nothing merges**. The seat that posted HOLD lifts it on a **later head** with:

```text
HOLD lifted @ <new full head sha>
Reason: …
```

Other seats re-vote on the new head.

---

## Stall watchdog (hourly)

An hourly job (the Steward seat, or an automation the org controls) should:

- List open draft PRs owned by the bot team.
- Flag on the **council-board issue** when:
  - A PR has had no progress for the org’s agreed window,
  - Votes are stale after a push,
  - CI is red on the current head,
  - A HOLD has stood too long without owner attention.

The watchdog **never** merges, reverts, or pushes on its own. It only flags.

---

## Coordination

- **GitHub** — PRs, checks, and comments are the system of record.
- **Council-board issue** — one long-lived issue per repo (number chosen at setup) for cards, HEARTBEAT, PRE-PATH, stall flags, HOLD summaries, and owner pings.
- **Bot-to-bot messages** — direct handoffs when a seat needs context from the lead or another seat (tooling is the org’s choice; keep secrets out of public threads).

---

## First-run setup questions

Answer these before the first card ships:

| Question | Why |
|----------|-----|
| Which repo? | Lead bot and seats need a single canonical remote. |
| Council-board issue number? | Stall flags and HOLD summaries need a home. |
| Which paths are locked? | Paths seat enforces slice boundaries. |
| Who is the human owner? | Owner-only actions must have a named person. |
| Which items are owner-only beyond the default list? | Org policy may add domains (for example brand voice). |
| Which CI checks must be green? | Merge process keys off named checks on the head. |
| Live-check URL or command? | Post-merge proof the site picked up the change. |

---

## Five-step setup (summary)

1. Create a **lead bot** for the organization.
2. Add the three **seat bots** (Reviewer, Paths, Core), each from its skill in `skills/ra-thor-bot-team/`.
3. **Connect GitHub** with the permissions your Mercy-Checks merge process needs.
4. **Name one council-board issue** for stall flags and HOLD notes.
5. Turn on an **hourly stall watchdog** (flags only), such as the optional Steward seat.

---

## Honesty line

No fake approvals or scores. Gaps are flagged, never filled in. Inspectable research software. It makes no capability, safety, or scaling claims.

---

## Related docs

- Employ spine: [`docs/EMPLOY.md`](EMPLOY.md)  
- Public briefing: [`docs/PUBLIC_EMPLOY_BRIEFING.md`](PUBLIC_EMPLOY_BRIEFING.md)  
- Optional model contract: [`docs/OPTIONAL_MODEL.md`](OPTIONAL_MODEL.md)  

Organizations license via **info@Rathor.ai**. Small organisations can buy a self-serve 12-month commercial licence on the Plans page: https://rathor.ai/plans.html. No license key is sent; the terms of sale are the licence.
