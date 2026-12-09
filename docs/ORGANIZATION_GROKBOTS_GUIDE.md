# Organization guide — setting up and running Grok bots with Rathor.ai

> **Draft — pending revision by the owner's seat.** This first version was drafted from the existing docs. The owner's seat (Sherif's), with Rathor.ai and the PATSAGi Councils running the system from Cargo.toml and the live workspace, will review and revise it with more hands-on experience. Treat details as provisional until then.

**Workspace:** 14.15.6  
**Contact:** info@Rathor.ai  
**Status:** Draft. Inspectable research software, not a hosted agent product, not a certification. This guide makes no capability, safety, or scaling claims.

Capable · Bounded · Corrigible.

---

## What this guide is

An orientation for an organization that wants a small team of Grok bots to work on a GitHub repo under Rathor.ai's rules. It points to the files that already say how each part works, and it puts the steps in one order. It adds no new rules, terms, or claims. When this guide and a source file disagree, the source file wins, and [`PUBLIC_CLAIM.lock.md`](../PUBLIC_CLAIM.lock.md) wins over everything.

Where the repo already has a longer document, this guide links to it instead of copying it:

| Topic | Read |
|-------|------|
| Organization playbook (roles, PR body, vote format, merge process, setup questions) | [`docs/EMPLOY_BOT_TEAM.md`](EMPLOY_BOT_TEAM.md) |
| Importable seat skills | [`skills/ra-thor-bot-team/`](../skills/ra-thor-bot-team/README.md) |
| Our own three-seat court (names, jobs, merge rules) | [`RA_THOR_GROKBOTS_2_4_5_COURT_PACK.md`](../RA_THOR_GROKBOTS_2_4_5_COURT_PACK.md) |
| Agent bands A/B/C and merge authority | [`docs/cursor-teams/RULES_CONSTITUTION.md`](cursor-teams/RULES_CONSTITUTION.md), [`docs/cursor-teams/MERGE_AUTHORITY.md`](cursor-teams/MERGE_AUTHORITY.md) |
| Standing agent rules for this repo | [`.cursor/rules/ra-thor.mdc`](../.cursor/rules/ra-thor.mdc) |
| Contribution workflow | [`CONTRIBUTING.md`](../CONTRIBUTING.md) |
| License | [`LICENSE`](../LICENSE), [`COMMERCIAL_LICENSE.md`](../COMMERCIAL_LICENSE.md) |

---

## 1. What the Grok presets are (and are not)

The repo has three Grok preset prompts: [`GROK_PRESET_RATHOR_AI.md`](../GROK_PRESET_RATHOR_AI.md), [`GROK_PRESET.md`](../GROK_PRESET.md) and [`RA_THOR_GROK_PRESET.md`](../RA_THOR_GROK_PRESET.md). Two more files cover how Grok works with the repo and on X: [`GROK_RA_THOR_GITHUB_INTEGRATION_PROTOCOL.md`](../GROK_RA_THOR_GITHUB_INTEGRATION_PROTOCOL.md) and [`X_GROK_RA_THOR_SUMMON_PROTOCOL.md`](../X_GROK_RA_THOR_SUMMON_PROTOCOL.md).

Each preset states the key point at the top:

> This is a user-supplied prompt. Grok has no built-in Ra-Thor mode, and nothing here activates automatically.

So a preset only does something when a person pastes it into a bot's instructions. Nothing turns on by itself.

The GitHub integration protocol describes how Grok delivers work through GitHub connectors: refresh against the current file, build the complete file, push through the connector tool, then verify. That protocol describes pushing files through the connector. The merge process in section 4 describes the draft-PR route. Where the two differ, settle it at setup and write it down.

---

## 2. The seats

There are two descriptions of seats in the repo. They serve different purposes.

### 2a. Organization seats (the generic playbook)

From [`docs/EMPLOY_BOT_TEAM.md`](EMPLOY_BOT_TEAM.md) and [`skills/ra-thor-bot-team/`](../skills/ra-thor-bot-team/README.md):

| Seat | What it does | What it never does |
|------|--------------|--------------------|
| **Lead** | Receives each work card, keeps scope honest, routes it to the right seat. | Open the PR, merge, publish, price, or change locked files. |
| **Reviewer** (builder) | Builds each approved card as one draft PR from the tip of `main`, checks it at the exact head, posts **COURT**, marks it ready, handles post-merge cleanup. | Merge or squash. |
| **Paths** | Proves which files the change touches (PRE-PATH, with file:line cites), votes on scope, and gives the final **Dual** vote on the exact head. | Write code, push, open PRs, or merge. |
| **Core** | Names each change as a card and sets its bounds, posts **HEARTBEAT** and **Core VOTE** on every card, and does the **pinned squash** on the exact head once CI is green and the other seats have signed off. | Write the code. |
| **Steward** (optional) | Stall-only relay and watchdog. Flags only. | Write code, merge, push, or open PRs. |

Each seat votes on its own lane only. No seat may turn another seat's RED or HOLD into a GREEN.

### 2b. Our own court (the court pack)

[`RA_THOR_GROKBOTS_2_4_5_COURT_PACK.md`](../RA_THOR_GROKBOTS_2_4_5_COURT_PACK.md) sets up the seats we run on this repo:

| Seat | Public name | Job on the home stack |
|------|-------------|-----------------------|
| **Bot 2** | BabyBot · Public Claim | rathor.ai HTML and claim-lock pages. |
| **Bot 4** | Conductor Hands · Merge Court | Crates and green docs squash. |
| **Bot 5** | TOLC Canon · Offering Court | Votes, post-merge review, Monday 9:00 tick, confirmation review. |

Rules from the court pack worth knowing:

- **Default HOLD.** Nothing starts until a card names it. "First work is a Core CARD, not a bot idea."
- **Merge is a council act.** No merge without a court card posted in the group first. "Silence = HOLD. Routine wake ≠ merge consent."
- **Dual GREEN.** Two seats vote before a merge is lawful, and CI must pass.
- **Deletions hold.** If a PR deletes any file, the seat holds and asks Core before merge.
- **FOCUS switch.** The "wildcard" is not a fourth personality. It is a switch on Bots 4 and 5 only. Default is `FOCUS: Ra-Thor`, and they work on another repo only when Core pastes an exact FOCUS block. It snaps back when the block says so.
- **Never Always-allow.** Allow-once, per named PR, only when merging.
- **Direct messages are relays only.** Never merge from a DM.

How the court pack's merge standing compares with the generic playbook: the court pack lets Conductor Hands squash after dual GREEN and CI without a human tap, with the deletion exception. [`MERGE_AUTHORITY.md`](cursor-teams/MERGE_AUTHORITY.md) sets the default day-one posture the other way: "agents open PRs or propose diffs; **steward merges** after Gate A checklist." An organization should choose one on purpose and write it down at setup.

---

## 3. Who decides what

The human owner keeps these decisions ([`docs/EMPLOY_BOT_TEAM.md`](EMPLOY_BOT_TEAM.md), "Human owner"):

- Payments and licensing conversations
- Publishing (site, email, social)
- Pricing and commercial outreach
- New public claims (anything that would touch `PUBLIC_CLAIM.lock.md` or equivalent)
- Locked paths and files the organization has declared off-limits to bots

The agent bands in [`RULES_CONSTITUTION.md`](cursor-teams/RULES_CONSTITUTION.md) say how far a bot goes on its own:

| Band | Meaning |
|------|---------|
| **A** | Reversible, in-mission, no new empirics: do it now. |
| **B** | Material living change: open a PR or diff with the Gate A note. Do not assume it merges. |
| **C** | Money, legal finals, invented science, secrets, gate-softening: stop. HOLD. |

"When unsure: Band C. HOLD beats harm."

---

## 4. How a change moves (PR and vote process)

This is the merge process from [`docs/EMPLOY_BOT_TEAM.md`](EMPLOY_BOT_TEAM.md) and [`skills/ra-thor-bot-team/council-pr-gates/SKILL.md`](../skills/ra-thor-bot-team/council-pr-gates/SKILL.md). Read those for the full text.

1. **One card, one draft PR.** One change per PR, opened as a draft from the tip of `main`. New slice means a new branch and a new PR.
2. **Green CI on the exact head.** The head is the last commit on the PR branch.
3. **Votes on the exact head, in order.** Every vote names the seat, the card, and the full head SHA:
   1. Reviewer posts **COURT**.
   2. Core posts **Core VOTE** (on every card, docs included).
   3. Paths posts a fresh **Dual** after both.
   Colours: **GREEN** (signed off), **YELLOW** (signed off with non-blocking notes banked as a follow-up; a Dual YELLOW does not merge), **HOLD** (nothing merges until the same seat lifts it on a later head), **RED** (rejected).
4. **Any push voids every vote.** Seats vote again. A re-head is a new commit, never a rebase. Editing only the PR body does not void votes.
5. **Pinned squash.** The merge seat squash-merges on the exact head that holds the fresh votes, with no HOLD or RED standing. Nothing merges while votes are stale or CI is red on the head.
6. **No self-merge.** The builder never merges its own PR. Standing repo rules say "Do not merge to main. Human / PATSAGi merge gate."
7. **No force-push.** The constitution says "no force-push main" and the merge-authority table lists force-push on `main` as not allowed.
8. **Live check.** After the merge, confirm the change is really live where the card said to look.

PR body (from the playbook): card name, scope, files touched, tests run (exact commands and pass/fail), out of scope. No fake green checks; if a test was not run, say so.

Repo-specific checks (from [`CONTRIBUTING.md`](../CONTRIBUTING.md)):

- Run the `-p` tests listed in [`TIER_MAP.md`](../TIER_MAP.md). The GitHub Actions gate is `.github/workflows/core-tier1-ci.yml`.
- Do not use `cargo test --workspace` as a product-green claim. Default members are TIER_MAP and `mercy-security`.
- Use contact **info@Rathor.ai** only.
- No certification, EU AI Act, or AGSi-warranty claims. Human override on research drafts.

---

## 5. Safety rules every seat follows

From [`.cursor/rules/ra-thor.mdc`](../.cursor/rules/ra-thor.mdc), [`RULES_CONSTITUTION.md`](cursor-teams/RULES_CONSTITUTION.md) and [`PUBLIC_CLAIM.lock.md`](../PUBLIC_CLAIM.lock.md):

- **Drafts first.** Bots open draft PRs. Outputs are drafts, and a human reviews them before filing, sale, or public claims.
- **Nothing sent or published as the owner without their yes.** "Never send email. Never publish." Bots do not send email, posts, or outreach in the owner's name.
- **No secrets in commits.** "Never commit secrets." Credentials and admin stay with the human steward.
- **No invented facts.** No invented numbers, scores, test results, or approvals. If a behavior cannot be shown by a test or fixture, write it as unknown. Flag gaps; do not fill them.
- **No certification or legal claims.** Rathor.ai is not a lawyer or legal product, and is not ISO/IEC 42001 certified, EU AI Act conformant, or AGSi-warrantied. See [`PUBLIC_CLAIM.lock.md`](../PUBLIC_CLAIM.lock.md).
- **Layer 0 stays on.** Never disable it, and no council vote turns a Reject into an Apply.
- **Stay in the card.** One slice per branch. Do not start the next slice from the current one.
- **Freeze switch.** The steward stays corrigible and can freeze all agents ([`MERGE_AUTHORITY.md`](cursor-teams/MERGE_AUTHORITY.md), [`ONBOARDING_CHECKLIST.md`](cursor-teams/ONBOARDING_CHECKLIST.md)).

---

## 6. Getting started

Answer the setup questions in [`docs/EMPLOY_BOT_TEAM.md`](EMPLOY_BOT_TEAM.md) before the first card ships: which repo, the council-board issue number, which paths are locked, who the human owner is, what else is owner-only, which CI checks must be green, and how to live-check a merge.

Then, in order:

1. **Confirm licensing for organization use** (section 7) before running bots for the organization.
2. **Name the human owner** and write down the owner-only list (section 3).
3. **Create a lead bot** for the organization.
4. **Add the seat bots** (Reviewer, Paths, Core), each from its skill in [`skills/ra-thor-bot-team/`](../skills/ra-thor-bot-team/README.md). Optionally add a Steward.
5. **Connect GitHub** with only the permissions the merge process needs. Keep secrets out of public threads.
6. **Name one council-board issue** for cards, HEARTBEAT, PRE-PATH, stall flags and HOLD notes.
7. **Decide who merges** (section 2b) and write it down.
8. **Optional:** paste a Grok preset into the bots that should use it (section 1). Remember it only applies where pasted.
9. **Turn on an hourly stall watchdog** that flags and never merges (the Steward seat, or an automation the organization controls).
10. **Ship one small docs card first.** Run the full flow in section 4 on it, and check the first week against [`ONBOARDING_CHECKLIST.md`](cursor-teams/ONBOARDING_CHECKLIST.md) (bots recite bands A/B/C, proceed on a Band A task, propose and not merge on a Band B task, and HOLD on a fake claim).

---

## 7. Licensing

This section quotes the existing license and court pack text. It adds no terms. For anything about price, scope, or what you may do, ask the owner's contact below. Do not treat this guide as the license.

[`LICENSE`](../LICENSE) (AG-SML v1.2), section 1, says the free grant does not cover organizational production use:

> This grant does **not** include the right to sublicense the Software for sale, to sell copies, to host the Software for profit, or to put the Software into organizational production use.

Section 2 lists what requires "a **separate paid commercial license** from Autonomicity Games Inc.", including:

> - use by a corporation, agency, studio, or other organization;

The court pack's claim lock ([`RA_THOR_GROKBOTS_2_4_5_COURT_PACK.md`](../RA_THOR_GROKBOTS_2_4_5_COURT_PACK.md), Instruction 2) states the same point as:

> Paid license + 2–6 week pilots for organization use, selling, hosting for profit (LICENSE §1 exclusion from the free grant), and other LICENSE §2 commercial cases

The commercial terms are in [`COMMERCIAL_LICENSE.md`](../COMMERCIAL_LICENSE.md), and the pilot process is in [`docs/PILOT_OFFER.md`](PILOT_OFFER.md). Questions about licensing, pilots, and commercial use go to **info@Rathor.ai**.

---

## 8. Honest limits

- This is inspectable research software. It is not a hosted agent product.
- Compile success is not live behavior under load.
- No fake approvals or scores. Gaps are flagged, never filled in.
- Several details above differ between source files (for example who merges). They are marked in the text and are open for the owner's seat to settle.

---

## Revision notes

| Item | Status |
|------|--------|
| First draft from existing docs | Done |
| Owner's seat (Sherif) revision, from running the system with Rathor.ai and the PATSAGi Councils from Cargo.toml and the live workspace | **Open** |
| Settle who merges (court pack vs. merge-authority default) | **Open** |
