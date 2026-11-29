# Stripe Payment Links — fulfillment playbook

Reusable operator notes for selling a digital pass or a licence with a Stripe Payment Link.

The buyer pays on a Stripe-hosted page. The public site stores the link URL only. Fulfillment is a daily human check. This file adds no server, no webhook, and no key.

**Not legal or tax advice.** A person reviews buyer-facing wording before it is shown. Laws and Stripe's terms change. Re-check the linked Stripe docs before each launch.

Placeholders (`<PAYMENT_LINK_URL>`, `<PUBLIC_PAGE_URL>`, `<TERMS_URL>`, `<SUPPORT_EMAIL>`, `<DISCORD_ROLE_NAME>`, `<DISPLAY_NAME>`, `<PRODUCT_NAME>`, `<TERM_END_DATE>`) stay symbolic in git. Fill them outside the repo.

## 1. Why a Payment Link

A Payment Link is a Stripe-hosted payment page. Stripe documents it as the no-code option for a simple product: [Payment Links](https://docs.stripe.com/payment-links).

- The site needs `<PAYMENT_LINK_URL>` and nothing else from Stripe.
- That URL is public. It is not a secret key, a restricted key, or a publishable key.
- Secret keys, restricted keys, and webhook signing secrets stay off the site and out of the repo, pull requests, and CI logs.
- Create the link in the Dashboard while signed in there. This playbook does not call the API.

Stripe's fulfillment guide uses a webhook, because a buyer can pay and never reach a confirmation page, and some payment methods succeed later. Subscriptions need that handler. See [Fulfillment](https://docs.stripe.com/checkout/fulfillment).

This playbook has no server, so it does not add a webhook. Section 6 is the substitute: a person reads succeeded payments in the Dashboard. That check can lag by a day. It applies to one-time prices only.

## 2. One-time payments and renewals

Use a one-time price. The buyer pays once each time they complete `<PAYMENT_LINK_URL>`.

A subscription price bills on a schedule. Leave it unused. Leave card-on-file for a later off-session charge unused. Leave any trial that becomes a subscription unused.

Renewals are allowed. They are never automatic.

- When a term ends, the buyer may pay again at the same link. That new successful payment starts a new term.
- A passed date does not charge a card.
- Say this in the confirmation message (section 4) and in the licence email (section 6).

## 3. Fields at checkout

Checkout already asks for an email. Stripe uses it for the receipt. Leave that as the only email field. Leave the email out of git.

Payment Links accept up to three custom fields. Labels are at most 100 characters and are not translated. Stripe's API reference for `custom_fields.label.custom` says "Up to 100 characters." In the Dashboard, a field is required only if you mark it required. See [Customize a Payment Link](https://docs.stripe.com/payment-links/customize) and [Create a payment link](https://docs.stripe.com/api/payment-link/create).

| Field | Required? | Public? |
| --- | --- | --- |
| Public display name (`display_name`) | Optional. Do not mark it required. | Only when the buyer typed one. |
| Discord username (`discord_username`) | Optional, and only on the three Supporter Payment Links. | Never. |

Label the name field `Public display name (optional)`. A blank answer means the buyer stays unnamed. The email, the legal name, and the Discord username stay unpublished.

The Discord username field is live and optional on the three Supporter Payment Links only. It has been live since the 2026-11-27 go-live, alongside the optional `display_name` field. The key is `discord_username` and the label is `Discord username (optional)`. It is never on the two commercial-licence links. The value is used only to grant the Supporter role on Discord and is never copied into public repos.

Leave the third custom field unused unless the fact is needed for fulfillment and is safe to hold in Stripe. Do not collect a date of birth, a government id, or card data in a custom field. Stripe's custom-field guidance says not to collect personal, protected, or sensitive data there.

Turn on billing-address collection when section 8 needs a country. The country stays in Stripe.

## 4. Hosted confirmation page

After payment, show Stripe's hosted confirmation page. In the link editor, open **After the payment**, choose the confirmation page, and replace the default message. The custom message is at most 500 characters. See [After a payment](https://docs.stripe.com/payment-links/post-payment).

Use this wording. Edit it only to name the product. A person approves it before go-live:

> Payment received. This page is not your pass and not your licence. A person grants access after the payment shows as successful. If you typed a public display name, that name can be published after review. A blank name stays unpublished. A person drafts any licence email. We do not charge this card again. You may buy another term later by paying again.

The confirmation page is a message. Section 6 is the grant. A redirect to your own site is still not a grant.

## 5. Dashboard settings a human verifies

The public link URL does not show these three, and a Payment Link read does not return them. A person checks each one in the Dashboard before go-live, and again after any settings change. This playbook does not call the API.

1. **Successful-payment receipts.** Dashboard path: Settings → Business → Customer emails → Payments → Successful payments. Stripe sends that receipt after a live payment succeeds, when the payment has an email. Test-mode payments do not send it. The switch is a Dashboard setting, documented in [Receipts](https://docs.stripe.com/receipts). It is not a Payment Link field.
2. **Support email.** Dashboard path: Settings → Business → Business details → Public details. Confirm the address on the payment page is `<SUPPORT_EMAIL>`. An Account retrieve can return `business_profile.support_email` to a caller who uses a secret key. This playbook does not make that call. The check that matters to the buyer is the payment page.
3. **Terms URL.** Set `<TERMS_URL>` under Public details. On the Payment Link, require the terms agreement so the buyer accepts it before paying. The Payment Link record can show that the agreement is required. It does not include the URL. Open `<PAYMENT_LINK_URL>` and confirm the terms href is `<TERMS_URL>`.

## 6. Daily read-only fulfillment

Do this once a day in the Dashboard. Read the list of payments. Leave exports out of the repo. Leave buyer data out of logs.

The machine path Stripe documents is a webhook. This daily read is the no-server substitute. Wait until the Dashboard shows the payment as successful. A processing payment is not a grant. Some payment methods succeed or fail later.

For each new successful payment since the last check:

1. Confirm the product is this pass or licence, the status is successful, and the payment is not refunded or disputed.
2. Apply the region and age stops in section 8 before any grant.
3. **Discord role.** Use a bot with the Manage Roles permission. In the server role list, place the bot's role above `<DISCORD_ROLE_NAME>`. Discord lets that bot manage roles that sit below its own role. Add `<DISCORD_ROLE_NAME>` to the member whose username matches the Discord field from checkout. When that field is blank, skip the role grant. Keep the bot token in the bot host's secret store. Leave Administrator off.
4. **Public name.** When the optional display-name field is non-empty, add `<DISPLAY_NAME>` to the public supporters page in a reviewed pull request (section 7). When the field is blank, publish nothing.
5. **Licence email.** Write it in the mail client and leave it as a draft. A person sends it after step 1. Leave it unsent until that person sends it. Do not wire the draft to a webhook, a schedule, or a Stripe automation. Suggested body, with buyer details filled only in the mail client:

   > Your `<PRODUCT_NAME>` is paid. The term starts on the day the payment succeeded and ends on `<TERM_END_DATE>`. It does not renew by itself. We will not charge this card again. You can start another term later by paying again.

On the same pass, list refunds and disputes since the last check. Remove `<DISCORD_ROLE_NAME>` when the payment is refunded, disputed, or the term has ended. When a display name was published, remove it in a reviewed pull request.

Write the check's date in a private note. The note holds the date only.

## 7. Buyer data stays out of the repo

The only buyer fact that may enter git is an opted-in display name: the optional field was non-empty, and the text is the public name.

Every other buyer fact stays in Stripe or in the mail client. That includes email, legal name, billing address, country, Discord username, Discord user id, payment id, and receipt URL.

The supporters pull request:

- Changes the public page by adding or removing `<DISPLAY_NAME>` only.
- Uses a body such as: "Publish an opted-in display name from the optional checkout field."
- Omits email, payment ids, Discord ids, and country.
- Is reviewed by a person before merge. The reviewer can look at the Dashboard on their own. What they see stays out of the pull request.

When the typed name is an email address, a phone number, or a legal name the buyer did not offer as a public name, leave them unnamed.

Buyer data stays out of commit messages, pull-request titles, CI logs, issue comments, and this file.

## 8. Region and age

These are minimal-risk defaults until a person writes a wider rule. They are operator defaults. They are not legal or tax advice.

- **Region.** Keep a private country allowlist outside the repo. Start with the seller's home country only. A digital one-time Payment Link does not apply that list for you. Read the billing country in the Dashboard. When it is outside the list, skip the grant and refund the payment in the Dashboard.
- **Age.** The floor is 18. The offer the buyer already sees should say so. Checkout does not verify age. Do not add a date-of-birth field. When you learn the buyer is under 18, skip the grant and refund the payment in the Dashboard.

## 9. Go-live checklist

- [ ] The price is one-time. No subscription. No card saved for a later charge.
- [ ] `<PAYMENT_LINK_URL>` is the live link you intend. It is not written into this repo.
- [ ] No Stripe key and no webhook secret is on the site or in git.
- [ ] The public display name is optional. The Discord username field is live and optional on the three Supporter Payment Links only, never on the two commercial-licence links, and it is not public.
- [ ] Billing-address collection is on when you enforce the country allowlist.
- [ ] The hosted confirmation message matches section 4, and a person approved it.
- [ ] A person verified successful-payment receipts, `<SUPPORT_EMAIL>`, and `<TERMS_URL>` on the Dashboard screens in section 5, and the terms checkbox is required.
- [ ] The bot's role sits above `<DISCORD_ROLE_NAME>`, with Manage Roles, and the token is outside git.
- [ ] One test-mode payment was fulfilled end to end: role granted, display name rehearsed on a scratch branch that was not merged, licence email left as a draft. Test buyer data was not committed.
- [ ] The private country allowlist exists, and the offer states 18+.
- [ ] A person accepted that this file is not legal or tax advice.

## 10. Post-merge live check

After the separate change that publishes the link is merged, run this on a machine that will not commit the output. Replace the placeholders first. Leave the output out of git, pull requests, and repo logs.

```bash
for u in "<PUBLIC_PAGE_URL>" "<TERMS_URL>" "<PAYMENT_LINK_URL>"; do
  code=$(curl -sS -L -o /dev/null -w "%{http_code}" "$u")
  echo "$code $u"
done
curl -sS "<PUBLIC_PAGE_URL>" | grep -oE 'href="[^"]+"'
```

Each final status is `200`. The href list includes `<PAYMENT_LINK_URL>` and `<TERMS_URL>`. It includes no payment URL you did not mean to publish.

This playbook does not edit the site, the terms, or the supporters page. Those stay separate changes.
