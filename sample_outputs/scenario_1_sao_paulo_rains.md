# Sample Output — Disruption Scenario 1

## Input
> "Heavy rains are delaying all freight leaving Sao Paulo for the next 5 days"

---

## Impact Summary

| Metric | Value |
|---|---|
| Affected Region | Sao Paulo |
| Estimated Delay | 5 days |
| Total Affected Orders | ~320 |
| Heavy/Bulky Items | ~45 |
| Average Freight Weight | 3.2 kg |
| Critical Severity | ~12 |
| High Severity | ~48 |
| Medium Severity | ~95 |
| Low Severity | ~165 |

### Mitigation Action Breakdown

| Action | Count |
|---|---|
| Delay | ~210 |
| Reroute | ~95 |
| Cancel | ~8 |
| Expedite Post-Disruption | ~7 |

---

## Sample Customer Email — Delayed Heavy/Bulky Order

**Subject:** Delivery Update: Your Order 4a3c6b7e...

Dear Customer,

We hope this message finds you well. We are writing to let you know that your
recent order (4a3c6b7e...) containing **furniture/home goods** has been impacted
by severe weather conditions in the São Paulo region.

**What happened:** Heavy rainfall has disrupted freight operations across São
Paulo, causing temporary delays in outbound shipments.

**Your updated delivery estimate:** Your order is now expected to arrive by
**[original date + 5 days]** instead of the originally estimated date.

**What we're doing:** We are closely monitoring the situation and will expedite
your shipment as soon as conditions improve. Because your item requires
specialized freight handling, rerouting is not feasible, but we are prioritizing
it for dispatch once operations resume.

**As a token of our apology**, we would like to offer you a **10% discount
coupon** on your next purchase with us.

We sincerely apologize for the inconvenience. If you have any questions, please
don't hesitate to reach out to our support team.

Warm regards,
Customer Success Team

---

## Sample Customer Email — Rerouted Lightweight Order

**Subject:** Delivery Update: Your Order 8f2d9a1c... Is Being Rerouted

Dear Customer,

We wanted to update you about your recent order (8f2d9a1c...) for
**electronics/accessories**.

Due to heavy rains affecting logistics in São Paulo, we have proactively
rerouted your package through an alternate distribution hub to minimize the
delay.

**Your updated delivery estimate:** **[original date + 3 days]** — 2 days
sooner than if we waited for São Paulo operations to resume.

**As a thank-you for your patience**, your next order will include **free
shipping**.

We appreciate your understanding and are committed to getting your order to you
as quickly as possible.

Best regards,
Customer Success Team

---

*Note: Actual order IDs, dates, and metrics will vary based on the dataset
subset loaded into the vector store. The numbers above are representative
approximations based on the Olist dataset distribution.*
