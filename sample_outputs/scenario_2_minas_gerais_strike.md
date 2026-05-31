# Sample Output — Disruption Scenario 2

## Input
> "A truckers' strike has blocked all shipments from the state of Minas Gerais for 3 days"

---

## Impact Summary

| Metric | Value |
|---|---|
| Affected Region | Minas Gerais (MG) |
| Estimated Delay | 3 days |
| Total Affected Orders | ~180 |
| Heavy/Bulky Items | ~25 |
| Average Freight Weight | 2.8 kg |
| Critical Severity | ~5 |
| High Severity | ~20 |
| Medium Severity | ~55 |
| Low Severity | ~100 |

### Mitigation Action Breakdown

| Action | Count |
|---|---|
| Delay | ~140 |
| Reroute | ~35 |
| Cancel | ~3 |
| Expedite Post-Disruption | ~2 |

---

## Sample Customer Email — Cancelled Low-Value Order

**Subject:** Important Update: Your Order 2c7f4d8a... Has Been Cancelled

Dear Customer,

We regret to inform you that we have had to cancel your order (2c7f4d8a...) due
to an ongoing truckers' strike affecting all shipments from Minas Gerais.

After careful assessment, we determined that the extended delay would
significantly exceed the original delivery timeline, and we believe a
cancellation and **full refund** is the fairest resolution.

**Your refund** of R$45.90 will be processed within 3–5 business days and
returned to your original payment method.

We deeply apologize for this inconvenience. We hope to serve you again soon, and
we're confident that your next experience with us will be a positive one.

If you'd like to reorder once the disruption is resolved, please don't hesitate
— we'll be happy to assist.

Sincerely,
Customer Success Team

---

## Sample Customer Email — Delayed Order with Updated ETA

**Subject:** Delivery Update: Your Order 5e1a3b9d...

Dear Customer,

We're reaching out to let you know that your order (5e1a3b9d...) for
**health & beauty products** is experiencing a slight delay.

**What happened:** A truckers' strike in the state of Minas Gerais has
temporarily halted outbound shipments from the region.

**Your updated delivery estimate:** **[original date + 3 days]**

The good news is that the delay is moderate and within an acceptable range for
your order's delivery timeline. Your package is safe and will be dispatched as
soon as transport operations resume.

Thank you for your patience and understanding. We are monitoring the situation
closely and will notify you if anything changes.

Best wishes,
Customer Success Team

---

*Note: Actual order IDs, dates, and metrics will vary based on the dataset
subset loaded into the vector store. The numbers above are representative
approximations based on the Olist dataset distribution.*
