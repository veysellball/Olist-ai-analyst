## The Assistant's Job

- **Who asks:** Category managers, operations leads, and leadership (e.g. before weekly/monthly reviews)
- **What they ask:** Ad-hoc metric lookups, segment/category comparisons, and root-cause / "why did X change?" questions
- **What they do with the answer:** Make pricing, seller, logistics, and category decisions or put numbers into stakeholder slides
- **Cost of a wrong answer that looks right:** High — a plausible wrong number (e.g. reporting 92% on-time delivery when it is actually 87.6%) silently enters a slide and drives a bad business decision
- **Cost of "I can't answer that":** Low — the user waits a few hours for an analyst or checks the Project 3 dashboard
- **Therefore, when unsure, the assistant should:** Refuse or ask for clarification rather than guess (because a wrong answer is much worse than no answer)
- **What they do today without it:** Open the Project 3 dashboard (fast, but limited to pre-built KPIs) or ping an analyst and wait hours for an ad-hoc query

### Why a wrong answer is worse than no answer
A refusal costs the user a few hours waiting for an analyst. A plausible wrong number goes into a slide and a decision. This asymmetry is why we measure **"answered when it shouldn't have"** separately from accuracy, and why the system prompt explicitly tells the model that refusing is allowed.

### What "today" is
The baseline isn't "no answer" — it's the Project 3 dashboard (fast, but only the questions it was built for) and an analyst (flexible, but slow). The assistant's value is the **long tail of ad-hoc questions**, so the eval set must contain long-tail questions, not just the dashboard's KPIs.

### Out-of-scope / What the assistant can't see
- `geolocation` table (~1M rows of zip-prefix coordinates with duplicates) is intentionally excluded. Location below state level is not available, and the assistant should state *"location below state level isn't available"* rather than guess.
