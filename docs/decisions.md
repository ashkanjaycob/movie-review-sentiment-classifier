# Decisions

## 1. Data source: SST-5 instead of scraping IMDb

**Date:** 2026-12-02

**Goal:** get labeled movie reviews to train a 3-class sentiment model (negative / neutral / positive).

**What we tried**

1. `requests` on the IMDb reviews page -> status 202 and an empty page.
2. Response headers showed `x-amzn-waf-action: challenge` (AWS WAF bot protection).
3. A real browser (Playwright) passed the first check, but IMDb then showed a CAPTCHA page ("Let's confirm you are human").

**Decision:** stop scraping IMDb. A CAPTCHA is the site clearly saying that automated access is not wanted, and IMDb's terms of use do not allow scraping. We do not try to get around it.

**Alternative chosen:** SST-5, a public dataset of movie review sentences labeled by people.

**Why SST-5**

- free and legal to use for learning and research
- human labels
- same topic as our task
- a well-known benchmark, so results can be compared with other work

**Known limits**

- sentences, not full reviews
- text is lowercase and already split into tokens (`funny ,`)
- the neutral class is smaller and its labels are less certain

**Later:** real reviews from the official TMDB API will be used to test the model on realistic text (domain shift).

## 2. Labels: 5 levels merged into 3 classes

| SST-5 label                 | Our class |
| --------------------------- | --------- |
| 0 very negative, 1 negative | negative  |
| 2 neutral                   | neutral   |
| 3 positive, 4 very positive | positive  |

Train counts: negative 3,310, neutral 1,624, positive 3,610. Neutral is about half of the others, so we use macro-F1 and neutral recall, not only accuracy.
