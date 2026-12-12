# Updated editorial decision — Wave 3.5 targeted second review

Date: 2026-12-10 · Internal simulated decision, **not a journal verdict**.

## Decision: **MINOR REVISION → MINOR CORRECTIONS APPLIED** (post-rereview addendum)

No active CRITICAL or MAJOR scientific defect remains within this targeted
re-review. The E2 contradiction is genuinely closed, the requested numerical
headlines reproduce from frozen artifacts. **All three MINOR findings were
fixed after the review**: forest title now reads "20 protocol-frozen contrasts
(unit-level analysis)"; abstract count is machine-pinned at 284 under the
verifier regex; the legacy D-check label now states the 0.0025 m threshold and
points to the exact 2.4/2.5 counts in W35. Final verification 173/173 PASS;
main 33 pp / supplementary 23 pp; pytest 430 passed before these text-only
fixes (no code path affecting tests changed except a check label).

This verdict is **conditional on owner submission items**. It is not a finding
that the current tree is ready to upload.

## Counts

### Active findings requiring manuscript or verification edits

| Severity | Count | Items |
|---|---:|---|
| CRITICAL | **0** | None unconditional |
| MAJOR | **0** | None active in targeted scientific text |
| MINOR | **3** | m1 Fig. 4 “pre-specified/168 h” title and tracker mismatch; m2 abstract/word-count convention mismatch (287/290/297, all compliant); m3 misleading legacy 2.4/2.5 mm verification label |

### Owner/submission items carried separately

| Original severity | Count | Item and gate |
|---|---:|---|
| CRITICAL, conditional | **1** | D1: submission review mode. No active critical if single-anonymous is finally confirmed; blocks submission if double-blind is elected without anonymization. |
| MAJOR | **1** | D4: funding and competing-interest statements remain mandatory placeholders. |
| MINOR | **2** | DOI/archive; ORCID (CRediT is part of D4). |

Disclosed scientific limitations and future work—retrospective test use,
cluster/power limits, selection-null limitations, SEA anchor identity,
priority monitoring and absent prospective validation—are registered as
residual risks, not counted as unresolved revision defects. This count is for
the targeted second-round scope, not a fresh adjudication of every original
MINOR/OPTIONAL comment.

## Evidence supporting the decision

- E2 independently reproduced in **each FM family**: 4 rejected/6
  inconclusive historical status and 10/10 small-n inference; n=2–3.
- Selection recomputed: mean regret **2.073565 mm**, random **9.101533 mm**,
  always-FM **3.628774 mm**, **8/10 ≤2.4 mm**, **9/10 ≤2.5 mm**.
- Dose: **8/10 monotone**, exceptions **NY-GRU** and **SEA-GRU**.
- Holm: **8 survivors = 2 SEA + 6 CHS/Thames**, exact stored-p agreement.
- `python3 scripts/verify_manuscript_numbers.py`: **173/173 PASS**.
- Abstract ≤300 under all encountered counting methods.
- Test diff adds E2/dose regressions and shows no weakened scientific pin.

## Conditions for submission readiness

1. Correct Fig. 4(a) wording and the W35-24 tracker entry; reconcile the
   abstract-count and legacy-check labels.
2. Owner confirms D1 review mode and executes the corresponding anonymization.
3. Owner replaces all D4 placeholders with truthful funding, COI, CRediT and
   ORCID information; settle DOI timing.
4. Perform one final compile/rendered-PDF check after those edits, because the
   inspected audit PNGs predate the current PDFs.

**Simulated editorial statement:** the substantive revision is scientifically
acceptable after the three minor corrections. Submission-readiness audit is
**conditional**: PASS on reproduced numerical content, HOLD on owner-mode and
mandatory declaration items.
