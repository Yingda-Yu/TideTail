# Cover Letter — Machine Learning: Science and Technology (MLST)

Dear Editors,

We submit our manuscript "Beyond Generative Fidelity: When Synthetic Data
Helps Extreme-Event Forecasting in Scientific Machine Learning — Evidence
from Five Coastal Regions" for consideration as a research paper in
Machine Learning: Science and Technology.

Generative augmentation is the standard response to rare-event scarcity in
scientific machine learning, yet its evaluations routinely rest on three
unexamined assumptions: that sliding windows are independent samples, that
distributional fidelity predicts downstream value, and that a single-seed,
single-region result generalises. Our manuscript tests all three
assumptions in a five-region, event-resolved evaluation programme for the
96 h→72 h prediction of the non-tidal coastal water-level residual (New
York Bight, US Gulf Coast, Charleston, Southeast Australia,
Thames/North Sea; 2015–2024), organised as five studies with declared
evidence status.

We believe the manuscript fits MLST's scope — development and application
of machine learning to the natural sciences with explicit attention to
scientific rigour — for four reasons:

1. **A tested map, not an anecdote.** Of 20 pre-specified
   augmentation-versus-baseline contrasts, 12 survive Bonferroni
   correction, splitting exactly six improvements and six harms. Regional
   heterogeneity is confirmed by a cluster-block bootstrap (zero
   exceedances in 10^5 null draws), and effects attenuate at high event
   severity — the opposite of what tail-motivated augmentation is asked
   to deliver.
2. **A quantified fidelity–utility dissociation.** Across 120 matched
   generator/downstream pairs and 60 evaluated rank associations,
   evaluated fidelity metrics did not reliably establish downstream
   utility (27 sign-inconsistent, 27 inconclusive, 6 weak and
   directionally mixed), while a validation-only selection rule recovered
   the better augmentation policy in 9 of 10 region–seed cells — with one
   instructive failure we report in full.
3. **Methodological discipline that changed our own conclusions.** An
   exactly matched augmentation budget, a verified 679-event census with
   event-level paired inference, checkpoint-level numerical acceptance
   separated from fidelity acceptance, and a vertical-datum audit (the
   Thames residual's 3.9 m 95th percentile is a reference-frame artefact,
   not storm variability) each reversed or bounded claims we had
   previously made internally; all withdrawals are preserved and
   documented rather than reinterpreted.
4. **Full negative-result preservation.** Failed generator repairs,
   fidelity-rejected generators producing only harms, and a withdrawn
   seed-robustness claim are reported plainly, because the alternative —
   re-tuning until the number moves — is precisely how this literature
   acquires effects that do not replicate.

Every number in the manuscript and supplement traces to an immutable,
committed artifact; the supplement carries the complete audit table,
historical analyses, and reproduction commands. The contribution is an
event-aware, budget-matched, validation-driven evaluation and selection
framework for augmentation decisions — not a new generative architecture —
and the manuscript states explicitly which conclusions are retrospective,
which remain hypotheses, and why distributional fidelity alone is an
insufficient criterion for augmentation policy in scientific machine
learning.

The manuscript is not under consideration elsewhere.

> **[TO BE CONFIRMED BY OWNER — do not submit until every field below is
> explicitly confirmed. These statements are not asserted by the
> preparation team.]**
>
> - Co-author approval: **[OWNER CONFIRMATION REQUIRED]** — all listed
>   authors have approved the manuscript and the submission.
> - Competing interests: **[OWNER CONFIRMATION REQUIRED]** — all authors
>   declare no competing interests, financial or otherwise *(to be
>   confirmed by each author; delete or amend as applicable)*.
> - Author list, affiliations and order: **[OWNER CONFIRMATION REQUIRED]**.
> - Corresponding author: **[OWNER CONFIRMATION REQUIRED — name and email]**.
> - ORCID iDs for all authors: **[OWNER CONFIRMATION REQUIRED]**.
> - Funding sources and grant numbers: **[OWNER CONFIRMATION REQUIRED —
>   must be disclosed in the Acknowledgements per MLST policy]**.
> - Recommended reviewers / opposed reviewers: **[OWNER CONFIRMATION
>   REQUIRED]**.
> - Archive DOI (e.g. Zenodo snapshot of the repository): **[OWNER
>   DECISION — currently none exists]**.
> - License agreement / open-access preference (gold OA APC decision):
>   **[OWNER DECISION]**.

Sincerely,
The Authors
