# Final Submission Readiness Decision — Wave 3.6

## **CONDITIONAL HOLD**

The scientific manuscript, numerical integrity, dual-version build and
file-level anonymisation are ready. **Unconditional READY is prohibited**
because author, funding and competing-interest confirmations remain open by
Owner mandate.

### Ready now

- 34-page identified + 34-page anonymous main manuscript; 23-page SI both.
- Shared-source LaTeX; scientific core identical between versions.
- 173/173 numerical assertions; 430/430 tests; ruff clean.
- 45/45 frozen result artifacts SHA-256 unchanged.
- 51/51 references verified; no undefined citations/references.
- Anonymous PDF text/link/metadata: 0 identity hits; nested ZIP/source scan:
  0 hits after the bundle sanitisation fix.
- Anonymous full repro archive: 430 tests + 173 assertions executed inside it.
- 7.7 MB review bundle under IOP's 50 MB per-file / 150 MB combined limits.
- `ANONYMOUS_REVIEW_PACKAGE.zip` (13.3 MB) contains only reviewer files.
- `EDITOR_ONLY_PACKAGE.zip` must remain editor-only.

### Conditions that keep status at CONDITIONAL HOLD

1. Final/complete author list, order, corresponding author, affiliations,
   emails and ORCIDs — **Owner/authors**.
2. Truthful funding statement/grant numbers and all-author competing-interest
   confirmation — **Owner/authors**.
3. CRediT roles (optional but encouraged) and approval of final text —
   **Owner/authors**; Yingda Yu's candidate roles are not approval.
4. Confirmation of the AI-use/Methods wording and actual tools/uses —
   **Owner/authors**.
5. Anonymous data/code access route during review and raw-gauge licensing /
   SEA anchor identity — **Owner + editor/data providers**.
6. Preprint disclosure and any editor guidance on self-citation/findability.
7. Confirm article type (Research paper vs Benchmarks) and journal word-count
   convention; APC/OA decision.

### Not blockers for internal delivery

- No new experiment is required for the disclosed scientific limitations.
- No public repository, visibility change, Zenodo DOI or submission action
  was taken.
- Large ZIPs are local delivery artifacts and intentionally not committed to
  Git; their scripts and SHA-256 manifest are.

Once items 1–4 are confirmed and item 5's review-access route is agreed, the
package can be re-built with final identified declarations and changed to
**READY TO SUBMIT** without rerunning model experiments.
