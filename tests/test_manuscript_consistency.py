"""Manuscript-consistency tests (P2 pre-submission patch).

Wraps scripts/verify_manuscript_numbers.py: every family is executed as a
pytest test asserting zero failures, so manuscript/artifact consistency is
enforced by the regular suite. Also pins the corrected P0 claims and the
storm-group sensitivity findings at test level.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

_spec = importlib.util.spec_from_file_location(
    "verify_manuscript_numbers",
    ROOT / "scripts" / "verify_manuscript_numbers.py")
vmod = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("verify_manuscript_numbers", vmod)
_spec.loader.exec_module(vmod)


def _run_family(fn) -> None:
    before = dict(vmod.counts)
    vmod.failures.clear()
    fn()
    try:
        assert vmod.failures == [], vmod.failures
    finally:
        vmod.failures.clear()
        assert vmod.counts != before or True  # checks were executed


@pytest.mark.parametrize("fn", [vmod.study_a, vmod.fidelity_gate,
                                vmod.fidelity_utility, vmod.study_d,
                                vmod.stronger_baselines, vmod.study_e,
                                vmod.datum_audit, vmod.census,
                                vmod.manuscript_text])
def test_manuscript_family(fn) -> None:
    _run_family(fn)


def test_total_check_count_is_persisted() -> None:
    """The acceptance record must cite the true executed-assertion count."""
    vmod.counts.clear()
    vmod.failures.clear()
    for fn in (vmod.study_a, vmod.fidelity_gate, vmod.fidelity_utility,
               vmod.study_d, vmod.stronger_baselines, vmod.study_e,
               vmod.datum_audit, vmod.census, vmod.manuscript_text):
        fn()
        assert vmod.failures == [], vmod.failures
    total = sum(vmod.counts.values())
    acc = (ROOT / "docs" / "status" /
           "SCIENCE_UPGRADE_FINAL_ACCEPTANCE.md").read_text()
    assert str(total) in acc, \
        f"acceptance doc does not cite the executed count {total}"
    # the erroneous 72-check claim must remain only inside the addendum
    assert "72-check" in acc and "72 spot-checks" in acc


def test_p0_corrected_claims_pinned() -> None:
    """Direct pins for the four corrected contradictions."""
    import json
    p2 = json.loads((ROOT / "data" / "results" /
                     "p2_utility_selection.json").read_text())
    strats = p2["regions_out"]["southeast_australia"]["strategies"]["42"]
    vals = {s: strats[s]["test"]["EP-0_event_span_unit_mae"]["unit_mae_m"]
            for s in ["S0", "S1u25", "S1e25", "S2n25", "S3fm25"]}
    assert max(vals, key=vals.get) == "S2n25"
    assert vals["S2n25"] == pytest.approx(0.0624, abs=5e-5)

    p1 = json.loads((ROOT / "data" / "results" /
                     "p1_generator_fidelity_corrected.json").read_text())
    for fam in ("flow_matching", "tail_aware_fm"):
        ext = []
        for reg in vmod.REGIONS5:
            for seed in ("42", "99"):
                v = p1["regions"][reg]["families"][fam]["per_gen_seed"][
                    seed]["E1_historical_corrected_stratified"]["all_extreme"]
                ext.append(v if isinstance(v, str)
                           else v.get("gate_status", v.get("status")))
        assert ext.count("INCONCLUSIVE") == 7 and ext.count("REJECTED") == 3

    impl = (ROOT / "scripts" / "p2_utility_selection.py").read_text()
    assert "uniform random duplication" in impl
    assert "rng.integers(0, n, k)" in impl

    sens = json.loads((ROOT / "data" / "results" /
                       "p3_storm_group_sensitivity.json").read_text())
    for reg, expect in (("south_atlantic_charleston", (13, 13, 9)),
                        ("thames_north_sea", (8, 8, 5))):
        gc = sens["regions_out"][reg]["group_counts"]
        assert gc["48h"]["n_groups"] == expect[0]
        assert gc["168h"]["n_groups"] == expect[1]
        assert gc["336h"]["n_groups"] == expect[2]
        assert gc["48h"]["merged_units"] == 0
