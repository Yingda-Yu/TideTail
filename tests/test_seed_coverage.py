"""Issue 29: all-seed claims require complete, comparable A0 inputs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import paired_significance_test as paired  # noqa: E402


@pytest.fixture
def compare(tmp_path, monkeypatch):
    data = tmp_path / "predictions"
    data.mkdir()
    out = tmp_path / "results"
    monkeypatch.setattr(paired, "PREDS_DIR", data)
    monkeypatch.setattr(paired, "RESULTS_DIR", out)

    def run(seeds, *, shift=False, short=False, better=False, extra=(), model="gru"):
        def put(name, group, seed, error, events, architecture):
            size = (len(events), 1)
            meta = {"model": architecture, "group": group, "seed": seed}
            np.savez(data / f"fx_{name}.npz", meta_json=json.dumps(meta),
                     event_ids=events, pred_residual=np.full(size, error),
                     obs_residual=np.zeros(size), future_tide=np.zeros(size))

        ids = np.arange(1, 21)
        put("candidate", "A1_oversampling", 7, 1., ids, model)
        for i, seed in enumerate(seeds):
            events = ids if not i else (ids[:-1] if short else ids + int(shift))
            put(f"base_{i}", "A0_real_only", seed, .5 if i and better else 2., events, "gru")

        monkeypatch.setattr(sys, "argv", [
            "paired", "--region", "fx", "--n-boot", "4096", "--n-perm", "4096", *extra,
        ])
        paired.main()
        return json.loads((out / "paired_significance_wave27.json").read_text())

    return run


@pytest.mark.parametrize("kwargs", [{"shift": True}, {"short": True}])
def test_cannot_drop_incompatible_seed(compare, tmp_path, kwargs):
    with pytest.raises(ValueError, match=r"fx_candidate.*99.*event"):
        compare([42, 99], **kwargs)
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize("seeds, reason", [
    ([42], "missing"),
    ([42, 99, 101], "unexpected"),
    ([42, 42, 99], "duplicate"),
    ([], "missing"),
    ([42, 99.75], "invalid"),
    ([42, True], "invalid"),
])
def test_incomplete_or_ambiguous_inventory(compare, seeds, reason):
    with pytest.raises(ValueError, match=reason):
        compare(seeds)


def test_no_cross_architecture_substitution(compare):
    with pytest.raises(ValueError, match=r"tcn.*missing"):
        compare([42, 99], model="tcn")


def test_complete_and_fragile_are_distinct(compare):
    result = compare([99, 42], better=True)
    assert result["family_size"] == 2
    assert result["survivors_global"] == []
    assert result["seed_fragile_survivors"] == [["fx", "fx_candidate", [99], [42, 99]]]


def test_predeclared_alternative(compare):
    result = compare([11, "22"], extra=("--a0-seeds", "22", "11"))
    assert result["expected_a0_seeds"] == [11, 22]
    assert result["family_size"] == 2
    assert result["bonferroni_alpha"] == .025
    assert result["survivors_global"] == [["fx", "fx_candidate"]]
    assert result["seed_fragile_survivors"] == []


@pytest.mark.parametrize("args", [("1",), ("1", "1")])
def test_require_distinct_seeds(compare, args):
    with pytest.raises(ValueError, match="distinct"):
        compare([1], extra=("--a0-seeds", *args))
