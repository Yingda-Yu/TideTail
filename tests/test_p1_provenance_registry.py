"""P1.0 provenance-registry parser tests (pure functions, no I/O)."""
import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "p1_registry",
    Path(__file__).resolve().parents[1] / "scripts"
    / "make_p1_provenance_registry.py")
p1 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(p1)


class TestParseV2Name:
    def test_a0_real_only(self):
        d = p1.parse_v2_name("ny_bight_A0_real_only_gru_seed42")
        assert d["region"] == "ny_bight"
        assert d["arm"] == "A0_real_only"
        assert d["generator_config"].startswith("none")
        assert d["augmentation_ratio"] == "0.0"
        assert d["downstream_arch"] == "gru"
        assert d["downstream_seed"] == "42"

    def test_a3_fm_arm(self):
        d = p1.parse_v2_name(
            "south_atlantic_charleston_A3_fm_s99_ratio_0.25_tcn_seed99")
        assert d["region"] == "south_atlantic_charleston"
        assert d["generator_config"] == "flow_matching"
        assert d["generator_seed"] == "99"
        assert d["augmentation_ratio"] == "0.25"
        assert d["generator_checkpoint"].endswith(
            "flow_matching_south_atlantic_charleston_seed99.pt")

    def test_region_with_underscores(self):
        d = p1.parse_v2_name("thames_north_sea_A1_oversampling_gru_seed42")
        assert d["region"] == "thames_north_sea"
        assert d["arm"] == "A1_oversampling"

    def test_rejects_non_downstream(self):
        assert p1.parse_v2_name("ny_bight_persistence") is None
        assert p1.parse_v2_name("ny_bight_persistence_v2") is None
        assert p1.parse_v2_name("unknown_region_A0_real_only_gru_seed42") \
            is None


class TestBackupStatus:
    def test_original(self):
        assert p1.backup_status("data/predictions/v2/ny_bight_A0.npz") \
            == "original"

    def test_backup_dirs(self):
        assert p1.backup_status(
            "data/predictions/v2/v2_before_storm_ids/x.npz") \
            == "historical_backup"
        assert p1.backup_status(
            "data/predictions/v2_backup_before_event_ids/x.npz") \
            == "historical_backup"


class TestBaselineRegex:
    def test_v2_and_legacy_kinds(self):
        assert p1.BASE_RE.match("ny_bight_persistence_v2")
        assert p1.BASE_RE.match("ny_bight_seasonal_24h")
        assert p1.BASE_RE.match("us_gulf_coast_seasonal_v2")
        assert not p1.BASE_RE.match("ny_bight_A0_real_only_gru_seed42")

    @pytest.mark.parametrize("kind,exp", [
        ("persistence", "persistence"),
        ("seasonal_24h", "seasonal_24h"),
    ])
    def test_kind_extraction(self, kind, exp):
        m = p1.BASE_RE.match(f"thames_north_sea_{kind}")
        assert m.group("kind") == exp
