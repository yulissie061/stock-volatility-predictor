import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from features import ALL_FEATURE_COLUMNS, CROSS_SECTIONAL_COLUMNS
from ablation import CONFIGS, GROUPS, V1_COLUMNS, ADDED_COLUMNS


def test_groups_partition_added_columns():
    flat = [c for cols in GROUPS.values() for c in cols]
    assert sorted(flat) == sorted(ADDED_COLUMNS)
    assert len(flat) == len(set(flat))


def test_v1_excludes_all_added_groups():
    for c in ADDED_COLUMNS:
        assert c not in V1_COLUMNS
    # parkinson was already in v1 and must stay
    assert "parkinson_21" in V1_COLUMNS
    assert "rv_21" in V1_COLUMNS


def test_configs_are_subsets_and_full_is_all():
    assert CONFIGS["full"] == list(ALL_FEATURE_COLUMNS)
    assert CONFIGS["v1"] == V1_COLUMNS
    for name, cols in CONFIGS.items():
        assert set(cols) <= set(ALL_FEATURE_COLUMNS), name
        assert len(cols) == len(set(cols)), name


def test_leave_one_out_and_add_one_shapes():
    n_full = len(ALL_FEATURE_COLUMNS)
    n_v1 = len(V1_COLUMNS)
    assert len(CONFIGS["full_no_cross_sectional"]) == n_full - len(GROUPS["cross_sectional"])
    assert len(CONFIGS["full_no_skew_kurt"]) == n_full - len(GROUPS["skew_kurt"])
    assert len(CONFIGS["full_no_garman_klass"]) == n_full - len(GROUPS["garman_klass"])
    assert len(CONFIGS["v1_plus_cross_sectional"]) == n_v1 + len(GROUPS["cross_sectional"])
    assert len(CONFIGS["v1_plus_skew_kurt"]) == n_v1 + len(GROUPS["skew_kurt"])
    assert len(CONFIGS["v1_plus_garman_klass"]) == n_v1 + len(GROUPS["garman_klass"])
    # cross sectional columns only enter via their group
    assert not (set(CROSS_SECTIONAL_COLUMNS) & set(CONFIGS["v1"]))
    assert set(CROSS_SECTIONAL_COLUMNS) <= set(CONFIGS["v1_plus_cross_sectional"])
