"""Face selection invert/keep-one logic."""

import pytest

from crowdveil.select import Entity, SelectionError, Tracklet, resolve_selection


def _entities():
    return [
        Entity(
            identity_id="id_0001",
            detection_count=10,
            avg_confidence=0.9,
            total_duration_sec=5.0,
            tracklets=["t1", "t2"],
        ),
        Entity(
            identity_id="id_0002",
            detection_count=8,
            avg_confidence=0.6,
            total_duration_sec=3.0,
            tracklets=["t3"],
            low_confidence=True,
        ),
        Entity(
            identity_id="id_0003",
            detection_count=4,
            avg_confidence=0.4,
            total_duration_sec=1.5,
            tracklets=["t4"],
            flagged=True,
        ),
    ]


def _tracklets():
    return [
        Tracklet(tracklet_id="t1", identity_id="id_0001", detection_count=5, avg_confidence=0.9),
        Tracklet(tracklet_id="t2", identity_id="id_0001", detection_count=5, avg_confidence=0.88),
        Tracklet(tracklet_id="t3", identity_id="id_0002", detection_count=8, avg_confidence=0.6),
        Tracklet(tracklet_id="t4", identity_id="id_0003", detection_count=4, avg_confidence=0.4),
        Tracklet(tracklet_id="t5", identity_id=None, detection_count=2, avg_confidence=0.3),  # unmatched
    ]


def test_selected_mode_baseline():
    sel = resolve_selection(_entities(), _tracklets(), mode="selected", blur_ids=["id_0001"])
    assert sel.blur_identity_ids == ["id_0001"]
    assert sel.blur_tracklet_ids == ["t1", "t2"]
    assert sel.kept_identity_ids == []


def test_selected_mode_strict_adds_low_conf():
    sel = resolve_selection(_entities(), _tracklets(), mode="selected", blur_ids=["id_0001"], strict=True)
    assert "id_0001" in sel.blur_identity_ids
    assert "id_0002" in sel.blur_identity_ids
    assert "id_0003" in sel.blur_identity_ids  # flagged
    assert "t3" in sel.blur_tracklet_ids
    assert "t4" in sel.blur_tracklet_ids
    assert "t5" in sel.blur_tracklet_ids  # unmatched (strict)


def test_selected_mode_strict_false_keeps_unmatched_clean():
    sel = resolve_selection(_entities(), _tracklets(), mode="selected", blur_ids=["id_0001"], strict=False)
    assert "t5" not in sel.blur_tracklet_ids
    assert sel.blur_identity_ids == ["id_0001"]


def test_selected_mode_unknown_id_rejected():
    with pytest.raises(SelectionError):
        resolve_selection(_entities(), _tracklets(), mode="selected", blur_ids=["id_9999"])


def test_selected_mode_rejects_wrong_mode():
    with pytest.raises(SelectionError):
        resolve_selection(_entities(), _tracklets(), mode="something", blur_ids=["id_0001"])


def test_keep_one_full_invert():
    sel = resolve_selection(_entities(), _tracklets(), mode="keep_one", keep_one_id="id_0002")
    assert sel.kept_identity_ids == ["id_0002"]
    assert set(sel.blur_identity_ids) == {"id_0001", "id_0003"}
    assert "t1" in sel.blur_tracklet_ids
    assert "t3" not in sel.blur_tracklet_ids  # the kept identity's tracklets
    assert "t5" in sel.blur_tracklet_ids  # unmatched blurred by default


def test_keep_one_strict_variant():
    sel = resolve_selection(_entities(), _tracklets(), mode="keep_one", keep_one_id="id_0001", strict=True)
    assert set(sel.blur_identity_ids) == {"id_0002", "id_0003"}
    assert sel.kept_identity_ids == ["id_0001"]
    # in keep-one mode the kept subject is never blurred even if flagged
    assert "t2" not in sel.blur_tracklet_ids


def test_keep_one_unknown_id_rejected():
    with pytest.raises(SelectionError):
        resolve_selection(_entities(), _tracklets(), mode="keep_one", keep_one_id="id_9999")


def test_uncertain_tracklets_blurred_by_default_in_keep_one_mode():
    """Unmatched faces must always be blurred in keep-one mode (no strict required)."""
    entities = [Entity(identity_id="id_0001", tracklets=["t1"], avg_confidence=0.9)]
    tracklets = [
        Tracklet(tracklet_id="t1", identity_id="id_0001", detection_count=2, avg_confidence=0.9),
        Tracklet(tracklet_id="t2", identity_id="id_0001", detection_count=2, avg_confidence=0.2),  # uncertain
    ]
    sel = resolve_selection(entities, tracklets, mode="keep_one", keep_one_id="id_0001", strict=False)
    # kept identity stays clean but its own low-confidence tracklet must blur
    assert "t1" not in sel.blur_tracklet_ids
    assert "t2" in sel.blur_tracklet_ids
