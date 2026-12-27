"""Face-selection logic.

Two mutually clear modes:

- **Blur selected** ("selected"): blur exactly the checked identity clusters,
  plus low-confidence/unmatched faces when strict mode is on.
- **Keep one** ("keep_one" / invert): blur EVERYTHING except the selected
  keep-one identity. Unmatched / low-confidence tracklets are always blurred
  so the kept subject cannot leak through an ambiguous detection.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Entity:
    """A clustered identity (person) spanning shots."""

    identity_id: str
    tracklets: list[str] = field(default_factory=list)
    detection_count: int = 0
    avg_confidence: float = 0.0
    total_duration_sec: float = 0.0
    timestamps: list[tuple[float, float]] = field(default_factory=list)
    thumbs: list[str] = field(default_factory=list)
    low_confidence: bool = False
    flagged: bool = False

    @property
    def is_uncertain(self) -> bool:
        return self.low_confidence or self.flagged


@dataclass
class Tracklet:
    """A short-term detection tracklet within a single shot."""

    tracklet_id: str
    identity_id: str | None  # None => unmatched / not clustered
    detection_count: int = 0
    avg_confidence: float = 0.0
    frame_range: tuple[int, int] = (0, 0)
    bbox: tuple = (0, 0, 0, 0)  # mean bbox (x,y,w,h)


@dataclass
class BlurSelection:
    mode: str  # "selected" | "keep_one"
    kept_identity_id: str | None
    blur_identity_ids: list[str]
    kept_identity_ids: list[str]
    strict: bool
    blur_tracklet_ids: list[str]
    blur_identity_count: int
    blur_unmatched: list[str]  # unmatched tracklet ids (always blurred)
    faces_blurred: int  # tracklet count blurred

    @property
    def kept_only_one(self) -> bool:
        return self.kept_identity_id is not None


class SelectionError(ValueError):
    """Raised when a selection references unknown identities."""


def _uncertain_tracklet_ids(tracklets: list[Tracklet], low_confidence_threshold: float) -> list[str]:
    ids: list[str] = []
    for t in tracklets:
        if t.identity_id is None:
            ids.append(t.tracklet_id)
            continue
        if t.avg_confidence < low_confidence_threshold:
            ids.append(t.tracklet_id)
    return ids


def _blur_identity_set(identities: list[str]) -> set[str]:
    return set(identities)


def resolve_selection(
    entities: list[Entity],
    tracklets: list[Tracklet],
    *,
    mode: str,
    blur_ids: list[str] | None = None,
    keep_one_id: str | None = None,
    strict: bool = False,
    low_confidence_threshold: float = 0.45,
) -> BlurSelection:
    if mode not in ("selected", "keep_one"):
        raise SelectionError(f"unknown selection mode: {mode!r}")

    entity_ids = {e.identity_id for e in entities}
    if not entity_ids and not tracklets:
        raise SelectionError("nothing to select: no faces detected")

    strict_flag = bool(strict)
    blur_ids = list(blur_ids or [])

    if mode == "selected":
        unknown = [i for i in blur_ids if i not in entity_ids]
        if unknown:
            raise SelectionError(f"unknown identity ids: {unknown}")
        blur_set = set(blur_ids)
        kept_set: set[str] = set()
        kept_id = None
        if strict_flag:
            # Strict also blurs low-confidence / flagged clusters the user didn't pick
            for e in entities:
                if e.is_uncertain:
                    blur_set.add(e.identity_id)
    else:  # keep_one
        if keep_one_id is None:
            raise SelectionError("keep_one mode requires keep_one_id")
        if keep_one_id not in entity_ids:
            raise SelectionError(f"unknown keep_one identity: {keep_one_id}")
        kept_id = keep_one_id
        kept_set = {keep_one_id}
        blur_set = entity_ids - kept_set
        # keep-one: uncertain faces always auto-blurred (default, not gated by strict)
        for e in entities:
            if e.is_uncertain:
                blur_set.add(e.identity_id)
        blur_set -= kept_set  # kept subject must never be blurred

    # Resolve to tracklet ids
    blur_tracklet_ids: set[str] = set()
    for t in tracklets:
        if t.identity_id in blur_set:
            blur_tracklet_ids.add(t.tracklet_id)
    # Unmatched + uncertain tracklets: strict => blur; keep_one => always
    unmatched_ids = _uncertain_tracklet_ids(tracklets, low_confidence_threshold)
    blur_unmatched: list[str] = []
    if mode == "keep_one" or strict_flag:
        for tid in unmatched_ids:
            if tid not in blur_tracklet_ids and tracklets_by_id(tracklets).get(tid) is not None:
                blur_tracklet_ids.add(tid)
                blur_unmatched.append(tid)

    kept_identity_ids = sorted(kept_set)
    return BlurSelection(
        mode=mode,
        kept_identity_id=kept_id,
        blur_identity_ids=sorted(blur_set),
        kept_identity_ids=kept_identity_ids,
        strict=strict_flag,
        blur_tracklet_ids=sorted(blur_tracklet_ids),
        blur_identity_count=len(blur_set),
        blur_unmatched=sorted(blur_unmatched),
        faces_blurred=len(blur_tracklet_ids),
    )


def tracklets_by_id(tracklets: list[Tracklet]) -> dict[str, Tracklet]:
    return {t.tracklet_id: t for t in tracklets}


def entity_by_id(entities: list[Entity], identity_id: str) -> Entity | None:
    for e in entities:
        if e.identity_id == identity_id:
            return e
    return None
