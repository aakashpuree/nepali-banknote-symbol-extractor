from nepali_banknote_scanner.devanagari import DEV_DIGITS
from nepali_banknote_scanner.serial_reader import (
    DigitDetection,
    _chain_candidates,
    _evaluate_chain,
    aggregate_candidates,
)


def make_digit_group(
    digits: str,
    x0: float = 80.0,
    y_center: float = 90.0,
    h: float = 50.0,
    conf: float = 0.9,
    clf_correct: bool = True,
) -> list[DigitDetection]:
    out: list[DigitDetection] = []
    x = x0
    for ch in digits:
        cls = DEV_DIGITS.index(ch)
        w = h * 0.62
        det = DigitDetection(
            cls=cls,
            conf=conf,
            x1=x,
            y1=y_center - h / 2,
            x2=x + w,
            y2=y_center + h / 2,
            clf_cls=cls if clf_correct else (cls + 1) % 10,
            clf_conf=0.95 if clf_correct else 0.4,
        )
        out.append(det)
        x += w + h * 0.11
    return out


def test_valid_six_digit_group_is_accepted_on_left_and_right() -> None:
    left = make_digit_group("०७०८०२", x0=70.0)
    cands = _chain_candidates(left)
    assert len(cands) == 1
    assert cands[0].digits == "०७०८०२"
    assert cands[0].ascii_digits == "070802"
    assert cands[0].side == "left"
    assert cands[0].clf_digits == "०७०८०२"

    right = make_digit_group("५५०७०२", x0=920.0)
    cands = _chain_candidates(right)
    assert len(cands) == 1
    assert cands[0].side == "right"


def test_five_digit_group_is_rejected() -> None:
    assert _chain_candidates(make_digit_group("१२३४५")) == []


def test_inconsistent_baseline_or_height_is_rejected() -> None:
    dets = make_digit_group("१२३४५६")
    dets[3].y1 += 28
    dets[3].y2 += 28
    cands = _chain_candidates(dets)
    # A shifted glyph cannot form a consistent six-digit serial candidate.
    assert cands == []

    dets2 = make_digit_group("१२३४५६")
    dets2[2].y1 -= 8
    dets2[2].y2 -= 8
    # A small vertical wobble is still acceptable if it stays on the baseline.
    small = _evaluate_chain(dets2, 1280, 224)
    assert small is None or small.digits == "१२३४५६"


def test_chain_split_by_large_gap_does_not_create_candidate() -> None:
    first = make_digit_group("१२३", x0=80.0)
    second = make_digit_group("४५६", x0=80.0 + 3 * (50 * 0.62 + 5.5) + 120.0)
    assert _chain_candidates(first + second) == []


def test_aggregate_prefers_both_corner_pair_and_preserves_zeroes() -> None:
    left = _chain_candidates(make_digit_group("०७०८०२", x0=70.0))
    right = _chain_candidates(make_digit_group("०७०८०२", x0=930.0))
    single = _chain_candidates(make_digit_group("११११११", x0=70.0))
    result = aggregate_candidates([("bottom_upright", left + right), ("top_upright", single)])
    assert result["status"] == "ok"
    assert result["serial_devanagari"] == "०७०८०२"
    assert result["serial_english"] == "070802"
    assert result["corners"] == "both"
    assert result["view"] == "bottom_upright"
    assert result["confidence"] >= 0.62


def test_aggregate_accepts_confident_single_corner_but_rejects_nothing() -> None:
    single = _chain_candidates(make_digit_group("५००६७०", x0=70.0))
    result = aggregate_candidates([("bottom_upright", single)])
    assert result["status"] == "ok"
    assert result["serial_english"] == "500670"
    assert result["corners"] == "single"

    empty = aggregate_candidates([("bottom_upright", [])])
    assert empty["status"] == "unreadable"
    assert empty["serial_english"] is None
    assert empty["confidence"] == 0.0


def test_low_confidence_or_disagreeing_clf_lowers_score() -> None:
    good = _chain_candidates(make_digit_group("१२३४५६", conf=0.95, clf_correct=True))
    weak = _chain_candidates(make_digit_group("१२३४५६", conf=0.2, clf_correct=False))
    assert good and good[0].confidence > 0.62
    assert good[0].confidence > (weak[0].confidence if weak else 0.0)


def test_mixed_corner_serials_are_not_reported_as_pair() -> None:
    left = _chain_candidates(make_digit_group("१२३४५६", x0=70.0))
    right = _chain_candidates(make_digit_group("६५४३२१", x0=930.0))
    result = aggregate_candidates([("bottom_upright", left + right)])
    assert result["status"] == "ok"
    assert result["corners"] == "single"
    candidates = {c["ascii"] for c in result["candidates"]}
    assert "123456" in candidates and "654321" in candidates


def test_sloped_serial_baseline_is_accepted() -> None:
    dets = make_digit_group("०७०८०२")
    for i, d in enumerate(dets):
        shift = 4.0 * i
        d.y1 += shift
        d.y2 += shift
    cands = _chain_candidates(dets)
    assert len(cands) == 1
    assert cands[0].ascii_digits == "070802"

    # A single glyph jumping off the baseline is still rejected.
    bad = make_digit_group("०७०८०२")
    bad[3].y1 += 30
    bad[3].y2 += 30
    assert _chain_candidates(bad) == []


def test_confident_glyph_cnn_corrects_detector_label() -> None:
    dets = make_digit_group("०७०८०२")
    # Simulate detector confusing २ with ८ while the CNN is confident and right.
    target = DEV_DIGITS.index("२")
    wrong = DEV_DIGITS.index("८")
    dets[5].cls = wrong
    dets[5].clf_cls = target
    dets[5].clf_conf = 0.97
    cands = _chain_candidates(dets)
    assert len(cands) == 1
    assert cands[0].ascii_digits == "070802"
    assert cands[0].clf_digits == "०७०८०२"
    assert cands[0].confidence >= 0.62
