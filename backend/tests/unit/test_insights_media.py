import numpy as np

from app.pipeline.media import SR, fixed_windows, speech_segments, words_in
from app.services.insights import build_summary, compute_alerts

MODS = {
    m: {
        "available": True,
        "reliability": 0.8,
        "weight": 1 / 3,
        "emotion": "angry",
        "confidence": 0.9,
    }
    for m in ("audio", "text", "visual")
}


def seg(i: int, emotion: str, valence: float | None = 0.0, abstained: bool = False) -> dict:
    return {
        "start_ms": i * 3000,
        "end_ms": (i + 1) * 3000,
        "emotion": emotion,
        "valence": valence,
        "abstained": abstained,
        "modalities": MODS,
    }


def test_sustained_anger_alert_fires_after_20_seconds() -> None:
    assert compute_alerts([seg(i, "angry", -0.6) for i in range(6)]) == []  # 18 s
    alerts = compute_alerts([seg(i, "angry", -0.6) for i in range(7)])  # 21 s
    assert [a["rule"] for a in alerts] == ["sustained_anger"]
    assert alerts[0]["severity"] == "critical"


def test_negative_valence_and_reliability_alerts() -> None:
    segs = [seg(i, "sad", -0.7) for i in range(10)]
    segs += [seg(10 + i, "uncertain", 0, True) for i in range(3)]
    assert {a["rule"] for a in compute_alerts(segs)} == {"negative_valence", "low_reliability"}


def test_summary() -> None:
    s = build_summary([seg(0, "happy", 0.8), seg(1, "happy", 0.7), seg(2, "neutral", 0.0)], [])
    assert s["dominant"] == "happy"
    assert abs(sum(s["distribution"].values()) - 1.0) < 1e-6
    assert build_summary([], [])["points"] == []


def test_summary_handles_missing_valence_in_trend() -> None:
    segs = [
        seg(0, "sad", None),
        seg(1, "sad", -0.5),
        seg(2, "happy", 0.6),
        seg(3, "happy", 0.8),
    ]
    s = build_summary(segs, [])
    assert s["trend"] == "improving"


def test_speech_segments_split_on_silence() -> None:
    t = np.arange(int(1.5 * SR)) / SR
    tone = 0.3 * np.sin(2 * np.pi * 200 * t)
    gap = np.zeros(SR)
    audio = np.concatenate([gap, tone, gap, tone, gap]).astype(np.float32)
    windows = speech_segments(audio)
    assert len(windows) == 2
    assert 0.8 < windows[0].start_s < 1.2 and 3.3 < windows[1].start_s < 3.7


def test_long_speech_is_chunked_and_words_assigned() -> None:
    audio = (0.3 * np.sin(2 * np.pi * 200 * np.arange(14 * SR) / SR)).astype(np.float32)
    windows = speech_segments(audio)
    assert len(windows) == 3 and all(w.end_s - w.start_s <= 6.0 + 1e-6 for w in windows)
    words = [{"start": 0.1, "end": 0.4, "word": "hi"}, {"start": 5.0, "end": 5.4, "word": "x"}]
    assert [x["word"] for x in words_in(words, windows[0])] == ["hi"]
    assert fixed_windows(10.0)[-1].end_s == 10.0


def test_fixed_windows_cover_partial_tail_without_empty_window() -> None:
    windows = fixed_windows(10.0)
    assert [(w.start_s, w.end_s) for w in windows] == [
        (0.0, 3.0),
        (3.0, 6.0),
        (6.0, 9.0),
        (9.0, 10.0),
    ]
    assert fixed_windows(0.0) == []


def test_summary_handles_missing_modalities_and_negative_durations() -> None:
    segs = [
        {
            "start_ms": 5000,
            "end_ms": 2000,
            "emotion": "sad",
            "valence": -0.5,
            "abstained": False,
            "modalities": {"audio": {"available": True, "reliability": 0.6}},
        },
        {
            "start_ms": 6000,
            "end_ms": 9000,
            "emotion": "happy",
            "valence": 0.7,
            "abstained": False,
            "modalities": {"audio": {"available": True, "reliability": None}},
        },
    ]
    s = build_summary(segs, [])
    assert s["dominant"] == "happy"
    assert s["mean_reliability"] == {"audio": 0.6, "text": 0.0, "visual": 0.0}


def test_speech_segments_validates_window_bounds() -> None:
    import pytest

    audio = np.zeros(SR, dtype=np.float32)
    with pytest.raises(ValueError, match="min_s"):
        speech_segments(audio, min_s=-0.5)
    with pytest.raises(ValueError, match="max_s"):
        speech_segments(audio, max_s=0.0)


def test_video_info_releases_capture_on_error_and_rejects_nan_fps(monkeypatch) -> None:
    from pathlib import Path

    from app.pipeline import media

    class FakeCap:
        def __init__(self, fps: float, fail: bool = False) -> None:
            self.fps = fps
            self.fail = fail
            self.released = False

        def get(self, prop: int) -> float:
            return 100.0 if prop == media.cv2.CAP_PROP_FRAME_COUNT else self.fps

        def read(self):
            if self.fail:
                raise RuntimeError("decode boom")
            return True, np.zeros((1, 1, 3), dtype=np.uint8)

        def release(self) -> None:
            self.released = True

    cap = FakeCap(float("nan"))
    monkeypatch.setattr(media.cv2, "VideoCapture", lambda _: cap)
    assert media.video_info(Path("fake.mp4")) == (False, 0.0)
    assert cap.released is True

    broken = FakeCap(30.0, fail=True)
    monkeypatch.setattr(media.cv2, "VideoCapture", lambda _: broken)
    try:
        media.video_info(Path("fake.mp4"))
    except RuntimeError:
        pass
    assert broken.released is True
