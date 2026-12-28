from app.inference.engine import InferenceEngine


def test_explain_requires_multiple_reliable_modalities_for_agreement() -> None:
    modalities = {
        "audio": {"available": True, "reliability": 0.85, "weight": 0.7, "emotion": "happy"},
        "text": {"available": True, "reliability": 0.2, "weight": 0.3, "emotion": "angry"},
        "visual": {"available": False, "reliability": 0.0, "weight": 0.0, "emotion": None},
    }
    notes = InferenceEngine._explain(modalities, {}, conflict=False, abstained=False)
    assert not any("agree" in note for note in notes)

    modalities["text"]["reliability"] = 0.7
    modalities["text"]["emotion"] = "happy"
    notes = InferenceEngine._explain(modalities, {}, conflict=False, abstained=False)
    assert "Reliable cues agree on happy" in notes
