import pytest
from pydantic import ValidationError


def test_relative_paths_resolve_from_repo_root() -> None:
    from app.core.config import REPO_ROOT, Settings

    s = Settings(model_bundle_dir="./ml/artifacts/bundles", upload_dir="backend/uploads")
    assert s.model_bundle_dir == (REPO_ROOT / "ml" / "artifacts" / "bundles").resolve()
    assert s.upload_dir == (REPO_ROOT / "backend" / "uploads").resolve()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"access_token_minutes": 0},
        {"max_upload_mb": 0},
        {"max_upload_minutes": -1},
        {"llm_timeout_s": 0.0},
    ],
)
def test_settings_reject_non_positive_limits(kwargs: dict[str, int | float]) -> None:
    from app.core.config import Settings

    with pytest.raises(ValidationError):
        Settings(**kwargs)
