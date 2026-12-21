from pathlib import Path

import pytest
from sqlalchemy import select

from app import cli
from app.db.models import User
from app.db.session import SessionLocal


def test_generate_password_complexity() -> None:
    pw = cli.generate_password(20)
    assert len(pw) == 20
    assert any(c.isdigit() for c in pw)
    assert any(c.isupper() for c in pw)


def test_create_user_normalizes_email_and_creates_parent_dir(tmp_path: Path, monkeypatch) -> None:
    creds = tmp_path / "nested" / ".dev-credentials"
    monkeypatch.setattr(cli, "CREDENTIALS_FILE", creds)
    cli.create_user("  CLIUser@Test.IO  ", "analyst", "CLI User", "SecretPass1", "CLI Org")

    assert creds.is_file()
    lines = [line for line in creds.read_text(encoding="utf-8").splitlines() if line]
    assert lines[-1] == "cliuser@test.io analyst SecretPass1"

    with SessionLocal() as db:
        user = db.scalar(select(User).where(User.email == "cliuser@test.io"))
    assert user is not None
    assert user.role == "analyst"


def test_create_user_rejects_invalid_email() -> None:
    with pytest.raises(ValueError):
        cli.create_user("   ", "agent", None, "SecretPass1", "CLI Org")
