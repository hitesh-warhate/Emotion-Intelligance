from datetime import UTC, datetime, timedelta

import jwt
import pytest

from app.core.config import get_settings
from app.core.security import (
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)


def test_password_hash_and_verify() -> None:
    hashed = hash_password("Strong-Pass-42")
    assert hashed.startswith("$argon2id$")
    assert verify_password("Strong-Pass-42", hashed) is True
    assert verify_password("wrong-password", hashed) is False
    assert verify_password("Strong-Pass-42", "not-a-valid-hash") is False


def test_access_token_roundtrip() -> None:
    token, expires_in = create_access_token("user-123", "analyst")
    assert expires_in > 0
    payload = decode_access_token(token)
    assert payload["sub"] == "user-123"
    assert payload["role"] == "analyst"


def test_access_token_rejects_tampered_and_expired() -> None:
    token, _ = create_access_token("user-123", "agent")
    header, payload, signature = token.split(".")
    # Flip the first character of the signature (the last base64url char has unused padding bits).
    bad_sig = ("A" if signature[0] != "A" else "B") + signature[1:]
    tampered = f"{header}.{payload}.{bad_sig}"
    with pytest.raises(jwt.PyJWTError):
        decode_access_token(tampered)

    settings = get_settings()
    expired = jwt.encode(
        {
            "sub": "user-123",
            "role": "agent",
            "iat": datetime.now(UTC) - timedelta(hours=2),
            "exp": datetime.now(UTC) - timedelta(hours=1),
        },
        settings.jwt_secret,
        algorithm=settings.jwt_algorithm,
    )
    with pytest.raises(jwt.ExpiredSignatureError):
        decode_access_token(expired)


def test_require_role_rejects_unknown_role() -> None:
    from app.api.deps import require_role

    with pytest.raises(ValueError, match="Unknown role"):
        require_role("superadmin")
