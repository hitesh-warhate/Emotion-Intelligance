import pytest

from app.api.v1.routes.stream import _is_stop_command


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ('{"type":"stop"}', True),
        ('{"type":"start"}', False),
        ('{"type":"start","note":"stop"}', False),
        ('not json containing "stop"', False),
    ],
)
def test_stop_command_requires_a_stop_type_field(message: str, expected: bool) -> None:
    assert _is_stop_command(message) is expected
