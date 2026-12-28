from app.services import analysis


def test_set_and_finalize_ignore_deleted_session(client) -> None:
    analysis._set("does-not-exist", status="processing", progress=10)
    analysis.finalize("does-not-exist")
    assert analysis.running_jobs() == 0
