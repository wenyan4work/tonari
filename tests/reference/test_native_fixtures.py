from scripts.freeze_native_fixtures import OUTPUT, render


def test_native_supplement_matches_reference_generator() -> None:
    assert OUTPUT.read_text(encoding="utf-8") == render()
