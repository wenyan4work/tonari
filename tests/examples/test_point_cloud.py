from __future__ import annotations

from examples.point_cloud import main, run_examples


def test_point_cloud_example_runs(capsys) -> None:
    counts = run_examples()
    assert counts["nonperiodic_edges"] > 0
    assert counts["wire_edges"] > 0
    assert counts["skew_triclinic_edges"] == 2
    assert main() == 0
    out = capsys.readouterr().out
    assert "skew_triclinic_edges: 2" in out
