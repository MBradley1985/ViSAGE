from visage.io.par_reader import parse_par


def test_parse_par_basic(mini_par_path):
    cfg = parse_par(mini_par_path)
    assert cfg.hubble_h == pytest.approx(0.73)
    assert cfg.box_size == pytest.approx(62.5)
    assert cfg.omega == pytest.approx(0.25)
    assert cfg.first_file == 0
    assert cfg.last_file == 0
    assert cfg.tree_name == "trees_063"


def test_parse_par_paths_are_absolute(mini_par_path):
    cfg = parse_par(mini_par_path)
    assert cfg.output_dir.is_absolute()
    assert cfg.snap_list_path.is_absolute()
    assert cfg.simulation_dir.is_absolute()


import pytest


def test_parameter_names_in_any_case(tmp_path):
    """SAGE26 reads LastSnapshotNr and LastSnapShotNr alike (strncasecmp):
    so must ViSAGE, or a par in the new spelling reads as 63 snapshots."""
    (tmp_path / "input").mkdir()
    par = tmp_path / "input" / "run.par"
    par.write_text("LastSnapshotNr   49\nhubble_h  0.6774\nSaveFullSFH 1\n")
    cfg = parse_par(par)
    assert cfg.last_snapshot_nr == 49
    assert cfg.hubble_h == pytest.approx(0.6774)
    assert cfg.extra == {"SaveFullSFH": "1"}
