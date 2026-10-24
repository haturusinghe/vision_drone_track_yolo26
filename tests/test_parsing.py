import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "data"))
from parse_labels import COLS, load_labels


def test_loads_named_columns(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("1,1,10.5,20.0,8,6,1,1,1\n1,2,30,40,9,7,1,1,1\n2,1,11,21,8,6,1,1,1\n")
    df = load_labels(p)
    assert list(df.columns) == COLS
    assert len(df) == 3 and df.frame.min() == 1


def test_wrong_column_count_raises(tmp_path):
    p = tmp_path / "b.txt"
    p.write_text("1,1,10,20,8,6\n")
    with pytest.raises(ValueError):
        load_labels(p)


def test_zero_based_frames_raise(tmp_path):
    p = tmp_path / "c.txt"
    p.write_text("0,1,10,20,8,6,1,1,1\n")
    with pytest.raises(ValueError):
        load_labels(p)