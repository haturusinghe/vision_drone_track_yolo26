import sys
from pathlib import Path

import pandas as pd
import pytest
from parse_labels import COLS, clip_boxes, load_labels, sampled_frames
from to_yolo import xywh_to_yolo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "data"))



def test_corner_to_center():
    cx, cy, w, h = xywh_to_yolo(10, 20, 8, 6)
    assert (cx, cy, w, h) == (14 / 640, 23 / 512, 8 / 640, 6 / 512)


def test_clip_keeps_boxes_inside_image():
    df = pd.DataFrame({"frame": [1, 1, 1], "id": [1, 2, 3],
                       "x": [636.0, -3.0, 700.0], "y": [510.0, 5.0, 10.0],
                       "w": [10.0, 8.0, 5.0], "h": [6.0, 6.0, 5.0]})
    out = clip_boxes(df)
    assert len(out) == 2                                   # box fully outside is dropped
    assert ((out.x >= 0) & (out.x + out.w <= 640) & (out.y + out.h <= 512)).all()


def test_sampled_frames_are_one_based():
    assert sampled_frames(25, 10) == [1, 11, 21]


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