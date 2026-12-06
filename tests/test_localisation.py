import pytest
from localisation import match_boxes


def test_duplicate_detection_is_false_positive():
    result=match_boxes([(0,0,10,10),(0,0,10,10)],[(0,0,10,10)])
    assert result=={"tp":1,"fp":1,"fn":0,"matched_ious":[1.]}


def test_missed_and_nonoverlapping_detections():
    assert match_boxes([(20,20,10,10)],[(0,0,10,10)])["fn"]==1
    assert match_boxes([(20,20,10,10)],[])["fp"]==1
    assert match_boxes([],[(0,0,10,10)])["fn"]==1


def test_invalid_iou():
    with pytest.raises(ValueError):
        match_boxes([],[],0)
