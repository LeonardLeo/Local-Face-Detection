import numpy as np
from benchmark import sample_split, evaluate


def test_split_balanced_and_disjoint():
    a,b=sample_split(np.zeros((200,25,25)))
    assert len(a)==len(b)==100
    assert sum(a<100)==sum(b<100)==50
    assert not set(a)&set(b)


def test_metric_counts():
    class AlwaysFace:
        def detect(self,image):
            return [(0,0,20,20)]
    result=evaluate(np.zeros((200,25,25)),[0,100],AlwaysFace())
    assert result["tp"]==1 and result["fp"]==1
    assert result["recall"]==1 and result["specificity"]==0
