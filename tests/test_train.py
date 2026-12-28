import numpy as np
import pytest
from src.train import select_threshold

def test_threshold():
    assert select_threshold([0,0,1,1],[.1,.2,.8,.9],1)==pytest.approx(.8)

def test_threshold_recall():
    y=np.array([0,1,0,1]); p=np.array([.9,.8,.7,.6])
    cutoff=select_threshold(y,p,1)
    assert (p[y==1]>=cutoff).all()
