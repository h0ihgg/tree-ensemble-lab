import unittest
import pandas as pd
from src.common import split
from src.models import tree,bag
from src.metrics import gain,auc

class Checks(unittest.TestCase):
    def setUp(self):
        self.x=pd.DataFrame({'a':[0,1]*50})
        self.y=self.x.a.copy()

    def test_isolation(self):
        a,b,_,_=split(self.x,self.y)
        self.assertFalse(set(a.index)&set(b.index))

    def test_stratification(self):
        _,_,a,b=split(self.x,self.y)
        self.assertEqual((len(a),len(b),b.sum()),(80,20,10))

    def test_gain(self):
        self.assertAlmostEqual(gain(tree(3,'entropy').fit(self.x,self.y)),1.)

    def test_auc(self):
        self.assertEqual(auc(tree(3,'gini').fit(self.x,self.y),self.x,self.y),1.)

    def test_scale_inside_bag(self):
        self.assertIn('standardscaler',bag(30,1.)[-1].estimator.named_steps)

