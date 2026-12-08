import unittest
import numpy as np
from studio_context_plan import plan_context_keys,review_cues
class TestContextPlan(unittest.TestCase):
    def setUp(self):
        self.t=np.random.default_rng(7).integers(0,256,(20,80),dtype=np.uint8)
        self.f=np.zeros((360,640),np.uint8);self.f[40:60,80:160]=self.t
        self.spec=dict(reference=1,anchor=[80,40,80,20],geometry=[0,0,450,280],protect_intro=2,windows=[[3,6]])
    def test_valid(self):
        keys,n=plan_context_keys(lambda t:self.f,self.spec,10,[(0,10)])
        self.assertEqual(n,1);self.assertEqual(len(keys),4);self.assertGreater(keys[1][1],1);self.assertEqual(keys[-1][1],1)
    def test_intro(self):
        self.spec['protect_intro']=4;self.assertEqual(plan_context_keys(lambda t:self.f,self.spec,10,[(0,10)]),([],0))
    def test_cut(self):self.assertEqual(plan_context_keys(lambda t:self.f,self.spec,10,[(0,4),(5,10)]),([],0))
    def test_missing(self):self.assertEqual(plan_context_keys(lambda t:None if 4<t<5 else self.f,self.spec,10,[(0,10)]),([],0))
    def test_cues(self):
        cues=[dict(start=0,end=2,text='hello world'),dict(start=3,end=4,text='test')]
        words=[dict(start=0,end=1,text='hello',probability=.9),dict(start=1,end=2,text='world',probability=.8),dict(start=3,end=4,text='test',probability=.4)]
        self.assertEqual(review_cues(cues,words),(cues[:1],1));words[0].pop('probability');self.assertEqual(review_cues(cues,words),([],2))
    def test_text_mismatch(self):self.assertEqual(review_cues([dict(start=0,end=1,text='invented')],[dict(start=0,end=1,text='real',probability=.99)]),([],1))
if __name__=='__main__':unittest.main()
