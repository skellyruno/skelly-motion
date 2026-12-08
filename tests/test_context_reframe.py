import unittest,numpy as np
from studio_context_reframe import locate,stable_crop
class TestContext(unittest.TestCase):
 def setUp(self):
  self.t=np.random.default_rng(7).integers(0,256,(34,226),dtype=np.uint8)
 def frame(self,x=200,y=90):
  f=np.zeros((720,1280),np.uint8);f[y:y+34,x:x+226]=self.t;return f
 def test_stable(self):self.assertIsNotNone(stable_crop([self.frame()]*3,self.t,(-10,0,900,600)))
 def test_moving(self):self.assertIsNone(stable_crop([self.frame(),self.frame(220),self.frame()],self.t,(-10,0,900,600)))
 def test_missing(self):self.assertIsNone(stable_crop([self.frame(),np.zeros((720,1280),np.uint8),self.frame()],self.t,(-10,0,900,600)))
 def test_duplicate(self):
  f=self.frame();f[200:234,500:726]=self.t;self.assertIsNone(locate(f,self.t))
 def test_clipped(self):self.assertIsNone(stable_crop([self.frame(400)]*3,self.t,(-10,0,900,600)))
 def test_constant(self):self.assertIsNone(locate(self.frame(),np.zeros_like(self.t)))
if __name__=='__main__':unittest.main()
