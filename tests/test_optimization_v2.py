import unittest
import numpy as np
from d2d_opt.portfolio import ConditionalObjective,protected_candidates,top_candidates,conventional
from d2d_opt.empirical_risk import coordinate
from d2d_opt.attribution import rate
from d2d_beamforming.metrics import TX_POWER,score_physical

class TestJointHistory(unittest.TestCase):
    def setUp(self):
        g=np.random.default_rng(105)
        self.x=g.normal(size=(2,8,8,8,4))+1j*g.normal(size=(2,8,8,8,4))
        self.mu=self.x[:,-1]
        self.cov=np.zeros((2,8,8,4,4),np.complex128)
        self.weights=g.uniform(.4,1.8,size=(2,8))
    def test_conditional_score_matches_row_channel(self):
        o=ConditionalObjective(self.mu,self.cov,self.weights,1)
        c=protected_candidates(self.mu,self.cov,self.weights)
        self.assertEqual(c.shape,(2,420,8,4))
        use=top_candidates(o,c,4)
        v=conventional(self.mu)
        w=np.concatenate([v,use],axis=1)
        steps=list(o.trajectories(w,[0,2,6],all_starts=True))
        for _,v,score in steps:
            for j in range(v.shape[1]):
                physical=score_physical(self.mu,v[:,j],self.weights,TX_POWER)[1]
                np.testing.assert_allclose(physical,score[:,j],atol=1e-10)
        self.assertGreaterEqual((steps[-1][2]-steps[0][2]).min(),-1e-12)
    def test_canonical_residual_coordinates(self):
        p,g,t,s=coordinate(self.x)
        phase=np.exp(1j*np.random.default_rng(32).normal(size=(2,1,8,8,1)))
        p2,g2,t2,s2=coordinate(self.x*phase)
        np.testing.assert_array_equal(g,g2)
        np.testing.assert_allclose(p2,p*phase[:,0],atol=1e-9)
        np.testing.assert_allclose(t2,t*phase[:,0],atol=1e-9)
        np.testing.assert_allclose(s,s2)
    def test_rate_accounting(self):
        w=self.weights
        s=w**2; i=w+1
        a,c,d,b=rate(s,i,w),rate(s*.8,i,w),rate(s,i*.7,w),rate(s*.8,i*.7,w)
        self.assertTrue(np.all((c-a+b-d)/2<0))
        self.assertTrue(np.all((d-a+b-c)/2>0))
        np.testing.assert_allclose((c-a+b-d)/2+(d-a+b-c)/2,b-a)

if __name__=='__main__': unittest.main()
