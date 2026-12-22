import unittest
import numpy as np
import pandas as pd
import torch
from prepare_bliss_validation import IMU,EMG
from prepare_bliss_raw_cnn import raw_windows
from run_bliss_raw_cnn import stats,CNN

class RawCNNControls(unittest.TestCase):
    def test_raw_values_order_and_future_independence(self):
        t=np.arange(1600)/1259.259259
        a=pd.DataFrame({'Time':t,**{c:np.arange(len(t))+j*10000 for j,c in enumerate(IMU+EMG)}})
        z,start,last=raw_windows(a,[.8]);self.assertEqual(z.shape,(1,13,377));self.assertLessEqual(last[0],.8);self.assertGreaterEqual(start[0],.5)
        np.testing.assert_array_equal(np.diff(z[0,0]),np.ones(376))
        a.loc[a.Time>.8,IMU+EMG]=-1e6
        np.testing.assert_array_equal(z,raw_windows(a,[.8])[0])

    def test_normalization_excludes_held_out_values(self):
        x=np.arange(10*13*377,dtype=np.float32).reshape(10,13,377);idx=np.arange(7)
        mean,scale=stats(x,idx,6);x[7:]=-1e9
        m,s=stats(x,idx,6);np.testing.assert_array_equal(mean,m);np.testing.assert_array_equal(scale,s)
        mm,ss=stats(x,idx,13);np.testing.assert_array_equal(m,mm[:6]);np.testing.assert_array_equal(s,ss[:6])

    def test_model_preserves_fixed_past_window_contract(self):
        for channels in [6,13]:
            model=CNN(channels,8);out=model(torch.zeros(3,channels,377))
            self.assertEqual(tuple(out.shape),(3,));self.assertTrue(torch.isfinite(out).all())

if __name__=='__main__':unittest.main()
