"""CPU: saturation, outside-prefix masking and conditional visual evidence."""
import jax.numpy as j
import numpy as np
from event_net import events,loss_per,scores

def test_selection():
    x=j.array([[[31.,.1,1000.],[20.,.1,3000.],[21.,.2,1.]]])
    a=scores(x,j.array([[True,True,False]]))
    np.testing.assert_array_equal(a.argmin(-1),[[0,0,1,1]])
    x=j.array([[[.60,.60],[.65,.01],[.50,.50]]])
    np.testing.assert_array_equal(scores(x,j.array([[1,1]])).argmin(-1),[[0,2,2,1]])
    np.testing.assert_array_equal(scores(x,j.array([[0,0]])).argmin(-1),[[0,0,0,0]])

def test_trajectory():
    x=np.zeros((1,2,4,65),np.float32)
    x[...,60]=1
    x[0,0,1,0]=1
    x[0,1,0,0]=1
    x[0,0,2,-1]=1
    u,y,valid=events(82,j.array(x),j.array([[3,1]]))
    np.testing.assert_array_equal(y[0,:,:,2],[[1,1,0,0],[0,0,0,0]])
    a=loss_per(82,j.zeros((1,1,8,2)),y.reshape(1,8,3))
    np.testing.assert_allclose(scores(a,valid.reshape(1,-1))[0,2:,0],[2*np.log(2),6*np.log(2)],rtol=1e-6)
    assert np.isfinite(loss_per(82,j.full((1,1,8,2),-1000.),y.reshape(1,8,3))).all()

if __name__=='__main__':
    test_selection()
    test_trajectory()
    print('OK')
