"""Check Flax parameter paths in training and evaluation before allocation."""
import jax
import jax.numpy as j
from e41_models import Estimator, estimator_loss, sampler
from e41_data import EST

def check():
    key = jax.random.PRNGKey(1)
    for d in (8,16):
        for kind in EST[:6]:
            model = Estimator(d,kind)
            data = jax.ShapeDtypeStruct((4,8,23),j.float32)
            y = jax.ShapeDtypeStruct((4,d),j.float32)
            p = jax.eval_shape(model.init,key,data,y,j.zeros((4,1)))
            loss = jax.eval_shape(lambda par,x,t: estimator_loss(model,par,x,t,key,0,t.mean(0)),p,data,y)
            assert loss.shape==()
            assert jax.eval_shape(sampler(model),p,data,j.zeros((4,32,d)),j.zeros((4,32))).shape==(4,32,d)
    print('estimator shape checks passed')
if __name__=='__main__':
    check()
