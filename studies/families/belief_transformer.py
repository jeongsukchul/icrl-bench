"""Causal public-history encoder and a time-dependent cross-attention flow."""
from flax import linen as nn
import jax
import jax.numpy as jnp


class HistoryLayer(nn.Module):
    width: int
    heads: int

    @nn.compact
    def __call__(self, x, mask):
        x = x + nn.SelfAttention(num_heads=self.heads)(nn.LayerNorm()(x), mask=mask)
        return x + nn.Dense(self.width)(nn.gelu(nn.Dense(2*self.width)(nn.LayerNorm()(x))))


class QueryLayer(nn.Module):
    width: int
    heads: int

    def setup(self):
        shape = (self.heads, self.width // self.heads)
        self.keys = nn.DenseGeneral(shape)
        self.values = nn.DenseGeneral(shape)
        self.query = nn.DenseGeneral(shape)
        self.output = nn.Dense(self.width)
        self.norm1 = nn.LayerNorm()
        self.norm2 = nn.LayerNorm()
        self.ff = nn.Sequential([nn.Dense(2*self.width), nn.gelu, nn.Dense(self.width)])

    def project(self, history):
        return self.keys(history), self.values(history)

    def __call__(self, token, memory, mask):
        keys, values = memory
        query = self.query(self.norm1(token))
        read = nn.dot_product_attention(query, keys, values, mask=mask)
        token = token + self.output(read.reshape(token.shape))
        return token + self.ff(self.norm2(token))


class HistoryTransformer(nn.Module):
    kind: str
    d: int = 64
    width: int = 64
    heads: int = 4
    depth: int = 2

    def setup(self):
        if self.kind not in ('FM', 'Gaussian') or self.width % self.heads:
            raise ValueError('Invalid estimator or head count')
        self.history_layers = [HistoryLayer(self.width, self.heads) for _ in range(self.depth)]
        self.reader = [QueryLayer(self.width, self.heads) for _ in range(self.depth)]
        self.history_norm = nn.LayerNorm()
        self.final_norm = nn.LayerNorm()
        if self.kind == 'FM':
            self.embed = nn.Dense(self.width)
        else:
            self.query_token = self.param('query', nn.initializers.normal(.02), (1,1,self.width))
        self.out = nn.Dense(self.d if self.kind == 'FM' else self.d*2)

    @nn.compact
    def encode(self, x, valid):
        # Empty histories attend to the start token only. Invalid values never enter attention.
        h = nn.Dense(self.width)(jnp.where(valid[...,None], x, 0.))
        h = jnp.pad(h, ((0,0),(1,0),(0,0)))
        # Two right-aligned banks: completed episodes and recent steps.
        # Index age within its own bank, never as one global trajectory.
        slots = jnp.arange(x.shape[1])
        old = slots < 20
        age = jnp.where(old, 19-slots, x.shape[1]-1-slots)
        positions = nn.Embed(max(20,x.shape[1]-20), self.width, name='age')(age)
        types = nn.Embed(2,self.width,name='kind')(old.astype(jnp.int32))
        start = self.param('start', nn.initializers.normal(.02), (1,self.width))
        h = h + jnp.concatenate([start,positions+types])[None]
        visible = jnp.pad(valid, ((0,0),(1,0)), constant_values=True)[:,None,None,:]
        causal = visible & jnp.tril(jnp.ones((h.shape[1],h.shape[1]), bool))
        for layer in self.history_layers:
            h = layer(h, causal)
        return self.history_norm(h), visible

    def memory(self, x, valid):
        h, visible = self.encode(x, valid)
        return tuple(layer.project(h) for layer in self.reader), visible

    def read(self, memory, z=None, time=None):
        projected, visible = memory
        if self.kind == 'FM':
            token = self.embed(jnp.concatenate([z,time], axis=-1))
        else:
            token = jnp.broadcast_to(self.query_token,(visible.shape[0],1,self.width))
        for layer, kv in zip(self.reader, projected):
            token = layer(token, kv, visible)
        return self.out(self.final_norm(token))

    def __call__(self, x, valid, target, key):
        memory = self.memory(x,valid)
        if self.kind == 'FM':
            ek,tk = jax.random.split(key)
            noise = jax.random.normal(ek,target.shape)
            t = jax.random.uniform(tk,(len(target),1))
            z = (1-t)*noise + t*target
            v = self.read(memory,z[:,None],t[:,None])[:,0]
            return jnp.square(v-(target-noise)).mean()
        mu,log_sd = jnp.split(self.read(memory)[:,0],2,-1)
        log_sd = jnp.clip(log_sd,-4.,1.)
        return (log_sd+.5*jnp.square((target-mu)*jnp.exp(-log_sd))).mean()

    def draw(self, x, valid, key, n, *, noise=None):
        memory = self.memory(x, valid)
        if noise is None:
            noise = jax.random.normal(key,(n,len(x),self.d)).swapaxes(0,1)
        if self.kind == 'FM':
            def step(i,z):
                t = jnp.full(z.shape[:-1]+(1,),i/16.,dtype=z.dtype)
                return z+self.read(memory,z,t)/16.
            return jax.lax.fori_loop(0,16,step,noise)
        mu,log_sd = jnp.split(self.read(memory),2,-1)
        return mu + jnp.exp(jnp.clip(log_sd,-4.,1.))*noise
