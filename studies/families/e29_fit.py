import sys
from e29_train import train
seed=int(sys.argv[1])-100
assert seed in (42,43,44)
train(seed,'fit')
