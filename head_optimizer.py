"""Small numeric stage of private detector adaptation. No inference dependencies."""

import numpy as np

RECIPE = dict(seed=1729, steps=160, rate=.04, penalty=.002, positive=.55, negative=.25,
              positives_per_target=6, negatives_per_level=48, cutoff=.4, max_training=256)


def fit_level(batches,original,checkpoint):
    """Fit a regularized logistic classifier. Sparse levels keep the pretrained head."""
    x,y = (np.concatenate(blocks) for blocks in zip(*batches))
    count = int(y.sum())
    info = dict(positive=count,negative=len(y)-count,adapted=False)
    if count == 0 or count == len(y):
        return None,info
    mean = x.mean(axis=0,dtype=float)
    scale = np.maximum(x.std(axis=0,dtype=float),.01)
    z = (x-mean)/scale
    weight,bias = original
    initial = np.r_[weight[0]*scale,weight[0]@mean + bias[0]]
    theta = initial.copy()
    # Give all positives together the same weight as all sampled negatives.
    importance = np.where(y>0,.5/count,.5/(len(y)-count))
    first,second = np.zeros_like(theta),np.zeros_like(theta)
    for step in range(1,RECIPE["steps"]+1):
        checkpoint()
        logits = z@theta[:-1]+theta[-1]
        errors = (1/(1+np.exp(-np.clip(logits,-60,60)))-y)*importance
        gradient = np.r_[z.T@errors,errors.sum()]
        gradient[:-1] += RECIPE["penalty"]*(theta[:-1]-initial[:-1])
        first = .9*first+.1*gradient
        second = .999*second+.001*gradient**2
        theta -= RECIPE["rate"]*(first/(1-.9**step))/(np.sqrt(second/(1-.999**step))+1e-8)
    w = theta[:-1]/scale
    candidate = np.r_[w,theta[-1]-w@mean].astype(np.float32)
    if not np.isfinite(candidate).all():
        raise ValueError("Invalid candidate parameters")
    return candidate.tolist(),info | {"adapted":True}
