import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# normalize loadings and factors
def normalize_loadings(loadings):
  U = loadings
  U = U - U.mean()
  U /= U.std()
  return(U)
def normalize_factors(factors):
  V = factors
  V = V /  (np.max(abs(V), axis=1, keepdims=True) + np.finfo(np.float64).eps)
  return(V)

def make_full(H, num_voxels, alive_voxels):
    k = H.shape[0]
    brain = np.zeros((k, num_voxels))
    brain[:, alive_voxels] = H
    return(brain)

def _largest_factor(n):
    start = int(np.floor(np.sqrt(n)))
    while n % start != 0:
        start -= 1
    return(int(start))

def plot_all_factors_2d(K, factors_2d, figsize=10):
    l = _largest_factor(K)
    m = int(K / l)
    fig, ax = plt.subplots(l,m, figsize=(figsize,figsize))
    for i in range(K):
        idx_first = i%l
        idx_second = int(np.floor(i / l))
        ax[idx_first,idx_second] = sns.heatmap(factors_2d[i, :, :].T, 
                        cmap="RdBu_r", vmin=-1, vmax=1, ax=ax[idx_first,idx_second], 
                        cbar=False, xticklabels=False, yticklabels=False)
    plt.show()