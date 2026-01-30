import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#note that we need the factors to be normalized here
def plot_all_factors_2d(K, factors_2d, figsize=10):
    l = int(np.floor(np.sqrt(K)))
    fig, ax = plt.subplots(l,l, figsize=(figsize,figsize))
    for i in range(l ** 2):
        idx_first = i%l
        idx_second = int(np.floor(i / l))
        ax[idx_first,idx_second] = sns.heatmap(factors_2d[i, :, :].T, 
                        cmap="RdBu_r", vmin=-1, vmax=1, ax=ax[idx_first,idx_second])
    plt.show()