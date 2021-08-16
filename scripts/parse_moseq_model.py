"""
    Open the MoSeq model.p file and save relevant data (labels, AR 
    matrix, covariance matrix) as an NPZ file.

    To run this script, navigate to `SerotoninNetworks/` and run
    ```
        python scripts/parse_moseq_model.py
    ```
"""

import pandas as pd
import numpy as np
import joblib

filepath = "data/behaviour/model.p"
savepath = "data/behaviour/model.npz"

with open(filepath, "rb") as f:
    m = joblib.load(f)

labels = np.concatenate(m['labels'])
params = m['model_parameters']

W = np.array(params['ar_mat'])
Q = np.array(params['sig'])

np.savez(savepath, labels=labels, W=W, Q=Q)