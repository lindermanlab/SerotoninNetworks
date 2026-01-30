import os
import bson
import numpy as np

def load_cfos(DATA_DIREC, slice=None):
    with open(os.path.join(DATA_DIREC, 'cfos_data.bson'),'rb') as f:
        data = bson.decode_all(f.read())
    ids = np.frombuffer(data[0]['ids']['data'], dtype=np.int64)
    drugs = np.frombuffer(data[0]['drugs']['data'], dtype=np.int64)
    DIMS = tuple(data[0]['dims']['data'])
    pDIMS = (DIMS[0], DIMS[2])
    num_voxels = np.prod(DIMS)
    num_pixels = np.prod(pDIMS)
    num_mice = len(ids)
    X_raw = np.frombuffer(data[0]['X']['data'], dtype=np.float64)
    X = X_raw.reshape((-1,) + DIMS, order='F')
    if slice is not None:
        X = X[:, :, slice,:] #look only at data from a slice
        X_flat = X.reshape(num_mice, num_pixels)
        dims = pDIMS
        tot = num_pixels
    else:
        X_flat = X.reshape(num_mice, num_voxels)
        dims = DIMS
        tot = num_voxels
    return({'data': X, 'data_flat': X_flat, 'drugs': drugs, 'dims' : dims, 'tot' : tot})