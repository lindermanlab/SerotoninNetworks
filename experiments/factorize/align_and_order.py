import sys
import os

file_path = os.getcwd()
parent_dir = os.path.split(file_path)[0]
sys.path.insert(0, parent_dir)

from utils import normalize_weights, normalize_factors

import bson
import numpy as np
import numpy.linalg as la
from scipy.optimize import linear_sum_assignment

# W_scale is useful for logistic regression
def load_tensor_info_for_alignment(file_name, DATA_DIREC):
    with open(os.path.join(DATA_DIREC, file_name),'rb') as f:
        fos = bson.decode_all(f.read())
        W_raw = np.reshape(np.frombuffer(fos[0]['θ'][0]['data'], dtype=np.float32),fos[0]['θ'][0]['size'], order='F')
        W_cols = la.norm(W_raw, axis=0)
        H_raw = np.reshape(np.frombuffer(fos[0]['θ'][1]['data'], dtype=np.float32),fos[0]['θ'][1]['size'], order='F')
        H_cols = la.norm(H_raw, axis=0)
        W_scale = normalize_weights(W_raw)
        W = W_raw / W_cols
        H = H_raw / H_cols
        L = W_cols * H_cols
        p = np.argsort(-L) #sort the entries of L in descending order
        W = W[:, p]
        H = H[:, p]
        L = L[p]
    return (W_scale, W_raw, H_raw, W, H, L)

# Alignment of decompositions
# this code is built on dictionary objects with seeds at the end
def hung_order(s0, s1, in_dict):
    cost = - ((in_dict[s0]['W'].T @ in_dict[s1]['W']) * (in_dict[s0]['H'].T @ in_dict[s1]['H']))
    _, col_ind = linear_sum_assignment(cost)
    return col_ind
def align(s0, seeds, in_dict):
    mod_dict = in_dict.copy()
    for s in seeds:
        p = hung_order(s0, s, in_dict)
        mod_dict[s]['W_scale'] = in_dict[s]['W_scale'][:, p]
        mod_dict[s]['W_raw'] = in_dict[s]['W_raw'][:, p]
        mod_dict[s]['H_raw'] = in_dict[s]['H_raw'][:, p]
        mod_dict[s]['W'] = in_dict[s]['W'][:, p]
        mod_dict[s]['H'] = in_dict[s]['H'][:, p]
        mod_dict[s]['L'] = in_dict[s]['L'][p]
    return mod_dict
# this fxn presumes the factors have already been ordered
def ordered_similarity(s0, s1, in_dict):
    w_terms = np.diag(in_dict[s0]['W'].T @ in_dict[s1]['W'])
    h_terms = np.diag(in_dict[s0]['H'].T @ in_dict[s1]['H'])
    l_terms = 1 - (np.abs(in_dict[s0]['L'] - in_dict[s1]['L']) / np.maximum(in_dict[s0]['L'], in_dict[s1]['L']))
    return(np.mean(w_terms * h_terms * l_terms))

# ordering of factors (after alignment)
def order(s0, seeds, in_dict):
    mod_dict = in_dict.copy()
    p = np.argsort(in_dict['drop_out_feat_scores'])
    for s in seeds:
        mod_dict[s]['W_scale'] = in_dict[s]['W_scale'][:, p]
        mod_dict[s]['W_raw'] = in_dict[s]['W_raw'][:, p]
        mod_dict[s]['H_raw'] = in_dict[s]['H_raw'][:, p]
        mod_dict[s]['W'] = in_dict[s]['W'][:, p]
        mod_dict[s]['H'] = in_dict[s]['H'][:, p]
        mod_dict[s]['L'] = in_dict[s]['L'][p]
    return(mod_dict)