"""Corrected copy of torch_nlm's 3-D NLM (josegcpa/torch_nlm @ 1cea499, MIT licence).

The published `torch_nlm.nlm3d` (= apply_nonlocal_means_3d_mem_efficient) calls
`non_local_means_loop_index`, which accumulates `output` and `weights_sum` and
then returns `X` -- the 3x3x3 mean-filtered input -- so the NLM result is
discarded.  This file is the 3-D branch of that function verbatim, except for the
final line, which returns `output / weights_sum` as the docstring intends.  It is
used only to time and evaluate the algorithm torch_nlm *meant* to ship; results
labelled "torch_nlm (as published)" always use the unmodified package.
"""
from itertools import product

import torch

import common  # noqa: F401  (puts REVISION on sys.path)
import sys
if common.TORCH_NLM_DIR not in sys.path:
    sys.path.insert(0, common.TORCH_NLM_DIR)
from torch_nlm.base_ops import apply_mean_filter, unsqueeze_tensor_at_dim  # noqa: E402


def _loop_index_3d_fixed(X, kernel_size=3, sub_filter_size=1, std=1.0):
    def preprocess_idxs(idxs, original_idxs, sizes):
        d = torch.abs(original_idxs - idxs)
        idxs = torch.where(idxs < 0, d - original_idxs, idxs)
        idxs = torch.where(idxs > sizes - 1, original_idxs - d, idxs)
        return idxs

    def weight_operation(X, neighbours, std_2):
        return torch.square(X - neighbours).negative().divide(std_2).exp()

    def calculate_weights_3d(X, idxs, std_2):
        n = len(idxs)
        idxs = torch.cat(idxs, 1)
        neighbours = X[:, :, idxs[0], idxs[1], idxs[2]].reshape(
            1, n, X.shape[2], X.shape[3], X.shape[4])
        weights = weight_operation(X, neighbours, std_2)
        return weights, neighbours

    weights_sum = torch.zeros_like(X)
    output = torch.zeros_like(X)
    k2 = kernel_size // 2
    std_2 = torch.as_tensor(std ** 2).to(X)
    counter = 0
    _, _, H, W, D = X.shape
    coords = torch.stack(torch.where(X[0, 0] == X[0, 0]))
    tmp_idxs = torch.zeros_like(coords)
    size = torch.as_tensor([H, W, D]).reshape(3, 1).to(coords)
    all_idxs = []
    rng = torch.arange(-k2, k2 + 1)
    for i, j, k in product(rng, rng, rng):
        counter += 1
        tmp_idxs[0][:] = coords[0] + i
        tmp_idxs[1][:] = coords[1] + j
        tmp_idxs[2][:] = coords[2] + k
        all_idxs.append(preprocess_idxs(tmp_idxs, coords, size))
        if counter >= sub_filter_size:
            weights, neighbours = calculate_weights_3d(X, all_idxs, std_2)
            weights_sum += torch.sum(weights, 1)
            output += weights.multiply(neighbours).sum(1)
            all_idxs = []
            counter = 0
    if counter > 0:
        weights, neighbours = calculate_weights_3d(X, all_idxs, std_2)
        weights_sum += torch.sum(weights, 1)
        output += weights.multiply(neighbours).sum(1)
    return output / weights_sum          # <-- the only change (published code: `return X`)


def nlm3d_fixed(X, kernel_size=3, std=1, kernel_size_mean=3, sub_filter_size=256):
    """Same signature and pre-processing as torch_nlm.nlm3d."""
    X = unsqueeze_tensor_at_dim(X, 5)
    X = apply_mean_filter(X, kernel_size_mean, 3)
    return _loop_index_3d_fixed(X, kernel_size=kernel_size, std=std,
                                sub_filter_size=sub_filter_size).squeeze(0).squeeze(0)
