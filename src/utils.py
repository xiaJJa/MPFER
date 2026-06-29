import math
import numpy as np
import scipy as sp
import torch.nn.functional as F
import torch
import random
import os
from texttable import Texttable
from torch_geometric.utils import (
    erdos_renyi_graph,
    to_undirected,
    to_dense_adj,
    to_scipy_sparse_matrix,
    degree,
    get_laplacian,
    get_self_loop_attr
)
from torch_geometric.data import Data
from torch_geometric.data import Batch

from scipy.sparse.linalg import eigsh

from torch_sparse import SparseTensor


def random_walk_positional_encoding(g, walk_length):
    num_nodes = g.num_nodes
    edge_index = g.edge_index

    adj = SparseTensor.from_edge_index(edge_index, None, sparse_sizes=(num_nodes, num_nodes))

    # Compute D^{-1} A:
    deg_inv = 1.0 / adj.sum(dim=1)
    deg_inv[deg_inv == float('inf')] = 0
    adj = adj * deg_inv.view(-1, 1)

    out = adj
    row, col, value = out.coo()
    pe_list = [get_self_loop_attr((row, col), value, num_nodes)]
    for _ in range(walk_length - 1):
        out = out @ adj
        row, col, value = out.coo()
        pe_list.append(get_self_loop_attr((row, col), value, num_nodes))
    g['pos_enc'] = torch.stack(pe_list, dim=-1)
    return g

def tab_printer(args):
    """
    Function to print the logs in a nice tabular format.
    :param args: Parameters used for the model.
    """
    args = vars(args)
    keys = sorted(args.keys())
    t = Texttable()
    t.add_rows(
        [["Parameter", "Value"]]
        + [[k.replace("_", " ").capitalize(), args[k]] for k in keys]
    )
    print(t.draw())

def calculate_ranking_correlation(rank_corr_function, prediction, target):
    """
    Calculating specific ranking correlation for predicted values.
    :param rank_corr_function: Ranking correlation function.
    :param prediction: Vector of predicted values.
    :param target: Vector of ground-truth values.
    :return ranking: Ranking correlation value.
    """
    return rank_corr_function(prediction, target, nan_policy='omit').correlation

def calculate_prec_at_k(k, prediction, target):
    """
    Calculating precision at k.
    """

    # increase k in case same similarity score values of k-th, (k+i)-th elements
    target_increase = np.sort(target)[::-1]
    target_value_sel = (target_increase >= target_increase[k - 1]).sum()
    target_k = max(k, target_value_sel)

    best_k_pred = prediction.argsort()[::-1][:k]
    best_k_target = target.argsort()[::-1][:target_k]

    return len(set(best_k_pred).intersection(set(best_k_target))) / k

def calculate_prec_at_k_dist(k, prediction, target):
    """
    Case distance:
    Calculating precision at k.
    """

    target_increase = np.sort(target)
    target_value_sel = (target_increase <= target_increase[k - 1]).sum()
    target_k = max(k, target_value_sel)

    best_k_pred = prediction.argsort()[:k]
    best_k_target = target.argsort()[:target_k]


    return len(set(best_k_pred).intersection(set(best_k_target))) / k

def normalize_sim_score_batch(g1_num_nodes, g2_num_nodes, sim_score):
    return torch.exp(-2 * (sim_score) / (g1_num_nodes + g2_num_nodes))  # For better performance.

def normalize_mcs_batch(g1_num_nodes, g2_num_nodes, mcs_val):
    return 2 * mcs_val / (g1_num_nodes + g2_num_nodes)  # For better performance.

# fmt: off
def aids_labels(g):
    types = [
        "O", "S", "C", "N", "Cl", "Br", "B", "Si", "Hg", "I", "Bi", "P", "F",
        "Cu", "Ho", "Pd", "Ru", "Pt", "Sn", "Li", "Ga", "Tb", "As", "Co", "Pb",
        "Sb", "Se", "Ni", "Te"
    ]

    return [types[i] for i in g.x.argmax(dim=1).tolist()]
# fmt: on


def write_log_file(file_name_path, log_str, print_flag=False):
    if print_flag:
        print(log_str)
    if log_str is None:
        log_str = 'None'
    if os.path.isfile(file_name_path):
        with open(file_name_path, 'a+') as log_file:
            log_file.write(log_str + '\n')
    else:
        with open(file_name_path, 'w+') as log_file:
            log_file.write(log_str + '\n')


def log_args(file_name_path, args):
    v = vars(args)
    with open(file_name_path, 'w+') as log_file:
        for k in v.keys():
            log_file.write(str(k) + ':' + str(v[k]) + '\n')


def load_args_from_log(log_file_path, args):
    
    if not os.path.exists(log_file_path):
        print(f"警告: 日志文件不存在 {log_file_path}")
        return args

    with open(log_file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if ':' not in line:
                break  
            key, value = line.split(':', 1)

            
            if key in ['load', 'save', 'log_path', 'log_file_path', 'model_save_path', 'notify']:
                continue

           
            if hasattr(args, key):
                original_value = getattr(args, key)
                try:
                    if isinstance(original_value, bool):
                        setattr(args, key, value == 'True')
                    elif isinstance(original_value, int):
                        
                        try:
                            setattr(args, key, int(value))
                        except ValueError:
                            setattr(args, key, int(float(value)))
                    elif isinstance(original_value, float):
                        setattr(args, key, float(value))
                    else:
                        setattr(args, key, value)
                except (ValueError, TypeError) as e:
                    print(f"警告: 无法转换参数 {key}={value}, 保持默认值")

    print(f"✓ 已从 {log_file_path} 加载训练参数")
    return args


def create_dir_if_not_exists(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)
        return '\nmake dirs # {} '.format(directory)
    else:
        return "\ndirs already exist! Cannot be created"

def div_with_small_value(n, d, eps=1e-8):
    """
    Too small values in d are replaced by eps to prevent exploding ratios.
    Args:
        n: Numerator tensor.
        d: Denominator tensor (same shape as n).
        eps: Small constant.
    Returns:
        n / max(d, eps) element-wise.
    """
    
    d = d * (d > eps).float() + eps * (d <= eps).float()
    return n / d


def cosine_attention(v1, v2):
    """
    Compute pairwise cosine similarity matrix between two node sets.
    Args:
        v1: Tensor of shape (batch, len1, dim)
        v2: Tensor of shape (batch, len2, dim)
    Returns:
        a: Tensor of shape (batch, len1, len2) with cosine similarities.
    """
    
    a = torch.bmm(v1, v2.permute(0, 2, 1))
    v1_norm = v1.norm(p=2, dim=2, keepdim=True)                   # (B, len1, 1)
    v2_norm = v2.norm(p=2, dim=2, keepdim=True).permute(0, 2, 1)  # (B, 1, len2)
    d = v1_norm * v2_norm
    return div_with_small_value(a, d)


# def multi_perspective_match_func(v1, v2, w):
#     """
#     Multi-perspective cosine matching with mean aggregation over the paired dimension.
#     Args:
#         v1: (batch, len1, dim)
#         v2: (batch, len2, dim)
#         w:  (heads, dim) learnable weights per perspective (P=heads).
#     Returns:
#         avg_cos_similarities: (batch, len1, heads)
#             Mean over len2 (i.e., the pairing dimension), no max-pooling.
#     """
#     # Broadcast weight to (1,1,dim,heads)
#     w = w.transpose(1, 0).unsqueeze(0).unsqueeze(0)  # (1, 1, dim, heads)

#     # Expand v1/v2 along the heads dimension: (B, len, dim, heads)
#     heads = w.size(-1)
#     v1 = w * torch.stack([v1] * heads, dim=3)
#     v2 = w * torch.stack([v2] * heads, dim=3)

#     # Cosine similarity across the embedding dimension (now at -2) -> (B, len1, len2, heads)
#     cos_similarities = F.cosine_similarity(v1.unsqueeze(2), v2.unsqueeze(1), dim=-2)

#     # Mean over the paired dimension (len2) -> (B, len1, heads)
#     sum_cos_similarities = cos_similarities.sum(dim=2)
#     avg_cos_similarities = sum_cos_similarities / (v2.shape[1])

#     return avg_cos_similarities

def multi_perspective_match_func(v1, v2, w):
    """
    Exact multi-perspective cosine matching with mean aggregation over len2,
    but WITHOUT building (B, len1, len2, heads) tensor.

    Args:
        v1: (B, len1, dim)
        v2: (B, len2, dim)
        w : (heads, dim)
    Returns:
        (B, len1, heads)
    """
    # w: (H, D) -> broadcast to (1, 1, H, D)
    w = w.unsqueeze(0).unsqueeze(0)  # (1, 1, H, D)

    # Apply per-head weights:
    # v1w: (B, len1, H, D), v2w: (B, len2, H, D)
    v1w = v1.unsqueeze(2) * w
    v2w = v2.unsqueeze(2) * w

    # Normalize on embedding dim D
    v1w = F.normalize(v1w, p=2, dim=-1)   # (B, len1, H, D)
    v2w = F.normalize(v2w, p=2, dim=-1)   # (B, len2, H, D)

    # Mean over len2: (B, H, D)
    v2_mean = v2w.mean(dim=1)

    # Dot product: (B, len1, H)
    avg_cos = (v1w * v2_mean.unsqueeze(1)).sum(dim=-1)

    return avg_cos
