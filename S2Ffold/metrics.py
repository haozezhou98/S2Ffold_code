import torch as tr
from sklearn.metrics import matthews_corrcoef, precision_score, recall_score,f1_score
from grakel import Graph
from grakel.kernels import WeisfeilerLehman, VertexHistogram, WeisfeilerLehmanOptimalAssignment, ShortestPath
import numpy as np
import torch

from utils import mat2bp

def evaluate_exact_new(pred_a, true_a, eps=1e-11):
    """
    计算精确度、召回率和 F1 分数。
    :param pred_a: 预测的接触图 (二维矩阵)展平
    :param true_a: 真实的接触图 (二维矩阵)展平
    :param eps: 防止分母为零的极小值
    :return: 精确度、召回率和 F1 分数
    """
    tp_map = torch.sign(torch.Tensor(pred_a) * torch.Tensor(true_a))  # 真正例
    tp = tp_map.sum().item()  # 真正例的数量
    pred_p = torch.sign(torch.Tensor(pred_a)).sum().item()  # 预测为正的总数
    true_p = torch.Tensor(true_a).sum().item()  # 真实为正的总数
    fp = pred_p - tp  # 假正例的数量
    fn = true_p - tp  # 假负例的数量
    # 计算真负例 (TN)
    total_elements = len(pred_a)  # 总元素数
    tn = total_elements - (tp + fp + fn)  # 真负例的数量

    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    f1_score = (2 * tp + eps) / (2 * tp + fp + fn + eps)

    # 确保所有变量都是 Tensor 类型
    tp = torch.tensor(tp, dtype=torch.float32)
    tn = torch.tensor(tn, dtype=torch.float32)
    fp = torch.tensor(fp, dtype=torch.float32)
    fn = torch.tensor(fn, dtype=torch.float32)
    eps_tensor = torch.tensor(eps, dtype=torch.float32)

    # 计算 MCC
    mcc = ((tp * tn - fp * fn) + eps_tensor) / torch.sqrt(
        (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn) + eps_tensor)  # MCC

    return precision, recall, f1_score, mcc


def contact_f1(ref_batch, pred_batch, L, th=0.5, reduce=True, method="triangular"):
    """Compute F1 from base pairs. Input goes to sigmoid and then thresholded"""
    f1_list = []
    mcc_list=[]
    precision_list=[]
    recall_list=[]

    if type(ref_batch) == float or len(ref_batch.shape) < 3:
        ref_batch = [ref_batch]
        pred_batch = [pred_batch]
        L = [L]

    for ref, pred, l in zip(ref_batch, pred_batch, L):
        # ignore padding
        # print(pred.shape)
        # print(ref.shape)
        ind = tr.where(ref != -1)
        pred = pred[ind].view(l, l)
        # print(pred.shape)
        ref = ref[ind].view(l, l)
        # print(ref.shape)
        
        # pred goes from -inf to inf
        pred = tr.sigmoid(pred)
        pred[pred<=th] = 0

        if method == "triangular":
            f1,mcc1,precision,recall = f1_triangular(ref, pred>th)
            #f1 = f1_triangular(ref, pred > th)
        elif method == "shift":
            ref = mat2bp(ref)
            pred = mat2bp(pred)
            _, _, f1 = f1_shift(ref, pred)
        else:
            raise NotImplementedError

        f1_list.append(f1)
        mcc_list.append(mcc1)
        precision_list.append(precision)
        recall_list.append(recall)

    if reduce:
        return tr.tensor(f1_list).mean().item(),tr.tensor(mcc_list).mean().item(),tr.tensor(precision_list).mean().item(),tr.tensor(recall_list).mean().item()
    else:
        return tr.tensor(f1_list)


def f1_triangular(ref, pred):
    """Compute F1 from the upper triangular connection matrix"""
    # get upper triangular matrix without diagonal
    ind = tr.triu_indices(ref.shape[0], ref.shape[1], offset=1)

    ref = ref[ind[0], ind[1]].numpy().ravel()
    pred = pred[ind[0], ind[1]].numpy().ravel()

    precision, recall, f1, mcc1 = evaluate_exact_new(pred, ref)

    # f1=f1_score(ref, pred, zero_division=0)
    # mcc1 = mcc(pred,ref)
    # precision = precision_score(ref, pred, zero_division=0)
    # recall = recall_score(ref, pred, zero_division=0)

    return f1,mcc1,precision,recall


def f1_shift(ref_bp, pre_bp):
    """F1 score with tolerance of 1 position"""
    # corner case when there are no positives
    if len(ref_bp) == 0 and len(pre_bp) == 0:
        return 1.0, 1.0, 1.0

    tp1 = 0
    for rbp in ref_bp:
        if (
            rbp in pre_bp
            or [rbp[0], rbp[1] - 1] in pre_bp
            or [rbp[0], rbp[1] + 1] in pre_bp
            or [rbp[0] + 1, rbp[1]] in pre_bp
            or [rbp[0] - 1, rbp[1]] in pre_bp
        ):
            tp1 = tp1 + 1
    tp2 = 0
    for pbp in pre_bp:
        if (
            pbp in ref_bp
            or [pbp[0], pbp[1] - 1] in ref_bp
            or [pbp[0], pbp[1] + 1] in ref_bp
            or [pbp[0] + 1, pbp[1]] in ref_bp
            or [pbp[0] - 1, pbp[1]] in ref_bp
        ):
            tp2 = tp2 + 1

    fn = len(ref_bp) - tp1
    fp = len(pre_bp) - tp1

    tpr = pre = f1 = 0.0
    if tp1 + fn > 0:
        tpr = tp1 / float(tp1 + fn)  # sensitivity (=recall =power)
    if tp1 + fp > 0:
        pre = tp2 / float(tp1 + fp)  # precision (=ppv)
    if tpr + pre > 0:
        f1 = 2 * pre * tpr / (pre + tpr)  # F1 score

    return tpr, pre, f1


def evaluate_pseudoknots(true_bp, pred_bp, shift=False):
    """
    Evaluate pseudoknot prediction performance (precision, recall, F1, MCC),
    限定在伪结子集上计算。

    参数:
        true_bp: set of tuples, 真实伪结配对
        pred_bp: set of tuples, 预测伪结配对
        shift: bool, 是否启用 ±1 容错

    返回:
        precision, recall, f1, mcc
    """
    import math

    def tolerant_match(bp, bp_set):
        if bp in bp_set:
            return True
        # i, j = bp
        # return (
        #     (i, j-1) in bp_set or
        #     (i, j+1) in bp_set or
        #     (i-1, j) in bp_set or
        #     (i+1, j) in bp_set
        # )

    true_pk = set(true_bp)
    pred_pk = set(pred_bp)
    candidate_pk = true_pk | pred_pk  # 只考虑伪结区域

    TP = 0
    if shift:
        for bp in true_pk:
            if tolerant_match(bp, pred_pk):
                TP += 1
        FP = sum(1 for bp in pred_pk if not tolerant_match(bp, true_pk))
        FN = len(true_pk) - TP
    else:
        TP = len(true_pk & pred_pk)
        FP = len(pred_pk - true_pk)
        FN = len(true_pk - pred_pk)

    TN = len(true_pk) - (TP + FP + FN)

    precision = TP / (TP + FP + 1e-8)
    recall = TP / (TP + FN + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8) if (precision + recall) > 0 else 0.0
    denom = math.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN) + 1e-8)
    mcc = (TP * TN - FP * FN) / denom if denom > 0 else 0.0

    return precision, recall, f1, mcc

def f1_strict(ref_bp, pre_bp):
    """F1 score strict, same as triangular but less efficient"""
    # corner case when there are no positives
    if len(ref_bp) == 0 and len(pre_bp) == 0:
        return 1.0, 1.0, 1.0

    tp1 = 0
    for rbp in ref_bp:
        if rbp in pre_bp:
            tp1 = tp1 + 1
    tp2 = 0
    for pbp in pre_bp:
        if pbp in ref_bp:
            tp2 = tp2 + 1

    fn = len(ref_bp) - tp1
    fp = len(pre_bp) - tp1

    tpr = pre = f1 = 0.0
    if tp1 + fn > 0:
        tpr = tp1 / float(tp1 + fn)  # sensitivity (=recall =power)
    if tp1 + fp > 0:
        pre = tp2 / float(tp1 + fp)  # precision (=ppv)
    if tpr + pre > 0:
        f1 = 2 * pre * tpr / (pre + tpr)  # F1 score

    return tpr, pre, f1

def mcc(pred, ref):
    """pred, ref are 2D binary matrices"""
    tp = np.logical_and(pred, ref).sum()
    fp = pred.sum() - tp
    fn = ref.sum() - tp
    tn = np.logical_and(np.logical_not(pred), np.logical_not(ref)).sum()
    mcc = (tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn) + 1e-8)
    return mcc


def get_graph_kernel(kernel, n_iter=5, normalize=True):
    if kernel == 'WeisfeilerLehman':
        return WeisfeilerLehman(n_iter=n_iter,
                                normalize=normalize,
                                base_graph_kernel=VertexHistogram)
    elif kernel == 'WeisfeilerLehmanOptimalAssignment':
        return WeisfeilerLehmanOptimalAssignment(n_iter=n_iter,
                                                 normalize=normalize)
    elif kernel == 'ShortestPath':
        return ShortestPath(normalize=normalize)
    
def mat2graph(matrix, node_labels=None):
    if node_labels is not None:
        node_labels = {s: str(s) for s in range(matrix.shape[0])}
    graph = Graph(initialization_object=matrix.astype(int), node_labels=node_labels)  
    return graph

def WL(pred, ref, sequence=None, kernel="WeisfeilerLehman",  n_iter=5):
    """pred, ref are 2D binary matrices"""
    
    node_labels = None
    if sequence is not None:
        node_labels = {i: s for i, s in enumerate(sequence)}
    

    pred_graph = mat2graph(pred, node_labels=node_labels)
    true_graph = mat2graph(ref, node_labels=node_labels)
    kernel = get_graph_kernel(kernel=kernel, n_iter=n_iter)

    kernel.fit_transform([true_graph])
    distance_score = kernel.transform([pred_graph])  

    return distance_score[0][0]

# metrics.py  或 evaluate_pseudoknots.py
from typing import Iterable, Tuple, Set
import math
import numpy as np

Pair = Tuple[int, int]

# ---------- 工具 ----------
def _to_tuple_set(pairs: Iterable[Pair]) -> Set[Pair]:
    """把 list/tuple/ndarray 的碱基对统一变成 (int,int) 的 set"""
    out: Set[Pair] = set()
    for x in pairs:
        if isinstance(x, (list, tuple, np.ndarray)):
            if len(x) != 2:
                raise ValueError(f"Need length-2 pair, got {x}")
            i, j = int(x[0]), int(x[1])
            out.add((i, j))
        else:
            raise TypeError(f"Expected list/tuple/ndarray, got {type(x)}")
    return out

def _tolerant_match(bp: Pair, bp_set: Set[Pair]) -> bool:
    """±1 像素容错"""
    if bp in bp_set:
        return True
    # i, j = bp
    # return (
    #     (i, j - 1) in bp_set or
    #     (i, j + 1) in bp_set or
    #     (i - 1, j) in bp_set or
    #     (i + 1, j) in bp_set
    # )

def extract_pseudoknots(base_pairs: Set[Pair]) -> Set[Pair]:
    """返回卷入交叉（伪结）的全部碱基对"""
    bps = sorted(base_pairs)
    pk: Set[Pair] = set()
    n = len(bps)
    for idx1 in range(n):
        i, j = bps[idx1]
        for idx2 in range(idx1 + 1, n):
            k, l = bps[idx2]
            if (i < k < j < l) or (k < i < l < j):
                pk.add((i, j))
                pk.add((k, l))
    return pk

# ---------- 主评价函数 ----------
def evaluate_pseudoknots1(
    true_all: Iterable[Pair],
    pred_all: Iterable[Pair],
    shift: bool = False,
):
    """
    1. 先对齐全部碱基对（tolerant 或严格）
    2. 在对齐集合上再判伪结
    返回: precision, recall, f1, mcc
    """
    # 1. 统一转成 (int,int) 的 set
    true_all = _to_tuple_set(true_all)
    pred_all = _to_tuple_set(pred_all)

    match = _tolerant_match if shift else lambda bp, s: bp in s

    # 2. 碱基层对齐
    tp_base: Set[Pair] = set()
    fn_base: Set[Pair] = set()
    for bp in true_all:
        if match(bp, pred_all):
            tp_base.add(bp)
        else:
            fn_base.add(bp)

    fp_base: Set[Pair] = set()
    for bp in pred_all:
        if not match(bp, true_all):
            fp_base.add(bp)

    # 3. 判伪结
    true_pk = extract_pseudoknots(true_all)
    pred_pk = extract_pseudoknots(pred_all)

    TP = len(tp_base & true_pk & pred_pk)   # 对齐且双方都是伪结
    FP = len(fp_base & pred_pk)             # 预测为伪结但无真实对应
    FN = len(fn_base & true_pk)             # 真实伪结未预测到

    # 4. TN：对齐且存在，但双方都不是伪结
    tn_base = (tp_base - true_pk) & (tp_base - pred_pk)
    TN = len(tn_base)

    # 5. 指标
    precision = TP / (TP + FP + 1e-8)
    recall    = TP / (TP + FN + 1e-8)
    f1        = 2 * precision * recall / (precision + recall + 1e-8) if (precision + recall) > 0 else 0.0

    denom = math.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN) + 1e-8)
    mcc   = (TP * TN - FP * FN) / denom if denom > 0 else 0.0

    return precision, recall, f1, mcc