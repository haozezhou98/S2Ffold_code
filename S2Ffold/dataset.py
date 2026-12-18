import os
import json
import pickle
import numpy as np
import pandas as pd
import scipy.sparse as sp
import dgl
from itertools import product
import torch as tr
import torch
from torch.utils.data import Dataset
from collections import defaultdict
from embeddings import OneHotEmbedding
from utils import bp2matrix, dot2bp, valid_mask, prob_mat
from rna_utils import fold_seq_rnaplfold


class SeqDataset(Dataset):
    def __init__(
        self,
        dataset_path,
        min_len=0,
        max_len=600,
        verbose=False,
        cache_path=None,
        for_prediction=False,
        training=False,
        use_graph=True,
        graph_source="rnaplfold",
        pad_graph_to_max_len=False,
        add_two_hop_edges=True,
        rnaplfold_cutoff=1e-4,
        rnaplfold_no_lonely_bps=True,
        interaction_prior="probmat",
        use_cannonical_mask=True,
        **kargs,
    ):
        self.max_len = max_len
        self.verbose = verbose
        self.cache = cache_path
        if self.cache is not None:
            os.makedirs(self.cache, exist_ok=True)

        self.use_graph = use_graph
        self.graph_source = graph_source
        self.pad_graph_to_max_len = pad_graph_to_max_len
        self.add_two_hop_edges = add_two_hop_edges
        self.rnaplfold_cutoff = rnaplfold_cutoff
        self.rnaplfold_no_lonely_bps = rnaplfold_no_lonely_bps
        self.interaction_prior = interaction_prior
        self.use_cannonical_mask = use_cannonical_mask

        data = pd.read_csv(dataset_path, sep="\t")
        self.training = training

        if for_prediction:
            assert (
                "sequence" in data.columns and "id" in data.columns
            ), "Dataset should contain 'id' and 'sequence' columns"
        else:
            assert (
                ("base_pairs" in data.columns or "dotbracket" in data.columns)
                and "sequence" in data.columns
                and "id" in data.columns
            ), "Dataset should contain 'id', 'sequence' and 'base_pairs' or 'dotbracket' columns"

            if "base_pairs" not in data.columns and "dotbracket" in data.columns:
                data["base_pairs"] = data.dotbracket.apply(lambda x: str(dot2bp(x)))

        data["len"] = data.sequence.str.len()

        if max_len is None:
            max_len = max(data.len)
        self.max_len = max_len

        datalen = len(data)
        data = data[(data.len >= min_len) & (data.len <= max_len)]

        if len(data) < datalen:
            print(
                f"From {datalen} sequences, filtering {min_len} < len < {max_len} we have {len(data)} sequences"
            )

        self.sequences = data.sequence.tolist()
        self.ids = data.id.tolist()
        self.embedding = OneHotEmbedding()
        self.embedding_size = self.embedding.emb_size

        self.dpcp_table = self._load_dpcp_table(r"D:\experiment2\S2Ffold/DiProGB.txt")

        self.base_pairs = None
        if "base_pairs" in data.columns:
            self.base_pairs = [
                json.loads(data.base_pairs.iloc[i]) for i in range(len(data))
            ]

    def __len__(self):
        return len(self.sequences)

    def _seq_to_node_feat(self, sequence, num_nodes):
        """节点特征：A/U/C/G one-hot，补齐节点为 0"""
        base_map = {
            "A": [1.0, 0.0, 0.0, 0.0],
            "C": [0.0, 1.0, 0.0, 0.0],
            "G": [0.0, 0.0, 1.0, 0.0],
            "U": [0.0, 0.0, 0.0, 1.0],
            "T": [0.0, 0.0, 0.0, 1.0],
            "N": [0.0, 0.0, 0.0, 0.0],
        }

        x = tr.zeros((num_nodes, 4), dtype=tr.float32)
        seq_upper = sequence.upper()

        for i, ch in enumerate(seq_upper):
            x[i] = tr.tensor(base_map.get(ch, base_map["N"]), dtype=tr.float32)

        return x

    def _normalize_prob_matrix(self, mat, L):
        """把任意矩阵转成 scipy csr_matrix"""
        if mat is None:
            return sp.csr_matrix((L, L), dtype=np.float32)

        # torch tensor
        if isinstance(mat, tr.Tensor):
            mat = mat.detach().cpu().numpy()

        # scipy sparse matrix
        if sp.issparse(mat):
            mat = mat.tocsr().astype(np.float32)
            if mat.shape != (L, L):
                mat = mat[:L, :L]
            return mat

        # numpy / list
        mat = np.array(mat, dtype=np.float32)

        if mat.shape != (L, L):
            mat = mat[:L, :L]

        return sp.csr_matrix(mat)

    def _build_matrix_rep(self, L, contact=None):
        """
        复现 RNAGraph.py 中的 matrix_rep：
        在 collate 阶段构造一个与 contact 同形状的零矩阵。
        这里直接在单样本阶段生成 [L, L] 的零矩阵，后续由 pad_batch 统一补齐。
        """
        if contact is not None:
            if isinstance(contact, tr.Tensor):
                shape = tuple(contact.shape)
            else:
                shape = np.asarray(contact).shape
            if len(shape) == 2:
                return tr.zeros(shape, dtype=tr.float32)

        return tr.zeros((L, L), dtype=tr.float32)

    def _build_graph_from_prob_csr(self, sequence, prob_csr):
        """
        用概率矩阵构建图：
        - 节点：碱基位置
        - 节点特征：A/U/C/G one-hot
        - 边特征：概率值
        - 额外补 i±2 的边，边特征为 ±0.5
        """
        L = len(sequence)
        num_nodes = self.max_len if self.pad_graph_to_max_len else L

        prob_csr = prob_csr.tocsr()
        coo = prob_csr.tocoo()

        src = tr.from_numpy(coo.row.astype(np.int64))
        dst = tr.from_numpy(coo.col.astype(np.int64))

        g = dgl.graph((src, dst), num_nodes=num_nodes)

        if coo.data.size > 0:
            e_feat = tr.from_numpy(coo.data.astype(np.float32)).unsqueeze(-1)
        else:
            e_feat = tr.zeros((0, 1), dtype=tr.float32)

        g.edata["feat"] = e_feat
        g.ndata["feat"] = self._seq_to_node_feat(sequence, num_nodes)

        if self.add_two_hop_edges:
            existed = set(zip(coo.row.tolist(), coo.col.tolist()))
            extra_src, extra_dst, extra_w = [], [], []

            for i in range(L):
                for j in (-2, 2):
                    ni = i + j
                    if ni < 0 or ni >= L:
                        continue
                    if (i, ni) in existed:
                        continue
                    extra_src.append(i)
                    extra_dst.append(ni)
                    extra_w.append([1.0 / j])

            if len(extra_src) > 0:
                g.add_edges(
                    tr.tensor(extra_src, dtype=tr.int64),
                    tr.tensor(extra_dst, dtype=tr.int64),
                    data={"feat": tr.tensor(extra_w, dtype=tr.float32)},
                )

        return g

    def _build_graph(self, sequence, seq_name):
        """
        仅使用 RNAplfold 概率矩阵建图。
        """
        _, prob_csr = fold_seq_rnaplfold(
            sequence,
            w=70,
            l=70,
            cutoff=self.rnaplfold_cutoff,
            no_lonely_bps=self.rnaplfold_no_lonely_bps,
            prefix_name=seq_name
        )
        prob_csr = self._normalize_prob_matrix(prob_csr, len(sequence))
        return self._build_graph_from_prob_csr(sequence, prob_csr)

    def _ncpnd_encoding(self, sequence):
        """计算NCPND编码，最终格式与 One-hot 编码一致"""
        ncpnd_map = {
            "A": [1, 1, 1],  # A: 氢键1，化学结构1，化学功能1
            "C": [0, 0, 1],  # C: 氢键0，化学结构0，化学功能1
            "G": [0, 1, 0],  # G: 氢键0，化学结构1，化学功能0
            "U": [1, 0, 0],  # U: 氢键1，化学结构0，化学功能0
            "T": [1, 0, 0],  # T: 同U
            "N": [0, 0, 0],  # N: 默认缺失
        }

        ncpnd_encoding = []
        for i, base in enumerate(sequence.upper()):
            # 获取每个碱基的NCPND编码
            chemical_props = ncpnd_map.get(base, [0, 0, 0])

            # 计算密度：位置i之前的频率
            #density = i / len(sequence)
            density = sequence.upper()[:i + 1].count(base) / len(sequence.upper())
            #density = sequence.upper()[:i + 1].count(base) / (i+1)
            #density = sequence.upper().count(base) / len(sequence)


            # 将化学性质与密度结合
            ncpnd_encoding.append(chemical_props + [density])

        # 将NCPND编码按One-hot编码的形式展平：每个碱基的特征维度4，最终转成 (4, L)
        ncpnd_tensor = tr.tensor(ncpnd_encoding, dtype=tr.float32).T

        return ncpnd_tensor

    def _load_dpcp_table(self, file_path):
        df = pd.read_csv(file_path, sep="\t", index_col=0)
        dpcp_dict = {col: df[col].values.astype(np.float32) for col in df.columns}
        return dpcp_dict

    def _dpcp_encoding(self, sequence):
        L = len(sequence)
        dpcp = []
        for i in range(L - 1):
            pair = sequence[i:i + 2].upper()
            if pair in self.dpcp_table:
               dpcp.append(self.dpcp_table[pair])
            else:
               dpcp.append(np.zeros(10,dtype=np.float32))  #10
        dpcp.append(np.zeros(10, dtype=np.float32))
        dpcp = tr.tensor( np.array(dpcp), dtype=tr.float32 ).T
        return dpcp

    def _generate_data_fcn_matrices(self, sequence):
        """
        生成 data_fcn, data_fcn_1 和 data_fcn_2
        """
        L = len(sequence)
        data_seq = self._seq_to_node_feat(sequence, L)  # 获取节点特征

        # 使用 product(np.arange(4), np.arange(4)) 生成 perm
        perm = list(product(np.arange(4), np.arange(4)))  # 获取所有可能的 (i, j) 配对

        # 计算 data_fcn
        data_fcn = tr.zeros(16, L, L)  # 假设 16 是通道数
        for n, (i, j) in enumerate(perm):
            # 对于每个 (i, j)，进行矩阵乘法
            data_fcn[n, :L, :L] = tr.matmul(data_seq[:L, i].reshape(-1, 1), data_seq[:L, j].reshape(1, -1))

        # 使用 creatmat 函数计算 data_fcn_1
        data_fcn_1 = np.zeros((1, L, L))
        data_fcn_1[0, :L, :L] = creatmat(data_seq[:L, ])  # 使用 creatmat 函数来计算 data_fcn_1

        # 计算 data_fcn_2
        #data_fcn_2 = tr.cat((data_fcn, data_fcn_1), dim=0)  # 拼接 data_fcn 和 data_fcn_1
        data_fcn_2 = np.concatenate((data_fcn, data_fcn_1), axis=0)

        return data_fcn, data_fcn_1, data_fcn_2

    def __getitem__(self, idx):
        seqid = self.ids[idx]
        cache = os.path.join(self.cache, f"{seqid}.pk") if self.cache is not None else None

        if (cache is not None) and os.path.isfile(cache):
            try:
                item = pickle.load(open(cache, "rb"))
            except Exception as e:
                print(f"[CACHE-ERROR] seqid={seqid} file={cache}", flush=True)
                raise

            need_update = False

            if self.use_graph and "graph" not in item:
                sequence = item["sequence"]
                item["graph"] = self._build_graph(sequence,seqid)
                need_update = True

            if "matrix_rep" not in item:
                sequence = item["sequence"]
                contact = item.get("contact", None)
                item["matrix_rep"] = self._build_matrix_rep(len(sequence), contact)
                need_update = True

            if "data_fcn" not in item:
                sequence = item["sequence"]
                data_fcn, data_fcn_1, data_fcn_2 = self._generate_data_fcn_matrices(sequence)
                item["data_fcn"] = data_fcn
                item["data_fcn_1"] = data_fcn_1
                item["data_fcn_2"] = data_fcn_2
                need_update = True

            if "ncpnd_embedding" not in item:
                sequence = item["sequence"]
                ncpnd_embedding = self._ncpnd_encoding(sequence)
                item["ncpnd_embedding"] = ncpnd_embedding
                need_update = True

            if "dpcp_embedding" not in item:
                sequence = item["sequence"]
                dpcp_embedding = self._dpcp_encoding(sequence)
                item["dpcp_embedding"] = dpcp_embedding
                need_update = True

            if self.use_cannonical_mask and "canonical_mask" not in item :
                sequence = item["sequence"]
                item["canonical_mask"] = valid_mask(sequence)
                need_update = True

            if self.interaction_prior == "probmat" and "interaction_prior" not in item:
                sequence = item["sequence"]
                item["interaction_prior"] = prob_mat(sequence)
                need_update = True

            if cache is not None and need_update:
                pickle.dump(item, open(cache, "wb"))

            return item

        sequence = self.sequences[idx]
        L = len(sequence)

        Mc = None
        if self.base_pairs is not None:
            Mc = bp2matrix(L, self.base_pairs[idx])

        # NCPND 编码部分
        ncpnd_embedding = self._ncpnd_encoding(sequence)

        dpcp_embedding = self._dpcp_encoding(sequence)

        seq_emb = self.embedding.seq2emb(sequence)

        graph = None
        if self.use_graph:
            graph = self._build_graph(sequence,seqid)

        matrix_rep = self._build_matrix_rep(L, Mc)

        data_fcn, data_fcn_1, data_fcn_2 = self._generate_data_fcn_matrices(sequence)

        canonical_mask = None
        if self.use_cannonical_mask:
            canonical_mask = valid_mask(sequence)

        interaction_prior = None
        if self.interaction_prior == "probmat":
            interaction_prior = prob_mat(sequence)

        item = {
            "embedding": seq_emb,
            "contact": Mc,
            "ncpnd_embedding": ncpnd_embedding,  # 加入 NCPND 编码
            "dpcp_embedding": dpcp_embedding,
            "matrix_rep": matrix_rep,
            "length": L,
            "id": seqid,
            "sequence": sequence,
            "graph": graph,
            "data_fcn": data_fcn,
            "data_fcn_1": data_fcn_1,
            "data_fcn_2": data_fcn_2,
            "canonical_mask": canonical_mask,
            "interaction_prior": interaction_prior,
        }

        if cache is not None:
            pickle.dump(item, open(cache, "wb"))

        return item


def pad_batch(batch):
    """batch is a list of dicts"""

    L = [b["length"] for b in batch]
    maxL = 600
    #maxL = max(L)

    embedding_pad = tr.zeros(
        (len(batch), batch[0]["embedding"].shape[0], maxL), dtype=tr.float32
    )

    # NCPND 编码填充
    ncpnd_pad = tr.zeros(
        (len(batch), batch[0]["ncpnd_embedding"].shape[0], maxL), dtype=tr.float32
    )

    dpcp_pad = tr.zeros((len(batch), batch[0]["dpcp_embedding"].shape[0], maxL), dtype=tr.float32)

    if batch[0]["contact"] is None:
        contact_pad = None
    else:
        contact_pad = -tr.ones((len(batch), maxL, maxL), dtype=tr.long)

    if batch[0].get("matrix_rep", None) is None:
        matrix_rep_pad = None
    else:
        matrix_rep_pad = tr.zeros((len(batch), maxL, maxL), dtype=tr.float32)

    # data_fcn, data_fcn_1 和 data_fcn_2 填充
    data_fcn_pad = tr.zeros(
        (len(batch), 16, maxL, maxL), dtype=tr.float32
    )
    data_fcn_1_pad = tr.zeros(
        (len(batch), 1, maxL, maxL), dtype=tr.float32
    )
    data_fcn_2_pad = tr.zeros(
        (len(batch), 17, maxL, maxL), dtype=tr.float32
    )

    if batch[0]["canonical_mask"] is None:
        canonical_mask_pad = None
    else:
        canonical_mask_pad = tr.zeros((len(batch), maxL, maxL))

    interaction_prior_pad = None
    if batch[0]["interaction_prior"] is not None:
        interaction_prior_pad = tr.zeros((len(batch), maxL, maxL))

    graphs = []
    has_graph = batch[0].get("graph", None) is not None

    for k in range(len(batch)):
        embedding_pad[k, :, :L[k]] = batch[k]["embedding"]
        ncpnd_pad[k, :, :L[k]] = batch[k]["ncpnd_embedding"]  # 填充 NCPND 编码
        dpcp_pad[k, :, :L[k]] = batch[k]["dpcp_embedding"]

        if contact_pad is not None:
            contact_pad[k, :L[k], :L[k]] = batch[k]["contact"]

        if matrix_rep_pad is not None:
            matrix_rep_pad[k, :L[k], :L[k]] = batch[k]["matrix_rep"]

        if has_graph:
            g = batch[k]["graph"]
            g.ndata["feat"] = g.ndata["feat"].float()
            g.edata["feat"] = g.edata["feat"].float()
            graphs.append(g)

        if data_fcn_pad is not None:
            data_fcn_pad[k, :, :L[k], :L[k]] = batch[k]["data_fcn"]

        if data_fcn_1_pad is not None:
            data_fcn_1_pad[k, :, :L[k], :L[k]] = tr.from_numpy(batch[k]["data_fcn_1"]).float() #batch[k]["data_fcn_1"]

        if data_fcn_2_pad is not None:
            data_fcn_2_pad[k, :, :L[k], :L[k]] = tr.from_numpy(batch[k]["data_fcn_2"]).float()#batch[k]["data_fcn_2"]


        canonical_mask_pad=None
        if canonical_mask_pad is not None:
            canonical_mask_pad[k, : L[k], : L[k]] = batch[k]["canonical_mask"]

        if interaction_prior_pad is not None:
            interaction_prior_pad[k, : L[k], : L[k]] = batch[k]["interaction_prior"]

    out_batch = {
        "graphs": graphs if has_graph else None,
        "contact": contact_pad,
        "matrix_rep": matrix_rep_pad,
        "embedding": embedding_pad,
        "ncpnd_embedding": ncpnd_pad,  # 加入 NCPND 编码
        "dpcp_embedding": dpcp_pad,
        "length": L,
        "sequence": [b["sequence"] for b in batch],
        "id": [b["id"] for b in batch],
        "data_fcn": data_fcn_pad,
        "data_fcn_1": data_fcn_1_pad,
        "data_fcn_2": data_fcn_2_pad,
        "canonical_mask": canonical_mask_pad,
        "interaction_prior": interaction_prior_pad,
    }

    return out_batch


def creatmat(data, device=None):
    if device==None:
        device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')

    with torch.no_grad():
        #data = ''.join(['AUCG'[list(d).index(1)] for d in data])
        data = ''.join(['ACGU'[list(d).index(1)] if 1 in d else 'N' for d in data])
        paired = defaultdict(int, {'AU':2, 'UA':2, 'GC':3, 'CG':3, 'UG':0.8, 'GU':0.8})

        mat = torch.tensor([[paired[x+y] for y in data] for x in data]).to(device)
        n = len(data)

        # i, j = torch.meshgrid(torch.arange(n).to(device), torch.arange(n).to(device), indexing='ij')
        # t = torch.arange(30).to(device).float()
        # m1 = torch.where((i[:, :, None] - t >= 0) & (j[:, :, None] + t < n), mat[torch.clamp(i[:,:,None]-t, 0, n-1), torch.clamp(j[:,:,None]+t, 0, n-1)], 0)
        # m1 *= torch.exp(-0.5*t*t)

        i, j = torch.meshgrid(torch.arange(n).to(device), torch.arange(n).to(device), indexing='ij')
        t = torch.arange(30).to(device).float()  # 确保 t 是浮点类型
        mat = mat.float()  # 确保 mat 是浮点类型

        # 保证用于索引的张量是 Long 类型
        indices_i = torch.clamp(i[:, :, None] - t, 0, n - 1).long()  # 转换为 Long 类型
        indices_j = torch.clamp(j[:, :, None] + t, 0, n - 1).long()  # 转换为 Long 类型

        # 使用 Long 类型的张量作为索引
        m1 = torch.where(
            (i[:, :, None] - t >= 0) & (j[:, :, None] + t < n),
            mat[indices_i, indices_j],
            torch.tensor(0.0, device=device)  # 将 0 显式指定为浮点数
        )

        # 对浮点类型张量进行计算
        m1 *= torch.exp(-0.5 * t * t)

        m1_0pad = torch.nn.functional.pad(m1, (0, 1))
        first0 = torch.argmax((m1_0pad==0).to(int), dim=2)
        to0indices = t[None,None,:]>first0[:,:,None]
        m1[to0indices] = 0
        m1 = m1.sum(dim=2)

        t = torch.arange(1, 30).to(device)
        m2 = torch.where((i[:, :, None] + t < n) & (j[:, :, None] - t >= 0), mat[torch.clamp(i[:,:,None]+t, 0, n-1), torch.clamp(j[:,:,None]-t, 0, n-1)], 0)
        m2 *= torch.exp(-0.5*t*t)

        m2_0pad = torch.nn.functional.pad(m2, (0, 1))
        first0 = torch.argmax((m2_0pad==0).to(int), dim=2)
        to0indices = torch.arange(29).to(device)[None,None,:]>first0[:,:,None]
        m2[to0indices] = 0
        m2 = m2.sum(dim=2)
        m2[m1==0] = 0

        return (m1+m2).to(torch.device('cpu'))