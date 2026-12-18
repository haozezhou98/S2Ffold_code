import os
import math
import random
import time
from adan_pytorch import Adan
import dgl
import numpy as np
import pandas as pd
import torch
import torch as tr
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
import torch.nn.functional as F
from dataset import SeqDataset, pad_batch
from metrics import contact_f1, evaluate_pseudoknots1
from seq.S_MC import S_MCfold
from S.S_gcn import GCNFoldNet
from mamba_ssm import Mamba
from utils import ct2dot, ct2svg, dot2png, mat2bp, postprocess, write_ct, postprocessing


def bp2dotbracket(seq_len, base_pairs):
    struct = ["."] * seq_len
    for i, j in base_pairs:
        struct[i - 1] = "("
        struct[j - 1] = ")"
    return "".join(struct)

class GatedFusion(nn.Module):
    """
    Learnable gated fusion
    """

    def __init__(self, channels):
        super().__init__()

        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1),
            nn.BatchNorm2d(channels),
            #nn.GroupNorm(num_groups=4, num_channels=channels),
            nn.GELU(),

            nn.Conv2d(channels, channels, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, feature1, feature2):

        h = torch.cat([feature1, feature2], dim=1)

        gate = self.gate(h)

        fused = gate * feature1 + (1.0 - gate) * feature2

        return fused

class Fusion_2D(nn.Module):

    def __init__(
        self,
        dim1,
        dim2,
        hidden_dim=32
    ):
        super().__init__()

        # -----------------------------
        # feature alignment
        # -----------------------------
        self.seq_proj = nn.Sequential(
            nn.Conv2d(dim1, hidden_dim, kernel_size=1, bias=False),
            # nn.BatchNorm2d(hidden_dim),
            nn.GroupNorm(num_groups=8, num_channels=hidden_dim),
            nn.GELU(),
            #nn.Dropout2d(p=0.1),
        )

        self.struct_proj = nn.Sequential(
            nn.Conv2d(dim2, hidden_dim, kernel_size=1, bias=False),
            # nn.BatchNorm2d(hidden_dim),
            nn.GroupNorm(num_groups=8, num_channels=hidden_dim),
            nn.GELU(),
            #nn.Dropout2d(p=0.1),
        )

        # -----------------------------
        # gated fusion
        # -----------------------------
        self.gated_fusion = GatedFusion(hidden_dim)

        # self.spatial_refine = nn.Sequential(
        #     nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
        #     nn.BatchNorm2d(hidden_dim),
        #     #nn.GroupNorm(num_groups=4, num_channels=hidden_dim),
        #     nn.GELU(),
        #     #nn.Dropout2d(p=0.1),
        # )
        # self.spatial_refine = MultiScaleRefine(channels=hidden_dim, dropout=0.1)

        # -----------------------------
        # prediction head
        # -----------------------------
        #self.mamba = MambaLayer(hidden_dim, channel_token=False)
        self.out_conv = nn.Conv2d(
            #hidden_dim // 2,
            hidden_dim,
            1,
            kernel_size=1
        )

    def forward(self, feature1, feature2):

        """
        feature1: [B, D1, L, L]
        feature2: [B, D2, L, L]

        return:
            [B, L, L]
        """

        # -----------------------------
        # projection
        # -----------------------------
        feature1 = self.seq_proj(feature1)
        feature2 = self.struct_proj(feature2)

        # -----------------------------
        # gated fusion
        # -----------------------------
        h = self.gated_fusion(feature1, feature2)

        #h = h + self.spatial_refine(h)

        out = self.out_conv(h).squeeze(1)

        return out


def seed_torch(seed=0):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    tr.manual_seed(seed)
    tr.cuda.manual_seed(seed)
    tr.cuda.manual_seed_all(seed)
    tr.backends.cudnn.benchmark = False
    tr.backends.cudnn.deterministic = True

def getcsv(seq_names, seq_lens_list, run_time, mcc, recall, precision, f1_score, f1_post ,path):
    df = pd.DataFrame({
        'names': seq_names,
        'seq_lens': seq_lens_list,
        'run_times': run_time,
        'mcc': mcc,
        'recall': recall,
        'precision': precision,
        'f1': f1_score,
        'f1_post': f1_post,
    })
    df.to_csv(path, index=False)

class S2Ffold(nn.Module):
    def __init__(
        self,
        d,
        L,
        net_params,
        train_len=0,
        seq_embedding_dim=4,
        seq_filters=32,
        proj_dim=128,
        negative_weight=0.1,
        device="cpu",
        verbose=True,
        loss_l1=0.01,
        scheduler="none",
        lr=1e-3,
        mc_kwargs=None,
        gcn_kwargs=None,
    ):
        super().__init__()

        self.device = device
        self.L = L
        self.verbose = verbose
        self.loss_l1 = loss_l1
        self.output_th = 0.5
        self.scheduler_name = scheduler
        self.class_weight = tr.tensor([negative_weight, 1.0]).float().to(device)

        self._cached_contrastive_loss = None

        mc_kwargs = {} if mc_kwargs is None else dict(mc_kwargs)
        gcn_kwargs = {} if gcn_kwargs is None else dict(gcn_kwargs)

        # 1) Sequence encoder
        # returns:
        #   seq_feat    [B, C, L]
        #   seq_contact [B, L, L]
        self.seq_encoder = S_MCfold(
            train_len=train_len,
            embedding_dim=seq_embedding_dim,
            device=device,
            negative_weight=negative_weight,
            lr=lr,
            loss_l1=loss_l1,
            scheduler="none",
            verbose=verbose,
            **mc_kwargs,
        )

        #self.seq_channels = mc_kwargs.get("filters", seq_filters)
        self.seq_channels = 20

        # 2) Structure encoder
        # returns:
        #   gcn_feat    [B, d, L]
        #   gcn_contact [B, L, L]
        self.gcn_encoder = GCNFoldNet(
            d=d,
            L=L,
            net_params=net_params,
            train_len=train_len,
            negative_weight=negative_weight,
            device=device,
            verbose=verbose,
            loss_l1=loss_l1,
            scheduler="none",
            lr=lr,
            **gcn_kwargs,
        )

        self.gcn_channels = d


        self.contact_fusion = Fusion_2D(
            dim1=20,
            dim2=10,
            hidden_dim=32
        )

        # 5) 优化器 / 调度器
        self.optimizer = tr.optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-4)

        if scheduler == "plateau":
            self.scheduler = tr.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="max",
                patience=5,
                verbose=True
            )
        elif scheduler == "cosine":
            num_epochs = 100
            steps_per_epoch = max(train_len, 1)
            total_steps = num_epochs * steps_per_epoch
            warmup_epochs = 10
            warmup_steps = warmup_epochs * steps_per_epoch
            eta_min = 1e-6  # 最低学习率

            def lr_lambda(step):
                if step < warmup_steps:
                    # 线性 warmup
                    return float(step) / max(1, warmup_steps)
                else:
                    # 余弦下降
                    progress = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
                    return eta_min + 0.5 * (1.0 - eta_min) * (1 + math.cos(math.pi * progress))

            self.scheduler = LambdaLR(self.optimizer, lr_lambda=lr_lambda)
        elif scheduler == "cycle":
            self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=lr,
                steps_per_epoch=train_len,
                epochs=100,
                anneal_strategy='cos',  # 余弦衰减
                pct_start=0.1,  # 升温阶段占总训练周期比例
                div_factor=1000,
                final_div_factor=100
            )
        else:
            self.scheduler = None

        self.to(device)

    def _fuse_contacts(self, seq_feat, gcn_feat):
        """
        seq_pair_feat: [B, C, L]
        gcn_pair_feat: [B, d, L]
        return:        [B, L, L]
        """
        fused_contact = self.contact_fusion(seq_feat, gcn_feat)
        # h = tr.cat([seq_feat, gcn_feat], dim=1)
        # fused_contact = self.residual_cnn(h)
        # fused_contact = self.conv2Dout(fused_contact).squeeze(1)

        # if batch["canonical_mask"] is not None:
        #     fused_contact = fused_contact.multiply(batch["canonical_mask"].to(self.device))

        fused_contact = 0.5 * (fused_contact + fused_contact.transpose(-1, -2))
        return fused_contact

    def forward(self, batch_graphs, batch_x, batch_e, seq_embedding_batch, ncpnd_embedding_batch, data_fcn_batch, dpcp_embedding_batch, interaction_prior_batch, state_pad, batch):
        # Sequence branch
        seq_feat = self.seq_encoder({"embedding": seq_embedding_batch, "ncpnd_embedding": ncpnd_embedding_batch, "dpcp_embedding":dpcp_embedding_batch, "data_fcn":data_fcn_batch, "interaction_prior":interaction_prior_batch}) #, "interaction_prior": batch["interaction_prior"]
        #ncpnd_feat = self.seq_encoder({"ncpnd_embedding": ncpnd_embedding_batch})
        # seq_feat:    [B, C, L]
        # seq_contact: [B, L, L]

        # Structure branch
        gcn_feat= self.gcn_encoder(
            batch_graphs, batch_x, batch_e, seq_embedding_batch, state_pad
        )

        # print(seq_feat.shape)
        # print(gcn_feat.shape)

        # 分类用最终接触图融合
        fused_contact = self._fuse_contacts(seq_feat, gcn_feat)

        # 对比学习用特征编码
        #self._cached_contrastive_loss = self._contrastive_loss(seq_feat, gcn_feat, batch["length"])

        return fused_contact

    def classification_loss(self, yhat, y, lengths):
        """
        yhat:    [B, Lmax, Lmax]
        y:       [B, Lmax, Lmax]
        lengths: 每个样本的真实长度
        """
        per_sample_error = []
        per_sample_l1 = []

        B = y.shape[0]

        for b in range(B):
            L = int(lengths[b]) if not tr.is_tensor(lengths[b]) else int(lengths[b].item())

            # 只取真实长度区域
            y_b = y[b, :L, :L].contiguous().view(1, -1).long()   # [1, L*L]
            yhat_b = yhat[b, :L, :L].contiguous().view(1, -1)    # [1, L*L]

            # L1 regularization
            l1_b = tr.mean(tr.relu(yhat_b))
            #l1_b = tr.mean(torch.abs(yhat_b))

            # [1, L*L] -> [1, 2, L*L]
            yhat_b = yhat_b.unsqueeze(1)                         # [1, 1, L*L]
            yhat_b = tr.cat((-yhat_b, yhat_b), dim=1)           # [1, 2, L*L]

            # Cross entropy
            error_b = F.cross_entropy(
                yhat_b,
                y_b,
                weight=self.class_weight
            )

            per_sample_error.append(error_b)
            per_sample_l1.append(l1_b)

        error_loss = tr.stack(per_sample_error).mean()
        l1_loss = tr.stack(per_sample_l1).mean()

        loss = error_loss + self.loss_l1 * l1_loss
        return loss


def setup_ddp(rank, world_size, master_port="29501"):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = master_port
    backend = "gloo" if os.name == "nt" else "nccl"
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)

def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()