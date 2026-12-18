from torch import nn
from torch.nn.functional import cross_entropy
import torch as tr
import random
import os
import numpy as np
from mamba_ssm import Mamba

def seed_torch(seed=0):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    tr.manual_seed(seed)
    tr.cuda.manual_seed(seed)
    tr.cuda.manual_seed_all(seed)
    tr.backends.cudnn.benchmark = False
    tr.backends.cudnn.deterministic = True

class CBAM1D(nn.Module):
    """
    1D CBAM: Channel Attention + Spatial Attention
    Input:  [B, C, L]
    Output: [B, C, L]
    """

    def __init__(self, channels, reduction=16, kernel_size=3):
        super().__init__()
        # --- Channel Attention ---
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.channel_fc1 = nn.Conv1d(channels, channels // reduction, kernel_size=1, bias=False)
        self.channel_relu = nn.ReLU()
        self.channel_fc2 = nn.Conv1d(channels // reduction, channels, kernel_size=1, bias=False)
        self.channel_sigmoid = nn.Sigmoid()

        # --- Spatial Attention ---
        self.spatial_conv = nn.Conv1d(2, 1, kernel_size=kernel_size, padding=(kernel_size - 1) // 2, bias=False)
        self.spatial_sigmoid = nn.Sigmoid()

    def forward(self, x):
        # channel attention
        avg_out = self.channel_fc2(self.channel_relu(self.channel_fc1(self.avg_pool(x))))
        max_out = self.channel_fc2(self.channel_relu(self.channel_fc1(self.max_pool(x))))
        x = x * self.channel_sigmoid(avg_out + max_out)

        # spatial attention
        avg_out = x.mean(dim=1, keepdim=True).contiguous()
        max_out, _ = x.max(dim=1, keepdim=True)
        spatial = tr.cat([avg_out, max_out], dim=1).contiguous()
        x = x * self.spatial_sigmoid(self.spatial_conv(spatial))

        return x.contiguous()

class CBAM2D(nn.Module):
    """
    2D CBAM: Channel Attention + Spatial Attention
    Input:  [B, C, H, W]
    Output: [B, C, H, W]
    """

    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()
        # --- Channel Attention ---
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.channel_fc1 = nn.Conv2d(channels, channels // reduction, kernel_size=1, bias=False)
        self.channel_relu = nn.ReLU()
        self.channel_fc2 = nn.Conv2d(channels // reduction, channels, kernel_size=1, bias=False)
        self.channel_sigmoid = nn.Sigmoid()

        # --- Spatial Attention ---
        self.spatial_conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=(kernel_size - 1) // 2, bias=False)
        self.spatial_sigmoid = nn.Sigmoid()

    def forward(self, x):
        # channel attention
        avg_out = self.channel_fc2(self.channel_relu(self.channel_fc1(self.avg_pool(x))))
        max_out = self.channel_fc2(self.channel_relu(self.channel_fc1(self.max_pool(x))))
        x = x * self.channel_sigmoid(avg_out + max_out)

        # spatial attention
        avg_out = x.mean(dim=1, keepdim=True).contiguous()
        max_out, _ = x.max(dim=1, keepdim=True)
        spatial = tr.cat([avg_out, max_out], dim=1).contiguous()
        x = x * self.spatial_sigmoid(self.spatial_conv(spatial))

        return x.contiguous()

'''
class MambaLayer(nn.Module):
    def __init__(self, dim, d_state=16, d_conv=4, expand=2, channel_token=False):
        super().__init__()
        print(f"MambaLayer: dim: {dim}")
        self.dim = dim
        self.norm = nn.LayerNorm(dim)
        self.mamba = Mamba(
            d_model=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        self.channel_token = channel_token

        # 新增：门控层
        self.gate_proj = nn.Linear(2*dim, dim)

    def forward_patch_token(self, x):
        B, d_model = x.shape[:2]
        assert d_model == self.dim
        n_tokens = x.shape[2:].numel()
        img_dims = x.shape[2:]

        # [B, C, ...] -> [B, N, C]
        x_flat = x.reshape(B, d_model, n_tokens).transpose(-1, -2)
        x_norm = self.norm(x_flat)
        x_mamba = self.mamba(x_norm)

        # # 门控：控制 x_mamba 和 x_flat 的融合比例
        # gate = tr.sigmoid(self.gate_proj(x_norm))   # [B, N, C]
        # x_fused = gate * x_mamba + (1.0 - gate) * x_flat
        #
        # out = x_fused.transpose(-1, -2).reshape(B, d_model, *img_dims)
        # return out
        # ---- Selective Fusion 替代原有门控 ----
        # 拼接特征
        x_cat = tr.cat([x_flat, x_mamba], dim=-1)  # [B, N, 2*C]

        # 通道注意力权重
        attn = x_cat.mean(dim=1)  # GAP: [B, 2*C]
        attn = self.gate_proj(attn)  # 线性降维到 C
        attn = nn.Softmax(dim=-1)(attn)  # [B, C] Softmax 归一化

        # 扩展到 token 维度
        beta = attn.unsqueeze(1)  # [B, 1, C]

        # 融合
        x_fused = beta * x_mamba + (1.0 - beta) * x_flat

        # reshape 回原维度
        out = x_fused.transpose(-1, -2).reshape(B, d_model, *img_dims)
        return out

    def forward_channel_token(self, x):
        B, n_tokens = x.shape[:2]
        d_model = x.shape[2:].numel()
        assert d_model == self.dim, f"d_model: {d_model}, self.dim: {self.dim}"
        img_dims = x.shape[2:]

        # [B, N, ...] -> [B, N, C]
        x_flat = x.flatten(2)
        assert x_flat.shape[2] == d_model, f"x_flat.shape[2]: {x_flat.shape[2]}, d_model: {d_model}"

        x_norm = self.norm(x_flat)
        x_mamba = self.mamba(x_norm)

        # 门控融合
        gate = tr.sigmoid(self.gate_proj(x_norm))   # [B, N, C]
        x_fused = gate * x_mamba + (1.0 - gate) * x_flat

        out = x_fused.reshape(B, n_tokens, *img_dims)
        return out

    @tr.amp.autocast('cuda', enabled=False)
    def forward(self, x):
        if x.dtype == tr.float16:
            x = x.type(tr.float32)

        if self.channel_token:
            out = self.forward_channel_token(x)
        else:
            out = self.forward_patch_token(x)

        return out
'''

class MambaLayer(nn.Module):
    def __init__(self, dim, d_state=16, d_conv=4, expand=2, channel_token=False):
        super().__init__()
        print(f"MambaLayer: dim: {dim}")
        self.dim = dim
        self.norm = nn.LayerNorm(dim)
        self.mamba = Mamba(
            d_model=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        self.channel_token = channel_token

        # 新增：门控层
        self.gate_proj = nn.Linear(2*dim, dim)

    def forward_patch_token(self, x):
        B, d_model = x.shape[:2]
        assert d_model == self.dim
        n_tokens = x.shape[2:].numel()
        img_dims = x.shape[2:]

        # [B, C, ...] -> [B, N, C]
        x_flat = x.reshape(B, d_model, n_tokens).transpose(-1, -2)
        x_norm = self.norm(x_flat)
        x_mamba = self.mamba(x_norm)

        x_cat = tr.cat([x_flat, x_mamba], dim=-1)
        # 门控：控制 x_mamba 和 x_flat 的融合比例
        gate = tr.sigmoid(self.gate_proj(x_cat))   # [B, N, C]
        x_fused = gate * x_mamba + (1.0 - gate) * x_flat

        out = x_fused.transpose(-1, -2).reshape(B, d_model, *img_dims)
        return out

    def forward_channel_token(self, x):
        B, n_tokens = x.shape[:2]
        d_model = x.shape[2:].numel()
        assert d_model == self.dim, f"d_model: {d_model}, self.dim: {self.dim}"
        img_dims = x.shape[2:]

        # [B, N, ...] -> [B, N, C]
        x_flat = x.flatten(2)
        assert x_flat.shape[2] == d_model, f"x_flat.shape[2]: {x_flat.shape[2]}, d_model: {d_model}"

        x_norm = self.norm(x_flat)
        x_mamba = self.mamba(x_norm)

        # 门控融合
        gate = tr.sigmoid(self.gate_proj(x_norm))   # [B, N, C]
        x_fused = gate * x_mamba + (1.0 - gate) * x_flat

        out = x_fused.reshape(B, n_tokens, *img_dims)
        return out

    @tr.amp.autocast('cuda', enabled=False)
    def forward(self, x):
        if x.dtype == tr.float16:
            x = x.type(tr.float32)

        if self.channel_token:
            out = self.forward_channel_token(x)
        else:
            out = self.forward_patch_token(x)

        return out

'''
class MambaLayer(nn.Module):
    def __init__(self, dim, d_state=16, d_conv=4, expand=2, channel_token=False):
        super().__init__()
        print(f"MambaLayer: dim: {dim}")
        self.dim = dim
        self.norm = nn.LayerNorm(dim)
        self.mamba = Mamba(
            d_model=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        self.channel_token = channel_token

    def forward_patch_token(self, x):
        B, d_model = x.shape[:2]
        assert d_model == self.dim
        n_tokens = x.shape[2:].numel()
        img_dims = x.shape[2:]
        x_flat = x.reshape(B, d_model, n_tokens).transpose(-1, -2)
        x_norm = self.norm(x_flat)
        x_mamba = self.mamba(x_norm)
        out = x_mamba.transpose(-1, -2).reshape(B, d_model, *img_dims)
        return out

    def forward_channel_token(self, x):
        B, n_tokens = x.shape[:2]
        d_model = x.shape[2:].numel()
        assert d_model == self.dim, f"d_model: {d_model}, self.dim: {self.dim}"
        img_dims = x.shape[2:]
        x_flat = x.flatten(2)
        assert x_flat.shape[2] == d_model, f"x_flat.shape[2]: {x_flat.shape[2]}, d_model: {d_model}"
        x_norm = self.norm(x_flat)
        x_mamba = self.mamba(x_norm)
        out = x_mamba.reshape(B, n_tokens, *img_dims)
        return out

    @tr.amp.autocast('cuda', enabled=False)
    def forward(self, x):
        if x.dtype == tr.float16:
            x = x.type(tr.float32)
        if self.channel_token:
            out = self.forward_channel_token(x)
        else:
            out = self.forward_patch_token(x)
        return out+x
'''

class DenseBlock1D(nn.Module):
    def __init__(self, in_channels, growth_rate, kernel_size, num_layers=2, dilation=1):
        super().__init__()
        self.num_layers = num_layers
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            self.layers.append(
                nn.Sequential(
                    nn.BatchNorm1d(in_channels + i * growth_rate),
                    nn.ReLU(),
                    nn.Conv1d(in_channels + i * growth_rate, growth_rate, kernel_size, dilation=dilation, padding="same"),
                    # nn.Dropout(dropout)
                )
            )
        self.conv1x1 = nn.Conv1d(in_channels + num_layers * growth_rate, in_channels, kernel_size=1)

    def forward(self, x):
        features = [x]
        for layer in self.layers:
            out = layer(tr.cat(features, dim=1))
            features.append(out)
        out = tr.cat(features, dim=1)
        out = self.conv1x1(out)
        return out

class DenseBlock2D(nn.Module):
    def __init__(self, in_channels, growth_rate, kernel_size, num_layers=4, dilation=1):
        super().__init__()
        self.num_layers = num_layers
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            self.layers.append(
                nn.Sequential(
                    nn.BatchNorm2d(in_channels + i * growth_rate),
                    nn.ReLU(),
                    nn.Conv2d(in_channels + i * growth_rate, growth_rate, kernel_size, dilation=dilation, padding="same"),
                )
            )
        self.conv1x1 = nn.Conv2d(in_channels + num_layers * growth_rate, in_channels, kernel_size=1)

    def forward(self, x):
        features = [x]
        for layer in self.layers:
            out = layer(tr.cat(features, dim=1))
            features.append(out)
        out = tr.cat(features, dim=1)
        out = self.conv1x1(out)
        return out

class ResidualBlock2D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5, dropout=0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, dilation=3, padding="same")
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, dilation=3, padding="same")
        self.bn2 = nn.BatchNorm2d(out_channels)
        #self.dropout2 = nn.Dropout(p=0.1)

        # 如果输入输出通道不同，需要一个1x1卷积调整
        if in_channels != out_channels:
            self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        identity = self.skip(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.conv2(out)
        out = self.bn2(out)
        #out = self.dropout2(out)
        out += identity
        out = self.relu(out)
        return out

class S_MCfold(nn.Module):
    def __init__(
        self,
        train_len=0,
        embedding_dim=4,
        device="cpu",
        negative_weight=0.1,
        lr=1e-4,
        loss_l1=0.01,
        loss_beta=0,
        scheduler="none",
        verbose=True,
        interaction_prior=False,
        output_th=0.5,
        **kwargs
    ):
        super().__init__()
        self.device = device
        self.class_weight = tr.tensor([negative_weight, 1.0]).float().to(device)
        self.loss_l1 = loss_l1
        self.loss_beta = loss_beta
        self.verbose = verbose
        self.config = kwargs
        self.output_th = output_th
        mid_ch = 1
        self.interaction_prior = interaction_prior
        # if interaction_prior != "none":
        #     mid_ch = 2

        self.build_graph(embedding_dim, mid_ch=mid_ch, **kwargs)

        # 门控网络：学习如何利用 prob_mat
        # self.prior_gate = nn.Sequential(
        #     nn.Conv2d(2, 1, kernel_size=1),  # 输入 y0 + prob_mat，输出 gate [0,1]
        #     nn.Sigmoid()
        # )

        self.optimizer = tr.optim.Adam(self.parameters(), lr=lr)

        self.scheduler_name = scheduler
        if scheduler == "plateau":
            self.scheduler = tr.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="max", patience=5, verbose=True
            )
        elif scheduler == "cycle":
            self.scheduler = tr.optim.lr_scheduler.OneCycleLR(
                self.optimizer, max_lr=lr, steps_per_epoch=train_len, epochs=self.config["max_epochs"]
            )
        else:
            self.scheduler = None

        self.to(device)

    def build_graph(
        self,
        embedding_dim,
        kernel=3,
        filters=32,
        num_layers=2,
        dilation_resnet1d=3,
        resnet_bottleneck_factor=0.25,
        mid_ch=1,
        rank=64,
        **kwargs
    ):
        pad = (kernel - 1) // 2
        self.use_restrictions = mid_ch != 1

        self.resnet1d = nn.Sequential(
            nn.Conv1d(embedding_dim, filters, kernel, padding="same"),
            nn.BatchNorm1d(filters),
            nn.ReLU(),
            DenseBlock1D(
                in_channels=filters,
                growth_rate=int(resnet_bottleneck_factor * filters),
                kernel_size=kernel,
                num_layers=num_layers + 2,
                dilation=dilation_resnet1d
            ),
            MambaLayer(filters, channel_token=False),
            CBAM1D(filters)
        )

        self.resnet1ddpcd = nn.Sequential(
            nn.Conv1d(10, filters, kernel, padding="same"),
            nn.BatchNorm1d(filters),
            nn.ReLU(),
            DenseBlock1D(
                in_channels=filters,
                growth_rate=int(resnet_bottleneck_factor * filters),
                kernel_size=kernel,
                num_layers=num_layers + 2,
                dilation=dilation_resnet1d
            ),
            MambaLayer(filters, channel_token=False),
            CBAM1D(filters)
        )

        self.convrank1 = nn.Conv1d(
            in_channels=filters,
            out_channels=rank,
            kernel_size=kernel,
            padding=pad,
            stride=1,
        )

        self.convrank2 = nn.Conv1d(
            in_channels=filters,
            out_channels=rank,
            kernel_size=kernel,
            padding=pad,
            stride=1,
        )

        #094
        # self.residual_cnn = nn.Sequential(
        #     ResidualBlock2D(19, 128),
        #     ResidualBlock2D(128, 19),
        #     MambaLayer(19, channel_token=False)
        # )

        self.residual_cnn = nn.Sequential(
            nn.Conv2d(in_channels=20, out_channels=32, kernel_size=7, padding="same"),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            ResidualBlock2D(32, 64),
            ResidualBlock2D(64, 128),
            MambaLayer(128, channel_token=False),
            CBAM2D(128),
            nn.Conv2d(128, 20, 1),
            nn.BatchNorm2d(20)
        )

        # self.residual_cnn = nn.Sequential(
        #     nn.Conv2d(in_channels=17, out_channels=64, kernel_size=7, padding="same"),
        #     ResidualBlock2D(64, 64),
        #     ResidualBlock2D(64, 17),
        #     MambaLayer(17, channel_token=False)
        # )

        # self.resnet2d = nn.Sequential(
        #     nn.Conv2d(in_channels=17, out_channels=32, kernel_size=7, padding="same"),
        #     DenseBlock2D(
        #         in_channels=32,
        #         growth_rate=8,
        #         kernel_size=5,
        #         num_layers=4,
        #         dilation=3),
        #     MambaLayer(32, channel_token=False)
        # )
        # self.conv2Dout = nn.Conv2d(
        #     in_channels=32,
        #     out_channels=17,
        #     kernel_size=5,
        #     padding="same",
        # )

    def forward(self, batch):
        x = batch["embedding"].to(self.device)
        ncpnd = batch["ncpnd_embedding"].to(self.device)  # NCPND 编码
        data_fcn=batch["data_fcn"].to(self.device)
        dpcp = batch["dpcp_embedding"].to(self.device)
        prob_mat = batch["interaction_prior"].to(self.device)

        # 拼接 embedding 和 ncpnd_embedding
        # x = tr.cat([x, ncpnd, dpcp], dim=1)  # 拼接在特征维度上
        #
        # batch_size = x.shape[0]
        # L = x.shape[2]

        y1 = self.resnet1d(x)
        ya = self.convrank1(y1)
        ya = tr.transpose(ya, -1, -2)
        yb = self.convrank2(y1)
        y = ya @ yb
        # y11 = tr.transpose(y, -1, -2)
        # y = (y + y11) / 2
        y0 = y.unsqueeze(1)

        y1_n = self.resnet1d(ncpnd)
        ya_n = self.convrank1(y1_n)
        ya_n = tr.transpose(ya_n, -1, -2)
        yb_n = self.convrank2(y1_n)
        y_n = ya_n @ yb_n
        # y_n1 = tr.transpose(y_n, -1, -2)
        # y_n = (y_n + y_n1) / 2
        y_n = y_n.unsqueeze(1)

        y1_d = self.resnet1ddpcd(dpcp)
        ya_d = self.convrank1(y1_d)
        ya_d = tr.transpose(ya_d, -1, -2)
        yb_d = self.convrank2(y1_d)
        y_d = ya_d @ yb_d
        # y_d1 = tr.transpose(y_d, -1, -2)
        # y_d = (y_d + y_d1) / 2
        y_d = y_d.unsqueeze(1)

        # y1 = self.resnet1d(x)
        # # y2 = self.resnet1d(ncpnd)
        # # y3 = tr.cat([y1,y2], dim=1)
        # ya = self.convrank1(y1)
        # ya = tr.transpose(ya, -1, -2)
        # yb = self.convrank2(y1)

        # y2=self.resnet1d(ncpnd)

        # # pair_feat = ya.unsqueeze(-1) * yb.unsqueeze(-2)
        #
        # y = ya @ yb
        # # yt = tr.transpose(y, -1, -2)
        # # y = (y + yt) / 2
        # #y0 = y.view(-1, L, L)
        # y0 = y.unsqueeze(1)
        prob_mat = prob_mat.unsqueeze(1)
        # gate_input = tr.cat([y0, prob_mat], dim=1)  # [B,2,L,L]
        # gate = self.prior_gate(gate_input)  # [B,1,L,L] 0~1
        # y_fused = gate * y0 + (1 - gate) * prob_mat

        # 3. 拼接 data_fcn
        # y2 = tr.cat([y_fused, data_fcn], dim=1)
        y2 = tr.cat([y0, y_n, y_d, data_fcn, prob_mat], dim=1)  # 拼接在特征维度上
        # y2 = tr.cat([y0, prob_mat], dim=1)
        res_out = self.residual_cnn(y2)
        # y3 = self.resnet2d(y2)
        # y3 = self.conv2Dout(tr.relu(y3)).squeeze(1)

        # if self.interaction_prior != "none":
        #     prob_mat = batch["interaction_prior"].to(self.device)
        #     y2 = tr.zeros([batch_size, 2, L, L]).to(self.device)
        #     y2[:, 0, :, :] = y0
        #     y2[:, 1, :, :] = prob_mat
        # else:
        #     y2 = y0.unsqueeze(1)

        return res_out

    def loss_func(self, yhat, y):
        y = y.view(y.shape[0], -1)
        yhat= yhat
        yhat = yhat.view(yhat.shape[0], -1)
        l1_loss = tr.mean(tr.relu(yhat[y != -1]))
        yhat = yhat.unsqueeze(1)
        yhat = tr.cat((-yhat, yhat), dim=1)
        error_loss = cross_entropy(yhat, y, ignore_index=-1, weight=self.class_weight)
        loss = error_loss  + self.loss_l1 * l1_loss
        return loss




