import numpy as np
import torch
import math
import torch.nn as nn
import torch as tr
import torch.nn.functional as F
import dgl
from mamba_ssm import Mamba
from .gcn_layer import GCNLayer, ConvReadoutLayer, GNNPoolLayer, WeightCrossLayer
#from mlp_readout_layer import MLPReadout
from .conv_layer import ConvLayer, MAXPoolLayer
from torch.nn.functional import cross_entropy

class GCNFoldNet(nn.Module):
    def __init__(
        self,
        d,
        L,
        net_params,
        train_len=0,
        negative_weight=0.1,
        device="cpu",
        verbose=True,
        loss_l1=0.01,
        scheduler="none",
        lr=1e-4,
    ):
        super().__init__()
        in_dim = net_params['in_dim']
        hidden_dim = net_params['hidden_dim']
        out_dim = net_params['out_dim']
        in_feat_dropout = net_params['in_feat_dropout']
        dropout = net_params['dropout']
        self.verbose = verbose
        self.loss_l1 = loss_l1
        self.device = device
        self.class_weight = tr.tensor([negative_weight, 1.0]).float().to(device)

        self.d = d
        self.L = L
        self.device = net_params['device']
        self.n_layers = net_params['L']
        self.readout = net_params['readout']
        self.batch_norm = net_params['batch_norm']
        self.residual = net_params['residual']
        self.pre_gnn, self.pre_cnn = None, None
        self.base_weight = None
        self.node_weight = None
        self.sequence = None
        self.filter_out = None

        window_size = 600
        conv_kernel1, conv_kernel2 = [9, 4], [9, 1]
        conv_padding, conv_stride = [conv_kernel1[0] // 2, 0], 1
        pooling_kernel = [3, 1]
        pooling_padding, pooling_stride = [pooling_kernel[0] // 2, 0], 2

        width_o1 = math.ceil((window_size - conv_kernel1[0] + 2 * conv_padding[0] + 1) / conv_stride)
        width_o1 = math.ceil((width_o1 - pooling_kernel[0] + 2 * pooling_padding[0] + 1) / pooling_stride)
        width_o2 = math.ceil((width_o1 - conv_kernel2[0] + 2 * conv_padding[0] + 1) / conv_stride)
        width_o2 = math.ceil((width_o2 - pooling_kernel[0] + 2 * pooling_padding[0] + 1) / pooling_stride)

        # GNN start
        self.embedding_h = nn.Linear(in_dim, hidden_dim)
        self.embedding_hg = nn.Linear(1, d)
        self.in_feat_dropout = nn.Dropout(in_feat_dropout)

        self.layers_gnn = nn.ModuleList()
        self.layers_gnn.append(
            GCNLayer(hidden_dim, hidden_dim, F.leaky_relu, dropout, self.batch_norm, self.residual)
        )
        for _ in range(self.n_layers * 2 - 2):
            self.layers_gnn.append(
                GCNLayer(hidden_dim, hidden_dim, F.leaky_relu, dropout, self.batch_norm, self.residual)
            )
        self.layers_gnn.append(
            GCNLayer(hidden_dim, out_dim, F.leaky_relu, dropout, self.batch_norm, self.residual)
        )
        # GNN end

        # CNN start
        self.conv_readout_layer = ConvReadoutLayer(self.readout)
        self.layers_cnn = nn.ModuleList()
        self.layers_cnn.append(
            ConvLayer(1, 32, conv_kernel1, F.leaky_relu, self.batch_norm, residual=False, padding=conv_padding)
        )

        # 只保留图分支后，matrix_rep 输入通道为 d，因此二维配对特征通道为 2*d
        self.conv_test_1 = nn.Conv2d(in_channels=2 * d, out_channels=d, kernel_size=1)
        self.bn_conv_1 = nn.BatchNorm2d(d)
        self.conv_test_2 = nn.Conv2d(in_channels=d, out_channels=d, kernel_size=1)
        self.bn_conv_2 = nn.BatchNorm2d(d)
        # self.conv_test_3 = nn.Conv2d(in_channels=d, out_channels=1, kernel_size=1)

        # self.batchnorm_weight = nn.BatchNorm1d(window_size)
        # self.bn1 = nn.BatchNorm1d(d)
        self.batchnorm_weight = None

        # 去掉序列分支后，仅对图分支特征 hg 做 Mamba 建模，通道数为 d
        # self.mamba_encoder = nn.ModuleList([
        #     MambaLayer(d, d_state=16, d_conv=4, expand=2, channel_token=False)
        #     for _ in range(1)
        # ])
        #
        # self.atten = CBAM2D(d)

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

    def forward(self, g, h, e, seq, state):
        #print("g.batch_num_nodes() =", g.batch_num_nodes())
        batch_size = len(g.batch_num_nodes())
        window_size = g.batch_num_nodes()[0]
        similar_loss = 0
        gcn_layers = 4
        cnn_node_weight = 0
        weight2gnn_list = []
        weight2cnn_list = []

        h2 = self._graph2feature(g)
        #print("after _graph2feature, h2.shape =", h2.shape)
        self.sequence = h2
        h2 = h2.to(self.device)

        h1 = self.embedding_h(h)
        #print(h1.shape)
        h1 = self.in_feat_dropout(h1)
        #print("after embedding_h, h1.shape =", h1.shape)

        # g = dgl.remove_self_loop(g)
        # g = dgl.add_self_loop(g)

        # GNN
        for i in range(gcn_layers):
            h1 = self.layers_gnn[i](g, h1)

        # print("after GNN, h1.shape =", h1.shape)
        # print("g.batch_num_nodes() =", g.batch_num_nodes())

        # CNN
        h2 = self.layers_cnn[0](h2)
        #print("after CNN, h2.shape =", h2.shape)

        self.filter_out = h2
        cnn_node_weight = torch.mean(h2, dim=1).squeeze(-1)
        #print("cnn_node_weight.shape =", cnn_node_weight.shape)

        # self.base_weight = self.batchnorm_weight(cnn_node_weight)
        # cnn_node_weight = torch.sigmoid(self.batchnorm_weight(cnn_node_weight))
        norm_weight = (cnn_node_weight - cnn_node_weight.mean(dim=1, keepdim=True)) / (
                cnn_node_weight.std(dim=1, keepdim=True) + 1e-6
        )
        self.base_weight = norm_weight
        cnn_node_weight = torch.sigmoid(norm_weight)

        g.ndata['h'] = h1

        hg = self.conv_readout_layer(g, h1)
        #print("raw hg.shape =", hg.shape)
        # print("weight for mul shape =", cnn_node_weight.unsqueeze(1).unsqueeze(-1).shape)

        if hg.size(2) != cnn_node_weight.size(1):
            cnn_node_weight = F.interpolate(
                cnn_node_weight.unsqueeze(1),   # [B, 1, L]
                size=hg.size(2),
                mode='linear',
                align_corners=False
            ).squeeze(1)

        hg = torch.mul(hg, cnn_node_weight.unsqueeze(1).unsqueeze(-1))
        #print("after mul, hg.shape =", hg.shape)

        hg = self.embedding_hg(hg)
        #print("after embedding_hg, hg.shape =", hg.shape)

        hg = self.in_feat_dropout(hg)
        hg = torch.mean(hg, dim=1)
        #print("after mean, hg.shape =", hg.shape)

        hg = hg.permute(0, 2, 1)
        #print("after permute, hg.shape =", hg.shape)

        # 去掉序列分支后，直接对图分支特征 hg 做 Mamba 建模
        # fused = hg
        #print("fused shape =", fused.shape)

        # for mamba_block in self.mamba_encoder:
        #     fused = mamba_block(fused)

        seq_mat = self.matrix_rep(hg)
        #print("seq_mat shape =", seq_mat.shape)
        infor = seq_mat
        #
        # # contact = F.relu(self.bn_conv_1(self.conv_test_1(infor)))
        # # contact = F.relu(self.bn_conv_2(self.conv_test_2(contact)))
        # # contact = self.conv_test_3(contact)
        # #
        # # contact = contact.view(-1, self.L, self.L)
        # # contact = (contact + torch.transpose(contact, -1, -2)) / 2
        # #
        # # return fused, contact.view(-1, self.L, self.L)
        contact = F.relu(self.bn_conv_1(self.conv_test_1(infor)))
        #contact = F.relu(self.bn_conv_2(self.conv_test_2(contact)))
        contact = self.bn_conv_2(self.conv_test_2(contact))

        # for mamba_block in self.mamba_encoder:
        #    contact = mamba_block(contact)
        # contact = self.atten(contact)


        # contact = self.conv_test_3(contact)  # [B, 1, L, L]
        # #print("contact raw shape =", contact.shape)
        #
        # # 强制检查输出通道必须为 1，避免把通道维错误并入 batch 维
        # # assert contact.dim() == 4, f"contact.dim() should be 4, got {contact.dim()}"
        # # assert contact.size(1) == 1, f"contact channel should be 1, got {contact.size(1)}"
        #
        # contact = contact.squeeze(1)  # [B, L, L]
        # contact = (contact + contact.transpose(-1, -2)) / 2

        return contact

    def matrix_rep(self, x):
        x = x.permute(0, 2, 1)
        L = x.shape[1]
        x2 = x
        x = x.unsqueeze(1)
        x2 = x2.unsqueeze(2)
        x = x.repeat(1, L, 1, 1)
        x2 = x2.repeat(1, 1, L, 1)
        mat = torch.cat([x, x2], -1)

        mat_tril = torch.tril(mat.permute(0, -1, 1, 2))
        mat_diag = mat_tril - torch.tril(mat.permute(0, -1, 1, 2), diagonal=-1)
        mat = mat_tril + torch.transpose(mat_tril, -2, -1) - mat_diag

        return mat

    def _graph2feature(self, g):
        feat = g.ndata['feat']
        start, first_flag = 0, 0
        for batch_num in g.batch_num_nodes():
            if first_flag == 0:
                output = torch.transpose(feat[start: start + batch_num], 1, 0).unsqueeze(0)
                first_flag = 1
            else:
                output = torch.cat(
                    [output, torch.transpose(feat[start: start + batch_num], 1, 0).unsqueeze(0)],
                    dim=0
                )
            start += batch_num
        output = torch.transpose(output, 1, 2)
        output = output.unsqueeze(1)
        return output

    # def _graph2feature(self, g):
    #     feat = g.ndata['feat']  # [sum(Ni), 4]
    #     node_counts = g.batch_num_nodes().detach().cpu().tolist()
    #     max_nodes = max(node_counts)
    #
    #     chunks = torch.split(feat, node_counts, dim=0)  # 每个 chunk: [Ni, 4]
    #     padded = []
    #
    #     for x in chunks:
    #         if x.size(0) < max_nodes:
    #             x = F.pad(x, (0, 0, 0, max_nodes - x.size(0)))  # 行方向补 0
    #         padded.append(x)
    #
    #     output = torch.stack(padded, dim=0)  # [B, max_nodes, 4]
    #     output = output.unsqueeze(1)  # [B, 1, max_nodes, 4]
    #     return output

    # def loss_func(self, yhat, y):
    #     y = y.view(y.shape[0], -1)
    #     yhat= yhat
    #     yhat = yhat.view(yhat.shape[0], -1)
    #     l1_loss = tr.mean(tr.relu(yhat[y != -1]))
    #     yhat = yhat.unsqueeze(1)
    #     yhat = tr.cat((-yhat, yhat), dim=1)
    #     error_loss = cross_entropy(yhat, y, ignore_index=-1, weight=self.class_weight)
    #     loss = error_loss  + self.loss_l1 * l1_loss
    #     return loss
    # def loss_func(self, yhat, y, lengths):
    #     """
    #     yhat:    [B, 600, 600] 或 [B, Lmax, Lmax]
    #     y:       [B, 600, 600] 或 [B, Lmax, Lmax]
    #     lengths: list[int]，每个样本的真实长度
    #     """
    #     B = y.shape[0]
    #
    #     per_sample_loss = []
    #     per_sample_l1 = []
    #
    #     for b in range(B):
    #         L = int(lengths[b])
    #
    #         # 只取真实长度区域
    #         y_b = y[b, :L, :L].contiguous().view(-1)  # [L*L]
    #         yhat_b = yhat[b, :L, :L].contiguous().view(-1)  # [L*L]
    #
    #         # print(L)
    #         # print(y_b.shape)
    #         # print(yhat_b.shape)
    #         # 单通道 score -> 二分类 logits
    #         # [L*L] -> [1, 2, L*L]
    #         logits_b = torch.stack([-yhat_b, yhat_b], dim=0).unsqueeze(0)
    #         target_b = y_b.unsqueeze(0)  # [1, L*L]
    #
    #         ce_b = F.cross_entropy(
    #             logits_b,
    #             target_b,
    #             reduction="mean"
    #         )
    #
    #         l1_b = F.relu(yhat_b).mean()
    #
    #         per_sample_loss.append(ce_b)
    #         per_sample_l1.append(l1_b)
    #
    #     error_loss = torch.stack(per_sample_loss).mean()
    #     l1_loss = torch.stack(per_sample_l1).mean()
    #
    #     return error_loss + self.loss_l1 * l1_loss

    def loss_func(self, yhat, y, lengths):
        """
        yhat:    [B, Lmax, Lmax]
        y:       [B, Lmax, Lmax]
        lengths: 每个样本的真实长度
        """
        per_sample_error = []
        per_sample_l1 = []

        B = y.shape[0]

        for b in range(B):
            L = int(lengths[b]) if not torch.is_tensor(lengths[b]) else int(lengths[b].item())

            # 只取真实长度区域
            y_b = y[b, :L, :L].contiguous().view(1, -1).long()     # [1, L*L]
            yhat_b = yhat[b, :L, :L].contiguous().view(1, -1)      # [1, L*L]

            # L1 正则
            l1_b = torch.mean(torch.relu(yhat_b))

            # 按你旧版本方式，手动构造二分类 logits
            # [1, L*L] -> [1, 2, L*L]
            yhat_b = yhat_b.unsqueeze(1)                           # [1, 1, L*L]
            yhat_b = torch.cat((-yhat_b, yhat_b), dim=1)          # [1, 2, L*L]

            # 交叉熵
            error_b = F.cross_entropy(
                yhat_b,
                y_b,
                weight=self.class_weight
            )

            per_sample_error.append(error_b)
            per_sample_l1.append(l1_b)

        error_loss = torch.stack(per_sample_error).mean()
        l1_loss = torch.stack(per_sample_l1).mean()

        loss = error_loss + self.loss_l1 * l1_loss
        return loss