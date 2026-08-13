import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import sys


# ===================================================================
# 修改：将原先的 nconv 改为 gat_conv (GAT的卷积核)
# ===================================================================
class gat_conv(nn.Module):
    def __init__(self, c_in, alpha=0.2):
        super(gat_conv, self).__init__()
        # 使用 1x1 卷积作为特征映射，计算 self-attention 时的 query 和 key
        self.a1 = nn.Conv2d(c_in, 1, kernel_size=(1, 1))
        self.a2 = nn.Conv2d(c_in, 1, kernel_size=(1, 1))
        self.leakyrelu = nn.LeakyReLU(alpha)

    def forward(self, x, A):
        # x.shape: (N, C, V, L)
        # A.shape: (N, L, V, W) 即 (batch, seq_len, node, node)

        # 1. 计算注意力机制的分数 (Attention Scores)
        f_1 = self.a1(x).permute(0, 3, 2, 1)  # (N, C, V, L) -> (N, 1, V, L) -> (N, L, V, 1)
        f_2 = self.a2(x).permute(0, 3, 1, 2)  # (N, C, V, L) -> (N, 1, V, L) -> (N, L, 1, V/W)

        # 广播机制相加，得到所有节点对的特征组合 e_{ij}
        e = self.leakyrelu(f_1 + f_2)  # shape: (N, L, V, W)

        # 2. 拓扑掩码 (Masking)：利用原本提供的图结构A，只对有连接的边计算注意力
        zero_vec = -1e10 * torch.ones_like(e)
        # 认为A中非零(或大于极小值)的地方是有边的
        attention = torch.where(A > 1e-6, e, zero_vec)

        # 3. 归一化注意力权重
        attention = F.softmax(attention, dim=-1)

        # 4. 图信号聚合：用计算得到的 attention 替代原先的邻接矩阵 A
        # \sum_{n,l,v} x_{ncvl} * attention_{nlvw} = o_{ncwl}
        x_out = torch.einsum('ncvl,nlvw->ncwl', (x, attention))
        return x_out.contiguous()


class linear(nn.Module):
    def __init__(self, c_in, c_out):  # c_in: in_channels; c_out:out_channels
        super(linear, self).__init__()
        self.mlp = torch.nn.Conv2d(c_in, c_out, kernel_size=(1, 1), padding=(0, 0), stride=(1, 1), bias=True)

    def forward(self, x):
        return self.mlp(x)


# ===================================================================
# 修改：将 gcn 替换为 gat，保留了原先的阶数(order)累加逻辑
# ===================================================================
class gat(nn.Module):
    def __init__(self, c_in, c_out, dropout, support_len=3, order=2, alpha=0.2):
        super(gat, self).__init__()
        self.gat_conv = gat_conv(c_in, alpha)
        # 若x.shape=(n,c,v,l),则这里拼接后的通道数就是 c_in = (order*support_len+1)*c_in
        c_in_mlp = (order * support_len + 1) * c_in
        self.mlp = linear(c_in_mlp, c_out)
        self.dropout = dropout
        self.order = order  # order即式子中的K

    def forward(self, x, supports_list):  # x: 图信号
        out = [x]

        # 遍历每种不同的图结构 (向前、向后、自适应等)
        for a in supports_list:
            x1 = self.gat_conv(x, a)
            out.append(x1)
            for k in range(2, self.order + 1):
                x2 = self.gat_conv(x1, a)
                out.append(x2)
                x1 = x2

        h = torch.cat(out, dim=1)  # 沿通道维(dim=1)进行拼接
        h = self.mlp(h)  # 线性层降维整合所有阶的注意力特征
        h = F.dropout(h, self.dropout, training=self.training)
        return h


# ===================================================================
# 新增：交叉注意力模块 (Cross-Attention Module)
# ===================================================================
class CrossAttention(nn.Module):
    """
    Cross-Attention a.k.a. Decoder-Encoder Attention
    - Query: from a source tensor (e.g., node features 'x')
    - Key & Value: from a context tensor (e.g., global context 'context')
    """

    def __init__(self, query_dim, context_dim, embed_dim, num_heads):
        super(CrossAttention, self).__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.embed_dim = embed_dim

        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim must be divisible by num_heads (got `embed_dim`: {embed_dim} and `num_heads`: {num_heads})."
            )

        self.to_q = nn.Conv2d(query_dim, embed_dim, kernel_size=1, bias=False)
        self.to_k = nn.Conv1d(context_dim, embed_dim, kernel_size=1, bias=False)
        self.to_v = nn.Conv1d(context_dim, embed_dim, kernel_size=1, bias=False)
        self.to_out = nn.Conv2d(embed_dim, query_dim, kernel_size=1)
        self.scale_factor = self.head_dim ** -0.5
        self._init_weights()

    def _init_weights(self):
        for m in [self.to_q, self.to_k, self.to_v, self.to_out]:
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x, context, mask=None):
        B, _, N, L_x = x.shape
        _, _, L_ctx = context.shape
        H = self.num_heads

        q = self.to_q(x)
        k = self.to_k(context)
        v = self.to_v(context)

        # 为k和v增加一个伪节点维度(dim=2)，使其能够与q广播
        k = k.unsqueeze(2)  # Shape: (B, embed_dim, 1, L_ctx)
        v = v.unsqueeze(2)  # Shape: (B, embed_dim, 1, L_ctx)

        # 拆分多头
        q = q.view(B, H, self.head_dim, N, L_x).permute(0, 1, 3, 4, 2)  # (B, H, N, L_x, head_dim)
        k = k.view(B, H, self.head_dim, 1, L_ctx).permute(0, 1, 3, 4, 2)  # (B, H, 1, L_ctx, head_dim)
        v = v.view(B, H, self.head_dim, 1, L_ctx).permute(0, 1, 3, 4, 2)  # (B, H, 1, L_ctx, head_dim)

        # 计算注意力分数
        attention_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale_factor
        if mask is not None:
            # unsqueeze(-1) -> (B, 1, N, 1, 1), 以便广播
            expanded_mask = mask.unsqueeze(-1)
            attention_scores = attention_scores.masked_fill(expanded_mask == 0, -1e10)

        # 应用softmax得到注意力权重
        attention_weights = F.softmax(F.leaky_relu(attention_scores), dim=-1)

        # 使用注意力权重对V进行加权求和
        weighted_v = torch.matmul(attention_weights, v)

        # 合并多头
        weighted_v = weighted_v.permute(0, 2, 3, 1, 4).contiguous()
        weighted_v = weighted_v.view(B, N, L_x, self.embed_dim).permute(0, 3, 1, 2)

        # 通过最终的线性层
        output = self.to_out(weighted_v)

        return output


class gwnet(nn.Module):
    # device: 训练设备
    # num_nodes: 节点数
    # predict_type: 'activity' 'churn'
    # context_combine_mode='add'/'linear' context与x结合的方式，直接相加或通过一个卷积层/线性层
    # context_accumulate: 对context进行TCN卷积时是否每层结果相加，默认为False
    # multi_head_mode: multi-head attention合并方式：concat/average
    # attention_activation: leaky_relu / tanh /relu
    def __init__(self, device, dropout=0.3, supports_len=2, gcn_bool=True, addaptadj=False, aptinit=None,
                 in_dim=8, out_dim=18, residual_channels=32, dilation_channels=32, skip_channels=256, end_channels=512,
                 kernel_size=2, blocks=4, layers=2, predict_type='activity', end_conv_count=2, use_gate=True,
                 dilation_multiplier=2, random_walk_order=2, context_dim=4, context_use_gate=True,
                 context_combine_mode='liner', context_accumulate=False, num_attention_head=3,
                 multi_head_mode='concat', bn_after_combine=False, attention_activation='leaky_relu',
                 use_context=True, use_attention=True, attention_type="attention"):
        super(gwnet, self).__init__()
        self.dropout = dropout
        self.blocks = blocks  # 块数，一个块有多个layers
        self.layers = layers  # 层数
        self.gcn_bool = gcn_bool  # 是否使用图卷积结构(此变量名保留未变，实际内部调用的是GAT)
        self.addaptadj = addaptadj  # 是否使用自适应邻接矩阵
        self.predict_type = predict_type

        self.use_context = use_context
        self.use_attention = use_attention

        self.num_attention_head = num_attention_head
        if multi_head_mode == 'average':
            self.multi_head_mode = 'average'
        else:
            self.multi_head_mode = 'concat'
        self.bn_after_combine = bn_after_combine
        self.attention_activation = attention_activation

        self.attention_type = attention_type
        self.attention_embed_dim = residual_channels
        self.num_attention_head = num_attention_head

        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.residual_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.bn = nn.ModuleList()
        self.gconv = nn.ModuleList()  # 存放GAT层

        self.context_filter_convs = nn.ModuleList()
        self.context_gate_convs = nn.ModuleList()
        self.context_use_gate = context_use_gate
        self.combine_bn = nn.ModuleList()

        self.context_combine_mode = context_combine_mode
        self.context_linear = nn.ModuleList()
        self.combine_linear = nn.ModuleList()
        self.context_accumulate = context_accumulate
        self.context_bn = nn.ModuleList()

        if self.use_context:
            self.start_conv = nn.Conv2d(in_channels=in_dim,
                                        out_channels=residual_channels,
                                        kernel_size=(1, 1))
        else:
            self.start_conv = nn.Conv2d(in_channels=in_dim + context_dim,
                                        out_channels=residual_channels,
                                        kernel_size=(1, 1))
        receptive_field = 1

        self.supports_len = supports_len
        self.random_walk_order = random_walk_order
        if end_conv_count == 1:
            self.end_conv_count = end_conv_count
        else:
            self.end_conv_count = 2
        self.use_gate = use_gate

        for b in range(blocks):
            additional_scope = kernel_size - 1
            new_dilation = 1
            for i in range(layers):
                self.filter_convs.append(nn.Conv2d(in_channels=residual_channels,
                                                   out_channels=dilation_channels,
                                                   kernel_size=(1, kernel_size), dilation=new_dilation))

                self.gate_convs.append(nn.Conv2d(in_channels=residual_channels,
                                                 out_channels=dilation_channels,
                                                 kernel_size=(1, kernel_size), dilation=new_dilation))

                if self.use_context:
                    self.context_filter_convs.append(nn.Conv1d(in_channels=context_dim,
                                                               out_channels=context_dim,
                                                               kernel_size=kernel_size, dilation=new_dilation))

                    self.context_gate_convs.append(nn.Conv1d(in_channels=context_dim,
                                                             out_channels=context_dim,
                                                             kernel_size=kernel_size, dilation=new_dilation))

                self.residual_convs.append(nn.Conv2d(in_channels=dilation_channels,
                                                     out_channels=residual_channels,
                                                     kernel_size=(1, 1)))

                self.skip_convs.append(nn.Conv2d(in_channels=dilation_channels,
                                                 out_channels=skip_channels,
                                                 kernel_size=(1, 1)))
                self.bn.append(nn.BatchNorm2d(residual_channels))

                if self.use_context:
                    if self.multi_head_mode == 'average':
                        self.context_linear.append(linear(context_dim, residual_channels))
                    else:
                        self.context_linear.append(linear(context_dim * self.num_attention_head, residual_channels))
                    self.combine_linear.append(linear(residual_channels * 2, residual_channels))
                    self.context_bn.append(nn.BatchNorm1d(context_dim))
                    self.combine_bn.append(nn.BatchNorm2d(residual_channels))

                new_dilation *= dilation_multiplier
                receptive_field += additional_scope
                additional_scope *= dilation_multiplier

                if self.gcn_bool:
                    # =========================================================
                    # 修改处：这里将原本调用的 gcn 替换为上面新写的 gat
                    # =========================================================
                    self.gconv.append(gat(dilation_channels, residual_channels, dropout, support_len=self.supports_len,
                                          order=self.random_walk_order))

        self.end_conv_1 = nn.Conv2d(in_channels=skip_channels,
                                    out_channels=end_channels,
                                    kernel_size=(1, 1),
                                    bias=True)

        self.end_conv_2 = nn.Conv2d(in_channels=end_channels,
                                    out_channels=out_dim,
                                    kernel_size=(1, 1),
                                    bias=True)

        self.end_conv = nn.Conv2d(in_channels=skip_channels,
                                  out_channels=out_dim,
                                  kernel_size=(1, 1),
                                  bias=True)

        self.receptive_field = receptive_field
        print('receptive_field:', receptive_field, 'num_blocks:', blocks)

        if self.use_context:
            self.attns = nn.ModuleList()
            if self.attention_type == 'attention':
                for _ in range(self.num_attention_head):
                    self.attns.append(linear((residual_channels + context_dim) * self.receptive_field, context_dim))
            elif self.attention_type == 'cross_attention':
                self.attns = CrossAttention(
                    query_dim=residual_channels,
                    context_dim=context_dim,
                    embed_dim=self.attention_embed_dim,
                    num_heads=self.num_attention_head
                )

    def forward(self, input, context, supports, mask):
        if supports == None:
            supports = []
        in_len = input.size(3)
        if in_len < self.receptive_field:
            x = nn.functional.pad(input, (self.receptive_field - in_len, 0, 0, 0))
            context = nn.functional.pad(context, (self.receptive_field - in_len, 0, 0, 0))
            for i in range(len(supports)):
                supports[i] = nn.functional.pad(supports[i], (0, 0, 0, 0, self.receptive_field - in_len, 0))
        else:
            x = input

        x = self.start_conv(x)

        skip = 0

        new_supports = None
        if self.gcn_bool and self.addaptadj and supports is not None:
            adp = F.softmax(F.relu(torch.mm(self.nodevec1, self.nodevec2)), dim=1)
            new_supports = supports + [adp]

        attention_list = []
        weighted_context = None
        if self.use_context:
            xc = torch.cat((x, torch.unsqueeze(context, 2).repeat(1, 1, x.size(2), 1)), dim=1)
            batch_size = xc.size(0)
            num_nodes = xc.size(2)
            xc = xc.transpose(2, 3).reshape(shape=(batch_size, -1, num_nodes, 1))

            if self.attention_type == 'attention':
                for h in range(self.num_attention_head):
                    if self.attention_activation == 'relu':
                        energy = F.relu(self.attns[h](xc))
                    elif self.attention_activation == 'tanh':
                        energy = torch.tanh(self.attns[h](xc))
                    elif self.attention_activation == 'tanh+leaky_relu':
                        energy = F.leaky_relu(torch.tanh(self.attns[h](xc)))
                    else:  # leaky_relu
                        energy = F.leaky_relu(self.attns[h](xc))

                    new_mask = mask.repeat(1, energy.size(1), 1, energy.size(3))
                    energy = energy.masked_fill(new_mask == 0, -1e10)

                    if not self.use_attention:
                        energy = torch.ones_like(energy)

                    attention = F.softmax(energy, dim=2)
                    attention_list.append(attention)
            elif self.attention_type == 'cross_attention':
                weighted_context = self.attns(x, context, mask)
        else:
            context = context.unsqueeze(2).repeat(1, 1, x.size(2), 1)
            x = torch.cat((x, context), dim=1)
            self.use_context = False

        for i in range(self.blocks * self.layers):

            if self.use_context and self.use_attention:
                if self.attention_type == 'cross_attention':
                    current_seq_len = x.size(3)
                    sliced_context = weighted_context[:, :, :, -current_seq_len:]
                    x = x + sliced_context

                elif self.attention_type == 'attention':
                    if self.multi_head_mode == 'concat':
                        weighted_context = []
                        for attention in attention_list:
                            tmp_weighted_context = attention.repeat(1, 1, 1, x.size(3)) * \
                                                   torch.unsqueeze(context, 2).repeat(1, 1, x.size(2), 1)
                            weighted_context.append(tmp_weighted_context)
                        weighted_context = torch.cat(weighted_context, dim=1)
                    else:
                        weighted_context = attention_list[0].repeat(1, 1, 1, x.size(3)) * \
                                           torch.unsqueeze(context, 2).repeat(1, 1, x.size(2), 1)
                        for a in range(1, self.num_attention_head):
                            weighted_context += attention_list[a].repeat(1, 1, 1, x.size(3)) * \
                                                torch.unsqueeze(context, 2).repeat(1, 1, x.size(2), 1)
                        weighted_context = weighted_context / self.num_attention_head

                    weighted_context = self.context_linear[i](weighted_context)

                    if self.context_combine_mode == 'linear':
                        x = self.combine_linear[i](torch.cat((x, weighted_context), dim=1))
                    else:
                        x = x + weighted_context
                    if self.bn_after_combine:
                        x = self.combine_bn[i](x)

            residual = x
            context_residual = context

            if self.use_context:
                context_filter = self.context_filter_convs[i](context_residual)
                context_filter = torch.tanh(context_filter)
                if self.context_use_gate:
                    context_gate = self.context_gate_convs[i](context_residual)
                    context_gate = torch.sigmoid(context_gate)
                    context = context_filter * context_gate
                else:
                    context = context_filter

                if self.context_accumulate:
                    context = context + context_residual[:, :, -context.size(2):]
                    context = self.context_bn[i](context)

            filter = self.filter_convs[i](residual)
            filter = torch.tanh(filter)
            if self.use_gate:
                gate = self.gate_convs[i](residual)
                gate = torch.sigmoid(gate)
                x = filter * gate
            else:
                x = filter

            s = x
            s = self.skip_convs[i](s)
            try:
                skip = skip[:, :, :, -s.size(3):]
            except:
                skip = 0
            skip = s + skip

            for j in range(len(supports)):
                supports[j] = supports[j][:, -x.size(3):, :, :]

            # GCN/GAT
            if self.gcn_bool and supports is not None:
                if self.addaptadj:
                    x = self.gconv[i](x, new_supports)
                else:
                    x = self.gconv[i](x, supports)
            else:
                x = self.residual_convs[i](x)

            x = x + residual[:, :, :, -x.size(3):]
            x = self.bn[i](x)

        x = F.relu(skip)
        if self.end_conv_count == 1:
            x = self.end_conv(x)
        else:
            x = F.relu(self.end_conv_1(x))
            x = self.end_conv_2(x)
        if self.predict_type == 'churn':
            x = torch.sigmoid(x)
        return x