import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import sys

# Import the channel attention module


class nconv(nn.Module):
    def __init__(self):
        super(nconv, self).__init__()

    def forward(self, x, A):
        x = torch.einsum('ncvl,nlvw->ncwl', (x, A))
        return x.contiguous()


class linear(nn.Module):
    def __init__(self, c_in, c_out):
        super(linear, self).__init__()
        self.mlp = torch.nn.Conv2d(c_in, c_out, kernel_size=(1, 1), padding=(0, 0), stride=(1, 1), bias=True)

    def forward(self, x):
        return self.mlp(x)


class gcn(nn.Module):
    def __init__(self, c_in, c_out, dropout, support_len=3, order=2):
        super(gcn, self).__init__()
        self.nconv = nconv()
        c_in = (order * support_len + 1) * c_in
        self.mlp = linear(c_in, c_out)
        self.dropout = dropout
        self.order = order

    def forward(self, x, supports_list):
        out = [x]
        for a in supports_list:
            x1 = self.nconv(x, a)
            out.append(x1)
            for k in range(2, self.order + 1):
                x2 = self.nconv(x1, a)
                out.append(x2)
                x1 = x2

        h = torch.cat(out, dim=1)
        h = self.mlp(h)
        h = F.dropout(h, self.dropout, training=self.training)
        return h


import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """
    Channel attention module that applies attention weights to channels
    to emphasize important features when fusing multi-source information.
    """

    def __init__(self, in_channels, reduction_ratio=16):
        super(ChannelAttention, self).__init__()
        # Ensure reduction_ratio doesn't reduce channels to zero
        reduction_channels = max(in_channels // reduction_ratio, 1)

        # Squeeze and Excitation with shared MLP
        self.avg_pool = nn.AdaptiveAvgPool2d(1)  # Global average pooling
        self.max_pool = nn.AdaptiveMaxPool2d(1)  # Global max pooling

        # Shared MLP
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, reduction_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduction_channels, in_channels, kernel_size=1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Apply average pooling and MLP
        avg_out = self.fc(self.avg_pool(x))
        # Apply max pooling and MLP
        max_out = self.fc(self.max_pool(x))
        # Combine and apply sigmoid to get attention weights
        attention = self.sigmoid(avg_out + max_out)
        # Apply attention weights to input
        return x * attention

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


import torch
import torch.nn as nn
import torch.nn.functional as F


class ContextFusionChannelAttention(nn.Module):
    """
    使用通道注意力机制控制context如何融入input的模块
    - 为context生成通道权重
    - 使用这些权重引导context融入input
    """

    def __init__(self, in_channels, context_channels, reduction_ratio=16):
        super(ContextFusionChannelAttention, self).__init__()
        self.in_channels = in_channels
        self.context_channels = context_channels

        # 降维比率，确保不会降到0
        reduction_channels = max(in_channels // reduction_ratio, 1)

        # 处理input特征的全局信息
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        # 处理context特征的全局信息
        self.context_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.context_max_pool = nn.AdaptiveMaxPool1d(1)

        # 融合处理
        self.fusion_mlp = nn.Sequential(
            nn.Conv2d(in_channels + context_channels, reduction_channels, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduction_channels, context_channels, 1, bias=False)
        )

        self.sigmoid = nn.Sigmoid()

        # 投影层，用于将context映射到与input相同的通道维度（如果需要）
        self.proj = None
        if context_channels != in_channels:
            self.proj = nn.Conv2d(context_channels, in_channels, kernel_size=1, bias=False)

    def forward(self, x, context):
        """
        x: 输入特征 [B, C, N, T]
        context: 上下文特征 [B, C_ctx, T]
        """
        batch_size = x.size(0)

        # 扩展context维度使其与x兼容
        expanded_context = context.unsqueeze(2).expand(-1, -1, x.size(2), -1)  # [B, C_ctx, N, T]

        # 获取x的全局信息
        x_avg = self.avg_pool(x)  # [B, C, 1, 1]
        x_max = self.max_pool(x)  # [B, C, 1, 1]

        # 获取context的全局信息
        ctx_avg = self.context_avg_pool(context).unsqueeze(-1)  # [B, C_ctx, 1, 1]
        ctx_max = self.context_max_pool(context).unsqueeze(-1)  # [B, C_ctx, 1, 1]

        # 融合全局信息
        fusion_input = torch.cat([x_avg, x_max, ctx_avg, ctx_max], dim=1)  # [B, 2C+2C_ctx, 1, 1]

        # 生成context的通道注意力权重
        context_weights = self.sigmoid(self.fusion_mlp(fusion_input))  # [B, C_ctx, 1, 1]

        # 应用权重到context
        weighted_context = expanded_context * context_weights

        # 如果维度不匹配，使用投影层
        if self.proj is not None:
            weighted_context = self.proj(weighted_context)

        # 返回加权后的context，可以后续与x相加或拼接
        return weighted_context

class gwnet(nn.Module):
    def __init__(self, device, dropout=0.3, supports_len=2, gcn_bool=True, addaptadj=False, aptinit=None,
                 in_dim=8, out_dim=18, residual_channels=32, dilation_channels=32, skip_channels=256, end_channels=512,
                 kernel_size=2, blocks=4, layers=2, predict_type='activity', end_conv_count=2, use_gate=True,
                 dilation_multiplier=2, random_walk_order=2, context_dim=4, context_use_gate=True,
                 context_combine_mode='liner', context_accumulate=False, num_attention_head=3,
                 multi_head_mode='concat', bn_after_combine=False, attention_activation='leaky_relu',
                 use_context=True, use_attention=True, attention_type="attention",
                 use_channel_attention=True, channel_attention_reduction=16):  # 新增参数
        super(gwnet, self).__init__()
        self.dropout = dropout
        self.blocks = blocks
        self.layers = layers
        self.gcn_bool = gcn_bool
        self.addaptadj = addaptadj
        self.predict_type = predict_type

        self.use_context = use_context
        self.use_attention = use_attention
        # 新增: 是否使用通道注意力
        self.use_channel_attention = use_channel_attention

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
        self.gconv = nn.ModuleList()

        self.context_filter_convs = nn.ModuleList()
        self.context_gate_convs = nn.ModuleList()
        self.context_use_gate = context_use_gate
        self.combine_bn = nn.ModuleList()

        self.context_combine_mode = context_combine_mode
        self.context_linear = nn.ModuleList()
        self.combine_linear = nn.ModuleList()
        self.context_accumulate = context_accumulate
        self.context_bn = nn.ModuleList()

        # 新增: 通道注意力模块列表
        self.channel_attentions = nn.ModuleList()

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
                # dilated convolutions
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

                    # 新增: 为每层添加通道注意力模块
                    if self.use_channel_attention:
                        if context_combine_mode == 'linear':
                            self.channel_attentions.append(
                                ChannelAttention(residual_channels, channel_attention_reduction))
                        else:  # 'add' mode
                            self.channel_attentions.append(
                                ChannelAttention(residual_channels, channel_attention_reduction))

                new_dilation *= dilation_multiplier
                receptive_field += additional_scope
                additional_scope *= dilation_multiplier
                if self.gcn_bool:
                    self.gconv.append(gcn(dilation_channels, residual_channels, dropout, support_len=self.supports_len,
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
            
        # 新增: 初始融合的通道注意力
        if self.use_channel_attention and self.use_context:
            self.initial_channel_attention = ChannelAttention(residual_channels, channel_attention_reduction)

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

        # calculate the current adaptive adj matrix once per iteration
        new_supports = None
        if self.gcn_bool and self.addaptadj and supports is not None:
            adp = F.softmax(F.relu(torch.mm(self.nodevec1, self.nodevec2)), dim=1)
            new_supports = supports + [adp]

        attention_list = []
        weighted_context = None
        if self.use_context:
            # 计算 attention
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
                # 对交叉注意力结果应用通道注意力
                # if self.use_channel_attention:
                #     weighted_context = self.initial_channel_attention(weighted_context)
        else:
            context = context.unsqueeze(2).repeat(1, 1, x.size(2), 1)
            x = torch.cat((x, context), dim=1)
            self.use_context = False

        # WaveNet layers
        for i in range(self.blocks * self.layers):

            if self.use_context and self.use_attention:
                if self.attention_type == 'cross_attention':
                    current_seq_len = x.size(3)
                    sliced_context = weighted_context[:, :, :, -current_seq_len:]
                    # 应用通道注意力后再融合
                    fused_x = x + sliced_context
                    if self.use_channel_attention:
                        fused_x = self.channel_attentions[i](fused_x)
                    x = fused_x
                elif self.attention_type == 'attention':
                    if self.use_channel_attention:
                        # 通过通道注意力引导context如何融入input
                        attention_guided_context = self.context_fusion_attentions[i](x, weighted_context)

                        if self.context_combine_mode == 'linear':
                            # 使用线性层组合
                            x = self.combine_linear[i](torch.cat((x, attention_guided_context), dim=1))
                        else:  # 'add' mode
                            # 直接相加
                            x = x + attention_guided_context
                    # elif self.multi_head_mode == 'concat':
                    #     weighted_context = []
                    #     for attention in attention_list:
                    #         tmp_weighted_context = attention.repeat(1, 1, 1, x.size(3)) * \
                    #                                torch.unsqueeze(context, 2).repeat(1, 1, x.size(2), 1)
                    #         weighted_context.append(tmp_weighted_context)
                    #     weighted_context = torch.cat(weighted_context, dim=1)
                    # else:  # self.multi_head_mode=='average'
                    #     weighted_context = attention_list[0].repeat(1, 1, 1, x.size(3)) * \
                    #                        torch.unsqueeze(context, 2).repeat(1, 1, x.size(2), 1)
                    #     for a in range(1, self.num_attention_head):
                    #         weighted_context += attention_list[a].repeat(1, 1, 1, x.size(3)) * \
                    #                             torch.unsqueeze(context, 2).repeat(1, 1, x.size(2), 1)
                    #     weighted_context = weighted_context / self.num_attention_head

                    # weighted_context = self.context_linear[i](weighted_context)

                    # if self.context_combine_mode == 'linear':
                    #     # 应用通道注意力到融合后的特征
                    #     fused_features = torch.cat((x, weighted_context), dim=1)
                    #     fused_features = self.combine_linear[i](fused_features)
                    #     if self.use_channel_attention:
                    #         fused_features = self.channel_attentions[i](fused_features)
                    #     x = fused_features
                    # else:  # context_combine_mode == 'add'
                    #     # 应用通道注意力到加和后的特征
                    #     fused_features = x + weighted_context
                    #     if self.use_channel_attention:
                    #         fused_features = self.channel_attentions[i](fused_features)
                    #     x = fused_features

                    if self.bn_after_combine:
                        x = self.combine_bn[i](x)

            residual = x
            context_residual = context

            # 对context进行Gated-TCN扩张卷积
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

            # 更新supports
            for j in range(len(supports)):
                supports[j] = supports[j][:, -x.size(3):, :, :]

            # GCN
            if self.gcn_bool and supports is not None:
                if self.addaptadj:
                    x = self.gconv[i](x, new_supports)
                else:
                    x = self.gconv[i](x, supports)
            else:
                x = self.residual_convs[i](x)

            # 累加更新 x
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