import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import sys
import math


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


class SimplifiedCrossAttention(nn.Module):
    """简化的交叉注意力模块，专门处理时空数据"""

    def __init__(self, d_model, d_context, num_heads=8, dropout=0.1):
        super(SimplifiedCrossAttention, self).__init__()
        self.d_model = d_model
        self.d_context = d_context
        self.num_heads = num_heads
        self.dropout = dropout

        # 简化的投影层
        self.query_proj = nn.Conv2d(d_model, d_model, 1)
        self.key_proj = nn.Conv1d(d_context, d_model, 1)
        self.value_proj = nn.Conv1d(d_context, d_model, 1)
        self.output_proj = nn.Conv2d(d_model, d_model, 1)

        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout_layer = nn.Dropout(dropout)

    def forward(self, x, context, mask=None):
        """
        x: (batch_size, channels, nodes, time) - 输入特征
        context: (batch_size, context_dim, time) - 上下文特征
        mask: (batch_size, 1, nodes, time) - 掩码
        """
        batch_size, channels, nodes, time_steps = x.shape
        _, context_dim, context_time = context.shape

        # 确保时间维度匹配
        if context_time != time_steps:
            if context_time > time_steps:
                context = context[:, :, -time_steps:]
            else:
                context = F.interpolate(context.unsqueeze(1), size=(context_dim, time_steps),
                                        mode='linear', align_corners=False).squeeze(1)

        # 保存输入用于残差连接
        residual = x

        # 生成 Query (从 x)
        query = self.query_proj(x)  # (B, C, V, T)

        # 生成 Key 和 Value (从 context)
        key = self.key_proj(context)  # (B, C, T)
        value = self.value_proj(context)  # (B, C, T)

        # 重塑为适合注意力计算的形状
        # Query: (B, C, V, T) -> (B, V, T, C)
        query = query.permute(0, 2, 3, 1).contiguous()

        # Key, Value: (B, C, T) -> (B, T, C)
        key = key.permute(0, 2, 1).contiguous()
        value = value.permute(0, 2, 1).contiguous()

        # 计算注意力分数
        # query: (B, V, T, C), key: (B, T, C) -> scores: (B, V, T, T)
        scores = torch.matmul(query, key.unsqueeze(1).transpose(-2, -1)) / math.sqrt(self.d_model)

        # 应用掩码（如果提供）
        if mask is not None:
            # mask: (B, 1, V, T) -> (B, V, T, 1)
            mask_reshaped = mask.permute(0, 2, 3, 1)
            # 扩展到 (B, V, T, T)
            mask_expanded = mask_reshaped.expand(-1, -1, -1, time_steps)
            scores = scores.masked_fill(mask_expanded == 0, -1e9)

        # 计算注意力权重
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout_layer(attention_weights)

        # 应用注意力到 value
        # attention_weights: (B, V, T, T), value: (B, T, C) -> output: (B, V, T, C)
        attended_context = torch.matmul(attention_weights, value.unsqueeze(1))

        # 重塑回原始格式
        # (B, V, T, C) -> (B, C, V, T)
        attended_context = attended_context.permute(0, 3, 1, 2).contiguous()

        # 输出投影
        output = self.output_proj(attended_context)

        # 残差连接和层归一化
        # 先将输出转换为 (B, V, T, C) 进行层归一化
        output_for_norm = output.permute(0, 2, 3, 1).contiguous()
        residual_for_norm = residual.permute(0, 2, 3, 1).contiguous()

        output_normalized = self.layer_norm(residual_for_norm + output_for_norm)

        # 转换回 (B, C, V, T)
        output_final = output_normalized.permute(0, 3, 1, 2).contiguous()

        return output_final


class gwnet(nn.Module):
    def __init__(self, device, dropout=0.3, supports_len=2, gcn_bool=True, addaptadj=False, aptinit=None,
                 in_dim=8, out_dim=18, residual_channels=32, dilation_channels=32, skip_channels=256, end_channels=512,
                 kernel_size=2, blocks=4, layers=2, predict_type='activity', end_conv_count=2, use_gate=True,
                 dilation_multiplier=2, random_walk_order=2, context_dim=4, context_use_gate=True,
                 context_combine_mode='add', context_accumulate=False, num_attention_head=8,
                 multi_head_mode='concat', bn_after_combine=False, attention_activation='leaky_relu',
                 use_context=True, use_attention=True, cross_attention_dropout=0.3):
        super(gwnet, self).__init__()
        self.dropout = dropout
        self.blocks = blocks
        self.layers = layers
        self.gcn_bool = gcn_bool
        self.addaptadj = addaptadj
        self.predict_type = predict_type

        self.use_context = use_context
        self.use_attention = use_attention

        self.num_attention_head = num_attention_head
        self.context_dim = context_dim
        self.residual_channels = residual_channels

        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.residual_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.bn = nn.ModuleList()
        self.gconv = nn.ModuleList()

        # 只在输入层使用一次交叉注意力
        if self.use_context and self.use_attention:
            self.input_cross_attention = SimplifiedCrossAttention(
                d_model=residual_channels,
                d_context=context_dim,
                num_heads=num_attention_head,
                dropout=cross_attention_dropout
            )

        self.context_filter_convs = nn.ModuleList()
        self.context_gate_convs = nn.ModuleList()
        self.context_use_gate = context_use_gate
        self.context_accumulate = context_accumulate
        self.context_bn = nn.ModuleList()

        self.start_conv = nn.Conv2d(in_channels=in_dim,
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

                    self.context_bn.append(nn.BatchNorm1d(context_dim))

                # 1x1 convolution for residual connection
                self.residual_convs.append(nn.Conv2d(in_channels=dilation_channels,
                                                     out_channels=residual_channels,
                                                     kernel_size=(1, 1)))

                # 1x1 convolution for skip connection
                self.skip_convs.append(nn.Conv2d(in_channels=dilation_channels,
                                                 out_channels=skip_channels,
                                                 kernel_size=(1, 1)))
                self.bn.append(nn.BatchNorm2d(residual_channels))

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

        # 1. 初始线性变换
        x = self.start_conv(x)  # (batch_size, residual_channels, nodes, time)

        # 2. 只在这里应用一次交叉注意力融合context
        if self.use_context and self.use_attention:
            x = self.input_cross_attention(x, context, mask)
            print("Applied cross-attention at input layer")  # 调试信息

        skip = 0

        # calculate the current adaptive adj matrix once per iteration
        new_supports = None
        if self.gcn_bool and self.addaptadj and supports is not None:
            adp = F.softmax(F.relu(torch.mm(self.nodevec1, self.nodevec2)), dim=1)
            new_supports = supports + [adp]

        # WaveNet layers - 不再重复计算交叉注意力
        for i in range(self.blocks * self.layers):
            # 保存残差
            residual = x
            context_residual = context

            # 2. 对context进行Gated-TCN扩张卷积（仍然需要更新context）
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

            # 3. 对X进行gated-TCN dilated convolution
            filter = self.filter_convs[i](x)
            filter = torch.tanh(filter)
            if self.use_gate:
                gate = self.gate_convs[i](x)
                gate = torch.sigmoid(gate)
                x = filter * gate
            else:
                x = filter

            # 4. skip连接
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

            # 5. GCN
            if self.gcn_bool and supports is not None:
                if self.addaptadj:
                    x = self.gconv[i](x, new_supports)
                else:
                    x = self.gconv[i](x, supports)
            else:
                x = self.residual_convs[i](x)

            # 6. 累加更新x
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