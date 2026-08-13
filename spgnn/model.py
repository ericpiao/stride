import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import sys


class nconv(nn.Module):
    def __init__(self):
        super(nconv,self).__init__()

    def forward(self,x, A):
        x = torch.einsum('ncvl,nlvw->ncwl',(x,A))  # 爱因斯坦求和简记法 \sum_{n,l,v} x_{ncvl}A_{nlvw} = o_{ncwl}, 即A^Tx  ??????????????????
        return x.contiguous() # torch.contiguous()方法首先拷贝了一份张量在内存中的地址，然后将地址按照形状改变后的张量的语义进行排列。

class linear(nn.Module):
    def __init__(self,c_in,c_out):  # c_in: in_channels; c_out:out_channels
        super(linear,self).__init__()
        self.mlp = torch.nn.Conv2d(c_in, c_out, kernel_size=(1, 1), padding=(0,0), stride=(1,1), bias=True)

    def forward(self,x):
        return self.mlp(x)

# 疑问：out的各项应该进行累加（沿dim=1方向），这一步如何操作的？是通过self.mlp吗？
class gcn(nn.Module):
    def __init__(self,c_in,c_out,dropout,support_len=3,order=2):
        super(gcn,self).__init__()
        self.nconv = nconv()
        # 若x.shape=(n,c,v,l),则c_in=c
        c_in = (order*support_len+1)*c_in
        self.mlp = linear(c_in,c_out)
        self.dropout = dropout
        self.order = order  # order即式子中的K

    def forward(self,x,supports_list):  # x: 图信号
        out = [x]

        # a: P_f、P_b、A_{adp} -- (n,l,v,w) <==> (batch_size, input_length, adj_mx_x, adj_mx_y) ?????????????????
        for a in supports_list:  # out = [x,P_fx,P_f^2x,...,P_f^K,P_bx,P_b^2x,...,P_b^Kx,A_{adp}x,A_{adp}^2x,...,A_{adp}^Kx]
            x1 = self.nconv(x,a)
            out.append(x1)
            for k in range(2, self.order + 1):
                x2 = self.nconv(x1,a)
                out.append(x2)
                x1 = x2

        h = torch.cat(out,dim=1)  # 沿dim=1进行拼接，若x.shape=(n,c,v,l),则h.shape=(n,(order*support_len+1)*c_in,v,l)
        h = self.mlp(h)  # 该步骤相当于为Z=\sum_{k=0}^K P_f^kXW_{k1}+P_b^kXW_{k2}+\tilde{A}^k_{adp}XW_{k3}的每项都乘以Wk,输出通道数等于c_out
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
        self.gcn_bool = gcn_bool  # 是否使用GCN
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

        # <--- 新增: 交叉注意力相关参数
        self.attention_type = attention_type
        self.attention_embed_dim = residual_channels  # 定义Q,K,V的投射维度，通常与x的通道数一致
        self.num_attention_head = num_attention_head

        self.filter_convs = nn.ModuleList()  # TCN-a
        self.gate_convs = nn.ModuleList()  # TCN-b
        self.residual_convs = nn.ModuleList()  # residual connections
        self.skip_convs = nn.ModuleList()  # skip connections
        self.bn = nn.ModuleList()  # BatchNorm2d,在卷积层之后添加BatchNorm2d进行数据归一化处理，使数据在进行Relu之前不会因为数据过大而导致网络性能的不稳定
        self.gconv = nn.ModuleList()  # GCN

        self.context_filter_convs = nn.ModuleList()
        self.context_gate_convs = nn.ModuleList()
        self.context_use_gate = context_use_gate
        self.combine_bn = nn.ModuleList()

        self.context_combine_mode = context_combine_mode
        self.context_linear = nn.ModuleList()  # linear(context_dim,residual_channels)
        self.combine_linear = nn.ModuleList()  # linear(residual_channels * 2,residual_channels)  # 仅当context_combine_mode='linear'时有用
        self.context_accumulate = context_accumulate
        self.context_bn = nn.ModuleList()  # 仅当 context_accumulate = True时有效

        if self.use_context:
            self.start_conv = nn.Conv2d(in_channels=in_dim,
                                        out_channels=residual_channels,
                                        kernel_size=(1, 1))  # 初始Linear层
        else:
            self.start_conv = nn.Conv2d(in_channels=in_dim+context_dim,
                                        out_channels=residual_channels,
                                        kernel_size=(1, 1))  # 初始Linear层
        receptive_field = 1  # 感受野

        self.supports_len = supports_len
        self.random_walk_order = random_walk_order
        if end_conv_count == 1:
            self.end_conv_count = end_conv_count
        else:
            self.end_conv_count = 2
        self.use_gate = use_gate

        # if gcn_bool and addaptadj:
        #     if aptinit is None:
        #         if supports is None:
        #             self.supports = []
        #         # 论文中的E1和E2，用于自适应邻接矩阵的初始化
        #         self.nodevec1 = nn.Parameter(torch.randn(num_nodes, 10).to(device), requires_grad=True).to(device)  # source node embedding
        #         self.nodevec2 = nn.Parameter(torch.randn(10, num_nodes).to(device), requires_grad=True).to(device)  # target node embedding
        #         self.supports_len +=1  # 使用自适应邻接矩阵，转移矩阵数+1
        #     else:
        #         if supports is None:
        #             self.supports = []
        #         m, p, n = torch.svd(aptinit)
        #         initemb1 = torch.mm(m[:, :10], torch.diag(p[:10] ** 0.5))######################################
        #         initemb2 = torch.mm(torch.diag(p[:10] ** 0.5), n[:, :10].t())
        #         self.nodevec1 = nn.Parameter(initemb1, requires_grad=True).to(device)
        #         self.nodevec2 = nn.Parameter(initemb2, requires_grad=True).to(device)
        #         self.supports_len += 1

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

                # self.gate_convs.append(nn.Conv1d(in_channels=residual_channels,
                #                                  out_channels=dilation_channels,
                #                                  kernel_size=(1, kernel_size), dilation=new_dilation))

                if self.use_context:
                    self.context_filter_convs.append(nn.Conv1d(in_channels=context_dim,
                                                               out_channels=context_dim,
                                                               kernel_size=kernel_size, dilation=new_dilation))

                    self.context_gate_convs.append(nn.Conv1d(in_channels=context_dim,
                                                             out_channels=context_dim,
                                                             kernel_size=kernel_size, dilation=new_dilation))

                # 1x1 convolution for residual connection
                self.residual_convs.append(nn.Conv2d(in_channels=dilation_channels,
                                                     out_channels=residual_channels,
                                                     kernel_size=(1, 1)))
                # self.residual_convs.append(nn.Conv1d(in_channels=dilation_channels,
                #                                      out_channels=residual_channels,
                #                                      kernel_size=(1, 1)))

                # 1x1 convolution for skip connection
                self.skip_convs.append(nn.Conv2d(in_channels=dilation_channels,
                                                 out_channels=skip_channels,
                                                 kernel_size=(1, 1)))
                # self.skip_convs.append(nn.Conv1d(in_channels=dilation_channels,
                #                                  out_channels=skip_channels,
                #                                  kernel_size=(1, 1)))
                self.bn.append(nn.BatchNorm2d(residual_channels))

                ###########################################################
                if self.use_context:
                    if self.multi_head_mode == 'average':  ##############################################
                        self.context_linear.append(linear(context_dim, residual_channels))
                    else:
                        self.context_linear.append(linear(context_dim * self.num_attention_head, residual_channels))
                    self.combine_linear.append(linear(residual_channels * 2, residual_channels))
                    self.context_bn.append(nn.BatchNorm1d(context_dim))
                    self.combine_bn.append(nn.BatchNorm2d(residual_channels))
                ###########################################################

                new_dilation *= dilation_multiplier
                receptive_field += additional_scope  ############################不同block的感受野如何增长？？？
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

        self.receptive_field = receptive_field  # 感受野
        print('receptive_field:', receptive_field, 'num_blocks:', blocks)

        # self.attn = linear((residual_channels + context_dim) * self.receptive_field, context_dim)
          ########################################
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
    # input.shape = (n,c,v,l),n是批处理数量,c是in_channels,v是节点数,l是输入数据的时间长度
    # context.shape = (n,c',l)
    # mask.shape = (n,1,v,l')=(n,1,v,1)
    def forward(self, input, context, supports, mask):
        if supports == None:
            supports = []
        in_len = input.size(3)
        if in_len < self.receptive_field:  # 输入的长度小于感受野时，对其进行左填充 receptive_field:19
            x = nn.functional.pad(input, (self.receptive_field - in_len, 0, 0, 0))
            context = nn.functional.pad(context, (self.receptive_field - in_len, 0, 0, 0))
            for i in range(len(supports)):
                # supports[i] = nn.functional.pad(supports[i], (self.receptive_field - in_len, 0, 0, 0))
                supports[i] = nn.functional.pad(supports[i], (0, 0, 0, 0, self.receptive_field - in_len, 0))
        else:
            x = input

        #初始线性层，维度对齐
        x = self.start_conv(x)  # x.shape = (n,c_r,v,l) x:(b,c,n,t)->(b,c_in,n,t)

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
            # context.shape = (n,c',l), x.shape = (n,c_r,v,l)
            # context->x :(b,cc,t)->(b,c1,1,t)->(b,cc,n,t)->(b,cc+c_in,n,t)  32+6 = 38
            xc = torch.cat((x, torch.unsqueeze(context, 2).repeat(1, 1, x.size(2), 1)), dim=1)
            # xc.shape = (n,c_r+c',v,l)
            batch_size = xc.size(0)
            num_nodes = xc.size(2)
            # xc:(b,c1+c_in,n,t)->(b,c1+c_in,t,n)->(b,(cc+c_in)*t,n,1)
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
                        #通过线性层方式来计算注意力分数，有点奇怪
                        energy = F.leaky_relu(self.attns[h](xc))#xc:(b,(cc+c_in)*t,n,1)->(b,cc,n,1)

                    new_mask = mask.repeat(1, energy.size(1), 1, energy.size(3))  # 掩码机制，将不关注的注意力分数设为负无穷大。
                    energy = energy.masked_fill(new_mask == 0, -1e10)

                    if not self.use_attention:
                        energy = torch.ones_like(energy)

                    # energy.shape = (n,c',v,1) 因为是212个节点。
                    attention = F.softmax(energy, dim=2)  # 在dim=2上sum为1
                    # attention.shape = (n,c',v,1)
                    attention_list.append(attention)
            elif self.attention_type == 'cross_attention':
                weighted_context = self.attns(x, context, mask)
        else:
            context = context.unsqueeze(2).repeat(1, 1, x.size(2), 1)
            x = torch.cat((x, context), dim=1)
            self.use_context = False
        # WaveNet layers
        for i in range(self.blocks * self.layers):

            #            |----------------------------------------|     *residual*
            #            |                                        |
            #            |    |-- conv -- tanh --|                |
            # -> dilate -|----|                  * ----|-- 1x1 -- + -->	*input*
            #                 |-- conv -- sigm --|     |
            #                                         1x1
            #                                          |
            # ---------------------------------------> + ------------->	*skip*

            # (dilation, init_dilation) = self.dilations[i]

            # residual = dilation_func(x, dilation, init_dilation, i)

            # x.shape = (n,c_r,v,l_i)
            # context.shape = (n,c',l_i)

            # 1. 根据attention结合x和context
            if self.use_context and self.use_attention:
                if self.attention_type == 'cross_attention':
                    # CrossAttention内部已是concat融合，这里直接使用预计算的结果
                    current_seq_len = x.size(3)
                    sliced_context = weighted_context[:, :, :, -current_seq_len:]
                    x = x + sliced_context
                    # if self.context_combine_mode == 'add':
                    #     x = x + sliced_context
                    # else:  # 可扩展为 'linear' 等模式
                    #     x = x + sliced_context

                elif self.attention_type == 'attention':

                    if self.multi_head_mode == 'concat':
                        weighted_context = []
                        for attention in attention_list:
                            #tmp_weighted_context：[(b,cc,n,1)->(b,cc,n,t) * (b,cc,t) -> (b,cc,1,t)->(b,cc,n,t))->(b,cc,n,t)]->(b,cc,n,t)
                            tmp_weighted_context = attention.repeat(1, 1, 1, x.size(3)) * \
                                                   torch.unsqueeze(context,2).repeat(1, 1,x.size(2),1)
                            # tmp_weighted_context.shape = (n,c',v,l_i)
                            weighted_context.append(tmp_weighted_context)
                        weighted_context = torch.cat(weighted_context, dim=1)#weighted_context:(b,cc,n,t)->(b,cc*len(weighted_context),n,t)
                        # weighted_context.shape = (n,c'*h,v,l_i)
                    else:  # self.multi_head_mode=='average'
                        weighted_context = attention_list[0].repeat(1, 1, 1, x.size(3)) * \
                                           torch.unsqueeze(context,2).repeat(1, 1,x.size(2),1)
                        for a in range(1, self.num_attention_head):
                            weighted_context += attention_list[a].repeat(1, 1, 1, x.size(3)) * \
                                                torch.unsqueeze(context, 2).repeat(1, 1, x.size(2), 1)
                        weighted_context = weighted_context / self.num_attention_head
                        # weighted_context.shape = (n,c',v,l_i)
                    weighted_context = self.context_linear[i](weighted_context)#(b,cc*mutli_head,n,t)->(b,residual_channels,n,t)
                    # weighted_context.shape = (n,c_r,v,l_i)
                    if self.context_combine_mode == 'linear':
                        x = self.combine_linear[i](torch.cat((x, weighted_context), dim=1))
                    else:  # context_combine_mode == 'add'
                        x = x + weighted_context  # x 结合 context information
                    if self.bn_after_combine:
                        x = self.combine_bn[i](x)
            # if self.use_context:
            #     if self.use_context and self.use_attention:
            #         # 获取 x 当前的序列长度
            #         current_seq_len = x.size(3)
            #
            #         # 从 weighted_context 的末尾切片出相同的长度
            #         sliced_context = weighted_context[:, :, :, -current_seq_len:]
            #
            #         # 现在它们的维度完全匹配，可以安全地相加
            #         if self.context_combine_mode == 'add':
            #             x = x + sliced_context
            #         elif self.multi_head_mode == 'concat':
            #             weighted_context_heads = []
            #             for attention in attention_list:
            #                 # attention shape: (n,c',v,1), context_residual shape: (n,c',l_i)
            #                 # 将注意力权重应用到当前层的context上
            #                 tmp_context = torch.unsqueeze(context_residual, 2).repeat(1, 1, x.size(2), 1)
            #                 repeated_attention = attention.repeat(1, 1, 1, context_residual.size(2))
            #                 tmp_weighted = repeated_attention * tmp_context
            #                 weighted_context_heads.append(tmp_weighted)
            #
            #             # **核心步骤: 沿特征维度(dim=1)拼接所有头的输出**
            #             weighted_context = torch.cat(weighted_context_heads, dim=1)

            #原始版本
            #     if self.multi_head_mode == 'concat':
            #         weighted_context = []
            #         for attention in attention_list:
            #             tmp_weighted_context = attention.repeat(1, 1, 1, x.size(3)) * \
            #                                    torch.unsqueeze(context,2).repeat(1, 1,x.size(2),1)
            #             # tmp_weighted_context.shape = (n,c',v,l_i)
            #             weighted_context.append(tmp_weighted_context)
            #         weighted_context = torch.cat(weighted_context, dim=1)
            #         # weighted_context.shape = (n,c'*h,v,l_i)
            #     else:  # self.multi_head_mode=='average'
            #         weighted_context = attention_list[0].repeat(1, 1, 1, x.size(3)) * \
            #                            torch.unsqueeze(context,2).repeat(1, 1,x.size(2),1)
            #         for a in range(1, self.num_attention_head):
            #             weighted_context += attention_list[a].repeat(1, 1, 1, x.size(3)) * \
            #                                 torch.unsqueeze(context, 2).repeat(1, 1, x.size(2), 1)
            #         weighted_context = weighted_context / self.num_attention_head
            #         # weighted_context.shape = (n,c',v,l_i)
            #     weighted_context = self.context_linear[i](weighted_context)
            #     # weighted_context.shape = (n,c_r,v,l_i)
            #     if self.context_combine_mode == 'linear':
            #         x = self.combine_linear[i](torch.cat((x, weighted_context), dim=1))
            #     else:  # context_combine_mode == 'add'
            #         x = x + weighted_context  # x 结合 context information
            #     if self.bn_after_combine:
            #         x = self.combine_bn[i](x)

            # x.shape = (n,c_r,v,l_i)

            residual = x
            context_residual = context

            # 2. 对context进行Gated-TCN扩张卷积
            if self.use_context:

                context_filter = self.context_filter_convs[i](context_residual)#(B,C,T)->(B,C,T-1)
                context_filter = torch.tanh(context_filter)#
                if self.context_use_gate:
                    context_gate = self.context_gate_convs[i](context_residual)
                    context_gate = torch.sigmoid(context_gate)
                    context = context_filter * context_gate
                else:
                    context = context_filter

                if self.context_accumulate:  # 对每一层的context进行累加，残差连接在接一个线性层。
                    context = context + context_residual[:, :, -context.size(2):]
                    context = self.context_bn[i](context)#batch normalizes,批归一化，加速训练。

            # 3. 对 X进行gated-TCN dilated convolution
            # 扩张卷积，每个block的不同layers的扩张因子dilation不同，且以指数增长；感受野也随着层数和块数增加而不断扩大
            filter = self.filter_convs[i](residual)
            filter = torch.tanh(filter)
            if self.use_gate:
                gate = self.gate_convs[i](residual)
                gate = torch.sigmoid(gate)
                x = filter * gate
            else:  # 不使用gate过滤
                x = filter

            # 4. skip连接
            # parametrized skip connection
            s = x
            s = self.skip_convs[i](s)
            try:
                skip = skip[:, :, :, -s.size(3):]  # 随着扩张卷积次数增加，output_length不断减少，最后减为1
            except:
                skip = 0
            skip = s + skip

            # 更新supports(也可以放到更新x后面）
            for j in range(len(supports)):
                supports[j] = supports[j][:, -x.size(3):, :, :]  # 更新对应的转移矩阵时间节点数
            # print(supports[0].shape)

            # 5. GCN
            if self.gcn_bool and supports is not None:
                if self.addaptadj:
                    x = self.gconv[i](x, new_supports)
                else:
                    x = self.gconv[i](x, supports)
            else:
                x = self.residual_convs[i](x)

            # 6. 累加更新 x
            x = x + residual[:, :, :, -x.size(3):]  # 随着扩张卷积次数增加，output_length不断减少，最后减为1
            x = self.bn[i](x)

        x = F.relu(skip)
        if self.end_conv_count == 1:
            x = self.end_conv(x)
        else:
            x = F.relu(self.end_conv_1(x))
            x = self.end_conv_2(x)
        if self.predict_type == 'churn':  # 流失预测时，需要添加sigmoid激活函数
            x = torch.sigmoid(x)
        return x





