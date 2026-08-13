import torch.optim as optim
from torch.nn import init
from backbone.model_3 import *
import util

# "TruncatedNormal","Normal","Uniform","HeUniform"(或"KaimingUniform"),"XavierUniform"
# weight_mode,bias_mode:0~2 (choose default parameters used separately in MindSpore,Tensorflow and Pytorch)
def _initialize_tensor(tensor, init_type, mode):
    """一个辅助函数，用于对给定的张量进行初始化"""
    if init_type == 'Normal':
        # 使用 .get(key, default) 来简化 if/elif/else
        std = {0: 0.01, 1: 0.05}.get(mode, 1.0)
        init.normal_(tensor, std=std)
    elif init_type == 'TruncatedNormal':
        std = {0: 0.01, 1: 0.05}.get(mode, 1.0)
        init.trunc_normal_(tensor, std=std)
    elif init_type == 'Uniform':
        a, b = {0: (-0.07, 0.07), 1: (-0.05, 0.05)}.get(mode, (0.0, 1.0))
        init.uniform_(tensor, a=a, b=b)
    elif init_type in ("HeUniform", "KaimingUniform"):
        init.kaiming_uniform_(tensor, a=0, mode='fan_in', nonlinearity='leaky_relu')
    elif init_type == "XavierUniform":
        init.xavier_uniform_(tensor)
    else:
        # 使用 f-string 格式化字符串，更清晰
        print(f"初始化方法未找到! 请检查名称: '{init_type}'")

def init_params(net, weight_init='KaimingUniform', bias_init='Normal', weight_mode=0, bias_mode=0):
    """
    为网络中的 Conv1d 和 Conv2d 层初始化权重和偏置。
    """
    for m in net.modules():
        if isinstance(m, (nn.Conv1d, nn.Conv2d)):
            # 初始化权重
            if hasattr(m, 'weight') and m.weight is not None:
                _initialize_tensor(m.weight, weight_init, weight_mode)

            # 仅在偏置存在时才进行初始化
            if hasattr(m, 'bias') and m.bias is not None:
                _initialize_tensor(m.bias, bias_init, bias_mode)
# def init_params(net,weight_init='KaimingUniform',bias_init='Normal',weight_mode=0,bias_mode=0):
#     for m in net.modules():
#         if isinstance(m, nn.Conv1d) or isinstance(m,nn.Conv2d):
#             if weight_init == 'Normal':
#                 if weight_mode == 0:
#                     std = 0.01
#                 elif weight_mode == 1:
#                     std = 0.05
#                 else:
#                     std = 1.0
#                 init.normal_(m.weight,std=std)
#             elif weight_init == 'TruncatedNormal':
#                 if weight_mode == 0:
#                     std = 0.01
#                 elif weight_mode == 1:
#                     std = 0.05
#                 else:
#                     std = 1.0
#                 init.trunc_normal_(m.weight,std=std)
#             elif weight_init == 'Uniform':
#                 if weight_mode == 0:
#                     a = -0.07
#                     b = 0.07
#                 elif weight_mode == 1:
#                     a = -0.05
#                     b = 0.05
#                 else:
#                     a = 0.0
#                     b = 1.0
#                 init.uniform_(m.weight,a=a,b=b)
#             elif weight_init == "HeUniform" or weight_init == "KaimingUniform":
#                 init.kaiming_uniform_(m.weight)
#             elif weight_init == "XavierUniform":
#                 init.xavier_uniform_(m.weight)
#             else:
#                 print("Weight initializer not found! Please check the name: \""+weight_init+'\"')
#
#             if bias_init == 'Normal':
#                 if bias_mode == 0:
#                     std = 0.01
#                 elif bias_mode == 1:
#                     std = 0.05
#                 else:
#                     std = 1.0
#                 init.normal_(m.bias, std=std)
#             elif bias_init == 'TruncatedNormal':
#                 if bias_mode == 0:
#                     std = 0.01
#                 elif bias_mode == 1:
#                     std = 0.05
#                 else:
#                     std = 1.0
#                 init.trunc_normal_(m.bias, std=std)
#             elif bias_init == 'Uniform':
#                 if bias_mode == 0:
#                     a = -0.07
#                     b = 0.07
#                 elif bias_mode == 1:
#                     a = -0.05
#                     b = 0.05
#                 else:
#                     a = 0.0
#                     b = 1.0
#                 init.uniform_(m.bias, a=a, b=b)
#             elif bias_init == "HeUniform" or bias_init == "KaimingUniform":
#                 init.kaiming_uniform_(m.bias)
#             elif bias_init == "XavierUniform":
#                 init.xavier_uniform_(m.bias)
#             else:
#                 print("Bias initializer not found! Please check the name: \"" + bias_init + '\"')

class trainer():
    # scaler: 用于数据标准化
    # in_dim: 输入的数据维度，默认是2，即包含每个监测器的速度和time_in_day
    # seq_length: 输出的序列长度，默认12
    # num_nodes: 速度监测器数量
    # nhid: ***********************************************
    # dropout: dropout率
    # lrate: 学习率
    # wdecay: weight_decay L2范数正则化又叫权重衰减。权重衰减通过惩罚绝对值较大的模型参数为需要学习的模型增加了限制，这可能对过拟合有效
    # device: 设备
    # supports_len: 存邻接矩阵（转移矩阵）的列表长度
    # gcn_bool: 是否包含gcn网络
    # addaptadj: 是否使用自适应邻接矩阵
    # aptinit: 自适应邻接矩阵初始化方式（随机初始化或根据转移矩阵Pf初始化）
    def __init__(self, scaler, in_dim, seq_length, nhid , dropout, lrate, wdecay, device, supports_len,
                 gcn_bool, addaptadj, aptinit, predict_type, binary_threshold, input_length=12,end_conv_count=2,
                 num_layers=2,use_gate=True,weight_init='KaimingUniform',bias_init='Normal',weight_mode=0,bias_mode=0,
                 kernel_size=2,dilation_multiplier=2,random_walk_order=2,
                 context_dim=4,context_use_gate=True,context_combine_mode='add',context_accumulate=False,
                 num_attention_head=3,multi_head_mode='concat', bn_after_combine=False,
                 attention_activation='leaky_relu',use_context=True, use_attention=True,attention_type='attention',
                 ):
        if num_layers == 2:
            block_add_scope = (kernel_size - 1) * (1 + dilation_multiplier)  # 经过每个block增加的感受野
            num_blocks = (input_length + block_add_scope - 2) // block_add_scope
        else:
            num_layers = 1
            num_blocks = input_length - 1
        print('num_blocks:',num_blocks)
        self.model = gwnet(device, dropout, supports_len=supports_len, gcn_bool=gcn_bool,
                           addaptadj=addaptadj, aptinit=aptinit, in_dim=in_dim,out_dim=seq_length,
                           residual_channels=nhid, dilation_channels=nhid, skip_channels=nhid * 8,
                           end_channels=nhid * 16, predict_type=predict_type, blocks=num_blocks,layers=num_layers,
                           end_conv_count=end_conv_count,use_gate=use_gate,kernel_size=kernel_size,
                           dilation_multiplier=dilation_multiplier,random_walk_order=random_walk_order,
                           context_dim=context_dim,context_use_gate=context_use_gate,
                           context_combine_mode=context_combine_mode,context_accumulate=context_accumulate,
                           num_attention_head=num_attention_head,multi_head_mode=multi_head_mode,
                           bn_after_combine=bn_after_combine,attention_activation=attention_activation,
                           use_context=use_context,use_attention=use_attention,
                           attention_type=attention_type
                           )

        init_params(self.model,weight_init=weight_init,bias_init=bias_init,weight_mode=weight_mode,bias_mode=bias_mode)

        self.model.to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lrate, weight_decay=wdecay)  # 优化器
        # for name, parameters in self.model.named_parameters():
        #     print(name, ':', parameters.size())
        if predict_type == 'activity':
            self.loss = util.masked_mae  # 损失函数
        else:
            self.loss = util.masked_bce  # 二分类交叉熵损失函数
        self.binary_threshold = binary_threshold
        self.scaler = scaler
        self.predict_type = predict_type
        self.clip = 5  # 用于梯度裁剪的梯度范数上限

    # 用于训练过程中执行一个batch的梯度计算和参数更新，并返回loss值和mape、rmse值
    # input: (batch_size, input_dim, num_nodes, input_length)
    # real_val: (batch_size, num_nodes, output_length)
    def train(self, input, supports, real_val, mask, context):
        self.model.train()
        self.optimizer.zero_grad()  # 将梯度初始化为0
        # input = nn.functional.pad(input,(1,0,0,0))  # 对最后一个进行维度左填充（用0填充）,模型默认的感受野等于13
        output = self.model(input,context,supports,mask)
        # output = [batch_size,output_length,num_nodes,1]   即(batch_size,output_length,num_nodes,output_dim) output_dim = 1 *****************
        output = output.transpose(1,3)
        # output = [batch_size,1,num_nodes,output_length]

        real = real_val
        if self.predict_type == 'activity':
            # 传入的real_val是三维张量，需要在dim=1处进行维度扩充
            real = torch.unsqueeze(real_val, dim=1)  # torch.unsqueeze: 对数据维度进行扩充,给指定位置加上维数为1的维度
            # real: (batch_size, 1, num_nodes, output_length)
            predict = self.scaler.inverse_transform(output)
            loss = self.loss(predict, real, mask, True)
        else:
            predict = output
            loss = self.loss(predict, real, mask, True)

        loss.backward()  # 根据loss来计算网络参数的梯度
        if self.clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)  # 进行梯度裁剪，防止梯度爆炸
        self.optimizer.step()  # 优化器对所有参数进行更新
        if self.predict_type == 'activity':
            mape = util.masked_mape(predict, real, mask, True).item()
            rmse = util.masked_rmse(predict, real, mask, True).item()
            return loss.item(),mape,rmse
        else:
            acc = util.masked_acc(predict,real,mask=mask,threshold=self.binary_threshold)
            precision = util.masked_precision(predict,real,mask=mask,threshold=self.binary_threshold)
            recall = util.masked_recall(predict,real,mask=mask,threshold=self.binary_threshold)
            return loss.item(),acc,precision,recall

    def eval(self, input,supports, real_val, mask,context):
        self.model.eval()
        # input = nn.functional.pad(input,(1,0,0,0))
        output = self.model(input,context,supports,mask)
        # output = [batch_size,12,num_nodes,1]
        output = output.transpose(1,3)
        real = torch.unsqueeze(real_val,dim=1)
        if self.predict_type == 'activity':
            predict = self.scaler.inverse_transform(output)
            loss = self.loss(predict, real, mask, True)
            mape = util.masked_mape(predict, real, mask, True).item()
            rmse = util.masked_rmse(predict, real, mask, True).item()
            return loss.item(), mape, rmse
        else:
            predict = output
            loss = self.loss(predict, real, mask, True)
            # acc = util.masked_acc(predict, real, mask=mask,threshold=self.binary_threshold)
            # precision = util.masked_precision(predict, real, mask=mask,threshold=self.binary_threshold)
            # recall = util.masked_recall(predict, real, mask=mask,threshold=self.binary_threshold)
            return loss.item(), predict.detach()
