import pickle
import numpy as np
import os
import sys
import scipy.sparse as sp
import torch
from torch import nn
from scipy.sparse import linalg
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score


class DataLoader(object):
    def __init__(self, xs, ys, adjs, mask, context, batch_size, pad_with_last_sample=True):
        """
        :param xs:
        :param ys:
        :param batch_size:
        :param pad_with_last_sample: pad with the last sample to make number of samples divisible to batch_size.
        """
        self.batch_size = batch_size
        self.current_ind = 0  # 当前batch的索引index
        if pad_with_last_sample:  # 用最后一个样本填充，使样本可以被batch_size整除
            num_padding = (batch_size - (len(xs) % batch_size)) % batch_size
            x_padding = np.repeat(xs[-1:], num_padding, axis=0)
            y_padding = np.repeat(ys[-1:], num_padding, axis=0)
            adjs_padding = np.repeat(adjs[-1:], num_padding, axis=0)
            mask_padding = np.repeat(mask[-1:], num_padding, axis=0)
            context_padding = np.repeat(context[-1:], num_padding, axis=0)
            xs = np.concatenate([xs, x_padding], axis=0)
            ys = np.concatenate([ys, y_padding], axis=0)
            adjs = np.concatenate([adjs, adjs_padding],axis=0)
            mask = np.concatenate([mask, mask_padding], axis=0)
            context = np.concatenate([context,context_padding], axis=0)
        self.size = len(xs)
        self.num_batch = int(self.size // self.batch_size)
        self.xs = xs
        self.ys = ys
        self.adjs = adjs
        self.mask = mask
        self.context = context

    def shuffle(self):  # 打乱样本
        permutation = np.random.permutation(self.size)  # 打乱下标
        xs, ys, adjs, mask, context = (
            self.xs[permutation],
            self.ys[permutation],
            self.adjs[permutation],
            self.mask[permutation],
            self.context[permutation]
        )
        self.xs = xs
        self.ys = ys
        self.adjs = adjs
        self.mask = mask
        self.context = context

    def get_iterator(self):  # 返回迭代器，每调用一次迭代器返回新的一个batch的数据
        self.current_ind = 0 #表示是第几个batch

        def _wrapper():
            while self.current_ind < self.num_batch:
                start_ind = self.batch_size * self.current_ind#start_ind代表起始位置，end_ind代表终止位置
                end_ind = min(self.size, self.batch_size * (self.current_ind + 1))
                x_i = self.xs[start_ind: end_ind, ...]
                y_i = self.ys[start_ind: end_ind, ...]
                adj_i = self.adjs[start_ind: end_ind, ...]
                mask_i = self.mask[start_ind: end_ind, ...]
                context_i = self.context[start_ind: end_ind, ...]
                yield (x_i, y_i, adj_i, mask_i, context_i)
                self.current_ind += 1

        return _wrapper()


class StandardScaler():
    """
    Standard the input
    """

    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        return (data * self.std) + self.mean



def sym_adj(adj):
    """Symmetrically normalize adjacency matrix."""
    adj = sp.coo_matrix(adj)
    rowsum = np.array(adj.sum(1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    return adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt).astype(np.float32).todense()

def asym_adj(adj):
    adj = sp.coo_matrix(adj)
    rowsum = np.array(adj.sum(1), dtype=np.float32).flatten()
    d_inv = np.power(rowsum, -1).flatten()
    d_inv[np.isinf(d_inv)] = 0.  # numpy 除法，分母为0时自动处理为inf
    d_mat= sp.diags(d_inv)
    return d_mat.dot(adj).astype(np.float32).todense()  # .todense()将稀疏矩阵转为稠密矩阵

def calculate_normalized_laplacian(adj):
    """
    # L = D^-1/2 (D-A) D^-1/2 = I - D^-1/2 A D^-1/2
    # D = diag(A 1)
    :param adj:
    :return:
    """
    adj = sp.coo_matrix(adj)
    d = np.array(adj.sum(1))
    d_inv_sqrt = np.power(d, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    normalized_laplacian = sp.eye(adj.shape[0]) - adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt).tocoo()
    return normalized_laplacian

def calculate_scaled_laplacian(adj_mx, lambda_max=2, undirected=True):
    if undirected:
        adj_mx = np.maximum.reduce([adj_mx, adj_mx.T])
    L = calculate_normalized_laplacian(adj_mx)
    if lambda_max is None:
        lambda_max, _ = linalg.eigsh(L, 1, which='LM')
        lambda_max = lambda_max[0]
    L = sp.csr_matrix(L)
    M, _ = L.shape
    I = sp.identity(M, format='csr', dtype=L.dtype)
    L = (2 / lambda_max * L) - I
    return L.astype(np.float32).todense()

def load_pickle(pickle_file):
    try:
        with open(pickle_file, 'rb') as f:
            pickle_data = pickle.load(f)
    except UnicodeDecodeError as e:
        with open(pickle_file, 'rb') as f:
            pickle_data = pickle.load(f, encoding='latin1')
    except Exception as e:
        print('Unable to load data ', pickle_file, ':', e)
        raise
    return pickle_data

def load_adj(pkl_filename, adjtype):
    sensor_ids, sensor_id_to_ind, adj_mx = load_pickle(pkl_filename)
    if adjtype == "scalap":  # ??????????????
        adj = [calculate_scaled_laplacian(adj_mx)]
    elif adjtype == "normlap":  # 标准化的拉普拉斯矩阵 L = I - D^-1/2 A D^-1/2
        adj = [calculate_normalized_laplacian(adj_mx).astype(np.float32).todense()]
    elif adjtype == "symnadj":  # 对称的标准化的邻接矩阵
        adj = [sym_adj(adj_mx)]
    elif adjtype == "transition":  # 无向图：转移矩阵P
        adj = [asym_adj(adj_mx)]
    elif adjtype == "doubletransition":  # 有向图：前向转移矩阵Pf和后向转移矩阵Pb
        adj = [asym_adj(adj_mx), asym_adj(np.transpose(adj_mx))]
    elif adjtype == "identity":  # 单位矩阵，无路网信息
        adj = [np.diag(np.ones(adj_mx.shape[0])).astype(np.float32)]
    else:
        error = 0
        assert error, "adj type not defined"
    return sensor_ids, sensor_id_to_ind, adj


# def load_dataset(dataset_dir, batch_size, valid_batch_size= None, test_batch_size=None):
#     data = {}
#     for category in ['train', 'val', 'test']:
#         cat_data = np.load(os.path.join(dataset_dir, category + '.npz'))
#         data['x_' + category] = cat_data['x']
#         data['y_' + category] = cat_data['y']
#     scaler = StandardScaler(mean=data['x_train'][..., 0].mean(), std=data['x_train'][..., 0].std())
#     # Data format
#     for category in ['train', 'val', 'test']:
#         data['x_' + category][..., 0] = scaler.transform(data['x_' + category][..., 0])
#     data['train_loader'] = DataLoader(data['x_train'], data['y_train'], batch_size)
#     data['val_loader'] = DataLoader(data['x_val'], data['y_val'], valid_batch_size)
#     data['test_loader'] = DataLoader(data['x_test'], data['y_test'], test_batch_size)
#     data['scaler'] = scaler
#     return data

# y_mode: 'activity'/'churn'
def load_dataset(dataset_dir, batch_size, valid_batch_size= None, test_batch_size=None, y_mode='activity',
                 train_type='train_2'):
    data = {}
    for category in [train_type, 'val', 'test']:
        cat_data = np.load(os.path.join(dataset_dir, category + '.npz'))
        data['x_' + category] = cat_data['x'].astype(np.float32)
        data['y_activity_' + category] = cat_data['y_activity'].astype(np.float32)
        data['y_churn_' + category] = cat_data['y_churn'].astype(np.float32)
        data['p_'+category] = cat_data['p'].astype(np.float32)  #  转移矩阵
        data['y_activity_mask_' + category] = cat_data['y_activity_mask'].astype(np.float32)
        data['y_churn_mask_' + category] = cat_data['y_churn_mask'].astype(np.float32)
        data['context_' + category] = cat_data['context'].astype(np.float32)
    scaler_list = []
    for i in range(data['x_'+train_type].shape[-1]):
        scaler = StandardScaler(mean=data['x_'+train_type][..., i].mean(), std=data['x_'+train_type][..., i].std())
        scaler_list.append(scaler)
    activity_array = 2 * data['x_'+train_type][...,0] + data['x_'+train_type][...,1] + 3 * data['x_'+train_type][...,2] + \
                     5 * data['x_'+train_type][...,3] + 4 * data['x_'+train_type][...,4]
    activity_scaler = StandardScaler(mean=activity_array.mean(), std=activity_array.std())
    context_scaler_list = []
    # for i in range(data['context_'+train_type].shape[-1]):
    #     scaler = StandardScaler(mean=data['context_'+train_type][..., i].mean(), std=data['context_'+train_type][..., i].std())
    #     context_scaler_list.append(scaler)

    # Data format
    for category in [train_type, 'val', 'test']:
        for i in range(data['x_'+train_type].shape[-1]):
            data['x_' + category][..., i] = scaler_list[i].transform(data['x_' + category][..., i])
        # for i in range(data['context_'+train_type].shape[-1]):
        #     data['context_' + category][..., i] = context_scaler_list[i].transform(data['context_' + category][..., i])
    data['scaler_list'] = scaler_list
    # data['context_scaler_list'] = context_scaler_list
    if y_mode == 'activity':
        data['train_loader'] = DataLoader(data['x_'+train_type], data['y_activity_'+train_type],data['p_'+train_type],
                                          data['y_activity_mask_'+train_type],data['context_'+train_type], batch_size)
        data['val_loader'] = DataLoader(data['x_val'], data['y_activity_val'], data['p_val'],
                                        data['y_activity_mask_val'],data['context_val'], valid_batch_size)
        data['test_loader'] = DataLoader(data['x_test'], data['y_activity_test'], data['p_test'],
                                         data['y_activity_mask_test'],data['context_test'], test_batch_size)
        data['y_scaler'] = activity_scaler
    else: # y_mode == 'churn'
        data['train_loader'] = DataLoader(data['x_'+train_type], data['y_churn_'+train_type], data['p_'+train_type],
                                          data['y_churn_mask_'+train_type],

                                          data['context_'+train_type], batch_size)
        data['val_loader'] = DataLoader(data['x_val'], data['y_churn_val'], data['p_val'],
                                        data['y_churn_mask_val'], data['context_val'], valid_batch_size)
        data['test_loader'] = DataLoader(data['x_test'], data['y_churn_test'], data['p_test'],
                                         data['y_churn_mask_test'],data['context_test'], test_batch_size)
        data['y_scaler'] = None
    return data

def masked_mse(preds, labels, mask=None, is_masked=True):
    if not is_masked:
        loss = (preds-labels)**2
        loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
        return torch.mean(loss)
    else:
        if mask is None:
            print('ERROR: \'mask\' must be given if \'is_masked=True\'!')
            return
        mask = (mask > 0.0)
        mask = mask.float()
        if torch.mean(mask) > 0:
            mask /= torch.mean(mask)
        mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
        loss = (preds - labels) ** 2
        loss = loss * mask
        loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
        return torch.mean(loss)

def masked_rmse(preds, labels, mask=None, is_masked=True):
    return torch.sqrt(masked_mse(preds=preds, labels=labels, mask=mask, is_masked=is_masked))


def masked_mae(preds, labels, mask=None, is_masked=True):
    if not is_masked:
        loss = torch.abs(preds-labels)
        loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
        return torch.mean(loss)
    else:
        if mask is None:
            print('ERROR: \'mask\' must be given if \'is_masked=True\'!')
            return
        mask = (mask > 0.0)
        mask = mask.float()
        if torch.mean(mask) > 0:
            mask /= torch.mean(mask)
        mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
        loss = torch.abs(preds-labels)
        loss = loss * mask
        loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
        return torch.mean(loss)


def masked_mape(preds, labels, mask=None, is_masked=True):
    # labels = torch.clamp(labels, 0.1, float(torch.max(labels)))
    if not is_masked:
        labels = torch.clamp(labels, 0.5, float(torch.max(labels)))
        loss = torch.abs(preds-labels)/labels
        loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
        return torch.mean(loss)
    else:
        if mask is None:
            print('ERROR: \'mask\' must be given if \'is_masked=True\'!')
            return
        mask = (mask > 0.0)
        mask = mask.float()
        mask = torch.where(labels==0.0,torch.zeros_like(mask),mask)
        if torch.mean(mask) > 0:
            mask /= torch.mean(mask)
        mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
        loss = torch.abs(preds-labels)/labels
        loss = loss * mask
        loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
        return torch.mean(loss)


def metric(pred, real, mask=None, is_masked=True):
    mae = masked_mae(pred,real,mask,is_masked).item()
    mape = masked_mape(pred,real,mask,is_masked).item()
    rmse = masked_rmse(pred,real,mask,is_masked).item()
    return mae,mape,rmse


# 二分类交叉熵损失函数
def masked_bce(preds, labels, mask=None, is_masked=True):
    loss = nn.BCELoss(reduction='mean')
    if not is_masked:
        return loss(preds, labels)
    else:
        if mask is None:
            print('ERROR: \'mask\' must be given if \'is_masked=True\'!')
            return
        mask = (mask > 0.0)
        mask = mask.float()
        masked_preds = preds * mask
        masked_labels = labels * mask
        masked_preds = torch.where(torch.isnan(masked_preds), torch.zeros_like(masked_preds), masked_preds)
        masked_labels = torch.where(torch.isnan(masked_labels), torch.zeros_like(masked_labels), masked_labels)
        return loss(masked_preds, masked_labels) / torch.mean(mask)


class MaskedAcc():
    def __init__(self):
        self.clear()

    def clear(self):
        # 初始化变量
        self._acc_sum = 0
        self._sample_num = 0

    def update(self, preds, labels, threshold=0.5, mask=None, is_masked=True): # preds, labels, threshold=0.5, mask=None, is_masked=True
        preds = preds.cpu().numpy()
        labels = labels.cpu().numpy()
        preds = np.array(preds >= threshold)
        preds = preds.astype(np.float32)
        if not is_masked:
            num_nodes = preds.shape[2]
            preds = np.squeeze(preds).flatten().astype(np.int32)
            labels = np.squeeze(labels).flatten().astype(np.int32)
            self._acc_sum += accuracy_score(labels, preds) * num_nodes
            self._sample_num += num_nodes
        else:
            if mask is None:
                print('ERROR: \'mask\' must be given if \'is_masked=True\'!')
                return
            mask = mask.cpu().numpy()
            mask = np.array(mask > 0.0)
            mask = mask.astype(np.float32)
            mask = np.squeeze(mask).astype(np.int32)
            preds = np.squeeze(preds).astype(np.int32)
            labels = np.squeeze(labels).astype(np.int32)

            if len(labels.shape) == 1:
                mask = np.expand_dims(mask,axis=0)
                preds = np.expand_dims(preds, axis=0)
                labels = np.expand_dims(labels, axis=0)
            for i in range(preds.shape[0]):
                valid_index = np.sum(mask[i])
                self._acc_sum += accuracy_score(labels[i][:valid_index], preds[i][:valid_index]) * valid_index
                self._sample_num += valid_index  # 根据有效节点数加权平均

    def eval(self):
        return self._acc_sum / self._sample_num


class MaskedPrecision():
    def __init__(self):
        self.eps = sys.float_info.min
        self.clear()

    def clear(self):
        self._true_positives = 0  # 预测为正类，真实为正类
        self._pred_positives = 0  # 预测为正类数量

    def update(self, preds, labels, threshold=0.5, mask=None, is_masked=True):
        preds = preds.cpu().numpy()
        labels = labels.cpu().numpy()
        preds = np.array(preds >= threshold)
        preds = preds.astype(np.float32)
        if not is_masked:
            preds = np.squeeze(preds).flatten().astype(np.int32)
            labels = np.squeeze(labels).flatten().astype(np.int32)
            self._pred_positives += preds.sum()
            self._true_positives += (preds * labels).sum()
        else:
            if mask is None:
                print('ERROR: \'mask\' must be given if \'is_masked=True\'!')
                return
            mask = mask.cpu().numpy()
            mask = np.array(mask > 0.0)
            mask = mask.astype(np.float32)
            masked_preds = preds * mask
            masked_labels = labels * mask
            masked_preds = np.squeeze(masked_preds).astype(np.int32)
            masked_labels = np.squeeze(masked_labels).astype(np.int32)
            self._pred_positives += masked_preds.sum()
            self._true_positives += (masked_preds * masked_labels).sum()

    def eval(self):
        if self._pred_positives == 0.:
            return 0.
        else:
            return self._true_positives / (self._pred_positives + self.eps)


class MaskedRecall():
    def __init__(self):
        self.eps = sys.float_info.min
        self.clear()

    def clear(self):
        self._true_positives = 0  # 预测为正类，真实为正类
        self._actual_positives = 0  # 真实为正类数量

    def update(self, preds, labels, threshold=0.5, mask=None, is_masked=True):
        preds = preds.cpu().numpy()
        labels = labels.cpu().numpy()
        preds = np.array(preds >= threshold)
        preds = preds.astype(np.float32)
        if not is_masked:
            preds = np.squeeze(preds).flatten().astype(np.int32)
            labels = np.squeeze(labels).flatten().astype(np.int32)
            self._actual_positives += labels.sum()
            self._true_positives += (preds * labels).sum()
        else:
            if mask is None:
                print('ERROR: \'mask\' must be given if \'is_masked=True\'!')
                return
            mask = mask.cpu().numpy()
            mask = np.array(mask > 0.0)
            mask = mask.astype(np.float32)
            masked_preds = preds * mask
            masked_labels = labels * mask
            masked_preds = np.squeeze(masked_preds).astype(np.int32)
            masked_labels = np.squeeze(masked_labels).astype(np.int32)
            self._actual_positives += masked_labels.sum()
            self._true_positives += (masked_preds * masked_labels).sum()

    def eval(self):
        if self._actual_positives == 0.:
            return 0.
        else:
            return self._true_positives / (self._actual_positives + self.eps)


class MaskedF1():
    def __init__(self):
        self.eps = sys.float_info.min
        self.clear()

    def clear(self):
        self._pred_positives = 0
        self._true_positives = 0
        self._actual_positives = 0

    def update(self, preds, labels, threshold=0.5, mask=None, is_masked=True):
        preds = preds.cpu().numpy()
        labels = labels.cpu().numpy()
        preds = np.array(preds >= threshold)
        preds = preds.astype(np.float32)
        if not is_masked:
            preds = np.squeeze(preds).flatten().astype(np.int32)
            labels = np.squeeze(labels).flatten().astype(np.int32)
            self._pred_positives += preds.sum()
            self._actual_positives += labels.sum()
            self._true_positives += (preds * labels).sum()
        else:
            if mask is None:
                print('ERROR: \'mask\' must be given if \'is_masked=True\'!')
                return
            mask = mask.cpu().numpy()
            mask = np.array(mask > 0.0)
            mask = mask.astype(np.float32)
            masked_preds = preds * mask
            masked_labels = labels * mask
            masked_preds = np.squeeze(masked_preds).astype(np.int32)
            masked_labels = np.squeeze(masked_labels).astype(np.int32)
            self._pred_positives += masked_preds.sum()
            self._actual_positives += masked_labels.sum()
            self._true_positives += (masked_preds * masked_labels).sum()

    def eval(self):
        if self._actual_positives == 0. or self._pred_positives == 0.:
            return 0.
        else:
            return 2 * self._true_positives / (self._actual_positives + self._pred_positives + self.eps)


class MaskedAUC():
    def __init__(self):
        self.clear()

    def clear(self):
        self._auc_sum = 0
        self._sample_num = 0

    def update(self, preds, labels, threshold=0.5, mask=None, is_masked=True):
        preds = preds.cpu().numpy()
        labels = labels.cpu().numpy()
        preds = np.array(preds >= threshold)
        preds = preds.astype(np.float32)
        if not is_masked:
            preds = np.squeeze(preds).flatten().astype(np.int32)
            labels = np.squeeze(labels).flatten().astype(np.int32)
            self._auc_sum += roc_auc_score(labels,preds)
            self._sample_num += 1
        else:
            if mask is None:
                print('ERROR: \'mask\' must be given if \'is_masked=True\'!')
                return
            mask = mask.cpu().numpy()
            mask = np.array(mask > 0.0)
            mask = mask.astype(np.float32)
            mask = np.squeeze(mask).astype(np.int32)
            preds = np.squeeze(preds).astype(np.int32)
            labels = np.squeeze(labels).astype(np.int32)

            if len(labels.shape) == 1:
                mask = np.expand_dims(mask, axis=0)
                preds = np.expand_dims(preds, axis=0)
                labels = np.expand_dims(labels, axis=0)

            for i in range(preds.shape[0]):
                valid_index = np.sum(mask[i])
                try:
                    auc_score = roc_auc_score(labels[i][:valid_index], preds[i][:valid_index])
                except ValueError:
                    auc_score = 0.0
                self._auc_sum += auc_score
                self._sample_num += 1

    def eval(self):
        return self._auc_sum / self._sample_num


def masked_acc(preds, labels, threshold=0.5, mask=None, is_masked=True):
    preds = preds >= threshold
    preds = preds.float()
    if not is_masked:
        preds = torch.squeeze(preds).cpu().numpy()
        labels = torch.squeeze(labels).cpu().numpy()
        sum = 0.0
        for i in range(preds.shape[0]):
            sum += accuracy_score(labels[i],preds[i])
        return sum / preds.shape[0]
    else:
        if mask is None:
            print('ERROR: \'mask\' must be given if \'is_masked=True\'!')
            return
        mask = (mask > 0.0)
        mask = mask.float()
        masked_preds = preds * mask
        masked_labels = labels * mask
        masked_preds = torch.squeeze(masked_preds).cpu().numpy()
        masked_labels = torch.squeeze(masked_labels).cpu().numpy()
        if len(masked_labels.shape)==1:
            masked_preds = np.expand_dims(masked_preds,axis=0)
            masked_labels = np.expand_dims(masked_labels,axis=0)
        # sum0 = 0.0
        sum = 0.0
        valid_index = int(masked_labels.shape[1] * torch.mean(mask))
        for i in range(masked_preds.shape[0]):
            # sum0 += accuracy_score(masked_labels[i], masked_preds[i])
            sum += accuracy_score(masked_labels[i][:valid_index], masked_preds[i][:valid_index])
        return sum / masked_preds.shape[0]


def masked_precision(preds, labels, threshold=0.5, mask=None, is_masked=True):
    preds = preds >= threshold
    preds = preds.float()
    if not is_masked:
        preds = torch.squeeze(preds).cpu().numpy()
        labels = torch.squeeze(labels).cpu().numpy()
        sum = 0.0
        for i in range(preds.shape[0]):
            sum += precision_score(labels[i], preds[i], zero_division=0)
        return sum / preds.shape[0]
    else:
        if mask is None:
            print('ERROR: \'mask\' must be given if \'is_masked=True\'!')
            return
        mask = (mask > 0.0)
        mask = mask.float()
        masked_preds = preds * mask
        masked_labels = labels * mask
        masked_preds = torch.squeeze(masked_preds).cpu().numpy()
        masked_labels = torch.squeeze(masked_labels).cpu().numpy()
        if len(masked_labels.shape)==1:
            masked_preds = np.expand_dims(masked_preds,axis=0)
            masked_labels = np.expand_dims(masked_labels,axis=0)
        sum = 0.0
        valid_index = int(masked_labels.shape[1] * torch.mean(mask))
        for i in range(masked_preds.shape[0]):
            sum += precision_score(masked_labels[i][:valid_index], masked_preds[i][:valid_index], zero_division=0)
        return sum / masked_preds.shape[0]


def masked_recall(preds, labels, threshold=0.5, mask=None, is_masked=True):
    preds = preds >= threshold
    preds = preds.float()
    if not is_masked:
        preds = torch.squeeze(preds).cpu().numpy()
        labels = torch.squeeze(labels).cpu().numpy()
        sum = 0.0
        for i in range(preds.shape[0]):
            sum += recall_score(labels[i], preds[i], zero_division=0)
        return sum / preds.shape[0]
    else:
        if mask is None:
            print('ERROR: \'mask\' must be given if \'is_masked=True\'!')
            return
        mask = (mask > 0.0)
        mask = mask.float()
        masked_preds = preds * mask
        masked_labels = labels * mask
        masked_preds = torch.squeeze(masked_preds).cpu().numpy()
        masked_labels = torch.squeeze(masked_labels).cpu().numpy()
        if len(masked_labels.shape)==1:
            masked_preds = np.expand_dims(masked_preds,axis=0)
            masked_labels = np.expand_dims(masked_labels,axis=0)
        sum = 0.0
        valid_index = int(masked_labels.shape[1] * torch.mean(mask))
        for i in range(masked_preds.shape[0]):
            sum += recall_score(masked_labels[i][:valid_index], masked_preds[i][:valid_index], zero_division=0)
        return sum / masked_preds.shape[0]


def masked_f1(preds, labels, threshold=0.5, mask=None, is_masked=True):
    preds = preds >= threshold
    preds = preds.float()
    if not is_masked:
        preds = torch.squeeze(preds).cpu().numpy()
        labels = torch.squeeze(labels).cpu().numpy()
        sum = 0.0
        for i in range(preds.shape[0]):
            sum += f1_score(labels[i], preds[i], zero_division=0)
        return sum / preds.shape[0]
    else:
        if mask is None:
            print('ERROR: \'mask\' must be given if \'is_masked=True\'!')
            return
        mask = (mask > 0.0)
        mask = mask.float()
        masked_preds = preds * mask
        masked_labels = labels * mask
        masked_preds = torch.squeeze(masked_preds).cpu().numpy()
        masked_labels = torch.squeeze(masked_labels).cpu().numpy()
        if len(masked_labels.shape)==1:
            masked_preds = np.expand_dims(masked_preds,axis=0)
            masked_labels = np.expand_dims(masked_labels,axis=0)
        sum = 0.0
        valid_index = int(masked_labels.shape[1] * torch.mean(mask))
        for i in range(masked_preds.shape[0]):
            sum += f1_score(masked_labels[i][:valid_index], masked_preds[i][:valid_index], zero_division=0)
        return sum / masked_preds.shape[0]


def masked_auc(preds, labels, threshold=0.5, mask=None, is_masked=True):
    preds = preds >= threshold
    preds = preds.float()
    if not is_masked:
        preds = torch.squeeze(preds).cpu().numpy()
        labels = torch.squeeze(labels).cpu().numpy()
        sum = 0.0
        for i in range(preds.shape[0]):
            try:
                auc_score = roc_auc_score(labels[i], preds[i])
            except ValueError:
                auc_score = 0.0
            sum += auc_score
        return sum / preds.shape[0]
    else:
        if mask is None:
            print('ERROR: \'mask\' must be given if \'is_masked=True\'!')
            return
        mask = (mask > 0.0)
        mask = mask.float()
        masked_preds = preds * mask
        masked_labels = labels * mask
        masked_preds = torch.squeeze(masked_preds).cpu().numpy()
        masked_labels = torch.squeeze(masked_labels).cpu().numpy()
        if len(masked_labels.shape)==1:
            masked_preds = np.expand_dims(masked_preds,axis=0)
            masked_labels = np.expand_dims(masked_labels,axis=0)
        sum = 0.0
        valid_index = int(masked_labels.shape[1] * torch.mean(mask))
        for i in range(masked_preds.shape[0]):
            try:
                auc_score = roc_auc_score(masked_labels[i][:valid_index], masked_preds[i][:valid_index])
            except ValueError:
                auc_score = 0.0
            sum += auc_score
        return sum / masked_preds.shape[0]


def binary_metric(pred, real, threshold=0.5, mask=None, is_masked=True):
    acc = masked_acc(pred,real,threshold,mask,is_masked)
    precision = masked_precision(pred,real,threshold,mask,is_masked)
    recall = masked_recall(pred,real,threshold,mask,is_masked)
    f1 = masked_f1(pred,real,threshold,mask,is_masked)
    auc = masked_auc(pred,real,threshold,mask,is_masked)
    return acc, precision, recall, f1, auc
