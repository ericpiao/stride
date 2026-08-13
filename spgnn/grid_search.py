import torch
import numpy as np
import argparse
import time
import random
import util
import matplotlib.pyplot as plt
from engine import trainer
from draw_activity_curves import draw_activity_curves
from util import StandardScaler,DataLoader,metric,MaskedAcc,MaskedPrecision,MaskedRecall,MaskedF1,MaskedAUC
import os, shutil
import psutil
from settings import *


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# 获取参数的所有组合
def get_param_combinations(params_dict):
    ret = []
    if len(params_dict.keys()) == 1:
        name = ''
        for key in params_dict.keys():
            name = key
        for val in params_dict[name]:
            ret.append({name:val})
        return ret
    else:
        new_params_dict = params_dict.copy()
        first_param = ''
        for key in params_dict.keys():
            first_param = key
            # break
        new_params_dict.pop(first_param)
        results = get_param_combinations(new_params_dict)
        for val in params_dict[first_param]:
            for result in results:
                tmp = result
                tmp[first_param] = val
                ret.append(tmp.copy())
        return ret



'''# 迭代法
def get_param_combinations2(params_dict):
    combinations = []  # 由字典组成的列表，每个字典存储不同参数的【一种】取值
    for key in params_dict.keys():  # 每遍历到一种参数，就要根据旧组合和新的参数的可能取值生成新的组合
        new_combinations = []  # 注意 new_combinations的初始化位置！！！
        for value in params_dict[key]:  # 遍历当前参数的每一个值进行组合
            if len(combinations) == 0:  # 当旧组合数为0时，表示是一开始的状态，组合数等于第一个参数的取值个数
                new_combinations.append({key:value})
            else:
                for comb in combinations:  # 遍历之前参数形成的组合
                    new_comb = comb.copy() # 保留原有的组合结果
                    new_comb[key]=value  # 加入当前参数的取值形成新的组合
                    new_combinations.append(new_comb)
        combinations = new_combinations  # 再赋值给combinations，以便后续迭代
    # 输出
    print(len(combinations))
    for item in combinations:
        print(item)
    return combinations'''


# 执行一次训练
def run(dataloader,params_dict,seed=42,device='cuda:0',epochs=100,predict_type='activity',binary_threshold=0.15,
        adjtype='transition',in_dim=8, input_length=12, output_length=18,nhid=32,dropout=0.3,learning_rate=0.001,
        weight_decay=0.0001,gcn_bool=True,addaptadj=False,
        lr_decay=False,lr_decay_epochs=400,lr_decay_multiplier=0.1,lr_decay_min=0.0001,temp_dir='./temp'):
    # set seed
    set_seed(seed)

    if not os.path.exists(temp_dir):
        os.makedirs(temp_dir)
    else:
        filenames = os.listdir(temp_dir)
        for filename in filenames:
            if filename.find('.pth')==-1:
                print('ERROR: temp_dir error!')
                return
    # load data
    device = torch.device(device)

    y_scaler = dataloader['y_scaler']

    adjinit = None
    if isinstance(binary_threshold,list):
        threshold = binary_threshold[0]
    else:
        threshold = binary_threshold

    if isinstance(epochs,list):
        _epochs_list = sorted(epochs)
        epochs_list = []
        for e in _epochs_list:  # 去重
            if e not in epochs_list:
                epochs_list.append(e)
    else:
        epochs_list = [epochs]
    max_epochs = epochs_list[-1]
    epochs_index = 0

    if adjtype == "doubletransition":
        supports_len = 2
    else:
        supports_len = 1

    if predict_type == 'churn':
        output_length = 1

    if 'dilation_conv' in params_dict.keys() and params_dict['dilation_conv'] == False: # 不使用扩张卷积
        num_layers = 1
    else:  # 默认使用扩张卷积
        num_layers = 2

    end_conv_count = params_dict.get('end_conv_count', 2)
    use_gate = params_dict.get('use_gate', False)
    weight_init = params_dict.get('weight_init', 'Normal')  # 'KaimingUniform'
    bias_init = params_dict.get('bias_init', 'Normal')
    weight_mode = params_dict.get('weight_mode', 1)
    bias_mode = params_dict.get('bias_mode', 0)
    kernel_size = params_dict.get('kernel_size', 2)
    dilation_multiplier = params_dict.get('dilation_multiplier', 2)
    random_walk_order = params_dict.get('random_walk_order', 2)
    context_dim = params_dict.get('context_dim', 4)
    context_use_gate = params_dict.get('context_use_gate', True)
    context_combine_mode = params_dict.get('context_combine_mode', 'add')
    context_accumulate = params_dict.get('context_accumulate', False)
    num_attention_head = params_dict.get('num_attention_head',3)
    multi_head_mode = params_dict.get('multi_head_mode','concat')
    bn_after_combine = params_dict.get('bn_after_combine',False)
    attention_activation = params_dict.get('attention_activation','leaky_relu')
    use_context = params_dict.get('use_context', True)
    use_attention = params_dict.get('use_attention', True)

    engine = trainer(y_scaler, in_dim, output_length, nhid, dropout,
                     learning_rate, weight_decay, device, supports_len, gcn_bool, addaptadj,
                     adjinit, predict_type, threshold, input_length,end_conv_count,num_layers,use_gate,
                     weight_init=weight_init,bias_init=bias_init,weight_mode=weight_mode,bias_mode=bias_mode,
                     kernel_size=kernel_size,dilation_multiplier=dilation_multiplier,random_walk_order=random_walk_order,
                     context_dim=context_dim,context_use_gate=context_use_gate,context_combine_mode=context_combine_mode,
                     context_accumulate=context_accumulate,
                     num_attention_head=num_attention_head, multi_head_mode=multi_head_mode,
                     bn_after_combine=bn_after_combine, attention_activation=attention_activation,
                     use_context=use_context,use_attention=use_attention
                     )

    print("start a new training process...", flush=True)
    train_time = []  # 存储每个epoch中训练集训练的时间

    time_hour_count = 0

    epochs_results = dict()

    # 两层嵌套的循环，外层是epochs轮，每轮有若干batch
    # print('learning_rate:',learning_rate)
    for i in range(1, max_epochs + 1):
        if lr_decay and (i-1) % lr_decay_epochs == 0:
            lr = max(lr_decay_min, learning_rate * (lr_decay_multiplier ** ((i-1) // lr_decay_epochs)))
            print('learning_rate:',lr)
            for g in engine.optimizer.param_groups:
                g['lr'] = lr
        train_loss = []
        train_mape = []
        train_rmse = []
        train_acc, train_precision, train_recall = [], [], []
        t1 = time.time()
        dataloader['train_loader'].shuffle()
        # enumerate() 函数用于将一个可遍历的数据对象(如列表、元组或字符串)组合为一个索引序列，同时列出数据下标和数据
        for iter, (x, y, p, mask, context) in enumerate(dataloader['train_loader'].get_iterator()):  # (x,y) 是一个batch的数据
            # x: (batch_size, input_length, num_nodes, input_dim)
            # y: (batch_size, output_length, num_nodes, output_dim)
            # context: (batch_size, input_length, context_dim)
            trainx = torch.Tensor(x).to(device)
            trainx = trainx.transpose(1, 3)
            trainy = torch.Tensor(y).to(device)
            trainy = trainy.transpose(1, 3)
            train_context = torch.Tensor(context).to(device)
            train_context = train_context.transpose(1, 2)
            # train_context: (batch_size, context_dim, input_length) 即(n,c',l)
            # trainx: (batch_size, input_dim, num_nodes, input_length)   即 (n,c,v,l)
            # trainy: (batch_size, output_dim, num_nodes, output_length)
            train_mask = torch.Tensor(mask).to(device)
            train_mask = train_mask.transpose(1, 3)
            if adjtype == "identity":  # 单位矩阵，无结构信息
                trainp = np.diag(np.ones(p.shape[2])).astype(np.float32)
                trainp = np.repeat(np.expand_dims(trainp, axis=0), p.shape[1], axis=0)
                trainp = np.repeat(np.expand_dims(trainp, axis=0), p.shape[0], axis=0)
            elif adjtype == 'transition':
                trainp = p
            elif adjtype == 'static_transition':
                trainp = np.mean(p, axis=1)
                trainp = np.repeat(np.expand_dims(trainp, axis=1), p.shape[1], axis=1)
            trainp = torch.Tensor(trainp).to(device)
            supports = [trainp]

            metrics = engine.train(trainx, supports, trainy[:, 0, :, :],train_mask,train_context)
            if predict_type == 'activity':
                train_loss.append(metrics[0])
                train_mape.append(metrics[1])
                train_rmse.append(metrics[2])
            else:
                train_loss.append(metrics[0])
                train_acc.append(metrics[1])
                train_precision.append(metrics[2])
                train_recall.append(metrics[3])

        t2 = time.time()
        train_time.append(t2 - t1)

        if predict_type == 'activity':
            mtrain_loss = np.mean(train_loss)
            mtrain_mape = np.mean(train_mape)
            mtrain_rmse = np.mean(train_rmse)

            log = 'Epoch: {:03d}, Train Loss: {:.4f}, Train MAPE: {:.4f}, Train RMSE: {:.4f}, Training Time: {:.4f}/epoch'
            print(
                log.format(i, mtrain_loss, mtrain_mape, mtrain_rmse, (t2 - t1)),
                flush=True)
        else:
            mtrain_loss = np.mean(train_loss)
            mtrain_acc = np.mean(train_acc)
            mtrain_precision = np.mean(train_precision)
            mtrain_recall = np.mean(train_recall)

            log = 'Epoch: {:03d}, Train Loss: {:.4f}, Train Accuracy: {:.4f}, Train Precision: {:.4f}, ' \
                  'Train Recall: {:.4f}, Training Time: {:.4f}/epoch'
            print(log.format(i, mtrain_loss, mtrain_acc, mtrain_precision, mtrain_recall, (t2 - t1)), flush=True)

        if i == epochs_list[epochs_index]:
            if epochs_index < len(epochs_list)-1:
                epochs_index += 1
            torch.save(engine.model.state_dict(),temp_dir+"/epoch_" + str(i) + ".pth")

        if int(i * (t2 - t1))//3600 > time_hour_count:
            time_hour_count += 1
            print('------------------------------------Sleep time: 300 seconds!--------------------------------------')
            time.sleep(300)

    print("Average Training Time: {:.4f} secs/epoch".format(np.mean(train_time)))

    if predict_type == 'activity':
        val_y = torch.Tensor(dataloader['y_activity_val']).to(device)
        val_y = val_y.transpose(1, 3)[:, 0, :, :]  # realy: (num_samples, num_nodes, output_length)
        val_mask = torch.Tensor(dataloader['y_activity_mask_val']).to(device)
        val_mask = val_mask.transpose(1, 3)[:, 0, :, :]
    else:
        val_y = torch.Tensor(dataloader['y_churn_val']).to(device)
        val_y = val_y[:, 0, :, 0]
        val_mask = torch.Tensor(dataloader['y_churn_mask_val']).to(device)
        val_mask = val_mask[:, 0, :, 0]

    for e_index in range(len(epochs_list)):
        print('\nEpochs = {}'.format(epochs_list[e_index]))
        engine.model.load_state_dict(torch.load(temp_dir+'/epoch_'+str(epochs_list[e_index])+'.pth'))
        set_seed(seed)  # 固定验证前随机数种子
        outputs = []
        for iter, (x, y, p, mask,context) in enumerate(dataloader['val_loader'].get_iterator()):
            val_x = torch.Tensor(x).to(device)  # x: (batch_size, input_length, num_nodes, input_dim)
            val_x = val_x.transpose(1, 3)
            if adjtype == "identity":  # 单位矩阵，无结构信息
                val_p = np.diag(np.ones(p.shape[2])).astype(np.float32)
                val_p = np.repeat(np.expand_dims(val_p, axis=0), p.shape[1], axis=0)
                val_p = np.repeat(np.expand_dims(val_p, axis=0), p.shape[0], axis=0)
            elif adjtype == 'transition':
                val_p = p
            elif adjtype == 'static_transition':
                val_p = np.mean(p, axis=1)
                val_p = np.repeat(np.expand_dims(val_p, axis=1), p.shape[1], axis=1)
            val_p = torch.Tensor(val_p).to(device)
            supports = [val_p]
            val_context = torch.Tensor(context).to(device)
            val_context = val_context.transpose(1,2)
            iter_val_mask = torch.Tensor(mask).to(device)
            iter_val_mask = iter_val_mask.transpose(1,3)
            with torch.no_grad():  # 在该模块下，所有计算得出的tensor的requires_grad都自动设置为False,反向传播时就不会自动求导了，因此大大节约了显存或者说内存
                preds = engine.model(val_x, val_context, supports, iter_val_mask).transpose(1, 3)
            if predict_type == 'activity':
                preds = preds[:, 0, :, :]
            else:
                preds = preds[:, 0, :, 0]
            outputs.append(preds)
        pred_y = torch.cat(outputs, dim=0)
        pred_y = pred_y[:val_y.size(0), ...]

        if predict_type == 'activity':
            results = metric(pred_y, val_y, val_mask, True)
            results = list(results)
            epochs_results[epochs_list[e_index]] = results.copy()
            log = 'Validation MAE: {:.4f}, Validation MAPE: {:.4f}, Validation RMSE: {:.4f}'
            print(log.format(results[0], results[1], results[2]))
        else:
            _acc, _precision, _recall, _f1_score, _auc = (
                util.MaskedAcc(),
                util.MaskedPrecision(),
                util.MaskedRecall(),
                util.MaskedF1(),
                util.MaskedAUC()
            )
            if not isinstance(binary_threshold, list):
                _acc.update(pred_y, val_y, binary_threshold, val_mask, True)
                _precision.update(pred_y, val_y, binary_threshold, val_mask, True)
                _recall.update(pred_y, val_y, binary_threshold, val_mask, True)
                _f1_score.update(pred_y, val_y, binary_threshold, val_mask, True)
                _auc.update(pred_y, val_y, binary_threshold, val_mask, True)
                results = [_acc.eval(), _precision.eval(), _recall.eval(), _f1_score.eval(), _auc.eval()]
                log = 'Validation Accuracy: {:.4f}, Validation Precision: {:.4f}, Validation Recall: {:.4f}, Validation F1_score: {:.4f}, ' \
                      'Validation AUC: {:.4f}'
                print(log.format(results[0], results[1], results[2], results[3], results[4]))
            else:
                results = []
                for threshold in binary_threshold:
                    _acc.clear()
                    _precision.clear()
                    _recall.clear()
                    _f1_score.clear()
                    _auc.clear()
                    _acc.update(pred_y, val_y, threshold, val_mask, True)
                    _precision.update(pred_y, val_y, threshold, val_mask, True)
                    _recall.update(pred_y, val_y, threshold, val_mask, True)
                    _f1_score.update(pred_y, val_y, threshold, val_mask, True)
                    _auc.update(pred_y, val_y, threshold, val_mask, True)
                    result = [_acc.eval(), _precision.eval(), _recall.eval(), _f1_score.eval(), _auc.eval()]
                    log = 'Threshold = {:.3f}, Validation Accuracy: {:.4f}, Validation Precision: {:.4f}, Validation Recall: {:.4f}, Validation F1_score: {:.4f}, ' \
                          'Validation AUC: {:.4f}'
                    print(log.format(threshold, result[0], result[1], result[2], result[3], result[4]))
                    results.append(list(result))
            epochs_results[epochs_list[e_index]] = results.copy()

    shutil.rmtree(temp_dir)  # 清空temp文件夹
    os.makedirs(temp_dir)

    # 返回不同epochs下验证集在不同threshold时的预测性能指标
    return epochs_results


def load_train_val(data_path,batch_size, valid_batch_size= None,y_type='activity',cv=None,cv_valid_index=0):
    data={}
    if cv is None:
        for category in ['train', 'val']:
            cat_data = np.load(os.path.join(data_path, category + '.npz'))
            data['x_'+category] = cat_data['x'].astype(np.float32)
            data['y_'+y_type+'_'+category] = cat_data['y_'+y_type].astype(np.float32)
            data['p_' + category] = cat_data['p'].astype(np.float32)
            data['y_' + y_type + '_mask_' + category] = cat_data['y_' + y_type + '_mask'].astype(np.float32)
            data['context_' + category] = cat_data['context'].astype(np.float32)
    else:
        if cv_valid_index < 0 or cv_valid_index >= cv:
            print('ERROR: \'cv_valid_index\' out of range!')
            return
        cat_data = np.load(os.path.join(data_path,'train.npz'))
        num_samples = cat_data['x'].shape[0]
        val_left = (num_samples // cv) * cv_valid_index
        val_right = (num_samples // cv) * (cv_valid_index + 1)
        data['x_val'],data['y_'+y_type+'_val'],data['p_val'],data['y_'+y_type+'_mask_val'],data['context_val'] = (
            cat_data['x'][val_left:val_right].astype(np.float32),
            cat_data['y_'+y_type][val_left:val_right].astype(np.float32),
            cat_data['p'][val_left:val_right].astype(np.float32),
            cat_data['y_'+y_type+'_mask'][val_left:val_right].astype(np.float32),
            cat_data['context'][val_left:val_right].astype(np.float32)
        )
        data['x_train'],data['y_'+y_type+'_train'],data['p_train'],data['y_'+y_type+'_mask_train'],data['context_train'] = (
            np.concatenate((cat_data['x'][:val_left],cat_data['x'][val_right:]),axis=0).astype(np.float32),
            np.concatenate((cat_data['y_'+y_type][:val_left], cat_data['y_'+y_type][val_right:]), axis=0).astype(np.float32),
            np.concatenate((cat_data['p'][:val_left], cat_data['p'][val_right:]), axis=0).astype(np.float32),
            np.concatenate((cat_data['y_'+y_type+'_mask'][:val_left], cat_data['y_'+y_type+'_mask'][val_right:]), axis=0).astype(np.float32),
            np.concatenate((cat_data['context'][:val_left], cat_data['context'][val_right:]), axis=0).astype(np.float32)
        )
    # print(
    #     data['x_train'].shape,data['x_val'].shape,'\n',
    #     data['y_'+y_type+'_train'].shape,data['y_'+y_type+'_val'].shape,'\n',
    #     data['p_train'].shape, data['p_val'].shape, '\n',
    #     data['y_' + y_type + '_mask_train'].shape, data['y_' + y_type + '_mask_val'].shape, '\n'
    # )
    scaler_list = []
    for i in range(data['x_train'].shape[-1]):
        scaler = StandardScaler(mean=data['x_train'][..., i].mean(), std=data['x_train'][..., i].std())
        scaler_list.append(scaler)
    context_scaler_list = []
    for i in range(data['context_train'].shape[-1]):
        scaler = StandardScaler(mean=data['context_train'][..., i].mean(), std=data['context_train'][..., i].std())
        context_scaler_list.append(scaler)
    activity_array = 2 * data['x_train'][..., 0] + data['x_train'][..., 1] + 3 * data['x_train'][..., 2] + \
                     5 * data['x_train'][..., 3] + 4 * data['x_train'][..., 4]
    activity_scaler = StandardScaler(mean=activity_array.mean(), std=activity_array.std())
    for category in ['train', 'val']:
        for i in range(data['x_train'].shape[-1]):
            data['x_' + category][..., i] = scaler_list[i].transform(data['x_' + category][..., i])
        for i in range(data['context_train'].shape[-1]):
            data['context_' + category][..., i] = context_scaler_list[i].transform(data['context_' + category][..., i])
    data['scaler_list'] = scaler_list
    data['train_loader'] = DataLoader(data['x_train'], data['y_'+y_type+'_train'], data['p_train'],
                                      data['y_'+y_type+'_mask_train'],data['context_train'], batch_size)
    data['val_loader'] = DataLoader(data['x_val'], data['y_'+y_type+'_val'], data['p_val'], data['y_'+y_type+'_mask_val'],
                                    data['context_val'],valid_batch_size)
    if y_type == 'activity':
        data['y_scaler'] = activity_scaler
    else:
        data['y_scaler'] = None
    return data


def gird_search_for_gwn(data_path,param_grid,output_length=18,use_cv=False,cv=5,predict_type='activity',scoring='mae',
                        adjtype='transition',in_dim=8, input_length=17, save_path=None,
                        lr_decay=False,lr_decay_epochs=400,lr_decay_multiplier=0.1,lr_decay_min=0.0001,
                        temp_dir='./temp',params_dict=None,gcn_bool=True):
    if params_dict is None:
        params_dict = {}
    # default values
    default_params = {}
    default_params['epochs'] = [150]
    default_params['batch_size'] = [16]
    default_params['nhid'] = [32]
    default_params['learning_rate'] = [0.01]
    default_params['dropout'] = [0.3]
    default_params['weight_decay'] = [0.0001]
    default_params['binary_threshold'] = [0.15]

    if predict_type=='activity':
        scoring_index = {
            'mae':0,
            'mape':1,
            'rmse':2
        }
    else:
        scoring_index = {
            'acc':0,
            'precision':1,
            'recall':2,
            'f1':3,
            'auc':4
        }
    if scoring not in scoring_index.keys():
        print('ERROR: scoring \''+scoring+'\' is not expected!')
        return

    if isinstance(param_grid, dict):
        param_grid = [param_grid]
    fit_count = 0
    for _params_dict in param_grid:
        tmp_count = 1
        for _params in _params_dict.keys():
            if _params == 'binary_threshold' or _params == 'epochs':
                continue
            tmp_count *= len(_params_dict[_params])
        fit_count += tmp_count

    best_params = {}
    best_score_dict = {}
    if predict_type == 'activity':
        best_score = float('inf')
    else:
        best_score = 0.0

    if save_path is None:
        save_path = '.'
    filename = save_path+ '/grid_search_'+predict_type+'_'+time.strftime('%Y-%m-%d_%H-%M-%S', time.localtime())
    if use_cv:
        filename += '_cv_'+str(cv)+'.txt'
    else:
        filename += '.txt'
    with open(filename, 'w', encoding='utf-8')as file:
        if lr_decay:
            file.write('lr_decay, '+str(lr_decay_epochs)+', '+str(lr_decay_multiplier)+', '+str(lr_decay_min)+'\n')
        file.write(str(params_dict)+'\n')
        file.write('Fit,\t'+scoring+',\tdetailed params\n')

    if not use_cv:
        print('FIT COUNT:',fit_count)
        print('-------------------------------------------------------------------------------------------')
        f = 1
        for _params_dict in param_grid:
            tmp_params = default_params.copy()
            for _params in _params_dict.keys():
                tmp_params[_params] = _params_dict[_params]
            threshold_list = tmp_params['binary_threshold']
            if len(threshold_list) > 1 or predict_type == 'activity':
                tmp_params.pop('binary_threshold')
            epochs_list = tmp_params['epochs']
            if len(epochs_list) > 1:
                tmp_params.pop('epochs')
            param_combs = get_param_combinations(tmp_params)
            for param_comb in param_combs:
                if 'epochs' in param_comb.keys():
                    print('\nFit',str(f)+'/'+str(fit_count)+':',param_comb)
                else:
                    print('\nFit', str(f) + '/' + str(fit_count) + ':', param_comb, 'max_epochs =',max(epochs_list))
                f += 1
                epochs = epochs_list
                batch_size = param_comb['batch_size']
                nhid = param_comb['nhid']
                learning_rate = param_comb['learning_rate']
                dropout = param_comb['dropout']
                weight_decay = param_comb['weight_decay']
                if len(threshold_list) == 1:
                    binary_threshold = param_comb['binary_threshold']
                else:
                    binary_threshold = threshold_list

                dataloader = load_train_val(data_path,batch_size,batch_size,predict_type,cv=None)
                t1 = time.time()
                epochs_results = run(dataloader,params_dict,epochs=epochs,predict_type=predict_type,binary_threshold=binary_threshold,
                              adjtype=adjtype,in_dim=in_dim,output_length=output_length,nhid=nhid,
                              dropout=dropout,learning_rate=learning_rate,weight_decay=weight_decay,input_length=input_length,
                              lr_decay=lr_decay,lr_decay_epochs=lr_decay_epochs,lr_decay_multiplier=lr_decay_multiplier,
                              lr_decay_min=lr_decay_min,temp_dir=temp_dir,gcn_bool=gcn_bool)
                t2 = time.time()
                print("Total time spent: {:.4f}".format(t2 - t1))
                for e in epochs_list:
                    results = epochs_results[e]
                    if len(threshold_list) == 1:
                        score = results[scoring_index[scoring]]
                        score_dict = {}
                        for s in scoring_index.keys():
                            score_dict[s] = results[scoring_index[s]]
                        with open(filename,'a',encoding='utf-8')as file:
                            line = str(f-1)+',\t'+"{0:.4f}".format(score)+',\t'+str(param_comb)+'\n'
                            if 'epochs' not in param_comb.keys():
                                line = str(f-1)+',\t'+"{0:.4f}".format(score)+',\t'+str(param_comb)+', epochs = '+ str(e) +'\n'
                            file.write(line)
                            file.write('\t'+str(score_dict)+'\n')
                        if predict_type == 'activity':
                            if score < best_score:
                                best_params = param_comb.copy()
                                best_params['epochs'] = e
                                best_score = score
                                best_score_dict = score_dict.copy()
                        else:
                            if score > best_score:
                                best_params = param_comb.copy()
                                best_params['epochs'] = e
                                best_score = score
                                best_score_dict = score_dict.copy()
                    else:
                        for j in range(len(results)):
                            result = results[j]
                            threshold = threshold_list[j]
                            score = result[scoring_index[scoring]]
                            score_dict = {}
                            for s in scoring_index.keys():
                                score_dict[s] = result[scoring_index[s]]
                            with open(filename, 'a', encoding='utf-8')as file:
                                line = str(f - 1) + ',\t' + "{0:.4f}".format(score) + ',\t' + str(param_comb) +\
                                       ', threshold = '+ str(threshold) +'\n'
                                if 'epochs' not in param_comb.keys():
                                    line = str(f - 1) + ',\t' + "{0:.4f}".format(score) + ',\t' + str(
                                        param_comb) + ', epochs = ' + str(e) + ', threshold = '+ str(threshold) +'\n'
                                file.write(line)
                                file.write('\t' + str(score_dict) + '\n')
                            if predict_type == 'activity':
                                if score < best_score:
                                    best_params = param_comb.copy()
                                    best_params['epochs'] = e
                                    best_score = score
                                    best_score_dict = score_dict.copy()
                            else:
                                if score > best_score:
                                    best_params = param_comb.copy()
                                    best_params['binary_threshold'] = threshold
                                    best_params['epochs'] = e
                                    best_score = score
                                    best_score_dict = score_dict.copy()
                if (f - 1) % 5 == 0 and f - 1 < fit_count:
                    sleep_time = (t2 - t1)//3
                elif f - 1 < fit_count:
                    sleep_time = (t2 - t1)//6
                else:
                    sleep_time = 0
                print('sleep time:',sleep_time,'seconds')
                time.sleep(sleep_time)
        with open(filename, 'a', encoding='utf-8')as file:
            file.write('best '+scoring+':'+str(best_score)+',\t'+'best_params:'+str(best_params)+'\n')
            file.write('best scores:'+str(best_score_dict)+'\n')
        print('\nbest '+scoring+':'+str(best_score)+',\t'+'best_params:'+str(best_params))

        return filename
    else:
        if cv <= 0 or cv > 10:
            print('ERROR: number of cross_validation is out of range!')
            return
        print('FIT COUNT: '+str(cv)+' folders * '+str(fit_count)+' fits = '+ str(cv*fit_count)+' fits')
        print('-------------------------------------------------------------------------------------------')
        f = 1
        for _params_dict in param_grid:
            tmp_params = default_params.copy()
            for _params in _params_dict.keys():
                tmp_params[_params] = _params_dict[_params]
            threshold_list = tmp_params['binary_threshold']
            if len(threshold_list) > 1 or predict_type == 'activity':
                tmp_params.pop('binary_threshold')
            epochs_list = tmp_params['epochs']
            if len(epochs_list) > 1:
                tmp_params.pop('epochs')
            param_combs = get_param_combinations(tmp_params)
            for param_comb in param_combs:
                epochs = epochs_list
                batch_size = param_comb['batch_size']
                nhid = param_comb['nhid']
                learning_rate = param_comb['learning_rate']
                dropout = param_comb['dropout']
                weight_decay = param_comb['weight_decay']
                if len(threshold_list) == 1:
                    binary_threshold = param_comb['binary_threshold']
                else:
                    binary_threshold = threshold_list

                cv_score_lists = []  # epochs_count * threshold_count
                results_lists = []
                for e_index in range(len(epochs_list)):
                    cv_score_list = []
                    results_list = []
                    if len(threshold_list) > 1:
                        for j in range(len(threshold_list)):
                            cv_score_list.append([])
                            results_list.append([])
                    cv_score_lists.append(cv_score_list.copy())
                    results_lists.append(results_list.copy())
                for c in range(cv):
                    if 'epochs' in param_comb.keys():
                        print('\nFit', str((f-1)//cv + 1) + '/' + str(fit_count)+'; Folder '+str((f-1)%cv + 1) + '/' +
                              str(cv) + ':', param_comb)
                    else:
                        print('\nFit', str((f - 1) // cv + 1) + '/' + str(fit_count) + '; Folder ' + str(
                            (f - 1) % cv + 1) + '/' + str(cv) + ':', param_comb, 'max_epochs =', max(epochs_list))
                    f += 1
                    dataloader = load_train_val(data_path, batch_size, batch_size, predict_type, cv=cv, cv_valid_index=c)
                    t1 = time.time()
                    epochs_results = run(dataloader,params_dict, epochs=epochs, predict_type=predict_type,
                                  binary_threshold=binary_threshold,
                                  adjtype=adjtype, in_dim=in_dim, output_length=output_length,
                                  nhid=nhid,dropout=dropout, learning_rate=learning_rate, weight_decay=weight_decay,
                                  input_length=input_length,
                                  lr_decay=lr_decay, lr_decay_epochs=lr_decay_epochs,
                                  lr_decay_multiplier=lr_decay_multiplier,
                                  lr_decay_min=lr_decay_min,temp_dir=temp_dir,
                                  gcn_bool=gcn_bool)
                    t2 = time.time()
                    print("Total time spent: {:.4f}".format(t2 - t1))
                    for e_index in range(len(epochs_list)):
                        results = epochs_results[epochs_list[e_index]]
                        if len(threshold_list) == 1:
                            cv_score_lists[e_index].append(results[scoring_index[scoring]])
                            results_lists[e_index].append(list(results))
                        else:
                            for k in range(len(results)):
                                cv_score_lists[e_index][k].append(results[k][scoring_index[scoring]])
                                results_lists[e_index][k].append(results[k])
                    if (f - 1) % 5 == 0 and f - 1 < fit_count:
                        sleep_time = (t2 - t1) // 3
                    elif f - 1 < fit_count * cv:
                        sleep_time = (t2 - t1) // 10
                    else:
                        sleep_time = 0
                    print('sleep time:', sleep_time, 'seconds')
                    time.sleep(sleep_time)
                for e_index in range(len(epochs_list)):
                    cv_score_list = cv_score_lists[e_index]
                    results_list = results_lists[e_index]
                    if len(threshold_list) == 1:
                        score = np.mean(np.array(cv_score_list))
                        mean_score_list = []
                        results_arr = np.array(results_list)
                        for i in range(results_arr.shape[1]):
                            mean_score_list.append(np.mean(results_arr[:,i]))
                        score_dict = {}
                        for s in scoring_index.keys():
                            score_dict[s] = mean_score_list[scoring_index[s]]

                        with open(filename,'a',encoding='utf-8')as file:
                            line = str((f-2)//cv + 1)+',\t'+"{0:.4f}".format(score)+',\t'+str(param_comb)+'\n'
                            if 'epochs' not in param_comb.keys():
                                line = str((f-2)//cv + 1)+',\t'+"{0:.4f}".format(score)+',\t'+str(param_comb)+\
                                       ', epochs = '+str(epochs_list[e_index])+'\n'
                            file.write(line)
                            file.write('\t' + str(score_dict) + '\n')

                        if predict_type == 'activity':
                            if score < best_score:
                                best_params = param_comb.copy()
                                best_params['epochs'] = epochs_list[e_index]
                                best_score = score
                                best_score_dict = score_dict.copy()
                        else:
                            if score > best_score:
                                best_params = param_comb.copy()
                                best_params['epochs'] = epochs_list[e_index]
                                best_score = score
                                best_score_dict = score_dict.copy()
                    else:
                        for j in range(len(threshold_list)):
                            threshold = threshold_list[j]
                            score = np.mean(np.array(cv_score_list[j]))
                            mean_score_list = []
                            results_arr = np.array(results_list[j])
                            for i in range(results_arr.shape[1]):
                                mean_score_list.append(np.mean(results_arr[:, i]))
                            score_dict = {}
                            for s in scoring_index.keys():
                                score_dict[s] = mean_score_list[scoring_index[s]]

                            with open(filename, 'a', encoding='utf-8')as file:
                                line = str((f - 2) // cv + 1) + ',\t' + "{0:.4f}".format(score) + ',\t' + \
                                       str(param_comb) + ', threshold = '+ str(threshold) +'\n'
                                if 'epochs' not in param_comb.keys():
                                    line = str((f - 2) // cv + 1) + ',\t' + "{0:.4f}".format(score) + ',\t' + \
                                           str(param_comb) + ', epochs = ' + str(epochs_list[e_index])+\
                                           ', threshold = '+ str(threshold) +'\n'
                                file.write(line)
                                file.write('\t' + str(score_dict) + '\n')

                            if predict_type == 'activity':
                                if score < best_score:
                                    best_params = param_comb.copy()
                                    best_params['epochs'] = epochs_list[e_index]
                                    best_score = score
                                    best_score_dict = score_dict.copy()
                            else:
                                if score > best_score:
                                    best_params = param_comb.copy()
                                    best_params['binary_threshold'] = threshold
                                    best_params['epochs'] = epochs_list[e_index]
                                    best_score = score
                                    best_score_dict = score_dict.copy()
        with open(filename, 'a', encoding='utf-8')as file:
            file.write('best '+scoring+':'+str(best_score)+',\t'+'best_params:'+str(best_params)+'\n')
            file.write('best scores:' + str(best_score_dict) + '\n')
        print('\nbest '+scoring+':'+str(best_score)+',\t'+'best_params:'+str(best_params))
        return filename


if __name__ == '__main__':
    input_length = 17
    repo_id = 17371412
    churn_limit_weeks = 18
    edge_normalization = 'none'

    params_dict = {}
    params_dict['weight_init'] = "Normal"  # "KaimingUniform"
    params_dict['bias_init'] = "Normal"
    params_dict['weight_mode'] = 1
    params_dict['bias_mode'] = 0
    params_dict['kernel_size'] = 2
    params_dict['dilation_multiplier'] = 2
    params_dict['random_walk_order'] = 2
    params_dict['context_dim'] = 4  ##############后续改为直接读取数据形式
    params_dict['context_use_gate'] = True
    params_dict['context_combine_mode'] = 'linear'  # 'add'
    params_dict['context_accumulate'] = True  # False
    params_dict['num_attention_head'] = 4
    params_dict['multi_head_mode'] = 'concat'
    params_dict['bn_after_combine'] = False,
    params_dict['attention_activation'] = 'leaky_relu'
    params_dict['use_context'] = True
    params_dict['use_attention'] = True

    # params_dict['end_conv_count'] = 1
    # params_dict['dilation_conv'] = False
    # params_dict['use_gate'] = False

    data_path = GRID_SEARCH_DATA_PATH + '/REPO-' + str(repo_id) + '-' + edge_normalization +'/input_data'
    save_path = './gridsearch/' + str(repo_id) + '_' + str(input_length) + '_' + params_dict['weight_init'] + '_' + str(
        params_dict['weight_mode']) + '_' + params_dict['bias_init'] + '_' + str(
        params_dict['bias_mode']) + '_order_' + str(
        params_dict['random_walk_order']) + '_edge_' + edge_normalization + '_combine_' + params_dict[
                    'context_combine_mode'] + '_accumulate_' + str(params_dict['context_accumulate'])
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    # train_data = np.load(data_path + '/train.npz')
    # num_nodes = train_data['x'].shape[2]
    # print('num_nodes:', num_nodes)
    use_cv = False

    lr_decay = False
    lr_decay_epochs = 400
    lr_decay_multiplier = 0.1
    lr_decay_min = 0.0001
    gcn_bool=True
    adjtype = 'transition'

    params_grid = [  # 学习率衰减600 0.1 0.0001
        {
            'learning_rate': [0.01],
            'batch_size': [16],  # [8, 16, 32, 64],
            'nhid': [16],  # [32,64],
            'epochs': [2,4,6,8,10],  # 400,1200
            'weight_decay': [0.00001],  # [0.0001, 0.001],
            'dropout': [0.2],  # [0.1,0.15,0.25,0.3,0.35],#[0.15,0.1,0.2,0.25,0.3,0.35,0.4,0.5],
            'binary_threshold': [0.45, 0.5, 0.55, 0.575, 0.6, 0.625, 0.65, 0.675, 0.7, 0.75]  # 0.45
        },
    ]
    # epochs较少时，尽可能使recall偏高，通过增大epochs来增大precision
    predict_type = 'churn'
    scoring = 'f1'  # acc, precision, recall, f1, auc

    # process = psutil.Process(pid)
    # sleep_time = 0
    # while (process.is_running()):
    #     process = psutil.Process(pid)
    #     sleep_time += 300
    #     print('sleep time:', sleep_time)
    #     time.sleep(300)
    gird_search_for_gwn(data_path, params_grid, churn_limit_weeks, use_cv, 5, predict_type, scoring, in_dim=8,
                        input_length=input_length,
                        lr_decay=lr_decay, lr_decay_epochs=lr_decay_epochs, lr_decay_multiplier=lr_decay_multiplier,
                        lr_decay_min=lr_decay_min, save_path=save_path,temp_dir='./temp_'+str(repo_id),
                        params_dict=params_dict,gcn_bool=gcn_bool,adjtype=adjtype)