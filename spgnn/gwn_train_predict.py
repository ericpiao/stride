import torch
import numpy as np
import time,datetime
import util
import os,shutil
import csv
from collections import Counter

from draw_activity_curves import draw_activity_curves
from engine import trainer
from grid_search import set_seed
# from draw_activity_curves import draw_activity_curves
# from get_open_search.util import id_login_mapping,id_login,get_table_initial,DEBUG
import sys
import json
from settings import *


class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')

    def __call__(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1

        return self.counter >= self.patience

def train_gwn(params_dict,try_different_threshold=False):
    early_stopping = EarlyStopping(patience=15, min_delta=0.001)
    # set seed
    set_seed(params_dict['seed'])
    # load data
    device = torch.device(params_dict['device'])

    # util.load_dataset: 加载数据集，返回字典，包含train_loader,val_loader,test_loader（DataLoader类型）和scaler（StandardScaler类型）
    dataloader = util.load_dataset(params_dict['data_dir'], params_dict['batch_size'],
                                   params_dict['batch_size'], params_dict['batch_size'],
                                   params_dict['predict_type'],train_type='train_2')
    # scaler_list = dataloader['scaler_list']  # 根据训练集的mean和std确定的scaler，用于统一标准化和逆标准化
    y_scaler = dataloader['y_scaler']
    # supports = [torch.tensor(i).to(device) for i in adj_mx]

    if not os.path.exists(params_dict['save_dir']):
        os.makedirs(params_dict['save_dir'])
    if not os.path.exists(params_dict['results_dir']):
        os.makedirs(params_dict['results_dir'])

    print(params_dict)

    # if args.randomadj:  # 随机初始化自适应邻接矩阵，adjinit即gwnet的初始化参数aptinit
    #     adjinit = None
    # else:
    #     adjinit = supports[0]
    # if args.aptonly:  # 如果路网信息未知，仅使用自适应邻接矩阵
    #     supports = None

    #这个阈值threshold相当于一个超参数，在时空预测任务中，验证某个二值化阈值是否“好”，本质上是要判断这个阈值生成的图结构（邻接矩阵）是否能更好地支持预测模型的学习与泛化能力。
    adjinit = None
    threshold = params_dict['binary_threshold']
    threshold_list = np.linspace(start=max(0.,params_dict['binary_threshold']-0.15),
                                 stop=min(1.,params_dict['binary_threshold']+0.15),
                                 num=round((min(1.,params_dict['binary_threshold']+0.15)-
                                            max(0.,params_dict['binary_threshold']-0.15))/0.025+1)).tolist()
    if min(threshold_list) > 0.0:
        threshold_list.append(max(0.,float("{:.2f}".format(params_dict['binary_threshold'] - 0.2))))
    if min(threshold_list) > 0.0:
        threshold_list.append(max(0.,float("{:.2f}".format(params_dict['binary_threshold'] - 0.25))))
    if max(threshold_list) < 1.0:
        threshold_list.append(min(1.0,float("{:.2f}".format(params_dict['binary_threshold'] + 0.2))))
    if max(threshold_list) < 1.0:
        threshold_list.append(min(1.0,float("{:.2f}".format(params_dict['binary_threshold'] + 0.25))))
    threshold_list = sorted(threshold_list)
    print("Threshold list:",threshold_list)
    if params_dict['adjtype'] == "doubletransition":
        supports_len = 2
    else:
        supports_len = 1

    if params_dict['predict_type'] == 'activity':#预测churn
        output_length = params_dict['seq_length_y']
    else:
        output_length = 1

    if 'dilation_conv' in params_dict.keys() and params_dict['dilation_conv'] == False: # 不使用扩张卷积
        num_layers = 1
    else:  # 默认使用扩张卷积
        num_layers = 2

    end_conv_count = params_dict.get('end_conv_count', 2)
    use_gate = params_dict.get('use_gate', True)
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
    num_attention_head = params_dict.get('num_attention_head', 4)
    multi_head_mode = params_dict.get('multi_head_mode', 'concat')
    bn_after_combine = params_dict.get('bn_after_combine', False)
    attention_activation = params_dict.get('attention_activation', 'leaky_relu')
    use_context = params_dict.get('use_context', True)
    use_attention = params_dict.get('use_attention', True)
    attention_type = params_dict.get('attention_type', 'attention')

    engine = trainer(y_scaler, params_dict['in_dim'], output_length, params_dict['nhid'],
                     params_dict['dropout'], params_dict['learning_rate'], params_dict['weight_decay'], device,
                     supports_len, params_dict['gcn_bool'], params_dict['addaptadj'], adjinit,
                     params_dict['predict_type'], threshold, params_dict['input_length'],
                     end_conv_count=end_conv_count, num_layers=num_layers, use_gate=use_gate, weight_init=weight_init,
                     bias_init=bias_init, weight_mode=weight_mode, bias_mode=bias_mode, kernel_size=kernel_size,
                     dilation_multiplier=dilation_multiplier, random_walk_order=random_walk_order,
                     context_dim=context_dim, context_use_gate=context_use_gate,
                     context_combine_mode=context_combine_mode, context_accumulate=context_accumulate,
                     num_attention_head=num_attention_head,multi_head_mode=multi_head_mode,
                     bn_after_combine=bn_after_combine,attention_activation=attention_activation,
                     use_context=use_context, use_attention=use_attention,attention_type=attention_type)


    print("start training...",flush=True)
    his_loss =[]  # 存储验证集的平均loss
    val_time = []  # 存储每个epoch中验证集评估的时间
    train_time = []  # 存储每个epoch中训练集训练的时间

    # 两层嵌套的循环，外层是epochs轮，每轮有若干batch
    for i in range(1,params_dict['epochs']+1):
        if params_dict['lr_decay'] and (i - 1) % params_dict['lr_decay_epochs'] == 0:
            lr = max(params_dict['lr_decay_min'], params_dict['learning_rate'] *
                     (params_dict['lr_decay_multiplier'] ** ((i - 1) // params_dict['lr_decay_epochs'])))
            print('learning_rate:', lr)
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
            # x:( B,T,N,C) Batch, Time, Number, p个特征
            trainx = torch.Tensor(x).to(device)
            trainx= trainx.transpose(1, 3)#trainx:(B,T,N,C) - >( B,C,N,T)
            trainy = torch.Tensor(y).to(device)
            trainy = trainy.transpose(1, 3)#trany:(B,T,N,1) -> (B,1,N,T)
            train_context = torch.Tensor(context).to(device)
            train_context = train_context.transpose(1, 2)#train_context:(B,T,C) - >(B,C,T)
            # train_context: (batch_size, context_dim, input_length) 即(n,c',l)
            # trainx: (batch_size, input_dim, num_nodes, input_length)   即 (n,c,v,l)
            # trainy: (batch_size, output_dim, num_nodes, output_length)
            train_mask = torch.Tensor(mask).to(device)
            train_mask = train_mask.transpose(1, 3)#train_mask(B,1,N,1)->(B,1,N,1)
            if params_dict['adjtype'] == "identity":  # 单位矩阵，无结构信息
                trainp = np.diag(np.ones(p.shape[2])).astype(np.float32)
                trainp = np.repeat(np.expand_dims(trainp,axis=0),p.shape[1],axis=0)
                trainp = np.repeat(np.expand_dims(trainp, axis=0), p.shape[0], axis=0)
            elif params_dict['adjtype'] == 'transition':
                trainp = p #trainp:(B,T,N,N)
            elif params_dict['adjtype'] == 'static_transition':
                trainp = np.mean(p,axis=1)
                trainp = np.repeat(np.expand_dims(trainp, axis=1), p.shape[1], axis=1)
            trainp = torch.Tensor(trainp).to(device)
            supports = [trainp] #supports:(1,B,T,N,N)


             # 预测时仅预测活跃度！trainy[:,0,:,:]: (batch_size, num_nodes, output_length)
            if params_dict['predict_type'] == 'activity':
                metrics = engine.train(trainx, supports, trainy[:, 0, :, :], train_mask, train_context)
                train_loss.append(metrics[0])
                train_mape.append(metrics[1])
                train_rmse.append(metrics[2])
                if (iter+1) % params_dict['print_every'] == 0:
                    log = 'Iter: {:03d}, Train Loss: {:.4f}, Train MAPE: {:.4f}, Train RMSE: {:.4f}'
                    print(log.format(iter, train_loss[-1], train_mape[-1], train_rmse[-1]), flush=True)
            else:
                metrics = engine.train(trainx, supports, trainy[:, :, :, :], train_mask, train_context)
                train_loss.append(metrics[0])

                train_acc.append(metrics[1])
                train_precision.append(metrics[2])
                train_recall.append(metrics[3])
                if (iter+1) % params_dict['print_every'] == 0:
                    log = 'Iter: {:03d}, Train Loss: {:.4f}, Train Accuracy: {:.4f}, Train Precision: {:.4f}, ' \
                          'Train Recall: {:.4f}'
                    print(log.format(iter, train_loss[-1], train_acc[-1], train_precision[-1], train_recall[-1]),
                          flush=True)
                if early_stopping(metrics[0]):
                    print("Early stopping triggered")
                    break
        t2 = time.time()
        train_time.append(t2-t1)
        #validation
        valid_loss = []
        valid_mape = []
        valid_rmse = []
        valid_acc, valid_precision, valid_recall = util.MaskedAcc(), util.MaskedPrecision(), util.MaskedRecall()


        s1 = time.time()
        for iter, (x, y, p, mask, context) in enumerate(dataloader['val_loader'].get_iterator()):########val_loader
            testx = torch.Tensor(x).to(device)
            testx = testx.transpose(1, 3)
            testy = torch.Tensor(y).to(device)
            testy = testy.transpose(1, 3)
            test_context = torch.Tensor(context).to(device)
            test_context = test_context.transpose(1, 2)
            test_mask = torch.Tensor(mask).to(device)
            test_mask = test_mask.transpose(1, 3)
            if params_dict['adjtype'] == "identity":  # 单位矩阵，无结构信息
                testp = np.diag(np.ones(p.shape[2])).astype(np.float32)
                testp = np.repeat(np.expand_dims(testp,axis=0),p.shape[1],axis=0)
                testp = np.repeat(np.expand_dims(testp, axis=0), p.shape[0], axis=0)
            elif params_dict['adjtype'] == 'transition':
                testp = p
            elif params_dict['adjtype'] == 'static_transition':
                testp = np.mean(p,axis=1)
                testp = np.repeat(np.expand_dims(testp, axis=1), p.shape[1], axis=1)
            testp = torch.Tensor(testp).to(device)
            supports = [testp]
            eval_ret = engine.eval(testx, supports, testy[:,0,:,:], test_mask, test_context)
            if params_dict['predict_type'] == 'activity':
                valid_loss.append(eval_ret[0])
                valid_mape.append(eval_ret[1])
                valid_rmse.append(eval_ret[2])
            else:
                valid_loss.append(eval_ret[0])
                valid_pred = eval_ret[1]
                valid_acc.update(valid_pred,testy,threshold=threshold,mask=test_mask)
                valid_precision.update(valid_pred,testy,threshold=threshold,mask=test_mask)
                valid_recall.update(valid_pred,testy,threshold=threshold,mask=test_mask)

        s2 = time.time()
        log = 'Epoch: {:03d}, Inference Time: {:.4f} secs'
        print(log.format(i,(s2-s1)))
        val_time.append(s2-s1)
        if params_dict['predict_type'] == 'activity':
            mtrain_loss = np.mean(train_loss)
            mtrain_mape = np.mean(train_mape)
            mtrain_rmse = np.mean(train_rmse)

            mvalid_loss = np.mean(valid_loss)
            mvalid_mape = np.mean(valid_mape)
            mvalid_rmse = np.mean(valid_rmse)
            his_loss.append(mvalid_loss)

            log = 'Epoch: {:03d}, Train Loss: {:.4f}, Train MAPE: {:.4f}, Train RMSE: {:.4f}, Valid Loss: {:.4f}, Valid MAPE: {:.4f}, Valid RMSE: {:.4f}, Training Time: {:.4f}/epoch'
            print(log.format(i, mtrain_loss, mtrain_mape, mtrain_rmse, mvalid_loss, mvalid_mape, mvalid_rmse, (t2 - t1)),flush=True)
        else:
            mtrain_loss = np.mean(train_loss)
            mtrain_acc = np.mean(train_acc)
            mtrain_precision = np.mean(train_precision)
            mtrain_recall = np.mean(train_recall)

            mvalid_loss = np.mean(valid_loss)
            mvalid_acc = valid_acc.eval()
            mvalid_precision = valid_precision.eval()
            mvalid_recall = valid_recall.eval()
            his_loss.append(mvalid_loss)

            log = 'Epoch: {:03d}, Train Loss: {:.4f}, Train Accuracy: {:.4f}, Train Precision: {:.4f}, ' \
                  'Train Recall: {:.4f}, Valid Loss: {:.4f}, Valid Accuracy: {:.4f}, Valid Precision: {:.4f}, ' \
                  'Valid Recall: {:.4f}, Training Time: {:.4f}/epoch'
            print(log.format(i, mtrain_loss, mtrain_acc, mtrain_precision, mtrain_recall, mvalid_loss, mvalid_acc,
                             mvalid_precision, mvalid_recall, (t2 - t1)), flush=True)

    torch.save(engine.model, params_dict['save_dir']+'/'+
               str(params_dict['input_length'])+'_'+str(params_dict['epochs'])+'_'+
               datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')+".pth")

    print("Average Training Time: {:.4f} secs/epoch".format(np.mean(train_time)))
    print("Average Inference Time: {:.4f} secs".format(np.mean(val_time)))

    outputs = []
    if params_dict['predict_type'] == 'activity':
        realy = torch.Tensor(dataloader['y_activity_test']).to(device)
        realy = realy.transpose(1, 3)[:, 0, :, :]  # realy: (num_samples, num_nodes, output_length)
        test_mask = torch.Tensor(dataloader['y_activity_mask_test']).to(device)
        test_mask = test_mask.transpose(1, 3)[:, 0, :, :]
    else:
        realy = torch.Tensor(dataloader['y_churn_test']).to(device)
        realy = realy[:, 0, :, 0]
        test_mask = torch.Tensor(dataloader['y_churn_mask_test']).to(device)
        test_mask = test_mask[:, 0, :, 0]


    for iter, (x, y, p, mask, context) in enumerate(dataloader['test_loader'].get_iterator()):
        testx = torch.Tensor(x).to(device)  # x: (batch_size, input_length, num_nodes, input_dim)
        testx = testx.transpose(1,3)
        test_context = torch.Tensor(context).to(device)
        test_context = test_context.transpose(1, 2)
        if params_dict['adjtype'] == "identity":  # 单位矩阵，无结构信息
            testp = np.diag(np.ones(p.shape[2])).astype(np.float32)
            testp = np.repeat(np.expand_dims(testp, axis=0), p.shape[1], axis=0)
            testp = np.repeat(np.expand_dims(testp, axis=0), p.shape[0], axis=0)
        elif params_dict['adjtype'] == 'transition':
            testp = p
        elif params_dict['adjtype'] == 'static_transition':
            testp = np.mean(p, axis=1)
            testp = np.repeat(np.expand_dims(testp, axis=1), p.shape[1], axis=1)
        testp = torch.Tensor(testp).to(device)
        supports = [testp]
        iter_test_mask = torch.Tensor(mask).to(device)
        iter_test_mask = iter_test_mask.transpose(1, 3)
        with torch.no_grad():  # 在该模块下，所有计算得出的tensor的requires_grad都自动设置为False,反向传播时就不会自动求导了，因此大大节约了显存或者说内存
            preds = engine.model(testx,test_context, supports, iter_test_mask).transpose(1,3)
        if params_dict['predict_type'] == 'activity':
            preds = preds[:, 0, :, :]
        else:
            preds = preds[:, 0, :, 0]
        outputs.append(preds)  # (batch_size, num_nodes, (output_length))

    yhat = torch.cat(outputs,dim=0)
    yhat = yhat[:realy.size(0),...]  # yhat: (num_samples,num_nodes,output_length)

    print("Training finished")

    if params_dict['predict_type'] == 'activity':
        amae = []
        amape = []
        armse = []
        for i in range(params_dict['seq_length_y']):  # 12: seq_length_y
            pred = y_scaler.inverse_transform(yhat[:,:,i])
            real = realy[:,:,i]
            mask = test_mask[:,:,i]
            metrics = util.metric(pred,real,mask,True)
            log = 'Evaluate best model on test data for horizon {:d}, Test MAE: {:.4f}, Test MAPE: {:.4f}, Test RMSE: {:.4f}'
            print(log.format(i+1, metrics[0], metrics[1], metrics[2]))
            amae.append(metrics[0])
            amape.append(metrics[1])
            armse.append(metrics[2])

        log = 'On average over 12 horizons, Test MAE: {:.4f}, Test MAPE: {:.4f}, Test RMSE: {:.4f}'
        print(log.format(np.mean(amae),np.mean(amape),np.mean(armse)))

        testx = torch.Tensor(dataloader['x_test'])
        testx = 2 * testx[...,[0]] + testx[...,[1]] + 3 * testx[...,[2]] + \
                5 * testx[...,[3]] + 4 * testx[...,[4]]
        testx = testx.transpose(1, 3)[:, 0, :, :]
        best_sample_ind = 0
        min_mae = float('inf')
        preds = y_scaler.inverse_transform(yhat)
        for i in range(realy.shape[0]):
            tmp_mae = util.masked_mae(preds[i,:,:],realy[i,:,:],test_mask[i,:,:], True)
            if tmp_mae < min_mae:
                best_sample_ind = i
                min_mae = tmp_mae
        v_index = int(torch.mean(test_mask) * testx.shape[1])
        best_sample_x = torch.squeeze(testx[best_sample_ind,...]).numpy()[:v_index,:]
        best_sample_pred = torch.squeeze(preds[best_sample_ind,...]).cpu().numpy()[:v_index,:]
        best_sample_y = torch.squeeze(realy[best_sample_ind,...]).cpu().numpy()[:v_index,:]
        draw_activity_curves(best_sample_x,best_sample_y,best_sample_pred,save_dir='./activity_figures')
    else:
        _acc, _precision, _recall, _f1_score, _auc = (
            util.MaskedAcc(),
            util.MaskedPrecision(),
            util.MaskedRecall(),
            util.MaskedF1(),
            util.MaskedAUC()
        )
        if not try_different_threshold:
            _acc.update(yhat,realy, mask=test_mask,threshold=threshold)
            _precision.update(yhat,realy, mask=test_mask,threshold=threshold)
            _recall.update(yhat,realy, mask=test_mask,threshold=threshold)
            _f1_score.update(yhat,realy, mask=test_mask,threshold=threshold)
            _auc.update(yhat,realy, mask=test_mask,threshold=threshold)
            results = [_acc.eval(), _precision.eval(), _recall.eval(), _f1_score.eval(), _auc.eval()]
            log = 'Threshold: {:.3f}, Test Accuracy: {:.4f}, Test Precision: {:.4f}, Test Recall: {:.4f}, ' \
                  'Test F1_score: {:.4f}, Test AUC: {:.4f}'
            print(log.format(threshold, results[0], results[1], results[2], results[3], results[4]))
            with open(params_dict['results_dir']+'/'+params_dict['results_filename'],'a',encoding='utf-8')as f:
                f.write(str(params_dict)+'\n')
                f.write(log.format(threshold, results[0], results[1], results[2], results[3], results[4])+'\n')
        else:
            with open(params_dict['results_dir']+'/'+params_dict['results_filename'],'a',encoding='utf-8')as f:
                f.write(str(params_dict)+'\n')
            for threshold in threshold_list:
                _acc.clear()
                _precision.clear()
                _recall.clear()
                _f1_score.clear()
                _auc.clear()
                _acc.update(yhat,realy, mask=test_mask,threshold=threshold)
                _precision.update(yhat,realy, mask=test_mask,threshold=threshold)
                _recall.update(yhat,realy, mask=test_mask,threshold=threshold)
                _f1_score.update(yhat,realy, mask=test_mask,threshold=threshold)
                _auc.update(yhat,realy, mask=test_mask,threshold=threshold)
                results = [_acc.eval(), _precision.eval(), _recall.eval(), _f1_score.eval(), _auc.eval()]
                log = 'Threshold: {:.3f}, Test Accuracy: {:.4f}, Test Precision: {:.4f}, Test Recall: {:.4f}, ' \
                      'Test F1_score: {:.4f}, Test AUC: {:.4f}'
                print(log.format(threshold, results[0], results[1], results[2], results[3], results[4]))
                with open(params_dict['results_dir'] + '/' + params_dict['results_filename'], 'a',
                          encoding='utf-8')as f:
                    f.write(log.format(threshold, results[0], results[1], results[2], results[3], results[4])+'\n')


# def predict_gwn(model_path,predict_data_path,train_data_path,repo_id,device='cuda:0',binary_threshold=0.5):
#     model = torch.load(model_path)
#     predict_data = np.load(predict_data_path+'/predict.npz')
#     train_data = np.load(train_data_path+'/train.npz')
#     x_train = train_data['x'].astype(np.float32)
#     scaler_list = []
#     for i in range(x_train.shape[-1]):
#         scaler = util.StandardScaler(mean=x_train[..., i].mean(), std=x_train[..., i].std())
#         scaler_list.append(scaler)
#     x,p,user_id_arr = predict_data['x'].astype(np.float32),predict_data['p'].astype(np.float32),predict_data['user_id_arr']
#     for i in range(x.shape[-1]):
#         x[..., i] = scaler_list[i].transform(x[..., i])
#     input_weeks = x.shape[1]
#     x = torch.Tensor(x).to(device)
#     x = x.transpose(1,3)
#     p = torch.Tensor(p).to(device)
#     supports = [p]
#     with torch.no_grad():
#         output = model(x,supports).transpose(1,3)  # (num_samples,1,num_nodes,output_length)
#     output = output.squeeze().tolist()  # (num_nodes,)
#     print(len(output))########################################
#
#     binary_output = []
#     for i in range(len(output)):
#         if output[i] < binary_threshold:
#             binary_output.append(0)
#         else:
#             binary_output.append(1)
#     counter = Counter(binary_output)
#     print('predict binary result: 0:',counter[0],', 1:',counter[1])
#
#     new_id_login = id_login
#     if len(new_id_login.keys())==0:
#         if DEBUG == False:
#             for i in range(5): # 其实目的文件main或util都在栈的第4层，但这里为了保险起见，用循环遍历
#                 caller = sys._getframe(i).f_code.co_filename
#                 if "main.py" in caller or "train.py" in caller: # 获取调用栈信息，知道目的是train还是predict，因为train和predict需要的数据时间范围不同
#                     caller = caller.split(os.sep)[-1]
#                     break
#             if 'main.py' in caller:
#                 initial_start = input_weeks * 7 + 180
#                 initial_end = 0
#             else:
#                 initial_start = 3650
#                 initial_end = 0
#             get_table_initial(initial_start, initial_end)
#             new_id_login = id_login
#         else:
#             predict_fake_path = './fake_data/predict.json'
#             with open(predict_fake_path, 'r') as f:
#                 new_id_login = json.load(f)['id_login']
#     print(new_id_login)
#
#     if not os.path.exists('./predict_output'):
#         os.makedirs('./predict_output')
#     with open('./predict_output/' + str(repo_id) + '_' + str(int(time.time())) + ".csv", "w", newline='') as csvfile:
#         writer = csv.writer(csvfile)
#         writer.writerow(["user_id", "username", "pred", "pred_proba"])
#         count_total = 0
#         count_0 = 0
#         count_1 = 0
#         for i in range(user_id_arr.shape[0]):
#             if str(user_id_arr[i]) in new_id_login.keys():
#                 writer.writerow([str(user_id_arr[i]), new_id_login[str(user_id_arr[i])], binary_output[i], output[i]])
#             elif int(user_id_arr[i]) in new_id_login.keys():
#                 writer.writerow([str(user_id_arr[i]), new_id_login[int(user_id_arr[i])], binary_output[i], output[i]])
#             else:
#                 writer.writerow([str(user_id_arr[i]), ' ', binary_output[i], output[i]])
#             count_total += 1
#             if binary_output[i] == 0:
#                 count_0 += 1
#             else:
#                 count_1 += 1
#         writer.writerow(['Total: {}, 0: {}, 1: {}'.format(count_total, count_0, count_1)])


def train(repo_id,train_data_path,edge_normalization='none',input_weeks=17,weight_init='Normal',bias_init='Normal',
          weight_mode=1,bias_mode=0,context_combine_mode='linear',context_accumulate=True,learning_rate=0.01,
          batch_size=16,nhid=16,epochs=10,weight_decay=0.0001,dropout=0.2,binary_threshold=0.5,
          try_different_threshold=True):
    repo_data_path = train_data_path + '/REPO-' + str(repo_id) + '-' + edge_normalization + '/input_data'  # 存储当前仓库输入模型数据的路径
    train_data = np.load(repo_data_path + '/train.npz')
    # num_nodes = train_data['x'].shape[2]  # 619
    context_dim = train_data['context'].shape[2]

    fixed_params_dict = {
        'device': 'cuda:0',
        'predict_type': 'churn',
        'gcn_bool': True,
        'adjtype': 'transition',
        'aptonly': False,
        'addaptadj': False,
        'randomadj': False,
        'seq_length_y': 1,
        'in_dim': 8,
        'print_every': 3,
        'seed': 42,
    }

    key_params_dict = {
        'input_length': input_weeks,
        'learning_rate': learning_rate,
        'batch_size': batch_size,
        'nhid': nhid,
        'dropout': dropout,
        'epochs': epochs,
        'binary_threshold': binary_threshold,
        'weight_decay': weight_decay,
        'lr_decay': False,
        'lr_decay_epochs': 400,
        'lr_decay_min': 0.0001,
        'lr_decay_multiplier': 0.1,
        'data_dir': repo_data_path,
        'save_dir': './models_'+str(repo_id),
        'results_dir': './test_results',
        'results_filename': 'results_'+str(repo_id)+'.txt',
        'weight_init': weight_init,
        'bias_init': bias_init,
        'weight_mode': weight_mode,
        'bias_mode': bias_mode,
        'kernel_size': 2,
        'dilation_multiplier': 2,
        'random_walk_order': 2,
        'context_dim': context_dim,
        'context_use_gate': True,
        'context_combine_mode': context_combine_mode,
        'context_accumulate': context_accumulate
    }

    params_dict = dict(**fixed_params_dict, **key_params_dict)
    train_gwn(params_dict,try_different_threshold=try_different_threshold)


if __name__ == '__main__':
    try_different_threshold= True
    train_data_path = TRAIN_DATA_PATH

    # repo_id = 843222 # sklearn
    # # # {'batch_size': 8, 'nhid': 32, 'learning_rate': 0.01, 'dropout': 0.2, 'weight_decay': 0.0001},
    # # epochs = 250, threshold = 0.55
    # params_dict = {'learning_rate': 0.01, 'batch_size': 8, 'nhid': 32,'dropout': 0.2,
    #                'epochs': 250, 'binary_threshold': 0.55, 'weight_decay': 0.0001,
    #                'device': 'cuda:0', 'predict_type': 'churn', 'gcn_bool': True, 'adjtype': 'transition',
    #                'aptonly': False, 'addaptadj': False, 'randomadj': False, 'seq_length_y': 1, 'in_dim': 8,
    #                'print_every': 3, 'seed': 42, 'input_length': 17,'lr_decay': False,'lr_decay_epochs': 400,
    #                'lr_decay_min': 0.0001, 'lr_decay_multiplier': 0.1,'save_dir': './models_'+str(repo_id),
    #                'data_dir': TRAIN_DATA_PATH + '/REPO-'+str(repo_id)+'/input_data',
    #                'results_dir': './test_results', 'results_filename': 'results_'+str(repo_id)+'.txt',
    #                'weight_init': 'Normal', 'bias_init': 'Normal', 'weight_mode': 1, 'bias_mode': 0, 'kernel_size': 2,
    #                'dilation_multiplier': 2, 'random_walk_order': 2, 'context_dim': 6, 'context_use_gate': True,
    #                'context_combine_mode': 'linear', 'context_accumulate': True, 'num_attention_head':4,
    #                'multi_head_mode': 'concat', 'bn_after_combine': False, 'attention_activation': 'leaky_relu',
    #                'use_context':True,'use_attention':True,'attention_type':'attention',}
    # train_gwn(params_dict, try_different_threshold)

    repo_id = 155220641 # transformers
    # 0.8822, {'batch_size': 8, 'nhid': 32, 'learning_rate': 0.01, 'dropout': 0.2, 'weight_decay': 0.001},
    # epochs = 300, threshold = 0.6
    params_dict = {'learning_rate': 0.01, 'batch_size': 8, 'nhid': 32, 'dropout': 0.2,
                   'epochs': 300, 'binary_threshold': 0.6, 'weight_decay': 0.001,
                   'device': 'cuda:0', 'predict_type': 'churn', 'gcn_bool': True, 'adjtype': 'transition',
                   'aptonly': False, 'addaptadj': False, 'randomadj': False, 'seq_length_y': 1, 'in_dim': 8,
                   'print_every': 3, 'seed': 42, 'input_length': 17, 'lr_decay': False, 'lr_decay_epochs': 400,
                   'lr_decay_min': 0.0001, 'lr_decay_multiplier': 0.1, 'save_dir': './models_' + str(repo_id),
                   'data_dir': TRAIN_DATA_PATH + '/REPO-' + str(repo_id) + '/input_data',
                   'results_dir': './test_results', 'results_filename': 'results_' + str(repo_id) + '.txt',
                   'weight_init': 'Normal', 'bias_init': 'Normal', 'weight_mode': 1, 'bias_mode': 0, 'kernel_size': 2,
                   'dilation_multiplier': 2, 'random_walk_order': 2, 'context_dim': 6, 'context_use_gate': True,
                   'context_combine_mode': 'linear', 'context_accumulate': True, 'num_attention_head': 4,
                   'multi_head_mode': 'concat', 'bn_after_combine': False, 'attention_activation': 'leaky_relu',
                   'use_context':True,'use_attention':True,'attention_type':'attention',}
    train_gwn(params_dict, try_different_threshold)

    # repo_id = 97556265 # catboost
    # # 0.8682, {'batch_size': 8, 'nhid': 64, 'learning_rate': 0.01, 'dropout': 0.2, 'weight_decay': 0.0001},
    # # epochs = 150, threshold = 0.6
    # # 0.8736, {'batch_size': 16, 'nhid': 16, 'learning_rate': 0.01, 'dropout': 0.2, 'weight_decay': 0.0001},
    # # epochs = 300, threshold = 0.1
    # params_dict = {'learning_rate': 0.01, 'batch_size': 8, 'nhid': 64, 'dropout': 0.2,
    #                'epochs': 150, 'binary_threshold': 0.6, 'weight_decay': 0.0001,
    #                'device': 'cuda:1', 'predict_type': 'churn', 'gcn_bool': True, 'adjtype': 'transition',
    #                'aptonly': False, 'addaptadj': False, 'randomadj': False, 'seq_length_y': 1, 'in_dim': 8,
    #                'print_every': 3, 'seed': 42, 'input_length': 17, 'lr_decay': False, 'lr_decay_epochs': 400,
    #                'lr_decay_min': 0.0001, 'lr_decay_multiplier': 0.1, 'save_dir': './models_' + str(repo_id),
    #                'data_dir': TRAIN_DATA_PATH + '/REPO-' + str(repo_id) + '-none/input_data',
    #                'results_dir': './test_results', 'results_filename': 'results_' + str(repo_id) + '.txt',
    #                'weight_init': 'Normal', 'bias_init': 'Normal', 'weight_mode': 1, 'bias_mode': 0, 'kernel_size': 2,
    #                'dilation_multiplier': 2, 'random_walk_order': 2, 'context_dim': 6, 'context_use_gate': True,
    #                'context_combine_mode': 'linear', 'context_accumulate': True, 'num_attention_head': 4,
    #                'multi_head_mode': 'concat', 'bn_after_combine': False, 'attention_activation': 'leaky_relu',
    #                'use_context':True,'use_attention':True}
    # train_gwn(params_dict, try_different_threshold)
    #
    # repo_id = 7276954 # alluxio
    # # {'batch_size': 16, 'nhid': 128, 'learning_rate': 0.01, 'dropout': 0.2, 'weight_decay': 0.0001},
    # # epochs = 150, threshold = 0.65
    # params_dict = {'learning_rate': 0.01, 'batch_size': 16, 'nhid': 128, 'dropout': 0.2,
    #                'epochs': 150, 'binary_threshold': 0.65, 'weight_decay': 0.0001,
    #                'device': 'cuda:1', 'predict_type': 'churn', 'gcn_bool': True, 'adjtype': 'transition',
    #                'aptonly': False, 'addaptadj': False, 'randomadj': False, 'seq_length_y': 1, 'in_dim': 8,
    #                'print_every': 3, 'seed': 42, 'input_length': 17, 'lr_decay': False, 'lr_decay_epochs': 400,
    #                'lr_decay_min': 0.0001, 'lr_decay_multiplier': 0.1, 'save_dir': './models_' + str(repo_id),
    #                'data_dir': TRAIN_DATA_PATH + '/REPO-' + str(repo_id) + '-none/input_data',
    #                'results_dir': './test_results', 'results_filename': 'results_' + str(repo_id) + '.txt',
    #                'weight_init': 'Normal', 'bias_init': 'Normal', 'weight_mode': 1, 'bias_mode': 0, 'kernel_size': 2,
    #                'dilation_multiplier': 2, 'random_walk_order': 2, 'context_dim': 6, 'context_use_gate': True,
    #                'context_combine_mode': 'linear', 'context_accumulate': True, 'num_attention_head': 4,
    #                'multi_head_mode': 'concat', 'bn_after_combine': False, 'attention_activation': 'leaky_relu',
    #                'use_context':True,'use_attention':True}
    # train_gwn(params_dict,try_different_threshold)
    #
    # repo_id = 17371412 # h2o
    # # {'batch_size': 8, 'nhid': 16, 'learning_rate': 0.01, 'dropout': 0.0, 'weight_decay': 0.001},
    # # epochs = 200, threshold = 0.5
    # params_dict = {'learning_rate': 0.01, 'batch_size': 8, 'nhid': 16, 'dropout': 0.0,
    #                'epochs': 200, 'binary_threshold': 0.5, 'weight_decay': 0.001,
    #                'device': 'cuda:1', 'predict_type': 'churn', 'gcn_bool': True, 'adjtype': 'transition',
    #                'aptonly': False, 'addaptadj': False, 'randomadj': False, 'seq_length_y': 1, 'in_dim': 8,
    #                'print_every': 3, 'seed': 42, 'input_length': 17, 'lr_decay': False, 'lr_decay_epochs': 400,
    #                'lr_decay_min': 0.0001, 'lr_decay_multiplier': 0.1, 'save_dir': './models_' + str(repo_id),
    #                'data_dir': TRAIN_DATA_PATH + '/REPO-' + str(repo_id) + '-none/input_data',
    #                'results_dir': './test_results', 'results_filename': 'results_' + str(repo_id) + '.txt',
    #                'weight_init': 'Normal', 'bias_init': 'Normal', 'weight_mode': 1, 'bias_mode': 0, 'kernel_size': 2,
    #                'dilation_multiplier': 2, 'random_walk_order': 2, 'context_dim': 6, 'context_use_gate': True,
    #                'context_combine_mode': 'linear', 'context_accumulate': True, 'num_attention_head': 4,
    #                'multi_head_mode': 'concat', 'bn_after_combine': False, 'attention_activation': 'leaky_relu',
    #                'use_context':True,'use_attention':True}
    # train_gwn(params_dict, try_different_threshold)
    #
    # repo_id = 136202695 # mlflow
    # # {'batch_size': 16, 'nhid': 128, 'learning_rate': 0.01, 'dropout': 0.2, 'weight_decay': 0.0001},
    # # epochs = 250, threshold = 0.55
    # params_dict = {'learning_rate': 0.01, 'batch_size': 16, 'nhid': 128, 'dropout': 0.2,
    #                'epochs': 250, 'binary_threshold': 0.55, 'weight_decay': 0.0001,
    #                'device': 'cuda:1', 'predict_type': 'churn', 'gcn_bool': True, 'adjtype': 'transition',
    #                'aptonly': False, 'addaptadj': False, 'randomadj': False, 'seq_length_y': 1, 'in_dim': 8,
    #                'print_every': 3, 'seed': 42, 'input_length': 17, 'lr_decay': False, 'lr_decay_epochs': 400,
    #                'lr_decay_min': 0.0001, 'lr_decay_multiplier': 0.1, 'save_dir': './models_' + str(repo_id),
    #                'data_dir': TRAIN_DATA_PATH + '/REPO-' + str(repo_id) + '-none/input_data',
    #                'results_dir': './test_results', 'results_filename': 'results_' + str(repo_id) + '.txt',
    #                'weight_init': 'Normal', 'bias_init': 'Normal', 'weight_mode': 1, 'bias_mode': 0, 'kernel_size': 2,
    #                'dilation_multiplier': 2, 'random_walk_order': 2, 'context_dim': 6, 'context_use_gate': True,
    #                'context_combine_mode': 'linear', 'context_accumulate': True, 'num_attention_head': 4,
    #                'multi_head_mode': 'concat', 'bn_after_combine': False, 'attention_activation': 'leaky_relu',
    #                'use_context':True,'use_attention':True}
    # train_gwn(params_dict, try_different_threshold)
