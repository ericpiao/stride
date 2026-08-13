import torch
import numpy as np
import time, datetime
import util
import os, shutil
import csv
from collections import Counter
from engine import trainer
from grid_search import set_seed
from draw_activity_curves import draw_activity_curves
import sys
import json
from settings import *


class EarlyStopping:
    def __init__(self, patience=15, min_delta=0.001, mode='min'):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.mode = mode
        if mode == 'min':
            self.best_score = float('inf')
            self.is_better = lambda score, best: score < best - min_delta
        else:
            self.best_score = -float('inf')
            self.is_better = lambda score, best: score > best + min_delta

    def __call__(self, val_score):
        if self.is_better(val_score, self.best_score):
            self.best_score = val_score
            self.counter = 0
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience


def reduce_time_steps(data, target_steps):
    """减少时间步数来降低模型复杂度"""
    if data.shape[-1] > target_steps:
        return data[..., -target_steps:]
    return data


def train_gwn(params_dict, try_different_threshold=False):
    # 增强早停机制
    early_stopping = EarlyStopping(patience=20, min_delta=0.0005, mode='min')

    # set seed
    set_seed(params_dict['seed'])

    # load data
    device = torch.device(params_dict['device'])

    dataloader = util.load_dataset(params_dict['data_dir'], params_dict['batch_size'],
                                   params_dict['batch_size'], params_dict['batch_size'],
                                   params_dict['predict_type'], train_type='train_2')
    y_scaler = dataloader['y_scaler']

    if not os.path.exists(params_dict['save_dir']):
        os.makedirs(params_dict['save_dir'])
    if not os.path.exists(params_dict['results_dir']):
        os.makedirs(params_dict['results_dir'])

    print(params_dict)

    adjinit = None
    threshold = params_dict['binary_threshold']
    threshold_list = np.linspace(start=max(0., params_dict['binary_threshold'] - 0.15),
                                 stop=min(1., params_dict['binary_threshold'] + 0.15),
                                 num=round((min(1., params_dict['binary_threshold'] + 0.15) -
                                            max(0., params_dict['binary_threshold'] - 0.15)) / 0.025 + 1)).tolist()
    if min(threshold_list) > 0.0:
        threshold_list.append(max(0., float("{:.2f}".format(params_dict['binary_threshold'] - 0.2))))
    if min(threshold_list) > 0.0:
        threshold_list.append(max(0., float("{:.2f}".format(params_dict['binary_threshold'] - 0.25))))
    if max(threshold_list) < 1.0:
        threshold_list.append(min(1.0, float("{:.2f}".format(params_dict['binary_threshold'] + 0.2))))
    if max(threshold_list) < 1.0:
        threshold_list.append(min(1.0, float("{:.2f}".format(params_dict['binary_threshold'] + 0.25))))
    threshold_list = sorted(threshold_list)
    print("Threshold list:", threshold_list)

    if params_dict['adjtype'] == "doubletransition":
        supports_len = 2
    else:
        supports_len = 1

    if params_dict['predict_type'] == 'activity':
        output_length = params_dict['seq_length_y']
    else:
        output_length = 1

    if 'dilation_conv' in params_dict.keys() and params_dict['dilation_conv'] == False:
        num_layers = 1
    else:
        num_layers = 2

    # 获取参数，并增加新的正则化参数
    end_conv_count = params_dict.get('end_conv_count', 2)
    use_gate = params_dict.get('use_gate', False)
    weight_init = params_dict.get('weight_init', 'Normal')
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

    # 新增参数：时间步减少和更强的正则化
    max_input_steps = params_dict.get('max_input_steps', None)  # 限制输入时间步
    gradient_clip_norm = params_dict.get('gradient_clip_norm', 1.0)  # 梯度裁剪
    layer_dropout = params_dict.get('layer_dropout', 0.0)  # 层dropout

    engine = trainer(y_scaler, params_dict['in_dim'], output_length, params_dict['nhid'],
                     params_dict['dropout'], params_dict['learning_rate'], params_dict['weight_decay'], device,
                     supports_len, params_dict['gcn_bool'], params_dict['addaptadj'], adjinit,
                     params_dict['predict_type'], threshold, params_dict['input_length'],
                     end_conv_count=end_conv_count, num_layers=num_layers, use_gate=use_gate, weight_init=weight_init,
                     bias_init=bias_init, weight_mode=weight_mode, bias_mode=bias_mode, kernel_size=kernel_size,
                     dilation_multiplier=dilation_multiplier, random_walk_order=random_walk_order,
                     context_dim=context_dim, context_use_gate=context_use_gate,
                     context_combine_mode=context_combine_mode, context_accumulate=context_accumulate,
                     num_attention_head=num_attention_head, multi_head_mode=multi_head_mode,
                     bn_after_combine=bn_after_combine, attention_activation=attention_activation,
                     use_context=use_context, use_attention=use_attention, attention_type=attention_type)  # 传递新参数

    # 添加学习率调度器
    # scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    #     engine.optimizer, mode='min', factor=0.7, patience=8, verbose=True, min_lr=1e-6
    # )

    print("start training...", flush=True)
    his_loss = []
    his_train_loss = []  # 新增：记录训练损失
    val_time = []
    train_time = []
    best_val_loss = float('inf')
    best_model_state = None

    for i in range(1, params_dict['epochs'] + 1):
        # 学习率衰减（如果启用）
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

        for iter, (x, y, p, mask, context) in enumerate(dataloader['train_loader'].get_iterator()):
            # 减少时间步数（如果指定）
            if max_input_steps is not None:
                x = reduce_time_steps(x, max_input_steps)
                context = reduce_time_steps(context, max_input_steps)
                if p.ndim == 4:  # (B, T, N, N)
                    p = reduce_time_steps(p, max_input_steps)

            trainx = torch.Tensor(x).to(device)
            trainx = trainx.transpose(1, 3)
            trainy = torch.Tensor(y).to(device)
            trainy = trainy.transpose(1, 3)
            train_context = torch.Tensor(context).to(device)
            train_context = train_context.transpose(1, 2)
            train_mask = torch.Tensor(mask).to(device)
            train_mask = train_mask.transpose(1, 3)

            if params_dict['adjtype'] == "identity":
                trainp = np.diag(np.ones(p.shape[2])).astype(np.float32)
                trainp = np.repeat(np.expand_dims(trainp, axis=0), p.shape[1], axis=0)
                trainp = np.repeat(np.expand_dims(trainp, axis=0), p.shape[0], axis=0)
            elif params_dict['adjtype'] == 'transition':
                trainp = p
            elif params_dict['adjtype'] == 'static_transition':
                trainp = np.mean(p, axis=1)
                trainp = np.repeat(np.expand_dims(trainp, axis=1), p.shape[1], axis=1)
            trainp = torch.Tensor(trainp).to(device)
            supports = [trainp]

            if params_dict['predict_type'] == 'activity':
                metrics = engine.train(trainx, supports, trainy[:, 0, :, :], train_mask, train_context)
                train_loss.append(metrics[0])
                train_mape.append(metrics[1])
                train_rmse.append(metrics[2])
                if (iter + 1) % params_dict['print_every'] == 0:
                    log = 'Iter: {:03d}, Train Loss: {:.4f}, Train MAPE: {:.4f}, Train RMSE: {:.4f}'
                    print(log.format(iter, train_loss[-1], train_mape[-1], train_rmse[-1]), flush=True)
            else:
                metrics = engine.train(trainx, supports, trainy[:, :, :, :], train_mask, train_context)
                train_loss.append(metrics[0])
                train_acc.append(metrics[1])
                train_precision.append(metrics[2])
                train_recall.append(metrics[3])
                if (iter + 1) % params_dict['print_every'] == 0:
                    log = 'Iter: {:03d}, Train Loss: {:.4f}, Train Accuracy: {:.4f}, Train Precision: {:.4f}, ' \
                          'Train Recall: {:.4f}'
                    print(log.format(iter, train_loss[-1], train_acc[-1], train_precision[-1], train_recall[-1]),
                          flush=True)

            # 梯度裁剪
            if gradient_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(engine.model.parameters(), gradient_clip_norm)

        t2 = time.time()
        train_time.append(t2 - t1)

        # 记录平均训练损失
        mtrain_loss = np.mean(train_loss)
        his_train_loss.append(mtrain_loss)

        # Validation
        valid_loss = []
        valid_mape = []
        valid_rmse = []
        valid_acc, valid_precision, valid_recall = util.MaskedAcc(), util.MaskedPrecision(), util.MaskedRecall()

        s1 = time.time()
        for iter, (x, y, p, mask, context) in enumerate(dataloader['val_loader'].get_iterator()):
            # 减少时间步数（如果指定）
            if max_input_steps is not None:
                x = reduce_time_steps(x, max_input_steps)
                context = reduce_time_steps(context, max_input_steps)
                if p.ndim == 4:
                    p = reduce_time_steps(p, max_input_steps)

            testx = torch.Tensor(x).to(device)
            testx = testx.transpose(1, 3)
            testy = torch.Tensor(y).to(device)
            testy = testy.transpose(1, 3)
            test_context = torch.Tensor(context).to(device)
            test_context = test_context.transpose(1, 2)
            test_mask = torch.Tensor(mask).to(device)
            test_mask = test_mask.transpose(1, 3)

            if params_dict['adjtype'] == "identity":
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

            eval_ret = engine.eval(testx, supports, testy[:, 0, :, :], test_mask, test_context)
            if params_dict['predict_type'] == 'activity':
                valid_loss.append(eval_ret[0])
                valid_mape.append(eval_ret[1])
                valid_rmse.append(eval_ret[2])
            else:
                valid_loss.append(eval_ret[0])
                valid_pred = eval_ret[1]
                valid_acc.update(valid_pred, testy, threshold=threshold, mask=test_mask)
                valid_precision.update(valid_pred, testy, threshold=threshold, mask=test_mask)
                valid_recall.update(valid_pred, testy, threshold=threshold, mask=test_mask)

        s2 = time.time()
        log = 'Epoch: {:03d}, Inference Time: {:.4f} secs'
        print(log.format(i, (s2 - s1)))
        val_time.append(s2 - s1)

        # 计算验证损失
        mvalid_loss = np.mean(valid_loss)
        his_loss.append(mvalid_loss)

        # 学习率调度
        # scheduler.step(mvalid_loss)

        # 保存最佳模型
        if mvalid_loss < best_val_loss:
            best_val_loss = mvalid_loss
            best_model_state = engine.model.state_dict().copy()
            print(f"New best validation loss: {best_val_loss:.6f}")

        if params_dict['predict_type'] == 'activity':
            mtrain_mape = np.mean(train_mape)
            mtrain_rmse = np.mean(train_rmse)
            mvalid_mape = np.mean(valid_mape)
            mvalid_rmse = np.mean(valid_rmse)

            log = 'Epoch: {:03d}, Train Loss: {:.4f}, Train MAPE: {:.4f}, Train RMSE: {:.4f}, Valid Loss: {:.4f}, Valid MAPE: {:.4f}, Valid RMSE: {:.4f}, Training Time: {:.4f}/epoch'
            print(
                log.format(i, mtrain_loss, mtrain_mape, mtrain_rmse, mvalid_loss, mvalid_mape, mvalid_rmse, (t2 - t1)),
                flush=True)
        else:
            mtrain_acc = np.mean(train_acc)
            mtrain_precision = np.mean(train_precision)
            mtrain_recall = np.mean(train_recall)
            mvalid_acc = valid_acc.eval()
            mvalid_precision = valid_precision.eval()
            mvalid_recall = valid_recall.eval()

            log = 'Epoch: {:03d}, Train Loss: {:.4f}, Train Accuracy: {:.4f}, Train Precision: {:.4f}, ' \
                  'Train Recall: {:.4f}, Valid Loss: {:.4f}, Valid Accuracy: {:.4f}, Valid Precision: {:.4f}, ' \
                  'Valid Recall: {:.4f}, Training Time: {:.4f}/epoch'
            print(log.format(i, mtrain_loss, mtrain_acc, mtrain_precision, mtrain_recall, mvalid_loss, mvalid_acc,
                             mvalid_precision, mvalid_recall, (t2 - t1)), flush=True)

        # 打印训练验证损失差距（监控过拟合）
        if i > 1:
            loss_gap = mtrain_loss - mvalid_loss
            print(f"Training-Validation Loss Gap: {loss_gap:.6f}")
            if loss_gap < -0.1:  # 验证损失比训练损失高很多
                print("Warning: Possible overfitting detected!")

        # 早停检查
        if early_stopping(mvalid_loss):
            print(f"Early stopping triggered at epoch {i}")
            print(f"Best validation loss: {best_val_loss:.6f}")
            break

    # 恢复最佳模型
    if best_model_state is not None:
        engine.model.load_state_dict(best_model_state)
        print("Loaded best model for testing")

    # 保存模型
    torch.save(engine.model, params_dict['save_dir'] + '/' +
               str(params_dict['input_length']) + '_' + str(params_dict['epochs']) + '_' +
               datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S') + ".pth")

    print("Average Training Time: {:.4f} secs/epoch".format(np.mean(train_time)))
    print("Average Inference Time: {:.4f} secs".format(np.mean(val_time)))
    print(f"Final best validation loss: {best_val_loss:.6f}")

    # 其余测试代码保持不变...
    outputs = []
    if params_dict['predict_type'] == 'activity':
        realy = torch.Tensor(dataloader['y_activity_test']).to(device)
        realy = realy.transpose(1, 3)[:, 0, :, :]
        test_mask = torch.Tensor(dataloader['y_activity_mask_test']).to(device)
        test_mask = test_mask.transpose(1, 3)[:, 0, :, :]
    else:
        realy = torch.Tensor(dataloader['y_churn_test']).to(device)
        realy = realy[:, 0, :, 0]
        test_mask = torch.Tensor(dataloader['y_churn_mask_test']).to(device)
        test_mask = test_mask[:, 0, :, 0]

    for iter, (x, y, p, mask, context) in enumerate(dataloader['test_loader'].get_iterator()):
        # 减少时间步数（如果指定）
        if max_input_steps is not None:
            x = reduce_time_steps(x, max_input_steps)
            context = reduce_time_steps(context, max_input_steps)
            if p.ndim == 4:
                p = reduce_time_steps(p, max_input_steps)

        testx = torch.Tensor(x).to(device)
        testx = testx.transpose(1, 3)
        test_context = torch.Tensor(context).to(device)
        test_context = test_context.transpose(1, 2)

        if params_dict['adjtype'] == "identity":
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

        with torch.no_grad():
            preds = engine.model(testx, test_context, supports, iter_test_mask).transpose(1, 3)
        if params_dict['predict_type'] == 'activity':
            preds = preds[:, 0, :, :]
        else:
            preds = preds[:, 0, :, 0]
        outputs.append(preds)

    yhat = torch.cat(outputs, dim=0)
    yhat = yhat[:realy.size(0), ...]

    print("Training finished")

    # 测试评估代码保持不变...
    if params_dict['predict_type'] == 'activity':
        amae = []
        amape = []
        armse = []
        for i in range(params_dict['seq_length_y']):
            pred = y_scaler.inverse_transform(yhat[:, :, i])
            real = realy[:, :, i]
            mask = test_mask[:, :, i]
            metrics = util.metric(pred, real, mask, True)
            log = 'Evaluate best model on test data for horizon {:d}, Test MAE: {:.4f}, Test MAPE: {:.4f}, Test RMSE: {:.4f}'
            print(log.format(i + 1, metrics[0], metrics[1], metrics[2]))
            amae.append(metrics[0])
            amape.append(metrics[1])
            armse.append(metrics[2])

        log = 'On average over 12 horizons, Test MAE: {:.4f}, Test MAPE: {:.4f}, Test RMSE: {:.4f}'
        print(log.format(np.mean(amae), np.mean(amape), np.mean(armse)))
    else:
        _acc, _precision, _recall, _f1_score, _auc = (
            util.MaskedAcc(),
            util.MaskedPrecision(),
            util.MaskedRecall(),
            util.MaskedF1(),
            util.MaskedAUC()
        )
        if not try_different_threshold:
            _acc.update(yhat, realy, mask=test_mask, threshold=threshold)
            _precision.update(yhat, realy, mask=test_mask, threshold=threshold)
            _recall.update(yhat, realy, mask=test_mask, threshold=threshold)
            _f1_score.update(yhat, realy, mask=test_mask, threshold=threshold)
            _auc.update(yhat, realy, mask=test_mask, threshold=threshold)
            results = [_acc.eval(), _precision.eval(), _recall.eval(), _f1_score.eval(), _auc.eval()]
            log = 'Threshold: {:.3f}, Test Accuracy: {:.4f}, Test Precision: {:.4f}, Test Recall: {:.4f}, ' \
                  'Test F1_score: {:.4f}, Test AUC: {:.4f}'
            print(log.format(threshold, results[0], results[1], results[2], results[3], results[4]))
            with open(params_dict['results_dir'] + '/' + params_dict['results_filename'], 'a', encoding='utf-8') as f:
                f.write(str(params_dict) + '\n')
                f.write(log.format(threshold, results[0], results[1], results[2], results[3], results[4]) + '\n')
        else:
            with open(params_dict['results_dir'] + '/' + params_dict['results_filename'], 'a', encoding='utf-8') as f:
                f.write(str(params_dict) + '\n')
            for threshold in threshold_list:
                _acc.clear()
                _precision.clear()
                _recall.clear()
                _f1_score.clear()
                _auc.clear()
                _acc.update(yhat, realy, mask=test_mask, threshold=threshold)
                _precision.update(yhat, realy, mask=test_mask, threshold=threshold)
                _recall.update(yhat, realy, mask=test_mask, threshold=threshold)
                _f1_score.update(yhat, realy, mask=test_mask, threshold=threshold)
                _auc.update(yhat, realy, mask=test_mask, threshold=threshold)
                results = [_acc.eval(), _precision.eval(), _recall.eval(), _f1_score.eval(), _auc.eval()]
                log = 'Threshold: {:.3f}, Test Accuracy: {:.4f}, Test Precision: {:.4f}, Test Recall: {:.4f}, ' \
                      'Test F1_score: {:.4f}, Test AUC: {:.4f}'
                print(log.format(threshold, results[0], results[1], results[2], results[3], results[4]))
                with open(params_dict['results_dir'] + '/' + params_dict['results_filename'], 'a',
                          encoding='utf-8') as f:
                    f.write(log.format(threshold, results[0], results[1], results[2], results[3], results[4]) + '\n')


if __name__ == '__main__':
    try_different_threshold = True
    train_data_path = TRAIN_DATA_PATH

    repo_id = 843222  # sklearn

    # 优化后的参数 - 增强正则化和减少复杂度
    params_dict = {
        'learning_rate': 0.01,
        'batch_size': 8,
        'nhid': 32,
        'dropout': 0.4,  # 增加dropout
        'epochs': 250,
        'binary_threshold': 0.55,
        'weight_decay': 0.001,  # 增加weight_decay

        # 新增参数
        'max_input_steps': 12,  # 从17减少到12个时间步
        'gradient_clip_norm': 1.0,  # 梯度裁剪
        'layer_dropout': 0.1,  # 层dropout

        # 其他参数保持不变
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
        'input_length': 17,
        'lr_decay': False,
        'lr_decay_epochs': 400,
        'lr_decay_min': 0.0001,
        'lr_decay_multiplier': 0.1,
        'save_dir': './models_' + str(repo_id),
        'data_dir': TRAIN_DATA_PATH + '/REPO-' + str(repo_id) + '/input_data',
        'results_dir': './test_results',
        'results_filename': 'results_' + str(repo_id) + '.txt',
        'weight_init': 'Normal',
        'bias_init': 'Normal',
        'weight_mode': 1,
        'bias_mode': 0,
        'kernel_size': 2,
        'dilation_multiplier': 2,
        'random_walk_order': 2,
        'context_dim': 6,
        'context_use_gate': True,
        'context_combine_mode': 'linear',
        'context_accumulate': True,
        'num_attention_head': 4,
        'multi_head_mode': 'concat',
        'bn_after_combine': False,
        'attention_activation': 'leaky_relu',
        'use_context': True,
        'use_attention': True,
        'attention_type': 'attention',
    }

    train_gwn(params_dict, try_different_threshold)