from joblib import dump, load
import os
from gwn_train_predict import predict_gwn
import numpy as np
from data_preprocess import train_data_preprocess,data_type_list,predict_data_preprocess
from database_connect import *
# from train import key_params_dict

import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

repo_ids = os.environ.get('REPO_IDS', [8649239])  # 设置默认值，当键存在时返回对应的值，不存在时，返回默认值
churn_limit_list = os.environ.get('CHURN_LIMIT_WEEKS', [18])
input_weeks = os.environ.get('PERIOD_LENGTH', 15)
active_week_ratio = os.environ.get('ACTIVE_WEEK_RATIO', 0.27)
time_threshold_days = os.environ.get('TIME_THRESHOLD_DAYS', 28)
reacquire_predict_flag = os.environ.get('REACQUIRE_PREDICT_FLAG', False)  # 是否重新获取训练数据

model_path = '' # 默认使用最新的模型
device = 'cuda:0'
binary_threshold = 0.525#key_params_dict['binary_threshold']

if __name__ == '__main__':
    for i in range(len(repo_ids)):
        repo_id = repo_ids[i]
        churn_limit_weeks = churn_limit_list[i]

        predict_data_path = './predict_data_'+str(input_weeks)  # 存储对应输入长度的训练数据的路径
        repo_data_path = predict_data_path + '/REPO-'+str(repo_id)+'/input_data'  # 存储当前仓库输入模型数据的路径

        if not os.path.exists('./train_data_'+str(input_weeks) + '/REPO-'+str(repo_id)+'/input_data'):
            print('ERROR: model input_data dir not found!')
        train_data_path = './train_data_'+str(input_weeks) + '/REPO-'+str(repo_id)+'/input_data'
        train_data = np.load(train_data_path+'/train.npz')
        num_nodes = train_data['x'].shape[2]

        if reacquire_predict_flag or not os.path.exists(repo_data_path): # 重新获取训练数据
            predict_end_time = datetime.datetime.now().strftime(fmt_day)
            predict_data_preprocess(repo_id, predict_data_path, num_nodes, input_weeks, churn_limit_weeks, continue_running=True,
                                    time_threshold=time_threshold_days,active_week_ratio=active_week_ratio,
                                    predict_end_time=predict_end_time)

        if model_path == '':  # 默认使用最新的模型
            newest_filename = ''
            newest_time = datetime.datetime.strptime('2000-01-01 00:00:00',fmt_second)
            filenames = os.listdir('./models_'+str(repo_id))
            for filename in filenames:
                if int(filename.split('_')[0])!=input_weeks:
                    continue
                model_time = filename.split('_')[2]+' '+filename.split('_')[3][:-4]
                model_time = datetime.datetime.strptime(model_time,'%Y-%m-%d %H-%M-%S')
                if model_time > newest_time:
                    newest_time = model_time
                    newest_filename = filename
            if newest_filename == '':
                print("ERROR: no model path selected!")
            model_path = './models_'+str(repo_id)+'/'+newest_filename
        print(model_path)

        predict_gwn(model_path,repo_data_path,train_data_path,repo_id,device=device,binary_threshold=binary_threshold)