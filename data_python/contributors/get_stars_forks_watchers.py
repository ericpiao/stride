import concurrent.futures
import threading

import numpy as np
import pandas as pd
import requests
import json
import os
import logging
import random
import time
import yaml
from numpy.f2py.auxfuncs import throw_error
from six import reraise
from tqdm import tqdm
df = pd.read_csv("../resource/repo_by_stars_final.csv")
# ==============================================================================
# 1. 配置项
# ==============================================================================
with open("../resource/config.yaml", 'r') as conf:
    config = yaml.safe_load(conf)
GITHUB = config["github_api"]
GITHUB_TOKEN = GITHUB['GITHUB_TOKEN']
GITHUB_TOKEN1 = GITHUB['GITHUB_TOKEN_1']
GITHUB_TOKEN2 = GITHUB['GITHUB_TOKEN_2']
GITHUB_TOKEN3 = GITHUB['GITHUB_TOKEN_3']
HEADERS = {"Authorization": f"bearer {GITHUB_TOKEN3}",
           "Content-Type": "application/json"}
API_URL = GITHUB["GRAPHQL_API_URL"]
proxies = GITHUB["proxies"]
GITHUB_TOKENS = [GITHUB_TOKEN,GITHUB_TOKEN1,GITHUB_TOKEN2,GITHUB_TOKEN3]
# headers = {
#         "Accept": "application/vnd.github.v3.star+json",  # 关键：获取标星时间戳
#         "User-Agent": "GitHub-Stargazer-Fetcher",  # 推荐设置User-Agent
#         "Authorization": f"token {GITHUB_TOKEN}"
#     }


# --- 行为配置 ---
 # JSON文件的输出目录
LOG_FILE = "../log/more_40000_forks_stars.log"
REQUEST_TIMEOUT = 15
MAX_RETRIES = 3
BACKOFF_FACTOR = 2


# ==============================================================================
# 2. 日志设置
# ==============================================================================
def setup_logging():
    """配置日志记录器"""
    logger = logging.getLogger("forks_csv.log")
    logger.setLevel(logging.DEBUG)

    if logger.hasHandlers(): logger.handlers.clear()

    file_handler = logging.FileHandler(LOG_FILE, mode='a', encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(file_formatter)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter('%(message)s')
    console_handler.setFormatter(console_formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


logger = setup_logging()

# ==============================================================================
# 3. GraphQL 查询语句 (根据您的最新模板)
# ==============================================================================


# ==============================================================================
# 4. API请求与数据保存函数
# ==============================================================================

def run_query(url, query=None, variables=None, headers=None,proxies=None):
    """发送GraphQL请求，包含超时和指数退避重试逻辑。"""
    if url.startswith("https://api.github.com/graphql"):
        # headers = {"Authorization": f"bearer {GITHUB_TOKEN}", "Content-Type": "application/json"}
        for attempt in range(MAX_RETRIES):
            try:
                logger.debug(f"发送GraphQL请求 (第 {attempt + 1}/{MAX_RETRIES} 次尝试)...")

                response = requests.post(url, headers=headers,
                                         json={'query': query, 'variables': variables}, timeout=REQUEST_TIMEOUT,
                                         proxies=proxies)
                # time.sleep(0.5)
                response.raise_for_status()
                return response.json()
            except requests.exceptions.RequestException as e:
                logger.warning(f"请求失败 (第 {attempt + 1}/{MAX_RETRIES} 次尝试)。错误: {e}")
            if attempt < MAX_RETRIES - 1:
                backoff_time = (BACKOFF_FACTOR ** attempt) + random.uniform(0, 1)
                logger.info(f"将在 {backoff_time:.2f} 秒后重试...")
                time.sleep(backoff_time)
        logger.error(f"API请求在 {MAX_RETRIES} 次重试后仍然失败。")
        return None
    else:
        for attempt in range(MAX_RETRIES):
            try:
                logger.debug(f"发送GraphQL请求 (第 {attempt + 1}/{MAX_RETRIES} 次尝试)...")

                response = requests.get(url, headers=headers,
                                         params=variables, timeout=REQUEST_TIMEOUT,
                                         proxies=proxies)
                time.sleep(0.2)
                response.raise_for_status()
                return response.json()
            except requests.exceptions.RequestException as e:
                logger.warning(f"请求失败 (第 {attempt + 1}/{MAX_RETRIES} 次尝试)。错误: {e}")
            if attempt < MAX_RETRIES - 1:
                backoff_time = (BACKOFF_FACTOR ** attempt) + random.uniform(0, 1)
                logger.info(f"将在 {backoff_time:.2f} 秒后重试...")
                time.sleep(backoff_time)
        logger.error(f"API请求在 {MAX_RETRIES} 次重试后仍然失败。")
        return None

def save_to_json(data, config):
    """将获取的数据格式化并保存到JSON文件。"""
    # 1. 构建最终的Python字典结构
    mytype = config['mytype']
    output = f'{mytype}/'
    output_json = []
    if config['mytype'] == 'stargazers':
        for item in data:
            output_data = {
                'repo_owner': config['owner'],
                'repo_name': config['name'],
                'type': config['mytype'],
                'author': {
                    'name': item.get('user',{}).get('name'),
                    'type': item.get('user',{}).get('type'),
                },
                'createdAt': item.get('createdAt'),
            }
            output_json.append(output_data)
    elif config['mytype'] == 'forks':
        for item in data:
            output_data = {
                'repo_owner': config['owner'],
                'repo_name': config['name'],
                'type': config['mytype'],
                'author': {
                    'login': item.get('owner',{}).get('login'),
                    'type': item.get('owner',{}).get('type'),
                },
                'createdAt': item.get('created_at'),
            }
            output_json.append(output_data)
    try:
        os.makedirs(output, exist_ok=True)
        filename = f"{config['owner']}_{config['name']}.json"
        filepath = os.path.join(output, filename)

        with open(filepath, 'a', encoding='utf-8') as f:
            for i in output_json:
                json.dump(i, f, ensure_ascii=False)
                f.write("\n")

    except Exception as e:
        logger.error(f"保存JSON文件时发生错误: {e}")

def save_data_to_csv(buffer,config):
    owner,name,mytype = config['owner'],config['name'],config['mytype']
    # ... (保存函数与上一版相同) ...
    print(f"\n--- 正在保存 {len(buffer)} 条记录到文件... ---")
    result = []
    for item in buffer:
        result.append({'createdAt':item['created_at']})
    df = pd.DataFrame(list(result))
    df['date'] = pd.to_datetime(df['createdAt']).dt.date
    df = df.sort_values(by='createdAt').reset_index(drop=True)
    if mytype == 'stargazers':
        daily_stars = df.groupby('date').size().reset_index(name='stars')
    else:
        daily_stars = df.groupby('date').size().reset_index(name=mytype)
    # daily_stars['cumulative_stars'] = daily_stars['stars'].cumsum()
    output_filename = f"{mytype}/{owner}_{name}.csv"
    file_exists = os.path.exists(output_filename)
    daily_stars.to_csv(output_filename, index=False,mode="a",header=not file_exists)
    buffer.clear()
    print(f"--- 保存成功: {output_filename} ---")

def gather_forks(url):
    thread_name = threading.current_thread().name
    id = int(thread_name.split("_")[1])%len(GITHUB_TOKENS)
    github_token = GITHUB_TOKENS[id]
    if "forks" in url:
        headers = {
            'Accept': 'application/vnd.github.v3+json',
            'User-Agent': 'GitHub-Fork-Fetcher',  # 使用一个更相关的名称
            'Authorization': f"token {github_token}",  # 换成你真实的Personal Access Token

        }
    elif "stargazers" in url:
        headers = {
                "Accept": "application/vnd.github.v3.star+json",  # 关键：获取标星时间戳
                "User-Agent": "GitHub-Stargazer-Fetcher",  # 推荐设置User-Agent
                "Authorization": f"token {github_token}"
            }
    result = run_query(url,headers=headers,proxies=proxies)
    if not result:
        logger.critical("获取数据的主请求失败，无法继续。脚本终止。")
        return

    return result
# ==============================================================================
# 5. 主程序
# ==============================================================================
def main(fullname):
    logger.info("=" * 20 + " 脚本开始执行 " + "=" * 20)

    if GITHUB_TOKEN == "YOUR_GITHUB_API_TOKEN" or not GITHUB_TOKEN:
        logger.error("!!! 配置不完整: 请在脚本中正确设置 GITHUB_TOKEN。")
        return
    owner,name = fullname.split("/")

    mytype = 'forks'

    count = df[df['fullname'] == fullname][mytype].values
    config = {'owner': owner, 'name': name, 'mytype': mytype}
    logger.info(f"目标: {config['owner']}/{config['name']} {mytype} #{config['mytype']}")
    page = 1
    max_page = int(count[0]/100+5)
    urls = []
    for i in range(page, max_page):
        urls.append(f"https://api.github.com/repos/{owner}/{name}/{mytype}?page={i}&per_page={100}")
    has_next_page = True
    buffer = []
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(GITHUB_TOKENS)) as executor:
            for data in tqdm(executor.map(gather_forks, urls), total=len(urls), desc="抓取进度"):
                if data:
                    buffer.extend(data)
                # if len(buffer) >= 2000:
                #     save_data_to_csv(buffer, config)
                #     buffer.clear()

            # 写入剩余未满批次部分
        if buffer:
            save_data_to_csv(buffer, config)
            buffer.clear()
        print("所有文件下载完成！")
        logger.info("\n" + "=" * 22 + " 脚本执行结束 " + "=" * 22)
    except Exception as e:
        print(e)

def check(owner,name,stars,mytype):
    filename = f"{mytype}/{owner}_{name}.csv"
    if not os.path.exists(filename):
        return False
    df = pd.read_csv(filename)
    if mytype == 'stargazers':
        mytype = "stars"
    if (df[mytype].sum() - stars>0)|(abs(df[mytype].sum() - stars)/stars <= 0.01):
        return True
    os.remove(filename)
    return False


if __name__ == "__main__":
    # time1 = time.time()
    # main("kimperator","MologieDetours",'stargazers',49)
    # print(time.time() - time1)
    mytype = 'forks'
    repos_name=[]
    for index, row in df.iterrows():
        fullname = row['fullname']
        forks = row['forks']
        repos_name.append(fullname)
        owner,name = fullname.split('/')
        if check(owner,name,forks,mytype):
            print(f'{owner}_{name}:{forks}已提取完成')
            continue
        if forks >40000:
            logger.info(f'{fullname} forks > 40000')
            logger.info('*'*20)
            logger.info('\n')
            continue
        main(fullname=row['fullname'])
    # with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
    #     list(tqdm(executor.map(main, repos_name),total=len(repos_name),desc="下载进度"))
    # for fullname in repos_name:
    #     time1 = time.time()
    #     main1(fullname)
    #     print("用时："+(time.time()-time1))
