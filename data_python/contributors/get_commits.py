import concurrent
import logging
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from xmlrpc.client import DateTime

import pandas as pd

import requests
import yaml
from fontTools.misc.cython import returns
from pymongo import MongoClient
from tqdm import tqdm



with open("../resource/config.yaml", 'r') as conf:
    config = yaml.safe_load(conf)
GITHUB = config["github_api"]
PAT = GITHUB['PAT']
GITHUB_TOKEN = GITHUB['GITHUB_TOKEN']
GITHUB_TOKEN_1 = GITHUB['GITHUB_TOKEN_1']
GITHUB_TOKENS = GITHUB['GITHUB_TOKENS']
HEADERS = {"Authorization": f"bearer {GITHUB_TOKEN_1}",
           "Content-Type": "application/json"}
API_URL = GITHUB["GRAPHQL_API_URL"]
REST_API_URL = GITHUB["REST_API_URL"]
proxies = GITHUB["proxies"]

# --- 结束配置 ---
# --- 行为配置 ---

LOG_FILE = "../log/get_commits.log"
REQUEST_TIMEOUT = 15
MAX_RETRIES = 1
BACKOFF_FACTOR = 2
client = MongoClient("mongodb://localhost:27017")  # 修改为你的 MongoDB URI
db = client["fang"]
collection = db['commits']
from itertools import cycle
token_cycle = cycle(GITHUB_TOKENS)

def get_token():
    return next(token_cycle)



# 查询某个时刻开发者参与的项目个数

# ==============================================================================
# 2. 日志设置
# ==============================================================================
def setup_logging():
    """配置日志记录器"""
    logger = logging.getLogger("pr_issue_number")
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
Query = """
query getCommitInfo($owner: String!, $repoName: String!, $commitHash: GitObjectID!) {
  repository(owner: $owner, name: $repoName) {
    object(oid: $commitHash) {
      ... on Commit {
        oid
        url
        author {
          name
          email
          user {
            login
          }
        }
      }
    }
  }
}

"""


#url：api地址  query：graphql地址 variables：参数，rest和graphql都有
def run_query(url, query=None, github_token=None, variables=None, headers=None, proxies=None):

    """发送GraphQL请求，包含超时和指数退避重试逻辑。"""
    if url.startswith("https://api.github.com/graphql"):
        # headers = {"Authorization": f"bearer {GITHUB_TOKEN}", "Content-Type": "application/json"}
        query = Query
        owner, name, sha = url.replace("https://api.github.com/graphql/", "").split("/")
        variables = {'owner': owner, "repoName": name, "commitHash": sha}
        headers = {
            "Authorization": f"Bearer {github_token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "My-Python-GraphQL-Client/1.0"
        }
        for attempt in range(MAX_RETRIES):
            try:
                logger.debug(f"发送GraphQL请求 (第 {attempt + 1}/{MAX_RETRIES} 次尝试)...")


                response = requests.post("https://api.github.com/graphql", headers=headers,
                                         json={'query': query, 'variables': variables}, timeout=REQUEST_TIMEOUT,
                                         proxies=proxies)
                time.sleep(0.2)
                response.raise_for_status()
                data = response.json()
                if data:
                    data = data.get('data',{}) if data is not None else None
                    if not data:return None
                    data = data.get('repository',{})
                    if not data: return None
                    data = data.get('object',{})
                    if not data: return None

                    author = data.pop('author')
                    user = author.pop('user')
                    author['login'] = user.get('login') if user is not None else None
                    data['author'] = author
                    data['commit'] = {}
                    data['commit']['author']  = author
                    data['sha'] = data.pop('oid')
                return data
            except requests.exceptions.RequestException as e:
                print(e)
                # logger.warning(f"请求失败 (第 {attempt + 1}/{MAX_RETRIES} 次尝试)。错误: {e}")
            if attempt < MAX_RETRIES - 1:
                backoff_time = (BACKOFF_FACTOR ** attempt) + random.uniform(0, 1)
                # logger.info(f"将在 {backoff_time:.2f} 秒后重试...")
                time.sleep(backoff_time)
        logger.error(f"API请求在 {MAX_RETRIES} 次重试后仍然失败。")
        return None
    else:
        headers = {
            'Accept': 'application/vnd.github.v3+json',
            'User-Agent': 'GitHub-Fork-Fetcher',  # 使用一个更相关的名称
            'Authorization': f"token {github_token}",  # 换成你真实的Personal Access Token

        }
        for attempt in range(MAX_RETRIES):
            try:
                logger.debug(f"发送GraphQL请求 (第 {attempt + 1}/{MAX_RETRIES} 次尝试)...")

                response = requests.get(url, headers=headers,
                                         params=variables, timeout=REQUEST_TIMEOUT,
                                         proxies=proxies)
                # time.sleep(0.5)
                response.raise_for_status()


                return response.json()
            except requests.exceptions.RequestException as e:
                print(e)
                # logger.warning(f"请求失败 (第 {attempt + 1}/{MAX_RETRIES} 次尝试)。错误: {e}")
            if attempt < MAX_RETRIES - 1:
                backoff_time = (BACKOFF_FACTOR ** attempt) + random.uniform(0, 1)
                # logger.info(f"将在 {backoff_time:.2f} 秒后重试...")
                time.sleep(backoff_time)
        logger.error(f"API请求在 {MAX_RETRIES} 次重试后仍然失败。token:{github_token} <UNK>")
        return None

def get_commits_from_api(url):
    # thread_name = threading.current_thread().name
    # id = int(thread_name.split("_")[1]) % len(GITHUB_TOKENS)
    github_token = get_token()
    sha = url.split('/')[-1]

    # mongo = collection.find_one({"sha": sha})
    # if mongo:
    #     # print(f"已经持久化了:{sha}\n")
    #
    #     return
    data = run_query(url, github_token=github_token)
    return data


def mongo_update(commit):
    try:
        sha = commit['commit_hash']
        filter_query = {"sha": sha}
        collection = db['commits']
        mongodata = collection.find_one({"sha": sha})

        if mongodata == None: return
        files = mongodata.get("files", [])

        if files is None:
            files = []
            changed_files  = commit['changed_files']
            if isinstance(changed_files, str):
                changed_files = [f.strip() for f in changed_files.split(";") if f.strip()]
            else:
                changed_files = []
            for changed_file in changed_files:
                files.append({"filename":changed_file})

        insertions = commit['insertions']
        deletions = commit['deletions']
        author_date = commit['author_date']

        # 定义聚合管道作为更新逻辑
        # 注意更新操作不再是简单的字典，而是一个列表（管道）
        update_operation = {
                "$set": {
                    # 计算新分数：当前分数 + 10
                    'files': files,
                    'insertions': int(insertions),
                    'deletions': int(deletions),
                    'author_date':author_date
                }
            }

        result = collection.update_one(filter_query, update_operation)
    except RuntimeError as e:
        print(e)
    # if result.modified_count > 0:
    #     print("成功为 1 个文档添加了新字段。")
    # elif result.matched_count > 0:
    #     print("文档已找到，但数据未发生变化。")
    # else:
    #     print("没有找到匹配的文档。")

def test():
    files_name = f"commits/scikit-learn_scikit-learn_commits.csv"
    df = pd.read_csv(files_name)
    df = df[df['is_merge'] == False]
    for index, commit in df.iterrows():
        mongo_update(commit)
if __name__=="__main__":
    # test()
    repo_info = pd.read_csv("../resource/repo_by_stars_archived.csv")
    Flag = True
    count = 0
    names = []
    while Flag:
        for index, row in repo_info.iterrows():
            fullname = row['fullname']

            collection = db['commits']
            shas = [data.get("sha") for data in collection.find({"name": fullname},{"_id":0,"sha":1})]
            owner, repo = fullname.split("/")

            files_name = f"commits/{owner}_{repo}_commits.csv"
            df = pd.read_csv(files_name)


            df = df[df['is_merge']==False]

            commits = []
            commit_urls_graphql = []
            commit_urls_rest = []
            commit_urls = []
            hash = []
            commit_hashes = set()

            final_commit_hashes = []

            # repo_url = f"https://api.github.com/repos/{owner}/{repo}/commits"
            # graphql_url = f"https://api.github.com/graphql/{owner}/{repo}"
            # for index, commit in df.iterrows():
            #     # if commit['is_merge']:continue
            #     commit_hash = commit['commit_hash']
            #
            #     commit_hashes.add(commit_hash)
            # i = 0
            # diff = list(set(commit_hashes) - set(shas))
            # for commit_hash in diff:
            #     if index%2==0:
            #         commit_urls.append(f"{repo_url}/{commit_hash}")
            #     else:
            #         commit_urls.append(f"{graphql_url}/{commit_hash}")
            #     i = i+1
            # collection = db['commits']
            # with concurrent.futures.ThreadPoolExecutor(max_workers=int(2*len(GITHUB_TOKENS))) as executor:
            #     for res in tqdm(executor.map(get_commits_from_api, commit_urls), total=len(commit_urls), desc=f"{fullname}:抓取进度"):
            #         if res:
            #             res['name'] = fullname
            #             commits.append(res)
            #         if len(commits)>1000:
            #             collection.insert_many(commits)
            #             commits = []
            # if commits:
            #     collection.insert_many(commits)
            #     commits = []

            for index, commit in df.iterrows():
                commits.append(commit)

            with concurrent.futures.ThreadPoolExecutor(max_workers=14) as executor:
                for _ in tqdm(executor.map(lambda h: mongo_update(h), commits),
                              total=len(commits), desc=f"{fullname}:抓取进度"):
                    1

        Flag = False

    print(count)


