import logging
import os
import csv
import shutil
import sys
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import stat
from pydoc import describe


LOG_FILE = 'commits.log'
import pandas as pd
def setup_logging():
    """配置日志记录器"""
    logger = logging.getLogger("commits.log")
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

def check_git_integrity(repo_path):
    """
    检查指定路径的 Git 仓库的完整性。

    参数:
    repo_path (str): Git 仓库的本地路径。

    返回:
    bool: 如果仓库完整性检查成功则返回 True，否则返回 False。
    """
    if not os.path.isdir(repo_path):
        print(f"❌ 错误：路径 '{repo_path}' 不存在。")
        return False

    # # 检查路径是否是 Git 仓库
    # if not os.path.isdir(os.path.join(repo_path, '.git')):
    #     print(f"❌ 错误：路径 '{repo_path}' 不是一个 Git 仓库。")
    #     return False

    print(f"✅ 正在对仓库 '{repo_path}' 进行完整性检查...")

    # 使用 subprocess 运行 git fsck --full 命令
    try:
        # --all: 检查所有可达对象。
        # --full: 检查所有对象。
        # -C {repo_path}: 在指定路径执行命令。
        result = subprocess.run(
            ['git', f"--git-dir={repo_path}", 'fsck', '--full'],
            capture_output=True,
            text=True,
            encoding='utf-8',
            check=True  # 如果命令返回非零退出码，则抛出异常
        )

        # 如果命令成功运行且没有输出任何错误信息，则认为仓库是完整的
        if not result.stdout and not result.stderr:
            print("✅ 仓库完整性验证成功！未发现任何问题。")
            return True
        else:
            # git fsck 有时会输出一些非致命性的信息，但如果 check=True，通常是致命错误。
            # 这里我们打印所有输出以便用户查看。
            print("❌ 仓库完整性验证失败。Git fsck 报告了以下问题：")
            print("--- Git fsck 输出 ---")
            print(result.stdout)
            print(result.stderr)
            print("---------------------")
            if "fatal" in result.stderr or "error" in result.stderr:
                return False, result.stderr.strip()
            else:
                # 含有 warning，例如 zeroPaddedFilemode
                print(f"⚠️ 发现警告：\n{result.stdout.strip()}")
                return True, "有警告但无致命错误"

    except FileNotFoundError:
        print("❌ 错误：未找到 'git' 命令。请确保 Git 已安装并已添加到系统路径。")
        return False
    except subprocess.CalledProcessError as e:
        # 如果 git fsck 发现严重问题，它会返回非零退出码
        print("❌ 仓库完整性验证失败。Git fsck 报告了严重错误：")
        print("--- Git fsck 输出 ---")
        print(e.stdout)
        print(e.stderr)
        print("---------------------")
        return False


def force_delete_repo(repo_path):
    def on_rm_error(func, path, exc_info):
        try:
            os.chmod(path, stat.S_IWRITE)
            func(path)
        except Exception as e:
            print(f"⚠️ 删除时权限错误且无法修复：{path}\n{e}")

    if os.path.exists(repo_path):
        print(f"🗑️ 正在删除已存在仓库路径: {repo_path}")
        shutil.rmtree(repo_path, onerror=on_rm_error)
        print("✅ 删除完成。")
    else:
        print(f"⚠️ 路径不存在，无需删除: {repo_path}")
    if os.path.exists(repo_path):
        os.remove(repo_path)


def clone_with_progress(ssh_url, local_path):
    process = subprocess.Popen(
        ["git", "clone", "--bare", "--progress", repo_url, local_path],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True, 
        bufsize=1,
        universal_newlines=True
    )
    # 实时打印 git 输出，包括速度信息
    for line in process.stdout:
        print(line)
    process.wait()
    if process.returncode == 0:
        print("克隆完成！")
    else:
        logger.error(f"克隆失败:{local_path}")
        print("克隆失败！")



def clone_or_update_repo(repo_url, local_path, use_proxy=None, depth=None, need_to_update=False):
    """克隆或更新仓库，支持代理和浅克隆"""
    # 配置代理
    env = os.environ.copy()
    if use_proxy and isinstance(use_proxy, str):
        env['HTTP_PROXY'] = use_proxy
        env['HTTPS_PROXY'] = use_proxy
        print(f"已配置Git代理: {use_proxy}")

    if os.path.exists(local_path):
        # if os.path.exists(os.path.join(local_path, '.git')):
        if check_git_integrity(local_path):
            print(f"本地仓库已存在..")
            if need_to_update:
                # authenticated_url = repo_url.replace('https://', f'https://{username}:{pat}@')
                # 使用fetch更新仓库
                # cmd = ["git", "-C",local_path, "fetch", "--all"]
                clone_with_progress(repo_url, local_path)
            return True
        else:
            print(f"目录存在但不完整，删除并重新克隆...")
            force_delete_repo(local_path)
            clone_with_progress(repo_url, local_path)
            return True
            # subprocess.run(["git", "clone", repo_url, local_path])
    else:
        # 确保父目录存在
        parent_dir = os.path.dirname(os.path.abspath(local_path))
        if parent_dir and not os.path.exists(parent_dir):
            os.makedirs(parent_dir, exist_ok=True)

    # # 克隆命令
    # cmd = ["git", "clone", "--no-single-branch"]
    #
    # # 添加浅克隆选项
    # if depth:
    #     cmd.extend(["--depth", str(depth)])
    #
    # cmd.extend([repo_url, local_path])
    #
    # # 执行克隆
    # print(f"正在克隆仓库 {repo_url}...")
    # result = subprocess.run(cmd, env=env)
    # return result.returncode == 0


def get_all_branches(local_path):
    """获取所有远程分支名称"""
    cmd = ["git", f"--git-dir={local_path}", "branch", "-a"]
    output = subprocess.check_output(cmd).decode('utf-8').strip().split('\n')


    # 过滤和清理分支名称
    branches = []
    for line in output:
        if '->' in line:
            print(f"error! Skipping symbolic reference: '{line}'")
            continue  # Move to the next item in the loop
        line = line.strip().lstrip('* ')
        branches.append(line)
        # if "HEAD" not in line:  # 排除 HEAD 引用
        #     # 移除 "origin/" 前缀
        #     if line.startswith("origin/"):
        #         branches.append(line[7:])

    return branches
def get_commit_data_fast(local_path, branch_name, max_count=None):
    """使用原生Git命令快速获取提交信息"""
    # 构建Git log命令，使用自定义格式
    cmd = ["git", f"--git-dir={local_path}", "log", f"{branch_name}",
           "--pretty=format:%H|%an|%ae|%cn|%ce|%at|%ct|%s", "--numstat"]

    if max_count:
        cmd.append(f"-{max_count}")

    # 执行命令获取输出
    output = subprocess.check_output(cmd).decode('utf-8', errors='replace')

    # 解析输出
    commits = []
    commit_data = None
    stats = {"insertions": 0, "deletions": 0, "files": 0}
    changed_files = []

    for line in output.split('\n'):
        if line.startswith(' '):
            # 这可能是提交消息的延续，忽略
            continue
        elif '|' in line:
            # 这是新的提交记录
            # 如果已经有提交信息，先保存它
            if commit_data:
                commit_data["stats"] = stats
                commit_data["changed_files"] = '; '.join(changed_files)
                commits.append(commit_data)

                # 重置统计信息
                stats = {"insertions": 0, "deletions": 0, "files": 0}
                changed_files = []

            # 解析新的提交
            parts = line.split('|')
            if len(parts) >= 8:
                try:
                    # 转换时间戳为ISO格式日期
                    timestamp1 = int(parts[5])
                    timestamp2 = int(parts[6])
                    date_author = datetime.fromtimestamp(timestamp1).isoformat()
                    date_commiter = datetime.fromtimestamp(timestamp2).isoformat()
                    des = None
                    if parts[7].lower().__contains__("merge"):
                        des = "merge"

                    commit_data = {
                        "commit_hash": parts[0],
                        "author_name": parts[1],
                        "author_email": parts[2],
                        "committer_name": parts[3],
                        "committer_email": parts[4],
                        "author_date": date_author,
                        "committer_date": date_commiter,
                        "branch": branch_name,
                        "description": des
                    }
                except (ValueError, IndexError):
                    commit_data = None
        elif line and commit_data:
            # 这是一个文件的变更统计
            parts = line.split()
            if len(parts) >= 3:
                try:
                    # 文件统计格式: 添加行数 删除行数 文件名
                    insertions = int(parts[0]) if parts[0] != '-' else 0
                    deletions = int(parts[1]) if parts[1] != '-' else 0
                    file_name = ' '.join(parts[2:])

                    stats["insertions"] += insertions
                    stats["deletions"] += deletions
                    stats["files"] += 1
                    changed_files.append(file_name)
                except (ValueError, IndexError):
                    pass

    # 保存最后一个提交
    if commit_data:
        commit_data["stats"] = stats
        commit_data["changed_files"] = '; '.join(changed_files)
        commits.append(commit_data)

    return commits


def process_branch(local_path, branch_name, max_commits):
    """处理单个分支的提交"""
    try:
        commits = get_commit_data_fast(local_path, branch_name, max_commits)
        print(f"  分支 {branch_name} 完成，处理了 {len(commits)} 个提交")
        return commits
    except Exception as e:
        print(f"  处理分支 {branch_name} 时出错: {str(e)}")
        return []


def analyze_repository_fast(repo_url, local_path, output_file, check = True,use_proxy=None, max_commits=None,
                            all_branches=True, parallel=True, workers=4, shallow_clone=None, just_download_repo = True, need_to_update=False):
    """快速分析Git仓库提交历史"""
    start_time = datetime.now()
    print(f"开始分析，时间: {start_time.isoformat()}")

    # local_path = f"--git-dir={local_path}"
    # 克隆或更新仓库
    if check:

        if not clone_or_update_repo(repo_url, local_path, use_proxy, shallow_clone,need_to_update):
            print("仓库克隆失败，退出分析")
            return
    if just_download_repo:
        return
    # # 获取分支列表
    if all_branches:
        branches = get_all_branches(local_path)
        print(f"检测到 {len(branches)} 个远程分支")
    else:
        # 获取当前分支
        cmd = ["git", f"--git-dir={local_path}", "rev-parse", "--abbrev-ref", "HEAD"]
        current_branch = subprocess.check_output(cmd).decode('utf-8').strip()
        branches = [current_branch]
        print(f"只分析当前分支: {current_branch}")

    # 用于存储所有提交的字典，键为commit hash
    all_commits = {}
    total_branches_processed = 0

    # 决定使用并行或串行处理
    if parallel and len(branches) > 1:
        print(f"使用 {workers} 个并行工作线程处理分支")
        with ThreadPoolExecutor(max_workers=workers) as executor:
            # 创建提交分析任务
            future_to_branch = {
                executor.submit(process_branch, local_path, branch, max_commits): branch
                for branch in branches
            }

            # 收集结果
            for future in as_completed(future_to_branch):
                branch = future_to_branch[future]
                try:
                    branch_commits = future.result()
                    # 合并结果，避免重复
                    for commit in branch_commits:
                        commit_hash = commit["commit_hash"]
                        if commit_hash not in all_commits:
                            all_commits[commit_hash] = commit

                    total_branches_processed += 1
                    print(f"已完成 {total_branches_processed}/{len(branches)} 个分支")
                except Exception as e:
                    print(f"处理分支 {branch} 时出错: {str(e)}")
    else:
        print("使用串行处理分支")
        for branch in branches:
            branch_commits = process_branch(local_path, branch, max_commits)
            # 合并结果，避免重复
            for commit in branch_commits:
                commit_hash = commit["commit_hash"]
                if commit_hash not in all_commits:
                    all_commits[commit_hash] = commit

            total_branches_processed += 1
            print(f"已完成 {total_branches_processed}/{len(branches)} 个分支")

    # 将结果写入CSV
    print(f"正在将 {len(all_commits)} 个唯一提交写入CSV: {output_file}...")

    # 确定CSV列
    fieldnames = [
        'commit_hash', 'author_name', 'author_email', 'committer_name', 'committer_email','author_date',
        'commit_date', 'files_changed', 'insertions', 'deletions',
        'changed_files', 'branch','description'
    ]

    # 写入CSV
    with open(output_file, 'a', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for commit in all_commits.values():
            # 准备CSV行
            row = {
                'commit_hash': commit['commit_hash'],
                'author_name': commit['author_name'],
                'author_email': commit['author_email'],
                'committer_name': commit['committer_name'],
                'committer_email': commit['committer_email'],
                'author_date': commit['author_date'],
                'commit_date': commit['committer_date'],
                'files_changed': commit['stats']['files'],
                'insertions': commit['stats']['insertions'],
                'deletions': commit['stats']['deletions'],
                'changed_files': commit['changed_files'],
                'branch': commit['branch'],
                'description':commit['description']
            }
            writer.writerow(row)
        csvfile.close()


    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    print(f"分析完成！共处理 {len(all_commits)} 个唯一提交，来自 {len(branches)} 个分支")
    print(f"结果已保存至: {output_file}")
    print(f"总耗时: {duration:.2f} 秒")


if __name__ == "__main__":
    import yaml
    with open("../resource/config.yaml", 'r') as conf:
        config = yaml.safe_load(conf)
    GITHUB = config["github_api"]
    GITHUB_TOKEN = GITHUB['GITHUB_TOKEN']
    GITHUB_TOKEN_1 = GITHUB['GITHUB_TOKEN_1']
    PAT = GITHUB['PAT']
    HEADERS = {"Authorization": f"bearer {GITHUB_TOKEN}",
               "Content-Type": "application/json"}
    API_URL = GITHUB["GRAPHQL_API_URL"]
    proxies = GITHUB["proxies"]
    l = [
        #     # '2dust/v2rayN',
             'scikit-learn/scikit-learn',
        # 'ryanoasis/nerd-fonts'
    ]

    # 命令行参数处理
    # df = pd.read_csv("../resource/repo_by_stars_final.csv")
    #
    # for index, row in df.iterrows():
    #     fullname = row['fullname']
    #     # if fullname in l :continue
    #     owner, repo = fullname.split("/")


    for fullname in l:
        owner, repo = fullname.split('/')

        # 默认配置
        # repo_url = f"https://github.com/{owner}/{repo}.git"  # 请替换为您需要分析的仓库
        # repo_url = f"git@github.com:{owner}/{repo}.git"
        repo_url = f"https://{PAT}@github.com/{owner}/{repo}.git"
        local_path = f"D:/research/dataset/clone/{owner}_{repo}"
        os.makedirs(local_path, exist_ok=True)
        output_file = f"commits/{owner}_{repo}_commits.csv"  # 默认为CSV
        proxy = proxies  # 如需使用代理，请填入代理地址，例如 "http://127.0.0.1:7890"
        # proxy = {}
        max_commits = None  # 不限制commit数量

        # 如果输出文件没有.csv扩展名，添加它
        if not output_file.lower().endswith('.csv'):
            output_file += '.csv'

        # 高级配置选项
        check = False #检查仓库完整性
        all_branches = True  # 是否分析所有分支
        parallel = True  # 是否并行处理分支
        workers = 4  # 并行工作线程数
        shallow_clone = None  # 设置为数字可启用浅克隆，例如1000表示只克隆最近1000个提交
        need_to_update = False #是否需要更新仓库
        just_download_repo = False #只需要下载，分析之后再说。
        # 确保输出文件有CSV扩展名
        if not output_file.lower().endswith('.csv'):
            output_file += '.csv'

        print("=== 超快速Git仓库提交分析器 ===")
        print(f"仓库URL: {repo_url}")
        print(f"本地路径: {local_path}")
        print(f"输出文件: {output_file}")
        print(f"代理设置: {proxy if proxy else '无'}")
        print(f"最大提交数: {max_commits if max_commits else '全部'}")
        print(f"分析所有分支: {'是' if all_branches else '否'}")
        print(f"并行处理: {'是' if parallel else '否'}")
        print(f"工作线程: {workers}")
        print(f"浅克隆深度: {shallow_clone if shallow_clone else '完整克隆'}")
        print(f"是否需要更新仓库: {'是' if need_to_update else '不需要'}")
        print(f"是否仅下载仓库：{'是' if just_download_repo else '不是'}")
        print("============================")

        print("start:", datetime.now())
        analyze_repository_fast(
            repo_url, local_path, output_file, check, proxy, max_commits,
            all_branches, parallel, workers, shallow_clone, just_download_repo, need_to_update
        )
        print("end:", datetime.now())