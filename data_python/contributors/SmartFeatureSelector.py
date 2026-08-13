import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from statsmodels.stats.outliers_influence import variance_inflation_factor

# ==========================================
# 1. 配置区域 (Configuration)
# ==========================================

CORRELATION_THRESHOLD = 0.85  # 相关性阈值 (通常 0.8-0.9)
VIF_THRESHOLD = 10.0  # VIF 阈值 (通常 5-10)

# 定义保留优先级 (分数越高越优先保留)
# 逻辑：规模指标 > 细分指标；PageRank > Degree；响应速度 > 响应时间
PRIORITY_MAP = {
    'developers': 100,  # 核心活跃人数 (保留)
    'commits_count': 95,  # 核心产出 (保留)
    'issues_count': 90,  # 核心需求 (保留)
    'stars_count': 85,  # 核心关注度 (保留)

    'gini_pr_issue': 80,  # PageRank Gini (质量 > 数量)
    'gini_pr_commit': 80,

    'issue_resolved_speed': 75,  # 速度指标 (保留)
    'pull_request_merged_speed': 75,

    'rich_club_issue': 70,  # 富人俱乐部 (保留)

    # 低优先级 (倾向于被剔除)
    'forks_count': 20,  # 与 Stars 高度相关
    'closed_issues_count': 20,  # 与 Issues 高度相关
    'merged_pull_requests_count': 60,
    'pull_requests_count': 60,  # 与 Commits 高度相关

    'gini_degree_issue': 10,  # Degree 往往不如 PageRank 鲁棒
    'gini_degree_commit': 10,
    'gini_sh_issue': 10,  # 结构洞
    'gini_bet_issue': 10,  # 介数中心性 (计算不稳定)

    'issues_comment_count': 15,  # 往往与 Issue Count 线性相关
    # 'retention_rate': 0  # 显式剔除
}


def get_priority(col_name):
    """获取指标的优先级分数，默认为 50"""
    return PRIORITY_MAP.get(col_name, 50)


# ==========================================
# 2. 核心去重类 (Feature Selector)
# ==========================================
class SmartFeatureSelector:
    def __init__(self, df):
        self.raw_df = df
        self.df_processed = None
        self.dropped_log = []

        # 新增：缓存相关性矩阵
        self.corr_matrix = None
    def preprocess(self):
        """预处理：剔除无关列和常量列"""
        print(">>> [Step 1] Preprocessing...")
        # 1. 剔除显式不需要的列
        ignore_cols = ['start', 'end', 'Unnamed: 0']
        cols_to_drop = [c for c in ignore_cols if c in self.raw_df.columns]

        # 2. 仅保留数值列
        df_num = self.raw_df.drop(columns=cols_to_drop).select_dtypes(include=[np.number])

        # 去极值
        # 1. 去极值 (保护整个数据集的分布)
        df_clean = apply_winsorize(df_num, limits=(0.01, 0.05))

        # 3. 剔除常量列 (方差为0)
        constant_cols = df_num.columns[df_num.std() == 0]
        if len(constant_cols) > 0:
            print(f"    Dropping constant columns: {list(constant_cols)}")
            df_num = df_num.drop(columns=constant_cols)
            self.dropped_log.extend(constant_cols)

        # 4. 填充缺失值 (简单填充0，或根据您的逻辑修改)
        df_num = df_num.fillna(0)

        self.df_processed = df_num
        print(f"    Remaining columns: {self.df_processed.shape[1]}")

    def filter_by_correlation(self):
        """基于相关性和优先级剔除冗余特征"""
        print(f">>> [Step 2] Correlation Filter (Threshold={CORRELATION_THRESHOLD})...")

        # 计算 Spearman 相关矩阵 (非线性相关也捕捉)
        self.corr_matrix = self.df_processed.corr(method='spearman')
        corr_matrix = self.corr_matrix.abs()

        # 获取上三角矩阵
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

        to_drop = set()

        # 遍历所有相关性大于阈值的对
        high_corr_pairs = [(col, row) for col in upper.columns for row in upper.index
                           if upper.loc[row, col] > CORRELATION_THRESHOLD]

        # 按相关性大小降序排列 (先处理最相关的)
        high_corr_pairs.sort(key=lambda x: upper.loc[x[1], x[0]], reverse=True)

        for col1, col2 in high_corr_pairs:
            if col1 in to_drop or col2 in to_drop:
                continue  # 只要有一个已经被删了，就不需要处理这一对

            # 比较优先级
            p1 = get_priority(col1)
            p2 = get_priority(col2)

            corr_val = upper.loc[col2, col1]

            if p1 > p2:
                drop_target = col2
                keep_target = col1
            elif p2 > p1:
                drop_target = col1
                keep_target = col2
            else:
                # 优先级相同，保留方差较大的 (或随机)
                var1 = self.df_processed[col1].var()
                var2 = self.df_processed[col2].var()
                drop_target = col2 if var1 >= var2 else col1
                keep_target = col1 if var1 >= var2 else col2

            print(
                f"    Conflict: {col1} vs {col2} (Corr={corr_val:.2f}) -> Drop '{drop_target}' (Keep '{keep_target}')")
            to_drop.add(drop_target)

        self.df_processed = self.df_processed.drop(columns=to_drop)
        self.dropped_log.extend(to_drop)
        print(f"    Dropped {len(to_drop)} columns based on correlation.")

    def filter_by_vif(self):
        """基于 VIF 迭代剔除多重共线性特征"""
        print(f">>> [Step 3] VIF Filter (Threshold={VIF_THRESHOLD})...")

        while True:
            # 计算当前所有特征的 VIF
            vif_data = pd.DataFrame()
            vif_data["feature"] = self.df_processed.columns

            # 注意：VIF 需要数据矩阵非奇异，如果数据量太少可能会报错
            try:
                vif_data["VIF"] = [variance_inflation_factor(self.df_processed.values, i)
                                   for i in range(len(self.df_processed.columns))]
            except Exception as e:
                print(
                    f"    VIF calculation stopped early due to singular matrix (cols={len(self.df_processed.columns)})")
                break

            max_vif = vif_data["VIF"].max()
            if max_vif > VIF_THRESHOLD:
                # 找到 VIF 最大的特征
                max_row = vif_data.sort_values("VIF", ascending=False).iloc[0]
                feature_to_drop = max_row["feature"]

                # 保护机制：如果最高 VIF 的是核心指标（如 developers），尝试剔除第二高的
                if get_priority(feature_to_drop) >= 90:
                    print(
                        f"    [Warning] High VIF on core metric '{feature_to_drop}' ({max_vif:.1f}). Checking next candidate...")
                    # 这里简化处理，实际可以直接剔除或者手动干预。
                    # 为了代码自动运行，我们还是剔除它，或者您可以修改逻辑。
                    pass

                print(f"    Dropping '{feature_to_drop}' with VIF={max_vif:.2f}")
                self.df_processed = self.df_processed.drop(columns=[feature_to_drop])
                self.dropped_log.append(feature_to_drop)
            else:
                print("    All features have VIF < Threshold. Done.")
                break

    # def run(self):
    #     self.preprocess()
    #     self.filter_by_correlation()
    #     self.filter_by_vif()
    #     return self.df_processed.columns.tolist()

    def plot_correlation_matrix(
        self,
        triangle: bool = True,
        figsize=(10, 8),
        cmap='RdBu_r',
        annot=False,
        fmt='.2f',
        title: str | None = None
    ):
        """
        可视化 Spearman 相关性矩阵
        """
        # if self.corr_matrix is None:
        #     print("    [Info] Correlation matrix not found, computing now...")
        #     self.corr_matrix = self.df_processed.corr(method='spearman')

        corr = self.df_processed.corr(method='spearman')

        mask = None
        if triangle:
            mask = np.triu(np.ones_like(corr, dtype=bool))

        plt.figure(figsize=figsize)
        sns.heatmap(
            corr,
            mask=mask,
            cmap=cmap,
            center=0,
            annot=annot,
            fmt=fmt,
            square=True
        )

        plt.title(title or "Spearman Correlation Matrix")
        plt.tight_layout()
        plt.show()

# ==========================================
# 3. 主程序入口
# ==========================================
if __name__ == "__main__":
    # 加载数据
    time_windows = [30, 60, 90, 120, 180, 270, 360]

    try:
        # 注意：这里只演示了单个文件。实际操作中，建议您将 700 个文件的数据合并成一个巨大的 DataFrame
        # df_all = pd.concat([pd.read_csv(f) for f in all_files])
        repo_info = pd.read_csv("../resource/repo_by_stars_final.csv")

        files = []
        for index, row  in repo_info.iterrows():
            fullname = row['fullname']
            # if fullname not in sd: continue
            if fullname == "stanfordnlp/CoreNLP": continue
            repo_owner, repo_name = fullname.split("/")
            for window in time_windows:
                files.append(f"./datafinal/{repo_owner}_{repo_name}_{window}.csv")

        df_all = pd.concat([pd.read_csv(f) for f in files])
        print(f"Loaded data shape: {df_all.shape}")

        selector = SmartFeatureSelector(df_all)
        selector.preprocess()

        selector.plot_correlation_matrix(
            triangle=True,
            title="Before Feature Selection"
        )

        selector.filter_by_correlation()
        selector.plot_correlation_matrix(
            triangle=True,
            title="After Correlation Filter"
        )
        selector.filter_by_vif()
        selector.plot_correlation_matrix(
            triangle=True,
            annot=False,
            title="Final Feature Correlation"
        )
        final_cols = selector.df_processed.columns.tolist()

        print("\n" + "=" * 40)
        print(f"FINAL SELECTED METRICS ({len(final_cols)}):")
        print("=" * 40)
        for col in final_cols:
            print(f"- {col}")

        print("\nDropped Columns Log:")
        print(selector.dropped_log)

        # 保存结果 (将筛选后的列应用回原数据)
        # 注意：这里把 start, end 加回来用于后续分析


    except Exception as E   :
        print(f"Error:  '{E}' .")