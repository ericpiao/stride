# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
import warnings

warnings.filterwarnings('ignore')


class HierarchicalHealthCalculator:
    """
    两阶段分层 MCDM 健康指数计算器
    1. 利用 PCA 将保留下来的特征自动划分为几个正交的子维度 (如活跃度、结构、响应)。
    2. 第一阶段：在各个子维度内部，使用 EWM (熵权法) + TOPSIS 计算子健康分。
    3. 第二阶段：根据各主成分的解释方差占比，将子健康分加权合成为全局总健康分 (Total_Health)。
    """

    def __init__(self, df, feature_cols, pos_cols, neg_cols, variance_threshold=0.80):
        self.raw_df = df.copy()
        self.feature_cols = [c for c in feature_cols if c in df.columns]
        self.pos_cols = set(pos_cols)
        self.neg_cols = set(neg_cols)
        self.variance_threshold = variance_threshold

        # 内部状态变量
        self.imputed_df_ = None
        self.feature_mapping_ = {}  # 记录哪个特征归属于哪个主成分
        self.pc_weights_ = {}  # 记录各个主成分的合成权重

    def _align_polarity_and_scale(self, df, cols):
        """极性对齐与标准化 (映射到 0.0001 ~ 1 之间，防熵权法 log(0) 报错)"""
        out = pd.DataFrame(index=df.index)
        scaler = MinMaxScaler(feature_range=(0.0001, 1.0))

        for c in cols:
            scaled = scaler.fit_transform(df[[c]]).flatten()
            if c in self.neg_cols:
                # 如果是负向指标，进行翻转 (值越小，翻转后越接近 1，代表越健康)
                scaled = 1.0001 - scaled
            out[c] = scaled
        return out

    def _calculate_ewm_weights(self, df_norm):
        """客观赋权：熵权法 (EWM)"""
        p = df_norm.div(df_norm.sum(axis=0), axis=1)
        p = p.replace(0, 1e-9)  # 双重保险
        n = len(df_norm)

        entropy = - (1.0 / np.log(n)) * (p * np.log(p)).sum(axis=0)
        utility = 1 - entropy
        weights = utility / utility.sum()
        return weights

    def _calculate_topsis(self, df_norm, weights):
        """逼近理想解排序法 (TOPSIS)"""
        Z = df_norm * weights

        # 因为极性已经全部对齐为了正向（越大越好），所以正理想解就是 max，负理想解就是 min
        Z_plus = Z.max()
        Z_minus = Z.min()

        D_plus = np.sqrt(((Z - Z_plus) ** 2).sum(axis=1))
        D_minus = np.sqrt(((Z - Z_minus) ** 2).sum(axis=1))

        # 贴近度 C (0~1之间)
        C = D_minus / (D_plus + D_minus + 1e-9)
        return C

    def run(self):
        print("====== 🚀 开始构建分层健康指数 (Hierarchical Health Index) ======")

        # ---------------------------------------------------------
        # 步骤 1: 防弹级数据插补 (处理静默窗口导致的 NaN 和 Inf)
        # ---------------------------------------------------------
        print("1. 正在清理极值与缺失值 (Imputation)...")
        X = self.raw_df[self.feature_cols].copy()
        X = X.replace([np.inf, -np.inf], np.nan)

        imputer = SimpleImputer(strategy='median')
        X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=self.feature_cols, index=X.index)
        self.imputed_df_ = X_imputed

        # ---------------------------------------------------------
        # 步骤 2: 数据驱动的维度划分 (PCA)
        # ---------------------------------------------------------
        print("2. 正在执行主成分分析 (PCA) 划分正交维度...")
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_imputed)

        pca = PCA()
        pca.fit(X_scaled)

        exp_var = pca.explained_variance_ratio_
        cum_var = np.cumsum(exp_var)
        # 提取解释累计方差达到阈值（如 80%）所需的主成分个数
        n_components = np.argmax(cum_var >= self.variance_threshold) + 1
        print(f"   -> 提取了 {n_components} 个子维度，累计解释总体方差: {cum_var[n_components - 1] * 100:.2f}%")

        # 将每个特征分配到其载荷绝对值最大的主成分中
        loadings = pd.DataFrame(
            pca.components_[:n_components].T,
            columns=[f'PC{i + 1}' for i in range(n_components)],
            index=self.feature_cols
        )

        for i in range(n_components):
            self.feature_mapping_[f'PC{i + 1}'] = []

        for feat in self.feature_cols:
            best_pc = loadings.loc[feat].abs().idxmax()
            self.feature_mapping_[best_pc].append(feat)

        print("   -> 📌 维度特征归属清单:")
        for pc, feats in self.feature_mapping_.items():
            print(f"      [{pc}] (权重: {exp_var[int(pc[2:]) - 1] * 100:.1f}%): {feats}")

        # ---------------------------------------------------------
        # 步骤 3: 两阶段 MCDM 算分
        # ---------------------------------------------------------
        print("3. 正在执行第一阶段：计算各维度子健康分 (EWM+TOPSIS)...")
        result_df = self.raw_df.copy()
        pc_scores = pd.DataFrame(index=result_df.index)
        total_pca_weight = 0

        for pc, feats in self.feature_mapping_.items():
            if len(feats) == 0:
                pc_scores[pc] = 0
                continue

            # 内部算分：极性翻转 -> 熵权 -> TOPSIS
            df_norm = self._align_polarity_and_scale(X_imputed, feats)
            w = self._calculate_ewm_weights(df_norm)
            score = self._calculate_topsis(df_norm, w)

            result_df[f'{pc}_Health'] = score
            pc_scores[pc] = score

            # 记录用于第二阶段合成的权重
            pc_idx = int(pc[2:]) - 1
            self.pc_weights_[pc] = exp_var[pc_idx]
            total_pca_weight += exp_var[pc_idx]

        print("4. 正在执行第二阶段：加权合成系统总健康指数 (Total Health)...")
        total_health = np.zeros(len(result_df))
        for pc in self.feature_mapping_.keys():
            if len(self.feature_mapping_[pc]) > 0:
                # 权重归一化（使各成分权重加起来等于1）
                normalized_weight = self.pc_weights_[pc] / total_pca_weight
                total_health += pc_scores[pc] * normalized_weight

        result_df['Total_Health'] = total_health

        print("✅ 计算完成！数据框已新增 PC 子维度得分与 Total_Health 总分。\n")
        return result_df


# ==========================================
# 🚀 如何调用的极简示例
# ==========================================
if __name__ == "__main__":
    # 1. 假设你已经获取了 SmartFeatureSelectorV2 筛选后的干净特征列
    # final_cols = selector.get_selected_features()
    # 假设你的数据是 df_all

    """
    # 2. 手动指定哪些是“正向指标”，哪些是“负向指标”
    pos_indicators = ['commits_count', 'developers', 'merged_pull_requests_count', 'sw_issue']
    neg_indicators = ['organizational_silos', 'lone_wolves', 'gini_degree_issue']

    # 3. 初始化分层计算器
    calc = HierarchicalHealthCalculator(
        df=df_all, 
        feature_cols=final_cols, 
        pos_cols=pos_indicators, 
        neg_cols=neg_indicators,
        variance_threshold=0.80 # 提取达到 80% 方差的维度
    )

    # 4. 一键执行算分！
    final_scored_df = calc.run()

    # 查看结果
    print(final_scored_df[['fullname', 'start', 'PC1_Health', 'PC2_Health', 'Total_Health']].head())
    """