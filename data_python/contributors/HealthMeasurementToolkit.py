import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict

from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


SHORT_COLS = [
    "RR_30d_L30",
    "log1p_Tresp_median_30d_L30",
    # 你想保留的审计字段也放这里
]

STRUCT_COLS = [
    "organizational_silos","lone_wolves","gc_commit","sw_issue",
    "rich_club_commit","rich_club_issue",
    "gini_degree_commit","gini_pr_commit","gini_sh_commit","gini_bet_commit",
    "gini_degree_issue","gini_pr_issue","gini_sh_issue","gini_bet_issue"
]

@dataclass
class HealthPanelDiagnostics:
    df: pd.DataFrame
    repo_col: str = "repo_id"
    end_col: str = "end"

    # 结构指标（long health候选）
    struct_cols: Optional[List[str]] = None

    # 你现有的增量（flow）列：会做 cumsum 得到 *_cum
    flow_cols: Optional[List[str]] = None

    # 去重参数
    corr_threshold: float = 0.90
    preference_order: Optional[List[str]] = None

    def __post_init__(self):
        if self.struct_cols is None:
            self.struct_cols = [
                "organizational_silos","lone_wolves","gc_commit","sw_issue",
                "rich_club_commit","rich_club_issue",
                "gini_degree_commit","gini_pr_commit","gini_sh_commit","gini_bet_commit",
                "gini_degree_issue","gini_pr_issue","gini_sh_issue","gini_bet_issue"
            ]
        if self.flow_cols is None:
            # 这里假设你这些 *_count / Loc 都是“窗口增量”
            self.flow_cols = [
                "stars_count","forks_count","Loc",
                "commits_count","pull_requests_count","merged_pull_requests_count",
                "closed_pull_requests_count","issues_count","closed_issues_count",
                "issues_comment_count","reviews_count","review_comments_count"
            ]
        if self.preference_order is None:
            # 解释优先：越靠前越优先保留
            self.preference_order = [
                "organizational_silos","lone_wolves","sw_issue","gc_commit",
                "rich_club_issue","rich_club_commit",
                "gini_sh_issue","gini_bet_issue","gini_pr_issue","gini_degree_issue",
                "gini_sh_commit","gini_bet_commit","gini_pr_commit","gini_degree_commit"
            ]
        self._pref_rank = {c: i for i, c in enumerate(self.preference_order)}

    # ------------------ basic cleaning ------------------
    def clean(self) -> pd.DataFrame:
        df = self.df.copy()

        # drop unnamed/empty columns
        df = df.loc[:, ~df.columns.astype(str).str.match(r"^Unnamed")]
        df = df.loc[:, df.columns.astype(str).str.strip() != ""]
        df.columns = [str(c).strip() for c in df.columns]

        # parse time
        df[self.end_col] = pd.to_datetime(df[self.end_col], errors="coerce")

        # numeric conversion
        for c in self.struct_cols:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")

        for c in self.flow_cols:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

        self.df = df.sort_values([self.repo_col, self.end_col])
        return self.df

    # ------------------ cumulative "stock proxy" ------------------
    def add_cumulative_stocks(self,
                              cols: Optional[List[str]] = None,
                              suffix: str = "_cum") -> pd.DataFrame:
        """
        将增量列按 repo_id 在观测期内累加，得到累计量 proxy（baseline-normalized stock）。
        默认对 self.flow_cols 全部做。
        """
        if cols is None:
            cols = [c for c in self.flow_cols if c in self.df.columns]

        df = self.df.copy().sort_values([self.repo_col, self.end_col])
        for c in cols:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
            df[c + suffix] = df.groupby(self.repo_col)[c].cumsum()

        self.df = df
        return self.df

    # ------------------ structure redundancy reduction ------------------
    @staticmethod
    def _median_impute(X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for c in X.columns:
            X[c] = X[c].fillna(X[c].median(skipna=True))
        return X

    def _pick_keep(self, a: str, b: str, missing_rate: Dict[str, float]) -> str:
        ma, mb = missing_rate[a], missing_rate[b]
        if ma < mb:
            return a
        if mb < ma:
            return b
        ra = self._pref_rank.get(a, 10**9)
        rb = self._pref_rank.get(b, 10**9)
        return a if ra < rb else b

    def reduce_structure(self) -> Tuple[List[str], pd.DataFrame, pd.DataFrame]:
        """
        结构组内 Spearman 去重（仅 long health 的候选）。
        返回：selected_cols, dropped_df, corr_mat
        """
        cols = [c for c in self.struct_cols if c in self.df.columns]
        if len(cols) < 2:
            raise ValueError("Not enough structure columns found in df.")

        X = self.df[cols].copy()
        missing_rate = X.isna().mean().to_dict()
        Ximp = self._median_impute(X)

        corr = Ximp.corr(method="spearman")

        remaining = set(cols)
        dropped = []

        pairs = []
        for i, a in enumerate(cols):
            for b in cols[i+1:]:
                rho = float(corr.loc[a, b])
                pairs.append((a, b, abs(rho), rho))
        pairs.sort(key=lambda t: t[2], reverse=True)

        for a, b, abs_r, rho in pairs:
            if abs_r < self.corr_threshold:
                break
            if a not in remaining or b not in remaining:
                continue
            keep = self._pick_keep(a, b, missing_rate)
            drop = b if keep == a else a
            remaining.remove(drop)
            dropped.append({"drop": drop, "keep": keep, "spearman_rho": rho})

        selected = [c for c in cols if c in remaining]
        return selected, pd.DataFrame(dropped), corr

    # ------------------ PCA diagnosis (structure) ------------------
    def pca_structure(self, cols: List[str], n_components: int = 6) -> Tuple[np.ndarray, pd.DataFrame]:
        """
        对结构指标做 PCA（用于“多维性”诊断）。
        返回：explained_variance_ratio, loadings
        """
        X = self._median_impute(self.df[cols].copy())
        Xs = StandardScaler().fit_transform(X.to_numpy(dtype=float))

        pca = PCA(n_components=min(n_components, len(cols)))
        pca.fit(Xs)

        explained = pca.explained_variance_ratio_
        loadings = pd.DataFrame(
            pca.components_.T,
            index=cols,
            columns=[f"PC{i+1}" for i in range(pca.n_components_)]
        )
        return explained, loadings

    # ------------------ build a long-health proxy (PC1 score) ------------------
    def longhealth_proxy_pc1(self, cols: List[str], name: str = "Health_long_proxy") -> Tuple[pd.Series, float]:
        """
        用结构指标的第一主成分得分作为 long health 的代理，用于规模主导检验。
        返回：score_series, pc1_explained_variance
        """
        X = self._median_impute(self.df[cols].copy())
        Xs = StandardScaler().fit_transform(X.to_numpy(dtype=float))

        pca = PCA(n_components=1)
        score = pca.fit_transform(Xs)[:, 0]
        var = float(pca.explained_variance_ratio_[0])

        self.df[name] = score
        return self.df[name], var

    # ------------------ scale dominance check using cumulative stocks ------------------
    @staticmethod
    def _spearman_with_p(x, y):
        m = pd.Series(x).notna() & pd.Series(y).notna()
        if m.sum() < 10:
            return np.nan, np.nan, int(m.sum())
        r, p = spearmanr(pd.Series(x)[m], pd.Series(y)[m])
        return float(r), float(p), int(m.sum())

    def scale_dominance_check_stockproxy(self,
                                         health_col: str,
                                         stock_cols: List[str],
                                         log1p: bool = True,
                                         within_repo: bool = True) -> pd.DataFrame:
        """
        用“累计量 proxy（*_cum）”做规模主导检验：
        - overall spearman(health, log1p(stock))
        - optionally within-repo demeaned spearman (reduces between-repo confounding)
        """
        df = self.df.copy()

        rows = []
        for sc in stock_cols:
            if sc not in df.columns:
                raise KeyError(f"{sc} not found. Did you call add_cumulative_stocks()?")

            x = df[health_col]
            y = df[sc]
            if log1p:
                y = np.log1p(pd.to_numeric(y, errors="coerce"))

            r, p, n = self._spearman_with_p(x, y)
            rows.append({"mode": "overall", "health": health_col, "scale": sc, "spearman_r": r, "p_value": p, "n": n})

            if within_repo:
                # within-repo demean
                tmp = pd.DataFrame({self.repo_col: df[self.repo_col], "x": x, "y": y})
                tmp["x_w"] = tmp["x"] - tmp.groupby(self.repo_col)["x"].transform("mean")
                tmp["y_w"] = tmp["y"] - tmp.groupby(self.repo_col)["y"].transform("mean")
                r2, p2, n2 = self._spearman_with_p(tmp["x_w"], tmp["y_w"])
                rows.append({"mode": "within_repo", "health": health_col, "scale": sc, "spearman_r": r2, "p_value": p2, "n": n2})

        return pd.DataFrame(rows)

    def prune_structure_to_8(self, cols):
        """
        cols: Spearman 去重后的结构列列表
        return: 8个主规格结构列（机制覆盖裁剪）
        """
        cols = set(cols)
        print("机制裁剪")
        # 机制覆盖：固定保留
        must_have = [
            "organizational_silos",
            "lone_wolves",
            "gc_commit",
            "sw_issue",
            "rich_club_issue",
            "gini_sh_issue",
            "gini_bet_issue",
            "gini_sh_commit",
        ]

        # 如果某些必备列不存在（你的数据没算出来或去重误删），提供回退候选
        fallback = {
            "rich_club_issue": ["rich_club_commit"],
            "gini_sh_issue": ["gini_degree_issue", "gini_pr_issue"],
            "gini_bet_issue": ["gini_degree_issue", "gini_pr_issue"],
            "gini_sh_commit": ["gini_bet_commit"],
        }

        picked = []
        for m in must_have:
            if m in cols:
                picked.append(m)
            else:
                # 用回退列表里第一个存在的
                rep = None
                for alt in fallback.get(m, []):
                    if alt in cols:
                        rep = alt
                        break
                if rep is None:
                    raise ValueError(f"主规格8项裁剪失败：缺少 {m} 且无可用替代。当前cols={sorted(cols)}")
                picked.append(rep)

        # 去重（避免回退时重复）
        picked = list(dict.fromkeys(picked))

        # 如果因为回退导致 picked != 8，做最终调整：
        # - 多于8：按偏好顺序删（这里尽量不发生）
        # - 少于8：从剩余cols中补（按偏好顺序补）
        if len(picked) > 8:
            # 删除多余：优先删 gini 家族里解释更弱的（degree/pr）
            drop_order = ["gini_degree_issue", "gini_pr_issue", "gini_degree_commit", "gini_bet_commit",
                          "rich_club_commit"]
            for d in drop_order:
                if len(picked) <= 8:
                    break
                if d in picked and d not in ["organizational_silos", "lone_wolves", "gc_commit", "sw_issue"]:
                    picked.remove(d)

        if len(picked) < 8:
            # 从剩余cols补齐（按 preference_order）
            for c in self.preference_order:
                if len(picked) >= 8:
                    break
                if c in cols and c not in picked:
                    picked.append(c)

        if len(picked) != 8:
            raise ValueError(f"裁剪后仍不是8个：{len(picked)} -> {picked}")

        return picked

    # ------------------ convenience: one-stop pipeline ------------------
    def run_structure_pipeline(self,
                               cum_for: Optional[List[str]] = None,
                               corr_threshold: Optional[float] = None,
                               pca_components: int = 6) -> dict:
        """
        一键跑：clean -> cumulative stocks -> structure reduce -> pca -> longhealth proxy -> scale check
        返回 dict，包含关键输出。
        """
        if corr_threshold is not None:
            self.corr_threshold = corr_threshold

        self.clean()
        self.add_cumulative_stocks(cols=cum_for)

        selected, dropped_df, corr_mat = self.reduce_structure()
        selected8 = self.prune_structure_to_8(selected)
        explained, loadings = self.pca_structure(selected8, n_components=pca_components)
        proxy, pc1_var = self.longhealth_proxy_pc1(selected8)

        # 默认用 stars_cum 和 Loc_cum 做“存量 proxy”
        stock_cols = []
        if "stars_count_cum" in self.df.columns:
            stock_cols.append("stars_count_cum")
        if "Loc_cum" in self.df.columns:
            stock_cols.append("Loc_cum")

        scale_df = None
        if stock_cols:
            scale_df = self.scale_dominance_check_stockproxy(
                health_col="Health_long_proxy",
                stock_cols=stock_cols,
                log1p=True,
                within_repo=True
            )

        return {
            "selected_struct_cols": selected8,
            "dropped_pairs": dropped_df,
            "corr_matrix": corr_mat,
            "pca_explained": explained,
            "pca_loadings": loadings,
            "pc1_explained": pc1_var,
            "scale_check_stockproxy": scale_df,
            "df_out": self.df
        }

FLOW_COUNT_COLS = [
    "commits_count","stars_count","forks_count","developers","newcomer_rate",
    "pull_requests_count","merged_pull_requests_count","closed_pull_requests_count",
    "issues_count","closed_issues_count","issues_comment_count",
    "reviews_count","review_comments_count","Loc"
]

def build_grid(dfs, repo_col="repo_id", end_col="end"):
    keys = pd.concat([d[[repo_col, end_col]] for d in dfs], ignore_index=True).drop_duplicates()
    keys[end_col] = pd.to_datetime(keys[end_col], errors="coerce")
    return keys.dropna().sort_values([repo_col, end_col]).reset_index(drop=True)
KEYS = ["repo_id", "end"]

FLOW_COLS = [
    "start",  # 如果你要保留就只从 flow 来
    "commits_count","stars_count","forks_count","developers","newcomer_rate",
    "pull_requests_count","merged_pull_requests_count","closed_pull_requests_count",
    "issues_count","closed_issues_count","issues_comment_count",
    "reviews_count","review_comments_count","Loc",
]

def _select(df, cols):
    cols = [c for c in cols if c in df.columns]
    return df[cols].copy()

def merge_panel_strict(flow_df, short_df, long_df, repo_col="repo_id", end_col="end"):
    # 不要 inplace 改输入
    short = short_df.rename(columns={"window_end": end_col}).copy()
    flow  = flow_df.copy()
    long  = long_df.copy()

    # 统一 end 类型
    for d in (flow, short, long):
        d[end_col] = pd.to_datetime(d[end_col], errors="coerce")

    # 白名单裁剪：彻底消灭“同名不同义”
    flow  = _select(flow,  [repo_col, end_col] + FLOW_COLS)
    short = _select(short, [repo_col, end_col] + SHORT_COLS)
    long  = _select(long,  [repo_col, end_col] + STRUCT_COLS)

    # grid
    grid = pd.concat([flow[[repo_col,end_col]], short[[repo_col,end_col]], long[[repo_col,end_col]]],
                     ignore_index=True).drop_duplicates().sort_values([repo_col,end_col])

    panel = (grid
             .merge(flow,  on=[repo_col,end_col], how="left", validate="one_to_one")
             .merge(short, on=[repo_col,end_col], how="left", validate="one_to_one")
             .merge(long,  on=[repo_col,end_col], how="left", validate="one_to_one"))

    # 强校验：不允许冲突列
    conflict = [c for c in panel.columns if c.endswith("_x") or c.endswith("_y")]
    assert not conflict, f"merge 冲突列出现：{conflict}"

    assert panel.duplicated([repo_col,end_col]).sum() == 0, "主键不唯一"

    return panel
# def merge_panel(flow_df, short_df, long_df, repo_col="repo_id", end_col="end"):
#     short_df.rename(columns={"window_end": end_col}, inplace=True)
#     # 确保 end 是 datetime（一致就不会出错）
#     d = None
#     try:
#         for d in (flow_df, short_df, long_df):
#             d[end_col] = pd.to_datetime(d[end_col], errors="coerce")
#     except Exception as e:
#         print(repo_col, d.columns)
#     grid = build_grid([flow_df, short_df, long_df], repo_col, end_col)
#
#     panel = (grid
#              .merge(flow_df,  on=[repo_col, end_col], how="left")
#              .merge(short_df, on=[repo_col, end_col], how="left")
#              .merge(long_df,  on=[repo_col, end_col], how="left")
#             )
#
#     # 计数/增量列缺失 -> 0（这些是flow）
#     for c in FLOW_COUNT_COLS:
#         if c in panel.columns:
#             panel[c] = pd.to_numeric(panel[c], errors="coerce").fillna(0)
#
#     # rr/tresp 保持 NA（不要填 0）
#     for c in ("RR_30d_L30","log1p_Tresp_median_30d_L30"):
#         if c in panel.columns:
#             panel[c] = pd.to_numeric(panel[c], errors="coerce")
#
#     return panel
if __name__ == '__main__':
    struct_cols = [
        "start", "end",
        "organizational_silos", "lone_wolves", "gc_commit", "sw_issue",
        "rich_club_commit", "rich_club_issue",
        "gini_degree_commit", "gini_pr_commit", "gini_sh_commit", "gini_bet_commit",
        "gini_degree_issue", "gini_pr_issue", "gini_sh_issue", "gini_bet_issue"
    ]

    flow_cols = [
        "start", "end",
        "stars_count", "forks_count", "Loc",
        "commits_count", "pull_requests_count", "merged_pull_requests_count",
        "closed_pull_requests_count", "issues_count", "closed_issues_count",
        "issues_comment_count", "reviews_count", "review_comments_count"
    ]
    # df 是你的全量面板（多 repo，多窗口）
    repo_info = pd.read_csv("../resource/repo_by_stars_final.csv")
    flows = []
    shors = []
    longs = []
    fullname = ""
    try:
        for index, row in repo_info.iterrows():
            fullname = row['fullname']
            # if fullname not in sd: continue
            if fullname in {"stanfordnlp/CoreNLP"}: continue
            repo_owner, repo_name = fullname.split("/")
            flow_file = f"./datafinal/{repo_owner}_{repo_name}_{30}.csv"
            long_file = f"./datafinal/{repo_owner}_{repo_name}_{180}.csv"
            short_file = f"./main_panel/{repo_owner}_{repo_name}_main_spec_response_panel.csv"
            flow_df = pd.read_csv(flow_file, usecols=flow_cols)
            short_df = pd.read_csv(short_file)
            long_df = pd.read_csv(long_file, usecols=struct_cols)
            flow_df['repo_id'] = fullname
            short_df['repo_id'] = fullname
            long_df['repo_id'] = fullname
            flows.append(flow_df)
            shors.append(short_df)
            longs.append(long_df)
    except Exception as e:
        print(f"{fullname}+{e}")

    flow_df = pd.concat([flow for flow in flows])
    short_df = pd.concat(short for short in shors)
    long_df = pd.concat(long for long in longs)

    panel = merge_panel_strict(flow_df, short_df, long_df)
    # panel.to_csv("panel_merged.csv", index=False)
    tool = HealthPanelDiagnostics(panel, repo_col="repo_id", end_col="end")

    # 一键跑：清洗 + 累计stock proxy + 结构去重 + PCA + PC1 longhealth proxy + 存量规模检验
    res = tool.run_structure_pipeline(cum_for=["stars_count", "Loc"], corr_threshold=0.80, pca_components=6)

    print("去重后结构列：", res["selected_struct_cols"])
    print(res["dropped_pairs"].head(20))
    corr_mat = res["corr_matrix"]
    print("corr:", corr_mat
          # .loc["gini_degree_issue","gini_pr_issue"]
          )
    print("loading:", res["pca_loadings"])
    print("PCA explained:", res["pca_explained"])
    print("PC1 explained:", res["pc1_explained"])

    # 存量规模主导检验结果（overall + within_repo）
    print(res["scale_check_stockproxy"].to_string(index=False))