import os
import traceback

import numpy as np
import pandas as pd
from typing import Optional, Tuple, Dict

from NetworkGenerator import NetworkGenerator
# 定义贡献类型的权重
CONTRIBUTION_WEIGHTS = {
    "commit": 3,  # 提交对项目的直接影响
    "pull_request": 5,  # 拉取请求对主分支影响最大
    "merge": 5,  # 合并对项目的最终影响
    "review": 3,  # 代码审查对项目的质量影响
    "issue": 2,  # 问题报告影响项目健康
    "issue_comment": 1,  # 问题评论影响较小
    "review_comment": 2,  # 审查评论有助于代码质量
}
# -----------------------------
# Config: event types
# -----------------------------
VALID_EVENT_TYPES = {
    "commit", "issue", "pull_request", "merge", "review", "review_comment", "issue_comment"
}
GOVERNANCE_EVENT_TYPES = {
    "issue", "pull_request", "merge", "review", "review_comment", "issue_comment"
}
PRIVILEGE_EVENT_TYPES = {"merge", "review"}


# -----------------------------
# Helpers
# -----------------------------
def _to_dt(s: pd.Series) -> pd.Series:
    # 增加 cache 机制或直接转换，提升速度
    return pd.to_datetime(s, utc=True, errors="coerce")


def _ensure_cols(df: pd.DataFrame, cols, name: str):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name} missing columns: {missing}")
def assign_window_end(events: pd.DataFrame, panel: pd.DataFrame,
                      repo_col="repo", end_col="end", time_col="event_time") -> pd.DataFrame:
    """
    Assign each event to the smallest window_end >= event_time within the same repo.
    Events after last end -> dropped (no window).
    """
    _ensure_cols(events, [repo_col, time_col], "events")
    _ensure_cols(panel, [repo_col, end_col], "panel")

    ev = events.copy()
    ev[time_col] = _to_dt(ev[time_col])
    ev = ev.dropna(subset=[repo_col, time_col])

    panel2 = panel[[repo_col, end_col]].copy()
    panel2[end_col] = _to_dt(panel2[end_col])
    panel2 = panel2.dropna(subset=[repo_col, end_col]).sort_values([repo_col, end_col])

    # prebuild ends per repo
    ends_map: Dict[str, np.ndarray] = {
        r: g[end_col].to_numpy(dtype="datetime64[ns]") for r, g in panel2.groupby(repo_col)
    }

    win_end = np.empty(len(ev), dtype="datetime64[ns]")
    win_end[:] = np.datetime64("NaT")

    # do per repo to avoid cross-repo errors
    for r, idx in ev.groupby(repo_col).groups.items():
        if r not in ends_map:
            continue
        ends = ends_map[r]
        t = ev.loc[idx, time_col].to_numpy(dtype="datetime64[ns]")
        pos = np.searchsorted(ends, t, side="left")
        ok = pos < len(ends)
        if ok.any():
            win_end[idx[ok]] = ends[pos[ok]]

    ev[end_col] = pd.to_datetime(win_end, utc=True)
    ev = ev.dropna(subset=[end_col])
    return ev
def assign_project_size(devwin: pd.DataFrame) -> pd.DataFrame:
    """
    基于 repo 级长期累计活动定义项目规模。
    不使用 link_id，直接基于已去重事件行计数。
    要求 devwin 至少包含: repo, actor, event_type
    """
    d = devwin.copy()

    need_cols = ["repo", "actor", "event_type"]
    missing = [c for c in need_cols if c not in d.columns]
    if missing:
        raise ValueError(f"assign_project_size missing columns: {missing}")

    # 1) repo 级开发者规模
    repo_devs = (
        d.groupby("repo")["actor"]
        .nunique()
        .rename("num_devs_repo")
        .reset_index()
    )

    # 2) repo 级分类型事件规模
    repo_evt = (
        d.groupby(["repo", "event_type"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    # 保证缺失类型也有列
    for c in ["commit", "pull_request", "issue", "review", "merge",
              "review_comment", "issue_comment"]:
        if c not in repo_evt.columns:
            repo_evt[c] = 0

    repo_evt = repo_evt.rename(columns={
        "commit": "num_commits_repo",
        "pull_request": "num_prs_repo",
        "issue": "num_issues_repo",
        "review": "num_reviews_repo",
        "merge": "num_merges_repo",
        "review_comment": "num_review_comments_repo",
        "issue_comment": "num_issue_comments_repo",
    })

    # 3) repo 级治理事件规模
    repo_evt["num_governance_repo"] = (
        repo_evt["num_prs_repo"]
        + repo_evt["num_issues_repo"]
        + repo_evt["num_reviews_repo"]
        + repo_evt["num_merges_repo"]
        + repo_evt["num_review_comments_repo"]
        + repo_evt["num_issue_comments_repo"]
    )

    # 4) 合并到 repo 级规模表
    repo_size = repo_devs.merge(repo_evt, on="repo", how="outer").fillna(0)

    # 5) 主规格：按开发者数三分位分层
    # 更稳，不容易与治理因变量机械重合
    q1 = repo_size["num_devs_repo"].quantile(1/3)
    q2 = repo_size["num_devs_repo"].quantile(2/3)

    def size_label(x):
        if x <= q1:
            return "small"
        elif x <= q2:
            return "medium"
        return "large"

    repo_size["project_size"] = repo_size["num_devs_repo"].apply(size_label)

    # 6) 回并到 devwin
    out = d.merge(repo_size, on="repo", how="left")
    return out


def _get_nested_login(series: pd.Series) -> pd.Series:
    if series.empty:
        return series
    # 向量化处理 dict 或 字符串
    return series.apply(lambda x: x.get("login") if isinstance(x, dict) else x)


def init_panel_df_from_existing(existing_panel: pd.DataFrame) -> pd.DataFrame:
    panel_df = existing_panel[["repo_id", "window_start", "window_end"]].copy()
    panel_df["window_start"] = _to_dt(panel_df["window_start"])
    panel_df["window_end"] = _to_dt(panel_df["window_end"])
    return panel_df.dropna(subset=["repo_id", "window_end"]).drop_duplicates(
        subset=["repo_id", "window_end"]).sort_values(["repo_id", "window_end"]).reset_index(drop=True)

def build_repo_size_table(events_df: pd.DataFrame) -> pd.DataFrame:
    d = events_df.copy()

    repo_devs = (
        d.groupby("repo")["actor"].nunique()
        .rename("num_devs_repo")
        .reset_index()
    )

    repo_evt = (
        d.groupby(["repo", "event_type"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    for c in ["commit", "pull_request", "issue", "review", "merge",
              "review_comment", "issue_comment"]:
        if c not in repo_evt.columns:
            repo_evt[c] = 0

    repo_evt = repo_evt.rename(columns={
        "commit": "num_commits_repo",
        "pull_request": "num_prs_repo",
        "issue": "num_issues_repo",
        "review": "num_reviews_repo",
        "merge": "num_merges_repo",
        "review_comment": "num_review_comments_repo",
        "issue_comment": "num_issue_comments_repo",
    })

    repo_size = repo_devs.merge(repo_evt, on="repo", how="outer").fillna(0)

    q1 = repo_size["num_devs_repo"].quantile(1/3)
    q2 = repo_size["num_devs_repo"].quantile(2/3)

    def size_label(x):
        if x <= q1:
            return "small"
        elif x <= q2:
            return "medium"
        return "large"

    repo_size["project_size"] = repo_size["num_devs_repo"].apply(size_label)
    return repo_size


# -----------------------------
# Core class
# -----------------------------
class OperationalizerSplitStore:
    privilege_event_types: Tuple[str, ...] = ("merge", "review")

    def __init__(
            self,
            step_days: int = 30,
            core_days: int = 180,
            exit_days: int = 180,
            death_days: int = 180,
            k_min: int = 5,
            shock_z: float = 2.0,
            top_frac_work: float = 0.2,
            save_devwin: bool = False,
            out_dir: str = ".",
    ):
        self.step_days = step_days
        self.core_days = core_days
        self.exit_days = exit_days
        self.death_days = death_days
        self.k_min = k_min
        self.shock_z = shock_z
        self.top_frac_work = top_frac_work
        self.save_devwin = save_devwin
        self.out_dir = out_dir

    def _k_windows(self, days: int) -> int:
        return int(days // self.step_days)

    def compute_panel_base(self, panel_df: pd.DataFrame, events_df: pd.DataFrame) -> pd.DataFrame:
        panel = panel_df.copy()
        panel["start"] = _to_dt(panel.get("start", pd.NaT))
        panel["end"] = _to_dt(panel["end"])
        panel = panel.dropna(subset=["repo", "end"]).sort_values(["repo", "end"]).reset_index(drop=True)

        ev = events_df[events_df["event_type"].isin(VALID_EVENT_TYPES)].copy()
        ev = assign_window_end(ev, panel, repo_col="repo", end_col="end", time_col="event_time")

        # ---------- 30d 基础计数 ----------
        events_30d = (
            ev.groupby(["repo", "end"]).size().reset_index(name="events_30d")
        )

        commit_30d = (
            ev[ev["event_type"] == "commit"]
            .groupby(["repo", "end"]).size()
            .reset_index(name="commit_30d")
        )

        gov_30d = (
            ev[ev["event_type"].isin(GOVERNANCE_EVENT_TYPES)]
            .groupby(["repo", "end"]).size()
            .reset_index(name="gov_30d")
        )

        active_devs_30d = (
            ev.groupby(["repo", "end"])["actor"]
            .nunique()
            .reset_index(name="active_devs_30d")
        )

        privileged_devs_30d = (
            ev[ev["is_privileged"] == 1]
            .groupby(["repo", "end"])["actor"]
            .nunique()
            .reset_index(name="privileged_devs_30d")
        )

        if "contribution_weight" in ev.columns:
            weighted_activity_30d = (
                ev.groupby(["repo", "end"])["contribution_weight"]
                .sum()
                .reset_index(name="weighted_activity_30d")
            )
        else:
            weighted_activity_30d = (
                ev.groupby(["repo", "end"]).size()
                .reset_index(name="weighted_activity_30d")
            )

        out = panel.copy()
        for df_ in [
            events_30d, commit_30d, gov_30d,
            active_devs_30d, privileged_devs_30d, weighted_activity_30d
        ]:
            out = out.merge(df_, on=["repo", "end"], how="left")

        fill_zero_cols = [
            "events_30d", "commit_30d", "gov_30d",
            "active_devs_30d", "privileged_devs_30d",
            "weighted_activity_30d"
        ]
        for c in fill_zero_cols:
            out[c] = out[c].fillna(0)

        int_cols = [
            "events_30d", "commit_30d", "gov_30d",
            "active_devs_30d", "privileged_devs_30d"
        ]
        for c in int_cols:
            out[c] = out[c].astype(int)

        out["activity_30d"] = out["commit_30d"] + out["gov_30d"]

        # ---------- 项目年龄 / 时间索引 ----------
        repo_start = (
            out.groupby("repo")["start"].min().reset_index(name="repo_start")
        )
        out = out.merge(repo_start, on="repo", how="left")
        out["project_age_days"] = (out["end"] - out["repo_start"]).dt.days
        out["t_index"] = out.groupby("repo").cumcount() + 1

        # ---------- 累计贡献者 / 新贡献者 ----------
        first_seen = (
            ev.groupby(["repo", "actor"])["end"]
            .min()
            .reset_index(name="first_end")
        )
        new_contrib = (
            first_seen.groupby(["repo", "first_end"]).size()
            .reset_index(name="new_contributors_30d")
            .rename(columns={"first_end": "end"})
        )

        out = out.merge(new_contrib, on=["repo", "end"], how="left")
        out["new_contributors_30d"] = out["new_contributors_30d"].fillna(0).astype(int)
        out["contributors_cum"] = (
            out.groupby("repo")["new_contributors_30d"].cumsum().astype(int)
        )

        # ---------- 90d / 180d 滚动活跃 ----------
        out = out.sort_values(["repo", "end"]).reset_index(drop=True)

        k90 = max(1, self._k_windows(90))
        k180 = max(1, self._k_windows(180))
        k_death = self._k_windows(self.death_days)

        roll_specs = [
            ("events_30d", "events_90d", k90),
            ("events_30d", "events_180d", k180),
            ("activity_30d", "activity_90d", k90),
            ("activity_30d", "activity_180d", k180),
            ("weighted_activity_30d", "weighted_activity_90d", k90),
            ("weighted_activity_30d", "weighted_activity_180d", k180),
            ("commit_30d", "commit_90d", k90),
            ("commit_30d", "commit_180d", k180),
            ("gov_30d", "gov_90d", k90),
            ("gov_30d", "gov_180d", k180),
        ]

        for src, dst, k in roll_specs:
            out[dst] = (
                out.groupby("repo")[src]
                .rolling(window=k, min_periods=1)
                .sum()
                .reset_index(level=0, drop=True)
            )

        # ---------- 90d / 180d 唯一活跃开发者数 ----------
        dev_act = (
            ev.groupby(["repo", "actor", "end"]).size()
            .reset_index(name="active_events_30d")
        )

        actors_per_repo = dev_act[["repo", "actor"]].drop_duplicates()
        dev_panel = panel[["repo", "end"]].merge(actors_per_repo, on="repo", how="left")
        dev_panel = dev_panel.merge(dev_act, on=["repo", "actor", "end"], how="left")
        dev_panel["active_flag_30d"] = dev_panel["active_events_30d"].fillna(0).gt(0).astype(int)
        dev_panel = dev_panel.sort_values(["repo", "actor", "end"]).reset_index(drop=True)

        roll90 = (
            dev_panel.groupby(["repo", "actor"])["active_flag_30d"]
            .rolling(window=k90, min_periods=1)
            .sum()
            .reset_index(level=[0, 1], drop=True)
        )
        roll180 = (
            dev_panel.groupby(["repo", "actor"])["active_flag_30d"]
            .rolling(window=k180, min_periods=1)
            .sum()
            .reset_index(level=[0, 1], drop=True)
        )

        dev_panel["active_in_90d"] = (roll90 > 0).astype(int)
        dev_panel["active_in_180d"] = (roll180 > 0).astype(int)

        active_devs_90d = (
            dev_panel.groupby(["repo", "end"])["active_in_90d"]
            .sum()
            .reset_index(name="active_devs_90d")
        )
        active_devs_180d = (
            dev_panel.groupby(["repo", "end"])["active_in_180d"]
            .sum()
            .reset_index(name="active_devs_180d")
        )

        out = out.merge(active_devs_90d, on=["repo", "end"], how="left")
        out = out.merge(active_devs_180d, on=["repo", "end"], how="left")
        out["active_devs_90d"] = out["active_devs_90d"].fillna(0).astype(int)
        out["active_devs_180d"] = out["active_devs_180d"].fillna(0).astype(int)

        # ---------- lag / delta ----------
        lag_cols = [
            "events_30d", "activity_30d", "weighted_activity_30d",
            "commit_30d", "gov_30d", "active_devs_30d",
            "events_180d", "activity_180d", "active_devs_180d"
        ]
        for c in lag_cols:
            out[f"{c}_lag1"] = out.groupby("repo")[c].shift(1)

        out["activity_delta_30d"] = out["activity_30d"] - out["activity_30d_lag1"].fillna(0)
        out["active_devs_delta_30d"] = out["active_devs_30d"] - out["active_devs_30d_lag1"].fillna(0)

        # ---------- repo 静态规模 ----------
        repo_size = build_repo_size_table(events_df)
        out = out.merge(repo_size, on="repo", how="left")

        # ---------- death ----------
        commit_roll = (
            out.groupby("repo")["commit_30d"]
            .rolling(window=k_death, min_periods=k_death)
            .sum()
            .reset_index(level=0, drop=True)
        )
        gov_roll = (
            out.groupby("repo")["gov_30d"]
            .rolling(window=k_death, min_periods=k_death)
            .sum()
            .reset_index(level=0, drop=True)
        )

        out["death_180d"] = ((commit_roll.fillna(1) == 0) & (gov_roll.fillna(1) == 0)).astype(int)

        death_time = (
            out[out["death_180d"] == 1]
            .groupby("repo")["end"]
            .min()
            .reset_index(name="death_time_end")
        )
        out = out.merge(death_time, on="repo", how="left")

        return out[[
            "repo", "start", "end",
            "commit_30d", "gov_30d", "activity_30d",
            "events_30d", "weighted_activity_30d",
            "active_devs_30d", "privileged_devs_30d",
            "events_90d", "events_180d",
            "activity_90d", "activity_180d",
            "weighted_activity_90d", "weighted_activity_180d",
            "commit_90d", "commit_180d",
            "gov_90d", "gov_180d",
            "active_devs_90d", "active_devs_180d",
            "new_contributors_30d", "contributors_cum",
            "project_age_days", "t_index",
            "events_30d_lag1", "activity_30d_lag1", "weighted_activity_30d_lag1",
            "commit_30d_lag1", "gov_30d_lag1", "active_devs_30d_lag1",
            "events_180d_lag1", "activity_180d_lag1", "active_devs_180d_lag1",
            "activity_delta_30d", "active_devs_delta_30d",
            "num_devs_repo", "num_commits_repo", "num_prs_repo",
            "num_issues_repo", "num_reviews_repo", "num_merges_repo",
            "num_review_comments_repo", "num_issue_comments_repo",
            "project_size",
            "death_180d", "death_time_end"
        ]]


    def _compute_devwin_common(self, panel_base: pd.DataFrame, events_df: pd.DataFrame) -> pd.DataFrame:
        panel = panel_base[["repo", "end"]].dropna().sort_values(["repo", "end"]).reset_index(drop=True)

        ev = events_df[events_df["event_type"].isin(VALID_EVENT_TYPES)].copy()
        ev = assign_window_end(ev, panel, repo_col="repo", end_col="end", time_col="event_time")

        dev_act = ev.groupby(["repo", "actor", "end"]).size().reset_index(name="active_events_30d")

        # 关键优化：使用笛卡尔积替代 Python 循环 reindex，速度提升极大
        actors_per_repo = dev_act[["repo", "actor"]].drop_duplicates()
        devwin = panel.merge(actors_per_repo, on="repo", how="left")
        devwin = devwin.merge(dev_act, on=["repo", "actor", "end"], how="left")

        devwin["active_events_30d"] = devwin["active_events_30d"].fillna(0).astype(int)
        devwin = devwin.sort_values(["repo", "actor", "end"]).reset_index(drop=True)

        # 关键优化：连续 k 次不活跃 = 滚动求和为 0
        k_exit = self._k_windows(self.exit_days)
        is_active = (devwin["active_events_30d"] > 0).astype(int)

        # 按照 (repo, actor) 分组滚动求和
        roll_sum = is_active.groupby([devwin["repo"], devwin["actor"]]).rolling(window=k_exit,
                                                                                min_periods=k_exit).sum().reset_index(
            level=[0, 1], drop=True)
        # 只有在填满 k 个窗口且求和为 0 的情况下才是 exit
        devwin["exit_180d"] = (roll_sum == 0).astype(int)

        return devwin, ev

    # ---------- B1) core_priv ----------
    def compute_panel_core_priv(self, panel_base: pd.DataFrame, events_df: pd.DataFrame) -> Tuple[
        pd.DataFrame, Optional[pd.DataFrame]]:
        devwin, ev = self._compute_devwin_common(panel_base, events_df)

        priv_ev = ev[ev["event_type"].isin(PRIVILEGE_EVENT_TYPES)]
        dev_priv = priv_ev.groupby(["repo", "actor", "end"]).size().reset_index(name="priv_events_30d")

        devwin = devwin.merge(dev_priv, on=["repo", "actor", "end"], how="left")
        devwin["priv_events_30d"] = devwin["priv_events_30d"].fillna(0).astype(int)

        k_core = self._k_windows(self.core_days)
        devwin["priv_events_180d"] = (devwin.groupby(["repo", "actor"])["priv_events_30d"]
                                      .rolling(window=k_core, min_periods=1).sum()
                                      .reset_index(level=[0, 1], drop=True).astype(int))
        devwin["is_core_priv_180d"] = (devwin["priv_events_180d"] > 0).astype(int)
        devwin["is_core_priv_180d_lag1"] = devwin.groupby(["repo", "actor"])["is_core_priv_180d"].shift(1).fillna(
            0).astype(int)

        panel = panel_base.copy()

        core_size = devwin[devwin["is_core_priv_180d"] == 1].groupby(["repo", "end"])["actor"].nunique().reset_index(
            name="core_size_priv_180d")
        out = panel.merge(core_size, on=["repo", "end"], how="left")
        out["core_size_priv_180d"] = out["core_size_priv_180d"].fillna(0).astype(int)
        out["core_size_priv_180d_lag1"] = out.groupby("repo")["core_size_priv_180d"].shift(1).fillna(0).astype(int)

        core_exit_cnt = devwin[(devwin["exit_180d"] == 1) & (devwin["is_core_priv_180d_lag1"] == 1)].groupby(
            ["repo", "end"]).size().reset_index(name="core_exit_count_priv_180d")
        out = out.merge(core_exit_cnt, on=["repo", "end"], how="left")
        out["core_exit_count_priv_180d"] = out["core_exit_count_priv_180d"].fillna(0).astype(int)

        denom = out["core_size_priv_180d_lag1"].clip(lower=1)
        out["core_exit_rate_priv_180d"] = out["core_exit_count_priv_180d"] / denom
        out["shock_eligible_priv"] = (out["core_size_priv_180d_lag1"] >= self.k_min).astype(int)

        eligible = out["shock_eligible_priv"] == 1
        out["mu_core_exit_rate_priv"] = out["core_exit_rate_priv_180d"].where(eligible).groupby(out["repo"]).transform(
            "mean")
        out["sigma_core_exit_rate_priv"] = out["core_exit_rate_priv_180d"].where(eligible).groupby(
            out["repo"]).transform("std")

        sigma = out["sigma_core_exit_rate_priv"]
        out["z_core_exit_rate_priv"] = np.where(
            (~np.isfinite(sigma)) | (sigma == 0),
            0.0,
            (out["core_exit_rate_priv_180d"] - out["mu_core_exit_rate_priv"]) / sigma
        )

        out["turnover_shock_priv"] = (
                    (out["shock_eligible_priv"] == 1) & (out["z_core_exit_rate_priv"] >= self.shock_z)).astype(int)
        t0 = out[out["turnover_shock_priv"] == 1].groupby("repo")["end"].min().reset_index(name="T0_end_priv")
        out = out.merge(t0, on="repo", how="left")

        return out, (devwin if self.save_devwin else None)

    def compute_panel_core_work(self, panel_base, events_df):
        devwin, _ = self._compute_devwin_common(panel_base, events_df)

        k_core = self._k_windows(self.core_days)
        devwin["work_events_180d"] = (
            devwin.groupby(["repo", "actor"])["active_events_30d"]
            .rolling(window=k_core, min_periods=1).sum()
            .reset_index(level=[0, 1], drop=True).astype(int)
        )

        devwin["is_core_work_180d"] = 0
        active_mask = devwin["work_events_180d"] > 0

        if active_mask.any():
            tmp = devwin.loc[active_mask, ["repo", "end", "actor", "work_events_180d"]].copy()
            tmp["n_active"] = tmp.groupby(["repo", "end"])["actor"].transform("size")
            tmp["k"] = np.ceil(self.top_frac_work * tmp["n_active"]).clip(lower=1).astype(int)
            tmp = tmp.sort_values(
                ["repo", "end", "work_events_180d", "actor"],
                ascending=[True, True, False, True]
            )
            tmp["rank_in_group"] = tmp.groupby(["repo", "end"]).cumcount() + 1
            tmp["is_core_work_180d"] = (tmp["rank_in_group"] <= tmp["k"]).astype(int)
            devwin.loc[tmp.index, "is_core_work_180d"] = tmp["is_core_work_180d"].to_numpy()

        devwin["is_core_work_180d_lag1"] = (
            devwin.groupby(["repo", "actor"])["is_core_work_180d"]
            .shift(1).fillna(0).astype(int)
        )

        panel = panel_base.copy()

        core_size = (
            devwin[devwin["is_core_work_180d"] == 1]
            .groupby(["repo", "end"])["actor"].nunique()
            .reset_index(name="core_size_work_180d")
        )
        out = panel.merge(core_size, on=["repo", "end"], how="left")
        out["core_size_work_180d"] = out["core_size_work_180d"].fillna(0).astype(int)
        out["core_size_work_180d_lag1"] = (
            out.groupby("repo")["core_size_work_180d"].shift(1).fillna(0).astype(int)
        )

        core_exit_cnt = (
            devwin[(devwin["exit_180d"] == 1) & (devwin["is_core_work_180d_lag1"] == 1)]
            .groupby(["repo", "end"]).size()
            .reset_index(name="core_exit_count_work_180d")
        )
        out = out.merge(core_exit_cnt, on=["repo", "end"], how="left")
        out["core_exit_count_work_180d"] = out["core_exit_count_work_180d"].fillna(0).astype(int)

        denom = out["core_size_work_180d_lag1"].clip(lower=1)
        out["core_exit_rate_work_180d"] = out["core_exit_count_work_180d"] / denom
        out["shock_eligible_work"] = (out["core_size_work_180d_lag1"] >= self.k_min).astype(int)

        eligible = out["shock_eligible_work"] == 1
        out["mu_core_exit_rate_work"] = (
            out["core_exit_rate_work_180d"].where(eligible).groupby(out["repo"]).transform("mean")
        )
        out["sigma_core_exit_rate_work"] = (
            out["core_exit_rate_work_180d"].where(eligible).groupby(out["repo"]).transform("std")
        )

        sigma = out["sigma_core_exit_rate_work"]
        out["z_core_exit_rate_work"] = np.where(
            (~np.isfinite(sigma)) | (sigma == 0),
            0.0,
            (out["core_exit_rate_work_180d"] - out["mu_core_exit_rate_work"]) / sigma
        )

        out["turnover_shock_work"] = (
                (out["shock_eligible_work"] == 1) & (out["z_core_exit_rate_work"] >= self.shock_z)
        ).astype(int)

        t0 = (
            out[out["turnover_shock_work"] == 1]
            .groupby("repo")["end"].min()
            .reset_index(name="T0_end_work")
        )
        out = out.merge(t0, on="repo", how="left")

        return out, (devwin if self.save_devwin else None)

    # ---------- B2) core_work ----------
    # def compute_panel_core_work(self, panel_base: pd.DataFrame, events_df: pd.DataFrame) -> Tuple[
    #     pd.DataFrame, Optional[pd.DataFrame]]:
    #     devwin, _ = self._compute_devwin_common(panel_base, events_df)
    #
    #     k_core = self._k_windows(self.core_days)
    #     devwin["work_events_180d"] = (devwin.groupby(["repo", "actor"])["active_events_30d"]
    #                                   .rolling(window=k_core, min_periods=1).sum()
    #                                   .reset_index(level=[0, 1], drop=True).astype(int))
    #
    #     devwin["is_core_work_180d"] = 0
    #     active_mask = devwin["work_events_180d"] > 0
    #
    #     if active_mask.any():
    #         tmp = devwin.loc[active_mask, ["repo", "end", "actor", "work_events_180d"]].copy()
    #         tmp["n_active"] = tmp.groupby(["repo", "end"])["actor"].transform("size")
    #         tmp["k"] = np.ceil(self.top_frac_work * tmp["n_active"]).clip(lower=1).astype(int)
    #         tmp = tmp.sort_values(["repo", "end", "work_events_180d", "actor"], ascending=[True, True, False, True])
    #         tmp["rank_in_group"] = tmp.groupby(["repo", "end"]).cumcount() + 1
    #         tmp["is_core_work_180d"] = (tmp["rank_in_group"] <= tmp["k"]).astype(int)
    #         devwin.loc[tmp.index, "is_core_work_180d"] = tmp["is_core_work_180d"].to_numpy()
    #
    #     devwin["is_core_work_180d_lag1"] = devwin.groupby(["repo", "actor"])["is_core_work_180d"].shift(1).fillna(
    #         0).astype(int)
    #
    #     panel = panel_base[["repo", "end"]].copy()
    #
    #     core_size = devwin[devwin["is_core_work_180d"] == 1].groupby(["repo", "end"])["actor"].nunique().reset_index(
    #         name="core_size_work_180d")
    #     out = panel.merge(core_size, on=["repo", "end"], how="left")
    #     out["core_size_work_180d"] = out["core_size_work_180d"].fillna(0).astype(int)
    #     out["core_size_work_180d_lag1"] = out.groupby("repo")["core_size_work_180d"].shift(1).fillna(0).astype(int)
    #
    #     core_exit_cnt = devwin[(devwin["exit_180d"] == 1) & (devwin["is_core_work_180d_lag1"] == 1)].groupby(
    #         ["repo", "end"]).size().reset_index(name="core_exit_count_work_180d")
    #     out = out.merge(core_exit_cnt, on=["repo", "end"], how="left")
    #     out["core_exit_count_work_180d"] = out["core_exit_count_work_180d"].fillna(0).astype(int)
    #
    #     denom = out["core_size_work_180d_lag1"].clip(lower=1)
    #     out["core_exit_rate_work_180d"] = out["core_exit_count_work_180d"] / denom
    #     out["shock_eligible_work"] = (out["core_size_work_180d_lag1"] >= self.k_min).astype(int)
    #
    #     eligible = out["shock_eligible_work"] == 1
    #     out["mu_core_exit_rate_work"] = out["core_exit_rate_work_180d"].where(eligible).groupby(out["repo"]).transform(
    #         "mean")
    #     out["sigma_core_exit_rate_work"] = out["core_exit_rate_work_180d"].where(eligible).groupby(
    #         out["repo"]).transform("std")
    #
    #     sigma = out["sigma_core_exit_rate_work"]
    #     out["z_core_exit_rate_work"] = np.where(
    #         (~np.isfinite(sigma)) | (sigma == 0),
    #         0.0,
    #         (out["core_exit_rate_work_180d"] - out["mu_core_exit_rate_work"]) / sigma
    #     )
    #
    #     out["turnover_shock_work"] = (
    #                 (out["shock_eligible_work"] == 1) & (out["z_core_exit_rate_work"] >= self.shock_z)).astype(int)
    #     t0 = out[out["turnover_shock_work"] == 1].groupby("repo")["end"].min().reset_index(name="T0_end_work")
    #     out = out.merge(t0, on="repo", how="left")
    #
    #     return out, (devwin if self.save_devwin else None)

    # ---------- orchestrate & save ----------
    def run_and_save(self, panel_df: pd.DataFrame, events_df: pd.DataFrame, file_prefix: str = ""):
        os.makedirs(self.out_dir, exist_ok=True)
        # 增加 file_prefix，防止在外层 for 循环时互相覆盖文件
        prefix = f"{file_prefix}_" if file_prefix else ""

        panel_base = self.compute_panel_base(panel_df, events_df)
        panel_base.to_csv(os.path.join(self.out_dir, f"{prefix}panel_base.csv"), index=False, encoding="utf-8-sig")

        panel_work, devwin_work = self.compute_panel_core_work(panel_base, events_df)
        panel_work.to_csv(os.path.join(self.out_dir, f"{prefix}panel_core_work.csv"), index=False, encoding="utf-8-sig")
        if self.save_devwin and devwin_work is not None:
            devwin_work.to_csv(os.path.join(self.out_dir, f"{prefix}devwin_work.csv"), index=False,
                               encoding="utf-8-sig")

        panel_priv, devwin_priv = self.compute_panel_core_priv(panel_base, events_df)
        panel_priv.to_csv(os.path.join(self.out_dir, f"{prefix}panel_core_priv.csv"), index=False, encoding="utf-8-sig")
        if self.save_devwin and devwin_priv is not None:
            devwin_priv.to_csv(os.path.join(self.out_dir, f"{prefix}devwin_priv.csv"), index=False,
                               encoding="utf-8-sig")

        return panel_base, panel_work, panel_priv
    def normalize_events(self, issues_df=None, prs_df=None, reviews_df=None, review_comments_df=None,
                         issue_comments_df=None, commits_df=None) -> pd.DataFrame:
        # (与原版逻辑一致，未做删减)
        rows = []

        def add_common(df, name: str, time_field: str, event_type: str, link_field: str = "id"):
            if df is None or len(df) == 0: return
            _ensure_cols(df, ["repo", "author", time_field, "type", link_field], name)
            tmp = df[["repo", "author", time_field, link_field]].copy()
            tmp["repo"] = tmp["repo"].astype(str)
            tmp["actor"] = _get_nested_login(tmp["author"])
            tmp["event_time"] = _to_dt(tmp[time_field])
            tmp["event_type"] = event_type
            tmp["link_id"] = tmp[link_field].astype(str)
            tmp["is_privileged"] = tmp["event_type"].isin(self.privilege_event_types).astype(int)
            rows.append(tmp[["repo", "actor", "event_time", "event_type", "is_privileged", "link_id"]])

        if issues_df is not None: add_common(issues_df, "issues_df", time_field="createdAt", event_type="issue")
        if prs_df is not None:
            add_common(prs_df, "prs_df", time_field="createdAt", event_type="pull_request")
            tmp = prs_df.copy()

            tmp["mergedAt"] = _to_dt(tmp["mergedAt"]) if "mergedAt" in tmp.columns else pd.NaT
            if "mergedBy" not in tmp.columns:
                tmp["mergedBy"] = None
            merged = tmp[tmp["mergedAt"].notna()].copy()
            if len(merged) > 0:
                merged["repo"] = merged["repo"].astype(str)
                merged["actor"] = _get_nested_login(merged["mergedBy"])
                merged["event_time"] = merged["mergedAt"]
                merged["event_type"] = "merge"
                merged["link_id"] = merged["id"].astype(str)
                merged = merged.dropna(subset=["repo", "actor", "event_time"])
                merged["is_privileged"] = 1
                rows.append(merged[["repo", "actor", "event_time", "event_type", "is_privileged", "link_id"]])

        if reviews_df is not None: add_common(reviews_df, "reviews_df", time_field="createdAt", event_type="review")
        if review_comments_df is not None: add_common(review_comments_df, "review_comments_df", time_field="createdAt",
                                                      event_type="review_comment")
        if issue_comments_df is not None: add_common(issue_comments_df, "issue_comments_df", time_field="createdAt",
                                                     event_type="issue_comment")

        if commits_df is not None and len(commits_df) > 0:
            dfc = commits_df.copy()
            dfc["repo"] = dfc["repo"].astype(str)
            actor_a = dfc["author"] if "author" in dfc.columns else pd.Series([None] * len(dfc))
            dfc["actor"] = actor_a.fillna(actor_a)
            dfc["event_time"] = dfc["createdAt"]
            dfc["event_type"] = "commit"
            dfc["link_id"] = dfc["commit_hash"].astype(str)
            dfc["is_privileged"] = 0
            tmp = dfc[["repo", "actor", "event_time", "event_type", "is_privileged", "link_id"]].dropna(
                subset=["repo", "actor", "event_time"])
            tmp["actor"] = tmp["actor"].astype(str)
            rows.append(tmp)

        if not rows:
            return pd.DataFrame(
                columns=["repo", "actor", "event_time", "event_type", "is_privileged", "link_id"])

        events = pd.concat(rows, ignore_index=True)
        events = events.dropna(subset=["repo", "actor", "event_time"])
        events["actor"] = events["actor"].astype(str)
        events["event_type"] = events["event_type"].astype(str)
        events["is_privileged"] = events["is_privileged"].astype(int)
        events = events.drop_duplicates(subset=["repo", "event_type", "link_id", "actor"])
        return events
    # normalize_events 方法保持不变 (已略，直接复用你原来的代码即可)
    # def normalize_events(...)

    def normalize_events_with_weights(self, issues_df=None, prs_df=None, reviews_df=None, review_comments_df=None,
                                      issue_comments_df=None, commits_df=None) -> pd.DataFrame:
        rows = []

        def add_common_with_weight(df, name: str, time_field: str, event_type: str, link_field: str = "id"):
            if df is None or len(df) == 0: return
            _ensure_cols(df, ["repo", "author", time_field, "type", link_field], name)
            tmp = df[["repo", "author", time_field, link_field]].copy()
            tmp["repo"] = tmp["repo"].astype(str)
            tmp["actor"] = _get_nested_login(tmp["author"])
            tmp["event_time"] = _to_dt(tmp[time_field])
            tmp["event_type"] = event_type
            tmp["link_id"] = tmp[link_field].astype(str)
            tmp["is_privileged"] = tmp["event_type"].isin(self.privilege_event_types).astype(int)

            # 计算每个贡献类型的权重
            tmp["contribution_weight"] = tmp["event_type"].map(CONTRIBUTION_WEIGHTS)

            rows.append(
                tmp[["repo", "actor", "event_time", "event_type", "is_privileged", "link_id", "contribution_weight"]])

        # 处理每种事件
        if issues_df is not None: add_common_with_weight(issues_df, "issues_df", time_field="createdAt",
                                                         event_type="issue")
        if prs_df is not None: add_common_with_weight(prs_df, "prs_df", time_field="createdAt",
                                                      event_type="pull_request")
        if reviews_df is not None: add_common_with_weight(reviews_df, "reviews_df", time_field="createdAt",
                                                          event_type="review")
        if review_comments_df is not None: add_common_with_weight(review_comments_df, "review_comments_df",
                                                                  time_field="createdAt", event_type="review_comment")
        if issue_comments_df is not None: add_common_with_weight(issue_comments_df, "issue_comments_df",
                                                                 time_field="createdAt", event_type="issue_comment")
        if commits_df is not None and len(commits_df) > 0:
            dfc = commits_df.copy()
            dfc["repo"] = dfc["repo"].astype(str)
            actor_a = dfc["author"] if "author" in dfc.columns else pd.Series([None] * len(dfc))
            dfc["actor"] = actor_a.fillna(actor_a)
            dfc["event_time"] = dfc["createdAt"]
            dfc["event_type"] = "commit"
            dfc["link_id"] = dfc["commit_hash"].astype(str)
            dfc["is_privileged"] = 0
            tmp = dfc[["repo", "actor", "event_time", "event_type", "is_privileged", "link_id"]].dropna(
                subset=["repo", "actor", "event_time"])
            tmp["actor"] = tmp["actor"].astype(str)
            tmp["contribution_weight"] = tmp["event_type"].map(CONTRIBUTION_WEIGHTS)
            rows.append(tmp)

        if not rows:
            return pd.DataFrame(columns=["repo", "actor", "event_time", "event_type", "is_privileged", "link_id",
                                         "contribution_weight"])

        events = pd.concat(rows, ignore_index=True)
        events = events.dropna(subset=["repo", "actor", "event_time"])
        events["actor"] = events["actor"].astype(str)
        events["event_type"] = events["event_type"].astype(str)
        events["is_privileged"] = events["is_privileged"].astype(int)
        events["contribution_weight"] = events["contribution_weight"].fillna(0)  # 填充缺失的权重
        events = events.drop_duplicates(subset=["repo", "event_type", "link_id", "actor"])

        return events

import os
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
# 如果没有安装 tqdm，可以在终端运行 pip install tqdm
from tqdm import tqdm


# 假设 NetworkGenerator 和 OperationalizerSplitStore 已经在文件上方正确导入或定义

def process_single_repo(row_dict):
    """
    独立处理单个仓库的函数，用于多进程调用。
    """
    try:
        fullname = row_dict['fullname']
        create_at = row_dict['created']
        update_at = row_dict['updated']

        # 处理时间截断
        limit_time = "2025-05-31 23:23:59+00:00"
        update_at = limit_time if update_at > limit_time else update_at

        repo_owner, repo_name = fullname.split("/")

        # 1. 初始化生成器
        snapshot_window_days = 90
        gen = NetworkGenerator(
            repo_owner=repo_owner,
            repo_name=repo_name,
            start_date_str=create_at,
            end_date_str=update_at,
            snapshot_window_days=snapshot_window_days,
            step_days=30,
            link_validity_days=snapshot_window_days
        )

        colss = {"login": "author", "date": "createdAt"}

        def init_df(df):
            if df is None or len(df) == 0:
                return df
            df['repo'] = fullname
            df.rename(columns=colss, inplace=True)
            return df

        # 获取并初始化数据
        issues_df = init_df(gen.issues_df)
        prs_df = init_df(gen.pull_requests_df)
        reviews_df = init_df(gen.reviews_df)
        issue_comments_df = init_df(gen.issue_comments_df)
        review_comments_df = init_df(gen.review_comments_df)
        commits_df = init_df(gen.origin_commit_df)

        op = OperationalizerSplitStore(
            step_days=30,
            core_days=180,
            exit_days=180,
            death_days=180,
            k_min=5,
            shock_z=2.0,
            top_frac_work=0.2,
            save_devwin=False,
            out_dir="out_operational_gpt"
        )

        event_df = op.normalize_events_with_weights(issues_df, prs_df, reviews_df, review_comments_df, issue_comments_df, commits_df)

        # 读取面板数据
        panel_path = f"./main_panel/{repo_owner}_{repo_name}_main_spec_response_panel.csv"
        if not os.path.exists(panel_path):
             raise ValueError(f"[{fullname}] 跳过: 找不到对应的 panel 文件 {panel_path}")

        main_panel = pd.read_csv(panel_path)
        panel_df = init_panel_df_from_existing(main_panel)
        panel_df.rename(columns={"repo_id": "repo", "window_start": "start", "window_end": "end"}, inplace=True)

        # 运行并保存（记得这里用了上一次优化的 file_prefix）
        repo_prefix = f"{repo_owner}_{repo_name}"
        panel_base, panel_work, panel_priv = op.run_and_save(panel_df, event_df, file_prefix=repo_prefix)

        return f"[{fullname}] 成功! 基础/工作/特权面板行数: {panel_base.shape[0]}, {panel_work.shape[0]}, {panel_priv.shape[0]}"

    except Exception as e:
        # 捕获进程内异常，防止一个仓库报错导致整个进程池崩溃
        error_trace = traceback.format_exc()
        return f"[{row_dict.get('fullname', 'Unknown')}] 失败: 发生异常 {str(e)}\n{error_trace}"

def normalize_events_with_weights(self, issues_df=None, prs_df=None, reviews_df=None, review_comments_df=None,
                                  issue_comments_df=None, commits_df=None) -> pd.DataFrame:
    rows = []

    def add_common_with_weight(df, name: str, time_field: str, event_type: str, link_field: str = "id"):
        if df is None or len(df) == 0: return
        _ensure_cols(df, ["repo", "author", time_field, "type", link_field], name)
        tmp = df[["repo", "author", time_field, link_field]].copy()
        tmp["repo"] = tmp["repo"].astype(str)
        tmp["actor"] = _get_nested_login(tmp["author"])
        tmp["event_time"] = _to_dt(tmp[time_field])
        tmp["event_type"] = event_type
        tmp["link_id"] = tmp[link_field].astype(str)
        tmp["is_privileged"] = tmp["event_type"].isin(self.privilege_event_types).astype(int)

        # 计算每个贡献类型的权重
        tmp["contribution_weight"] = tmp["event_type"].map(CONTRIBUTION_WEIGHTS)

        rows.append(tmp[["repo", "actor", "event_time", "event_type", "is_privileged", "link_id", "contribution_weight"]])

    # 处理每种事件
    if issues_df is not None: add_common_with_weight(issues_df, "issues_df", time_field="createdAt", event_type="issue")
    if prs_df is not None: add_common_with_weight(prs_df, "prs_df", time_field="createdAt", event_type="pull_request")
    if reviews_df is not None: add_common_with_weight(reviews_df, "reviews_df", time_field="createdAt", event_type="review")
    if review_comments_df is not None: add_common_with_weight(review_comments_df, "review_comments_df", time_field="createdAt", event_type="review_comment")
    if issue_comments_df is not None: add_common_with_weight(issue_comments_df, "issue_comments_df", time_field="createdAt", event_type="issue_comment")
    if commits_df is not None and len(commits_df) > 0:
        dfc = commits_df.copy()
        dfc["repo"] = dfc["repo"].astype(str)
        actor_a = dfc["author"] if "author" in dfc.columns else pd.Series([None] * len(dfc))
        dfc["actor"] = actor_a.fillna(actor_a)
        dfc["event_time"] = dfc["createdAt"]
        dfc["event_type"] = "commit"
        dfc["link_id"] = dfc["commit_hash"].astype(str)
        dfc["is_privileged"] = 0
        tmp = dfc[["repo", "actor", "event_time", "event_type", "is_privileged", "link_id"]].dropna(
            subset=["repo", "actor", "event_time"])
        tmp["actor"] = tmp["actor"].astype(str)
        tmp["contribution_weight"] = tmp["event_type"].map(CONTRIBUTION_WEIGHTS)
        rows.append(tmp)

    if not rows:
        return pd.DataFrame(columns=["repo", "actor", "event_time", "event_type", "is_privileged", "link_id", "contribution_weight"])

    events = pd.concat(rows, ignore_index=True)
    events = events.dropna(subset=["repo", "actor", "event_time"])
    events["actor"] = events["actor"].astype(str)
    events["event_type"] = events["event_type"].astype(str)
    events["is_privileged"] = events["is_privileged"].astype(int)
    events["contribution_weight"] = events["contribution_weight"].fillna(0)  # 填充缺失的权重
    events = events.drop_duplicates(subset=["repo", "event_type", "link_id", "actor"])

    return events
# -----------------------------
# 主入口
# -----------------------------
if __name__ == "__main__":
    # 读取仓库列表
    repo1 = pd.read_csv(
        "D:/research/data_python/Health_Indicator_Prediction-master/mydata/resource/repo_by_stars_archived.csv"
    )
    repo2 = pd.read_csv(
        "D:/research/data_python/Health_Indicator_Prediction-master/mydata/resource/repo_by_stars_final.csv"
    )
    repo_info = pd.concat([repo1,
                           repo2
                           ], ignore_index=True)

    # 转换为字典列表，方便传给多进程函数
    # 如果你想测试，可以先切片，比如 repos_to_process = rows[:10]
    repos_to_process = repo_info.to_dict('records')

    # 获取 CPU 核心数，留出一个核心给系统，避免电脑卡死
    max_workers = max(1, 8)
    print(f"开始执行，启动 {max_workers} 个进程处理 {len(repos_to_process)} 个仓库...")

    # 使用多进程池
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务
        futures = {executor.submit(process_single_repo, row): row for row in repos_to_process}

        # 使用 tqdm 包装 as_completed，实时显示进度条
        for future in tqdm(as_completed(futures), total=len(futures), desc="处理进度"):
            result_msg = future.result()
            # 关键修改：只打印“失败”或“跳过”的信息，成功的静默
            if "失败" in result_msg or "跳过" in result_msg:
                tqdm.write(result_msg)
            # 如果你想看到具体的成功/失败信息，可以取消下面这行的注释
            # tqdm.write(result_msg)
