import os
from typing import List, Optional

import numpy as np
import pandas as pd


BASE_CONTROL_CANDIDATES = [
    # original controls
    "activity_30d", "gov_30d",
    # enhanced dynamic controls
    "events_30d", "weighted_activity_30d",
    "active_devs_30d", "privileged_devs_30d",
    "events_90d", "events_180d",
    "activity_90d", "activity_180d",
    "weighted_activity_90d", "weighted_activity_180d",
    "commit_90d", "commit_180d",
    "gov_90d", "gov_180d",
    "active_devs_90d", "active_devs_180d",
    "new_contributors_30d", "contributors_cum",
    "project_age_days",
    "events_30d_lag1", "activity_30d_lag1", "weighted_activity_30d_lag1",
    "commit_30d_lag1", "gov_30d_lag1", "active_devs_30d_lag1",
    "events_180d_lag1", "activity_180d_lag1", "active_devs_180d_lag1",
    "activity_delta_30d", "active_devs_delta_30d",
    # static repo size controls
    "num_devs_repo", "num_commits_repo", "num_prs_repo",
    "num_issues_repo", "num_reviews_repo", "num_merges_repo",
    "num_review_comments_repo", "num_issue_comments_repo",
    "project_size",
]


EXTRA_CORE_CANDIDATES_TEMPLATE = [
    "core_size_{core}_180d",
    "core_exit_rate_{core}_180d",
    "core_exit_count_{core}_180d",
    "shock_eligible_{core}",
    "z_core_exit_rate_{core}",
]


OUTCOME_COLS = {
    "repo", "start", "end", "death_180d", "death_time_end",
    "event_observed", "death_event_t", "at_risk_t",
    "ever_shocked", "post_shock_t", "time_since_shock",
    "last_observed_end", "survival_end", "survival_time_days",
    "t_index", "shock_t",
}


def fixed_date(df: pd.DataFrame, end_col: str = "end") -> pd.DataFrame:
    """Normalize a date column to date-only precision."""
    if end_col in df.columns:
        df[end_col] = pd.to_datetime(df[end_col], errors="coerce").dt.date
    return df


def _first_nonnull(series: pd.Series):
    s = series.dropna()
    return s.iloc[0] if len(s) else np.nan


class SurvivalTableBuilder:
    """
    Construct survival-analysis tables from operational panels.

    This final version is designed to work with both:
    1) old-style panels where panel_base and panel_core need to be merged; and
    2) enhanced/final panels where panel_core already contains inherited base fields.
    """

    def __init__(self, core: str = "work", repo_covariate_source: str = "first"):
        if repo_covariate_source not in {"first", "last"}:
            raise ValueError("repo_covariate_source must be 'first' or 'last'")
        self.core = core
        self.repo_covariate_source = repo_covariate_source

    def _required_columns(self) -> List[str]:
        core = self.core
        return [
            "repo", "start", "end",
            "death_180d", "death_time_end",
            f"turnover_shock_{core}",
            f"T0_end_{core}",
            "activity_30d",
            "gov_30d",
            f"core_size_{core}_180d",
            f"core_exit_rate_{core}_180d",
        ]

    def _check_columns(self, df: pd.DataFrame):
        missing = [c for c in self._required_columns() if c not in df.columns]
        if missing:
            raise ValueError(f"SurvivalTableBuilder missing columns: {missing}")

    def _available_control_columns(self, df: pd.DataFrame) -> List[str]:
        cols = []
        for c in BASE_CONTROL_CANDIDATES:
            if c in df.columns:
                cols.append(c)
        for tmpl in EXTRA_CORE_CANDIDATES_TEMPLATE:
            c = tmpl.format(core=self.core)
            if c in df.columns and c not in cols:
                cols.append(c)
        return cols

    def build_panel_survival_table(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Construct repo × end survival panel.
        """
        self._check_columns(df)

        d = df.copy()
        core = self.core
        shock_col = f"turnover_shock_{core}"
        shock_time_col = f"T0_end_{core}"

        for c in ["start", "end", "death_time_end", shock_time_col]:
            if c in d.columns:
                d[c] = pd.to_datetime(d[c], errors="coerce")

        d = d.sort_values(["repo", "end"]).reset_index(drop=True)

        # repo-internal time index (overwrite any inherited t_index to ensure consistency)
        d["t_index"] = d.groupby("repo").cumcount() + 1

        # repo-level observed death
        d["event_observed"] = d["death_time_end"].notna().astype(int)

        # panel-level death window
        d["death_event_t"] = (
            d["death_time_end"].notna() & (d["end"] == d["death_time_end"])
        ).astype(int)

        # at-risk indicator
        d["at_risk_t"] = 1
        mask_after_death = d["death_time_end"].notna() & (d["end"] > d["death_time_end"])
        d.loc[mask_after_death, "at_risk_t"] = 0

        # first-shock exposure indicators
        d["ever_shocked"] = d[shock_time_col].notna().astype(int)
        d["post_shock_t"] = 0
        mask_post = d[shock_time_col].notna() & (d["end"] >= d[shock_time_col])
        d.loc[mask_post, "post_shock_t"] = 1

        d["time_since_shock"] = pd.NA
        mask_ts = d[shock_time_col].notna()
        d.loc[mask_ts, "time_since_shock"] = (
            ((d.loc[mask_ts, "end"] - d.loc[mask_ts, shock_time_col]).dt.days) / 30.0
        ).round().astype("Int64")

        d["last_observed_end"] = d.groupby("repo")["end"].transform("max")
        d["survival_end"] = d["death_time_end"].where(d["event_observed"] == 1, d["last_observed_end"])

        first_end = d.groupby("repo")["end"].transform("min")
        d["survival_time_days"] = (d["survival_end"] - first_end).dt.days

        d["shock_t"] = d[shock_col].fillna(0).astype(int)

        keep_cols = [
            "repo", "start", "end", "t_index",
            "death_180d", "death_time_end",
            "event_observed", "death_event_t", "at_risk_t",
            shock_col, shock_time_col, "shock_t",
            "ever_shocked", "post_shock_t", "time_since_shock",
            "last_observed_end", "survival_end", "survival_time_days",
        ]

        for c in self._available_control_columns(d):
            if c not in keep_cols:
                keep_cols.append(c)

        return d[keep_cols].copy()

    def build_repo_survival_table(self, panel_survival_df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate repo-level survival table.

        Outcomes come from the last row per repo.
        Covariates can be taken from the first row (default, safer for baseline controls)
        or last row for backward compatibility.
        """
        d = panel_survival_df.copy().sort_values(["repo", "end"])

        last_rows = d.drop_duplicates(subset=["repo"], keep="last").copy()
        if self.repo_covariate_source == "first":
            cov_rows = d.drop_duplicates(subset=["repo"], keep="first").copy()
        else:
            cov_rows = last_rows.copy()

        outcome_keep = [
            "repo",
            "event_observed",
            "ever_shocked",
            "death_time_end",
            "last_observed_end",
            "survival_end",
            "survival_time_days",
        ]
        repo_df = last_rows[outcome_keep].copy()

        cov_keep = ["repo"]
        for c in self._available_control_columns(cov_rows):
            if c not in cov_keep:
                cov_keep.append(c)

        repo_df = repo_df.merge(cov_rows[cov_keep], on="repo", how="left")
        return repo_df

    def sanity_check(self, panel_survival_df: pd.DataFrame):
        d = panel_survival_df.copy()

        print("=" * 80)
        print("[Survival sanity check]")
        print("rows:", len(d))
        print("repos:", d["repo"].nunique())

        chk1 = d.groupby("repo")["death_event_t"].sum().value_counts().sort_index()
        print("\nDeath event count per repo:")
        print(chk1)

        bad_after_death = d[
            (d["death_time_end"].notna()) &
            (d["end"] > d["death_time_end"]) &
            (d["at_risk_t"] == 1)
        ]
        print("\nBad rows after death still at risk:", len(bad_after_death))

        shock_repo = d.drop_duplicates("repo")["ever_shocked"].sum()
        death_repo = d.drop_duplicates("repo")["event_observed"].sum()
        print("\nShock repos:", shock_repo)
        print("Death repos:", death_repo)
        print("=" * 80)

    @staticmethod
    def smart_join_operational_panels(base: pd.DataFrame, core_df: pd.DataFrame, core: str) -> pd.DataFrame:
        """
        Join panel_base and panel_core without generating duplicate *_x/*_y fields.

        Logic:
        - If panel_core already contains key base columns, use panel_core directly.
        - Otherwise merge base with only shock/core-specific columns from panel_core.
        """
        required_inherited = [
            "start", "death_180d", "death_time_end", "activity_30d", "gov_30d"
        ]
        if all(c in core_df.columns for c in required_inherited):
            out = core_df.copy()
            if "repo" not in out.columns and "repo" in base.columns:
                out = base[["repo", "end"]].merge(out, on="end", how="left")
            return out.sort_values(["repo", "end"]).reset_index(drop=True)

        shock_cols = [
            "repo", "end",
            f"turnover_shock_{core}",
            f"T0_end_{core}",
            f"core_size_{core}_180d",
            f"core_exit_rate_{core}_180d",
            f"core_exit_count_{core}_180d",
            f"shock_eligible_{core}",
            f"z_core_exit_rate_{core}",
        ]
        shock_cols = [c for c in shock_cols if c in core_df.columns]

        out = base.merge(core_df[shock_cols], on=["repo", "end"], how="left")
        return out.sort_values(["repo", "end"]).reset_index(drop=True)


if __name__ == "__main__":
    print("\n\n### Build Survival Tables ###\n")
    core = "priv"  # or 'priv'
    repo_covariate_source = "first"  # 'first' recommended; 'last' for backward compatibility

    repo1 = pd.read_csv(
        "D:/research/data_python/Health_Indicator_Prediction-master/mydata/resource/repo_by_stars_archived.csv"
    )
    repo2 = pd.read_csv(
        "D:/research/data_python/Health_Indicator_Prediction-master/mydata/resource/repo_by_stars_final.csv"
    )
    repo_info = pd.concat([repo1, repo2], ignore_index=True)

    panels = []
    for _, row in repo_info.iterrows():
        fullname = row["fullname"]
        owner, name = fullname.split("/")

        base_path = f"./out_operational_gpt/{owner}_{name}_panel_base.csv"
        core_path = f"./out_operational_gpt/{owner}_{name}_panel_core_{core}.csv"

        base = pd.read_csv(base_path)
        core_df = pd.read_csv(core_path)

        panel_df = SurvivalTableBuilder.smart_join_operational_panels(base, core_df, core=core)

        for col in ["end", "start", "death_time_end", f"T0_end_{core}"]:
            if col in panel_df.columns:
                panel_df = fixed_date(panel_df, end_col=col)

        panel_df["repo"] = fullname
        panels.append(panel_df)

    panel = pd.concat(panels, ignore_index=True)
    surv_builder = SurvivalTableBuilder(core=core, repo_covariate_source=repo_covariate_source)

    panel_survival_df = surv_builder.build_panel_survival_table(panel)
    repo_survival_df = surv_builder.build_repo_survival_table(panel_survival_df)

    surv_builder.sanity_check(panel_survival_df)

    os.makedirs("./survive_gpt", exist_ok=True)
    panel_survival_df.to_csv(f"./survive_gpt/panel_survival_{core}.csv", index=False, encoding="utf-8-sig")
    repo_survival_df.to_csv(f"./survive_gpt/repo_survival_{core}.csv", index=False, encoding="utf-8-sig")

    print(panel_survival_df.head())
    print(repo_survival_df.head())
