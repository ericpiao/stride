#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
GitHub GraphQL Fetcher - Enterprise Edition (Optimized & Thread-Safe)

核心特性：
1. [并发安全] 彻底移除 ProgressManager 的共享状态，支持多仓库并发抓取。
2. [高性能] 根列表使用 Bulk Write，子任务使用事务批处理。
3. [内存保护] SeenTracker 使用 LRU 机制，防止内存溢出。
4. [健壮性] 完善的错误重试、速率限制处理和断点续传。
5. [数据完整] 使用 childCount 字段校验，避免浅拷贝隐患。
6. [批量合并] 子任务使用 GraphQL aliases 批量合并查询，大幅节省 Rate Limit。

运行要求：Python 3.8+, MongoDB 4.2+ (副本集)
2026_02
"""

from __future__ import annotations

import copy
import sys
import time
import logging
import threading
import signal
import os
from datetime import datetime
from typing import NamedTuple, List, Dict, Any, Optional, Set, Callable, Tuple

import pandas as pd
import yaml
from collections import OrderedDict
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, wait, Future

import requests
from requests.adapters import HTTPAdapter
import pymongo
from pymongo import UpdateOne
from pymongo.errors import BulkWriteError


# ===================== 1. 配置 =====================

@dataclass
class FetchConfig:
    api_url: str = "https://api.github.com/graphql"
    mongo_uri: str = os.getenv("MONGO_URI", "mongodb://localhost:27017/?replicaSet=rs0")
    # mongo_db: str = "fang"
    mongo_db: str = "github_research_data"

    pr_page_size_max: int = 100
    issue_page_size_max: int = 100
    review_page_size_max: int = 100
    comment_page_size_max: int = 100

    root_workers: int = 4
    child_workers: int = 16
    pool_connections: int = 64
    pool_maxsize: int = 64

    max_pages_per_side: int = 10000
    enable_cross_stop: bool = True
    max_retries: int = 5
    request_timeout: int = 40
    rate_limit_cooldown: int = 60

    transaction_enabled: bool = True
    transaction_retry_max: int = 3

    enable_smart_early_stop: bool = True
    high_duplicate_threshold: float = 0.95
    consecutive_high_dup_pages: int = 3
    enable_batch_existence_check: bool = True

    seen_cache_size: int = 50000

    verbose: bool = True
    fetch_pull_requests: bool = True
    fetch_issues: bool = True

    http_proxy: str = ""
    https_proxy: str = ""

    # 批量合并查询配置
    enable_batch_query: bool = True
    batch_max_node_budget: int = 450_000
    batch_queue_size: int = 50
    batch_flush_interval: float = 2.0
    batch_max_aliases: int = 80

    @property
    def proxies(self) -> Optional[Dict[str, str]]:
        if self.http_proxy or self.https_proxy:
            return {"http": self.http_proxy, "https": self.https_proxy}
        return None


# ===================== 2. GraphQL 查询模板 =====================

QUERY_PULLREQUESTS = """
query($owner:String!, $name:String!, $pageSize:Int!, $after:String, $dir:OrderDirection!) {
  repository(owner:$owner, name:$name) {
    pullRequests(first:$pageSize, after:$after, orderBy:{field:CREATED_AT, direction:$dir}) {
      pageInfo { hasNextPage endCursor }
      edges { node {
        id number state createdAt mergedAt closedAt
        author { login } mergedBy { login }
        reviews(first: 0) { totalCount }
      } }
    }
  }
}"""

QUERY_ISSUES = """
query($owner:String!, $name:String!, $pageSize:Int!, $after:String, $dir:OrderDirection!) {
  repository(owner:$owner, name:$name) {
    issues(first:$pageSize, after:$after, orderBy:{field:CREATED_AT, direction:$dir}) {
      pageInfo { hasNextPage endCursor }
      edges { node {
        id number state createdAt closedAt
        author { login }
        comments(first: 0) { totalCount }
      } }
    }
  }
}"""

QUERY_REVIEWS_ONLY = """
query($prId:ID!, $pageSize:Int!, $after:String) {
  node(id:$prId) { ... on PullRequest { id
    reviews(first:$pageSize, after:$after) {
      pageInfo { hasNextPage endCursor }
      edges { node {
        id author { login } state submittedAt
        comments(first: 0) { totalCount }
      } }
    }
  } }
}"""

QUERY_REVIEW_COMMENTS_PAGE = """
query($reviewId:ID!, $pageSize:Int!, $after:String) {
  node(id:$reviewId) { ... on PullRequestReview { id
    comments(first:$pageSize, after:$after) {
      pageInfo { hasNextPage endCursor }
      edges { node { id author { login } createdAt } }
    }
  } }
}"""

QUERY_ISSUE_COMMENTS_PAGE = """
query($issueId:ID!, $pageSize:Int!, $after:String) {
  node(id:$issueId) { ... on Issue { id
    comments(first:$pageSize, after:$after) {
      pageInfo { hasNextPage endCursor }
      edges { node { id author { login } createdAt } }
    }
  } }
}"""


# ===================== 3. 基础组件 =====================

def setup_logger(verbose: bool) -> logging.Logger:
    logger = logging.getLogger("gh_fetcher")
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    if logger.handlers:
        logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] [%(threadName)s] %(message)s")
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    return logger


def _parse_iso_datetime(s: str) -> Optional[datetime]:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None


class TokenProvider:
    def __init__(self, tokens: List[str], cooldown: int, logger: logging.Logger):
        self.tokens = tokens
        self.cooldown_time = cooldown
        self.logger = logger
        self._lock = threading.Lock()
        self._cooldowns: Dict[str, float] = {t: 0.0 for t in tokens}
        self._index = 0

    def get(self) -> str:
        while True:
            with self._lock:
                now = time.time()
                valid = [t for t, ts in self._cooldowns.items() if now >= ts]
                if valid:
                    chosen = valid[self._index % len(valid)]
                    self._index += 1
                    return chosen
                wait_time = min(self._cooldowns.values()) - now
            if wait_time > 0:
                self.logger.warning(f"[Token] 全部冷却中，等待 {wait_time:.1f}s")
                time.sleep(min(wait_time, 5.0))
            else:
                time.sleep(1)

    def cooldown(self, token: str, reason: str):
        with self._lock:
            target = time.time() + self.cooldown_time
            if self._cooldowns[token] < target:
                self._cooldowns[token] = target
                self.logger.warning(f"[Token] 冷却 {token[:8]}... 原因: {reason}")


class UnifiedSeenTracker:
    def __init__(self, db, repo_slug: str, logger: logging.Logger, max_size: int = 50000):
        self.db = db
        self.repo = repo_slug
        self.logger = logger
        self._cache: OrderedDict = OrderedDict()
        self._max_size = max_size
        self._lock = threading.Lock()

    def mark_seen(self, obj_id: str) -> bool:
        with self._lock:
            if obj_id in self._cache:
                self._cache.move_to_end(obj_id)
                return False
            self._cache[obj_id] = True
            if len(self._cache) > self._max_size:
                self._cache.popitem(last=False)
            return True


class CrossBoundaryTracker:
    def __init__(self):
        self.asc_max: Optional[datetime] = None
        self.desc_min: Optional[datetime] = None
        self.crossed = False
        self._lock = threading.Lock()

    def update(self, direction: str, created_values: List[str]) -> bool:
        if not created_values:
            return self.crossed
        with self._lock:
            if self.crossed:
                return True
            parsed = [v for v in (_parse_iso_datetime(x) for x in created_values) if v]
            if not parsed:
                return self.crossed
            if direction == "ASC":
                val = max(parsed)
                if self.asc_max is None or val > self.asc_max:
                    self.asc_max = val
            else:
                val = min(parsed)
                if self.desc_min is None or val < self.desc_min:
                    self.desc_min = val
            if self.asc_max and self.desc_min and self.asc_max >= self.desc_min:
                self.crossed = True
            return self.crossed


class RateLimitMonitor:
    def __init__(self, logger):
        self.logger = logger
        self._lock = threading.Lock()
        self._total = 0
        self._saved = 0
        self._rollbacks = 0
        self._batch_saved = 0
        self._start = time.time()

    def record(self, count=1):
        with self._lock:
            self._total += count

    def record_saved(self, count=1):
        with self._lock:
            self._saved += count

    def record_batch_saved(self, count=1):
        with self._lock:
            self._batch_saved += count

    def record_rollback(self):
        with self._lock:
            self._rollbacks += 1

    def log_stats(self):
        with self._lock:
            elapsed = time.time() - self._start
            qpm = (self._total / elapsed * 60) if elapsed > 0 else 0
            self.logger.info(
                f"[Stats] Req:{self._total} | ExistSaved:{self._saved} | "
                f"BatchSaved:{self._batch_saved} | Rollbacks:{self._rollbacks} | {qpm:.1f}/min"
            )


# ===================== 4. 事务管理器 =====================

class TransactionalProgressManager:
    def __init__(self, db, logger: logging.Logger):
        self.db = db
        self.logger = logger
        self.col = db["transaction_progress"]
        try:
            self.col.create_index(
                [("repo", 1), ("parentId", 1), ("childType", 1)], unique=True
            )
        except Exception as e:
            self.logger.debug(f"[TxProgress] Index skip: {e}")

    def get_progress(self, repo: str, pid: str, ctype: str) -> Optional[Dict]:
        return self.col.find_one({"repo": repo, "parentId": pid, "childType": ctype})

    def save_batch_with_transaction(
            self, session, repo: str, pid: str, ctype: str,
            total: int, batch: List[Dict],
            start_cursor: Optional[str], end_cursor: Optional[str],
            has_next: bool, parent_context: Optional[Dict] = None
    ) -> bool:
        try:
            skw = {"session": session} if session is not None else {}

            prog = self.col.find_one(
                {"repo": repo, "parentId": pid, "childType": ctype}, **skw
            )
            if prog and prog.get("lastEndCursor") != start_cursor:
                return False

            if batch:
                for it in batch:
                    it["repo"] = repo
                ops = [UpdateOne({"_id": i["_id"]}, {"$set": i}, upsert=True) for i in batch]
                self.db[f"{ctype}s"].bulk_write(ops, ordered=False, **skw)

            nf = (prog.get("fetchedCount", 0) if prog else 0) + len(batch)
            status = "completed" if (not has_next or nf >= total) else "in_progress"
            doc = {"totalCount": total, "fetchedCount": nf, "lastEndCursor": end_cursor,
                   "status": status, "updatedAt": time.time()}
            if parent_context:
                doc["parentContext"] = parent_context

            self.col.update_one(
                {"repo": repo, "parentId": pid, "childType": ctype},
                {"$set": doc}, upsert=True, **skw
            )
            return True
        except Exception as e:
            self.logger.error(f"[Tx] Failed: {e}")
            return False

    def save_batch_direct(self, repo: str, ctype: str, batch: List[Dict],
                          pid: str, total: int, fetched_so_far: int,
                          has_next: bool, end_cursor: Optional[str],
                          parent_context: Optional[Dict] = None):
        if batch:
            for it in batch:
                it["repo"] = repo
            ops = [UpdateOne({"_id": i["_id"]}, {"$set": i}, upsert=True) for i in batch]
            try:
                self.db[f"{ctype}s"].bulk_write(ops, ordered=False)
            except BulkWriteError as e:
                self.logger.debug(f"[BatchDirect] Partial: {e.details.get('writeErrors', [])[:3]}")

        nf = fetched_so_far + len(batch)
        status = "completed" if (not has_next or nf >= total) else "in_progress"
        doc = {"totalCount": total, "fetchedCount": nf, "lastEndCursor": end_cursor,
               "status": status, "updatedAt": time.time()}
        if parent_context:
            doc["parentContext"] = parent_context
        self.col.update_one(
            {"repo": repo, "parentId": pid, "childType": ctype},
            {"$set": doc}, upsert=True
        )

    def reset_progress(self, repo: str, pid: str, ctype: str):
        try:
            self.col.delete_one({"repo": repo, "parentId": pid, "childType": ctype})
        except Exception as e:
            self.logger.debug(f"[TxProgress] Reset failed: {e}")

    def should_skip(self, repo: str, pid: str, ctype: str, total: int) -> bool:
        p = self.get_progress(repo, pid, ctype)
        if not p:
            return False
        if p.get("status") == "completed":
            if p.get("totalCount") == total:
                return True
            self.reset_progress(repo, pid, ctype)
        return False

    def get_resume_cursor(self, repo: str, pid: str, ctype: str) -> Optional[str]:
        p = self.get_progress(repo, pid, ctype)
        return p.get("lastEndCursor") if p and p.get("status") == "in_progress" else None


class BatchExistenceChecker:
    def __init__(self, db, logger):
        self.db = db
        self.logger = logger

    def check_existing(self, ids: List[str], obj_type: str) -> Set[str]:
        if not ids:
            return set()
        try:
            cur = self.db[f"{obj_type}s"].find({"_id": {"$in": ids}}, {"_id": 1})
            return {d["_id"] for d in cur}
        except Exception as e:
            self.logger.debug(f"[ExistCheck] Failed: {e}")
            return set()


class MongoCheckpointStore:
    def __init__(self, db, repo_slug):
        self.col = db["checkpoints"]
        self.repo = repo_slug

    def get_cursor(self, rtype: str, direction: str) -> Optional[str]:
        doc = self.col.find_one({"_id": f"{self.repo}_{rtype}_{direction}"})
        return doc["cursor"] if doc else None

    def set_cursor(self, rtype: str, direction: str, cursor: str, pages: int):
        self.col.update_one(
            {"_id": f"{self.repo}_{rtype}_{direction}"},
            {"$set": {"cursor": cursor, "pages": pages, "updatedAt": time.time()}},
            upsert=True
        )


# ===================== 5. 批量合并查询引擎 =====================

class ChildTask(NamedTuple):
    child_type: str
    parent_id: str
    total_count: int
    parent_context: Dict
    after: Optional[str]


class BatchQueryEngine:
    """
    将多个同类型子任务合并为一次 GraphQL 请求（使用 aliases）。

    原来：N 个子任务 → N 次请求 → 消耗 N 次 Rate Limit
    现在：N 个子任务 → 1 次请求 → 消耗 1 次 Rate Limit

    节点预算：450,000 / pageSize = 可合并的最大 alias 数
    分页策略：首页批量，后续页（带 cursor）退回单独查询
    """

    FRAGMENTS = {
        "review": {
            "type_name": "PullRequest",
            "connection": "reviews",
            "node_fields": (
                "id author { login } state submittedAt "
                "comments(first: 0) { totalCount }"
            ),
        },
        "review_comment": {
            "type_name": "PullRequestReview",
            "connection": "comments",
            "node_fields": "id author { login } createdAt",
        },
        "issue_comment": {
            "type_name": "Issue",
            "connection": "comments",
            "node_fields": "id author { login } createdAt",
        },
    }

    def __init__(self, cfg: FetchConfig, logger: logging.Logger,
                 run_query_fn: Callable, tx_progress: TransactionalProgressManager,
                 rate_monitor: RateLimitMonitor):
        self.cfg = cfg
        self.logger = logger
        self.run_query = run_query_fn
        self.tx_progress = tx_progress
        self.rate_monitor = rate_monitor

        self._queues: Dict[str, List[Tuple[ChildTask, str, UnifiedSeenTracker]]] = {
            k: [] for k in self.FRAGMENTS
        }
        self._lock = threading.Lock()
        self._flush_timer: Optional[threading.Timer] = None
        self._stopped = False

        self._pending: List[Tuple[ChildTask, str, UnifiedSeenTracker]] = []
        self._pending_lock = threading.Lock()

        self._active_threads: List[threading.Thread] = []
        self._threads_lock = threading.Lock()

    def _get_page_size(self, child_type: str) -> int:
        if child_type == "review":
            return self.cfg.review_page_size_max
        return self.cfg.comment_page_size_max

    def enqueue(self, task: ChildTask, repo: str, seen: UnifiedSeenTracker) -> bool:
        if not self.cfg.enable_batch_query or self._stopped:
            return False
        if self.tx_progress.should_skip(repo, task.parent_id, task.child_type, task.total_count):
            return True
        if task.after is not None:
            return False

        with self._lock:
            self._queues[task.child_type].append((task, repo, seen))
            total = sum(len(q) for q in self._queues.values())
            if total >= self.cfg.batch_queue_size:
                self._flush_all_locked()
            elif self._flush_timer is None:
                self._schedule_flush()
        return True

    def _schedule_flush(self):
        if self._stopped:
            return
        self._flush_timer = threading.Timer(self.cfg.batch_flush_interval, self._timed_flush)
        self._flush_timer.daemon = True
        self._flush_timer.start()

    def _timed_flush(self):
        with self._lock:
            self._flush_timer = None
            self._flush_all_locked()

    def _flush_all_locked(self):
        for ctype in list(self._queues.keys()):
            q = self._queues[ctype]
            if not q:
                continue
            items = list(q)
            q.clear()
            t = threading.Thread(
                target=self._process_batch, args=(ctype, items),
                daemon=True, name=f"Batch-{ctype}"
            )
            with self._threads_lock:
                self._active_threads.append(t)
            t.start()

    def _process_batch(self, ctype: str,
                       items: List[Tuple[ChildTask, str, UnifiedSeenTracker]]):
        try:
            ps = self._get_page_size(ctype)
            per = min(self.cfg.batch_max_aliases, self.cfg.batch_max_node_budget // max(ps, 1))
            per = max(per, 1)
            for i in range(0, len(items), per):
                if self._stopped:
                    for leftover in items[i:]:
                        with self._pending_lock:
                            self._pending.append(leftover)
                    break
                self._execute_batch(ctype, items[i:i + per], ps)
        finally:
            with self._threads_lock:
                try:
                    self._active_threads.remove(threading.current_thread())
                except ValueError:
                    pass

    def _build_query(self, ctype: str,
                     chunk: List[Tuple[ChildTask, str, UnifiedSeenTracker]],
                     ps: int) -> str:
        f = self.FRAGMENTS[ctype]
        parts = []
        for idx, (task, _, _) in enumerate(chunk):
            after = f', after:"{task.after}"' if task.after else ""
            parts.append(
                f'  n{idx}: node(id:"{task.parent_id}") {{\n'
                f'    ... on {f["type_name"]} {{ id\n'
                f'      {f["connection"]}(first:{ps}{after}) {{\n'
                f'        pageInfo {{ hasNextPage endCursor }}\n'
                f'        edges {{ node {{ {f["node_fields"]} }} }}\n'
                f'      }}\n'
                f'    }}\n'
                f'  }}'
            )
        return "query {\n" + "\n".join(parts) + "\n}"

    def _execute_batch(self, ctype: str,
                       chunk: List[Tuple[ChildTask, str, UnifiedSeenTracker]],
                       ps: int):
        if not chunk:
            return
        qstr = self._build_query(ctype, chunk, ps)
        try:
            data = self.run_query(qstr, {})
        except Exception as e:
            self.logger.error(f"[Batch] {ctype} failed, fallback. Error: {e}")
            for item in chunk:
                self._fallback(item[0], item[1], item[2])
            return
        if not data:
            for item in chunk:
                self._fallback(item[0], item[1], item[2])
            return

        saved = len(chunk) - 1
        if saved > 0:
            self.rate_monitor.record_batch_saved(saved)
        self.logger.info(f"[Batch] {ctype}: {len(chunk)} merged, saved {saved} requests")

        conn_key = self.FRAGMENTS[ctype]["connection"]
        for idx, (task, repo, seen) in enumerate(chunk):
            try:
                self._process_alias(f"n{idx}", data, ctype, conn_key, task, repo, seen)
            except Exception as e:
                self.logger.error(f"[Batch] n{idx} error: {e}, fallback")
                self._fallback(task, repo, seen)

    def _process_alias(self, alias: str, data: Dict, ctype: str, conn_key: str,
                       task: ChildTask, repo: str, seen: UnifiedSeenTracker):
        nd = data.get(alias)
        if not nd:
            self.tx_progress.save_batch_direct(
                repo, ctype, [], task.parent_id, task.total_count, 0, False, None,
                task.parent_context
            )
            return

        conn = nd.get(conn_key)
        if not conn:
            return

        edges = conn.get("edges", [])
        pi = conn.get("pageInfo", {})
        has_next = pi.get("hasNextPage", False)
        end_cursor = pi.get("endCursor")

        batch_data = []
        next_tasks = []

        for e in edges:
            node = e.get("node")
            if not node:
                continue
            oid = node["id"]
            if not seen.mark_seen(oid):
                continue

            item = copy.deepcopy(node)
            item.update({"_id": oid, "type": ctype, "repo": repo, "_fetched_at": time.time()})

            if ctype == "review":
                pr_id = task.parent_context.get("prId", task.parent_id)
                cc = (node.get("comments") or {}).get("totalCount", 0)
                item["pullRequestId"] = pr_id
                item["commentCount"] = cc
                if cc > 0:
                    next_tasks.append(ChildTask("review_comment", oid, cc,
                                                {"reviewId": oid, "prId": pr_id}, None))
            elif ctype == "review_comment":
                item["reviewId"] = task.parent_id
                item["pullRequestId"] = task.parent_context.get("prId", "")
            elif ctype == "issue_comment":
                item["issueId"] = task.parent_id

            batch_data.append(item)

        prog = self.tx_progress.get_progress(repo, task.parent_id, ctype)
        fetched = prog.get("fetchedCount", 0) if prog else 0

        self.tx_progress.save_batch_direct(
            repo, ctype, batch_data, task.parent_id, task.total_count,
            fetched, has_next, end_cursor, task.parent_context
        )

        for nt in next_tasks:
            if not self.enqueue(nt, repo, seen):
                with self._pending_lock:
                    self._pending.append((nt, repo, seen))

        if has_next and end_cursor:
            cont = ChildTask(task.child_type, task.parent_id, task.total_count,
                             task.parent_context, end_cursor)
            with self._pending_lock:
                self._pending.append((cont, repo, seen))

    def _fallback(self, task: ChildTask, repo: str, seen: UnifiedSeenTracker):
        with self._pending_lock:
            self._pending.append((task, repo, seen))

    def drain_pending(self) -> List[Tuple[ChildTask, str, UnifiedSeenTracker]]:
        with self._pending_lock:
            out = list(self._pending)
            self._pending.clear()
            return out

    def flush_and_wait(self):
        with self._lock:
            if self._flush_timer:
                self._flush_timer.cancel()
                self._flush_timer = None
            self._flush_all_locked()
        while True:
            with self._threads_lock:
                alive = [t for t in self._active_threads if t.is_alive()]
            if not alive:
                break
            time.sleep(0.3)

    def stop(self):
        self._stopped = True
        with self._lock:
            if self._flush_timer:
                self._flush_timer.cancel()
                self._flush_timer = None


# ===================== 6. GitHubFetcher =====================

class GitHubFetcher:
    def __init__(self, cfg: FetchConfig, tokens: List[str], logger: logging.Logger):
        self.cfg = cfg
        self.logger = logger
        self.token_provider = TokenProvider(tokens, cfg.rate_limit_cooldown, logger)
        self.rate_monitor = RateLimitMonitor(logger)

        self.session = requests.Session()
        adapter = HTTPAdapter(pool_connections=cfg.pool_connections,
                              pool_maxsize=cfg.pool_maxsize, max_retries=1)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)

        self.mongo_client = pymongo.MongoClient(cfg.mongo_uri, maxPoolSize=cfg.pool_maxsize)
        self.db = self.mongo_client[cfg.mongo_db]

        self.tx_progress = TransactionalProgressManager(self.db, logger)
        self.existence_checker = BatchExistenceChecker(self.db, logger)

        self._check_tx_support()
        self._ensure_indexes()

        self.batch_engine = BatchQueryEngine(
            cfg, logger, self.run_query, self.tx_progress, self.rate_monitor
        )

        self.root_executor = ThreadPoolExecutor(max_workers=cfg.root_workers, thread_name_prefix="Root")
        self.child_executor = ThreadPoolExecutor(max_workers=cfg.child_workers, thread_name_prefix="Child")

        self._stop_event = threading.Event()
        self._child_futures: Dict[str, Set[Future]] = {}
        self._child_lock = threading.Lock()

        signal.signal(signal.SIGINT, self._handle_sigint)

    def _check_tx_support(self):
        if not self.cfg.transaction_enabled:
            return
        try:
            with self.mongo_client.start_session() as s:
                with s.start_transaction():
                    self.db.command("ping", session=s)
        except Exception as e:
            self.cfg.transaction_enabled = False
            self.logger.warning(f"MongoDB Tx not supported, disabled. {e}")

    def _ensure_indexes(self):
        for col, idx in {
            "pull_requests": [("repo", 1), ("createdAt", 1)],
            "issues": [("repo", 1), ("createdAt", 1)],
            "reviews": [("pullRequestId", 1)],
            "review_comments": [("reviewId", 1)],
            "issue_comments": [("issueId", 1)],
        }.items():
            try:
                self.db[col].create_index(idx)
            except Exception as e:
                self.logger.debug(f"[Index] {col}: {e}")

    def _handle_sigint(self, sig, frame):
        self.logger.warning("Stopping...")
        self._stop_event.set()

    def run_query(self, query: str, variables: Dict) -> Dict:
        backoff = 1.0
        for attempt in range(self.cfg.max_retries + 1):
            if self._stop_event.is_set():
                raise KeyboardInterrupt()
            token = self.token_provider.get()
            headers = {"Authorization": f"Bearer {token}"}
            try:
                resp = self.session.post(
                    self.cfg.api_url, json={"query": query, "variables": variables},
                    headers=headers, timeout=self.cfg.request_timeout, proxies=self.cfg.proxies
                )
                self.rate_monitor.record()
                if resp.status_code == 200:
                    data = resp.json()
                    if "errors" in data:
                        err = str(data["errors"])
                        if "rate limit" in err.lower():
                            self.token_provider.cooldown(token, "Rate Limit")
                            raise RuntimeError("Rate Limit Hit")
                        if "NOT_FOUND" in err:
                            return {}
                        raise RuntimeError(f"GraphQL Error: {err[:200]}")
                    return data.get("data", {})
                if resp.status_code in (403, 429):
                    self.token_provider.cooldown(token, f"HTTP {resp.status_code}")
                    raise RuntimeError(f"HTTP {resp.status_code}")
                resp.raise_for_status()
            except (KeyboardInterrupt, SystemExit):
                raise
            except Exception as e:
                if attempt == self.cfg.max_retries:
                    raise
                self.logger.debug(f"[Query] Attempt {attempt+1} failed: {e}")
                time.sleep(backoff)
                backoff = min(backoff * 2, 10)
        return {}

    def _get_page_size(self, rtype: str, level: str = "root") -> int:
        if level == "root":
            return self.cfg.pr_page_size_max if rtype == "pull_request" else self.cfg.issue_page_size_max
        if level == "review":
            return self.cfg.review_page_size_max
        if level in ("review_comment", "issue_comment"):
            return self.cfg.comment_page_size_max
        return 50

    # ─── fetch_repo 入口 ───

    def fetch_repo(self, owner: str, name: str):
        repo = f"{owner}/{name}"
        self.logger.info(f"START: {repo}")

        seen = UnifiedSeenTracker(self.db, repo, self.logger, self.cfg.seen_cache_size)
        cp = MongoCheckpointStore(self.db, repo)
        trackers = {"pr": CrossBoundaryTracker(), "issue": CrossBoundaryTracker()}

        with self._child_lock:
            self._child_futures[repo] = set()

        self._recover_unfinished(repo, seen)

        futures = []
        if self.cfg.fetch_pull_requests:
            for d in ["ASC", "DESC"]:
                futures.append(self.root_executor.submit(
                    self._paginate_root, owner, name, "pull_request", d, cp, trackers["pr"], seen, repo
                ))
        if self.cfg.fetch_issues:
            for d in ["ASC", "DESC"]:
                futures.append(self.root_executor.submit(
                    self._paginate_root, owner, name, "issue", d, cp, trackers["issue"], seen, repo
                ))
        wait(futures)

        self._drain_batch_engine(repo, seen)
        self._wait_for_children(repo)
        self._verify_completeness(repo)

        with self._child_lock:
            self._child_futures.pop(repo, None)
        self.rate_monitor.log_stats()
        self.logger.info(f"DONE: {repo}")

    # ─── 批量引擎排空 ───

    def _drain_batch_engine(self, repo: str, seen: UnifiedSeenTracker):
        for round_num in range(200):
            self.batch_engine.flush_and_wait()
            time.sleep(0.5)

            pending = self.batch_engine.drain_pending()
            if not pending:
                break

            self.logger.info(f"[Drain] Round {round_num+1}: {len(pending)} pending")

            for task, trepo, tseen in pending:
                if self._stop_event.is_set():
                    return
                if trepo != repo:
                    continue
                if not self.batch_engine.enqueue(task, trepo, tseen):
                    self._submit_child_task_individual(task, trepo, tseen)

        # 最终一轮
        self.batch_engine.flush_and_wait()
        time.sleep(0.3)
        for task, trepo, tseen in self.batch_engine.drain_pending():
            if trepo == repo:
                self._submit_child_task_individual(task, trepo, tseen)

    def _submit_child_task_individual(self, task: ChildTask, repo: str, seen: UnifiedSeenTracker):
        ctx = task.parent_context
        if task.child_type == "review":
            self._submit_child(repo, self._fetch_reviews_tx,
                               ctx.get("prId", task.parent_id), task.total_count, seen, repo)
        elif task.child_type == "review_comment":
            self._submit_child(repo, self._fetch_review_comments_tx,
                               ctx.get("reviewId", task.parent_id),
                               ctx.get("prId", ""), task.total_count, seen, repo)
        elif task.child_type == "issue_comment":
            self._submit_child(repo, self._fetch_issue_comments_tx,
                               ctx.get("issueId", task.parent_id), task.total_count, seen, repo)

    # ─── Root 分页 ───

    def _paginate_root(self, owner, name, rtype, direction, cp, tracker, seen, repo):
        after = cp.get_cursor(rtype, direction)
        query = QUERY_PULLREQUESTS if rtype == "pull_request" else QUERY_ISSUES
        key = "pullRequests" if rtype == "pull_request" else "issues"
        ps = self._get_page_size(rtype, "root")
        pages = 0
        consec_dup = 0

        while not self._stop_event.is_set() and pages < self.cfg.max_pages_per_side:
            if self.cfg.enable_cross_stop and tracker.crossed:
                break
            try:
                data = self.run_query(query, {
                    "owner": owner, "name": name, "pageSize": ps,
                    "after": after, "dir": direction
                })
            except Exception as e:
                self.logger.error(f"Root Error [{rtype}-{direction}]: {e}")
                break

            conn = (data.get("repository") or {}).get(key, {})
            edges = conn.get("edges", [])
            if not edges:
                break

            ids = [e["node"]["id"] for e in edges if e.get("node")]
            existing = set()
            if self.cfg.enable_batch_existence_check:
                existing = self.existence_checker.check_existing(ids, rtype)
                if existing:
                    self.rate_monitor.record_saved(len(existing))

            bulk_ops = []
            child_tasks = []
            created_vals = []

            for e in edges:
                node = e.get("node")
                if not node:
                    continue
                oid = node["id"]
                created_vals.append(node.get("createdAt", ""))
                if oid in existing or not seen.mark_seen(oid):
                    continue

                item = copy.deepcopy(node)
                item.update({"_id": oid, "type": rtype, "repo": repo, "_fetched_at": time.time()})

                ck = "reviews" if rtype == "pull_request" else "comments"
                cc = (node.get(ck) or {}).get("totalCount", 0)
                item["childCount"] = cc
                bulk_ops.append(UpdateOne({"_id": oid}, {"$set": item}, upsert=True))

                if cc > 0:
                    if rtype == "pull_request":
                        child_tasks.append(ChildTask("review", oid, cc, {"prId": oid}, None))
                    else:
                        child_tasks.append(ChildTask("issue_comment", oid, cc, {"issueId": oid}, None))

            if bulk_ops:
                try:
                    self.db[f"{rtype}s"].bulk_write(bulk_ops, ordered=False)
                except BulkWriteError as bwe:
                    self.logger.debug(f"[BulkWrite] {bwe.details.get('writeErrors', [])[:3]}")

            for ct in child_tasks:
                if not self.batch_engine.enqueue(ct, repo, seen):
                    self._submit_child_task_individual(ct, repo, seen)

            dr = (len(edges) - len(bulk_ops)) / len(edges) if edges else 0
            if self.cfg.enable_smart_early_stop and dr >= self.cfg.high_duplicate_threshold:
                consec_dup += 1
                if consec_dup >= self.cfg.consecutive_high_dup_pages:
                    self.logger.info(f"[{rtype}-{direction}] Early stop (dup)")
                    break
            else:
                consec_dup = 0

            tracker.update(direction, [x for x in created_vals if x])
            pi = conn.get("pageInfo", {})
            if not pi.get("hasNextPage"):
                break
            after = pi.get("endCursor")
            pages += 1
            cp.set_cursor(rtype, direction, after, pages)

    # ─── 单任务回退（事务） ───

    def _fetch_reviews_tx(self, pr_id, total, seen, repo):
        self._generic_child_fetch(
            repo, pr_id, "review", QUERY_REVIEWS_ONLY, "reviews", total, seen,
            process_fn=lambda n: {
                "pullRequestId": pr_id,
                "commentCount": (n.get("comments") or {}).get("totalCount", 0)
            },
            next_task_fn=lambda item: (
                self._fetch_review_comments_tx, item["_id"], pr_id, item.get("commentCount", 0)
            ) if item.get("commentCount", 0) > 0 else None,
            parent_context={"prId": pr_id}
        )

    def _fetch_review_comments_tx(self, review_id, pr_id, total, seen, repo):
        self._generic_child_fetch(
            repo, review_id, "review_comment", QUERY_REVIEW_COMMENTS_PAGE, "comments", total, seen,
            process_fn=lambda n: {"reviewId": review_id, "pullRequestId": pr_id},
            is_nested=True,
            parent_context={"reviewId": review_id, "prId": pr_id}
        )

    def _fetch_issue_comments_tx(self, issue_id, total, seen, repo):
        self._generic_child_fetch(
            repo, issue_id, "issue_comment", QUERY_ISSUE_COMMENTS_PAGE, "comments", total, seen,
            process_fn=lambda n: {"issueId": issue_id},
            parent_context={"issueId": issue_id}
        )

    def _generic_child_fetch(self, repo, pid, ctype, query, qkey, total, seen,
                             process_fn, next_task_fn=None, is_nested=False,
                             parent_context=None):
        if self.tx_progress.should_skip(repo, pid, ctype, total):
            return

        after = self.tx_progress.get_resume_cursor(repo, pid, ctype)
        var_key = {"review_comment": "reviewId", "issue_comment": "issueId"}.get(ctype, "prId")
        ps = self._get_page_size(ctype, level=ctype)
        retry = 0

        while not self._stop_event.is_set():
            prog = self.tx_progress.get_progress(repo, pid, ctype)
            fetched = prog.get("fetchedCount", 0) if prog else 0
            if total > 0 and fetched >= total:
                break

            try:
                data = self.run_query(query, {var_key: pid, "pageSize": ps, "after": after})
            except Exception as e:
                self.logger.error(f"[Child] {ctype}/{pid}: {e}")
                break

            root_node = data.get("node", {})
            if not root_node:
                break

            conn = self._extract_connection(root_node, qkey, ctype, is_nested)
            if conn is None:
                break

            edges = conn.get("edges", [])
            if not edges:
                break

            batch = []
            next_tasks = []
            for e in edges:
                node = e.get("node")
                if not node:
                    continue
                oid = node["id"]
                if not seen.mark_seen(oid):
                    continue
                item = copy.deepcopy(node)
                item.update({"_id": oid, "type": ctype, "repo": repo, "_fetched_at": time.time()})
                item.update(process_fn(node))
                batch.append(item)
                if next_task_fn:
                    t = next_task_fn(item)
                    if t:
                        next_tasks.append(t)

            pi = conn.get("pageInfo", {})
            has_next = pi.get("hasNextPage", False)
            end_cursor = pi.get("endCursor")

            success = False
            if self.cfg.transaction_enabled:
                try:
                    with self.mongo_client.start_session() as s:
                        with s.start_transaction():
                            success = self.tx_progress.save_batch_with_transaction(
                                s, repo, pid, ctype, total, batch, after, end_cursor,
                                has_next, parent_context
                            )
                            if not success:
                                s.abort_transaction()
                                self.rate_monitor.record_rollback()
                                retry += 1
                                if retry > 2:
                                    self.tx_progress.reset_progress(repo, pid, ctype)
                                    retry = 0
                                    after = None
                                    continue
                                time.sleep(1)
                                continue
                except Exception as e:
                    self.logger.error(f"[Tx] {ctype}/{pid}: {e}")
                    self.rate_monitor.record_rollback()
                    retry += 1
                    if retry > 2:
                        self.tx_progress.reset_progress(repo, pid, ctype)
                        retry = 0
                        after = None
                    time.sleep(1)
                    continue
            else:
                self.tx_progress.save_batch_with_transaction(
                    None, repo, pid, ctype, total, batch, after, end_cursor,
                    has_next, parent_context
                )
                success = True

            if success:
                for t in next_tasks:
                    self._submit_child(repo, t[0], *t[1:], seen, repo)

            if not has_next:
                break
            after = end_cursor
            retry = 0

    @staticmethod
    def _extract_connection(root_node: Dict, qkey: str, ctype: str, is_nested: bool) -> Optional[Dict]:
        if is_nested:
            c = root_node.get(qkey)
            return c if c and "edges" in c else None
        if ctype == "review":
            c = root_node.get("reviews")
            return c if c and "edges" in c else None
        c = root_node.get(qkey)
        return c if c and "edges" in c else None

    # ─── 线程管理 ───

    def _submit_child(self, repo: str, func, *args):
        try:
            fut = self.child_executor.submit(func, *args)
            with self._child_lock:
                self._child_futures.setdefault(repo, set()).add(fut)
            fut.add_done_callback(lambda f: self._remove_child_future(repo, f))
        except Exception as e:
            self.logger.debug(f"[Submit] Failed: {e}")

    def _remove_child_future(self, repo: str, future: Future):
        with self._child_lock:
            s = self._child_futures.get(repo)
            if s is not None:
                s.discard(future)

    def _wait_for_children(self, repo: str):
        self.logger.info(f"Waiting children of {repo}...")
        while True:
            with self._child_lock:
                n = len(self._child_futures.get(repo, set()))
            if n == 0:
                break
            self.logger.info(f"[{repo}] Pending: {n}")
            time.sleep(3)
            if self._stop_event.is_set():
                break

    # ─── 恢复 ───

    def _recover_unfinished(self, repo: str, seen: UnifiedSeenTracker):
        self.logger.info(f"[{repo}] Recovery check...")
        cur = self.db["transaction_progress"].find({"repo": repo, "status": "in_progress"})
        recovered = skipped = 0
        for doc in cur:
            pid, ctype, total = doc["parentId"], doc["childType"], doc["totalCount"]
            ctx = doc.get("parentContext", {})
            if ctype == "review":
                self._submit_child(repo, self._fetch_reviews_tx,
                                   ctx.get("prId", pid), total, seen, repo)
                recovered += 1
            elif ctype == "issue_comment":
                self._submit_child(repo, self._fetch_issue_comments_tx,
                                   ctx.get("issueId", pid), total, seen, repo)
                recovered += 1
            elif ctype == "review_comment":
                pr_id = ctx.get("prId")
                if pr_id is None:
                    self.logger.warning(f"[Recovery] review_comment {pid}: no prId, reset")
                    self.tx_progress.reset_progress(repo, pid, ctype)
                    skipped += 1
                    continue
                self._submit_child(repo, self._fetch_review_comments_tx,
                                   ctx.get("reviewId", pid), pr_id, total, seen, repo)
                recovered += 1
            else:
                self.logger.warning(f"[Recovery] Unknown type: {ctype}")
                skipped += 1
        self.logger.info(f"[{repo}] Recovery: {recovered} resumed, {skipped} skipped")

    # ─── 校验 ───

    def _verify_completeness(self, repo: str):
        self.logger.info(f"Verifying {repo}...")
        cur = self.db["pull_requests"].find(
            {"repo": repo, "childCount": {"$gt": 0}},
            {"_id": 1, "number": 1, "childCount": 1}
        ).limit(100)
        errs = []
        for pr in cur:
            expected = pr.get("childCount", 0)
            actual = self.db["reviews"].count_documents({"pullRequestId": pr["_id"]})
            if actual < expected:
                errs.append(f"PR#{pr.get('number','?')}: exp={expected}, act={actual}")
        if errs:
            self.logger.error(f"[{repo}] Integrity({len(errs)}): {errs[:5]}")
        else:
            self.logger.info(f"[{repo}] Integrity OK")

    def shutdown(self):
        self._stop_event.set()
        self.batch_engine.stop()
        self.root_executor.shutdown(wait=False)
        self.child_executor.shutdown(wait=True)
        self.mongo_client.close()


# ===================== 7. 入口 =====================

def main():
    yaml_path = "../resource/config.yaml"
    try:
        with open(yaml_path, "r", encoding="utf-8") as f:
            ycfg = yaml.safe_load(f)
        tokens = ycfg.get("github_api", {}).get("GITHUB_TOKENS", [])
    except Exception as e:
        print(f"Warning: config load failed: {e}")
        tokens = []

    if not tokens:
        env_t = os.getenv("GITHUB_TOKENS")
        if env_t:
            tokens = env_t.split(",")
    if not tokens:
        print("错误: 未配置 GitHub Tokens")
        sys.exit(1)

    cfg = FetchConfig()
    logger = setup_logger(cfg.verbose)
    fetcher = GitHubFetcher(cfg, [t.strip() for t in tokens if t.strip()], logger)
    repos = []
    try:
        repos_df = pd.read_csv("../resource/repo_by_stars_1.csv")
        repos_df = repos_df[100:200]
        repos = repos_df['fullname'].tolist()
    except Exception as e:
        logger.warning(f"Repo list load failed: {e}, using defaults")
        # repos = ["angular/angular.js", "facebook/react"]
    # repos = [
    #     # "angular/angular.js",
    #     # "facebook/react",
    #     "scikit-learn/scikit-learn",
    #     "huggingface/transformers",
    #     "apache/echarts",
    #     "tldr-pages/tldr",
    #     "RasaHQ/rasa"
    # ]
    try:
        for repo in repos:
            if fetcher._stop_event.is_set():
                break
            parts = repo.split("/")
            if len(parts) != 2:
                logger.warning(f"Invalid repo: {repo}, skip")
                continue
            fetcher.fetch_repo(parts[0], parts[1])
    except KeyboardInterrupt:
        logger.warning("Interrupted by user.")
    finally:
        fetcher.shutdown()


if __name__ == "__main__":
    main()