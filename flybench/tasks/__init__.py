"""Registry of all 10 fruit-fly CPU benchmark tasks (v2)."""

from __future__ import annotations

from flybench.tasks.base import BaseTask
from flybench.tasks.cache_evict import CacheEvictTask
from flybench.tasks.code_retrieve import CodeRetrieveTask
from flybench.tasks.html_extract import HtmlExtractTask
from flybench.tasks.job_schedule import JobScheduleTask
from flybench.tasks.log_anomaly import LogAnomalyTask
from flybench.tasks.micro_compress import MicroCompressTask
from flybench.tasks.prompt_guard import PromptGuardTask
from flybench.tasks.route_pack import RoutePackTask
from flybench.tasks.symbolic_law import SymbolicLawTask
from flybench.tasks.vec_quant import VecQuantTask


def all_tasks() -> list[BaseTask]:
    return [
        # Meta-Dev (6 tasks visible for evolving search_strategy.py)
        PromptGuardTask(),
        MicroCompressTask(),
        CodeRetrieveTask(),
        SymbolicLawTask(),
        CacheEvictTask(),
        LogAnomalyTask(),
        # Meta-Holdout (4 unseen tasks auditing meta-generalization)
        HtmlExtractTask(),
        JobScheduleTask(),
        RoutePackTask(),
        VecQuantTask(),
    ]
