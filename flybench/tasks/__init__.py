"""Registry of all 6 fruit-fly CPU benchmark tasks."""

from __future__ import annotations

from flybench.tasks.base import BaseTask
from flybench.tasks.code_retrieve import CodeRetrieveTask
from flybench.tasks.html_extract import HtmlExtractTask
from flybench.tasks.job_schedule import JobScheduleTask
from flybench.tasks.micro_compress import MicroCompressTask
from flybench.tasks.prompt_guard import PromptGuardTask
from flybench.tasks.symbolic_law import SymbolicLawTask


def all_tasks() -> list[BaseTask]:
    return [
        # Meta-Dev (4 tasks visible for hill-climbing search_strategy.py)
        PromptGuardTask(),
        MicroCompressTask(),
        CodeRetrieveTask(),
        SymbolicLawTask(),
        # Meta-Holdout (2 unseen tasks auditing meta-generalization)
        HtmlExtractTask(),
        JobScheduleTask(),
    ]
