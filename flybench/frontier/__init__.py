"""Open-ended unsaturatable CPU program-synthesis tasks for flybench v3."""

from __future__ import annotations

from flybench.frontier.byte_codec import ByteCodecTask
from flybench.frontier.capset_priority import CapSetPriorityTask
from flybench.frontier.chaos_forecast import ChaosForecastTask
from flybench.frontier.online_binpack import OnlineBinPackTask
from flybench.frontier.tsp_large import TspLargeTask
from flybench.tasks.base import BaseTask


def frontier_tasks() -> list[BaseTask]:
    return [
        # 3 Meta-Dev open-ended program synthesis tasks
        OnlineBinPackTask(),
        ByteCodecTask(),
        ChaosForecastTask(),
        # 2 Unseen Meta-Holdout open-ended program synthesis tasks
        CapSetPriorityTask(),
        TspLargeTask(),
    ]
