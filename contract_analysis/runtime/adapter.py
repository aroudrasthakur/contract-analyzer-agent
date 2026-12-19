"""Graph-facing adapter for the single review agent."""

from __future__ import annotations

from contract_analysis.agents.reviewer import ReviewAgent
from contract_analysis.runtime.context import ReviewRuntime
from contract_analysis.tools.executor import ReviewToolExecutor


class ReviewRuntimeAdapter:
    """Graph-facing adapter for the single review agent. No budget enforcement."""

    def __init__(self, runtime: ReviewRuntime) -> None:
        self._runtime = runtime
        self.review_agent = ReviewAgent(
            runtime.review_model,
            model_name=runtime.settings.contract_analysis_model,
            instrumentation=runtime.instrumentation,
        )
        self.tool_executor = runtime.tool_executor or ReviewToolExecutor(
            instrumentation=runtime.instrumentation
        )

    @property
    def runtime(self) -> ReviewRuntime:
        return self._runtime

    @property
    def settings(self):
        return self._runtime.settings

    @property
    def instrumentation(self):
        return self._runtime.instrumentation

    @property
    def recursion_limit(self) -> int:
        return self._runtime.recursion_limit
