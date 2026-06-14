"""Analysis Executor Agent entry point."""

from __future__ import annotations

from graph_data_analysis.analysis_executor.evidence import ExecutionEvidenceWriter
from graph_data_analysis.analysis_executor.failure import ExecutionFailureDiagnoser, RuleBasedExecutionFailureDiagnoser
from graph_data_analysis.analysis_executor.graph import build_analysis_executor_graph
from graph_data_analysis.analysis_executor.operations import StepOperationExecutor
from graph_data_analysis.analysis_executor.types import AnalysisExecutorConfig
from graph_data_analysis.analysis_executor.validator import StepResultValidator
from graph_data_analysis.dataset_intelligence.loader import FileLoader
from graph_data_analysis.schemas.dataset import DatasetIntelligenceOutput, EvidenceItem
from graph_data_analysis.schemas.execution import AnalysisExecutionOutput, ExecutionStatus
from graph_data_analysis.schemas.planning import AnalysisPlan


class AnalysisExecutorAgent:
    """Execute a validated analysis plan with deterministic pandas operations."""

    def __init__(
        self,
        *,
        config: AnalysisExecutorConfig | None = None,
        operation_executor: StepOperationExecutor | None = None,
        result_validator: StepResultValidator | None = None,
        evidence_writer: ExecutionEvidenceWriter | None = None,
        failure_diagnoser: ExecutionFailureDiagnoser | None = None,
        prefer_langgraph: bool = True,
    ) -> None:
        self.config = config or AnalysisExecutorConfig()
        self.operation_executor = operation_executor or StepOperationExecutor(self.config)
        self.result_validator = result_validator or StepResultValidator(self.config)
        self.evidence_writer = evidence_writer or ExecutionEvidenceWriter()
        self.failure_diagnoser = failure_diagnoser or RuleBasedExecutionFailureDiagnoser()
        self.prefer_langgraph = prefer_langgraph

    @classmethod
    def from_llm(
        cls,
        llm,
        *,
        config: AnalysisExecutorConfig | None = None,
    ) -> "AnalysisExecutorAgent":
        """Create an executor with LLM-backed failure diagnosis only."""

        from graph_data_analysis.analysis_executor.failure import PromptedExecutionFailureDiagnoser
        from llm.prompts import load_prompt_template

        return cls(
            config=config,
            failure_diagnoser=PromptedExecutionFailureDiagnoser(
                llm,
                load_prompt_template("execution_failure_diagnosis.md"),
            ),
        )

    @classmethod
    def from_env(
        cls,
        *,
        env_file: str | None = None,
        config: AnalysisExecutorConfig | None = None,
    ) -> "AnalysisExecutorAgent":
        """Create an executor from shared config for optional failure diagnosis."""

        from llm.config import load_llm_config
        from llm.factory import create_chat_model

        model = create_chat_model(load_llm_config(env_file))
        if model is None:
            return cls(config=config)
        return cls.from_llm(model, config=config)

    def run(
        self,
        *,
        dataset_path: str,
        dataset_intelligence: DatasetIntelligenceOutput,
        analysis_plan: AnalysisPlan,
        sheet_name: str | None = None,
        evidence_ledger: list[EvidenceItem] | None = None,
    ) -> AnalysisExecutionOutput:
        if self.prefer_langgraph:
            try:
                graph = build_analysis_executor_graph(
                    config=self.config,
                    operation_executor=self.operation_executor,
                    result_validator=self.result_validator,
                    evidence_writer=self.evidence_writer,
                )
                result = graph.invoke(
                    {
                        "dataset_path": dataset_path,
                        "sheet_name": sheet_name,
                        "dataset_intelligence": dataset_intelligence,
                        "analysis_plan": analysis_plan,
                        "step_results": [],
                        "new_evidence": [],
                        "errors": [],
                        "warnings": [],
                    }
                )
                return self._attach_failure_report(
                    result["execution_output"],
                    analysis_plan=analysis_plan,
                    dataset_intelligence=dataset_intelligence,
                )
            except ImportError:
                pass
        return self._run_sequential(
            dataset_path=dataset_path,
            dataset_intelligence=dataset_intelligence,
            analysis_plan=analysis_plan,
            sheet_name=sheet_name,
            evidence_ledger=evidence_ledger,
        )

    def _run_sequential(
        self,
        *,
        dataset_path: str,
        dataset_intelligence: DatasetIntelligenceOutput,
        analysis_plan: AnalysisPlan,
        sheet_name: str | None,
        evidence_ledger: list[EvidenceItem] | None = None,
    ) -> AnalysisExecutionOutput:
        del evidence_ledger
        loader = FileLoader()
        try:
            loaded = loader.load(
                dataset_path,
                dataset_id=dataset_intelligence.dataset_id,
                sheet_name=sheet_name,
            )
        except Exception as exc:
            return self._attach_failure_report(
                self._failed_output(analysis_plan, errors=[f"Failed to load dataset for execution: {exc}"]),
                analysis_plan=analysis_plan,
                dataset_intelligence=dataset_intelligence,
            )

        if not loaded.ingestion_report.success:
            return self._attach_failure_report(
                self._failed_output(analysis_plan, errors=loaded.ingestion_report.errors),
                analysis_plan=analysis_plan,
                dataset_intelligence=dataset_intelligence,
            )
        if not analysis_plan.validation.is_valid:
            return self._attach_failure_report(
                self._failed_output(
                    analysis_plan,
                    errors=["Analysis plan is not valid and cannot be executed."],
                ),
                analysis_plan=analysis_plan,
                dataset_intelligence=dataset_intelligence,
            )

        step_results = []
        new_evidence = []
        errors: list[str] = []
        warnings: list[str] = []
        for step in analysis_plan.steps:
            step_result = self.operation_executor.execute(loaded.dataframe, step)
            validation = self.result_validator.validate(step_result)
            step_result = step_result.model_copy(update={"validation": validation})
            warnings.extend(step_result.warnings)
            if not validation.is_valid:
                step_errors = [
                    issue.message
                    for issue in validation.issues
                ] or step_result.errors
                errors.extend(step_errors)
                step_results.append(step_result)
                if self.config.stop_on_step_failure:
                    break
                continue

            evidence = self.evidence_writer.write(
                plan=analysis_plan,
                step=step,
                step_result=step_result,
            )
            step_result = step_result.model_copy(update={"evidence_id": evidence.evidence_id})
            step_results.append(step_result)
            new_evidence.append(evidence)

        output = AnalysisExecutionOutput(
            execution_id=self._execution_id(analysis_plan),
            plan_id=analysis_plan.plan_id,
            status=self._status(step_results, len(analysis_plan.steps)),
            step_results=step_results,
            new_evidence=new_evidence,
            errors=errors,
            warnings=warnings,
        )
        return self._attach_failure_report(
            output,
            analysis_plan=analysis_plan,
            dataset_intelligence=dataset_intelligence,
        )

    def _failed_output(self, analysis_plan: AnalysisPlan, *, errors: list[str]) -> AnalysisExecutionOutput:
        return AnalysisExecutionOutput(
            execution_id=self._execution_id(analysis_plan),
            plan_id=analysis_plan.plan_id,
            status=ExecutionStatus.FAILED,
            errors=errors,
        )

    def _attach_failure_report(
        self,
        output: AnalysisExecutionOutput,
        *,
        analysis_plan: AnalysisPlan,
        dataset_intelligence: DatasetIntelligenceOutput,
    ) -> AnalysisExecutionOutput:
        if output.status != ExecutionStatus.FAILED:
            return output
        if output.failure_report is not None:
            return output
        failure_report = self.failure_diagnoser.diagnose(
            execution_output=output,
            analysis_plan=analysis_plan,
            dataset_intelligence=dataset_intelligence,
        )
        return output.model_copy(update={"failure_report": failure_report})

    def _status(self, step_results, expected_step_count: int) -> ExecutionStatus:
        if not step_results:
            return ExecutionStatus.FAILED
        successful_count = sum(1 for result in step_results if result.validation and result.validation.is_valid)
        if successful_count == expected_step_count:
            return ExecutionStatus.SUCCESS
        if successful_count > 0:
            return ExecutionStatus.PARTIAL_SUCCESS
        return ExecutionStatus.FAILED

    def _execution_id(self, analysis_plan: AnalysisPlan) -> str:
        return f"exec_{analysis_plan.plan_id}_001"
