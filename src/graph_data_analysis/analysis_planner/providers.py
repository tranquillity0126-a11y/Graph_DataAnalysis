"""LLM-backed and deterministic providers for planning nodes."""

from __future__ import annotations

import json
import re
from typing import Any, Protocol

from graph_data_analysis.analysis_planner.context import build_planner_context
from graph_data_analysis.analysis_planner.types import AnalysisPlannerConfig
from graph_data_analysis.schemas.common import EvidenceType
from graph_data_analysis.schemas.dataset import ColumnContext, DatasetIntelligenceOutput
from graph_data_analysis.schemas.planning import (
    AnalysisPlanStep,
    AnalysisType,
    DraftAnalysisPlan,
    FilterCondition,
    IntentFieldSelection,
    PlanOperation,
    PlanValidationIssue,
)
from graph_data_analysis.tools.registry import get_tool_by_name, render_tool_registry_json


class IntentSelectionProvider(Protocol):
    """Provider interface for intent and field selection."""

    def select(
        self,
        user_question: str,
        dataset_intelligence: DatasetIntelligenceOutput,
    ) -> IntentFieldSelection:
        """Return interpreted intent and selected fields."""


class PlanGenerationProvider(Protocol):
    """Provider interface for draft plan generation."""

    def generate(
        self,
        intent_selection: IntentFieldSelection,
        dataset_intelligence: DatasetIntelligenceOutput,
        validation_errors: list[PlanValidationIssue] | None = None,
        attempt: int = 1,
    ) -> DraftAnalysisPlan:
        """Return a candidate executable plan."""


class HeuristicIntentSelectionProvider:
    """Deterministic fallback used when no LLM is injected or an LLM call fails."""

    FIELD_ALIASES = {
        "views": ["播放量", "观看量", "浏览量", "热度", "view", "views", "viewership"],
        "rating": ["评分", "打分", "分数", "口碑", "rating", "score"],
        "critic": ["媒体评分", "影评人评分", "critic"],
        "popularity": ["人气", "流行度", "排名", "popularity", "rank"],
        "revenue": ["收入", "营收", "票房", "revenue"],
        "budget": ["预算", "成本", "budget", "cost"],
        "episodes": ["集数", "剧集", "episodes", "episode"],
        "duration": ["时长", "分钟", "minutes", "duration"],
        "year": ["年份", "年度", "year"],
        "date": ["日期", "时间", "date", "time"],
        "title": ["标题", "名称", "动漫", "动画", "番剧", "作品", "title", "name", "anime"],
        "genre": ["类型", "类别", "题材", "genre", "category"],
        "country": ["国家", "地区", "country", "region"],
        "season": ["季度", "季节", "season"],
    }
    METRIC_CONCEPTS = {
        "views": {"views", "view", "viewership", "watch", "play"},
        "rating": {"rating", "score"},
        "critic": {"critic"},
        "popularity": {"popularity", "rank"},
        "revenue": {"revenue", "income"},
        "budget": {"budget", "cost"},
        "episodes": {"episodes", "episode"},
        "duration": {"minutes", "duration"},
    }
    RELATIONSHIP_HINTS = ["关系", "相关", "关联", "有没有关", "是否有关", "correlation", "relationship"]
    TIME_HINTS = ["趋势", "变化", "随着", "随", "时间", "年份", "日期", "年度", "trend", "over time", "year"]
    GROUP_HINTS = ["分组", "对比", "不同", "按", "各个", "每个", "类别", "类型", "地区", "国家", "by ", "group"]
    RANKING_HINTS = ["排名", "排行", "前", "后", "最高", "最低", "top", "bottom", "rank"]
    BAR_HINTS = ["柱状图", "条形图", "bar chart", "bar"]
    LINE_HINTS = ["折线图", "趋势图", "line chart", "line"]
    CHART_HINTS = ["图", "图表", "可视化", "chart", "plot", *BAR_HINTS, *LINE_HINTS]

    def __init__(self, config: AnalysisPlannerConfig | None = None) -> None:
        self.config = config or AnalysisPlannerConfig()

    def select(
        self,
        user_question: str,
        dataset_intelligence: DatasetIntelligenceOutput,
    ) -> IntentFieldSelection:
        question = user_question.strip()
        lowered = question.lower()
        constraints = dataset_intelligence.analysis_constraints
        quality_report = dataset_intelligence.quality_report
        metrics = list(constraints.allowed_metrics if constraints else [])
        dimensions = list(constraints.allowed_dimensions if constraints else [])
        time_fields = list(constraints.allowed_time_columns if constraints else [])
        contexts = {column.name: column for column in dataset_intelligence.column_context}

        analysis_type = self._infer_type(lowered)
        selected_metrics = self._select_metrics(lowered, metrics, contexts, analysis_type)
        selected_time_fields = self._select_time_fields(lowered, time_fields, contexts, analysis_type)
        label_fields = self._label_fields(dimensions, contexts, lowered)
        selected_dimensions = self._select_dimensions(lowered, dimensions, contexts, analysis_type, label_fields)
        filters = self._select_filters(lowered, dataset_intelligence, dimensions)

        if analysis_type == AnalysisType.RELATIONSHIP:
            selected_dimensions = []
            if len(selected_metrics) < 2:
                selected_metrics = metrics[:2]
        if analysis_type == AnalysisType.TIME_TREND:
            selected_dimensions = self._time_series_dimensions(lowered, selected_dimensions, label_fields)
            if not selected_time_fields and time_fields:
                selected_time_fields = time_fields[:1]
            if not selected_metrics and metrics:
                selected_metrics = metrics[:1]
        if analysis_type == AnalysisType.VISUALIZATION:
            if not selected_dimensions:
                selected_dimensions = label_fields or dimensions[:1]
            if not selected_metrics and metrics:
                selected_metrics = metrics[:1]
        if analysis_type == AnalysisType.RANKING:
            selected_dimensions = label_fields or selected_dimensions
            if not selected_metrics and metrics:
                selected_metrics = metrics[:1]
        if analysis_type in {AnalysisType.OVERVIEW, AnalysisType.DISTRIBUTION} and not selected_metrics:
            selected_metrics = metrics[: self.config.max_selected_metrics]

        selected_fields = set(selected_metrics + selected_dimensions + selected_time_fields)
        quality_risks = [
            issue.evidence
            for issue in (quality_report.issues if quality_report else [])
            if issue.column in selected_fields
        ][:8]
        chart_type = self._chart_type(lowered, analysis_type)
        limit = self._limit(lowered)
        sort_order = self._sort_order(lowered)
        if analysis_type == AnalysisType.VISUALIZATION and limit is None:
            limit = 10
        if analysis_type in {AnalysisType.VISUALIZATION, AnalysisType.RANKING} and sort_order is None:
            sort_order = "desc"

        return IntentFieldSelection(
            analysis_goal=question or "生成数据概览分析",
            analysis_type=analysis_type,
            operation_hint=self._operation_hint(analysis_type, chart_type),
            user_intent_summary=self._summary(analysis_type, question),
            primary_metrics=selected_metrics[: self.config.max_selected_metrics],
            secondary_metrics=[
                metric for metric in metrics if metric not in selected_metrics
            ][: self.config.max_selected_metrics],
            dimensions=selected_dimensions[: self.config.max_selected_dimensions],
            time_fields=selected_time_fields[: self.config.max_selected_time_fields],
            label_fields=label_fields[:2],
            filters=filters,
            chart_type=chart_type,
            limit=limit,
            sort_order=sort_order,
            quality_risks=quality_risks,
            reasoning="LLM 不可用时的关键词、字段名、字段画像和能力矩阵匹配结果。",
        )

    def _infer_type(self, question: str) -> AnalysisType:
        if any(token in question for token in self.LINE_HINTS):
            return AnalysisType.TIME_TREND
        if any(token in question for token in self.RELATIONSHIP_HINTS):
            return AnalysisType.RELATIONSHIP
        if any(token in question for token in self.CHART_HINTS):
            if any(token in question for token in self.TIME_HINTS):
                return AnalysisType.TIME_TREND
            return AnalysisType.VISUALIZATION
        if any(token in question for token in self.TIME_HINTS):
            return AnalysisType.TIME_TREND
        if any(token in question for token in self.RANKING_HINTS):
            return AnalysisType.RANKING
        if any(token in question for token in self.GROUP_HINTS):
            return AnalysisType.GROUP_COMPARISON
        if any(token in question for token in ["分布", "集中", "distribution"]):
            return AnalysisType.DISTRIBUTION
        if any(token in question for token in ["质量", "缺失", "异常", "quality", "missing"]):
            return AnalysisType.DATA_QUALITY
        return AnalysisType.OVERVIEW

    def _select_metrics(
        self,
        question: str,
        metrics: list[str],
        contexts: dict[str, ColumnContext],
        analysis_type: AnalysisType,
    ) -> list[str]:
        concept_metrics = self._select_distinct_concept_metrics(question, metrics)
        scored = [
            (metric, self._field_score(metric, question, contexts.get(metric)))
            for metric in metrics
        ]
        selected = [metric for metric, score in sorted(scored, key=lambda item: item[1], reverse=True) if score > 0]
        merged = list(dict.fromkeys([*concept_metrics, *selected]))
        if analysis_type == AnalysisType.RELATIONSHIP and len(merged) >= 2:
            return merged[:2]
        return merged or metrics[: self.config.max_selected_metrics]

    def _select_distinct_concept_metrics(self, question: str, metrics: list[str]) -> list[str]:
        selected: list[str] = []
        used_concepts: set[str] = set()
        concept_positions: list[tuple[int, str]] = []
        for concept, aliases in self.FIELD_ALIASES.items():
            if concept not in self.METRIC_CONCEPTS:
                continue
            positions = [
                question.find(alias.lower())
                for alias in aliases
                if alias.lower() in question
            ]
            if positions:
                concept_positions.append((min(positions), concept))
        for _, concept in sorted(concept_positions):
            tokens = self.METRIC_CONCEPTS[concept]
            for metric in metrics:
                field_tokens = set(self._tokens(metric))
                if field_tokens.intersection(tokens) and concept not in used_concepts:
                    selected.append(metric)
                    used_concepts.add(concept)
                    break
        return selected

    def _select_dimensions(
        self,
        question: str,
        dimensions: list[str],
        contexts: dict[str, ColumnContext],
        analysis_type: AnalysisType,
        label_fields: list[str],
    ) -> list[str]:
        scored = [
            (dimension, self._field_score(dimension, question, contexts.get(dimension)))
            for dimension in dimensions
        ]
        selected = [field for field, score in sorted(scored, key=lambda item: item[1], reverse=True) if score > 0]
        if analysis_type in {AnalysisType.VISUALIZATION, AnalysisType.RANKING}:
            return selected or label_fields or dimensions[:1]
        if analysis_type == AnalysisType.GROUP_COMPARISON:
            return selected or [field for field in dimensions if field not in label_fields][:1] or label_fields[:1]
        return selected

    def _select_time_fields(
        self,
        question: str,
        time_fields: list[str],
        contexts: dict[str, ColumnContext],
        analysis_type: AnalysisType,
    ) -> list[str]:
        if analysis_type != AnalysisType.TIME_TREND and not any(token in question for token in self.TIME_HINTS):
            return []
        scored = [
            (field, self._field_score(field, question, contexts.get(field)))
            for field in time_fields
        ]
        selected = [field for field, score in sorted(scored, key=lambda item: item[1], reverse=True) if score > 0]
        if selected:
            return selected
        year_fields = [field for field in time_fields if "year" in field.lower()]
        return year_fields[:1] or time_fields[:1]

    def _label_fields(
        self,
        dimensions: list[str],
        contexts: dict[str, ColumnContext],
        question: str,
    ) -> list[str]:
        preferred: list[str] = []
        for field in dimensions:
            context = contexts.get(field)
            tokens = set(self._tokens(field))
            if tokens.intersection({"title", "name", "anime"}) or (context and "can_be_label" in context.capability_flags):
                preferred.append(field)
        if "动漫" in question or "动画" in question or "作品" in question:
            return preferred or dimensions[:1]
        return preferred[:2]

    def _time_series_dimensions(
        self,
        question: str,
        selected_dimensions: list[str],
        label_fields: list[str],
    ) -> list[str]:
        if any(token in question for token in ["各个", "每个", "分别", "动漫", "作品", "title", "name"]):
            return label_fields[:1] or selected_dimensions[:1]
        return selected_dimensions[:1]

    def _select_filters(
        self,
        question: str,
        dataset_intelligence: DatasetIntelligenceOutput,
        dimensions: list[str],
    ) -> list[str]:
        context_pack = dataset_intelligence.context_pack
        if not context_pack:
            return []
        allowed_dimensions = set(dimensions)
        candidates: list[tuple[int, str, str]] = []
        for row in context_pack.sample_rows:
            for field, value in row.items():
                if field not in allowed_dimensions or not isinstance(value, str):
                    continue
                text = value.strip()
                if len(text) >= 2 and text.lower() in question:
                    candidates.append((len(text), field, text))
        candidates.sort(reverse=True)
        filters: list[str] = []
        used_fields: set[str] = set()
        for _, field, value in candidates:
            if field in used_fields:
                continue
            filters.append(f"{field} contains {value}")
            used_fields.add(field)
        return filters[:3]

    def _field_score(self, field: str, question: str, context: ColumnContext | None) -> int:
        score = 0
        tokens = self._tokens(field)
        text_parts = [field]
        if context:
            text_parts.append(context.original_name)
        searchable = " ".join(text_parts).lower()
        for token in tokens:
            if token and token in question:
                score += 2
            for alias in self.FIELD_ALIASES.get(token, []):
                if alias.lower() in question:
                    score += 4
        for concept, aliases in self.FIELD_ALIASES.items():
            if concept in searchable and any(alias.lower() in question for alias in aliases):
                score += 3
        return score

    def _tokens(self, field: str) -> list[str]:
        return [token for token in re.split(r"[_\W]+", field.lower()) if token]

    def _operation_hint(self, analysis_type: AnalysisType, chart_type: str | None) -> str:
        if analysis_type == AnalysisType.RELATIONSHIP:
            return "correlation_analysis"
        if analysis_type == AnalysisType.TIME_TREND:
            return "line_chart" if chart_type == "line" else "time_series"
        if analysis_type == AnalysisType.VISUALIZATION:
            return "topn_bar_chart"
        if analysis_type == AnalysisType.RANKING:
            return "ranking"
        if analysis_type == AnalysisType.GROUP_COMPARISON:
            return "group_compare"
        if analysis_type == AnalysisType.DISTRIBUTION:
            return "distribution_summary"
        if analysis_type == AnalysisType.DATA_QUALITY:
            return "quality_check"
        return "descriptive_stats"

    def _chart_type(self, question: str, analysis_type: AnalysisType) -> str | None:
        if any(token in question for token in self.LINE_HINTS) or analysis_type == AnalysisType.TIME_TREND:
            return "line"
        if any(token in question for token in self.BAR_HINTS) or analysis_type == AnalysisType.VISUALIZATION:
            return "bar"
        return None

    def _limit(self, question: str) -> int | None:
        match = re.search(r"(?:top\s*|前|排名前|排行前)(\d{1,3})", question)
        if match:
            return int(match.group(1))
        match = re.search(r"(?:前|排名前|排行前)([一二两三四五六七八九十]{1,4})", question)
        if match:
            return self._parse_chinese_number(match.group(1))
        return None

    def _parse_chinese_number(self, text: str) -> int | None:
        digits = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
        if text == "十":
            return 10
        if "十" in text:
            left, right = text.split("十", 1)
            tens = digits.get(left, 1 if not left else 0)
            ones = digits.get(right, 0) if right else 0
            value = tens * 10 + ones
            return value if value > 0 else None
        return digits.get(text)

    def _sort_order(self, question: str) -> str | None:
        if any(token in question for token in ["最低", "最少", "倒数", "bottom", "lowest", "least", "asc"]):
            return "asc"
        if any(token in question for token in ["最高", "最多", "最大", "前", "top", "排名", "排行", "highest", "largest", "desc"]):
            return "desc"
        return None

    def _summary(self, analysis_type: AnalysisType, question: str) -> str:
        if question:
            return f"用户想做 {analysis_type.value}：{question}"
        return "用户没有提供具体问题，生成概览分析计划。"


class HeuristicPlanGenerationProvider:
    """Deterministic plan generator used as fallback and in tests."""

    def generate(
        self,
        intent_selection: IntentFieldSelection,
        dataset_intelligence: DatasetIntelligenceOutput,
        validation_errors: list[PlanValidationIssue] | None = None,
        attempt: int = 1,
    ) -> DraftAnalysisPlan:
        del validation_errors, attempt
        steps: list[AnalysisPlanStep] = []
        selected_fields = self._primary_fields(intent_selection)
        if intent_selection.quality_risks:
            steps.append(
                AnalysisPlanStep(
                    step_id="step_001",
                    tool_name="quality_check",
                    operation=PlanOperation.QUALITY_CHECK,
                    purpose="先检查本次分析会用到的字段质量。",
                    dataset_ref=self._dataset_ref_id(dataset_intelligence),
                    input_fields=selected_fields,
                    metric_fields=intent_selection.primary_metrics,
                    dimension_fields=intent_selection.dimensions,
                    time_fields=intent_selection.time_fields,
                    filters=self._parse_filters(intent_selection.filters),
                    parameters={},
                    method="selected_field_quality_summary",
                    quality_handling="如果字段存在缺失或异常值，在报告中先说明再解释结果。",
                    expected_output="字段质量摘要。",
                    expected_evidence_type=EvidenceType.QUALITY_ISSUE,
                )
            )
        operation_step = self._operation_step(intent_selection, len(steps) + 1, dataset_intelligence)
        if operation_step:
            steps.append(operation_step)
        if not steps:
            steps.append(self._overview_step(intent_selection, 1, dataset_intelligence))
        return DraftAnalysisPlan(
            analysis_goal=intent_selection.analysis_goal,
            analysis_type=intent_selection.analysis_type,
            steps=steps,
            assumptions=["计划由字段能力矩阵和用户问题共同生成。"],
            quality_notes=intent_selection.quality_risks,
            fallback_strategy="如果目标工具不可执行，则退回到描述统计或字段质量摘要。",
        )

    def _operation_step(
        self,
        intent: IntentFieldSelection,
        index: int,
        dataset_intelligence: DatasetIntelligenceOutput,
    ) -> AnalysisPlanStep | None:
        dataset_ref = self._dataset_ref_id(dataset_intelligence)
        metrics = intent.primary_metrics
        dimensions = intent.dimensions
        label_fields = intent.label_fields
        time_fields = intent.time_fields
        filters = self._parse_filters(intent.filters)
        limit = intent.limit
        sort_order = intent.sort_order

        if intent.analysis_type == AnalysisType.RELATIONSHIP and len(metrics) >= 2:
            return AnalysisPlanStep(
                step_id=f"step_{index:03d}",
                tool_name="correlation_analysis",
                operation=PlanOperation.CORRELATION,
                purpose="计算用户关心的两个指标之间是否存在统计相关关系。",
                dataset_ref=dataset_ref,
                input_fields=metrics[:2],
                metric_fields=metrics[:2],
                filters=filters,
                parameters={"methods": ["pearson", "spearman"]},
                method="pearson_and_spearman",
                quality_handling="只使用两个字段都有效的行，不把相关解释为因果。",
                expected_output="相关系数、样本数和可解释的关系强度。",
            )
        if intent.analysis_type == AnalysisType.GROUP_COMPARISON and metrics and dimensions:
            return AnalysisPlanStep(
                step_id=f"step_{index:03d}",
                tool_name="group_compare",
                operation=PlanOperation.GROUP_COMPARE,
                purpose="按维度分组比较核心指标。",
                dataset_ref=dataset_ref,
                input_fields=[metrics[0], dimensions[0]],
                metric_fields=[metrics[0]],
                dimension_fields=[dimensions[0]],
                filters=filters,
                parameters={"aggregation": "mean"},
                method="groupby_mean_count",
                expected_output="分组后的均值、总和、计数表。",
            )
        if intent.analysis_type == AnalysisType.TIME_TREND and metrics and time_fields:
            series_dimension = (dimensions or label_fields)[:1]
            input_fields = list(dict.fromkeys([metrics[0], time_fields[0], *series_dimension]))
            return AnalysisPlanStep(
                step_id=f"step_{index:03d}",
                tool_name="line_chart" if intent.chart_type == "line" else "time_series",
                operation=PlanOperation.TIME_SERIES,
                purpose="生成随时间变化的趋势数据。",
                dataset_ref=dataset_ref,
                input_fields=input_fields,
                metric_fields=[metrics[0]],
                dimension_fields=series_dimension,
                time_fields=[time_fields[0]],
                filters=filters,
                chart_type=intent.chart_type or "line",
                limit=limit,
                sort_order=sort_order,
                parameters={"aggregation": "mean", "chart_type": intent.chart_type or "line"},
                method="time_bucket_aggregation_by_dimension" if series_dimension else "time_bucket_aggregation",
                expected_output="时间趋势表和可绘制折线图的数据。",
                expected_evidence_type=EvidenceType.CHART if intent.chart_type == "line" else EvidenceType.ANALYSIS_RESULT,
            )
        if (
            intent.analysis_type == AnalysisType.VISUALIZATION
            or intent.operation_hint == "topn_bar_chart"
            or intent.chart_type == "bar"
        ) and metrics:
            dimension = (dimensions or label_fields)[:1]
            return AnalysisPlanStep(
                step_id=f"step_{index:03d}",
                tool_name="topn_bar_chart",
                operation=PlanOperation.CHART,
                purpose="生成用户要求的 Top N 柱状图数据。",
                dataset_ref=dataset_ref,
                input_fields=list(dict.fromkeys([metrics[0], *dimension, *(condition.field for condition in filters)])),
                metric_fields=[metrics[0]],
                dimension_fields=dimension,
                filters=filters,
                chart_type="bar",
                limit=limit or 10,
                sort_order=sort_order or "desc",
                parameters={"aggregation": "sum", "chart_type": "bar"},
                method="topn_bar_chart",
                expected_output="可直接绘制的柱状图数据。",
                expected_evidence_type=EvidenceType.CHART,
            )
        if intent.analysis_type == AnalysisType.RANKING and metrics:
            display_fields = (label_fields or dimensions)[:2]
            return AnalysisPlanStep(
                step_id=f"step_{index:03d}",
                tool_name="ranking",
                operation=PlanOperation.RANKING,
                purpose="按指标找出排名靠前或靠后的记录。",
                dataset_ref=dataset_ref,
                input_fields=list(dict.fromkeys([metrics[0], *display_fields])),
                metric_fields=[metrics[0]],
                dimension_fields=display_fields,
                filters=filters,
                limit=limit or 10,
                sort_order=sort_order or "desc",
                parameters={"sort_order": sort_order or "desc", "limit": limit or 10},
                method="top_bottom_ranking",
                expected_output="排名结果表。",
            )
        if intent.analysis_type == AnalysisType.DISTRIBUTION and metrics:
            return AnalysisPlanStep(
                step_id=f"step_{index:03d}",
                tool_name="distribution_summary",
                operation=PlanOperation.DISTRIBUTION,
                purpose="概括指标的分布范围和集中程度。",
                dataset_ref=dataset_ref,
                input_fields=[metrics[0]],
                metric_fields=[metrics[0]],
                filters=filters,
                parameters={},
                method="distribution_summary",
                expected_output="分布统计和直方图桶。",
            )
        return self._overview_step(intent, index, dataset_intelligence)

    def _overview_step(
        self,
        intent: IntentFieldSelection,
        index: int,
        dataset_intelligence: DatasetIntelligenceOutput,
    ) -> AnalysisPlanStep:
        metrics = intent.primary_metrics[:3]
        dimensions = (intent.dimensions or intent.label_fields)[:2]
        return AnalysisPlanStep(
            step_id=f"step_{index:03d}",
            tool_name="descriptive_stats",
            operation=PlanOperation.DESCRIPTIVE_STATS,
            purpose="生成一个紧凑的数据概览。",
            dataset_ref=self._dataset_ref_id(dataset_intelligence),
            input_fields=[*metrics, *dimensions],
            metric_fields=metrics,
            dimension_fields=dimensions,
            filters=self._parse_filters(intent.filters),
            parameters={},
            method="descriptive_summary",
            expected_output="描述统计和高频类别摘要。",
        )

    def _primary_fields(self, intent: IntentFieldSelection) -> list[str]:
        fields = [
            *intent.primary_metrics,
            *intent.dimensions,
            *intent.label_fields,
            *intent.time_fields,
            *(condition.field for condition in self._parse_filters(intent.filters)),
        ]
        return list(dict.fromkeys(fields))

    def _dataset_ref_id(self, dataset_intelligence: DatasetIntelligenceOutput) -> str:
        if dataset_intelligence.dataset_ref:
            return dataset_intelligence.dataset_ref.cache_key or dataset_intelligence.dataset_ref.dataset_id
        return dataset_intelligence.dataset_id

    def _parse_filters(self, filters: list[str]) -> list[FilterCondition]:
        parsed: list[FilterCondition] = []
        for raw_filter in filters:
            text = str(raw_filter).strip()
            if not text:
                continue
            match = re.match(r"^([A-Za-z0-9_]+)\s+(contains|eq|=|==)\s+(.+)$", text)
            if not match:
                continue
            operator = match.group(2)
            if operator in {"=", "=="}:
                operator = "eq"
            parsed.append(FilterCondition(field=match.group(1), operator=operator, value=match.group(3).strip()))
        return parsed


class PromptedIntentSelectionProvider:
    """LLM-backed intent and field selection provider."""

    def __init__(self, llm: Any, prompt_template: str) -> None:
        self.llm = llm
        self.prompt_template = prompt_template

    def select(
        self,
        user_question: str,
        dataset_intelligence: DatasetIntelligenceOutput,
    ) -> IntentFieldSelection:
        context = build_planner_context(dataset_intelligence)
        prompt = self.prompt_template.format(
            user_question=user_question,
            planner_context_json=json.dumps(context, ensure_ascii=False),
        )
        content = self._invoke(prompt)
        return IntentFieldSelection.model_validate(self._extract_json_object(content))

    def _invoke(self, prompt: str) -> str:
        response = self.llm.invoke(prompt)
        content = getattr(response, "content", response)
        return content if isinstance(content, str) else str(content)

    def _extract_json_object(self, content: str) -> dict[str, Any]:
        match = re.search(r"\{[\s\S]*\}", content)
        if not match:
            raise ValueError("LLM did not return a JSON object.")
        return json.loads(match.group(0))


class PromptedPlanGenerationProvider:
    """LLM-backed draft plan generator."""

    def __init__(self, llm: Any, prompt_template: str) -> None:
        self.llm = llm
        self.prompt_template = prompt_template

    def generate(
        self,
        intent_selection: IntentFieldSelection,
        dataset_intelligence: DatasetIntelligenceOutput,
        validation_errors: list[PlanValidationIssue] | None = None,
        attempt: int = 1,
    ) -> DraftAnalysisPlan:
        context = build_planner_context(dataset_intelligence)
        prompt = self.prompt_template.format(
            intent_selection_json=intent_selection.model_dump_json(),
            planner_context_json=json.dumps(context, ensure_ascii=False),
            tool_registry_json=render_tool_registry_json(),
            validation_errors_json=json.dumps(
                [issue.model_dump() for issue in (validation_errors or [])],
                ensure_ascii=False,
            ),
            attempt=attempt,
        )
        content = self._invoke(prompt)
        raw_plan = self._extract_json_object(content)
        return DraftAnalysisPlan.model_validate(self._repair_plan_dict(raw_plan, dataset_intelligence))

    def _invoke(self, prompt: str) -> str:
        response = self.llm.invoke(prompt)
        content = getattr(response, "content", response)
        return content if isinstance(content, str) else str(content)

    def _extract_json_object(self, content: str) -> dict[str, Any]:
        match = re.search(r"\{[\s\S]*\}", content)
        if not match:
            raise ValueError("LLM did not return a JSON object.")
        return json.loads(match.group(0))

    def _repair_plan_dict(
        self,
        raw_plan: dict[str, Any],
        dataset_intelligence: DatasetIntelligenceOutput,
    ) -> dict[str, Any]:
        dataset_ref = None
        if dataset_intelligence.dataset_ref:
            dataset_ref = dataset_intelligence.dataset_ref.cache_key or dataset_intelligence.dataset_ref.dataset_id
        steps = raw_plan.get("steps") or []
        repaired_steps = []
        for index, step in enumerate(steps, start=1):
            if not isinstance(step, dict):
                continue
            repaired = dict(step)
            repaired.setdefault("step_id", f"step_{index:03d}")
            tool = get_tool_by_name(repaired.get("tool_name"))
            if tool:
                repaired.setdefault("operation", tool.operation.value)
                repaired.setdefault("method", tool.default_method or tool.tool_name)
                repaired.setdefault("expected_evidence_type", tool.expected_evidence_type.value)
                repaired.setdefault("purpose", tool.description)
                repaired.setdefault("expected_output", tool.description)
            else:
                repaired.setdefault("method", repaired.get("operation", "analysis_step"))
                repaired.setdefault("expected_evidence_type", "analysis_result")
                repaired.setdefault("purpose", "执行一个分析步骤。")
                repaired.setdefault("expected_output", "结构化分析结果。")
            if dataset_ref:
                repaired.setdefault("dataset_ref", dataset_ref)
            repaired.setdefault("input_fields", [])
            repaired.setdefault("metric_fields", [])
            repaired.setdefault("dimension_fields", [])
            repaired.setdefault("time_fields", [])
            repaired.setdefault("filters", [])
            repaired.setdefault("parameters", {})
            repaired_steps.append(repaired)
        raw_plan["steps"] = repaired_steps
        raw_plan.setdefault("assumptions", [])
        raw_plan.setdefault("quality_notes", [])
        raw_plan.setdefault("fallback_strategy", "如果选定工具失败，返回保守的描述统计摘要。")
        return raw_plan
