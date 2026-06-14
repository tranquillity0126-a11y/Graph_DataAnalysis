"""Derive report-ready findings from execution evidence."""

from __future__ import annotations

from typing import Any

from graph_data_analysis.schemas.dataset import EvidenceItem
from graph_data_analysis.schemas.execution import AnalysisExecutionOutput, StepExecutionResult
from graph_data_analysis.schemas.planning import PlanOperation
from graph_data_analysis.schemas.reporting import FindingType, ReportFinding


class FindingBuilder:
    """Create deterministic findings before any natural-language drafting."""

    def build(
        self,
        *,
        execution_output: AnalysisExecutionOutput,
        evidence_ledger: list[EvidenceItem],
    ) -> list[ReportFinding]:
        del evidence_ledger
        findings: list[ReportFinding] = []
        for step_result in execution_output.step_results:
            if not step_result.evidence_id:
                continue
            findings.extend(self._findings_for_step(step_result))
        if not findings:
            findings.append(self._fallback_finding(execution_output))
        return findings

    def _findings_for_step(self, step_result: StepExecutionResult) -> list[ReportFinding]:
        if step_result.operation == PlanOperation.QUALITY_CHECK:
            return [self._quality_finding(step_result)]
        if step_result.operation == PlanOperation.CORRELATION:
            return self._correlation_findings(step_result)
        if step_result.operation == PlanOperation.GROUP_COMPARE:
            return [self._group_compare_finding(step_result)]
        if step_result.operation == PlanOperation.TIME_SERIES:
            return [self._time_series_finding(step_result)]
        if step_result.operation == PlanOperation.RANKING:
            return [self._ranking_finding(step_result)]
        if step_result.operation == PlanOperation.DISTRIBUTION:
            return [self._distribution_finding(step_result)]
        if step_result.operation == PlanOperation.OUTLIER_SENSITIVITY:
            return [self._outlier_finding(step_result)]
        if step_result.operation == PlanOperation.CHART:
            return [self._chart_finding(step_result)]
        return [self._overview_finding(step_result)]

    def _quality_finding(self, step_result: StepExecutionResult) -> ReportFinding:
        fields = step_result.result.get("fields", {})
        quality_notes = []
        max_missing_rate = 0.0
        for field, details in fields.items():
            missing_rate = float(details.get("missing_rate") or 0)
            max_missing_rate = max(max_missing_rate, missing_rate)
            if missing_rate >= 0.1:
                quality_notes.append(f"{field} 缺失率 {missing_rate:.1%}")
            numeric_quality = details.get("numeric_quality") or {}
            outlier_rate = float(numeric_quality.get("outlier_rate") or 0)
            if outlier_rate >= 0.05:
                quality_notes.append(f"{field} 异常值率 {outlier_rate:.1%}")
        if quality_notes:
            claim = "选中字段存在质量风险：" + "；".join(quality_notes)
            confidence = "high"
        else:
            claim = "选中字段通过基础质量检查，没有明显缺失或异常值风险。"
            confidence = "medium"
        return ReportFinding(
            finding_id=f"finding_{step_result.step_id}",
            finding_type=FindingType.DATA_QUALITY,
            title="数据质量检查",
            claim=claim,
            evidence_ids=[step_result.evidence_id] if step_result.evidence_id else [],
            source_columns=step_result.input_fields,
            metrics={"max_missing_rate": max_missing_rate, "valid_row_count": step_result.valid_row_count},
            confidence=confidence,
            limitations=["质量检查只描述问题，不会自动修复源数据。"],
        )

    def _correlation_findings(self, step_result: StepExecutionResult) -> list[ReportFinding]:
        findings: list[ReportFinding] = []
        for index, pair in enumerate(step_result.result.get("pairs", []), start=1):
            pearson = float(pair.get("pearson") or 0)
            spearman = float(pair.get("spearman") or 0)
            sample_count = int(pair.get("sample_count") or 0)
            left = str(pair.get("left_field"))
            right = str(pair.get("right_field"))
            pearson_desc = self._signed_correlation_desc(pearson)
            spearman_desc = self._signed_correlation_desc(spearman)
            claim = (
                f"{left} 与 {right} 的线性相关为{pearson_desc}（Pearson={pearson:.4f}），"
                f"排序/单调相关为{spearman_desc}（Spearman={spearman:.4f}），"
                f"有效样本数={sample_count}。相关不等于因果。"
            )
            findings.append(
                ReportFinding(
                    finding_id=f"finding_{step_result.step_id}_{index:02d}",
                    finding_type=FindingType.RELATIONSHIP,
                    title=f"{left} 与 {right} 的关系",
                    claim=claim,
                    evidence_ids=[step_result.evidence_id] if step_result.evidence_id else [],
                    source_columns=[left, right],
                    metrics={"pearson": pearson, "spearman": spearman, "sample_count": sample_count},
                    confidence="medium" if sample_count >= 30 else "low",
                    limitations=["相关性不等于因果关系。"],
                )
            )
        return findings

    def _group_compare_finding(self, step_result: StepExecutionResult) -> ReportFinding:
        groups = step_result.result.get("groups", [])
        metric = (step_result.result.get("metrics") or ["metric"])[0]
        dimension = step_result.result.get("dimension") or "dimension"
        best_group = self._best_group(groups, metric)
        if best_group:
            claim = (
                f"按 {dimension} 分组对比时，{best_group['group_value']} 的 {metric} 均值最高"
                f"（均值={best_group['mean']}）。"
            )
            metrics = {"top_group_mean": best_group["mean"], "group_count": len(groups)}
        else:
            claim = f"已完成按 {dimension} 的分组对比，但没有识别出可排序的分组均值。"
            metrics = {"group_count": len(groups)}
        return ReportFinding(
            finding_id=f"finding_{step_result.step_id}",
            finding_type=FindingType.GROUP_COMPARISON,
            title=f"按 {dimension} 分组对比",
            claim=claim,
            evidence_ids=[step_result.evidence_id] if step_result.evidence_id else [],
            source_columns=step_result.input_fields,
            metrics=metrics,
            confidence="medium",
            limitations=["样本量较小的分组可能不稳定，解释时需要同时查看计数。"],
        )

    def _time_series_finding(self, step_result: StepExecutionResult) -> ReportFinding:
        buckets = step_result.result.get("buckets", [])
        series = step_result.result.get("series", [])
        metric = (step_result.result.get("metrics") or ["metric"])[0]
        row_count = len(series) if series else len(buckets)
        claim = f"已为 {metric} 生成时间趋势数据，共 {row_count} 条图表记录。"
        metrics: dict[str, Any] = {"chart_row_count": row_count}
        if len(buckets) >= 2:
            first = self._metric_mean(buckets[0], metric)
            last = self._metric_mean(buckets[-1], metric)
            if first is not None and last is not None:
                direction = "上升" if last > first else "下降" if last < first else "基本持平"
                claim = f"{metric} 从第一个时间桶到最后一个时间桶{direction}（均值 {first} 到 {last}）。"
                metrics.update({"first_mean": first, "last_mean": last})
        return ReportFinding(
            finding_id=f"finding_{step_result.step_id}",
            finding_type=FindingType.TIME_TREND,
            title=f"{metric} 的时间趋势",
            claim=claim,
            evidence_ids=[step_result.evidence_id] if step_result.evidence_id else [],
            source_columns=step_result.input_fields,
            metrics=metrics,
            confidence="medium",
            limitations=["趋势来自当前数据聚合结果，没有额外预测模型。"],
        )

    def _ranking_finding(self, step_result: StepExecutionResult) -> ReportFinding:
        metric = step_result.result.get("metric") or "metric"
        primary = step_result.result.get("primary") or step_result.result.get("top") or []
        claim = f"已按 {metric} 生成排名结果，共 {len(primary)} 条主要记录。"
        metrics = {"ranked_row_count": len(primary)}
        if primary:
            first = primary[0]
            label = self._record_label(first, metric)
            value = first.get(metric)
            claim = f"{label} 在本次排名中位于首位，{metric}={value}。"
            metrics["top_value"] = value
        return ReportFinding(
            finding_id=f"finding_{step_result.step_id}",
            finding_type=FindingType.RANKING,
            title=f"按 {metric} 排名",
            claim=claim,
            evidence_ids=[step_result.evidence_id] if step_result.evidence_id else [],
            source_columns=step_result.input_fields,
            metrics=metrics,
            confidence="high",
            limitations=["排名只反映当前数据集中的观测记录。"],
        )

    def _distribution_finding(self, step_result: StepExecutionResult) -> ReportFinding:
        metrics_result = step_result.result.get("metrics", {})
        metric_name = next(iter(metrics_result), "metric")
        details = metrics_result.get(metric_name, {})
        claim = (
            f"{metric_name} 在 {details.get('count', 0)} 条有效记录中的均值为 {details.get('mean')}，"
            f"中位数为 {details.get('median')}，范围为 {details.get('minimum')} 到 {details.get('maximum')}。"
        )
        return ReportFinding(
            finding_id=f"finding_{step_result.step_id}",
            finding_type=FindingType.DISTRIBUTION,
            title=f"{metric_name} 的分布",
            claim=claim,
            evidence_ids=[step_result.evidence_id] if step_result.evidence_id else [],
            source_columns=step_result.input_fields,
            metrics={
                "count": details.get("count"),
                "mean": details.get("mean"),
                "median": details.get("median"),
                "minimum": details.get("minimum"),
                "maximum": details.get("maximum"),
            },
            confidence="high",
            limitations=["整体分布摘要可能掩盖不同子群体之间的差异。"],
        )

    def _outlier_finding(self, step_result: StepExecutionResult) -> ReportFinding:
        metrics_result = step_result.result.get("metrics", {})
        metric_name = next(iter(metrics_result), "metric")
        details = metrics_result.get(metric_name, {})
        claim = (
            f"移除 IQR 异常值后，{metric_name} 的均值从 "
            f"{details.get('original_mean')} 变为 {details.get('filtered_mean')}。"
        )
        return ReportFinding(
            finding_id=f"finding_{step_result.step_id}",
            finding_type=FindingType.OUTLIER_SENSITIVITY,
            title=f"{metric_name} 的异常值敏感性",
            claim=claim,
            evidence_ids=[step_result.evidence_id] if step_result.evidence_id else [],
            source_columns=step_result.input_fields,
            metrics={
                "outlier_rate": details.get("outlier_rate"),
                "relative_mean_change": details.get("relative_mean_change"),
            },
            confidence="medium",
            limitations=["IQR 过滤是通用规则，可能不完全符合具体业务中的异常值定义。"],
        )

    def _chart_finding(self, step_result: StepExecutionResult) -> ReportFinding:
        chart_type = step_result.result.get("chart_type") or "chart"
        metric = step_result.result.get("metric") or "metric"
        rows = step_result.result.get("rows") or []
        limit = step_result.result.get("limit")
        sort_order = step_result.result.get("sort_order")
        total_chart_rows = step_result.result.get("total_chart_rows")
        chart_name = self._chart_name(chart_type)
        claim = f"已为 {metric} 准备 {chart_name} 数据，共 {len(rows)} 行。"
        if rows:
            first = rows[0]
            label = first.get("label")
            value = first.get(metric)
            if label is not None and value is not None:
                claim = f"已生成 {metric} 的{chart_name}数据，首项是 {label}，数值为 {value}。"
                if limit and sort_order:
                    direction = "最高" if sort_order == "desc" else "最低"
                    claim = (
                        f"已按 {metric} 生成{chart_name}数据，展示 {total_chart_rows or len(rows)} 个分组中"
                        f"{direction}的 {len(rows)} 个；首项是 {label}，数值为 {value}。"
                    )
        return ReportFinding(
            finding_id=f"finding_{step_result.step_id}",
            finding_type=FindingType.OVERVIEW,
            title=f"{metric} 的{chart_name}",
            claim=claim,
            evidence_ids=[step_result.evidence_id] if step_result.evidence_id else [],
            source_columns=step_result.input_fields,
            metrics={"chart_row_count": len(rows), "limit": limit, "sort_order": sort_order},
            confidence="high",
            limitations=["图表数据只反映当前数据集中经过筛选后的可用记录。"],
        )

    def _overview_finding(self, step_result: StepExecutionResult) -> ReportFinding:
        return ReportFinding(
            finding_id=f"finding_{step_result.step_id}",
            finding_type=FindingType.OVERVIEW,
            title=f"已执行 {step_result.operation.value}",
            claim=f"{step_result.operation.value} 已完成，使用 {step_result.valid_row_count} 条有效记录。",
            evidence_ids=[step_result.evidence_id] if step_result.evidence_id else [],
            source_columns=step_result.input_fields,
            metrics={"valid_row_count": step_result.valid_row_count},
            confidence="medium",
        )

    def _fallback_finding(self, execution_output: AnalysisExecutionOutput) -> ReportFinding:
        return ReportFinding(
            finding_id="finding_fallback_001",
            finding_type=FindingType.OVERVIEW,
            title="执行摘要",
            claim=f"执行已结束，状态为 {execution_output.status.value}。",
            metrics={"step_count": len(execution_output.step_results)},
            confidence="low",
            limitations=["没有生成特定操作的结论。"],
        )

    def _correlation_strength(self, value: float) -> str:
        absolute = abs(value)
        if absolute >= 0.7:
            return "强"
        if absolute >= 0.4:
            return "中等"
        if absolute >= 0.2:
            return "弱"
        return "很弱"

    def _signed_correlation_desc(self, value: float) -> str:
        if value == 0:
            return "接近无相关"
        direction = "正相关" if value > 0 else "负相关"
        return f"{self._correlation_strength(value)}{direction}"

    def _chart_name(self, chart_type: str) -> str:
        names = {
            "bar": "柱状图",
            "line": "折线图",
            "table": "表格",
            "histogram": "直方图",
            "chart": "图表",
        }
        return names.get(chart_type, "图表")

    def _best_group(self, groups: list[dict[str, Any]], metric: str) -> dict[str, Any] | None:
        best = None
        for group in groups:
            metric_result = group.get(metric) or {}
            mean = metric_result.get("mean")
            if mean is None:
                continue
            candidate = {"group_value": group.get("group_value"), "mean": mean}
            if best is None or float(mean) > float(best["mean"]):
                best = candidate
        return best

    def _metric_mean(self, bucket: dict[str, Any], metric: str) -> float | None:
        metric_result = bucket.get(metric) or {}
        mean = metric_result.get("mean")
        return float(mean) if mean is not None else None

    def _record_label(self, record: dict[str, Any], metric: str) -> str:
        for field in ["title_cn", "title_en", "name", "title", "anime", "label"]:
            value = record.get(field)
            if value is not None:
                return str(value)
        for field, value in record.items():
            if field != metric and value is not None:
                return str(value)
        return "首条记录"
