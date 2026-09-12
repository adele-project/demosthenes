from __future__ import annotations

from src.eval.metrics import MetricResult


def format_expanded_table(rows: list[dict]) -> str:
    """rows: [{"formulation": str, "variant": str, "window": str, "metric": MetricResult}, ...]

    Renders | Formulation | Variant | Window | Precision | Recall | Coverage |
    Oracle Recall | Link-F1 | No-Link-F1 | Macro-F1 | Macro-F1 (per-doc) |
    SUP-F1 | ATT-F1 |, so baseline rows paste in directly alongside the LLM
    formulation rows. New, additive function -- does not modify
    src/eval/metrics.py::format_results_table, which doesn't expose
    per-link-type columns.

    Coverage is the fraction of true edges in the eval documents that even
    appear as a row in the candidate set (i.e. survived windowing / same-
    chain filtering / any sampling) -- the ceiling on Recall. Oracle Recall
    = Recall * Coverage is the actual end-to-end recall against every
    annotated edge, not just the ones offered as candidates.

    Link-F1/No-Link-F1/Macro-F1 are pooled over every row (not per-document)
    -- Macro-F1 = mean(Link-F1, No-Link-F1) matches Santin et al. 2023 Table
    6's "link"/"no-link"/"Avg." columns exactly. Macro-F1 (per-doc) is this
    project's other convention (each document weighted equally, link class
    only) -- kept for continuity but not comparable to the paper's numbers.
    """
    lines = [
        "| Formulation | Variant | Window | Precision | Recall | Coverage | Oracle Recall | Link-F1 | No-Link-F1 | Macro-F1 | Macro-F1 (per-doc) | SUP-F1 | ATT-F1 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        metric: MetricResult = row["metric"]
        lines.append(
            "| "
            f"{row['formulation']} | "
            f"{row['variant']} | "
            f"{row['window']} | "
            f"{metric.precision:.3f} | "
            f"{metric.recall:.3f} | "
            f"{metric.window_coverage:.3f} | "
            f"{metric.oracle_recall:.3f} | "
            f"{metric.f1_link:.3f} | "
            f"{metric.f1_no_link:.3f} | "
            f"{metric.macro_f1:.3f} | "
            f"{metric.f1:.3f} | "
            f"{_fmt(metric.f1_by_link_type.get('SUP'))} | "
            f"{_fmt(metric.f1_by_link_type.get('ATT'))} |"
        )
    return "\n".join(lines)


def _fmt(value: float | None) -> str:
    return f"{value:.3f}" if value is not None else "-"
