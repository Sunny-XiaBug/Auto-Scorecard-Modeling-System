from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import scorecardpy as sc
from optbinning import OptimalBinning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

from utils import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_TARGET,
    apply_preprocessor,
    assign_score_band,
    build_coefficient_figure,
    build_confusion_dataframe,
    build_confusion_matrix_figure,
    build_feature_profile,
    build_feature_psi_figure,
    build_lift_curve_figure,
    build_lift_table,
    build_pr_curve_dataframe,
    build_pr_curve_figure,
    build_quality_overview_figure,
    build_score_band_summary,
    build_score_distribution_figure,
    build_stability_judgement,
    build_drift_summary_figure,
    calculate_psi,
    calculate_feature_psi_table,
    choose_optimal_threshold,
    coerce_feature_types,
    create_score_band_edges,
    detect_feature_types,
    derive_quality_rules,
    ensure_output_dir,
    fit_preprocessor,
    list_output_files,
    load_sample_data,
    run_data_quality_checks,
    run_evidently_drift_analysis,
    save_dataframe,
    save_json,
    save_plotly_figure,
    summarize_dataset,
)


SELECTION_CONFIG = {
    "missing_rate_limit": 0.35,
    "single_value_rate_limit": 0.95,
    "iv_limit": 0.02,
    "correlation_limit": 0.7,
    "minimum_feature_count": 4,
}

DATA_QUALITY_CONFIG = {
    "missing_rate_limit": 0.35,
}


def _compute_ks(y_true: pd.Series, y_score: pd.Series) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float((tpr - fpr).max())


def _save_scorecard_table(card: Dict[str, pd.DataFrame], output_dir: Path) -> pd.DataFrame:
    tables = []
    for variable_name, table in card.items():
        current_table = table.copy()
        current_table.insert(0, "variable_name", variable_name)
        tables.append(current_table)
    scorecard_table = pd.concat(tables, ignore_index=True)
    save_dataframe(scorecard_table, output_dir / "scorecard_points.csv", index=False)
    return scorecard_table


def _compute_iv_report(
    train_df: pd.DataFrame,
    target: str,
    candidate_features: list[str],
) -> pd.DataFrame:
    if not candidate_features:
        return pd.DataFrame(columns=["feature", "iv"])

    iv_report = sc.iv(train_df[candidate_features + [target]], y=target, positive="1")
    iv_report = iv_report.rename(columns={"variable": "feature", "info_value": "iv"})
    iv_report["iv"] = iv_report["iv"].astype(float)
    return iv_report.sort_values(by="iv", ascending=False).reset_index(drop=True)


def _run_correlation_screen(
    train_df: pd.DataFrame,
    candidate_features: list[str],
    iv_lookup: dict[str, float],
    correlation_limit: float,
) -> tuple[set[str], pd.DataFrame]:
    numeric_features = train_df[candidate_features].select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_features) < 2:
        return set(), pd.DataFrame(columns=["feature_1", "feature_2", "correlation", "kept_feature", "dropped_feature"])

    correlation_matrix = train_df[numeric_features].corr().abs()
    dropped_features: set[str] = set()
    pair_rows = []

    for idx, left_feature in enumerate(numeric_features):
        for right_feature in numeric_features[idx + 1 :]:
            correlation_value = float(correlation_matrix.loc[left_feature, right_feature])
            if correlation_value < correlation_limit:
                continue

            left_iv = float(iv_lookup.get(left_feature, 0.0))
            right_iv = float(iv_lookup.get(right_feature, 0.0))
            if left_iv >= right_iv:
                kept_feature = left_feature
                dropped_feature = right_feature
            else:
                kept_feature = right_feature
                dropped_feature = left_feature

            dropped_features.add(dropped_feature)
            pair_rows.append(
                {
                    "feature_1": left_feature,
                    "feature_2": right_feature,
                    "correlation": round(correlation_value, 4),
                    "kept_feature": kept_feature,
                    "kept_iv": round(float(iv_lookup.get(kept_feature, 0.0)), 4),
                    "dropped_feature": dropped_feature,
                    "dropped_iv": round(float(iv_lookup.get(dropped_feature, 0.0)), 4),
                }
            )

    correlation_pairs = pd.DataFrame(pair_rows).sort_values(by="correlation", ascending=False).reset_index(drop=True)
    return dropped_features, correlation_pairs


def _build_feature_selection_report(
    feature_profile: pd.DataFrame,
    iv_report: pd.DataFrame,
    dropped_by_correlation: set[str],
    final_features: list[str],
    config: dict[str, float],
) -> pd.DataFrame:
    selection_report = feature_profile.merge(iv_report, on="feature", how="left")
    selection_report["iv"] = selection_report["iv"].fillna(0.0)
    selection_report["base_rule_pass"] = (
        (selection_report["missing_rate"] <= config["missing_rate_limit"])
        & (selection_report["single_value_rate"] <= config["single_value_rate_limit"])
    )
    selection_report["iv_pass"] = selection_report["iv"] >= config["iv_limit"]
    selection_report["correlation_drop"] = selection_report["feature"].isin(dropped_by_correlation)
    selection_report["selected"] = selection_report["feature"].isin(final_features)

    reasons = []
    for row in selection_report.itertuples(index=False):
        reason_parts = []
        if row.missing_rate > config["missing_rate_limit"]:
            reason_parts.append("high_missing_rate")
        if row.single_value_rate > config["single_value_rate_limit"]:
            reason_parts.append("high_single_value_rate")
        if row.base_rule_pass and row.iv < config["iv_limit"]:
            reason_parts.append("low_iv")
        if row.correlation_drop:
            reason_parts.append("high_correlation")
        if not reason_parts and row.selected:
            reason_parts.append("selected")
        reasons.append("|".join(reason_parts) if reason_parts else "not_selected")

    selection_report["decision_reason"] = reasons
    return selection_report.sort_values(by=["selected", "iv"], ascending=[False, False]).reset_index(drop=True)


def _build_optbinning_artifacts(
    train_df: pd.DataFrame,
    target: str,
    selected_features: list[str],
    output_dir: Path,
) -> tuple[dict[str, list[float]], pd.DataFrame, pd.DataFrame]:
    numeric_features = train_df[selected_features].select_dtypes(include=[np.number]).columns.tolist()
    breaks_list: dict[str, list[float]] = {}
    summary_rows = []
    detail_tables = []

    for feature in numeric_features:
        try:
            optimal_binning = OptimalBinning(
                name=feature,
                dtype="numerical",
                solver="cp",
                monotonic_trend="auto_heuristic",
                max_n_prebins=20,
                min_prebin_size=0.05,
                max_n_bins=6,
            )
            optimal_binning.fit(train_df[feature].to_numpy(), train_df[target].to_numpy())
            detail = optimal_binning.binning_table.build()
            total_row = detail.iloc[-1]
            splits = [] if optimal_binning.splits is None else [round(float(value), 6) for value in optimal_binning.splits.tolist()]
            if splits:
                breaks_list[feature] = splits

            summary_rows.append(
                {
                    "feature": feature,
                    "status": optimal_binning.status,
                    "strict_binning_enabled": True,
                    "n_splits": len(splits),
                    "iv": round(float(total_row.get("IV", 0.0)), 4),
                    "js": round(float(total_row.get("JS", 0.0)), 4),
                    "splits": " | ".join(str(split) for split in splits),
                }
            )

            detail = detail.copy()
            detail.insert(0, "variable_name", feature)
            detail_tables.append(detail)
        except Exception as exc:
            summary_rows.append(
                {
                    "feature": feature,
                    "status": "FAILED",
                    "strict_binning_enabled": True,
                    "n_splits": 0,
                    "iv": np.nan,
                    "js": np.nan,
                    "splits": "",
                    "error": str(exc),
                }
            )

    if summary_rows:
        optbinning_summary = (
            pd.DataFrame(summary_rows)
            .sort_values(by="iv", ascending=False, na_position="last")
            .reset_index(drop=True)
        )
    else:
        optbinning_summary = pd.DataFrame(
            columns=["feature", "status", "strict_binning_enabled", "n_splits", "iv", "js", "splits"]
        )
    optbinning_top_bins = pd.concat(detail_tables, ignore_index=True) if detail_tables else pd.DataFrame()

    save_dataframe(optbinning_summary, output_dir / "optbinning_summary.csv", index=False)
    save_dataframe(optbinning_top_bins, output_dir / "optbinning_top_bins.csv", index=False)
    save_json(breaks_list, output_dir / "optbinning_breaks.json")
    return breaks_list, optbinning_summary, optbinning_top_bins


def score_single_customer(
    sample: pd.DataFrame | pd.Series,
    runtime_artifacts: Dict[str, Any],
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> Dict[str, Any]:
    output_path = ensure_output_dir(output_dir)
    sample_df = sample.to_frame().T if isinstance(sample, pd.Series) else sample.copy()
    target = runtime_artifacts["target"]

    processed_sample = apply_preprocessor(sample_df, runtime_artifacts["preprocessor"], target=target)
    model_input = processed_sample[runtime_artifacts["selected_features"]].copy()

    woe_sample = sc.woebin_ply(model_input, runtime_artifacts["bins"], no_cores=1, print_step=0)
    score_detail = sc.scorecard_ply(model_input, runtime_artifacts["card"], only_total_score=False, print_step=0)

    predicted_probability = float(
        runtime_artifacts["model"].predict_proba(woe_sample[runtime_artifacts["model_features"]])[:, 1][0]
    )
    score_value = float(score_detail["score"].iloc[0])
    predicted_label = int(predicted_probability >= runtime_artifacts["threshold"])
    risk_band = assign_score_band(
        [score_value],
        runtime_artifacts["score_band_edges"],
        runtime_artifacts["score_band_labels"],
    ).iloc[0]

    contribution_rows = []
    for feature in runtime_artifacts["selected_features"]:
        points_column = f"{feature}_points"
        if points_column not in score_detail.columns:
            continue
        contribution_rows.append(
            {
                "feature": feature,
                "raw_value": model_input.iloc[0][feature],
                "points": float(score_detail.loc[score_detail.index[0], points_column]),
            }
        )
    contribution_table = pd.DataFrame(contribution_rows).sort_values(by="points", ascending=False, key=lambda series: series.abs())

    score_summary = pd.DataFrame(
        [
            {
                "row_id": str(sample_df.index[0]),
                "score": round(score_value, 2),
                "pred_probability": round(predicted_probability, 4),
                "predicted_label": predicted_label,
                "threshold": round(float(runtime_artifacts["threshold"]), 4),
                "risk_band": risk_band,
                "actual_target": int(sample_df[target].iloc[0]) if target in sample_df.columns else np.nan,
            }
        ]
    )

    save_dataframe(score_summary, output_path / "single_customer_score.csv", index=False)
    save_dataframe(contribution_table, output_path / "single_customer_contributions.csv", index=False)

    return {
        "score_summary": score_summary,
        "contribution_table": contribution_table,
        "processed_sample": model_input,
    }


def run_scorecard_pipeline(
    data: pd.DataFrame,
    target: str = DEFAULT_TARGET,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    random_state: int = 42,
    use_optbinning: bool = True,
    source_name: str = "sample_data",
    input_metadata: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)

    output_path = ensure_output_dir(output_dir)
    df = data.copy()
    df[target] = pd.to_numeric(df[target], errors="coerce").fillna(0).astype(int)
    save_dataframe(df, output_path / "input_dataset.csv", index=False)
    save_json(
        {
            "source_name": source_name,
            "target": target,
            "row_count": int(df.shape[0]),
            "column_count": int(df.shape[1]),
            "input_metadata": input_metadata or {},
        },
        output_path / "input_source.json",
    )

    train_raw, test_raw = train_test_split(
        df,
        test_size=0.3,
        random_state=random_state,
        stratify=df[target],
    )
    train_raw = train_raw.reset_index(drop=True)
    test_raw = test_raw.reset_index(drop=True)

    feature_types = detect_feature_types(train_raw, target=target)
    train_typed = coerce_feature_types(train_raw, feature_types=feature_types, target=target)
    test_typed = coerce_feature_types(test_raw, feature_types=feature_types, target=target)
    feature_profile = build_feature_profile(train_typed, feature_types=feature_types, target=target)

    quality_rules = derive_quality_rules(
        train_typed,
        feature_types=feature_types,
        target=target,
        missing_rate_limit=DATA_QUALITY_CONFIG["missing_rate_limit"],
    )
    train_quality_overview, train_quality_summary, train_quality_failed = run_data_quality_checks(
        train_typed,
        quality_rules=quality_rules,
        dataset_name="train_input",
    )
    test_quality_overview, test_quality_summary, test_quality_failed = run_data_quality_checks(
        test_typed,
        quality_rules=quality_rules,
        dataset_name="test_input",
    )
    quality_overview_df = pd.DataFrame([train_quality_overview, test_quality_overview])
    quality_summary_df = pd.concat([train_quality_summary, test_quality_summary], ignore_index=True)
    quality_failed_checks_df = pd.concat([train_quality_failed, test_quality_failed], ignore_index=True)

    train_processed, preprocessor, preprocessing_summary = fit_preprocessor(train_typed, feature_types=feature_types, target=target)
    test_processed = apply_preprocessor(test_typed, preprocessor=preprocessor, target=target)

    save_dataframe(feature_types, output_path / "feature_type_report.csv", index=False)
    save_dataframe(feature_profile, output_path / "feature_profile.csv", index=False)
    save_dataframe(preprocessing_summary, output_path / "preprocessing_summary.csv", index=False)
    save_json(preprocessor, output_path / "preprocessing_rules.json")
    save_json(quality_rules, output_path / "data_quality_rules.json")
    save_dataframe(quality_overview_df, output_path / "data_quality_overview.csv", index=False)
    save_dataframe(quality_summary_df, output_path / "data_quality_summary.csv", index=False)
    save_dataframe(quality_failed_checks_df, output_path / "data_quality_failed_checks.csv", index=False)
    save_dataframe(train_processed, output_path / "train_preprocessed.csv", index=False)
    save_dataframe(test_processed, output_path / "test_preprocessed.csv", index=False)

    base_features = feature_profile.loc[
        (feature_profile["missing_rate"] <= SELECTION_CONFIG["missing_rate_limit"])
        & (feature_profile["single_value_rate"] <= SELECTION_CONFIG["single_value_rate_limit"]),
        "feature",
    ].tolist()
    iv_report = _compute_iv_report(train_processed, target=target, candidate_features=base_features)
    iv_lookup = iv_report.set_index("feature")["iv"].to_dict()

    iv_selected_features = iv_report.loc[iv_report["iv"] >= SELECTION_CONFIG["iv_limit"], "feature"].tolist()
    dropped_by_correlation, correlation_pairs = _run_correlation_screen(
        train_processed,
        candidate_features=iv_selected_features,
        iv_lookup=iv_lookup,
        correlation_limit=SELECTION_CONFIG["correlation_limit"],
    )

    final_features = [feature for feature in iv_selected_features if feature not in dropped_by_correlation]
    if len(final_features) < SELECTION_CONFIG["minimum_feature_count"]:
        final_features = iv_report["feature"].head(max(SELECTION_CONFIG["minimum_feature_count"], min(len(iv_report), 8))).tolist()

    feature_selection_report = _build_feature_selection_report(
        feature_profile=feature_profile,
        iv_report=iv_report,
        dropped_by_correlation=dropped_by_correlation,
        final_features=final_features,
        config=SELECTION_CONFIG,
    )

    save_dataframe(iv_report, output_path / "iv_report.csv", index=False)
    save_dataframe(correlation_pairs, output_path / "correlation_pairs.csv", index=False)
    save_dataframe(feature_selection_report, output_path / "feature_selection_report.csv", index=False)
    save_dataframe(pd.DataFrame({"feature": final_features}), output_path / "selected_features.csv", index=False)

    optbinning_breaks, optbinning_summary, optbinning_top_bins = _build_optbinning_artifacts(
        train_df=train_processed,
        target=target,
        selected_features=final_features,
        output_dir=output_path,
    )

    model_train = train_processed[final_features + [target]].copy()
    model_test = test_processed[final_features + [target]].copy()
    breaks_list = optbinning_breaks if use_optbinning and optbinning_breaks else None

    bins = sc.woebin(
        model_train,
        y=target,
        x=final_features,
        breaks_list=breaks_list,
        positive="1",
        no_cores=1,
        print_step=0,
    )
    train_woe = sc.woebin_ply(model_train, bins, no_cores=1, print_step=0)
    test_woe = sc.woebin_ply(model_test, bins, no_cores=1, print_step=0)

    model_features = [column for column in train_woe.columns if column != target]
    logistic_model = LogisticRegression(max_iter=1000, solver="lbfgs")
    logistic_model.fit(train_woe[model_features], train_woe[target])

    train_pred = logistic_model.predict_proba(train_woe[model_features])[:, 1]
    test_pred = logistic_model.predict_proba(test_woe[model_features])[:, 1]

    train_auc = roc_auc_score(train_woe[target], train_pred)
    test_auc = roc_auc_score(test_woe[target], test_pred)
    train_ks = _compute_ks(train_woe[target], train_pred)
    test_ks = _compute_ks(test_woe[target], test_pred)

    threshold, _ = choose_optimal_threshold(train_woe[target], train_pred)
    test_pred_label = (test_pred >= threshold).astype(int)
    confusion_matrix_df = build_confusion_dataframe(test_woe[target], test_pred_label)

    pr_curve_df, average_precision = build_pr_curve_dataframe(test_woe[target], test_pred)
    lift_table = build_lift_table(test_woe[target], test_pred, bins=10)

    card = sc.scorecard(bins, logistic_model, model_features)
    scorecard_table = _save_scorecard_table(card, output_path)

    train_score_detail = sc.scorecard_ply(model_train[final_features], card, only_total_score=False, print_step=0)
    test_score_detail = sc.scorecard_ply(model_test[final_features], card, only_total_score=False, print_step=0)

    train_scored = train_processed[[target]].copy()
    train_scored["pred_probability"] = train_pred
    train_scored["score"] = train_score_detail["score"].values
    train_scored["sample_type"] = "train"

    test_scored = test_processed[[target]].copy()
    test_scored["pred_probability"] = test_pred
    test_scored["score"] = test_score_detail["score"].values
    test_scored["predicted_label"] = test_pred_label
    test_scored["sample_type"] = "test"

    score_band_edges, score_band_labels = create_score_band_edges(train_scored["score"], n_bands=5)
    train_scored["risk_band"] = assign_score_band(train_scored["score"], score_band_edges, score_band_labels)
    test_scored["risk_band"] = assign_score_band(test_scored["score"], score_band_edges, score_band_labels)

    psi_value, psi_table = calculate_psi(train_scored["score"], test_scored["score"], bins=10)
    feature_psi_summary, feature_psi_detail = calculate_feature_psi_table(
        reference_df=train_processed,
        current_df=test_processed,
        feature_types=feature_types,
        features=final_features,
        bins=10,
    )
    evidently_overview, evidently_drift_summary = run_evidently_drift_analysis(
        reference_df=train_processed,
        current_df=test_processed,
        monitored_columns=final_features,
        output_dir=output_path,
        report_name="evidently_drift_report",
    )
    stability_summary = build_stability_judgement(
        score_psi=float(psi_value),
        feature_psi_summary=feature_psi_summary,
        drift_share=float(evidently_overview["share_of_drifted_columns"]),
    )
    stability_summary.update(
        {
            "dataset_drift": bool(evidently_overview["dataset_drift"]),
            "drifted_feature_count": int(evidently_overview["number_of_drifted_columns"]),
            "monitored_feature_count": int(evidently_overview["number_of_columns"]),
            "train_bad_rate": round(float(train_processed[target].mean()), 4),
            "test_bad_rate": round(float(test_processed[target].mean()), 4),
            "bad_rate_delta": round(float(test_processed[target].mean() - train_processed[target].mean()), 4),
        }
    )
    coefficient_table = pd.DataFrame(
        {
            "feature_woe": model_features,
            "feature": [column.replace("_woe", "") for column in model_features],
            "coefficient": logistic_model.coef_[0],
        }
    ).sort_values(by="coefficient", ascending=False, key=lambda series: series.abs())
    score_band_summary = build_score_band_summary(pd.concat([train_scored, test_scored], ignore_index=True), target=target)

    save_dataframe(train_scored, output_path / "train_scored.csv", index=False)
    save_dataframe(test_scored, output_path / "test_scored.csv", index=False)
    save_dataframe(psi_table, output_path / "score_psi.csv", index=False)
    save_dataframe(feature_psi_summary, output_path / "feature_psi_summary.csv", index=False)
    save_dataframe(feature_psi_detail, output_path / "feature_psi_detail.csv", index=False)
    save_dataframe(evidently_drift_summary, output_path / "evidently_drift_summary.csv", index=False)
    save_dataframe(coefficient_table, output_path / "model_coefficients.csv", index=False)
    save_dataframe(confusion_matrix_df, output_path / "confusion_matrix.csv", index=False)
    save_dataframe(pr_curve_df, output_path / "pr_curve.csv", index=False)
    save_dataframe(lift_table, output_path / "lift_table.csv", index=False)
    save_dataframe(score_band_summary, output_path / "score_band_summary.csv", index=False)
    save_json(stability_summary, output_path / "stability_summary.json")

    score_distribution_fig = build_score_distribution_figure(train_scored, test_scored)
    coefficient_fig = build_coefficient_figure(coefficient_table)
    confusion_fig = build_confusion_matrix_figure(confusion_matrix_df)
    pr_curve_fig = build_pr_curve_figure(pr_curve_df, average_precision)
    lift_curve_fig = build_lift_curve_figure(lift_table)
    feature_psi_fig = build_feature_psi_figure(feature_psi_summary)
    drift_summary_fig = build_drift_summary_figure(evidently_drift_summary)
    quality_overview_fig = build_quality_overview_figure(quality_overview_df)

    save_plotly_figure(score_distribution_fig, output_path / "score_distribution.html")
    save_plotly_figure(coefficient_fig, output_path / "coefficient_importance.html")
    save_plotly_figure(confusion_fig, output_path / "confusion_matrix.html")
    save_plotly_figure(pr_curve_fig, output_path / "pr_curve.html")
    save_plotly_figure(lift_curve_fig, output_path / "lift_curve.html")
    save_plotly_figure(feature_psi_fig, output_path / "feature_psi_monitoring.html")
    save_plotly_figure(drift_summary_fig, output_path / "evidently_drift_summary.html")
    save_plotly_figure(quality_overview_fig, output_path / "data_quality_overview.html")

    metrics = {
        "train_auc": round(float(train_auc), 4),
        "test_auc": round(float(test_auc), 4),
        "train_ks": round(float(train_ks), 4),
        "test_ks": round(float(test_ks), 4),
        "average_precision": round(float(average_precision), 4),
        "score_psi": round(float(psi_value), 4),
        "max_feature_psi": round(float(feature_psi_summary["psi"].max()) if not feature_psi_summary.empty else 0.0, 4),
        "drift_share": round(float(evidently_overview["share_of_drifted_columns"]), 4),
        "stability_status": stability_summary["overall_status"],
        "train_quality_pass_rate": round(float(train_quality_overview["pass_rate"]), 4),
        "test_quality_pass_rate": round(float(test_quality_overview["pass_rate"]), 4),
        "classification_threshold": round(float(threshold), 4),
        "train_rows": int(train_processed.shape[0]),
        "test_rows": int(test_processed.shape[0]),
        "selected_feature_count": int(len(final_features)),
    }

    run_config = {
        "target": target,
        "random_state": random_state,
        "use_optbinning": use_optbinning,
        "selection_config": SELECTION_CONFIG,
    }
    save_json(metrics, output_path / "model_metrics.json")
    save_json(run_config, output_path / "run_config.json")

    runtime_artifacts = {
        "target": target,
        "preprocessor": preprocessor,
        "selected_features": final_features,
        "bins": bins,
        "card": card,
        "model": logistic_model,
        "model_features": model_features,
        "threshold": threshold,
        "score_band_edges": score_band_edges,
        "score_band_labels": score_band_labels,
    }
    demo_single_customer = score_single_customer(test_raw.iloc[[0]], runtime_artifacts, output_dir=output_path)

    result = {
        "data_overview": summarize_dataset(df, target=target),
        "metrics": metrics,
        "feature_types": feature_types,
        "feature_profile": feature_profile,
        "preprocessing_summary": preprocessing_summary,
        "iv_report": iv_report,
        "correlation_pairs": correlation_pairs,
        "feature_selection_report": feature_selection_report,
        "selected_features": final_features,
        "coefficient_table": coefficient_table,
        "scorecard_table": scorecard_table,
        "psi_table": psi_table,
        "feature_psi_summary": feature_psi_summary,
        "feature_psi_detail": feature_psi_detail,
        "evidently_overview": evidently_overview,
        "evidently_drift_summary": evidently_drift_summary,
        "stability_summary": stability_summary,
        "quality_rules": quality_rules,
        "quality_overview": quality_overview_df,
        "quality_summary": quality_summary_df,
        "quality_failed_checks": quality_failed_checks_df,
        "confusion_matrix": confusion_matrix_df,
        "pr_curve": pr_curve_df,
        "lift_table": lift_table,
        "score_band_summary": score_band_summary,
        "train_scored": train_scored,
        "test_scored": test_scored,
        "optbinning_summary": optbinning_summary,
        "optbinning_top_bins": optbinning_top_bins,
        "demo_single_customer": demo_single_customer,
        "runtime_artifacts": runtime_artifacts,
        "artifacts": list_output_files(output_path),
    }
    return result


if __name__ == "__main__":
    dataset = load_sample_data(output_dir=DEFAULT_OUTPUT_DIR)
    pipeline_result = run_scorecard_pipeline(dataset, output_dir=DEFAULT_OUTPUT_DIR, use_optbinning=True)
    print(json.dumps(pipeline_result["metrics"], indent=2, ensure_ascii=False))
