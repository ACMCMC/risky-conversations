import os
import time
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu
from statsmodels.stats.multitest import fdrcorrection
from .utils import logger

def test_temporal_complexity_significance(df, metrics, output_dir="tables", use_daily_means=False):
    """
    Perform statistical significance tests for temporal complexity patterns (all month pairs, all metrics).
    Stores all month-pair stats as rows (no arbitrary breakpoints).
    Args:
        df: DataFrame with temporal data including complexity metrics (already filtered by dataset)
        metrics: List of complexity metric column names (e.g. ['turn.turn_metrics.readability', ...])
        output_dir: Directory to save statistical results tables
        use_daily_means: If True, aggregate to daily means for speed; if False, use all data
    Returns:
        results_df, summary_df
    """
    start_time = time.time()
    logger.info("=== STARTING TEMPORAL COMPLEXITY STATISTICAL ANALYSIS ===")
    os.makedirs(output_dir, exist_ok=True)
    if not metrics:
        logger.warning("No complexity metrics provided for temporal analysis")
        return None, None
    logger.info(f"Found {len(metrics)} complexity metrics: {metrics}")
    logger.info(f"Total dataset size: {len(df):,} rows")
    logger.info(f"Using daily aggregation: {use_daily_means}")
    df = df.copy()
    df['month'] = df['timestamp'].dt.to_period('M')
    df['year_month'] = df['timestamp'].dt.strftime('%Y-%m')
    logger.info("Analyzing all month-pair comparisons for complexity trends...")
    def fast_cliffs_delta(x, y):
        n1, n2 = len(x), len(y)
        if n1 == 0 or n2 == 0:
            return np.nan
        greater = np.sum(x[:, None] > y[None, :])
        less = np.sum(x[:, None] < y[None, :])
        return (greater - less) / (n1 * n2)
    month_pair_results = []
    for metric in metrics:
        metric_name = metric.replace('turn.turn_metrics.', '')
        clean_mask = df[metric].notna() & np.isfinite(df[metric])
        clean_data = df[clean_mask].copy()
        if len(clean_data) < 100:
            logger.warning(f"  ❌ Insufficient data for {metric_name}: {len(clean_data)} samples (need ≥100)")
            continue
        for role in ['user', 'assistant']:
            role_data = clean_data[clean_data['turn.role'] == role].copy()
            if len(role_data) < 50:
                logger.warning(f"    ❌ Insufficient {role} data: {len(role_data)} samples")
                continue
            monthly_groups = {}
            for month_str, group in role_data.groupby('year_month'):
                month_data = group[metric].values
                month_data = month_data[np.isfinite(month_data)]
                if len(month_data) >= 10:
                    monthly_groups[month_str] = month_data
            if len(monthly_groups) < 2:
                logger.warning(f"    ❌ Need at least 2 months with sufficient data")
                continue
            if len(monthly_groups) >= 3:
                month_values = list(monthly_groups.values())
                kw_stat, kw_pvalue = kruskal(*month_values)
            else:
                kw_stat, kw_pvalue = np.nan, np.nan
            month_names = sorted(monthly_groups.keys())
            for i, month_a in enumerate(month_names):
                for j, month_b in enumerate(month_names):
                    if i < j:
                        data_a = monthly_groups[month_a]
                        data_b = monthly_groups[month_b]
                        mw_stat, mw_pvalue = mannwhitneyu(data_a, data_b, alternative='two-sided')
                        cliff_delta = fast_cliffs_delta(data_a, data_b)
                        mean_a, std_a = np.mean(data_a), np.std(data_a)
                        mean_b, std_b = np.mean(data_b), np.std(data_b)
                        median_a, median_b = np.median(data_a), np.median(data_b)
                        month_pair_results.append({
                            'metric': metric_name,
                            'role': role,
                            'month_a': month_a,
                            'month_b': month_b,
                            'mann_whitney_stat': mw_stat,
                            'mann_whitney_pvalue': mw_pvalue,
                            'cliffs_delta': cliff_delta,
                            'month_a_mean': mean_a,
                            'month_a_std': std_a,
                            'month_a_median': median_a,
                            'month_a_n': len(data_a),
                            'month_b_mean': mean_b,
                            'month_b_std': std_b,
                            'month_b_median': median_b,
                            'month_b_n': len(data_b),
                            'mean_difference': mean_b - mean_a,
                            'kruskal_wallis_stat': kw_stat,
                            'kruskal_wallis_pvalue': kw_pvalue,
                            'total_months_available': len(monthly_groups)
                        })
    if not month_pair_results:
        logger.error("No month-pair comparisons completed successfully")
        return None, None
    results_df = pd.DataFrame(month_pair_results)
    # FDR correction
    pvalues = results_df['mann_whitney_pvalue'].dropna()
    if len(pvalues) > 0:
        rejected, corrected = fdrcorrection(pvalues)
        results_df.loc[results_df['mann_whitney_pvalue'].notna(), 'mann_whitney_pvalue_fdr'] = corrected
        results_df.loc[results_df['mann_whitney_pvalue'].notna(), 'mw_significant'] = rejected
    def interpret_cliffs_delta(delta):
        if pd.isna(delta):
            return 'unknown'
        delta = abs(delta)
        if delta < 0.147:
            return 'negligible'
        elif delta < 0.33:
            return 'small'
        elif delta < 0.474:
            return 'medium'
        else:
            return 'large'
    results_df['effect_size_interpretation'] = results_df['cliffs_delta'].apply(interpret_cliffs_delta)
    numeric_cols = results_df.select_dtypes(include=[np.number]).columns
    results_df[numeric_cols] = results_df[numeric_cols].round(6)
    output_file = f"{output_dir}/temporal_complexity_month_pair_tests.csv"
    results_df.to_csv(output_file, index=False)
    logger.info(f"💾 Month-pair statistical test results saved to {output_file}")
    # Summary
    summary_results = []
    for role in ['user', 'assistant']:
        role_results = results_df[results_df['role'] == role]
        for metric in role_results['metric'].unique():
            metric_results = role_results[role_results['metric'] == metric]
            if len(metric_results) > 0:
                summary_results.append({
                    'role': role,
                    'metric': metric,
                    'total_month_pairs_tested': len(metric_results),
                    'significant_pairs_count': metric_results['mw_significant'].sum() if 'mw_significant' in metric_results.columns else 0,
                    'large_effect_sizes': (metric_results['effect_size_interpretation'] == 'large').sum(),
                    'medium_effect_sizes': (metric_results['effect_size_interpretation'] == 'medium').sum(),
                    'small_effect_sizes': (metric_results['effect_size_interpretation'] == 'small').sum(),
                    'avg_effect_size': metric_results['cliffs_delta'].abs().mean(),
                    'max_effect_size': metric_results['cliffs_delta'].abs().max(),
                    'months_available': metric_results['total_months_available'].iloc[0] if len(metric_results) > 0 else 0
                })
    summary_df = pd.DataFrame(summary_results)
    summary_df = summary_df.round(6)
    summary_file = f"{output_dir}/temporal_complexity_month_pair_summary.csv"
    summary_df.to_csv(summary_file, index=False)
    logger.info(f"💾 Month-pair summary statistics saved to {summary_file}")
    logger.info("🎉 TEMPORAL COMPLEXITY MONTH-PAIR ANALYSIS COMPLETED!")
    return results_df, summary_df
