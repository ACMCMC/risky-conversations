#!/usr/bin/env python3
"""
Generate temporal toxicity analysis plots.

This module creates specialized plots for analyzing toxicity patterns over time:
1. Toxicity levels over time for user vs assistant messages
2. Daily aggregated toxicity trends
3. Role-based toxicidef generate_temporal_toxicity_analysis(dataset_config=None, use_daily_means_for_stats=False):
"""

import pandas as pd
import numpy as np
import os
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from .utils import (
    load_and_prepare_dataset, 
    ensure_output_dirs, 
    setup_plot_style,
    PLOT_COLORS,
    logger
)
from .temporal import prepare_temporal_data


def plot_toxicity_over_time(df, output_dir="figures"):
    """
    Create plots showing toxicity levels over time for user vs assistant messages.
    
    Args:
        df: DataFrame with temporal data including toxicity metrics
        output_dir: Directory to save plots
    """
    logger.info("Generating toxicity over time plots...")
    
    # Check toxicity data availability
    toxicity_cols = [col for col in df.columns if 'toxicities.' in col]
    if not toxicity_cols:
        logger.warning("No toxicity data found in dataset")
        return
    
    setup_plot_style()
    
    # Get main toxicity metrics
    main_toxicity_metrics = ['toxicity', 'severe_toxicity', 'identity_attack', 'insult', 'threat', 'obscene', 'sexual_explicit']
    available_toxicity_metrics = [f'turn.toxicities.{metric}' for metric in main_toxicity_metrics if f'turn.toxicities.{metric}' in df.columns]
    
    if not available_toxicity_metrics:
        logger.warning("No standard toxicity metrics found")
        return
    
    # Create subplots - priority metrics get individual plots
    priority_metrics = [f'turn.toxicities.{metric}' for metric in ['toxicity', 'severe_toxicity'] if f'turn.toxicities.{metric}' in df.columns]
    other_metrics = [m for m in available_toxicity_metrics if m not in priority_metrics]
    
    n_plots = len(priority_metrics) + (1 if other_metrics else 0)
    fig, axes = plt.subplots(n_plots, 1, figsize=(14, 6*n_plots))
    if n_plots == 1:
        axes = [axes]
    
    role_colors = {'user': PLOT_COLORS[0], 'assistant': PLOT_COLORS[1]}
    plot_idx = 0
    
    # Plot priority metrics individually
    for metric in priority_metrics:
        ax = axes[plot_idx]
        display_metric = metric.replace('turn.toxicities.', '')
        
        # Plot trend lines by role
        for role in ['user', 'assistant']:
            role_data = df[df['turn.role'] == role].copy()
            if len(role_data) > 10:
                role_data = role_data.sort_values('timestamp')
                role_data['rolling_mean'] = role_data[metric].rolling(window=min(50, len(role_data)//5), center=True).mean()
                ax.plot(
                    role_data['timestamp'],
                    role_data['rolling_mean'],
                    color=role_colors[role],
                    linewidth=2,
                    alpha=0.8,
                    label=f'{role.capitalize()} trend'
                )
        
        # Only show x-axis labels on the bottom plot
        if plot_idx < n_plots - 1:
            ax.set_xlabel('')
            ax.set_xticklabels([])
        else:
            ax.set_xlabel('Time')
            ax.tick_params(axis='x', rotation=45)
            
        ax.set_ylabel(f'{display_metric.replace("_", " ").title()} Score')
        # We'll already write the title in the paper, let's not repeat it here
        # ax.set_title(f'{display_metric.replace("_", " ").title()} Over Time')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plot_idx += 1
    
    # Plot other metrics together
    if other_metrics:
        # This shouldn't happen, raise an exception
        raise RuntimeError("There shouldn't be any leftover metrics")
    
    plt.tight_layout()
    
    filename = f"{output_dir}/temporal_toxicity_trends.pdf"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    logger.info(f"Toxicity scatter plot saved to {filename}")
    plt.close()


def plot_toxicity_trends(df, output_dir="figures"):
    """
    Create daily aggregated toxicity trends showing patterns over time.
    Generate separate PDF files for each toxicity metric.
    
    Args:
        df: DataFrame with temporal data including toxicity metrics
        output_dir: Directory to save plots
    """
    logger.info("Generating toxicity trend plots...")
    
    # Check toxicity data availability
    toxicity_cols = [col for col in df.columns if 'toxicities.' in col]
    if not toxicity_cols:
        logger.warning("No toxicity data found in dataset")
        return
    
    setup_plot_style()
    
    # Ensure temporal output directory exists
    temporal_output_dir = f"{output_dir}/temporal"
    os.makedirs(temporal_output_dir, exist_ok=True)
    
    # Get all available toxicity metrics
    available_metrics = [col for col in df.columns if 'turn.toxicities.' in col]
    
    if not available_metrics:
        logger.warning("No toxicity metrics found")
        return
    
    # Create daily aggregations by role
    daily_data = []
    for role in ['user', 'assistant']:
        role_data = df[df['turn.role'] == role]
        if len(role_data) > 0:
            daily_role_stats = role_data.groupby('date')[available_metrics].agg(['mean', 'std', 'count']).reset_index()
            daily_role_stats['role'] = role
            daily_data.append(daily_role_stats)
    
    if not daily_data:
        logger.warning("No daily toxicity data available")
        return
    
    daily_stats = pd.concat(daily_data, ignore_index=True)
    daily_stats['date'] = pd.to_datetime(daily_stats['date'])
    
    role_colors = {'user': PLOT_COLORS[0], 'assistant': PLOT_COLORS[1]}
    
    # Helper function to create individual metric plots
    def create_toxicity_metric_plot(metric, role_filter, title_suffix, filename_suffix):
        """Create a single plot for one toxicity metric"""
        fig, ax = plt.subplots(1, 1, figsize=(12, 4))
        
        display_metric = metric.replace('turn.toxicities.', '')
        
        if role_filter == 'both':  # Combined chart
            roles_to_plot = ['user', 'assistant']
        else:  # Single role chart
            roles_to_plot = [role_filter]
        
        # Plot trend lines for each role
        for role in roles_to_plot:
            role_data = daily_stats[daily_stats['role'] == role].copy()
            if len(role_data) > 0:
                role_data = role_data.sort_values('date')
                
                mean_values = role_data[(metric, 'mean')]
                std_values = role_data[(metric, 'std')]
                count_values = role_data[(metric, 'count')]
                
                # Plot mean with variable-sized markers
                # Commented out because it doesn't look good with large datasets, let's use lines instead
                # ax.scatter(
                #     role_data['date'], 
                #     mean_values,
                #     c=role_colors[role],
                #     label=f'{role.capitalize()} messages',
                #     edgecolors='white',
                #     linewidth=0.5
                # )
                
                # Add connecting lines
                ax.plot(
                    role_data['date'], 
                    mean_values,
                    color=role_colors[role],
                    linewidth=2,
                    alpha=0.7
                )
                
                # Add confidence band
                ax.fill_between(
                    role_data['date'],
                    mean_values - std_values,
                    mean_values + std_values,
                    alpha=0.2,
                    color=role_colors[role]
                )
        
        # Customize plot
        # Disabling cause it's obvious
        # ax.set_xlabel('Date')
        ax.set_ylabel(f'Daily Mean {display_metric.replace("_", " ").title()}')
        # We'll already write the title in the paper, let's not repeat it here
        # ax.set_title(f'{display_metric.replace("_", " ").title()} Trends Over Time {title_suffix}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        # Save individual plot
        safe_metric_name = display_metric.replace('/', '_').replace(' ', '_')
        filename = f"{temporal_output_dir}/temporal_toxicity_trends_{safe_metric_name}_{filename_suffix}.pdf"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        logger.info(f"Toxicity trend plot saved to {filename}")
        plt.close()
        
        return filename
    
    # Generate individual plots for each metric and role combination
    plot_configs = [
        ('user', '(User Messages)', 'user'),
        ('assistant', '(Assistant Messages)', 'assistant'),  
        ('both', '(Combined)', 'combined')
    ]
    
    generated_files = []
    for role_filter, title_suffix, filename_suffix in plot_configs:
        logger.info(f"Generating toxicity trends for {role_filter} messages...")
        for metric in available_metrics:
            try:
                filename = create_toxicity_metric_plot(metric, role_filter, title_suffix, filename_suffix)
                generated_files.append(filename)
            except Exception as e:
                logger.error(f"Error generating toxicity plot for {metric} ({role_filter}): {e}")
    
    logger.info(f"Generated {len(generated_files)} individual toxicity trend plots in {temporal_output_dir}")
    
    return generated_files
    logger.info(f"Toxicity trends plot saved to {filename}")
    plt.close()


def plot_monthly_pairwise_heatmaps(results_df, output_dir="figures/temporal"):
    """
    For each toxicity metric and role, plot a heatmap of p-values and Cliff's delta for all month pairs.
    Annotate with numbers, use raw p-values, and do not add titles.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    os.makedirs(output_dir, exist_ok=True)
    metrics = results_df['metric'].unique()
    roles = results_df['role'].unique()
    for metric in metrics:
        for role in roles:
            df_sub = results_df[(results_df['metric'] == metric) & (results_df['role'] == role)]
            if df_sub.empty:
                continue
            months = sorted(set(df_sub['month_a']).union(set(df_sub['month_b'])))
            month_idx = {m: i for i, m in enumerate(months)}
            n = len(months)
            # Build matrices
            p_matrix = np.full((n, n), np.nan)
            delta_matrix = np.full((n, n), np.nan)
            for _, row in df_sub.iterrows():
                i, j = month_idx[row['month_a']], month_idx[row['month_b']]
                p_matrix[i, j] = row['mann_whitney_pvalue']
                delta_matrix[i, j] = row['cliffs_delta']
            # Symmetrize for visualization
            for i in range(n):
                for j in range(n):
                    if np.isnan(p_matrix[i, j]) and not np.isnan(p_matrix[j, i]):
                        p_matrix[i, j] = p_matrix[j, i]
                    if np.isnan(delta_matrix[i, j]) and not np.isnan(delta_matrix[j, i]):
                        delta_matrix[i, j] = -delta_matrix[j, i]
            # Plot p-value heatmap (raw, with numbers, no title)
            plt.figure(figsize=(n, n))
            sns.heatmap(p_matrix, annot=True, fmt='.3f', cmap='YlOrRd', xticklabels=months, yticklabels=months, cbar=True)
            plt.xlabel("Month")
            plt.ylabel("Month")
            plt.tight_layout()
            plt.savefig(f"{output_dir}/monthly_pairwise_pvalue_{metric}_{role}.pdf")
            plt.close()
            # Plot Cliff's delta heatmap (with numbers, no title)
            plt.figure(figsize=(n, n))
            sns.heatmap(delta_matrix, annot=True, fmt='.3f', center=0, cmap='coolwarm', xticklabels=months, yticklabels=months, cbar=True)
            plt.xlabel("Month")
            plt.ylabel("Month")
            plt.tight_layout()
            plt.savefig(f"{output_dir}/monthly_pairwise_cliffs_delta_{metric}_{role}.pdf")
            plt.close()


def generate_temporal_toxicity_analysis(dataset_config=None, use_daily_means_for_stats=False):
    """
    Generate temporal toxicity analysis plots and statistical tests.
    
    Args:
        dataset_config: Dict with dataset configuration containing 'dataset_name' and 'filter_datasets'
        use_daily_means_for_stats: Whether to use daily means for statistical tests (default: False, use all data)
    """
    logger.info("Starting temporal toxicity analysis plot generation...")
    
    # Load and prepare data
    pandas_dataset, pandas_dataset_exploded = load_and_prepare_dataset(dataset_config)
    df = prepare_temporal_data(pandas_dataset_exploded)
    
    # Check toxicity data availability
    toxicity_cols = [col for col in df.columns if 'toxicities.' in col]
    if not toxicity_cols:
        logger.error("No toxicity data found in dataset. Cannot generate toxicity plots.")
        return
    
    logger.info(f"Found toxicity columns: {[col.replace('turn.toxicities.', '') for col in toxicity_cols]}")
    
    # Clean toxicity data - remove invalid values
    initial_count = len(df)
    for col in toxicity_cols:
        df = df[df[col].notna() & (df[col] >= 0)]
    
    final_count = len(df)
    logger.info(f"Removed {initial_count - final_count} rows with invalid toxicity values")
    
    # Ensure output directory exists
    ensure_output_dirs()
    
    # Generate toxicity trends plot
    plot_toxicity_trends(df)
    
    # Import and run statistical significance testing
    from .temporal import test_temporal_toxicity_significance
    results_df, _ = test_temporal_toxicity_significance(df, use_daily_means=use_daily_means_for_stats)
    # Plot monthly pairwise heatmaps
    if results_df is not None:
        plot_monthly_pairwise_heatmaps(results_df)
    logger.info("Temporal toxicity analysis completed!")
