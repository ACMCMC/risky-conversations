"""
Visualization package for risky conversations analysis.

This package provides utilities and functions for generating plots and tables
to analyze risky conversations data including complexity distributions,
scale-free properties, temporal patterns, and clustering analysis.
"""

# Main orchestrator functions
from .__main__ import generate_all, generate_all_plots, generate_all_tables, generate_selective_plots

# Individual module functions for fine-grained control
from .tables import generate_dataset_statistics_table
from .distributions import (
    plot_complexity_scores_distribution,
    generate_all_distribution_plots
)
from .scale_free import (
    plot_scale_free_analysis,
    print_scale_free_summary,
    generate_all_scale_free_plots
)
from .temporal import (
    prepare_temporal_data,
    plot_complexity_over_time,
    plot_temporal_trends,
    generate_temporal_analysis_plots
)
from .temporal_toxicity import (
    plot_toxicity_over_time,
    plot_toxicity_trends,
    generate_temporal_toxicity_analysis
)
from .clustering import (
    prepare_clustering_data,
    plot_metric_clustering,
    plot_message_clustering,
    plot_cluster_temporal_analysis,
    plot_temporal_complexity_dendrogram,
    generate_clustering_analysis_plots
)

# Utility functions
from .utils import (
    load_and_prepare_dataset,
    ensure_output_dirs,
    setup_plot_style,
    PLOT_PALETTE,
    PLOT_COLORS,
    TURN_METRICS
)

# Package metadata
__version__ = "1.0.0"
__author__ = "ACMCMC"
__description__ = "Visualization tools for risky conversations data analysis"

# Define what gets imported with "from visualization import *"
__all__ = [
    # Main orchestrator functions
    "generate_all",
    "generate_all_plots", 
    "generate_all_tables",
    "generate_selective_plots",
    
    # Individual plotting functions
    "generate_dataset_statistics_table",
    "plot_complexity_scores_distribution",
    "generate_all_distribution_plots",
    "plot_scale_free_analysis",
    "print_scale_free_summary",
    "generate_all_scale_free_plots",
    "prepare_temporal_data",
    "plot_complexity_over_time",
    "plot_temporal_trends",
    "plot_hourly_patterns",
    "generate_temporal_analysis_plots",
    "plot_toxicity_over_time",
    "plot_toxicity_trends",
    "generate_temporal_toxicity_analysis",
    "plot_conversation_type_distribution_by_dataset",
    "prepare_clustering_data",
    "plot_metric_clustering",
    "plot_message_clustering",
    "plot_cluster_temporal_analysis",
    "plot_temporal_complexity_dendrogram",
    "generate_clustering_analysis_plots",
    
    # Utility functions and constants
    "load_and_prepare_dataset",
    "ensure_output_dirs",
    "setup_plot_style",
    "PLOT_PALETTE",
    "PLOT_COLORS",
    "TURN_METRICS"
]
