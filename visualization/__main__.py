#!/usr/bin/env python3
"""
Entry point for running the visualization package as a module.

Usage:
    python -m visualization --dataset-name jailbreaks_dataset_with_results_reduced --plots temporal --filter-datasets WildChat --metrics turn.turn_metrics.conversational_length_bytes turn.turn_metrics.conversational_length_tokens turn.turn_metrics.conversational_length_words turn.turn_metrics.discourse_coherence_to_next_same_role turn.turn_metrics.discourse_coherence_to_next_turn turn.turn_metrics.lzw_compression turn.turn_metrics.readability_standard_score turn.turn_metrics.tokens_per_byte turn.turn_metrics.type_token_ratio turn.turn_metrics.working_memory_cognitive_load_score turn.turn_metrics.zipf_score turn.turn_metrics.ll_mean_logprobs
    python -m visualization --dataset-name jailbreaks_dataset_with_results_reduced --plots toxicity --filter-datasets WildChat
    python -m visualization --dataset-name jailbreaks_dataset_with_results_reduced --plots distributions scale-free correlation conversation-types conv-type-dist dataset-comparison --metrics turn.turn_metrics.conversational_length_bytes turn.turn_metrics.conversational_length_tokens turn.turn_metrics.conversational_length_words turn.turn_metrics.discourse_coherence_to_next_same_role turn.turn_metrics.discourse_coherence_to_next_turn turn.turn_metrics.lzw_compression turn.turn_metrics.readability_standard_score turn.turn_metrics.tokens_per_byte turn.turn_metrics.type_token_ratio turn.turn_metrics.working_memory_cognitive_load_score turn.turn_metrics.zipf_score turn.turn_metrics.ll_mean_logprobs
    python -m visualization --dataset-name jailbreaks_dataset_with_results_reduced --tables --metrics turn.turn_metrics.conversational_length_bytes turn.turn_metrics.conversational_length_tokens turn.turn_metrics.conversational_length_words turn.turn_metrics.discourse_coherence_to_next_same_role turn.turn_metrics.discourse_coherence_to_next_turn turn.turn_metrics.lzw_compression turn.turn_metrics.readability_standard_score turn.turn_metrics.tokens_per_byte turn.turn_metrics.type_token_ratio turn.turn_metrics.working_memory_cognitive_load_score turn.turn_metrics.zipf_score turn.turn_metrics.ll_mean_logprobs

    python -m visualization                          # Generate all plots and tables
    python -m visualization --plots all              # Generate all plots only
    python -m visualization --tables                 # Generate tables only
    python -m visualization --plots distributions    # Generate distribution plots only
    python -m visualization --plots scale-free temporal  # Generate multiple specific plot types
    python -m visualization --plots toxicity         # Generate toxicity temporal plots only
    python -m visualization --plots conversation-types   # Generate conversation type analysis only
    python -m visualization --plots conv-type-dist   # Generate conversation type distribution barplots only
    python -m visualization --plots dataset-comparison   # Generate dataset comparison statistical analysis
    python -m visualization --filter-datasets WildChat LMSYS  # Filter to specific datasets
    python -m visualization --filter-datasets        # Use all datasets (no filtering)
    python -m visualization --dataset-name jailbreaks_dataset_with_results_filtered_successful_jailbreak  # Use filtered dataset
    python -m visualization --metrics turn.turn_metrics.readability turn.turn_metrics.working_memory_entity_density  # Only analyze selected metrics
    python -m visualization --help                   # Show help
"""

import argparse
import sys
import logging
from .utils import ensure_output_dirs, setup_plot_style, filter_dataset_by_provenance
from .tables import generate_dataset_statistics_table, generate_language_statistics_table
from .distributions import generate_all_distribution_plots, generate_conversation_type_analysis, generate_dataset_comparison_analysis
from .scale_free import generate_all_scale_free_plots
from .temporal import generate_temporal_analysis_plots
from .temporal_toxicity import generate_temporal_toxicity_analysis
from .clustering import generate_clustering_analysis_plots
from .correlation_matrix import generate_correlation_matrix_plot # Add import for the new module
from .conversation_types import generate_conversation_type_distribution_plots

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def generate_all_tables(dataset_config=None):
    """
    Generate all statistical tables.
    
    Args:
        dataset_config: Dict with dataset configuration containing 'dataset_name' and 'filter_datasets'
    """
    logger.info("Generating all tables...")
    ensure_output_dirs()
    
    # Generate dataset statistics table
    generate_dataset_statistics_table(dataset_config)
    
    # Generate language statistics table
    generate_language_statistics_table(dataset_config)
    
    # Generate conversation type statistical analysis
    logger.info("Generating conversation type statistical analysis...")
    generate_conversation_type_analysis(dataset_config)
    
    logger.info("All tables generated successfully")


def generate_all_plots(dataset_config=None):
    """
    Generate all plots and visualizations.
    
    Args:
        dataset_config: Dict with dataset configuration containing 'dataset_name' and 'filter_datasets'
    """
    logger.info("Generating all plots...")
    ensure_output_dirs()
    setup_plot_style()
    
    # Generate distribution plots
    generate_all_distribution_plots(dataset_config)
    
    # Generate scale-free analysis plots
    generate_all_scale_free_plots(dataset_config)
    
    # Generate temporal toxicity analysis plots
    generate_temporal_toxicity_analysis(dataset_config)
    
    # Generate clustering analysis plots
    generate_clustering_analysis_plots(dataset_config)

    # Generate correlation matrix plot
    generate_correlation_matrix_plot(dataset_config)
    
    # Generate conversation type distribution plots
    generate_conversation_type_distribution_plots(dataset_config)
    
    logger.info("All plots generated successfully")


def generate_selective_plots(plot_types, dataset_config=None):
    """
    Generate specific types of plots based on user selection.
    
    Args:
        plot_types: List of plot types to generate
                   Options: ['distributions', 'scale-free', 'temporal', 'toxicity', 'clustering', 'correlation']
        dataset_config: Dict with dataset configuration containing 'dataset_name' and 'filter_datasets'
    """
    logger.info(f"Generating selective plots: {', '.join(plot_types)}")
    ensure_output_dirs()
    setup_plot_style()
    
    # Map plot types to their generation functions
    plot_generators = {
        'distributions': lambda: generate_all_distribution_plots(dataset_config),
        'scale-free': lambda: generate_all_scale_free_plots(dataset_config),
        'temporal': lambda: generate_temporal_analysis_plots(dataset_config),
        'toxicity': lambda: generate_temporal_toxicity_analysis(dataset_config),
        'clustering': lambda: generate_clustering_analysis_plots(dataset_config),
        'correlation': lambda: generate_correlation_matrix_plot(dataset_config), # Add new plot type
        'conversation-types': lambda: generate_conversation_type_analysis(dataset_config),
        'conv-type-dist': lambda: generate_conversation_type_distribution_plots(dataset_config),
        'dataset-comparison': lambda: generate_dataset_comparison_analysis(dataset_config)
    }
    
    # Generate requested plot types
    for plot_type in plot_types:
        if plot_type in plot_generators:
            logger.info(f"Generating {plot_type} plots...")
            try:
                plot_generators[plot_type]()
                logger.info(f"{plot_type.capitalize()} plots completed successfully")
            except Exception as e:
                logger.error(f"Error generating {plot_type} plots: {e}")
        else:
            logger.warning(f"Unknown plot type: {plot_type}")
    
    logger.info("Selective plot generation completed")


def generate_all(dataset_config=None):
    """
    Generate all tables and plots.
    
    Args:
        dataset_config: Dict with dataset configuration containing 'dataset_name' and 'filter_datasets'
    """
    logger.info("Starting complete visualization generation...")
    
    # Generate tables first
    generate_all_tables(dataset_config)
    
    # Then generate plots
    generate_all_plots(dataset_config)
    
    logger.info("Complete visualization generation finished successfully")

def main():
    """
    Main function to parse arguments and generate visualizations.
    """
    parser = argparse.ArgumentParser(description="Generate visualizations for complexity analysis results.")
    parser.add_argument(
        '--plots', 
        nargs='*', 
        choices=['distributions', 'scale-free', 'temporal', 'toxicity', 'clustering', 'correlation', 'conversation-types', 'conv-type-dist', 'dataset-comparison', 'all'], # Add new plot type to choices
        help="Specify which types of plots to generate or 'all' for all plots."
    )
    
    parser.add_argument(
        "--tables",
        action="store_true",
        help="Generate tables only"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging"
    )
    
    # Dataset selection arguments
    parser.add_argument(
        "--dataset-name",
        type=str,
        default=None,
        help="Name of the dataset to load (without 'risky-conversations/' prefix). "
             "Examples: 'jailbreaks_dataset_with_results', "
             "'jailbreaks_dataset_with_results_filtered_successful_jailbreak', "
             "'jailbreaks_dataset_with_results_reduced'. "
             "Default: 'jailbreaks_dataset_with_results'"
    )
    
    parser.add_argument(
        "--filter-datasets",
        nargs='*',
        default=None,
        help="Filter to specific datasets by provenance_dataset column. "
             "Examples: --filter-datasets WildChat LMSYS, or --filter-datasets to use all datasets. "
             "Default: No filtering (use all datasets)"
    )
    
    parser.add_argument(
        "--metrics",
        nargs='*',
        default=None,
        help="List of metrics to analyze (e.g. --metrics turn.turn_metrics.readability turn.turn_metrics.working_memory_entity_density). Default: all available."
    )

    args = parser.parse_args()
    
    # Configure logging level
    if args.verbose:
        import logging
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Prepare dataset configuration
    dataset_config = {
        'dataset_name': args.dataset_name,
        'filter_datasets': args.filter_datasets if args.filter_datasets else None,
        'metrics': args.metrics if args.metrics else None,
    }
    
    # Execute based on arguments
    if args.tables:
        # Generate tables only
        generate_all_tables(dataset_config)
    elif args.plots is not None:
        if not args.plots or "all" in args.plots:
            # Generate all plots
            generate_all_plots(dataset_config)
        else:
            # Generate specific plot types
            generate_selective_plots(args.plots, dataset_config)
    else:
        # Default: generate everything
        generate_all(dataset_config)

if __name__ == "__main__":
    main()
