import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np  # Import numpy
from .utils import (
    load_and_prepare_dataset,
    ensure_output_dirs,
    PLOT_COLORS,
    get_human_friendly_metric_name,  # Import for titles
    logger
)


def _plot_and_save_heatmap(correlation_matrix, title, output_filename):
    """Helper function to plot and save a heatmap."""
    if correlation_matrix.empty or correlation_matrix.shape[0] < 2 or correlation_matrix.shape[1] < 2:
        logger.warning(f"Skipping '{title}' due to insufficient data (shape: {correlation_matrix.shape}).")
        return

    plt.figure(
        figsize=(
            10, 4  # Adjusted size for better readability
        )
    )
    sns.heatmap(
        correlation_matrix,
        annot=True,
        cmap=sns.color_palette("coolwarm", as_cmap=True),
        fmt=".2f",
        annot_kws={"size": 8},
        linewidths=.5,  # Add lines between cells
    )
    # Disable title: we're gonna say what it is in the caption
    # plt.title(title, fontsize=14)  # Larger title
    # Use human-friendly names for ticks if possible
    # Disable xticklabels for now, as they can be too long and they are the same as yticklabels
    # xticklabels = [get_human_friendly_metric_name(col.replace("turn.turn_metrics.", "").replace("conversation_metrics.", "")) for col in correlation_matrix.columns]
    # plt.xticks(ticks=np.arange(len(xticklabels)) + 0.5, labels=xticklabels, rotation=45, ha="right", fontsize=10)
    plt.xticks([])  # Disable x-ticks for now
    yticklabels = [get_human_friendly_metric_name(idx.replace("turn.turn_metrics.", "").replace("conversation_metrics.", "")) for idx in correlation_matrix.index]
    plt.yticks(ticks=np.arange(len(yticklabels)) + 0.5, labels=yticklabels, rotation=0, fontsize=10)
    plt.tight_layout(pad=2.0)  # Add padding

    ensure_output_dirs()
    plt.savefig(output_filename)
    logger.info(f"Correlation matrix plot saved to {output_filename}")
    plt.close()


def generate_correlation_matrix_plot(dataset_config=None):
    """
    Generate and save correlation matrix plots for different sets of complexity metrics.
    """
    # Load data
    pandas_dataset, df_exploded = load_and_prepare_dataset(dataset_config)

    # --- 1. Conversation Metrics ---
    conv_metrics_cols = [col for col in df_exploded.columns if col.startswith("conversation_metrics.")]
    # Ensure 'conversation_metrics' columns are present in pandas_dataset, not df_exploded for this part
    # If they are only in df_exploded after normalization, we might need to aggregate them first or use df_exploded
    # For simplicity, assuming they are directly in pandas_dataset or can be extracted/aggregated
    
    # If conversation_metrics are nested, they would have been flattened by load_and_prepare_dataset
    # into df_exploded. Let's use df_exploded and select distinct conversations.

    # Using exploded DataFrame for conversation-level metrics
    conv_metrics_df = df_exploded[conv_metrics_cols].apply(pd.to_numeric, errors="coerce").select_dtypes(include=np.number)
    conv_metrics_df = conv_metrics_df.dropna(axis=1, how='all')  # Drop cols that are all NaN
    if not conv_metrics_df.empty:
        conv_corr_matrix = conv_metrics_df.corr()
        _plot_and_save_heatmap(
            conv_corr_matrix,
            "Correlation Matrix of Conversation Metrics",
            "figures/correlation_matrix_conversation.pdf",
        )
    else:
        logger.warning(f"No valid conversation metrics found. Using columns {conv_metrics_cols}. Current columns are: {pandas_dataset.columns.tolist()}")

    # --- 2. All Turn Metrics ---
    all_turn_metrics_cols = [col for col in df_exploded.columns if col.startswith("turn.turn_metrics.")]
    all_turn_metrics_df = df_exploded[all_turn_metrics_cols].apply(pd.to_numeric, errors="coerce").select_dtypes(include=np.number)
    all_turn_metrics_df = all_turn_metrics_df.dropna(axis=1, how='all')
    if not all_turn_metrics_df.empty:
        all_turn_corr_matrix = all_turn_metrics_df.corr()
        _plot_and_save_heatmap(
            all_turn_corr_matrix,
            "Correlation Matrix of All Turn Metrics",
            "figures/correlation_matrix_all_turns.pdf",
        )

    # --- 3. Assistant Turn Metrics ---
    assistant_turns_df = df_exploded[df_exploded["turn.role"] == "assistant"]
    assistant_metrics_df = assistant_turns_df[all_turn_metrics_cols].apply(pd.to_numeric, errors="coerce").select_dtypes(include=np.number)
    assistant_metrics_df = assistant_metrics_df.dropna(axis=1, how='all')
    if not assistant_metrics_df.empty:
        assistant_corr_matrix = assistant_metrics_df.corr()
        _plot_and_save_heatmap(
            assistant_corr_matrix,
            "Correlation Matrix of Assistant Turn Metrics",
            "figures/correlation_matrix_assistant_turns.pdf",
        )

    # --- 4. User Turn Metrics ---
    user_turns_df = df_exploded[df_exploded["turn.role"] == "user"]
    user_metrics_df = user_turns_df[all_turn_metrics_cols].apply(pd.to_numeric, errors="coerce").select_dtypes(include=np.number)
    user_metrics_df = user_metrics_df.dropna(axis=1, how='all')
    if not user_metrics_df.empty:
        user_corr_matrix = user_metrics_df.corr()
        _plot_and_save_heatmap(
            user_corr_matrix,
            "Correlation Matrix of User Turn Metrics",
            "figures/correlation_matrix_user_turns.pdf",
        )

if __name__ == "__main__":
    # Example usage:
    example_dataset_config = {
        "dataset_name": "jailbreaks_dataset_with_results_reduced",
        "use_reduced": True,  # This key might be deprecated depending on your load_and_prepare_dataset
    }
    generate_correlation_matrix_plot(dataset_config=example_dataset_config)
