#!/usr/bin/env python3
"""
Generate hierarchical clustering plots showing relationships between complexity metrics and messages.

This module creates dendrograms and cluster visualizations showing:
1. How complexity metrics cluster together
2. How messages cluster based on complexity signatures
3. Temporal patterns in message clusters
4. Plot 5: Relationships between timestamps, complexity metrics, and message clusters

Usage:
    from visualization.clustering import generate_clustering_analysis_plots
    generate_clustering_analysis_plots(max_samples=1000, linkage_method='ward')
"""

import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from scipy.cluster import hierarchy
from scipy.spatial.distance import pdist, squareform
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

from .utils import (
    load_and_prepare_dataset, 
    ensure_output_dirs, 
    setup_plot_style,
    clean_metric_values,
    get_available_turn_metrics,
    PLOT_PALETTE,
    PLOT_COLORS,
    logger
)


def prepare_clustering_data(pandas_dataset_exploded, max_samples=1000):
    """
    Prepare data for clustering analysis by cleaning and sampling.
    
    Args:
        pandas_dataset_exploded: DataFrame with exploded conversation data
        max_samples: Maximum number of samples to use for clustering
        
    Returns:
        DataFrame: Cleaned data ready for clustering
    """
    logger.info("Preparing clustering data...")
    
    # Create a copy to avoid modifying original
    df = pandas_dataset_exploded.copy()
    
    # Get available metrics with the turn.turn_metrics prefix
    available_metric_names = get_available_turn_metrics(pandas_dataset_exploded)
    available_metrics = [f'turn.turn_metrics.{metric}' for metric in available_metric_names]
    available_metrics = [m for m in available_metrics if m in df.columns]
    
    if not available_metrics:
        logger.error("No clustering metrics found in dataset")
        return None, []
    
    logger.info(f"Found {len(available_metrics)} metrics for clustering: {[m.replace('turn.turn_metrics.', '') for m in available_metrics]}")
    
    # Clean each metric individually and create a mask for valid rows
    initial_count = len(df)
    valid_mask = pd.Series(True, index=df.index)
    
    for metric in available_metrics:
        try:
            cleaned_values = clean_metric_values(
                df[metric], 
                metric_name=metric.replace('turn.turn_metrics.', ''), 
                analysis_type="correlation"
            )
            # Update mask to include only rows with valid values for this metric
            metric_mask = df[metric].isin(cleaned_values)
            valid_mask = valid_mask & metric_mask
        except ValueError as e:
            logger.warning(f"Excluding metric {metric} from clustering: {e}")
            available_metrics.remove(metric)
    
    # Apply the mask to get clean data
    df_clean = df[valid_mask][available_metrics + ['turn.role', 'timestamp']].copy()
    cleaned_count = len(df_clean)
    
    logger.info(f"Removed {initial_count - cleaned_count} rows with problematic values")
    logger.info(f"Using {cleaned_count} records for clustering with {len(available_metrics)} metrics")
    
    # Sample data if too large
    if cleaned_count > max_samples:
        df_clean = df_clean.sample(n=max_samples, random_state=42)
        logger.info(f"Sampled {max_samples} records for performance")
    
    return df_clean, available_metrics


def plot_metric_clustering(df, metrics, output_dir="figures", linkage_method='ward'):
    """
    Create dendrogram showing how complexity metrics cluster together.
    
    Args:
        df: DataFrame with clustering data
        metrics: List of metric column names
        output_dir: Directory to save plots
        linkage_method: Hierarchical clustering linkage method
    """
    logger.info("Generating metric clustering dendrogram...")
    
    setup_plot_style()
    
    # Extract metric data and standardize
    metric_data = df[metrics].values
    scaler = StandardScaler()
    metric_data_scaled = scaler.fit_transform(metric_data)
    
    # Compute correlation matrix between metrics
    metric_corr = np.corrcoef(metric_data_scaled.T)
    
    # Convert correlation to distance (1 - |correlation|)
    metric_distances = 1 - np.abs(metric_corr)
    
    # Ensure symmetric distance matrix
    metric_distances = (metric_distances + metric_distances.T) / 2
    np.fill_diagonal(metric_distances, 0)  # Distance from metric to itself is 0
    
    # Perform hierarchical clustering on metrics using condensed distance matrix
    linkage_matrix = hierarchy.linkage(pdist(metric_data_scaled.T, metric='correlation'), method=linkage_method)
    
    # Create dendrogram
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Clean metric labels for display
    metric_labels = [m.replace('turn.turn_metrics.', '').replace('_', ' ').title() for m in metrics]
    
    dendrogram = hierarchy.dendrogram(
        linkage_matrix,
        labels=metric_labels,
        ax=ax,
        orientation='left',
        color_threshold=0.7 * max(linkage_matrix[:, 2]),
        leaf_font_size=10
    )
    
    ax.set_title('Hierarchical Clustering of Complexity Metrics', fontsize=14, fontweight='bold')
    ax.set_xlabel('Distance (1 - |Correlation|)')
    ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    
    # Save the plot
    filename = f"{output_dir}/metric_clustering_dendrogram.pdf"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    logger.info(f"Metric clustering dendrogram saved to {filename}")
    
    plt.close()
    
    return linkage_matrix


def plot_message_clustering(df, metrics, output_dir="figures", linkage_method='ward', max_clusters=100, random_seed=42):
    """
    Create dendrogram showing how messages cluster based on complexity signatures.
    
    Args:
        df: DataFrame with clustering data
        metrics: List of metric column names
        output_dir: Directory to save plots
        linkage_method: Hierarchical clustering linkage method
        max_clusters: Maximum number of clusters to display in dendrogram
    """
    logger.info("Generating message clustering dendrogram...")
    
    setup_plot_style()
    
    # Extract and standardize metric data
    metric_data = df[metrics].values
    scaler = StandardScaler()
    metric_data_scaled = scaler.fit_transform(metric_data)
    
    # If too many samples, use a subset for the dendrogram
    if len(metric_data_scaled) > max_clusters:
        # Sample preserving role distribution using current DataFrame indices
        sample_indices = []
        for role in ['user', 'assistant']:
            role_mask = df['turn.role'] == role
            role_indices = df[role_mask].index.tolist()
            if len(role_indices) > 0:
                n_samples = min(max_clusters // 2, len(role_indices))
                # Use seeded random state for reproducibility
                rng = np.random.RandomState(random_seed)
                sampled = rng.choice(role_indices, n_samples, replace=False)
                sample_indices.extend(sampled)
        
        sample_indices = sample_indices[:max_clusters]
        # Convert to array indices for metric_data_scaled (which uses positional indexing)
        array_indices = [df.index.get_loc(idx) for idx in sample_indices]
        metric_data_subset = metric_data_scaled[array_indices]
        df_subset = df.loc[sample_indices]
        logger.info(f"Using {len(sample_indices)} samples for message clustering visualization")
    else:
        metric_data_subset = metric_data_scaled
        df_subset = df
    
    # Perform hierarchical clustering on messages
    distances = pdist(metric_data_subset, metric='euclidean')
    linkage_matrix = hierarchy.linkage(distances, method=linkage_method)
    
    # Create dendrogram with role-based coloring
    fig, ax = plt.subplots(figsize=(15, 8))
    
    # Create labels showing role
    labels = [f"{role}" for role in df_subset['turn.role']]
    
    dendrogram = hierarchy.dendrogram(
        linkage_matrix,
        labels=labels,
        ax=ax,
        orientation='bottom',
        color_threshold=0.7 * max(linkage_matrix[:, 2]),
        leaf_font_size=8
    )
    
    ax.set_title('Hierarchical Clustering of Messages by Complexity Signature', fontsize=14, fontweight='bold')
    ax.set_ylabel('Distance')
    ax.set_xlabel('Messages (colored by role)')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Rotate x-axis labels for better readability
    plt.xticks(rotation=45, ha='right')
    
    plt.tight_layout()
    
    # Save the plot
    filename = f"{output_dir}/message_clustering_dendrogram.pdf"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    logger.info(f"Message clustering dendrogram saved to {filename}")
    
    plt.close()
    
    return linkage_matrix


def plot_cluster_temporal_analysis(df, metrics, output_dir="figures", n_clusters=5):
    """
    Create visualization showing temporal patterns in message clusters.
    
    Args:
        df: DataFrame with clustering data
        metrics: List of metric column names
        output_dir: Directory to save plots
        n_clusters: Number of clusters to identify
    """
    logger.info("Generating cluster temporal analysis...")
    
    setup_plot_style()
    
    # Extract and standardize metric data
    metric_data = df[metrics].values
    scaler = StandardScaler()
    metric_data_scaled = scaler.fit_transform(metric_data)
    
    # Perform hierarchical clustering
    distances = pdist(metric_data_scaled, metric='euclidean')
    linkage_matrix = hierarchy.linkage(distances, method='ward')
    
    # Get cluster assignments
    cluster_labels = hierarchy.fcluster(linkage_matrix, n_clusters, criterion='maxclust')
    
    # Add cluster labels to dataframe
    df_clustered = df.copy()
    df_clustered['cluster'] = cluster_labels
    
    # Convert timestamp to datetime if needed
    df_clustered['timestamp'] = pd.to_datetime(df_clustered['timestamp'])
    
    # Filter valid timestamps
    from datetime import datetime, timedelta
    min_valid_date = datetime(2020, 1, 1)
    max_valid_date = datetime.now() + timedelta(days=1)
    df_valid = df_clustered[
        (df_clustered['timestamp'] >= min_valid_date) & 
        (df_clustered['timestamp'] <= max_valid_date)
    ]
    
    if len(df_valid) == 0:
        logger.warning("No valid timestamps found for temporal cluster analysis")
        return
    
    # Create subplot for temporal cluster analysis
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    
    # Plot 1: Cluster distribution over time
    colors = plt.cm.Set3(np.linspace(0, 1, n_clusters))
    
    for i, cluster_id in enumerate(range(1, n_clusters + 1)):
        cluster_data = df_valid[df_valid['cluster'] == cluster_id]
        if len(cluster_data) > 0:
            ax1.scatter(
                cluster_data['timestamp'], 
                [cluster_id] * len(cluster_data),
                alpha=0.6, 
                s=20, 
                color=colors[i],
                label=f'Cluster {cluster_id} (n={len(cluster_data)})'
            )
    
    ax1.set_xlabel('Time')
    ax1.set_ylabel('Cluster ID')
    ax1.set_title('Message Clusters Over Time')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Cluster characteristics (mean values for each metric)
    cluster_means = df_clustered.groupby('cluster')[metrics].mean()
    
    # Use normalized values for comparison
    cluster_means_norm = (cluster_means - cluster_means.mean()) / cluster_means.std()
    
    im = ax2.imshow(cluster_means_norm.T, aspect='auto', cmap='RdBu_r', vmin=-2, vmax=2)
    
    # Set labels
    ax2.set_xticks(range(n_clusters))
    ax2.set_xticklabels([f'Cluster {i+1}' for i in range(n_clusters)])
    ax2.set_yticks(range(len(metrics)))
    ax2.set_yticklabels([m.replace('turn.turn_metrics.', '').replace('_', ' ').title() for m in metrics])
    ax2.set_title('Cluster Characteristics (Normalized Metric Values)')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax2)
    cbar.set_label('Normalized Value (Z-score)')
    
    plt.tight_layout()
    
    # Save the plot
    filename = f"{output_dir}/cluster_temporal_analysis.pdf"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    logger.info(f"Cluster temporal analysis saved to {filename}")
    
    plt.close()


def plot_temporal_complexity_dendrogram(df, metrics, output_dir="figures", linkage_method='ward', n_clusters=5, random_seed=42):
    """
    Create dendrogram showing hierarchical clustering of messages based on complexity metrics.
    This is Plot 5 from the visualization plan.
    
    Args:
        df: DataFrame with clustering data
        metrics: List of metric column names
        output_dir: Directory to save plots
        linkage_method: Hierarchical clustering linkage method
        n_clusters: Number of clusters to identify for analysis
    """
    logger.info("Generating hierarchical clustering dendrogram based on complexity metrics (Plot 5)...")
    
    setup_plot_style()
    
    # Extract and standardize metric data (complexity metrics only)
    metric_data = df[metrics].values
    scaler = StandardScaler()
    metric_data_scaled = scaler.fit_transform(metric_data)
    
    # Limit samples for dendrogram visualization (too many makes it unreadable)
    max_samples_viz = 100
    if len(metric_data_scaled) > max_samples_viz:
        # Sample preserving role distribution
        sample_indices = []
        for role in ['user', 'assistant']:
            role_mask = df['turn.role'] == role
            role_indices = df[role_mask].index.tolist()
            if len(role_indices) > 0:
                n_samples = min(max_samples_viz // 2, len(role_indices))
                # Use seeded random state for reproducibility
                rng = np.random.RandomState(random_seed)
                sampled = rng.choice(role_indices, n_samples, replace=False)
                sample_indices.extend(sampled)
        
        sample_indices = sample_indices[:max_samples_viz]
        # Convert to array indices for metric_data_scaled
        array_indices = [df.index.get_loc(idx) for idx in sample_indices]
        metric_data_subset = metric_data_scaled[array_indices]
        df_subset = df.loc[sample_indices]
        logger.info(f"Using {len(sample_indices)} samples for complexity-based dendrogram")
    else:
        metric_data_subset = metric_data_scaled
        df_subset = df
    
    # Perform hierarchical clustering based on complexity metrics only
    distances = pdist(metric_data_subset, metric='euclidean')
    linkage_matrix = hierarchy.linkage(distances, method=linkage_method)
    
    # Create the dendrogram plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 12))
    
    # Top plot: Main dendrogram
    # Create labels showing role and message index
    labels = []
    for idx, row in df_subset.iterrows():
        role = row['turn.role']
        labels.append(f"{role}_{idx}")
    
    dendrogram = hierarchy.dendrogram(
        linkage_matrix,
        labels=labels,
        ax=ax1,
        orientation='top',
        color_threshold=0.7 * max(linkage_matrix[:, 2]),
        leaf_font_size=6
    )
    
    ax1.set_title('Hierarchical Clustering: Messages by Complexity Metrics\n(Plot 5: Dendrogram showing relationships between complexity metrics and message clusters)', 
                  fontsize=14, fontweight='bold')
    ax1.set_ylabel('Distance')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Rotate x-axis labels for better readability
    plt.setp(ax1.get_xticklabels(), rotation=90, ha='center')
    
    # Bottom plot: Cluster characteristics based on complexity metrics
    # Get cluster assignments
    cluster_labels = hierarchy.fcluster(linkage_matrix, n_clusters, criterion='maxclust')
    
    # Add cluster labels to dataframe subset
    df_clustered = df_subset.copy()
    df_clustered['cluster'] = cluster_labels
    
    # Calculate mean complexity values for each cluster
    cluster_means = df_clustered.groupby('cluster')[metrics].mean()
    
    # Use normalized values for comparison
    cluster_means_norm = (cluster_means - cluster_means.mean()) / cluster_means.std()
    
    im = ax2.imshow(cluster_means_norm.T, aspect='auto', cmap='RdBu_r', vmin=-2, vmax=2)
    
    # Set labels
    ax2.set_xticks(range(n_clusters))
    ax2.set_xticklabels([f'Cluster {i+1}' for i in range(n_clusters)])
    ax2.set_yticks(range(len(metrics)))
    ax2.set_yticklabels([m.replace('turn.turn_metrics.', '').replace('_', ' ').title() for m in metrics])
    ax2.set_title('Cluster Characteristics: Complexity Metric Profiles')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax2)
    cbar.set_label('Normalized Complexity Value (Z-score)')
    
    plt.tight_layout()
    
    # Save the plot
    filename = f"{output_dir}/temporal_complexity_dendrogram.pdf"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    logger.info(f"Complexity-based clustering dendrogram (Plot 5) saved to {filename}")
    
    plt.close()
    
    return linkage_matrix


def generate_clustering_analysis_plots(dataset_config=None, max_samples=1000, linkage_method='ward', n_clusters=5, random_seed=42):
    """
    Generate all clustering analysis plots.
    
    Args:
        dataset_config: Dict with dataset configuration containing 'dataset_name' and 'use_reduced'
        max_samples: Maximum number of samples to use for clustering
        linkage_method: Hierarchical clustering linkage method
        n_clusters: Number of clusters for temporal analysis
        random_seed: Random seed for reproducible sampling
    """
    logger.info("Starting clustering analysis plot generation...")
    
    # Load and prepare data
    pandas_dataset, pandas_dataset_exploded = load_and_prepare_dataset(dataset_config)
    df, metrics = prepare_clustering_data(pandas_dataset_exploded, max_samples)
    
    if df is None or len(metrics) == 0:
        logger.error("No valid data available for clustering analysis")
        return
    
    # Ensure output directory exists
    ensure_output_dirs()
    
    # Generate different types of clustering plots
    logger.info(f"Using linkage method: {linkage_method}")
    
    # Metric clustering
    plot_metric_clustering(df, metrics, linkage_method=linkage_method)
    
    # Message clustering  
    plot_message_clustering(df, metrics, linkage_method=linkage_method, random_seed=random_seed)
    
    # Temporal cluster analysis
    plot_cluster_temporal_analysis(df, metrics, n_clusters=n_clusters)
    
    # Temporal-complexity dendrogram (Plot 5)
    plot_temporal_complexity_dendrogram(df, metrics, linkage_method=linkage_method, n_clusters=n_clusters, random_seed=random_seed)
    
    logger.info("Clustering analysis plots generation completed!")
