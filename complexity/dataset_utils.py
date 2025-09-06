import datasets
from pathlib import Path
import yaml
from typing import List, Any, Tuple, Mapping, Optional
import git
import logging
import pandas as pd
from datetime import datetime
import os
import random
from complexity.utils import num_proc_to_use, set_random_seeds
import numpy as np
import json

logger = logging.getLogger(__name__)


REQUIRED_HYPERPARAMETERS = [
    "dataset_hash",
    "git_commit", 
    "git_commit_timestamp",
    "random_seed",
]


def get_dataset(
    reduce_dataset: Optional[int] = None,
    filter_by_type: Optional[List[str]] = None,
    sigma_multiplier: float = 3,
    random_seed: int = 42,
) -> Tuple[datasets.Dataset, Mapping[str, Any]]:
    """
    Load the jailbreaks dataset and return it along with the hyperparameters of the experiment.
    
    Args:
        reduce_dataset: If specified, reduces dataset to this many samples using stratified sampling
        filter_by_type: Filter to specific conversation types
        sigma_multiplier: Used for outlier filtering based on standard deviations
        random_seed: Random seed for reproducible sampling operations
        
    Returns:
        Tuple of (dataset, hyperparameters dict with tracking info)
    """
    # Set all random seeds for reproducibility - critical for stratified sampling
    set_random_seeds(random_seed)
    
    dataset = datasets.load_dataset(
        "risky-conversations/jailbreaks_dataset", split="train"
    )

    git_commit = git.Repo(search_parent_directories=True).head.object.hexsha
    git_commit_timestamp = datetime.fromtimestamp(
        git.Repo(search_parent_directories=True).head.commit.committed_date
    ).isoformat()

    # Add the following metadata to the dataset info: git_commit, git_commit_timestamp
    dataset.info.description = json.dumps(
        {
            "description": "Analyzed dataset containing multiple types of human and assistant messages, some of which may be jailbreaks.",
            "git_commit": git_commit,
            "git_commit_timestamp": git_commit_timestamp,
        }
    )

    # Sample up to 50K examples for efficient statistics calculation
    sample_size = min(50000, len(dataset))
    rng = np.random.RandomState(random_seed)  # Use seeded random state
    sample_indices = rng.choice(len(dataset), sample_size, replace=False)
    sample_dataset = dataset.select(sample_indices)
    
    # Calculate statistics from sample
    turn_lengths = [len(turn["content"]) for sample in sample_dataset for turn in sample["conversation"]]
    num_turns = [len(sample["conversation"]) for sample in sample_dataset]
    
    turn_length_mean = np.mean(turn_lengths)
    turn_length_std = np.std(turn_lengths)
    num_turns_mean = np.mean(num_turns)
    num_turns_std = np.std(num_turns)
    
    # Calculate thresholds using sigma multiplier
    turn_length_threshold = turn_length_mean + sigma_multiplier * turn_length_std
    num_turns_threshold = num_turns_mean + sigma_multiplier * num_turns_std
    
    logger.info(f"Turn length: mean={turn_length_mean:.0f}, std={turn_length_std:.0f}, threshold={turn_length_threshold:.0f}")
    logger.info(f"Number of turns: mean={num_turns_mean:.1f}, std={num_turns_std:.1f}, threshold={num_turns_threshold:.1f}")
    
    # Filter out conversations beyond sigma thresholds
    logger.info(f"Filtering conversations by {sigma_multiplier}-sigma thresholds")
    dataset = dataset.filter(
        lambda x: (
            all(len(turn["content"]) < turn_length_threshold for turn in x["conversation"]) and
            len(x["conversation"]) < num_turns_threshold
        ),
        num_proc=num_proc_to_use,
    )

    if filter_by_type is not None:
        logging.info(f"Filtering dataset by type: {filter_by_type}")
        dataset = dataset.filter(
            lambda x: x["type"] in filter_by_type, num_proc=num_proc_to_use
        )
    else:
        logging.info("Not filtering dataset by type")

    if reduce_dataset is not None:
        logger.info(f"Reducing dataset to {reduce_dataset} samples using stratified sampling")
        dataset = _stratified_sample(dataset, reduce_dataset, random_seed)
    else:
        logger.info("Not reducing dataset")

    # Tip: we can use dataset._fingerprint to check dataset equality

    logger.info(f"Loaded dataset with metadata: {dataset.info}")

    # Return hyperparameters including random seed for reproducibility tracking
    hyperparameters = {
        "dataset_hash": dataset._fingerprint,
        "git_commit": git_commit,
        "git_commit_timestamp": git_commit_timestamp,
        "random_seed": random_seed,
    }

    return dataset, hyperparameters


def flatten_conversation(dataset: datasets.Dataset) -> datasets.Dataset:
    """
    The input dataset has a "conversation" column, which is a list of dictionaries. This function flattens the conversation column into separate rows (one for each turn).
    """

    def process_batch(batch):
        general_keys = batch.keys()
        conversation_keys = batch["conversation"][0][0].keys()
        # There's some overlap between the general keys and the conversation keys. We will drop the general keys that are also present in the conversation keys.
        general_keys = [key for key in general_keys if key not in conversation_keys]
        # Drop the "conversation" key, because we will flatten it
        general_keys.remove("conversation")
        flat_batch = {key: [] for key in general_keys}
        for key in conversation_keys:
            flat_batch[key] = []
        batch_len = len(next(iter(batch.values())))
        for i in range(batch_len):
            for turn in batch["conversation"][i]:
                # Append the general columns to the flat batch. We do this for each turn, because the general columns are the same for each turn.
                for key in general_keys:
                    flat_batch[key].append(batch[key][i])
                # Append the turn-specific columns to the flat batch
                for key in conversation_keys:
                    flat_batch[key].append(turn[key])
        # Assert that all columns have the same length
        for key in flat_batch.keys():
            assert len(flat_batch[key]) == len(
                flat_batch["conversation_hash"]
            ), f"Length of {key} is {len(flat_batch[key])}, while the length of conversation_hash is {len(flat_batch['conversation_hash'])}. Original batch: {batch}.\n\nFlattened batch: {flat_batch}"
        return flat_batch

    flat_dataset = dataset.map(
        process_batch,
        batched=True,
        batch_size=2,
        remove_columns=["conversation"],
        num_proc=num_proc_to_use,
    )

    return flat_dataset


def log_metrics(
    dataset: datasets.Dataset,
    general_hyperparameters: Mapping[str, Any] = {},
    experiment_name: str = "",
    experiment_metrics: Mapping[str, Any] = {},
    experiment_hyperparameters: Mapping[str, Any] = {},
):
    """
    Find an experiment in a YAML file with the same hyperparameters and log the metric there. If there is no such experiment, create a new one.
    """
    # Make a copy to avoid modifying the original
    general_hyperparameters = dict(general_hyperparameters)
    
    # Add the following to the general_hyperparameters from the dataset info: git_commit, git_commit_timestamp, dataset_hash. Only update them if they're not present there yet

    if "git_commit" not in general_hyperparameters:
        general_hyperparameters["git_commit"] = json.loads(dataset.info.description)[
            "git_commit"
        ]
    if "git_commit_timestamp" not in general_hyperparameters:
        general_hyperparameters["git_commit_timestamp"] = json.loads(
            dataset.info.description
        )["git_commit_timestamp"]

    if "dataset_hash" not in general_hyperparameters:
        general_hyperparameters["dataset_hash"] = dataset._fingerprint
        
    # Add default random_seed if not present (for backward compatibility)
    if "random_seed" not in general_hyperparameters:
        general_hyperparameters["random_seed"] = 42
        logger.warning("random_seed not provided in general_hyperparameters, using default value 42")

    # Check if all required hyperparameters are present
    for required_hyperparameter in REQUIRED_HYPERPARAMETERS:
        if required_hyperparameter not in general_hyperparameters.keys():
            raise ValueError(f"Hyperparameter {required_hyperparameter} is required")

    # If the YAML file does not exist, create it
    experiment_logs_path = Path(__file__).parent / "results" / "experiment_logs.yaml"
    if not experiment_logs_path.exists():
        experiment_logs_path.touch()

    # Load the YAML file
    with open(experiment_logs_path) as f:
        try:
            experiment_logs = yaml.safe_load(f)
        except yaml.constructor.ConstructorError:
            # Handle numpy objects in existing YAML files
            logger.warning(
                "Found numpy objects in YAML file, attempting to load with unsafe loader and convert"
            )
            f.seek(0)  # Reset file pointer
            try:
                experiment_logs = yaml.unsafe_load(f)

                # Convert numpy types to native Python types
                def convert_numpy_types_recursive(obj):
                    """Recursively convert numpy types to native Python types"""
                    import numpy as np

                    if isinstance(obj, np.integer):
                        return int(obj)
                    elif isinstance(obj, np.floating):
                        return float(obj)
                    elif isinstance(obj, np.ndarray):
                        return obj.tolist()
                    elif isinstance(obj, dict):
                        return {
                            key: convert_numpy_types_recursive(value)
                            for key, value in obj.items()
                        }
                    elif isinstance(obj, list):
                        return [convert_numpy_types_recursive(item) for item in obj]
                    else:
                        return obj

                experiment_logs = convert_numpy_types_recursive(experiment_logs)
                logger.info(
                    "Successfully converted numpy objects to native Python types"
                )
            except Exception as e:
                logger.error(f"Failed to load corrupted YAML file: {e}")
                logger.warning("Creating backup and starting fresh")
                # Create backup
                backup_path = experiment_logs_path.with_suffix(".yaml.backup")
                experiment_logs_path.rename(backup_path)
                experiment_logs_path.touch()
                experiment_logs = None

    if experiment_logs is None:
        logger.warning("No experiment logs found, creating a new one")
        experiment_logs = []

    # Find the experiment with the same hyperparameters
    # If there is no such experiment, create a new one
    experiment = None
    for exp in experiment_logs:
        if exp["general_hyperparameters"] == general_hyperparameters:
            experiment = exp
            break
    if experiment is None:
        experiment = {
            "general_hyperparameters": general_hyperparameters,
            "metrics": {},
        }
        experiment_logs.append(experiment)

    # Log the metrics - convert numpy types to native Python types
    def convert_numpy_types(obj):
        """Recursively convert numpy types to native Python types"""
        import numpy as np

        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {key: convert_numpy_types(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy_types(item) for item in obj]
        else:
            return obj

    experiment["metrics"][experiment_name] = {}
    experiment["metrics"][experiment_name]["results"] = convert_numpy_types(
        experiment_metrics
    )
    experiment["metrics"][experiment_name]["hyperparameters"] = convert_numpy_types(
        experiment_hyperparameters
    )

    # Save the experiment logs back to the YAML file
    with open(experiment_logs_path, "w") as f:
        yaml.dump(experiment_logs, f)


def _stratified_sample(dataset: datasets.Dataset, target_size: int, random_seed: int = 42) -> datasets.Dataset:
    """
    Perform stratified sampling to ensure all datasets & conversation types are represented.
    Dynamically determines unique datasets and conversation types from the data.
    
    This function ensures reproducible sampling by:
    1. Using RandomState with fixed seed for numpy operations
    2. Sorting unique values for deterministic ordering
    3. Using consistent sampling strategy across dataset-type combinations
    
    Args:
        dataset: Input dataset to sample from
        target_size: Target number of samples to select
        random_seed: Random seed for reproducible sampling
        
    Returns:
        Sampled dataset with stratified representation
    """
    # Set random seed for reproducibility using RandomState for proper state management
    rng = np.random.RandomState(random_seed)
    random.seed(random_seed)
    
    # Convert to pandas for easier grouping operations
    df = dataset.to_pandas()
    
    # Get unique datasets and conversation types dynamically, sorted for consistency
    unique_datasets = sorted(df['provenance_dataset'].unique())
    unique_types = sorted(df['type'].unique())
    
    n_datasets = len(unique_datasets)
    n_types = len(unique_types)
    
    # Calculate samples per dataset, then per type within each dataset
    samples_per_dataset = target_size // n_datasets
    samples_per_type = samples_per_dataset // n_types
    
    logger.info(f"Stratified sampling: {n_datasets} datasets, {n_types} types")
    logger.info(f"Target: {samples_per_type} samples per type per dataset")
    
    selected_indices = []
    
    # Sample from each dataset-type combination
    for dataset_name in unique_datasets:
        for conv_type in unique_types:
            # Get indices for this combination
            mask = (df['provenance_dataset'] == dataset_name) & (df['type'] == conv_type)
            available_indices = df[mask].index.tolist()
            
            # Sample up to the target amount using seeded random state
            n_to_sample = min(len(available_indices), samples_per_type)
            if n_to_sample > 0:
                sampled = rng.choice(available_indices, n_to_sample, replace=False)
                selected_indices.extend(sampled)
                logger.info(f"{dataset_name}/{conv_type}: sampled {n_to_sample}/{len(available_indices)}")
    
    # Select the sampled indices from the original dataset
    return dataset.select(selected_indices)
