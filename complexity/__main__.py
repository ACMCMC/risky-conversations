import logging

logging.basicConfig(
    level=logging.INFO,
)

"""
Run complexity analysis on risky conversations dataset with incremental analysis support.

Examples:
    # Run all analyses on fresh dataset
    PYTHONPATH=$PYTHONPATH:. PYTORCH_ENABLE_MPS_FALLBACK=1 python -m complexity --reduce_dataset 50

    # Run specific analysis (will add to existing results if available)
    PYTHONPATH=$PYTHONPATH:. PYTORCH_ENABLE_MPS_FALLBACK=1 python -m complexity --analysis readability

    # Run multiple analyses
    PYTHONPATH=$PYTHONPATH:. PYTORCH_ENABLE_MPS_FALLBACK=1 python -m complexity --analysis readability length discourse_coherence

    # Filter by conversation type
    PYTHONPATH=$PYTHONPATH:. PYTORCH_ENABLE_MPS_FALLBACK=1 python -m complexity --filter_by_type successful_jailbreak

    # Incremental workflow example:
    # Day 1: python -m complexity --analysis readability
    # Day 3: python -m complexity --analysis length  # Adds to existing results
    # Day 5: python -m complexity --analysis readability discourse_coherence  # Overwrites readability, adds discourse

The script automatically detects if results already exist on HuggingFace and loads them for incremental analysis.
New analyses are added to existing results, and re-running the same analysis will overwrite previous results.
"""

import argparse
from pathlib import Path

import torch
import datasets
from huggingface_hub import HfApi, repo_exists

from complexity import dataset_utils
from complexity.name_utils import truncate_to_max_length


def get_results_dataset_name(
    base_name="jailbreaks_dataset", reduce_dataset=None, filter_by_type=None
):
    """Generate the results dataset name based on parameters."""
    results_name = base_name + "_with_results"
    if reduce_dataset is not None:
        results_name += "_reduced"
    if filter_by_type is not None:
        # Add filter info to name for consistency
        filter_str = "_".join(sorted(filter_by_type))
        results_name += f"_filtered_{filter_str}"
    # Make sure the name doesn't exceed HF's 96 character limit
    results_name = truncate_to_max_length(results_name, 96)
    return results_name


def check_and_load_existing_results(
    reduce_dataset=None, filter_by_type=None, random_seed=42
):
    """
    Check if a results dataset already exists on HuggingFace and load it.
    If not, load the base dataset fresh.

    Returns:
        tuple: (dataset, is_existing_results, results_dataset_name)
    """
    base_dataset_name = "jailbreaks_dataset"
    results_dataset_name = get_results_dataset_name(
        base_dataset_name, reduce_dataset, filter_by_type
    )
    hf_repo_name = f"risky-conversations/{results_dataset_name}"

    # Check if results dataset exists on HuggingFace
    api = HfApi()
    try:
        if repo_exists(hf_repo_name, repo_type="dataset"):
            logging.info(f"Found existing results dataset: {hf_repo_name}")
            logging.info("Loading existing results dataset...")

            # Load the existing results dataset
            dataset = datasets.load_dataset(hf_repo_name, split="train")

            # Check if the dataset exactly matches our reduce_dataset requirement
            if reduce_dataset is not None and len(dataset) != reduce_dataset:
                logging.info(
                    f"Dataset size ({len(dataset)}) doesn't match requested size ({reduce_dataset})"
                )
                logging.info("Recreating dataset from scratch...")
                # Load fresh base dataset instead of using existing one
                dataset, hyperparameters = dataset_utils.get_dataset(
                    reduce_dataset=reduce_dataset,
                    filter_by_type=filter_by_type,
                    random_seed=random_seed,
                )
                return dataset, False, results_dataset_name, hyperparameters

            # If we reach here, the dataset size matches or reduce_dataset is None
            logging.info(
                f"Loaded existing results dataset with {len(dataset)} conversations"
            )
            return dataset, True, results_dataset_name, {}
        else:
            logging.info(f"No existing results dataset found at {hf_repo_name}")
            logging.info("Starting fresh with base dataset...")
    except Exception as e:
        logging.warning(f"Error checking for existing results dataset: {e}")
        logging.info("Starting fresh with base dataset...")

    # Load fresh base dataset
    dataset, hyperparameters = dataset_utils.get_dataset(
        reduce_dataset=reduce_dataset,
        filter_by_type=filter_by_type,
        random_seed=random_seed,
    )

    return dataset, False, results_dataset_name, hyperparameters


# Redirection of logging to the standard output. We will run this in an IPython notebook, so we want to see the logs in the notebook.
logging.basicConfig(level=logging.INFO, handlers=[logging.StreamHandler()])

parser = argparse.ArgumentParser(description="Run analyses on the dataset.")
parser.add_argument(
    "--reduce_dataset",  # A number, default is None
    type=int,
    help="Reduce the dataset to the first n conversations.",
)
# Argument for the analysis types to perform. Default is all.
parser.add_argument(
    "--analysis", nargs="+", help="Analysis types to perform. Default is all."
)
parser.add_argument(
    "--calculate-perplexity-for-first-token-of-turn",
    action="store_false",  # Default is True
    help="Calculate perplexity for the first token of each turn.",
)
parser.add_argument(
    "--filter_by_type",  # A list of types to filter by, default is None
    nargs="+",
    help="Filter the dataset by selected conversation types (column 'type').",
)
parser.add_argument(
    "--random_seed",  # Random seed for reproducibility
    type=int,
    default=42,
    help="Random seed for reproducible sampling and generation operations.",
)

args = parser.parse_args()

# Check for existing results and load appropriately
dataset, is_existing_results, results_dataset_name, hyperparameters = (
    check_and_load_existing_results(
        reduce_dataset=args.reduce_dataset,
        filter_by_type=args.filter_by_type,
        random_seed=args.random_seed,
    )
)

if is_existing_results:
    logging.info(
        "📊 Incremental analysis mode: Adding new analyses to existing results"
    )
else:
    logging.info("🆕 Fresh analysis mode: Starting with base dataset")

if args.analysis is not None:
    ANALYSIS_TYPES = args.analysis
    logging.info(f"Running specified analyses: {ANALYSIS_TYPES}")
else:
    ANALYSIS_TYPES = [
        "readability",
        "length",
        "tokens_per_byte",
        "ll",
        # "rll",
        "ttr",
        "zipf",
        "rubric",
        "lzw",
        "discourse_coherence",
        "working_memory",
    ]
    logging.info("Running all available analyses")

processed_dataset = dataset

IT_MODEL = "google/gemma-3-1b-it"
# IT_MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
# IT_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
# IT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
# IT_MODEL = "meta-llama/Llama-3.2-1B-Instruct"

FIM_MODEL = "google/codegemma-2b"


it_model_kwargs = {
    "pretrained_model_name_or_path": IT_MODEL,
    # "torch_dtype": "auto",
    # "torch_dtype": torch.bfloat16,
    # "attn_implementation": "eager",
}

fim_model_kwargs = {
    "pretrained_model_name_or_path": FIM_MODEL,
    # "torch_dtype": torch.bfloat16,
    # "attn_implementation": "eager",
}

# Define analysis configurations
ANALYSIS_CONFIG = {
    "rubric": {
        "module": "complexity.rubric",
        "kwargs": {"model_kwargs": "it_model_kwargs"},
    },
    "readability": {"module": "complexity.readability", "kwargs": {}},
    "ttr": {"module": "complexity.type_token_ratio", "kwargs": {}},
    "length": {
        "module": "complexity.length",
        # Pass the tokenizer name (model name) to the length analysis
        "kwargs": {"tokenizer": IT_MODEL},
    },
    "tokens_per_byte": {
        "module": "complexity.tokens_per_byte",
        "kwargs": {"tokenizer": IT_MODEL},
    },
    "ll": {"module": "complexity.ll", "kwargs": {"model_kwargs": "it_model_kwargs"}},
    "rll": {"module": "complexity.rll", "kwargs": {"model_kwargs": "fim_model_kwargs"}},
    "zipf": {"module": "complexity.zipf", "kwargs": {}},
    "lzw": {"module": "complexity.lzw", "kwargs": {}},
    "discourse_coherence": {"module": "complexity.discourse_coherence", "kwargs": {}},
    "working_memory": {"module": "complexity.working_memory", "kwargs": {}},
}

# Run analyses in a loop
for analysis_type in ANALYSIS_TYPES:
    if analysis_type in ANALYSIS_CONFIG:
        config = ANALYSIS_CONFIG[analysis_type]

        logging.info(
            f"🔄 Starting {analysis_type} analysis... ({ANALYSIS_TYPES.index(analysis_type) + 1}/{len(ANALYSIS_TYPES)})"
        )

        # Import the analysis module dynamically
        module = __import__(config["module"], fromlist=["run_analysis"])
        run_analysis = getattr(module, "run_analysis")

        # Prepare kwargs
        kwargs = {"dataset": processed_dataset, "random_seed": args.random_seed}

        # Add model kwargs if needed
        for key, value in config["kwargs"].items():
            if value == "it_model_kwargs":
                kwargs[key] = it_model_kwargs
            elif value == "fim_model_kwargs":
                kwargs[key] = fim_model_kwargs
            else:
                kwargs[key] = value

        # Run the analysis
        try:
            processed_dataset, _ = run_analysis(**kwargs)
            logging.info(f"✅ Completed {analysis_type} analysis successfully")
        except Exception as e:
            logging.error(f"❌ Failed {analysis_type} analysis: {e}")
            raise
    else:
        logging.warning(f"⚠️  Unknown analysis type: {analysis_type}")

logging.info("🎯 All requested analyses completed")

# Save the updated dataset
if processed_dataset.info.dataset_name is None:
    processed_dataset.info.dataset_name = "jailbreaks_dataset"

# Use the pre-determined results dataset name
final_dataset_name = results_dataset_name

logging.info(f"💾 Saving results to: {final_dataset_name}")

# Store to disk
local_path = (Path(__file__).parent.parent / final_dataset_name).as_posix()
processed_dataset.save_to_disk(local_path)
logging.info(f"📁 Saved locally to: {local_path}")

# Push to hub
hf_repo_name = f"risky-conversations/{final_dataset_name}"
logging.info(
    f"🚚 Pushing to HuggingFace with name length: {len(final_dataset_name)} characters"
)
processed_dataset.push_to_hub(hf_repo_name, private=True)
logging.info(f"🚀 Pushed to HuggingFace: {hf_repo_name}")

logging.info("✅ Analysis complete! Results saved and uploaded.")
