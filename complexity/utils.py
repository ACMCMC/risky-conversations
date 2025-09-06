import logging
import os
import random
import numpy as np


def set_random_seeds(seed: int = 42):
    """
    Set all random seeds for reproducible experiments.
    This ensures deterministic behavior across numpy, python random, and torch.
    """
    random.seed(seed)
    np.random.seed(seed)
    # Note: torch.manual_seed is set in individual analysis functions where torch is used


def try_except_decorator(func):
    # Decorator that wraps a function to try to execute it, and continue if it fails
    def wrapper(*args, **kwargs):
        try:
            logging.info(f"Trying to run {func.__name__}")
            return func(*args, **kwargs)
        except Exception as e:
            logging.exception(f"Error in {func.__name__}")
            try:
                return (
                    args[0],
                    None,
                )  # The processed dataset and the "results frame" are returned
            except IndexError:
                return (kwargs["dataset"], None)

    return wrapper


# This is to avoid overloading the CPU with too many processes
num_proc_to_use = max(os.cpu_count() - 2, 1)
