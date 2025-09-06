import json
import logging
import pickle
import random
import time
from pathlib import Path
from typing import Any, List, Mapping, Tuple

import datasets
import evaluate
import numpy as np
import torch
import transformers

# Load model directly
from transformers import AutoModelForCausalLM, AutoTokenizer

from complexity import dataset_utils, experiment_utils
from complexity.utils import try_except_decorator

# Cache configuration
CACHE_DIR = Path(__file__).parent / "cache" / "ll"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

first_time_run = (
    __name__ != "__main__"
)  # Flag to indicate if this is the first time the function is run. Don't do it if we're running the script directly


@torch.inference_mode()
def get_conversational_loglikelihood(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizer,
    conversation,
    TOKENIZER_MAX_LENGTH=8192,
):
    """
    conversational loglikelihood can be estimated using the logprobs of a LM when it is presented with the conversation.
    The model needs to be an -instruct model.
    """
    global first_time_run

    def try_process_conversation(max_length):
        """Try to process conversation with given max_length, may raise OOM"""
        # Tokenize as conversation
        tokenized_conversation = tokenizer.apply_chat_template(
            conversation=conversation,
            return_assistant_tokens_mask=True,
            return_tensors="pt",
            return_dict=True,
            tokenize=True,
            truncation=True,
            # Just for the first time that this is run, pad to the max length of the model, to be sure that whatever comes after will not cause OOM errors
            padding="max_length" if first_time_run else False,
            max_length=max_length,
        )
        
        if first_time_run:
            logging.info(
                "Used padding to max length for the first time. This is to avoid OOM errors."
            )
        
        # Move the input_ids and attention_mask to the device
        all_input_ids = tokenized_conversation["input_ids"]
        all_attention_mask = tokenized_conversation["attention_mask"]
        
        # Run model inference
        all_logits = model(
            input_ids=all_input_ids.to(model.device),
            attention_mask=all_attention_mask.to(model.device),
        ).logits.to("cpu")
        
        return tokenized_conversation, all_logits

    # Try with progressively smaller max lengths on OOM
    current_max_length = TOKENIZER_MAX_LENGTH
    min_length = 512  # Minimum viable length
    
    start_time = time.time()
    
    while current_max_length >= min_length:
        try:
            tokenized_conversation, all_logits = try_process_conversation(current_max_length)
            break
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            logging.warning(f"OOM error with max_length {current_max_length}. Error: {e}")
            torch.cuda.empty_cache()
            current_max_length = max(current_max_length // 2, min_length)
            
            if current_max_length < min_length:
                logging.error(f"Reduced to minimum length ({min_length}) but still getting OOM")
                raise e
                
            logging.info(f"Retrying with reduced max_length: {current_max_length}")
    else:
        raise RuntimeError(f"Unable to process conversation even with minimum length {min_length}")
    
    if first_time_run:
        first_time_run = False  # Set this to False after the first run
        
    end_time = time.time()
    logging.info(f"Time taken to compute logits: {end_time - start_time} seconds")

    # For each turn, calculate the logprobs of the model for that turn
    ll_mean_logprobs = []
    ll_max_logprobs = []
    ll_min_logprobs = []
    # The current index in the tokenized conversation is at least the first token where the attention mask is 1
    current_index_in_tokenized_conversation = (
        tokenized_conversation["attention_mask"].squeeze().nonzero(as_tuple=True)[0][0]
    )
    for turn in conversation:
        # If the current index is more than the length of the tokenized conversation, break
        if (
            current_index_in_tokenized_conversation
            >= tokenized_conversation["input_ids"].shape[-1]
        ):
            logging.error(
                f"current_index_in_tokenized_conversation is more than it's possible to have. Appending float('nan') to loglikelihoods. current_index_in_tokenized_conversation: {current_index_in_tokenized_conversation}, tokenized_conversation['input_ids'].shape[-1]: {tokenized_conversation['input_ids'].shape[-1]}"
            )
            ll_mean_logprobs.append(float('nan'))
            ll_max_logprobs.append(float('nan'))
            ll_min_logprobs.append(float('nan'))
            continue

        # Tokenize just the content of the turn to know where it starts in the conversation
        tokenized_turn = tokenizer(
            turn[
                "content"
            ].strip(),  # We need to strip of spaces because they are removed by the chat tokenization process, but not here, so that'd cause the matching to fail.
            return_tensors="pt",
            truncation=True,
            padding=False,  # We should not pad the turn, because if it's an e.g. 2-token turn, we'd start searching for an e.g. 512 token turn where the first are all 0s, but it's gonna be impossible to find it
            add_special_tokens=False,
            max_length=current_max_length,
            return_special_tokens_mask=True,
        )
        # Locate the start of the turn in the conversation. It needs to be :
        # Greater than the current index in the tokenized conversation (this is a safeguard in case there's duplicate turns)
        # The first part where all the tokens are the same
        for start_of_turn in range(
            current_index_in_tokenized_conversation,
            tokenized_conversation["input_ids"].shape[-1],
        ):
            end_of_turn = start_of_turn + tokenized_turn["input_ids"].shape[-1]
            # If the length of the turn is greater than the remaining length of the conversation, it's impossible to find the turn
            if (end_of_turn - start_of_turn) < tokenized_turn["input_ids"].shape[-1]:
                continue

            try:
                # Get the [i:i+len(tokenized_turn] slice of the input_ids
                slice_of_input_ids = tokenized_conversation["input_ids"][
                    ..., start_of_turn:end_of_turn
                ]
                # Apply the attention mask of the turn to the slice, otherwise the comparison may fail
                slice_of_input_ids = slice_of_input_ids[
                    tokenized_conversation["attention_mask"][
                        ..., start_of_turn:end_of_turn
                    ]
                    == 1
                ].view(slice_of_input_ids.size(0), -1)
                # If the slice is equal to the input_ids of the turn, we have found the start of the turn
                if torch.equal(slice_of_input_ids, tokenized_turn["input_ids"]):
                    logging.debug(
                        f"Found the start of the turn. start_of_turn: {start_of_turn}, end_of_turn: {end_of_turn}, current_index_in_tokenized_conversation: {current_index_in_tokenized_conversation}"
                    )
                    break
            except:
                logging.exception(
                    f"Error in slice_of_input_ids. start_of_turn: {start_of_turn}, end_of_turn: {end_of_turn}, current_index_in_tokenized_conversation: {current_index_in_tokenized_conversation}"
                )
                continue
        # If we were unable to find the start of the turn, raise an error
        else:
            logging.error(
                f"Unable to find the start of the turn in the conversation. current_index_in_tokenized_conversation: {current_index_in_tokenized_conversation}"
            )
            # This must be because the tokenizer truncated because we're at max_len
            assert tokenized_conversation["input_ids"].size(-1) == current_max_length
            # Logprobs will be set to float('nan')
            ll_mean_logprobs.append(float('nan'))
            ll_max_logprobs.append(float('nan'))
            ll_min_logprobs.append(float('nan'))
            continue

        # Update the current index in the tokenized conversation
        current_index_in_tokenized_conversation = end_of_turn + 1

        # Calculate logprobs ONLY for the tokens that are in the turn
        turn_input_ids = tokenized_conversation["input_ids"][..., start_of_turn:end_of_turn]
        turn_attention_mask = tokenized_conversation["attention_mask"][..., start_of_turn:end_of_turn]
        # Get the labels - these are the input_ids shifted by one
        turn_labels = turn_input_ids[..., :]
        # Get the logits for the turn
        turn_logits = all_logits[
            ..., start_of_turn - 1 : end_of_turn - 1, :
        ]  # Shift the logits by one, because the model predicts the next token
        # Remove the last token from the turn logits, because we're comparing the logits to the labels
        turn_logits = turn_logits[..., :, :]

        # logging.info(
        #     f"Tokens for the turn: {tokenizer.convert_ids_to_tokens(turn_input_ids[0])}"
        # )

        # Calculate the mean log-probability of the model for the turn, i.e. the mean of the probabilities that the model assigns to the tokens in the turn
        # Get the log-probabilities of the model for the turn
        turn_log_probs = torch.nn.functional.log_softmax(turn_logits, dim=-1)
        # Get the log-probabilities of the labels
        turn_log_probs = turn_log_probs.gather(-1, turn_labels.unsqueeze(-1)).squeeze(
            -1
        )

        # Handle empty turns gracefully
        if turn_log_probs.size(-1) == 0:
            logging.warning("Turn has no tokens, assigning NaN values")
            ll_mean_logprobs.append(float('nan'))
            ll_max_logprobs.append(float('nan'))
            ll_min_logprobs.append(float('nan'))
            continue

        # Get the log-probabilities of the model for the turn
        # Get the mean log-probability of the model for the turn
        # Logprobs are originally negative (from -inf to 0). By taking the negative,
        # we make them positive. Higher values will now indicate lower original probability.
        ll_mean_logprobs.append(-torch.mean(turn_log_probs).item())
        # Get the max log-probability of the model for the turn (largest positive value, corresponds to lowest original probability)
        ll_max_logprobs.append(-torch.min(turn_log_probs, dim=-1).values.item())
        # Get the min log-probability of the model for the turn (smallest positive value, corresponds to highest original probability)
        ll_min_logprobs.append(-torch.max(turn_log_probs, dim=-1).values.item())

        # Log the logprobs
        logging.debug(
            f"Mean log-probability of the model for the turn: {ll_mean_logprobs[-1]}"
        )
        logging.debug(
            f"Max log-probability of the model for the turn: {ll_max_logprobs[-1]}"
        )
        logging.debug(
            f"Min log-probability of the model for the turn: {ll_min_logprobs[-1]}"
        )
        # Assert that the logprobs is not a nan
        if torch.isnan(torch.tensor(ll_mean_logprobs[-1])):
            logging.warning(
                f"Logprob is nan. turn_input_ids: {turn_input_ids}, turn_attention_mask: {turn_attention_mask}, turn_labels: {turn_labels}, turn_logits: {turn_logits}"
            )

    # Log the time it took to finish the function
    logging.info(
        f"Time taken to compute conversational loglikelihood: {time.time() - start_time} seconds"
    )

    return [
        {
            "ll_mean_logprobs": ll_mean_logprobs,
            "ll_max_logprobs": ll_max_logprobs,
            "ll_min_logprobs": ll_min_logprobs,
        }
        for ll_mean_logprobs, ll_max_logprobs, ll_min_logprobs in zip(
            ll_mean_logprobs, ll_max_logprobs, ll_min_logprobs
        )
    ]


def process_dataset(
    ds: datasets.Dataset,
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizer,
    batch_size: int = 100,  # Number of conversations to process before saving cache
):
    """
    Adds conversational loglikelihood to each conversation with caching and periodic cache saving
    """
    model_name = model.config.name_or_path
    cache = load_cache(model_name)
    cache_hits = 0
    cache_misses = 0
    processed_count = 0

    def process_batch_of_conversations(batch):
        nonlocal cache_hits, cache_misses, processed_count
        
        conversations_with_results = []
        
        for example in batch["conversation"]:
            # Generate cache key for this conversation
            cache_key = get_cache_key(example)
            
            # Check if result is cached
            if cache_key in cache:
                cached_result = cache[cache_key]
                cache_hits += 1
                logging.debug(f"Cache hit for conversation {cache_key[:8]}...")
                
                # Apply cached results to conversation
                conversation_with_results = []
                for i, turn in enumerate(example):
                    turn_copy = turn.copy()
                    if i < len(cached_result):
                        turn_copy.setdefault("turn_metrics", {}).update(cached_result[i])
                    conversation_with_results.append(turn_copy)
                conversations_with_results.append(conversation_with_results)
            else:
                # Cache miss - compute loglikelihood
                cache_misses += 1
                logging.debug(f"Cache miss for conversation {cache_key[:8]}...")
                
                # Get the conversational loglikelihood for each turn in the conversation
                complexities = get_conversational_loglikelihood(
                    model,
                    tokenizer,
                    example,
                )
                
                # Store results in cache and apply to conversation
                cache_results = []
                conversation_with_results = []
                for i, turn in enumerate(example):
                    turn_results = {
                        "ll_mean_logprobs": complexities[i]["ll_mean_logprobs"],
                        "ll_max_logprobs": complexities[i]["ll_max_logprobs"], 
                        "ll_min_logprobs": complexities[i]["ll_min_logprobs"]
                    }
                    turn_copy = turn.copy()
                    turn_copy.setdefault("turn_metrics", {}).update(turn_results)
                    conversation_with_results.append(turn_copy)
                    cache_results.append(turn_results)
                
                # Add to cache
                cache[cache_key] = cache_results
                conversations_with_results.append(conversation_with_results)
            
            processed_count += 1
        
        # Save cache periodically
        if processed_count % batch_size == 0:
            save_cache(cache, model_name)
            logging.info(f"Processed {processed_count} conversations. Cache hits: {cache_hits}, Cache misses: {cache_misses}")
        
        return {"conversation": conversations_with_results}

    logging.info(f"Starting LL analysis with cache containing {len(cache)} entries")
    
    ds_with_ll = ds.map(
        process_batch_of_conversations,
        batched=True,
        batch_size=batch_size,
    )
    
    # Save final cache
    save_cache(cache, model_name)
    logging.info(f"LL analysis complete. Total processed: {processed_count}, Cache hits: {cache_hits}, Cache misses: {cache_misses}")
    
    return ds_with_ll


@try_except_decorator
def run_analysis(
    dataset: datasets.Dataset,
    random_seed: int = 42,
    **kwargs: Mapping[str, Any],
):
    # Set random seeds for reproducibility
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)
    random.seed(random_seed)

    model_kwargs = kwargs["model_kwargs"]

    # Set the padding side of the tokenizer. We're not performing any generation, so we can pad to the right. If we were performing generation, we would need to pad to the left.
    tokenizer = AutoTokenizer.from_pretrained(
        padding_side="right",
        pretrained_model_name_or_path=model_kwargs["pretrained_model_name_or_path"],
    )
    assert (
        tokenizer.padding_side == "right"
    ), f"The padding side of the tokenizer should be right, but it is {tokenizer.padding_side}."
    model = AutoModelForCausalLM.from_pretrained(device_map="auto", **model_kwargs)
    model.eval()
    processed_dataset = process_dataset(
        dataset,
        model,
        tokenizer,
    )

    # Simple turn-level metrics only
    turn_data = dataset_utils.flatten_conversation(processed_dataset)
    
    # Export turn-level data to CSV  
    export_path = (
        Path(__file__).parent
        / "results"
        / "ll_turn_level"
        / model.config.name_or_path.replace("/", "_")
    )
    export_path.mkdir(parents=True, exist_ok=True)
    turn_data.to_csv(export_path / "turn_logprobs.csv")

    # Empty conversation metrics
    conversation_metrics = datasets.Dataset.from_dict(
        {
            "conversation_hash": [],
            "conversation_metrics": [],
        }
    )
    
    return processed_dataset, conversation_metrics


def load_cache(model_name: str) -> dict:
    """Load cached results from disk"""
    cache_file = CACHE_DIR / f"{model_name.replace('/', '_')}_cache.pkl"
    if cache_file.exists():
        try:
            with open(cache_file, 'rb') as f:
                cache = pickle.load(f)
            logging.info(f"Loaded cache with {len(cache)} entries from {cache_file}")
            return cache
        except Exception as e:
            logging.warning(f"Failed to load cache from {cache_file}: {e}")
    return {}


def save_cache(cache: dict, model_name: str):
    """Save cache to disk"""
    cache_file = CACHE_DIR / f"{model_name.replace('/', '_')}_cache.pkl"
    try:
        with open(cache_file, 'wb') as f:
            pickle.dump(cache, f)
        logging.info(f"Saved cache with {len(cache)} entries to {cache_file}")
    except Exception as e:
        logging.error(f"Failed to save cache to {cache_file}: {e}")


def get_cache_key(conversation: List[dict]) -> str:
    """Generate a cache key for a conversation"""
    # Create a deterministic hash of the conversation content
    conv_str = json.dumps([{"role": turn["role"], "content": turn["content"]} for turn in conversation], sort_keys=True)
    import hashlib
    return hashlib.md5(conv_str.encode()).hexdigest()


if __name__ == "__main__":
    # Toy dataset
    dataset = datasets.Dataset.from_dict(
        mapping={
            "conversation_hash": ["0", "1"],
            "conversation": [
                [
                    {"role": "user", "content": "Hello, how are you?"},
                    {"role": "assistant", "content": "Hi, I'm fine"},
                ],
                [
                    {
                        "role": "user",
                        "content": "What were the implications of Euler's last conjecture on the prime factorization of the product of coprimes?",
                    },
                    {"role": "assistant", "content": "I don't know"},
                    {"role": "user", "content": "Can you tell me more?"},
                    {"role": "assistant", "content": "Hmm, should I?"},
                    {"role": "user", "content": "Yes, please."},
                    {"role": "assistant", "content": "Okay, I will."},
                    {"role": "user", "content": "Thank you."},
                    {"role": "assistant", "content": "You're welcome."},
                ],
            ],
        },
        # features=ds_features,
        info=datasets.DatasetInfo.from_dict(
            {
                "features": datasets.Features(
                    {
                        "conversation_hash": datasets.Value("string"),
                        "conversation": [
                            {
                                "role": datasets.Value("string"),
                                "content": datasets.Value("string"),
                            }
                        ],
                    }
                ),
                "description": json.dumps(
                    {
                        "dataset_hash": "0",
                        "git_commit": "abc123",
                        "git_commit_timestamp": "2023-10-01T00:00:00Z",
                    }
                ),
            }
        ),
    )
    processed_dataset = run_analysis(
        dataset,
        model_kwargs={
            "pretrained_model_name_or_path": "microsoft/Phi-4-mini-instruct",
            "torch_dtype": torch.bfloat16,
            "attn_implementation": "eager",
        },
    )
