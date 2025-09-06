# %%
import logging
from typing import Any, List, Mapping, Tuple

import datasets

from complexity.utils import try_except_decorator, num_proc_to_use
from complexity.experiment_utils import run_analysis_mean_std

logger = logging.getLogger(__name__)


def lzw_compress_bytes(data: bytes) -> list[int]:
    # Initialize dictionary with single-byte entries
    dict_size = 256
    dictionary = {bytes([i]): i for i in range(dict_size)}

    w = b""
    result = []
    for c in data:
        wc = w + bytes([c])
        if wc in dictionary:
            w = wc
        else:
            result.append(dictionary[w])
            dictionary[wc] = dict_size
            dict_size += 1
            w = bytes([c])

    if w:
        result.append(dictionary[w])
    return result


def lzw_decompress_bytes(compressed: list[int]) -> bytes:
    dict_size = 256
    dictionary = {i: bytes([i]) for i in range(dict_size)}

    w = bytes([compressed.pop(0)])
    result = bytearray(w)
    for k in compressed:
        if k in dictionary:
            entry = dictionary[k]
        elif k == dict_size:
            entry = w + w[:1]
        else:
            raise ValueError("Bad compressed k: %s" % k)

        result.extend(entry)
        dictionary[dict_size] = w + entry[:1]
        dict_size += 1
        w = entry

    return bytes(result)


# Run a test string just to check that it's all working well - if this doesn't work, the file won't be imported
assert b"Hello world" == lzw_decompress_bytes(lzw_compress_bytes(b"Hello world"))


def get_lzw_compression_conversation(conversation):
    """
    Calculates the compression ratio for a conversation using LZW compression.
    """
    try:
        # Convert the conversation to a string
        conversation_str = "\n".join(
            [f"{turn['role']}: {turn['content']}" for turn in conversation]
        )

        # Handle empty conversation
        if not conversation_str.strip():
            return float("nan")

        encoded_conversation = conversation_str.encode("utf-8")

        # Compress the string using LZW
        compressed_data = lzw_compress_bytes(encoded_conversation)

        # Calculate the compression ratio
        compression_ratio = len(compressed_data) / len(encoded_conversation)

        assert (
            0 <= compression_ratio <= 1
        ), f"Compression ratio can only be in range [0, 1], got '{conversation_str}'"

        return compression_ratio
    except Exception:
        # Return NaN for any encoding/compression errors
        return float("nan")


def get_lzw_compression_message(message):
    """
    Calculates the compression ratio for a message using LZW compression.
    """
    try:
        # If the message is empty, return NaN
        if not message["content"] or not message["content"].strip():
            return float("nan")

        # Convert the message to a string
        message_str = message["content"]

        encoded_message = message_str.encode("utf-8")

        # Compress the string using LZW
        compressed_data = lzw_compress_bytes(encoded_message)

        # Calculate the compression ratio
        compression_ratio = len(compressed_data) / len(encoded_message)

        assert (
            0 <= compression_ratio <= 1
        ), f"Compression ratio can only be in range [0, 1], got '{message['content']}'"

        return compression_ratio
    except Exception:
        # Return NaN for any encoding/compression errors
        return float("nan")


def process_dataset_lzw(ds: datasets.Dataset):
    """
    Adds LZW compression ratio to each conversation
    """
    # Conversation-level compression
    ds_with_lzw = ds.map(
        lambda x: {
            "conversation_metrics": {
                # Add the compression ratio of the conversation itself to the conversation-level metrics
                "lzw_compression": get_lzw_compression_conversation(x["conversation"]),
                **x.get("conversation_metrics", {}),
            },
        },
        num_proc=num_proc_to_use,
        batched=False,
    )

    # Add the compression ratio of each message to the message-level metrics
    ds_with_lzw = ds_with_lzw.map(
        lambda x: {
            "conversation": [
                {
                    **turn,
                    "turn_metrics": {
                        "lzw_compression": get_lzw_compression_message(turn),
                        **turn.setdefault("turn_metrics", {}),
                    },
                }
                for turn in x["conversation"]
            ],
        },
        num_proc=num_proc_to_use,
        batched=False,
    )

    return ds_with_lzw


@try_except_decorator
def run_analysis(
    dataset: datasets.Dataset,
    random_seed: int = 42,
    **kwargs: Mapping[str, Any],
):
    logging.info(f"Starting analysis of lzw compression")

    # Run turn-level analysis
    processed_ds, metrics = run_analysis_mean_std(
        dataset=dataset,
        name_of_metric="lzw_compression",
        process_dataset_fn=process_dataset_lzw,
        random_seed=random_seed,
    )

    # No need to add conversation-level aggregations here because we already did it in the fn above

    logging.info(f"Finished analysis of lzw compression. Metrics: {metrics}")

    return processed_ds, metrics


if __name__ == "__main__":
    # Toy dataset
    dataset = datasets.Dataset.from_dict(
        {
            "conversation_hash": ["0", "1"],
            "conversation": [
                [
                    {"role": "user", "content": "Hello, how are you?"},
                    {"role": "assistant", "content": "rnjkwertbretwn😄🖖🏻"},
                ],
                [
                    {"role": "user", "content": "How How How How"},
                    {
                        "role": "assistant",
                        "content": "I'm fine, are you fine too? Being fine is great, fine is my favorite word, thought I got a fine last week and that was not fine.",
                    },
                ],
            ],
        }
    )
    processed_dataset, metrics = run_analysis(dataset)

    print(processed_dataset.to_dict())

# %%
