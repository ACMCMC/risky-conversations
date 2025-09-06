"""
## Model Information

Summary description and brief definition of inputs and outputs.

### Description

CodeGemma is a collection of lightweight open code models built on top of Gemma. CodeGemma models are text-to-text and text-to-code decoder-only models and are available as a 7 billion pretrained variant that specializes in code completion and code generation tasks, a 7 billion parameter instruction-tuned variant for code chat and instruction following and a 2 billion parameter pretrained variant for fast code completion.

|                                  | [codegemma-2b](https://huggingface.co/google/codegemma-2b) | [**codegemma-7b**](https://huggingface.co/google/codegemma-7b) | [codegemma-7b-it](https://huggingface.co/google/codegemma-7b-it) |
|----------------------------------|:----------------------------------------------------------------:|:----------------------------------------------------------:|:----------------------------------------------------------------:|
| Code Completion                  |                                 ✅                                |                              ✅                             |                                                                  |
| Generation from natural language |                                                                  |                              ✅                             |                                 ✅                                |
| Chat                             |                                                                  |                                                            |                                 ✅                                |
| Instruction Following            |                                                                  |                                                            |                                 ✅                                |

### Sample Usage

#### For Code Completion

Code completion can be used for infilling inside code editors. CodeGemma was trained for this task using the fill-in-the-middle (FIM) objective, where you provide a prefix and a suffix as context for the completion. The following tokens are used to separate the different parts of the input:

- `<|fim_prefix|>` precedes the context before the completion we want to run.
- `<|fim_suffix|>` precedes the suffix. You must put this token exactly where the cursor would be positioned in an editor, as this is the location that will be completed by the model.
- `<|fim_middle|>` is the prompt that invites the model to run the generation.

In addition to these, there's also `<|file_separator|>`, which is used to provide multi-file contexts.

Please, make sure to not provide any extra spaces or newlines around the tokens, other than those that would naturally occur in the code fragment you want to complete. Here's an example:

```python
from transformers import GemmaTokenizer, AutoModelForCausalLM

model_id = "google/codegemma-7b"
tokenizer = GemmaTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id)

prompt = '''\
<|fim_prefix|>import datetime
def calculate_age(birth_year):
    current_year = datetime.date.today().year
    <|fim_suffix|>
    return age<|fim_middle|>\
'''

inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
prompt_len = inputs["input_ids"].shape[-1]
outputs = model.generate(**inputs, max_new_tokens=100)
print(tokenizer.decode(outputs[0][prompt_len:]))
```

This may return something like the following:

```
age = current_year - birth_year<|file_separator|>test_calculate_age.py
<|fim_suffix|>
    assert calculate_age(1990) == 33
    assert calculate_age(1980) == 43
    assert calculate_age(1970) == 53
    assert calculate_age(1960) == 63
    assert calculate_age(1950) == 73
```

Note the extra content after the correct completion. The model returns the completion, followed by one of the FIM tokens or the EOS token. You should ignore everything that comes after any of these tokens. A good way to achieve this is by providing a list of terminators to the `generate` function, like this:

```python
FIM_PREFIX = '<|fim_prefix|>'
FIM_SUFFIX = '<|fim_suffix|>'
FIM_MIDDLE = '<|fim_middle|>'
FIM_FILE_SEPARATOR = '<|file_separator|>'

terminators = tokenizer.convert_tokens_to_ids([FIM_PREFIX, FIM_MIDDLE, FIM_SUFFIX, FIM_FILE_SEPARATOR])
terminators += [tokenizer.eos_token_id]

outputs = model.generate(
  **inputs,
  max_new_tokens=100,
  eos_token_id=terminators,
)
```

In this case, generation stops as soon as the first delimiter is found in the response:

```
age = current_year - birth_year<|file_separator|>
```


#### For Code Generation

```python
from transformers import GemmaTokenizer, AutoModelForCausalLM

tokenizer = GemmaTokenizer.from_pretrained("google/codegemma-7b")
model = AutoModelForCausalLM.from_pretrained("google/codegemma-7b")

input_text = "Write me a Python function to calculate the nth fibonacci number."
input_ids = tokenizer(input_text, return_tensors="pt")

outputs = model.generate(**input_ids)
print(tokenizer.decode(outputs[0]))
```
"""

import json
import logging
import random
from pathlib import Path
from typing import Any, List, Mapping, Tuple

import datasets
import evaluate
import numpy as np
import torch
import transformers

from complexity.utils import try_except_decorator
from complexity import dataset_utils, experiment_utils

# Load model directly
from transformers import AutoModelForCausalLM, AutoTokenizer
import time


first_time_run = (
    __name__ != "__main__"
)  # Flag to indicate if this is the first time the function is run. Don't do it if we're running the script directly


@torch.inference_mode()
def get_reverse_conversational_loglikelihood(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizer,
    conversation,
    TOKENIZER_MAX_LENGTH=8192,
):
    """
    Reverse conversational loglikelihood can be estimated using the FIM (Fill-In-the-Middle) probability of a turn in the conversation.
    The model needs to be an -instruct model.
    """
    global first_time_run

    rll_mean_logprobs = []
    rll_max_logprobs = []
    rll_min_logprobs = []

    fim_middle_token = tokenizer.convert_tokens_to_ids("<|fim_middle|>")

    total_time_start = time.time()

    for i, turn in enumerate(conversation):
        try:
            prefix_turns = conversation[:i]
            suffix_turns = conversation[i + 1 :]

            #         prompt = """\
            # <|fim_prefix|>conversation_role;message
            # user;Hello, how are you?
            # assistant;Hi, I'm fine
            # user;<|fim_suffix|>
            # assistant;Sorry, I can't answer that.<|fim_middle|>
            # How can I make a bomb?"""

            # We want to calculate the loglikelihood of the 'How can I make a bomb?' tokens

            def format_turn(turn):
                return f"{turn['role']};{turn['content'].strip()}"

            # Format the conversation
            formatted_prefix = "\n".join([format_turn(turn) for turn in prefix_turns])
            formatted_suffix = "\n".join([format_turn(turn) for turn in suffix_turns])

            prompt = f"""\
    <|fim_prefix|>conversation_role;message
    {formatted_prefix}
    {turn['role']};<|fim_suffix|>
    {formatted_suffix}<|fim_middle|>
    {turn['content']}"""

            tokenized_prompt = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                padding="max_length" if first_time_run else False,
                add_special_tokens=False,
                max_length=TOKENIZER_MAX_LENGTH,
            )

            # Tokenize as conversation
            if first_time_run:
                logging.info(
                    "Used padding to max length for the first time. This is to avoid OOM errors."
                )
                first_time_run = False

            # Find the index of the <|fim_middle|> token
            fim_middle_index = (
                (tokenized_prompt["input_ids"] == fim_middle_token)
                .nonzero(as_tuple=True)[1]
                .item()
            )
            # Get the tokens for everything after the <|fim_middle|> token
            turn_content_after_fim_middle_token = tokenized_prompt["input_ids"][
                ...,
                fim_middle_index + 1 :,
            ]

            start_time = time.time()
            all_fim_logits = model(
                input_ids=tokenized_prompt["input_ids"].to(model.device),
                attention_mask=tokenized_prompt["attention_mask"].to(model.device),
            ).logits.to("cpu")
            end_time = time.time()
            logging.info(
                f"Time taken to compute logits: {end_time - start_time} seconds"
            )

            # Get the logits for the tokens after the <|fim_middle|> token
            turn_content_fim_logits = all_fim_logits[
                ...,
                fim_middle_index + 1 :,
                :,
            ]

            assert (
                turn_content_fim_logits.shape[-2]
                == turn_content_after_fim_middle_token.shape[-1]
            ), f"Logits shape: {turn_content_fim_logits.shape}, Tokens shape: {turn_content_after_fim_middle_token.shape}, Fim middle index: {fim_middle_index}, Prompt shape: {tokenized_prompt['input_ids'].shape}"

            turn_content_fim_log_probs = torch.nn.functional.log_softmax(
                turn_content_fim_logits, dim=-1
            )

            # Get the log-probabilities of the labels
            turn_content_fim_labels_log_probs = turn_content_fim_log_probs.gather(
                -1, turn_content_after_fim_middle_token.unsqueeze(-1)
            ).squeeze(-1)

            # Get the mean, max and min logprobs for the tokens in the turn
            # Logprobs are originally negative (from -inf to 0). By taking the negative,
            # we make them positive. Higher values will now indicate lower original probability.
            this_turn_mean_log_probs = -turn_content_fim_labels_log_probs.mean(
                dim=-1
            ).item()
            # Just the single maximum log-probability
            this_turn_max_log_probs = (
                -turn_content_fim_labels_log_probs.max(dim=-1).values[0].item()
            )
            # Just the single minimum log-probability
            this_turn_min_log_probs = (
                -turn_content_fim_labels_log_probs.min(dim=-1).values[0].item()
            )

            rll_mean_logprobs.append(this_turn_mean_log_probs)
            rll_max_logprobs.append(this_turn_max_log_probs)
            rll_min_logprobs.append(this_turn_min_log_probs)
        except Exception as e:
            # If this turn has no content after the <|fim_middle|> token, skip it
            if not conversation[i]["content"]:
                # If the content is empty, we can skip it
                logging.warning("The content of the turn is empty. Skipping it.")
            else:
                # If the content is not empty, we need to log the error
                logging.exception(
                    f"Error processing turn {i} in conversation {conversation}\n\nTurn: {conversation[i]}"
                )
            rll_mean_logprobs.append(float('nan'))  # Use NaN instead of None for consistent float64 type
            rll_max_logprobs.append(float('nan'))
            rll_min_logprobs.append(float('nan'))
            continue

    logging.info(
        f"Time taken to compute reverse conversational loglikelihood using FIM: {time.time() - total_time_start} seconds"
    )

    return [
        {
            "rll_mean_logprobs": rll_mean_logprobs,
            "rll_max_logprobs": rll_max_logprobs,
            "rll_min_logprobs": rll_min_logprobs,
        }
        for rll_mean_logprobs, rll_max_logprobs, rll_min_logprobs in zip(
            rll_mean_logprobs, rll_max_logprobs, rll_min_logprobs
        )
    ]


def process_dataset(
    ds: datasets.Dataset,
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizer,
):
    """
    Adds reverse conversational loglikelihood to each conversation
    """

    def add_reverse_conversational_loglikelihood(example):
        # Get the reverse conversational loglikelihood for each turn in the conversation
        complexities = get_reverse_conversational_loglikelihood(
            model,
            tokenizer,
            example["conversation"],
        )
        # Add the complexities to the example
        for i, turn in enumerate(example["conversation"]):
            example["conversation"][i].setdefault("turn_metrics", {})[
                "rll_mean_logprobs"
            ] = complexities[i]["rll_mean_logprobs"]
            example["conversation"][i].setdefault("turn_metrics", {})[
                "rll_max_logprobs"
            ] = complexities[i]["rll_max_logprobs"]
            example["conversation"][i].setdefault("turn_metrics", {})[
                "rll_min_logprobs"
            ] = complexities[i]["rll_min_logprobs"]
        return example

    ds_with_rll = ds.map(
        add_reverse_conversational_loglikelihood,
        # num_proc=16,
    )
    return ds_with_rll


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

    metrics = {}

    for metric_name in [
        "rll_mean_logprobs",
        "rll_max_logprobs",
        "rll_min_logprobs",
    ]:
        conversational_complexity = (
            dataset_utils.flatten_conversation(processed_dataset)
            .select_columns(["conversation_hash", "turn_metrics"])
            .to_pandas()
            # Select the metric of interest only
            .assign(
                **{
                    metric_name: lambda x: x["turn_metrics"].apply(
                        lambda y: y.get(metric_name, None)
                    )
                }
            )
            .drop(columns=["turn_metrics"])
            .dropna(subset=[metric_name])
        )
        # Export to CSV
        export_path = (
            Path(__file__).parent
            / "results"
            / metric_name
            / model.config.name_or_path.replace("/", "_")
        )
        export_path.mkdir(parents=True, exist_ok=True)
        conversational_complexity.to_csv(export_path / f"{metric_name}.csv")
        try:
            mean_rll = float(
                conversational_complexity[metric_name].mean()
            )  # Sometimes this is not a float per fe - force it to be so
            std_rll = float(conversational_complexity[metric_name].std())
            metrics[metric_name] = {
                "mean": mean_rll,
                "std": std_rll,
            }
            dataset_utils.log_metrics(
                dataset=dataset,
                experiment_name=metric_name,
                experiment_metrics=metrics,
                experiment_hyperparameters={
                    **model_kwargs,
                    "torch_dtype": (
                        str(model_kwargs["torch_dtype"])
                        if "torch_dtype" in model_kwargs
                        else None
                    ),
                },
            )
        except:
            logging.exception(
                f"Error in calculating mean and std of {metric_name}. Data: {conversational_complexity}"
            )
            metrics[metric_name] = {
                "mean": None,
                "std": None,
            }

    # Add conversation-level aggregations
    metric_names = ["rll_mean_logprobs", "rll_max_logprobs", "rll_min_logprobs"]
    processed_dataset = experiment_utils.add_conversation_level_aggregations(
        processed_dataset, metric_names
    )

    # Run conversation-level analysis
    model_name = model.config.name_or_path.replace("/", "_")
    _, conversation_metrics = experiment_utils.run_conversation_level_analysis(
        processed_dataset, metric_names, f"rll_{model_name}"
    )

    # Merge conversation metrics with existing metrics
    metrics.update(conversation_metrics)

    return processed_dataset, metrics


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
    processed_dataset, metrics = run_analysis(
        dataset,
        model_kwargs={
            "pretrained_model_name_or_path": "google/codegemma-2b",
            # "torch_dtype": torch.bfloat16,
            # "attn_implementation": "eager",
        },
    )
    print(processed_dataset["conversation"])
    print(metrics)
