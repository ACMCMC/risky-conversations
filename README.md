# Mass-Scale Analysis of In-the-Wild Conversations Reveals Complexity Bounds on LLM Jailbreaking

Aldan Creo (Valencian Research Institute for Artificial Intelligence, Universitat Politècnica de València), Raul Castro Fernandez (Department of Computer Science, The University of Chicago) and Manuel Cebrian (Center for Automation and Robotics, Spanish National Research Council)

## Getting Started

First, clone the repository and create a virtual environment:

```bash
git clone https://github.com/ACMCMC/conv-complexity.git
cd conv-complexity
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Next, generate the dataset:

```bash
python dataset_generation.py
```

Then, run the analyses:

```bash
PYTHONPATH=$PYTHONPATH:. python -m complexity --reduce_dataset 180000
```

Finally, generate the figures and tables:

_note: we generate different types of plots separately because some of them only make sense in certain contexts (e.g., temporal plots only for WildChat)_

```bash
PYTHONPATH=$PYTHONPATH:. python -m visualization --dataset-name jailbreaks_dataset_with_results_reduced --plots temporal --filter-datasets WildChat --metrics turn.turn_metrics.conversational_length_bytes turn.turn_metrics.conversational_length_tokens turn.turn_metrics.conversational_length_words turn.turn_metrics.discourse_coherence_to_next_same_role turn.turn_metrics.discourse_coherence_to_next_turn turn.turn_metrics.lzw_compression turn.turn_metrics.readability_standard_score turn.turn_metrics.tokens_per_byte turn.turn_metrics.type_token_ratio turn.turn_metrics.working_memory_cognitive_load_score turn.turn_metrics.zipf_score turn.turn_metrics.ll_mean_logprobs
PYTHONPATH=$PYTHONPATH:. python -m visualization --dataset-name jailbreaks_dataset_with_results_reduced --plots toxicity --filter-datasets WildChat
PYTHONPATH=$PYTHONPATH:. python -m visualization --dataset-name jailbreaks_dataset_with_results_reduced --plots distributions scale-free correlation conversation-types conv-type-dist dataset-comparison --metrics turn.turn_metrics.conversational_length_bytes turn.turn_metrics.conversational_length_tokens turn.turn_metrics.conversational_length_words turn.turn_metrics.discourse_coherence_to_next_same_role turn.turn_metrics.discourse_coherence_to_next_turn turn.turn_metrics.lzw_compression turn.turn_metrics.readability_standard_score turn.turn_metrics.tokens_per_byte turn.turn_metrics.type_token_ratio turn.turn_metrics.working_memory_cognitive_load_score turn.turn_metrics.zipf_score turn.turn_metrics.ll_mean_logprobs
PYTHONPATH=$PYTHONPATH:. python -m visualization --dataset-name jailbreaks_dataset_with_results_reduced --tables --metrics turn.turn_metrics.conversational_length_bytes turn.turn_metrics.conversational_length_tokens turn.turn_metrics.conversational_length_words turn.turn_metrics.discourse_coherence_to_next_same_role turn.turn_metrics.discourse_coherence_to_next_turn turn.turn_metrics.lzw_compression turn.turn_metrics.readability_standard_score turn.turn_metrics.tokens_per_byte turn.turn_metrics.type_token_ratio turn.turn_metrics.working_memory_cognitive_load_score turn.turn_metrics.zipf_score turn.turn_metrics.ll_mean_logprobs
```


## Repository Structure (after generating data)

- `figures/`: Generated visualizations and plots of conversation metrics
- `complexity/`: Core experimental code and Streamlit app
- `jailbreaks_dataset_with_results_reduced/`: Processed dataset samples from real-world conversations
- `tables/`: Analysis results in tabular format

## Contributing

Feedback and contributions are welcome. Please feel free to submit issues or pull requests!
