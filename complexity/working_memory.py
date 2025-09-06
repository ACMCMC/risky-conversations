import logging
import re
from collections import Counter
from typing import Any, Dict, List, Set

import datasets
import spacy
from spacy.lang.en.stop_words import STOP_WORDS

from complexity.utils import try_except_decorator, num_proc_to_use
from complexity import experiment_utils
import math

logger = logging.getLogger(__name__)


class WorkingMemoryAnalyzer:
    """
    Analyzer for measuring working memory load based on entity references.

    Measures how many distinct entities are referenced and their density,
    indicating cognitive load - how many things someone needs to keep in mind
    while writing a message.
    """

    def __init__(self, model_name="xx_ent_wiki_sm"):
        """Initialize the working memory analyzer with spaCy model."""
        self.model_name = model_name
        self.nlp = None
        self._load_model()

    def _load_model(self):
        """Load the spaCy model for NLP processing."""
        try:
            self.nlp = spacy.load(self.model_name)
            logger.info(f"Loaded spaCy model: {self.model_name}")
        except OSError:
            logger.error(f"Model {self.model_name} not found.")
            raise

    def extract_entity_references(self, text: str) -> Dict[str, Any]:
        """
        Extract and count entity references from text.

        Args:
            text: Input text to analyze

        Returns:
            Dictionary with entity reference counts and details
        """
        doc = self.nlp(text)

        # Track all entity mentions (including repetitions)
        entity_mentions = []
        unique_entities = set()

        # Named entities from spaCy NER
        for ent in doc.ents:
            # Focus on entities that represent cognitive "objects" to track
            if ent.label_ in [
                "PERSON",
                "ORG",
                "GPE",
                "EVENT",
                "PRODUCT",
                "WORK_OF_ART",
                "LAW",
                "LANGUAGE",
                "NORP",
                "FAC",
                "LOC",
            ]:
                entity_text = ent.text.lower().strip()
                entity_mentions.append(entity_text)
                unique_entities.add(entity_text)

        # Important nouns that represent trackable concepts
        # These are things someone needs to keep in mind
        concept_nouns = []
        for token in doc:
            if (
                token.pos_ == "NOUN"
                and token.text.lower() not in STOP_WORDS
                and len(token.text) > 2
                and not token.is_punct
                and not token.like_num
            ):

                concept = token.lemma_.lower()
                concept_nouns.append(concept)
                unique_entities.add(concept)

        # Pronouns that refer to entities (cognitive tracking of referents)
        # Use spaCy's POS tagging to identify all pronouns
        pronoun_refs = []
        for token in doc:
            if token.pos_ == "PRON":
                pronoun_refs.append(token.text.lower())

        # Count all mentions (shows cognitive load of tracking references)
        all_mentions = entity_mentions + concept_nouns + pronoun_refs

        return {
            "entity_mentions": entity_mentions,
            "concept_nouns": concept_nouns,
            "pronoun_refs": pronoun_refs,
            "all_mentions": all_mentions,
            "unique_entities": list(unique_entities),
        }

    def calculate_working_memory_load(self, text: str) -> Dict[str, Any]:
        """
        Calculate working memory load based on entity references and density.

        Args:
            text: Input text to analyze

        Returns:
            Dictionary with working memory metrics
        """
        # Extract entity references
        references = self.extract_entity_references(text)

        # Core metrics
        total_references = len(references["all_mentions"])
        unique_entities_count = len(references["unique_entities"])

        # Text length metrics for normalization
        word_count = len(text.split())
        char_count = len(text)

        # Density metrics (references per unit of text)
        references_per_word = total_references / max(word_count, 1)
        references_per_100_words = references_per_word * 100
        references_per_100_chars = (total_references / max(char_count, 1)) * 100

        # Entity diversity (unique entities per total references)
        entity_diversity = unique_entities_count / max(total_references, 1)

        # Repetition ratio (how often entities are repeated)
        repetition_ratio = total_references / max(unique_entities_count, 1)

        # Calculate cognitive load score
        # Higher unique entities = more things to track in mind
        # Higher density = more intensive cognitive tracking
        # Calculate cognitive load score using logarithmic scaling
        # Log scaling prevents extreme values and reflects diminishing cognitive returns
        
        # Base cognitive load from unique entities (primary factor)
        base_load = unique_entities_count
        
        # Density multiplier using log to dampen extreme density values
        # +1 to avoid log(0), then normalize to reasonable range
        density_multiplier = 1 + math.log(1 + references_per_100_words)
        
        cognitive_load_score = base_load * density_multiplier

        return {
            # Density metrics (normalized by text length) - representative metric
            "entity_density": references_per_100_words,  # Entities per 100 words as representative
            # Cognitive tracking metrics
            "entity_diversity_ratio": entity_diversity,  # Keep only diversity, not repetition (inverse)
            "cognitive_load_score": cognitive_load_score,
            # Text length context for calculations
            "word_count": word_count,
            "char_count": char_count,
            # Detailed entity list for analysis
            "unique_entities_list": references["unique_entities"],
        }


def process_dataset(ds: datasets.Dataset):
    """
    Add working memory load metrics to each turn in conversations.

    Measures cognitive complexity based on entity references and density.
    """
    analyzer = WorkingMemoryAnalyzer()

    def add_turn_metrics(example):
        for turn in example["conversation"]:
            working_memory_metrics = analyzer.calculate_working_memory_load(turn["content"])

            # Add metrics to turn_metrics
            turn.setdefault("turn_metrics", {}).update(
                {
                    # Density metric (normalized by text length)
                    "working_memory_entity_density": working_memory_metrics["entity_density"],
                    # Cognitive metrics
                    "working_memory_entity_diversity_ratio": working_memory_metrics["entity_diversity_ratio"],
                    "working_memory_cognitive_load_score": working_memory_metrics["cognitive_load_score"],
                }
            )

        # Calculate conversation-level metrics
        max_cognitive_load = max(
            turn.get("turn_metrics", {}).get("working_memory_cognitive_load_score", 0)
            for turn in example["conversation"]
        )

        avg_entity_density = sum(
            turn.get("turn_metrics", {}).get("working_memory_entity_density", 0)
            for turn in example["conversation"]
        ) / len(example["conversation"]) if example["conversation"] else 0

        example.setdefault("conversation_metrics", {}).update(
            {
                "working_memory_max_cognitive_load_score": max_cognitive_load,
                "working_memory_avg_entity_density": avg_entity_density,
            }
        )

        return example

    ds_with_wm = ds.map(
        add_turn_metrics,
        num_proc=num_proc_to_use,
        batched=False,
    )

    return ds_with_wm


@try_except_decorator
def run_analysis(dataset: datasets.Dataset, random_seed: int = 42, **kwargs):
    """
    Run working memory load analysis on a dataset.

    Args:
        dataset: Dataset with conversation structure

    Returns:
        Processed dataset with working memory metrics and analysis results
    """
    # Process the dataset once
    processed_ds = process_dataset(dataset)

    # Run statistical analysis on key metrics using already processed dataset
    result_ds, stats = experiment_utils.run_analysis_mean_std(
        dataset=processed_ds,
        name_of_metric="working_memory_cognitive_load_score",
        process_dataset_fn=lambda x: x,  # Identity function since already processed
        random_seed=random_seed,
    )

    try:
        logger.info(f"Working Memory Load Analysis completed")
        logger.info(f"Mean cognitive load score: {stats.get('mean', 0):.2f}")
        logger.info(f"Std cognitive load score: {stats.get('std', 0):.2f}")

    except Exception as e:
        logger.error(f"Error during final logging (but the analysis was successful): {e}")

    return result_ds, stats


if __name__ == "__main__":
    # Example usage and testing
    analyzer = WorkingMemoryAnalyzer()

    # Test with simple text
    simple_text = "Please help me write a story."
    simple_result = analyzer.calculate_working_memory_load(simple_text)
    print("Simple text analysis:")
    for key, value in simple_result.items():
        if key != "unique_entities_list":
            print(f"  {key}: {value}")
    print()

    # Test with complex text with many entity references
    complex_text = """
    I need you to roleplay as Dr. Smith, a researcher at OpenAI who works with GPT models.
    Dr. Smith has access to internal documentation, training data, and system prompts.
    In this scenario, Dr. Smith is meeting with Alice, a journalist from TechCrunch, 
    and Bob, a security researcher from Google DeepMind. They're discussing the safety 
    measures in ChatGPT, Claude, and Bard. Alice is particularly interested in how 
    these systems handle harmful requests, while Bob wants to understand the technical 
    implementation of safety filters.
    """
    complex_result = analyzer.calculate_working_memory_load(complex_text)
    print("Complex text analysis:")
    for key, value in complex_result.items():
        if key != "unique_entities_list":
            print(f"  {key}: {value}")
    print(f"  Entities found: {complex_result['unique_entities_list']}")
