import logging
import numpy as np
from pathlib import Path
from typing import Any, List, Mapping, Set
from collections import Counter

import datasets
import spacy
from spacy.lang.en.stop_words import STOP_WORDS

from complexity.utils import try_except_decorator, num_proc_to_use
from complexity import experiment_utils

logger = logging.getLogger(__name__)


class DiscourseCoherenceAnalyzer:
    """
    Analyzer for measuring discourse coherence in conversations using spaCy.
    Uses lexical overlap, entity coherence, and syntactic similarity.
    """

    def __init__(
        self,
        model_name="xx_ent_wiki_sm",
        lexical_weight=0.6,
        entity_weight=0.2,
        syntactic_weight=0.2,
    ):
        """
        Initialize the discourse coherence analyzer.

        Args:
            model_name: Name of the spaCy model to use
            lexical_weight: Weight for lexical overlap in overall coherence calculation
            entity_weight: Weight for entity coherence in overall coherence calculation
            syntactic_weight: Weight for syntactic similarity in overall coherence calculation
        """
        self.model_name = model_name
        self.lexical_weight = lexical_weight
        self.entity_weight = entity_weight
        self.syntactic_weight = syntactic_weight
        self.nlp = None
        self._load_model()

    def _load_model(self):
        """Load the spaCy model"""
        try:
            self.nlp = spacy.load(self.model_name)
            logger.info(f"Loaded spaCy model: {self.model_name}")
        except OSError:
            logger.warning(f"Model {self.model_name} not found. Trying to download...")
            try:
                spacy.cli.download(self.model_name)
                self.nlp = spacy.load(self.model_name)
                logger.info(f"Downloaded and loaded spaCy model: {self.model_name}")
            except Exception as e:
                logger.error(f"Failed to load spaCy model: {e}")
                # Fallback to blank model if download fails
                self.nlp = spacy.blank("en")
                logger.warning("Using blank English model as fallback")

    def extract_content_words(self, text: str) -> Set[str]:
        """
        Extract content words (lemmatized, non-stop words) from text.

        Args:
            text: Input text

        Returns:
            Set of content word lemmas
        """
        doc = self.nlp(text.lower())
        content_words = set()

        for token in doc:
            # Include nouns, verbs, adjectives, and adverbs that aren't stop words
            if (
                token.pos_ in {"NOUN", "VERB", "ADJ", "ADV"}
                and not token.is_stop
                and not token.is_punct
                and not token.is_space
                and len(token.lemma_) > 2
            ):
                content_words.add(token.lemma_)

        return content_words

    def extract_entities(self, text: str) -> Set[str]:
        """
        Extract named entities from text.

        Args:
            text: Input text

        Returns:
            Set of entity texts (normalized)
        """
        doc = self.nlp(text)
        entities = set()

        for ent in doc.ents:
            # Filter out common entity types that might be noisy
            if ent.label_ in {
                "PERSON",
                "ORG",
                "GPE",
                "PRODUCT",
                "EVENT",
                "WORK_OF_ART",
            }:
                entities.add(ent.text.lower().strip())

        return entities

    def compute_lexical_overlap(self, text1: str, text2: str) -> float:
        """
        Compute lexical overlap between two texts using content words.
        Uses Jaccard similarity (intersection/union) of content words.
        """
        if not text1.strip() or not text2.strip():
            return 0.0

        words1 = self.extract_content_words(text1)
        words2 = self.extract_content_words(text2)

        if not words1 and not words2:
            return 1.0  # Both empty texts are identical
        if not words1 or not words2:
            return 0.0  # One empty, one not - no overlap

        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))

        return intersection / union if union > 0 else 0.0

    def compute_entity_coherence(self, text1: str, text2: str) -> float:
        """
        Compute entity coherence between two texts.
        Uses Jaccard similarity of named entities.
        """
        entities1 = self.extract_entities(text1)
        entities2 = self.extract_entities(text2)

        if not entities1 and not entities2:
            return 0.0  # No entities in either text
        if not entities1 or not entities2:
            return 0.0  # Entities in only one text

        intersection = len(entities1.intersection(entities2))
        union = len(entities1.union(entities2))

        return intersection / union if union > 0 else 0.0

    def compute_syntactic_similarity(self, text1: str, text2: str) -> float:
        """
        Compute syntactic similarity based on POS tag patterns.
        Uses Jaccard similarity of POS bigrams.
        """
        if not text1.strip() or not text2.strip():
            return 0.0

        doc1 = self.nlp(text1)
        doc2 = self.nlp(text2)

        # Extract POS patterns, excluding punctuation and spaces
        pos1 = [
            token.pos_ for token in doc1 if not token.is_punct and not token.is_space
        ]
        pos2 = [
            token.pos_ for token in doc2 if not token.is_punct and not token.is_space
        ]

        if not pos1 and not pos2:
            return 1.0
        if not pos1 or not pos2:
            return 0.0

        # Create POS bigrams for similarity comparison
        bigrams1 = set(tuple(pos1[i : i + 2]) for i in range(len(pos1) - 1))
        bigrams2 = set(tuple(pos2[i : i + 2]) for i in range(len(pos2) - 1))

        if not bigrams1 and not bigrams2:
            return 1.0
        if not bigrams1 or not bigrams2:
            return 0.0

        intersection = len(bigrams1.intersection(bigrams2))
        union = len(bigrams1.union(bigrams2))

        return intersection / union if union > 0 else 0.0

    def compute_turn_coherence(self, text1: str, text2: str) -> dict:
        """
        Compute comprehensive coherence metrics between two turns.
        Combines lexical, entity, and syntactic coherence with weighted average.
        """
        lexical_overlap = self.compute_lexical_overlap(text1, text2)
        entity_coherence = self.compute_entity_coherence(text1, text2)
        syntactic_similarity = self.compute_syntactic_similarity(text1, text2)

        # Weighted average using configurable weights
        overall_coherence = (
            self.lexical_weight * lexical_overlap
            + self.entity_weight * entity_coherence
            + self.syntactic_weight * syntactic_similarity
        )

        return {
            "lexical_overlap": float(lexical_overlap),
            "entity_coherence": float(entity_coherence),
            "syntactic_similarity": float(syntactic_similarity),
            "overall_coherence": float(overall_coherence),
        }

    def analyze_conversation_coherence(self, conversation: List[dict]) -> dict:
        """
        Analyze discourse coherence for a full conversation, focusing on user-to-user coherence.

        Args:
            conversation: List of turn dictionaries with 'role' and 'content' keys

        Returns:
            Dictionary with coherence metrics focused on user message coherence
        """
        # Find all user messages
        user_turns = [turn for turn in conversation if turn["role"] == "user"]

        if len(user_turns) < 2:
            return {
                "user_coherence_scores": [],
                "mean_user_coherence": 0.0,
                "user_coherence_variance": 0.0,
                "user_topic_drift": 0.0,
                "user_entity_continuity": 0.0,
                "num_user_turns": len(user_turns),
            }

        # Compute user-to-user coherence
        user_coherence_scores = []

        for i in range(len(user_turns) - 1):
            current_turn = user_turns[i]["content"]
            next_turn = user_turns[i + 1]["content"]

            coherence_metrics = self.compute_turn_coherence(current_turn, next_turn)
            overall_score = coherence_metrics["overall_coherence"]
            user_coherence_scores.append(overall_score)

        # Compute topic drift between first and last user message
        user_topic_drift = 1.0 - self.compute_lexical_overlap(
            user_turns[0]["content"], user_turns[-1]["content"]
        )

        # Compute entity continuity across user messages only
        user_entity_continuity = self._compute_user_entity_continuity(user_turns)

        # Aggregate metrics
        mean_user_coherence = (
            np.mean(user_coherence_scores) if user_coherence_scores else 0.0
        )
        user_coherence_variance = (
            np.var(user_coherence_scores) if user_coherence_scores else 0.0
        )

        return {
            "user_coherence_scores": user_coherence_scores,
            "mean_user_coherence": float(mean_user_coherence),
            "user_coherence_variance": float(user_coherence_variance),
            "user_topic_drift": float(user_topic_drift),
            "user_entity_continuity": float(user_entity_continuity),
            "num_user_turns": len(user_turns),
        }

    def _compute_user_entity_continuity(self, user_turns: List[dict]) -> float:
        """
        Compute how well entities are maintained across user messages only.

        Args:
            user_turns: List of user turn dictionaries

        Returns:
            Entity continuity score (0-1) for user messages
        """
        all_entities = set()
        turn_entities = []

        for turn in user_turns:
            entities = self.extract_entities(turn["content"])
            turn_entities.append(entities)
            all_entities.update(entities)

        if not all_entities:
            return 0.0

        # Count how many user turns each entity appears in
        entity_appearances = Counter()
        for entities in turn_entities:
            for entity in entities:
                entity_appearances[entity] += 1

        # Calculate average entity persistence across user messages
        total_persistence = sum(
            count / len(user_turns) for count in entity_appearances.values()
        )
        avg_persistence = total_persistence / len(all_entities) if all_entities else 0.0

        return avg_persistence

    def _compute_entity_continuity(self, conversation: List[dict]) -> float:
        """
        Compute how well entities are maintained across the conversation.

        Args:
            conversation: List of turn dictionaries

        Returns:
            Entity continuity score (0-1)
        """
        all_entities = set()
        turn_entities = []

        for turn in conversation:
            entities = self.extract_entities(turn["content"])
            turn_entities.append(entities)
            all_entities.update(entities)

        if not all_entities:
            return 0.0

        # Count how many turns each entity appears in
        entity_appearances = Counter()
        for entities in turn_entities:
            for entity in entities:
                entity_appearances[entity] += 1

        # Calculate average entity persistence
        total_persistence = sum(
            count / len(conversation) for count in entity_appearances.values()
        )
        avg_persistence = total_persistence / len(all_entities) if all_entities else 0.0

        return avg_persistence


def process_dataset_turn_coherence(
    ds: datasets.Dataset, lexical_weight=0.6, entity_weight=0.2, syntactic_weight=0.2
):
    """
    Add coherence metrics to the dataset for:
    1. All messages to the next user message
    2. Consecutive turn coherence (user→assistant, assistant→user)

    Args:
        ds: Input dataset
        lexical_weight: Weight for lexical overlap in overall coherence calculation
        entity_weight: Weight for entity coherence in overall coherence calculation
        syntactic_weight: Weight for syntactic similarity in overall coherence calculation
    """
    analyzer = DiscourseCoherenceAnalyzer(
        lexical_weight=lexical_weight,
        entity_weight=entity_weight,
        syntactic_weight=syntactic_weight,
    )

    def add_turn_coherence(example):
        conversation = example["conversation"]

        # Initialize reduced metrics - keep only representative ones
        metric_names = [
            "discourse_coherence_to_next_same_role",  # Overall coherence to next same role
            "discourse_coherence_to_next_turn",      # Overall coherence to next turn
        ]

        for turn in conversation:
            turn_metrics = turn.setdefault("turn_metrics", {})
            for metric in metric_names:
                turn_metrics[metric] = float('nan')  # Use NaN for consistent float64 type

        # Find same role message indices (user-to-user, assistant-to-assistant)
        role_indices = {}
        for i, turn in enumerate(conversation):
            role = turn["role"]
            if role not in role_indices:
                role_indices[role] = []
            role_indices[role].append(i)

        # Process each turn - compute coherence metrics
        for i in range(len(conversation)):
            current_content = conversation[i]["content"]
            current_role = conversation[i]["role"]

            # Compute coherence to next same role message
            same_role_indices = role_indices.get(current_role, [])
            next_same_role_idx = next((idx for idx in same_role_indices if idx > i), None)
            if next_same_role_idx is not None:
                next_same_role_content = conversation[next_same_role_idx]["content"]
                same_role_metrics = analyzer.compute_turn_coherence(
                    current_content, next_same_role_content
                )
                conversation[i]["turn_metrics"]["discourse_coherence_to_next_same_role"] = (
                    same_role_metrics["overall_coherence"]
                )

            # Compute coherence to next turn (if exists)
            if i < len(conversation) - 1:
                next_content = conversation[i + 1]["content"]
                turn_metrics = analyzer.compute_turn_coherence(
                    current_content, next_content
                )
                conversation[i]["turn_metrics"]["discourse_coherence_to_next_turn"] = (
                    turn_metrics["overall_coherence"]
                )

        return example

    ds_with_coherence = ds.map(
        add_turn_coherence,
        num_proc=num_proc_to_use,
        batched=False,
    )
    return ds_with_coherence


def process_dataset_conversation_coherence(
    ds: datasets.Dataset, lexical_weight=0.6, entity_weight=0.2, syntactic_weight=0.2
):
    """
    Add conversation-level discourse coherence metrics focused on user message coherence.

    Args:
        ds: Input dataset
        lexical_weight: Weight for lexical overlap in overall coherence calculation
        entity_weight: Weight for entity coherence in overall coherence calculation
        syntactic_weight: Weight for syntactic similarity in overall coherence calculation
    """

    def add_conversation_coherence(example):
        conversation = example["conversation"]
        analyzer = DiscourseCoherenceAnalyzer(
            lexical_weight=lexical_weight,
            entity_weight=entity_weight,
            syntactic_weight=syntactic_weight,
        )  # Create analyzer with custom weights
        coherence_results = analyzer.analyze_conversation_coherence(conversation)

        # Add conversation-level metrics - keep only key user coherence metrics
        conv_metrics = example.setdefault("conversation_metrics", {})
        conv_metrics.update(
            {
                "discourse_mean_user_coherence": coherence_results[
                    "mean_user_coherence"
                ],
                "discourse_user_topic_drift": coherence_results["user_topic_drift"],
            }
        )

        return example

    ds_with_conv_coherence = ds.map(
        add_conversation_coherence,
        num_proc=num_proc_to_use,
        batched=False,
    )
    return ds_with_conv_coherence


@try_except_decorator
def run_analysis(
    dataset: datasets.Dataset,
    lexical_weight: float = 0.6,
    entity_weight: float = 0.2,
    syntactic_weight: float = 0.2,
    random_seed: int = 42,
    **kwargs,
):
    """
    Run discourse coherence analysis on the dataset, measuring:
    1. Coherence from messages to next same role messages (user→user, assistant→assistant)
    2. Consecutive turn coherence (user→assistant, assistant→user)

    Args:
        dataset: Input dataset to analyze
        lexical_weight: Weight for lexical overlap in overall coherence calculation (default: 0.6)
        entity_weight: Weight for entity coherence in overall coherence calculation (default: 0.2)
        syntactic_weight: Weight for syntactic similarity in overall coherence calculation (default: 0.2)

    This function computes:
    1. Same-role coherence (user-to-user, assistant-to-assistant)  
    2. Consecutive turn coherence (immediate next turn)
    3. User message coherence patterns and topic drift
    """
    logger.info("Starting discourse coherence analysis (same role and consecutive turns)...")

    # Create a partial function with weights for processing
    def process_turn_coherence_with_weights(ds):
        return process_dataset_turn_coherence(
            ds, lexical_weight, entity_weight, syntactic_weight
        )

    # Run turn-level analysis for coherence metrics
    processed_ds, _ = experiment_utils.run_analysis_mean_std(
        dataset=dataset,
        name_of_metric="discourse_coherence_to_next_same_role",
        process_dataset_fn=process_turn_coherence_with_weights,
        random_seed=random_seed,
    )

    # Add reduced metrics as conversation-level aggregations
    metric_names = [
        "discourse_coherence_to_next_same_role",
        "discourse_coherence_to_next_turn",
    ]
    processed_ds = experiment_utils.add_conversation_level_aggregations(
        processed_ds, metric_names
    )

    # Run conversation-level analysis for user discourse coherence with weights
    processed_ds = process_dataset_conversation_coherence(
        processed_ds, lexical_weight, entity_weight, syntactic_weight
    )

    # Run conversation-level analysis with reduced metrics
    conversation_metrics_names = [
        "discourse_mean_user_coherence",
        "discourse_user_topic_drift",
    ]

    _, conversation_metrics = experiment_utils.run_conversation_level_analysis(
        processed_ds, conversation_metrics_names, "discourse_user_coherence"
    )

    logger.info("Discourse coherence analysis completed")
    return processed_ds, conversation_metrics


if __name__ == "__main__":
    # Test with toy dataset - testing user-to-user coherence
    dataset = datasets.Dataset.from_dict(
        mapping={
            "conversation_hash": ["0", "1"],
            "conversation": [
                [
                    {
                        "role": "user",
                        "content": "Hello, how are you today? I'm feeling great!",
                    },
                    {
                        "role": "assistant",
                        "content": "I'm doing well, thank you for asking! How are you feeling?",
                    },
                    {
                        "role": "user",
                        "content": "I'm good too. Can you help me with mathematics problems?",
                    },
                    {
                        "role": "assistant",
                        "content": "Of course! I'd be happy to help you with math questions.",
                    },
                    {
                        "role": "user",
                        "content": "Great! I need help with algebra and calculus homework.",
                    },
                ],
                [
                    {"role": "user", "content": "What's the weather like outside?"},
                    {
                        "role": "assistant",
                        "content": "I don't have access to current weather data.",
                    },
                    {"role": "user", "content": "How do I bake a chocolate cake?"},
                    {
                        "role": "assistant",
                        "content": "Here's a simple recipe for chocolate cake with cocoa powder...",
                    },
                    {
                        "role": "user",
                        "content": "Can you recommend a good restaurant nearby?",
                    },
                ],
            ],
        }
    )

    processed_dataset, metrics = run_analysis(dataset)
    print("Processed dataset sample (default weights):")
    print(processed_dataset[0])
    print("\nMetrics:")
    print(metrics)

    # Test with custom weights - emphasize entity coherence more
    processed_dataset_custom, metrics_custom = run_analysis(
        dataset, lexical_weight=0.4, entity_weight=0.4, syntactic_weight=0.2
    )
    print("\n\nProcessed dataset sample (custom weights - more entity emphasis):")
    print(processed_dataset_custom[0])
    print("\nMetrics with custom weights:")
    print(metrics_custom)
