"""
DPO Data Module

Handles loading, preprocessing, and batching of preference datasets for DPO training.
Supports multiple data formats including JSON, JSONL, and HuggingFace datasets.
"""

import json
import random
from typing import Dict, List, Optional, Iterator, Tuple, Union, Any
from dataclasses import dataclass
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import PreTrainedTokenizer
import logging

logger = logging.getLogger(__name__)


@dataclass
class PreferenceExample:
    """Single preference example with prompt and chosen/rejected completions.
    
    Attributes:
        prompt: The input prompt/question
        chosen: The preferred completion
        rejected: The non-preferred completion
        metadata: Optional metadata dictionary
    """
    prompt: str
    chosen: str
    rejected: str
    metadata: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "prompt": self.prompt,
            "chosen": self.chosen,
            "rejected": self.rejected,
            "metadata": self.metadata or {},
        }


class PreferenceDataset(Dataset):
    """Dataset for DPO preference learning.
    
    This dataset handles pairs of chosen and rejected completions
    for each prompt, preparing them for DPO training.
    
    Example:
        ```python
        dataset = PreferenceDataset.from_json("data/preferences.json")
        dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
        ```
    """
    
    def __init__(
        self,
        examples: List[PreferenceExample],
        tokenizer: PreTrainedTokenizer,
        max_length: int = 512,
        max_prompt_length: int = 128,
    ):
        """Initialize the preference dataset.
        
        Args:
            examples: List of preference examples
            tokenizer: Tokenizer for encoding text
            max_length: Maximum total sequence length
            max_prompt_length: Maximum prompt length
        """
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.max_prompt_length = max_prompt_length
        
        logger.info(f"Loaded {len(examples)} preference examples")
    
    def __len__(self) -> int:
        """Return the number of examples."""
        return len(self.examples)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get a single example by index.
        
        Args:
            idx: Example index
            
        Returns:
            Dictionary with encoded tensors
        """
        example = self.examples[idx]
        
        # Encode chosen completion
        chosen_text = f"{example.prompt}{example.chosen}"
        chosen_encoded = self.tokenizer(
            chosen_text,
            max_length=self.max_length,
            truncation=True,
            padding=False,
            return_tensors=None,
        )
        
        # Encode rejected completion
        rejected_text = f"{example.prompt}{example.rejected}"
        rejected_encoded = self.tokenizer(
            rejected_text,
            max_length=self.max_length,
            truncation=True,
            padding=False,
            return_tensors=None,
        )
        
        # Encode prompt to get its length
        prompt_encoded = self.tokenizer(
            example.prompt,
            max_length=self.max_prompt_length,
            truncation=True,
            padding=False,
            return_tensors=None,
        )
        prompt_length = len(prompt_encoded["input_ids"])
        
        return {
            "chosen_input_ids": chosen_encoded["input_ids"],
            "chosen_attention_mask": chosen_encoded["attention_mask"],
            "rejected_input_ids": rejected_encoded["input_ids"],
            "rejected_attention_mask": rejected_encoded["attention_mask"],
            "prompt_length": prompt_length,
        }
    
    @classmethod
    def from_json(
        cls,
        path: Union[str, Path],
        tokenizer: PreTrainedTokenizer,
        max_length: int = 512,
        max_prompt_length: int = 128,
    ) -> "PreferenceDataset":
        """Load dataset from JSON file.
        
        Expected format:
        [
            {
                "prompt": "What is the capital of France?",
                "chosen": " The capital of France is Paris.",
                "rejected": " I don't know."
            },
            ...
        ]
        
        Args:
            path: Path to JSON file
            tokenizer: Tokenizer instance
            max_length: Maximum sequence length
            max_prompt_length: Maximum prompt length
            
        Returns:
            PreferenceDataset instance
        """
        path = Path(path)
        
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        
        logger.info(f"Loading dataset from {path}")
        
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        examples = []
        for item in data:
            examples.append(PreferenceExample(
                prompt=item["prompt"],
                chosen=item["chosen"],
                rejected=item["rejected"],
                metadata=item.get("metadata"),
            ))
        
        return cls(examples, tokenizer, max_length, max_prompt_length)
    
    @classmethod
    def from_jsonl(
        cls,
        path: Union[str, Path],
        tokenizer: PreTrainedTokenizer,
        max_length: int = 512,
        max_prompt_length: int = 128,
    ) -> "PreferenceDataset":
        """Load dataset from JSONL file.
        
        Each line is a JSON object with prompt, chosen, and rejected fields.
        
        Args:
            path: Path to JSONL file
            tokenizer: Tokenizer instance
            max_length: Maximum sequence length
            max_prompt_length: Maximum prompt length
            
        Returns:
            PreferenceDataset instance
        """
        path = Path(path)
        
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        
        logger.info(f"Loading dataset from {path}")
        
        examples = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                examples.append(PreferenceExample(
                    prompt=item["prompt"],
                    chosen=item["chosen"],
                    rejected=item["rejected"],
                    metadata=item.get("metadata"),
                ))
        
        return cls(examples, tokenizer, max_length, max_prompt_length)
    
    @classmethod
    def from_huggingface(
        cls,
        dataset_name: str,
        tokenizer: PreTrainedTokenizer,
        split: str = "train",
        prompt_key: str = "prompt",
        chosen_key: str = "chosen",
        rejected_key: str = "rejected",
        max_length: int = 512,
        max_prompt_length: int = 128,
    ) -> "PreferenceDataset":
        """Load dataset from HuggingFace datasets.
        
        Args:
            dataset_name: HuggingFace dataset name
            tokenizer: Tokenizer instance
            split: Dataset split to load
            prompt_key: Key for prompt field
            chosen_key: Key for chosen field
            rejected_key: Key for rejected field
            max_length: Maximum sequence length
            max_prompt_length: Maximum prompt length
            
        Returns:
            PreferenceDataset instance
        """
        try:
            from datasets import load_dataset
        except ImportError:
            raise ImportError("datasets library required. Install with: pip install datasets")
        
        logger.info(f"Loading dataset {dataset_name} ({split} split)")
        
        dataset = load_dataset(dataset_name, split=split)
        
        examples = []
        for item in dataset:
            examples.append(PreferenceExample(
                prompt=item[prompt_key],
                chosen=item[chosen_key],
                rejected=item[rejected_key],
                metadata={k: v for k, v in item.items() 
                         if k not in [prompt_key, chosen_key, rejected_key]},
            ))
        
        return cls(examples, tokenizer, max_length, max_prompt_length)
    
    def split(
        self,
        train_ratio: float = 0.9,
        seed: int = 42,
    ) -> Tuple["PreferenceDataset", "PreferenceDataset"]:
        """Split dataset into train and validation sets.
        
        Args:
            train_ratio: Ratio of data for training
            seed: Random seed for reproducibility
            
        Returns:
            Tuple of (train_dataset, val_dataset)
        """
        random.seed(seed)
        
        indices = list(range(len(self.examples)))
        random.shuffle(indices)
        
        split_idx = int(len(indices) * train_ratio)
        train_indices = indices[:split_idx]
        val_indices = indices[split_idx:]
        
        train_examples = [self.examples[i] for i in train_indices]
        val_examples = [self.examples[i] for i in val_indices]
        
        train_dataset = PreferenceDataset(
            train_examples, self.tokenizer, self.max_length, self.max_prompt_length
        )
        val_dataset = PreferenceDataset(
            val_examples, self.tokenizer, self.max_length, self.max_prompt_length
        )
        
        logger.info(f"Split dataset: {len(train_dataset)} train, {len(val_dataset)} val")
        
        return train_dataset, val_dataset


def collate_preference_batch(
    batch: List[Dict[str, Any]],
    pad_token_id: int = 0,
) -> Dict[str, torch.Tensor]:
    """Collate function for batching preference examples.
    
    Args:
        batch: List of encoded examples
        pad_token_id: Token ID for padding
        
    Returns:
        Batched tensors with padding
    """
    # Find max lengths
    max_chosen_len = max(len(ex["chosen_input_ids"]) for ex in batch)
    max_rejected_len = max(len(ex["rejected_input_ids"]) for ex in batch)
    max_len = max(max_chosen_len, max_rejected_len)
    
    batch_chosen_ids = []
    batch_chosen_mask = []
    batch_rejected_ids = []
    batch_rejected_mask = []
    prompt_lengths = []
    
    for example in batch:
        # Pad chosen
        chosen_ids = example["chosen_input_ids"]
        chosen_mask = example["chosen_attention_mask"]
        padding_len = max_len - len(chosen_ids)
        chosen_ids = chosen_ids + [pad_token_id] * padding_len
        chosen_mask = chosen_mask + [0] * padding_len
        batch_chosen_ids.append(chosen_ids)
        batch_chosen_mask.append(chosen_mask)
        
        # Pad rejected
        rejected_ids = example["rejected_input_ids"]
        rejected_mask = example["rejected_attention_mask"]
        padding_len = max_len - len(rejected_ids)
        rejected_ids = rejected_ids + [pad_token_id] * padding_len
        rejected_mask = rejected_mask + [0] * padding_len
        batch_rejected_ids.append(rejected_ids)
        batch_rejected_mask.append(rejected_mask)
        
        prompt_lengths.append(example["prompt_length"])
    
    return {
        "chosen_input_ids": torch.tensor(batch_chosen_ids, dtype=torch.long),
        "chosen_attention_mask": torch.tensor(batch_chosen_mask, dtype=torch.long),
        "rejected_input_ids": torch.tensor(batch_rejected_ids, dtype=torch.long),
        "rejected_attention_mask": torch.tensor(batch_rejected_mask, dtype=torch.long),
        "prompt_lengths": torch.tensor(prompt_lengths, dtype=torch.long),
    }


def create_dataloader(
    dataset: PreferenceDataset,
    batch_size: int = 4,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """Create a DataLoader for preference dataset.
    
    Args:
        dataset: PreferenceDataset instance
        batch_size: Batch size
        shuffle: Whether to shuffle data
        num_workers: Number of worker processes
        
    Returns:
        Configured DataLoader
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=lambda batch: collate_preference_batch(
            batch, dataset.tokenizer.pad_token_id
        ),
        num_workers=num_workers,
    )


def generate_example_preferences() -> List[Dict[str, str]]:
    """Generate example preference data for testing.
    
    Returns:
        List of preference dictionaries
    """
    return [
        {
            "prompt": "Human: What are some healthy breakfast options?\nAssistant:",
            "chosen": " Here are some nutritious breakfast options: oatmeal with berries, Greek yogurt with nuts, whole grain toast with avocado, or eggs with vegetables. These provide a good balance of protein, fiber, and healthy fats to start your day.",
            "rejected": " I don't really know. Maybe eat something?"
        },
        {
            "prompt": "Human: Explain photosynthesis in simple terms.\nAssistant:",
            "chosen": " Photosynthesis is how plants make their food using sunlight. They absorb sunlight through their leaves, take in carbon dioxide from the air, and water from the soil. Through a chemical process, they convert these into glucose (sugar) for energy and release oxygen as a byproduct.",
            "rejected": " Plants do stuff with sun and make food. It's complicated science."
        },
        {
            "prompt": "Human: How do I improve my public speaking skills?\nAssistant:",
            "chosen": " To improve public speaking: 1) Practice regularly, even in front of a mirror 2) Know your material thoroughly 3) Start with smaller audiences 4) Record yourself to identify areas for improvement 5) Focus on breathing and pacing 6) Engage with your audience through eye contact",
            "rejected": " Just speak more I guess. You'll get better eventually maybe."
        },
        {
            "prompt": "Human: What's the best way to learn a new language?\nAssistant:",
            "chosen": " The most effective language learning combines: daily practice (even 15-20 minutes), immersive content like movies and music, conversation with native speakers, spaced repetition for vocabulary, and not fearing mistakes. Consistency matters more than intensity.",
            "rejected": " Use an app or something. Duolingo exists."
        },
        {
            "prompt": "Human: Can you help me understand quantum computing?\nAssistant:",
            "chosen": " Quantum computing uses quantum bits (qubits) that can exist in multiple states simultaneously, unlike classical bits that are either 0 or 1. This property, called superposition, along with entanglement, allows quantum computers to solve certain problems much faster than classical computers.",
            "rejected": " It's like regular computing but quantum. Very hard to understand."
        },
    ]


def save_example_data(output_path: Union[str, Path]) -> None:
    """Save example preference data to a JSON file.
    
    Args:
        output_path: Path to save the example data
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    examples = generate_example_preferences()
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(examples, f, indent=2)
    
    logger.info(f"Saved {len(examples)} example preferences to {output_path}")
