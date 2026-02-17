"""
SFT (Supervised Fine-Tuning) Trainer

Stage 1 of RLHF: Fine-tune the base model on high-quality instruction-response pairs.
This creates the SFT policy π_SFT which serves as the foundation for the reward model
and the starting point for PPO training.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
    get_linear_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, TaskType
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@dataclass
class SFTConfig:
    """Configuration for SFT training.
    
    Attributes:
        model_name: Base model name
        output_dir: Output directory
        num_epochs: Training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        max_length: Max sequence length
        lora_r: LoRA rank
        lora_alpha: LoRA alpha
        warmup_steps: Warmup steps
        gradient_accumulation_steps: Gradient accumulation
        max_grad_norm: Max gradient norm for clipping
    """
    model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    output_dir: str = "./sft_output"
    num_epochs: int = 3
    batch_size: int = 4
    learning_rate: float = 2e-5
    max_length: int = 512
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    warmup_steps: int = 100
    gradient_accumulation_steps: int = 4
    max_grad_norm: float = 1.0
    save_steps: int = 500
    logging_steps: int = 10


class SFTDataset(Dataset):
    """Dataset for supervised fine-tuning.
    
    Expects data in format:
    [
        {"prompt": "...", "completion": "..."},
        ...
    ]
    """
    
    def __init__(
        self,
        data: List[Dict[str, str]],
        tokenizer: PreTrainedTokenizer,
        max_length: int = 512,
    ):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.data[idx]
        
        # Format as prompt-completion
        text = f"{item['prompt']}{item['completion']}"
        
        # Tokenize
        encoded = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding=False,
            return_tensors=None,
        )
        
        # Also tokenize just the prompt to compute loss only on completion
        prompt_encoded = self.tokenizer(
            item['prompt'],
            max_length=self.max_length,
            truncation=True,
            padding=False,
            return_tensors=None,
        )
        prompt_len = len(prompt_encoded['input_ids'])
        
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "prompt_length": prompt_len,
        }


def collate_sft_batch(
    batch: List[Dict[str, Any]],
    pad_token_id: int,
) -> Dict[str, torch.Tensor]:
    """Collate batch for SFT."""
    max_len = max(len(ex["input_ids"]) for ex in batch)
    
    input_ids = []
    attention_masks = []
    prompt_lengths = []
    
    for ex in batch:
        ids = ex["input_ids"] + [pad_token_id] * (max_len - len(ex["input_ids"]))
        mask = ex["attention_mask"] + [0] * (max_len - len(ex["attention_mask"]))
        input_ids.append(ids)
        attention_masks.append(mask)
        prompt_lengths.append(ex["prompt_length"])
    
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
        "prompt_lengths": torch.tensor(prompt_lengths, dtype=torch.long),
    }


class SFTTrainer:
    """Supervised Fine-Tuning Trainer.
    
    Example:
        ```python
        config = SFTConfig(model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
        trainer = SFTTrainer(config)
        trainer.train(dataset)
        ```
    """
    
    def __init__(self, config: SFTConfig):
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load model
        logger.info(f"Loading model: {config.model_name}")
        self.model = AutoModelForCausalLM.from_pretrained(
            config.model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None,
        )
        
        # Apply LoRA
        lora_config = LoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
            lora_dropout=config.lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()
        
        if self.device == "cpu":
            self.model = self.model.to(self.device)
    
    def compute_loss(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Compute language modeling loss.
        
        Only computes loss on the completion portion (not the prompt).
        """
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        prompt_lengths = batch["prompt_lengths"]
        
        # Forward pass
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=input_ids,
        )
        
        # Compute loss only on completion tokens
        # Create labels mask: -100 for prompt tokens, keep for completion
        labels = input_ids.clone()
        for i, prompt_len in enumerate(prompt_lengths):
            labels[i, :prompt_len] = -100
        
        # Recompute loss with masked labels
        logits = outputs.logits
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )
        
        return loss
    
    def train(self, dataset: SFTDataset) -> None:
        """Run SFT training."""
        # Create dataloader
        dataloader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            collate_fn=lambda batch: collate_sft_batch(
                batch, self.tokenizer.pad_token_id
            ),
        )
        
        # Setup optimizer
        optimizer = AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
        )
        
        total_steps = (
            len(dataloader) * self.config.num_epochs 
            // self.config.gradient_accumulation_steps
        )
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=self.config.warmup_steps,
            num_training_steps=total_steps,
        )
        
        # Training loop
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        global_step = 0
        
        for epoch in range(self.config.num_epochs):
            logger.info(f"\n=== Epoch {epoch + 1}/{self.config.num_epochs} ===")
            
            self.model.train()
            epoch_loss = 0.0
            optimizer.zero_grad()
            
            progress_bar = tqdm(dataloader, desc=f"Training Epoch {epoch + 1}")
            
            for step, batch in enumerate(progress_bar):
                loss = self.compute_loss(batch)
                loss = loss / self.config.gradient_accumulation_steps
                loss.backward()
                
                epoch_loss += loss.item() * self.config.gradient_accumulation_steps
                
                if (step + 1) % self.config.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.max_grad_norm,
                    )
                    
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    
                    global_step += 1
                    
                    progress_bar.set_postfix({
                        "loss": f"{loss.item() * self.config.gradient_accumulation_steps:.4f}",
                        "lr": f"{scheduler.get_last_lr()[0]:.2e}",
                    })
                    
                    # Save checkpoint
                    if global_step % self.config.save_steps == 0:
                        checkpoint_dir = output_dir / f"checkpoint-{global_step}"
                        self.save_model(str(checkpoint_dir))
            
            avg_loss = epoch_loss / len(dataloader)
            logger.info(f"Average epoch loss: {avg_loss:.4f}")
        
        # Save final model
        final_dir = output_dir / "final"
        self.save_model(str(final_dir))
        logger.info(f"Training complete! Model saved to {final_dir}")
    
    def save_model(self, output_dir: str) -> None:
        """Save model."""
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)


def load_sft_data(path: str) -> List[Dict[str, str]]:
    """Load SFT training data.
    
    Expected format:
    [
        {"prompt": "Human: ...\nAssistant:", "completion": " ..."},
        ...
    ]
    """
    with open(path, "r") as f:
        data = json.load(f)
    
    # Handle different formats
    if isinstance(data, list):
        return data
    elif isinstance(data, dict) and "data" in data:
        return data["data"]
    else:
        raise ValueError("Invalid data format")


def parse_args():
    """Parse arguments."""
    parser = argparse.ArgumentParser(description="SFT Training")
    
    parser.add_argument("--model_name", type=str, default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./sft_output")
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--lora_r", type=int, default=16)
    
    return parser.parse_args()


def main():
    """Main entry."""
    args = parse_args()
    
    # Load data
    data = load_sft_data(args.dataset_path)
    logger.info(f"Loaded {len(data)} training examples")
    
    # Create config
    config = SFTConfig(
        model_name=args.model_name,
        output_dir=args.output_dir,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        lora_r=args.lora_r,
    )
    
    # Create trainer
    trainer = SFTTrainer(config)
    
    # Create dataset
    dataset = SFTDataset(data, trainer.tokenizer, config.max_length)
    
    # Train
    trainer.train(dataset)


if __name__ == "__main__":
    main()
