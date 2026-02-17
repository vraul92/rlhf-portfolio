"""
Reward Model Implementation

Stage 2 of RLHF: Train a model to predict human preferences.
The reward model assigns a scalar value to (prompt, response) pairs.

Architecture:
- Base: SFT model (frozen or fine-tuned)
- Head: Regression head mapping hidden states to scalar reward

Loss: Bradley-Terry pairwise comparison loss
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
    get_linear_schedule_with_warmup,
)
from peft import PeftModel, LoraConfig, get_peft_model, TaskType
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class RewardModelConfig:
    """Configuration for reward model training."""
    model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    sft_model_path: Optional[str] = None
    output_dir: str = "./reward_model_output"
    num_epochs: int = 2
    batch_size: int = 4
    learning_rate: float = 1e-5
    max_length: int = 512
    lora_r: int = 8
    lora_alpha: int = 16
    gradient_accumulation_steps: int = 4


class RewardModel(nn.Module):
    """Reward model that scores (prompt, response) pairs.
    
    Uses the transformer backbone from SFT model with a scalar output head.
    """
    
    def __init__(
        self,
        base_model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        use_lora: bool = True,
    ):
        super().__init__()
        self.transformer = base_model
        self.tokenizer = tokenizer
        
        # Get hidden size from config
        hidden_size = base_model.config.hidden_size
        
        # Reward head: maps hidden state to scalar
        self.reward_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size // 2, 1),
        )
        
        # Initialize reward head
        for module in self.reward_head:
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.01)
                nn.init.zeros_(module.bias)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass to compute reward.
        
        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
            
        Returns:
            Reward scores [batch_size]
        """
        # Get transformer outputs
        outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        
        # Get last hidden state
        hidden_states = outputs.hidden_states[-1]  # [batch, seq, hidden]
        
        # Get hidden state of last non-padding token for each sequence
        # Find the last token position for each sequence
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = input_ids.shape[0]
        
        # Gather last hidden states
        last_hidden = hidden_states[
            torch.arange(batch_size, device=hidden_states.device),
            sequence_lengths,
        ]
        
        # Compute reward
        reward = self.reward_head(last_hidden).squeeze(-1)
        
        return reward


class PreferenceDataset(Dataset):
    """Dataset for preference pairs (chosen vs rejected)."""
    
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
        
        # Encode chosen
        chosen_text = f"{item['prompt']}{item['chosen']}"
        chosen_encoded = self.tokenizer(
            chosen_text,
            max_length=self.max_length,
            truncation=True,
            padding=False,
            return_tensors=None,
        )
        
        # Encode rejected
        rejected_text = f"{item['prompt']}{item['rejected']}"
        rejected_encoded = self.tokenizer(
            rejected_text,
            max_length=self.max_length,
            truncation=True,
            padding=False,
            return_tensors=None,
        )
        
        return {
            "chosen_input_ids": chosen_encoded["input_ids"],
            "chosen_attention_mask": chosen_encoded["attention_mask"],
            "rejected_input_ids": rejected_encoded["input_ids"],
            "rejected_attention_mask": rejected_encoded["attention_mask"],
        }


def collate_preference_batch(
    batch: List[Dict],
    pad_token_id: int,
) -> Dict[str, torch.Tensor]:
    """Collate preference batch."""
    max_chosen_len = max(len(ex["chosen_input_ids"]) for ex in batch)
    max_rejected_len = max(len(ex["rejected_input_ids"]) for ex in batch)
    max_len = max(max_chosen_len, max_rejected_len)
    
    chosen_ids = []
    chosen_masks = []
    rejected_ids = []
    rejected_masks = []
    
    for ex in batch:
        c_pad = max_len - len(ex["chosen_input_ids"])
        r_pad = max_len - len(ex["rejected_input_ids"])
        
        chosen_ids.append(ex["chosen_input_ids"] + [pad_token_id] * c_pad)
        chosen_masks.append(ex["chosen_attention_mask"] + [0] * c_pad)
        rejected_ids.append(ex["rejected_input_ids"] + [pad_token_id] * r_pad)
        rejected_masks.append(ex["rejected_attention_mask"] + [0] * r_pad)
    
    return {
        "chosen_input_ids": torch.tensor(chosen_ids, dtype=torch.long),
        "chosen_attention_mask": torch.tensor(chosen_masks, dtype=torch.long),
        "rejected_input_ids": torch.tensor(rejected_ids, dtype=torch.long),
        "rejected_attention_mask": torch.tensor(rejected_masks, dtype=torch.long),
    }


def compute_preference_loss(
    chosen_rewards: torch.Tensor,
    rejected_rewards: torch.Tensor,
) -> torch.Tensor:
    """Compute Bradley-Terry preference loss.
    
    Loss = -log σ(r(chosen) - r(rejected))
    
    Args:
        chosen_rewards: Rewards for chosen completions
        rejected_rewards: Rewards for rejected completions
        
    Returns:
        Loss value
    """
    # Compute log-probability that chosen is preferred
    logits = chosen_rewards - rejected_rewards
    loss = -F.logsigmoid(logits).mean()
    
    return loss


class RewardModelTrainer:
    """Trainer for reward model."""
    
    def __init__(self, config: RewardModelConfig):
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load tokenizer
        model_path = config.sft_model_path or config.model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load base model
        logger.info(f"Loading base model from {model_path}")
        
        # Load as causal LM first
        from transformers import AutoModelForCausalLM
        base_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None,
        )
        
        # Apply LoRA
        lora_config = LoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        base_model = get_peft_model(base_model, lora_config)
        
        # Create reward model
        self.model = RewardModel(base_model, self.tokenizer)
        
        if self.device == "cpu":
            self.model = self.model.to(self.device)
        
        logger.info("Reward model initialized")
    
    def train(self, dataset: PreferenceDataset) -> None:
        """Train the reward model."""
        dataloader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            collate_fn=lambda b: collate_preference_batch(
                b, self.tokenizer.pad_token_id
            ),
        )
        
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
            num_warmup_steps=100,
            num_training_steps=total_steps,
        )
        
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        global_step = 0
        best_accuracy = 0.0
        
        for epoch in range(self.config.num_epochs):
            logger.info(f"\n=== Epoch {epoch + 1}/{self.config.num_epochs} ===")
            
            self.model.train()
            epoch_loss = 0.0
            correct = 0
            total = 0
            optimizer.zero_grad()
            
            progress_bar = tqdm(dataloader, desc="Training")
            
            for step, batch in enumerate(progress_bar):
                # Forward pass for chosen
                chosen_rewards = self.model(
                    batch["chosen_input_ids"].to(self.device),
                    batch["chosen_attention_mask"].to(self.device),
                )
                
                # Forward pass for rejected
                rejected_rewards = self.model(
                    batch["rejected_input_ids"].to(self.device),
                    batch["rejected_attention_mask"].to(self.device),
                )
                
                # Compute loss
                loss = compute_preference_loss(chosen_rewards, rejected_rewards)
                loss = loss / self.config.gradient_accumulation_steps
                loss.backward()
                
                epoch_loss += loss.item() * self.config.gradient_accumulation_steps
                
                # Accuracy: chosen_reward > rejected_reward
                correct += (chosen_rewards > rejected_rewards).sum().item()
                total += len(chosen_rewards)
                
                if (step + 1) % self.config.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1
                    
                    progress_bar.set_postfix({
                        "loss": f"{loss.item() * self.config.gradient_accumulation_steps:.4f}",
                        "acc": f"{100 * correct / total:.2f}%",
                    })
            
            avg_loss = epoch_loss / len(dataloader)
            accuracy = correct / total if total > 0 else 0.0
            logger.info(f"Epoch loss: {avg_loss:.4f}, Accuracy: {accuracy:.4f}")
            
            # Save best model
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_dir = output_dir / "best"
                self.save_model(str(best_dir))
        
        # Save final
        final_dir = output_dir / "final"
        self.save_model(str(final_dir))
        logger.info("Training complete!")
    
    def save_model(self, output_dir: str) -> None:
        """Save model."""
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Save base model with LoRA
        self.model.transformer.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        
        # Save reward head separately
        torch.save(self.model.reward_head.state_dict(), f"{output_dir}/reward_head.pt")
        
        # Save config
        config = {
            "base_model": self.config.model_name,
            "sft_model_path": self.config.sft_model_path,
        }
        with open(f"{output_dir}/reward_config.json", "w") as f:
            json.dump(config, f, indent=2)
    
    @torch.no_grad()
    def get_reward(self, text: str) -> float:
        """Get reward for a single text."""
        self.model.eval()
        
        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.config.max_length,
        ).to(self.device)
        
        reward = self.model(encoded["input_ids"], encoded["attention_mask"])
        return reward.item()


def parse_args():
    """Parse arguments."""
    parser = argparse.ArgumentParser(description="Reward Model Training")
    
    parser.add_argument("--sft_model_path", type=str, required=True)
    parser.add_argument("--preference_data", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./reward_model_output")
    parser.add_argument("--num_epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    
    return parser.parse_args()


def main():
    """Main entry."""
    args = parse_args()
    
    # Load data
    with open(args.preference_data) as f:
        data = json.load(f)
    logger.info(f"Loaded {len(data)} preference pairs")
    
    # Create config
    config = RewardModelConfig(
        sft_model_path=args.sft_model_path,
        output_dir=args.output_dir,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )
    
    # Create trainer
    trainer = RewardModelTrainer(config)
    
    # Create dataset
    dataset = PreferenceDataset(data, trainer.tokenizer, config.max_length)
    
    # Train
    trainer.train(dataset)


if __name__ == "__main__":
    main()
