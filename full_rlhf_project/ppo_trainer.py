"""
PPO (Proximal Policy Optimization) Trainer

Stage 3 of RLHF: Train the policy using PPO with the reward model.

Key components:
- Policy model (π_θ): Being trained
- Reference model (π_ref): Frozen SFT model for KL penalty
- Reward model: Provides rewards for generated responses
- Value model: Estimates state values for advantage calculation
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
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class PPOConfig:
    """Configuration for PPO training."""
    model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    sft_model_path: str = "./sft_output/final"
    reward_model_path: str = "./reward_model_output/final"
    output_dir: str = "./ppo_output"
    
    # PPO hyperparameters
    learning_rate: float = 1e-5
    num_epochs: int = 4
    batch_size: int = 4
    ppo_epochs: int = 4  # Inner loop epochs per batch
    
    # PPO-specific
    clip_epsilon: float = 0.2  # Clipping parameter
    value_clip: float = 0.2
    kl_penalty: float = 0.2  # KL penalty coefficient (β)
    gamma: float = 1.0  # Discount factor
    lam: float = 0.95  # GAE lambda
    
    # Generation
    max_prompt_length: int = 128
    max_response_length: int = 256
    temperature: float = 1.0
    
    # Training
    gradient_accumulation_steps: int = 4


class ValueHead(nn.Module):
    """Value head for state value estimation."""
    
    def __init__(self, hidden_size: int):
        super().__init__()
        self.dense = nn.Linear(hidden_size, 1)
        nn.init.normal_(self.dense.weight, std=0.01)
        nn.init.zeros_(self.dense.bias)
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            hidden_states: [batch, seq_len, hidden]
            
        Returns:
            Values: [batch, seq_len]
        """
        return self.dense(hidden_states).squeeze(-1)


class PPOTrainer:
    """PPO Trainer for RLHF."""
    
    def __init__(self, config: PPOConfig):
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(config.sft_model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load policy model (from SFT)
        logger.info(f"Loading policy model from {config.sft_model_path}")
        self.policy_model = AutoModelForCausalLM.from_pretrained(
            config.sft_model_path,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None,
        )
        
        # Load reference model (frozen)
        logger.info("Loading reference model...")
        self.reference_model = AutoModelForCausalLM.from_pretrained(
            config.sft_model_path,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None,
        )
        self.reference_model.eval()
        for param in self.reference_model.parameters():
            param.requires_grad = False
        
        # Value head (attached to policy)
        hidden_size = self.policy_model.config.hidden_size
        self.value_head = ValueHead(hidden_size)
        if self.device == "cpu":
            self.value_head = self.value_head.to(self.device)
        
        # Load reward model
        logger.info(f"Loading reward model from {config.reward_model_path}")
        self._load_reward_model()
        
        # Optimizer
        self.optimizer = AdamW(
            list(self.policy_model.parameters()) + list(self.value_head.parameters()),
            lr=config.learning_rate,
        )
    
    def _load_reward_model(self):
        """Load the reward model."""
        # Import here to avoid circular imports
        from reward_model import RewardModel
        
        # Load base
        reward_base = AutoModelForCausalLM.from_pretrained(
            self.config.reward_model_path,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None,
        )
        
        self.reward_model = RewardModel(reward_base, self.tokenizer)
        
        # Load reward head weights
        reward_head_path = Path(self.config.reward_model_path) / "reward_head.pt"
        if reward_head_path.exists():
            self.reward_model.reward_head.load_state_dict(
                torch.load(reward_head_path, map_location=self.device)
            )
        
        self.reward_model.eval()
        for param in self.reward_model.parameters():
            param.requires_grad = False
    
    def generate_responses(
        self,
        prompts: List[str],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate responses from prompts.
        
        Args:
            prompts: List of prompt strings
            
        Returns:
            Tuple of (input_ids, attention_mask, response_ids)
        """
        # Encode prompts
        encoded = self.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=self.config.max_prompt_length,
            return_tensors="pt",
        ).to(self.device)
        
        prompt_ids = encoded["input_ids"]
        prompt_mask = encoded["attention_mask"]
        
        # Generate
        with torch.no_grad():
            outputs = self.policy_model.generate(
                input_ids=prompt_ids,
                attention_mask=prompt_mask,
                max_new_tokens=self.config.max_response_length,
                do_sample=True,
                temperature=self.config.temperature,
                pad_token_id=self.tokenizer.pad_token_id,
                return_dict_in_generate=True,
                output_scores=True,
            )
        
        # Full sequence includes prompt + response
        full_ids = outputs.sequences
        
        return full_ids, prompt_mask, prompt_ids
    
    def compute_rewards(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute rewards using reward model."""
        with torch.no_grad():
            rewards = self.reward_model(input_ids, attention_mask)
        return rewards
    
    def compute_logprobs(
        self,
        model: nn.Module,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute log probabilities of tokens."""
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        
        logits = outputs.logits[:, :-1, :]  # [batch, seq-1, vocab]
        target_ids = input_ids[:, 1:]  # [batch, seq-1]
        
        log_probs = F.log_softmax(logits, dim=-1)
        token_log_probs = torch.gather(
            log_probs,
            dim=-1,
            index=target_ids.unsqueeze(-1)
        ).squeeze(-1)
        
        # Mask padding
        mask = attention_mask[:, 1:].float()
        token_log_probs = token_log_probs * mask
        
        # Sum over sequence
        sequence_log_probs = token_log_probs.sum(dim=-1)
        
        return sequence_log_probs
    
    def compute_advantages(
        self,
        rewards: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute advantages using GAE.
        
        For simplicity in text generation, we use reward as advantage
        and value target is just the reward.
        """
        # Get values from value head
        with torch.no_grad():
            outputs = self.policy_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )
            hidden_states = outputs.hidden_states[-1]
            values = self.value_head(hidden_states)  # [batch, seq]
            
            # Use mean value as baseline
            values = values.mean(dim=-1)  # [batch]
        
        # Simple advantage = reward - baseline
        advantages = rewards - values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        returns = rewards
        
        return advantages, returns
    
    def ppo_loss(
        self,
        old_log_probs: torch.Tensor,
        current_log_probs: torch.Tensor,
        advantages: torch.Tensor,
    ) -> torch.Tensor:
        """Compute PPO clipped surrogate loss."""
        ratio = torch.exp(current_log_probs - old_log_probs)
        
        surr1 = ratio * advantages
        surr2 = torch.clamp(
            ratio,
            1 - self.config.clip_epsilon,
            1 + self.config.clip_epsilon
        ) * advantages
        
        policy_loss = -torch.min(surr1, surr2).mean()
        
        return policy_loss
    
    def train_step(
        self,
        prompts: List[str],
    ) -> Dict[str, float]:
        """Execute one PPO training step."""
        # 1. Generate responses (rollout)
        full_ids, prompt_mask, prompt_ids = self.generate_responses(prompts)
        attention_mask = (full_ids != self.tokenizer.pad_token_id).long()
        
        batch_size = full_ids.shape[0]
        prompt_length = prompt_ids.shape[1]
        
        # 2. Compute rewards
        rewards = self.compute_rewards(full_ids, attention_mask)
        
        # 3. Compute old log probs (with reference model)
        with torch.no_grad():
            old_log_probs = self.compute_logprobs(
                self.policy_model, full_ids, attention_mask
            )
            ref_log_probs = self.compute_logprobs(
                self.reference_model, full_ids, attention_mask
            )
        
        # 4. Compute advantages
        advantages, returns = self.compute_advantages(
            rewards, full_ids, attention_mask
        )
        
        # 5. PPO update loop
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_kl_loss = 0.0
        
        for _ in range(self.config.ppo_epochs):
            # Current log probs
            current_log_probs = self.compute_logprobs(
                self.policy_model, full_ids, attention_mask
            )
            
            # Policy loss
            policy_loss = self.ppo_loss(
                old_log_probs, current_log_probs, advantages
            )
            
            # KL penalty
            kl_div = old_log_probs - ref_log_probs
            kl_loss = -kl_div.mean() * self.config.kl_penalty
            
            # Value loss
            outputs = self.policy_model(
                input_ids=full_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )
            hidden_states = outputs.hidden_states[-1]
            values = self.value_head(hidden_states).mean(dim=-1)
            value_loss = F.mse_loss(values, returns)
            
            # Total loss
            loss = policy_loss + value_loss + kl_loss
            
            # Backward
            loss.backward()
            
            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            total_kl_loss += kl_loss.item()
        
        return {
            "policy_loss": total_policy_loss / self.config.ppo_epochs,
            "value_loss": total_value_loss / self.config.ppo_epochs,
            "kl_loss": total_kl_loss / self.config.ppo_epochs,
            "mean_reward": rewards.mean().item(),
        }
    
    def train(self, prompts: List[str]) -> None:
        """Run PPO training."""
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        num_batches = len(prompts) // self.config.batch_size
        
        for epoch in range(self.config.num_epochs):
            logger.info(f"\n=== Epoch {epoch + 1}/{self.config.num_epochs} ===")
            
            # Shuffle prompts
            import random
            random.shuffle(prompts)
            
            epoch_metrics = {
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "kl_loss": 0.0,
                "mean_reward": 0.0,
            }
            
            for i in tqdm(range(num_batches), desc="Training"):
                batch_prompts = prompts[
                    i * self.config.batch_size:
                    (i + 1) * self.config.batch_size
                ]
                
                self.optimizer.zero_grad()
                
                metrics = self.train_step(batch_prompts)
                
                torch.nn.utils.clip_grad_norm_(
                    list(self.policy_model.parameters()) + list(self.value_head.parameters()),
                    1.0,
                )
                
                self.optimizer.step()
                
                for key in epoch_metrics:
                    epoch_metrics[key] += metrics[key]
            
            # Average metrics
            for key in epoch_metrics:
                epoch_metrics[key] /= num_batches
            
            logger.info(f"Epoch metrics: {epoch_metrics}")
            
            # Save checkpoint
            checkpoint_dir = output_dir / f"checkpoint-epoch-{epoch + 1}"
            self.save_model(str(checkpoint_dir))
        
        # Save final
        final_dir = output_dir / "final"
        self.save_model(str(final_dir))
        logger.info("PPO training complete!")
    
    def save_model(self, output_dir: str) -> None:
        """Save the trained policy."""
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        self.policy_model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        
        # Save value head
        torch.save(self.value_head.state_dict(), f"{output_dir}/value_head.pt")


def parse_args():
    """Parse arguments."""
    parser = argparse.ArgumentParser(description="PPO Training for RLHF")
    
    parser.add_argument("--sft_model_path", type=str, required=True)
    parser.add_argument("--reward_model_path", type=str, required=True)
    parser.add_argument("--prompts", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./ppo_output")
    parser.add_argument("--num_epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--kl_penalty", type=float, default=0.2)
    
    return parser.parse_args()


def main():
    """Main entry."""
    args = parse_args()
    
    # Load prompts
    with open(args.prompts) as f:
        if args.prompts.endswith(".json"):
            data = json.load(f)
            if isinstance(data, list):
                prompts = [p if isinstance(p, str) else p.get("prompt", "") for p in data]
            else:
                prompts = data.get("prompts", [])
        else:
            prompts = [line.strip() for line in f if line.strip()]
    
    logger.info(f"Loaded {len(prompts)} prompts")
    
    # Create config
    config = PPOConfig(
        sft_model_path=args.sft_model_path,
        reward_model_path=args.reward_model_path,
        output_dir=args.output_dir,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        kl_penalty=args.kl_penalty,
    )
    
    # Create trainer
    trainer = PPOTrainer(config)
    
    # Train
    trainer.train(prompts)


if __name__ == "__main__":
    main()
