"""
DPO (Direct Preference Optimization) Trainer Module

This module implements the DPO training algorithm with LoRA for efficient fine-tuning.
Based on the paper: "Direct Preference Optimization: Your Language Model is Secretly a Reward Model"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union, Any
from dataclasses import dataclass
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
)
from peft import PeftModel, LoraConfig, get_peft_model, TaskType
import logging
from contextlib import contextmanager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class DPOConfig:
    """Configuration for DPO training.
    
    Attributes:
        beta: Temperature parameter for DPO loss (default: 0.1)
        label_smoothing: Label smoothing parameter (default: 0.0)
        loss_type: Type of DPO loss to use (default: "sigmoid")
        reference_free: Whether to use reference-free DPO (default: False)
        lora_r: LoRA rank (default: 8)
        lora_alpha: LoRA alpha (default: 32)
        lora_dropout: LoRA dropout (default: 0.1)
        target_modules: Modules to apply LoRA to
        learning_rate: Learning rate (default: 5e-5)
        num_epochs: Number of training epochs (default: 3)
        batch_size: Batch size (default: 4)
        gradient_accumulation_steps: Gradient accumulation steps (default: 4)
        max_length: Maximum sequence length (default: 512)
        max_prompt_length: Maximum prompt length (default: 128)
    """
    beta: float = 0.1
    label_smoothing: float = 0.0
    loss_type: str = "sigmoid"
    reference_free: bool = False
    
    # LoRA config
    lora_r: int = 8
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    target_modules: Optional[List[str]] = None
    
    # Training config
    learning_rate: float = 5e-5
    num_epochs: int = 3
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    max_length: int = 512
    max_prompt_length: int = 128
    
    def __post_init__(self):
        """Set default target modules if not specified."""
        if self.target_modules is None:
            self.target_modules = ["q_proj", "v_proj", "k_proj", "o_proj"]


class DPOTrainer:
    """DPO Trainer for fine-tuning language models on preference data.
    
    This trainer implements the DPO algorithm which directly optimizes the policy
    model to satisfy preferences without explicitly learning a reward model.
    
    Example:
        ```python
        config = DPOConfig(beta=0.1, lora_r=8)
        trainer = DPOTrainer(
            model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            config=config
        )
        trainer.train(preference_dataset)
        ```
    """
    
    def __init__(
        self,
        model_name: str,
        config: DPOConfig,
        device: Optional[str] = None,
        load_in_8bit: bool = True,
    ):
        """Initialize the DPO Trainer.
        
        Args:
            model_name: HuggingFace model identifier
            config: DPO configuration
            device: Device to use (auto-detected if None)
            load_in_8bit: Whether to load model in 8-bit for memory efficiency
        """
        self.config = config
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.load_in_8bit = load_in_8bit
        
        logger.info(f"Initializing DPO Trainer with model: {model_name}")
        logger.info(f"Device: {self.device}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load models
        self.policy_model: PreTrainedModel
        self.reference_model: PreTrainedModel
        self._load_models(model_name)
        
        # Initialize optimizer
        self.optimizer: Optional[torch.optim.Optimizer] = None
        
    def _load_models(self, model_name: str) -> None:
        """Load policy and reference models with LoRA configuration."""
        logger.info("Loading policy model...")
        
        # Load base model
        load_kwargs = {
            "torch_dtype": torch.float16 if self.device == "cuda" else torch.float32,
        }
        if self.load_in_8bit and self.device == "cuda":
            load_kwargs["load_in_8bit"] = True
            load_kwargs["device_map"] = "auto"
        
        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            **load_kwargs
        )
        
        # Apply LoRA to policy model
        lora_config = LoraConfig(
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            target_modules=self.config.target_modules,
            lora_dropout=self.config.lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        
        self.policy_model = get_peft_model(base_model, lora_config)
        logger.info("LoRA applied to policy model")
        self.policy_model.print_trainable_parameters()
        
        # Load reference model (frozen, no LoRA)
        logger.info("Loading reference model...")
        ref_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            **load_kwargs
        )
        self.reference_model = ref_model
        self.reference_model.eval()
        
        # Freeze reference model
        for param in self.reference_model.parameters():
            param.requires_grad = False
        
        logger.info("Reference model loaded and frozen")
    
    def _get_batch_logprobs(
        self,
        model: PreTrainedModel,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        prompt_length: int,
    ) -> torch.Tensor:
        """Compute log probabilities for a batch of sequences.
        
        Args:
            model: The model to compute logprobs from
            input_ids: Input token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
            prompt_length: Length of the prompt portion
            
        Returns:
            Log probabilities for the completion portion [batch_size]
        """
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        
        logits = outputs.logits  # [batch_size, seq_len, vocab_size]
        
        # Shift logits and labels for next-token prediction
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        shift_attention_mask = attention_mask[:, 1:].contiguous()
        
        # Compute log probabilities
        log_probs = F.log_softmax(shift_logits, dim=-1)
        
        # Gather log probs for actual tokens
        token_log_probs = torch.gather(
            log_probs,
            dim=-1,
            index=shift_labels.unsqueeze(-1)
        ).squeeze(-1)
        
        # Mask prompt portion (only consider completion)
        completion_mask = torch.zeros_like(shift_attention_mask)
        completion_mask[:, prompt_length-1:] = shift_attention_mask[:, prompt_length-1:]
        
        # Sum log probs over completion
        masked_log_probs = token_log_probs * completion_mask
        sequence_log_probs = masked_log_probs.sum(dim=-1)
        
        return sequence_log_probs
    
    def compute_dpo_loss(
        self,
        policy_chosen_logps: torch.Tensor,
        policy_rejected_logps: torch.Tensor,
        reference_chosen_logps: torch.Tensor,
        reference_rejected_logps: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute the DPO loss.
        
        Args:
            policy_chosen_logps: Log probs from policy on chosen completions
            policy_rejected_logps: Log probs from policy on rejected completions
            reference_chosen_logps: Log probs from reference on chosen completions
            reference_rejected_logps: Log probs from reference on rejected completions
            
        Returns:
            Tuple of (loss, metrics dict)
        """
        # Compute log ratios
        policy_logratios = policy_chosen_logps - policy_rejected_logps
        reference_logratios = reference_chosen_logps - reference_rejected_logps
        
        if self.config.reference_free:
            reference_logratios = 0
        
        # DPO loss
        logits = self.config.beta * (policy_logratios - reference_logratios)
        
        if self.config.loss_type == "sigmoid":
            losses = -F.logsigmoid(logits)
        elif self.config.loss_type == "hinge":
            losses = torch.relu(1 - logits)
        else:
            raise ValueError(f"Unknown loss type: {self.config.loss_type}")
        
        loss = losses.mean()
        
        # Compute metrics
        chosen_rewards = self.config.beta * (
            policy_chosen_logps - reference_chosen_logps
        )
        rejected_rewards = self.config.beta * (
            policy_rejected_logps - reference_rejected_logps
        )
        
        metrics = {
            "loss": loss.item(),
            "rewards/chosen": chosen_rewards.mean().item(),
            "rewards/rejected": rejected_rewards.mean().item(),
            "rewards/margin": (chosen_rewards - rejected_rewards).mean().item(),
            "logps/policy_chosen": policy_chosen_logps.mean().item(),
            "logps/policy_rejected": policy_rejected_logps.mean().item(),
            "logps/reference_chosen": reference_chosen_logps.mean().item(),
            "logps/reference_rejected": reference_rejected_logps.mean().item(),
        }
        
        return loss, metrics
    
    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Dict[str, float]:
        """Execute a single training step.
        
        Args:
            batch: Dictionary containing:
                - chosen_input_ids: Token IDs for chosen completions
                - chosen_attention_mask: Attention mask for chosen
                - rejected_input_ids: Token IDs for rejected completions
                - rejected_attention_mask: Attention mask for rejected
                - prompt_lengths: Length of prompts in each example
                
        Returns:
            Dictionary of training metrics
        """
        self.policy_model.train()
        
        # Move batch to device
        chosen_input_ids = batch["chosen_input_ids"].to(self.device)
        chosen_attention_mask = batch["chosen_attention_mask"].to(self.device)
        rejected_input_ids = batch["rejected_input_ids"].to(self.device)
        rejected_attention_mask = batch["rejected_attention_mask"].to(self.device)
        prompt_lengths = batch["prompt_lengths"].to(self.device)
        
        # Compute policy log probabilities
        policy_chosen_logps = self._get_batch_logprobs(
            self.policy_model,
            chosen_input_ids,
            chosen_attention_mask,
            prompt_lengths[0].item(),
        )
        policy_rejected_logps = self._get_batch_logprobs(
            self.policy_model,
            rejected_input_ids,
            rejected_attention_mask,
            prompt_lengths[0].item(),
        )
        
        # Compute reference log probabilities (no grad)
        with torch.no_grad():
            reference_chosen_logps = self._get_batch_logprobs(
                self.reference_model,
                chosen_input_ids,
                chosen_attention_mask,
                prompt_lengths[0].item(),
            )
            reference_rejected_logps = self._get_batch_logprobs(
                self.reference_model,
                rejected_input_ids,
                rejected_attention_mask,
                prompt_lengths[0].item(),
            )
        
        # Compute loss
        loss, metrics = self.compute_dpo_loss(
            policy_chosen_logps,
            policy_rejected_logps,
            reference_chosen_logps,
            reference_rejected_logps,
        )
        
        # Backward pass
        loss.backward()
        
        return metrics
    
    def save_model(self, output_dir: str) -> None:
        """Save the trained policy model.
        
        Args:
            output_dir: Directory to save the model
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        logger.info(f"Saving model to {output_dir}")
        self.policy_model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        
        # Save config
        import json
        config_dict = {
            "beta": self.config.beta,
            "lora_r": self.config.lora_r,
            "lora_alpha": self.config.lora_alpha,
            "model_name": self.policy_model.config._name_or_path,
        }
        with open(f"{output_dir}/dpo_config.json", "w") as f:
            json.dump(config_dict, f, indent=2)
        
        logger.info("Model saved successfully")
    
    def load_model(self, model_path: str) -> None:
        """Load a saved DPO model.
        
        Args:
            model_path: Path to the saved model
        """
        logger.info(f"Loading model from {model_path}")
        
        # Load LoRA adapter
        self.policy_model = PeftModel.from_pretrained(
            self.policy_model,
            model_path,
        )
        logger.info("Model loaded successfully")


def create_dpo_trainer(
    model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    beta: float = 0.1,
    lora_r: int = 8,
    **kwargs
) -> DPOTrainer:
    """Factory function to create a DPO trainer with default config.
    
    Args:
        model_name: Model identifier
        beta: DPO temperature parameter
        lora_r: LoRA rank
        **kwargs: Additional config parameters
        
    Returns:
        Configured DPOTrainer instance
    """
    config = DPOConfig(beta=beta, lora_r=lora_r, **kwargs)
    return DPOTrainer(model_name, config)
