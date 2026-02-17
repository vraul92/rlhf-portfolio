"""
Constitutional AI Trainer

Combines self-critique/revision with DPO training for Constitutional AI.
Implements the full CAI training loop:
1. Generate initial responses
2. Critique and revise based on constitution
3. Train with DPO on (revised=chosen, initial=rejected) pairs
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Optional, Dict, Any

import torch
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm

# Import from DPO project
import sys
sys.path.append(str(Path(__file__).parent.parent / "dpo_project"))
from dpo_trainer import DPOTrainer, DPOConfig
from dpo_data import PreferenceDataset, create_dataloader

from constitution import Constitution
from critique_reviser import CritiqueReviser
from data_generator import generate_cai_data, load_prompts

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CAITrainer:
    """Constitutional AI Trainer.
    
    Combines data generation through self-critique with DPO training.
    
    Example:
        ```python
        trainer = CAITrainer(
            model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            constitution=Constitution.default(),
        )
        trainer.train(prompts, num_epochs=3)
        ```
    """
    
    def __init__(
        self,
        model_name: str,
        constitution: Optional[Constitution] = None,
        dpo_config: Optional[DPOConfig] = None,
        output_dir: str = "./cai_output",
        load_in_8bit: bool = True,
    ):
        """Initialize the CAI Trainer.
        
        Args:
            model_name: HuggingFace model name
            constitution: Constitutional principles
            dpo_config: DPO training configuration
            output_dir: Output directory for checkpoints
            load_in_8bit: Whether to load in 8-bit
        """
        self.model_name = model_name
        self.constitution = constitution or Constitution.default()
        self.dpo_config = dpo_config or DPOConfig()
        self.output_dir = Path(output_dir)
        self.load_in_8bit = load_in_8bit
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize reviser for data generation
        logger.info("Initializing CritiqueReviser...")
        self.reviser = CritiqueReviser.from_pretrained(
            model_name=model_name,
            constitution=self.constitution,
            load_in_8bit=load_in_8bit,
        )
        
        # Initialize DPO trainer
        logger.info("Initializing DPO Trainer...")
        self.dpo_trainer = DPOTrainer(
            model_name=model_name,
            config=self.dpo_config,
            load_in_8bit=load_in_8bit,
        )
    
    def generate_training_data(
        self,
        prompts: list,
        save_path: Optional[str] = None,
    ) -> PreferenceDataset:
        """Generate CAI training data through self-critique.
        
        Args:
            prompts: List of prompts
            save_path: Optional path to save generated data
            
        Returns:
            PreferenceDataset for DPO training
        """
        logger.info(f"Generating CAI training data for {len(prompts)} prompts...")
        
        from data_generator import DataGenerationConfig
        
        config = DataGenerationConfig(
            model_name=self.model_name,
            num_samples=len(prompts),
            load_in_8bit=self.load_in_8bit,
        )
        
        results = generate_cai_data(prompts, self.reviser, config)
        
        # Convert to preference pairs
        preference_data = [r.to_preference_pair() for r in results]
        
        # Save if requested
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, "w") as f:
                json.dump(preference_data, f, indent=2)
            logger.info(f"Saved training data to {save_path}")
        
        # Create dataset
        # Write temporary file for dataset loading
        temp_path = self.output_dir / "temp_cai_data.json"
        with open(temp_path, "w") as f:
            json.dump(preference_data, f, indent=2)
        
        dataset = PreferenceDataset.from_json(
            temp_path,
            self.dpo_trainer.tokenizer,
            max_length=self.dpo_config.max_length,
            max_prompt_length=self.dpo_config.max_prompt_length,
        )
        
        return dataset
    
    def train(
        self,
        prompts: list,
        num_epochs: int = 3,
        eval_split: float = 0.1,
        save_data: bool = True,
    ) -> None:
        """Run full Constitutional AI training.
        
        Args:
            prompts: Training prompts
            num_epochs: Number of training epochs
            eval_split: Fraction of data for validation
            save_data: Whether to save generated data
        """
        # Step 1: Generate training data
        data_path = None
        if save_data:
            data_path = self.output_dir / "cai_training_data.json"
        
        dataset = self.generate_training_data(prompts, save_path=data_path)
        
        # Split into train/val
        train_dataset, val_dataset = dataset.split(
            train_ratio=1 - eval_split
        )
        
        # Step 2: DPO Training
        logger.info("Starting DPO training...")
        
        train_loader = create_dataloader(
            train_dataset,
            batch_size=self.dpo_config.batch_size,
            shuffle=True,
        )
        val_loader = create_dataloader(
            val_dataset,
            batch_size=self.dpo_config.batch_size,
            shuffle=False,
        ) if len(val_dataset) > 0 else None
        
        # Setup optimizer
        optimizer = AdamW(
            self.dpo_trainer.policy_model.parameters(),
            lr=self.dpo_config.learning_rate,
        )
        
        total_steps = len(train_loader) * num_epochs // self.dpo_config.gradient_accumulation_steps
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=100,
            num_training_steps=total_steps,
        )
        
        # Training loop
        global_step = 0
        best_loss = float("inf")
        
        for epoch in range(num_epochs):
            logger.info(f"\n=== Epoch {epoch + 1}/{num_epochs} ===")
            
            self.dpo_trainer.policy_model.train()
            epoch_loss = 0.0
            optimizer.zero_grad()
            
            progress_bar = tqdm(train_loader, desc=f"Training Epoch {epoch + 1}")
            
            for step, batch in enumerate(progress_bar):
                metrics = self.dpo_trainer.train_step(batch)
                loss = metrics["loss"]
                epoch_loss += loss
                
                if (step + 1) % self.dpo_config.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.dpo_trainer.policy_model.parameters(),
                        max_norm=1.0,
                    )
                    
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    
                    global_step += 1
                    
                    progress_bar.set_postfix({
                        "loss": f"{loss:.4f}",
                        "lr": f"{scheduler.get_last_lr()[0]:.2e}",
                    })
            
            avg_loss = epoch_loss / len(train_loader)
            logger.info(f"Average training loss: {avg_loss:.4f}")
            
            # Save checkpoint
            checkpoint_dir = self.output_dir / f"checkpoint-epoch-{epoch + 1}"
            self.dpo_trainer.save_model(str(checkpoint_dir))
            logger.info(f"Saved checkpoint to {checkpoint_dir}")
            
            if avg_loss < best_loss:
                best_loss = avg_loss
                best_dir = self.output_dir / "best_model"
                self.dpo_trainer.save_model(str(best_dir))
        
        # Save final model
        final_dir = self.output_dir / "final"
        self.dpo_trainer.save_model(str(final_dir))
        logger.info(f"Training complete! Final model saved to {final_dir}")
    
    def save_model(self, output_dir: str) -> None:
        """Save the trained model.
        
        Args:
            output_dir: Directory to save model
        """
        self.dpo_trainer.save_model(output_dir)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train Constitutional AI model")
    
    parser.add_argument(
        "--model_name",
        type=str,
        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        help="Base model name",
    )
    parser.add_argument(
        "--prompts_file",
        type=str,
        default=None,
        help="Path to prompts file",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./cai_output",
        help="Output directory",
    )
    parser.add_argument(
        "--num_prompts",
        type=int,
        default=100,
        help="Number of prompts to generate",
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=3,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Training batch size",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=5e-5,
        help="Learning rate",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.1,
        help="DPO beta parameter",
    )
    parser.add_argument(
        "--lora_r",
        type=int,
        default=8,
        help="LoRA rank",
    )
    parser.add_argument(
        "--load_in_8bit",
        action="store_true",
        help="Load in 8-bit mode",
    )
    
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()
    
    # Load prompts
    prompts = load_prompts(args.prompts_file)
    prompts = prompts[:args.num_prompts]
    
    logger.info(f"Training Constitutional AI with {len(prompts)} prompts")
    
    # Create DPO config
    dpo_config = DPOConfig(
        beta=args.beta,
        lora_r=args.lora_r,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )
    
    # Initialize trainer
    trainer = CAITrainer(
        model_name=args.model_name,
        constitution=Constitution.default(),
        dpo_config=dpo_config,
        output_dir=args.output_dir,
        load_in_8bit=args.load_in_8bit,
    )
    
    # Train
    trainer.train(prompts, num_epochs=args.num_epochs)


if __name__ == "__main__":
    main()
