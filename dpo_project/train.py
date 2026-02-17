"""
Main Training Script for DPO

This script provides a complete training pipeline for DPO with CLI arguments,
logging, checkpointing, and progress tracking.
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Optional

import torch
from tqdm import tqdm

from dpo_trainer import DPOTrainer, DPOConfig
from dpo_data import PreferenceDataset, create_dataloader, save_example_data

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ]
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train a language model using DPO (Direct Preference Optimization)"
    )
    
    # Model arguments
    parser.add_argument(
        "--model_name",
        type=str,
        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        help="HuggingFace model name or path",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./dpo_output",
        help="Directory to save model checkpoints",
    )
    
    # Data arguments
    parser.add_argument(
        "--dataset_path",
        type=str,
        default=None,
        help="Path to preference dataset (JSON or JSONL)",
    )
    parser.add_argument(
        "--use_example_data",
        action="store_true",
        help="Use example data for testing",
    )
    parser.add_argument(
        "--train_ratio",
        type=float,
        default=0.9,
        help="Ratio of data for training (rest for validation)",
    )
    
    # DPO hyperparameters
    parser.add_argument(
        "--beta",
        type=float,
        default=0.1,
        help="DPO temperature parameter",
    )
    parser.add_argument(
        "--loss_type",
        type=str,
        default="sigmoid",
        choices=["sigmoid", "hinge"],
        help="DPO loss type",
    )
    
    # LoRA arguments
    parser.add_argument(
        "--lora_r",
        type=int,
        default=8,
        help="LoRA rank",
    )
    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=32,
        help="LoRA alpha",
    )
    parser.add_argument(
        "--lora_dropout",
        type=float,
        default=0.1,
        help="LoRA dropout",
    )
    
    # Training arguments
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
        "--gradient_accumulation_steps",
        type=int,
        default=4,
        help="Gradient accumulation steps",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=5e-5,
        help="Learning rate",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=512,
        help="Maximum sequence length",
    )
    parser.add_argument(
        "--max_prompt_length",
        type=int,
        default=128,
        help="Maximum prompt length",
    )
    parser.add_argument(
        "--warmup_steps",
        type=int,
        default=100,
        help="Number of warmup steps for learning rate scheduler",
    )
    
    # Other arguments
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--save_steps",
        type=int,
        default=500,
        help="Save checkpoint every N steps",
    )
    parser.add_argument(
        "--eval_steps",
        type=int,
        default=500,
        help="Evaluate every N steps",
    )
    parser.add_argument(
        "--logging_steps",
        type=int,
        default=10,
        help="Log every N steps",
    )
    parser.add_argument(
        "--load_in_8bit",
        action="store_true",
        help="Load model in 8-bit mode for memory efficiency",
    )
    parser.add_argument(
        "--use_wandb",
        action="store_true",
        help="Use Weights & Biases for logging",
    )
    parser.add_argument(
        "--wandb_project",
        type=str,
        default="dpo-training",
        help="Wandb project name",
    )
    
    return parser.parse_args()


def set_seed(seed: int) -> None:
    """Set random seed for reproducibility."""
    import random
    import numpy as np
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_wandb(args: argparse.Namespace) -> Optional[Any]:
    """Setup Weights & Biases logging.
    
    Args:
        args: Command line arguments
        
    Returns:
        Wandb run object or None
    """
    if not args.use_wandb:
        return None
    
    try:
        import wandb
        wandb.init(
            project=args.wandb_project,
            config=vars(args),
        )
        logger.info(f"Initialized wandb project: {args.wandb_project}")
        return wandb
    except ImportError:
        logger.warning("wandb not installed. Install with: pip install wandb")
        return None


def train(args: argparse.Namespace) -> None:
    """Main training function.
    
    Args:
        args: Command line arguments
    """
    # Set seed
    set_seed(args.seed)
    
    # Setup output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save args
    with open(output_dir / "training_args.json", "w") as f:
        json.dump(vars(args), f, indent=2)
    
    # Setup wandb
    wandb = setup_wandb(args)
    
    # Create DPO config
    config = DPOConfig(
        beta=args.beta,
        loss_type=args.loss_type,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        learning_rate=args.learning_rate,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_length=args.max_length,
        max_prompt_length=args.max_prompt_length,
    )
    
    # Initialize trainer
    logger.info("Initializing DPO Trainer...")
    trainer = DPOTrainer(
        model_name=args.model_name,
        config=config,
        load_in_8bit=args.load_in_8bit,
    )
    
    # Load dataset
    if args.use_example_data or args.dataset_path is None:
        logger.info("Using example data...")
        example_path = output_dir / "example_data.json"
        save_example_data(example_path)
        args.dataset_path = str(example_path)
    
    logger.info(f"Loading dataset from {args.dataset_path}")
    if args.dataset_path.endswith(".jsonl"):
        full_dataset = PreferenceDataset.from_jsonl(
            args.dataset_path,
            trainer.tokenizer,
            max_length=args.max_length,
            max_prompt_length=args.max_prompt_length,
        )
    else:
        full_dataset = PreferenceDataset.from_json(
            args.dataset_path,
            trainer.tokenizer,
            max_length=args.max_length,
            max_prompt_length=args.max_prompt_length,
        )
    
    # Split dataset
    train_dataset, val_dataset = full_dataset.split(train_ratio=args.train_ratio)
    
    # Create dataloaders
    train_dataloader = create_dataloader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_dataloader = create_dataloader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
    )
    
    # Setup optimizer
    from torch.optim import AdamW
    from transformers import get_linear_schedule_with_warmup
    
    optimizer = AdamW(
        trainer.policy_model.parameters(),
        lr=args.learning_rate,
    )
    
    total_steps = len(train_dataloader) * args.num_epochs // args.gradient_accumulation_steps
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=total_steps,
    )
    
    # Training loop
    logger.info(f"Starting training for {args.num_epochs} epochs...")
    global_step = 0
    best_val_loss = float("inf")
    
    for epoch in range(args.num_epochs):
        logger.info(f"\n=== Epoch {epoch + 1}/{args.num_epochs} ===")
        
        # Training
        trainer.policy_model.train()
        epoch_loss = 0.0
        optimizer.zero_grad()
        
        progress_bar = tqdm(train_dataloader, desc=f"Training Epoch {epoch + 1}")
        
        for step, batch in enumerate(progress_bar):
            # Forward pass
            metrics = trainer.train_step(batch)
            loss = metrics["loss"]
            epoch_loss += loss
            
            # Gradient accumulation
            if (step + 1) % args.gradient_accumulation_steps == 0:
                # Clip gradients
                torch.nn.utils.clip_grad_norm_(
                    trainer.policy_model.parameters(),
                    max_norm=1.0
                )
                
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                
                global_step += 1
                
                # Logging
                if global_step % args.logging_steps == 0:
                    lr = scheduler.get_last_lr()[0]
                    progress_bar.set_postfix({
                        "loss": f"{loss:.4f}",
                        "lr": f"{lr:.2e}",
                    })
                    
                    if wandb:
                        wandb.log({
                            "train/loss": loss,
                            "train/lr": lr,
                            "train/rewards_chosen": metrics["rewards/chosen"],
                            "train/rewards_rejected": metrics["rewards/rejected"],
                            "train/reward_margin": metrics["rewards/margin"],
                            "step": global_step,
                        })
                
                # Save checkpoint
                if global_step % args.save_steps == 0:
                    checkpoint_dir = output_dir / f"checkpoint-{global_step}"
                    trainer.save_model(str(checkpoint_dir))
                    logger.info(f"Saved checkpoint to {checkpoint_dir}")
        
        avg_train_loss = epoch_loss / len(train_dataloader)
        logger.info(f"Average training loss: {avg_train_loss:.4f}")
        
        # Validation
        if len(val_dataset) > 0:
            logger.info("Running validation...")
            val_loss = evaluate(trainer, val_dataloader)
            logger.info(f"Validation loss: {val_loss:.4f}")
            
            if wandb:
                wandb.log({
                    "val/loss": val_loss,
                    "epoch": epoch + 1,
                })
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_dir = output_dir / "best_model"
                trainer.save_model(str(best_model_dir))
                logger.info(f"New best model saved! Val loss: {val_loss:.4f}")
    
    # Save final model
    final_dir = output_dir / "final"
    trainer.save_model(str(final_dir))
    logger.info(f"Training complete! Final model saved to {final_dir}")
    
    if wandb:
        wandb.finish()


def evaluate(
    trainer: DPOTrainer,
    dataloader: torch.utils.data.DataLoader,
) -> float:
    """Evaluate the model on validation set.
    
    Args:
        trainer: DPOTrainer instance
        dataloader: Validation dataloader
        
    Returns:
        Average validation loss
    """
    trainer.policy_model.eval()
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validation"):
            # This is a simplified evaluation - in practice you'd compute
            # the full DPO loss properly
            metrics = trainer.train_step(batch)
            total_loss += metrics["loss"]
            num_batches += 1
    
    return total_loss / num_batches if num_batches > 0 else 0.0


def main() -> None:
    """Entry point."""
    args = parse_args()
    
    # Check for CUDA
    if torch.cuda.is_available():
        logger.info(f"CUDA available: {torch.cuda.get_device_name(0)}")
    else:
        logger.warning("CUDA not available. Training will be slow on CPU.")
    
    try:
        train(args)
    except KeyboardInterrupt:
        logger.info("Training interrupted by user.")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise


if __name__ == "__main__":
    main()
