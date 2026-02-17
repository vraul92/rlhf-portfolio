"""
DPO Evaluation Script

Comprehensive evaluation metrics for DPO-trained models including:
- Preference accuracy
- Reward margin statistics
- Win rate comparisons
- Sample generation quality
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Any, Tuple
from collections import defaultdict

import torch
import numpy as np
from tqdm import tqdm

from dpo_trainer import DPOTrainer, DPOConfig
from dpo_data import PreferenceDataset, create_dataloader
from dpo_model import DPOInference

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Evaluate DPO-trained model")
    
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to trained DPO model",
    )
    parser.add_argument(
        "--test_data",
        type=str,
        required=True,
        help="Path to test preference data",
    )
    parser.add_argument(
        "--base_model",
        type=str,
        default=None,
        help="Base model name (if different from config)",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="evaluation_results.json",
        help="Path to save evaluation results",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Evaluation batch size",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=5,
        help="Number of samples to generate for quality check",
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
    
    return parser.parse_args()


def compute_preference_accuracy(
    trainer: DPOTrainer,
    dataloader: torch.utils.data.DataLoader,
) -> Dict[str, float]:
    """Compute preference prediction accuracy.
    
    Measures how often the model assigns higher probability to the
    chosen completion compared to the rejected one.
    
    Args:
        trainer: DPOTrainer instance
        dataloader: Test dataloader
        
    Returns:
        Dictionary of metrics
    """
    trainer.policy_model.eval()
    trainer.reference_model.eval()
    
    correct = 0
    total = 0
    reward_margins = []
    chosen_rewards = []
    rejected_rewards = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Computing accuracy"):
            # Get log probabilities
            chosen_input_ids = batch["chosen_input_ids"].to(trainer.device)
            chosen_attention_mask = batch["chosen_attention_mask"].to(trainer.device)
            rejected_input_ids = batch["rejected_input_ids"].to(trainer.device)
            rejected_attention_mask = batch["rejected_attention_mask"].to(trainer.device)
            prompt_length = batch["prompt_lengths"][0].item()
            
            policy_chosen_logps = trainer._get_batch_logprobs(
                trainer.policy_model,
                chosen_input_ids,
                chosen_attention_mask,
                prompt_length,
            )
            policy_rejected_logps = trainer._get_batch_logprobs(
                trainer.policy_model,
                rejected_input_ids,
                rejected_attention_mask,
                prompt_length,
            )
            reference_chosen_logps = trainer._get_batch_logprobs(
                trainer.reference_model,
                chosen_input_ids,
                chosen_attention_mask,
                prompt_length,
            )
            reference_rejected_logps = trainer._get_batch_logprobs(
                trainer.reference_model,
                rejected_input_ids,
                rejected_attention_mask,
                prompt_length,
            )
            
            # Compute rewards
            beta = trainer.config.beta
            batch_chosen_rewards = beta * (policy_chosen_logps - reference_chosen_logps)
            batch_rejected_rewards = beta * (policy_rejected_logps - reference_rejected_logps)
            batch_margins = batch_chosen_rewards - batch_rejected_rewards
            
            # Accuracy: chosen reward > rejected reward
            batch_correct = (batch_margins > 0).sum().item()
            correct += batch_correct
            total += len(batch_margins)
            
            reward_margins.extend(batch_margins.cpu().numpy())
            chosen_rewards.extend(batch_chosen_rewards.cpu().numpy())
            rejected_rewards.extend(batch_rejected_rewards.cpu().numpy())
    
    accuracy = correct / total if total > 0 else 0.0
    
    return {
        "preference_accuracy": accuracy,
        "total_examples": total,
        "correct_predictions": correct,
        "reward_margin_mean": np.mean(reward_margins),
        "reward_margin_std": np.std(reward_margins),
        "reward_margin_min": np.min(reward_margins),
        "reward_margin_max": np.max(reward_margins),
        "chosen_reward_mean": np.mean(chosen_rewards),
        "rejected_reward_mean": np.mean(rejected_rewards),
    }


def evaluate_generation_quality(
    model: DPOInference,
    test_examples: List[Dict[str, str]],
    num_samples: int = 5,
) -> List[Dict[str, Any]]:
    """Generate samples to qualitatively evaluate the model.
    
    Args:
        model: DPOInference instance
        test_examples: List of test examples with prompts
        num_samples: Number of examples to generate
        
    Returns:
        List of generation results
    """
    results = []
    
    for i, example in enumerate(test_examples[:num_samples]):
        prompt = example["prompt"]
        
        # Generate response
        generated = model.generate(
            prompt,
            max_new_tokens=256,
            temperature=0.7,
        )
        
        results.append({
            "index": i,
            "prompt": prompt,
            "generated": generated,
            "reference_chosen": example.get("chosen", ""),
            "reference_rejected": example.get("rejected", ""),
        })
    
    return results


def compare_with_baseline(
    model_path: str,
    base_model_name: str,
    test_examples: List[Dict[str, str]],
    num_comparisons: int = 20,
) -> Dict[str, Any]:
    """Compare DPO model with baseline model on same prompts.
    
    Args:
        model_path: Path to DPO model
        base_model_name: Base model name
        test_examples: Test examples
        num_comparisons: Number of prompts to compare
        
    Returns:
        Comparison results
    """
    logger.info("Loading models for comparison...")
    
    # Load DPO model
    dpo_model = DPOInference.from_pretrained(model_path, base_model_name)
    
    # Load baseline model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    baseline_tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    if baseline_tokenizer.pad_token is None:
        baseline_tokenizer.pad_token = baseline_tokenizer.eos_token
    
    baseline_model_base = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    baseline_model = DPOInference(
        baseline_model_base,
        baseline_tokenizer,
    )
    
    comparisons = []
    
    for example in test_examples[:num_comparisons]:
        prompt = example["prompt"]
        
        dpo_response = dpo_model.generate(prompt)
        baseline_response = baseline_model.generate(prompt)
        
        comparisons.append({
            "prompt": prompt,
            "dpo_response": dpo_response,
            "baseline_response": baseline_response,
        })
    
    return {
        "num_comparisons": len(comparisons),
        "comparisons": comparisons,
    }


def compute_perplexity(
    model: DPOInference,
    texts: List[str],
    batch_size: int = 8,
) -> float:
    """Compute perplexity on a set of texts.
    
    Args:
        model: DPOInference instance
        texts: List of texts to evaluate
        batch_size: Batch size for processing
        
    Returns:
        Average perplexity
    """
    model.model.eval()
    total_loss = 0.0
    total_tokens = 0
    
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            
            inputs = model.tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(model.device)
            
            outputs = model.model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                labels=inputs["input_ids"],
            )
            
            # Compute loss per token
            loss = outputs.loss
            num_tokens = inputs["attention_mask"].sum().item()
            
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens
    
    avg_loss = total_loss / total_tokens if total_tokens > 0 else 0.0
    perplexity = np.exp(avg_loss)
    
    return perplexity


def evaluate(args: argparse.Namespace) -> Dict[str, Any]:
    """Main evaluation function.
    
    Args:
        args: Command line arguments
        
    Returns:
        Dictionary of all evaluation results
    """
    logger.info(f"Loading model from {args.model_path}")
    
    # Load DPO config
    config_path = Path(args.model_path) / "dpo_config.json"
    if config_path.exists():
        with open(config_path) as f:
            dpo_config = json.load(f)
        base_model_name = args.base_model or dpo_config.get("model_name")
        beta = dpo_config.get("beta", 0.1)
    else:
        base_model_name = args.base_model
        beta = 0.1
    
    if not base_model_name:
        raise ValueError("Base model name must be provided or found in config")
    
    # Initialize trainer for evaluation
    config = DPOConfig(beta=beta)
    trainer = DPOTrainer(
        model_name=base_model_name,
        config=config,
        load_in_8bit=False,
    )
    
    # Load trained weights
    trainer.load_model(args.model_path)
    
    # Load test data
    logger.info(f"Loading test data from {args.test_data}")
    if args.test_data.endswith(".jsonl"):
        test_dataset = PreferenceDataset.from_jsonl(
            args.test_data,
            trainer.tokenizer,
            max_length=args.max_length,
            max_prompt_length=args.max_prompt_length,
        )
    else:
        test_dataset = PreferenceDataset.from_json(
            args.test_data,
            trainer.tokenizer,
            max_length=args.max_length,
            max_prompt_length=args.max_prompt_length,
        )
    
    test_dataloader = create_dataloader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
    )
    
    # Run evaluations
    results = {}
    
    # 1. Preference accuracy
    logger.info("Computing preference accuracy...")
    accuracy_metrics = compute_preference_accuracy(trainer, test_dataloader)
    results["preference_accuracy"] = accuracy_metrics
    
    logger.info(f"Preference Accuracy: {accuracy_metrics['preference_accuracy']:.4f}")
    logger.info(f"Reward Margin Mean: {accuracy_metrics['reward_margin_mean']:.4f}")
    
    # 2. Generation quality samples
    logger.info("Generating sample outputs...")
    inference_model = DPOInference.from_pretrained(args.model_path, base_model_name)
    test_examples = [ex.to_dict() for ex in test_dataset.examples[:args.num_samples]]
    generation_results = evaluate_generation_quality(
        inference_model,
        test_examples,
        num_samples=args.num_samples,
    )
    results["generation_samples"] = generation_results
    
    # 3. Perplexity on chosen completions
    logger.info("Computing perplexity...")
    chosen_texts = [
        ex.prompt + ex.chosen for ex in test_dataset.examples[:100]
    ]
    perplexity = compute_perplexity(inference_model, chosen_texts)
    results["perplexity"] = {"mean": perplexity}
    
    logger.info(f"Perplexity: {perplexity:.2f}")
    
    # 4. Model comparison (optional)
    logger.info("Comparing with baseline...")
    comparison_results = compare_with_baseline(
        args.model_path,
        base_model_name,
        [ex.to_dict() for ex in test_dataset.examples],
        num_comparisons=min(20, len(test_dataset)),
    )
    results["baseline_comparison"] = comparison_results
    
    return results


def main() -> None:
    """Entry point."""
    args = parse_args()
    
    try:
        results = evaluate(args)
        
        # Save results
        with open(args.output_file, "w") as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Evaluation results saved to {args.output_file}")
        
        # Print summary
        print("\n" + "=" * 50)
        print("EVALUATION SUMMARY")
        print("=" * 50)
        acc = results["preference_accuracy"]
        print(f"Preference Accuracy:     {acc['preference_accuracy']:.4f}")
        print(f"Reward Margin (mean):    {acc['reward_margin_mean']:.4f}")
        print(f"Reward Margin (std):     {acc['reward_margin_std']:.4f}")
        print(f"Perplexity:              {results['perplexity']['mean']:.2f}")
        print("=" * 50)
        
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        raise


if __name__ == "__main__":
    main()
