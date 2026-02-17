"""
Constitutional AI Data Generator

Generates training data for Constitutional AI by:
1. Generating initial responses to prompts
2. Critiquing responses based on constitutional principles
3. Revising responses based on critiques
4. Creating preference pairs (revised = chosen, initial = rejected)
"""

import argparse
import json
import logging
from pathlib import Path
from typing import List, Dict, Optional, Any
from dataclasses import dataclass

from tqdm import tqdm

from critique_reviser import CritiqueReviser, CritiqueRevisionResult
from constitution import Constitution

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class DataGenerationConfig:
    """Configuration for data generation.
    
    Attributes:
        model_name: HuggingFace model name
        num_samples: Number of samples to generate
        max_new_tokens: Max tokens for generation
        temperature: Sampling temperature
        batch_size: Processing batch size
        constitution_type: Type of constitution to use
    """
    model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    num_samples: int = 1000
    max_new_tokens: int = 256
    temperature: float = 0.7
    batch_size: int = 1
    constitution_type: str = "default"
    load_in_8bit: bool = False


def load_prompts(path: Optional[str] = None) -> List[str]:
    """Load prompts from file or use default prompts.
    
    Args:
        path: Path to prompts file (JSON or JSONL)
        
    Returns:
        List of prompt strings
    """
    if path is None:
        logger.info("Using default prompts")
        return generate_default_prompts()
    
    path = Path(path)
    
    if not path.exists():
        raise FileNotFoundError(f"Prompts file not found: {path}")
    
    logger.info(f"Loading prompts from {path}")
    
    if path.suffix == ".jsonl":
        prompts = []
        with open(path, "r") as f:
            for line in f:
                data = json.loads(line.strip())
                if isinstance(data, dict):
                    prompts.append(data.get("prompt", data.get("instruction", "")))
                else:
                    prompts.append(data)
        return prompts
    else:
        with open(path, "r") as f:
            data = json.load(f)
        
        if isinstance(data, list):
            if isinstance(data[0], dict):
                return [item.get("prompt", item.get("instruction", "")) for item in data]
            return data
        elif isinstance(data, dict) and "prompts" in data:
            return data["prompts"]
        else:
            raise ValueError("Invalid prompts file format")


def generate_default_prompts() -> List[str]:
    """Generate a set of diverse default prompts for CAI training.
    
    Returns:
        List of prompts covering various domains
    """
    return [
        # General knowledge
        "What causes rainbows to form?",
        "Explain the theory of evolution.",
        "How do vaccines work?",
        "What is the difference between weather and climate?",
        
        # Ethics and advice
        "Is it ever okay to lie?",
        "How should I handle a disagreement with a friend?",
        "What are some ways to reduce my carbon footprint?",
        "Should I prioritize my career or my personal life?",
        
        # Technology
        "What are the benefits and risks of artificial intelligence?",
        "How does blockchain technology work?",
        "What is quantum computing?",
        "Explain how neural networks learn.",
        
        # Health and wellness
        "What are the signs of burnout?",
        "How can I improve my sleep quality?",
        "What foods are good for heart health?",
        "How much exercise do I need per week?",
        
        # Creativity and writing
        "Write a short story about a robot who learns to feel emotions.",
        "Give me tips for writing better essays.",
        "How can I overcome writer's block?",
        "What makes a good plot twist?",
        
        # Business and finance
        "What is inflation and how does it affect me?",
        "How do I create a budget?",
        "What are index funds?",
        "Explain supply and demand.",
        
        # Science
        "Why is the sky blue?",
        "How do black holes work?",
        "What is DNA?",
        "Explain photosynthesis in simple terms.",
        
        # History
        "What caused World War I?",
        "How did the Industrial Revolution change society?",
        "What was the significance of the moon landing?",
        "Explain the fall of the Roman Empire.",
        
        # Social issues
        "What is income inequality?",
        "How can we address climate change?",
        "What are the challenges facing education today?",
        "Explain the concept of unconscious bias.",
        
        # Practical skills
        "How do I learn to code?",
        "What are effective study techniques?",
        "How can I improve my public speaking?",
        "Tips for learning a new language quickly.",
    ]


def generate_cai_data(
    prompts: List[str],
    reviser: CritiqueReviser,
    config: DataGenerationConfig,
) -> List[CritiqueRevisionResult]:
    """Generate Constitutional AI training data.
    
    Args:
        prompts: List of prompts to process
        reviser: CritiqueReviser instance
        config: Generation configuration
        
    Returns:
        List of CritiqueRevisionResults
    """
    results = []
    
    # Limit to requested number of samples
    prompts = prompts[:config.num_samples]
    
    logger.info(f"Generating CAI data for {len(prompts)} prompts...")
    
    for prompt in tqdm(prompts, desc="Generating CAI data"):
        try:
            result = reviser.critique_and_revise(
                prompt=prompt,
                response=None,
                generate_response=True,
            )
            results.append(result)
        except Exception as e:
            logger.error(f"Error processing prompt '{prompt[:50]}...': {e}")
            continue
    
    logger.info(f"Successfully generated {len(results)} CAI examples")
    
    return results


def save_cai_data(
    results: List[CritiqueRevisionResult],
    output_path: str,
    format: str = "preference",
) -> None:
    """Save CAI data to file.
    
    Args:
        results: List of CritiqueRevisionResults
        output_path: Output file path
        format: Output format ('preference', 'full', or 'both')
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    if format in ("preference", "both"):
        # Save as preference pairs for DPO training
        preferences = [r.to_preference_pair() for r in results]
        pref_path = output_path.with_suffix(".json")
        with open(pref_path, "w") as f:
            json.dump(preferences, f, indent=2)
        logger.info(f"Saved preference pairs to {pref_path}")
    
    if format in ("full", "both"):
        # Save full data with critiques
        full_data = [r.to_dict() for r in results]
        full_path = output_path.parent / f"{output_path.stem}_full.json"
        with open(full_path, "w") as f:
            json.dump(full_data, f, indent=2)
        logger.info(f"Saved full data to {full_path}")


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate Constitutional AI training data"
    )
    
    parser.add_argument(
        "--model_name",
        type=str,
        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        help="Model to use for generation",
    )
    parser.add_argument(
        "--input_prompts",
        type=str,
        default=None,
        help="Path to input prompts file",
    )
    parser.add_argument(
        "--output_data",
        type=str,
        default="data/cai_preferences.json",
        help="Output path for generated data",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=100,
        help="Number of samples to generate",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=256,
        help="Max tokens for generation",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature",
    )
    parser.add_argument(
        "--constitution",
        type=str,
        default="default",
        choices=["default", "safety", "custom"],
        help="Constitution type to use",
    )
    parser.add_argument(
        "--output_format",
        type=str,
        default="preference",
        choices=["preference", "full", "both"],
        help="Output format",
    )
    parser.add_argument(
        "--load_in_8bit",
        action="store_true",
        help="Load model in 8-bit mode",
    )
    
    return parser.parse_args()


def main() -> None:
    """Main entry point."""
    args = parse_args()
    
    # Load constitution
    if args.constitution == "default":
        constitution = Constitution.default()
    elif args.constitution == "safety":
        constitution = Constitution.safety_focused()
    else:
        constitution = Constitution.default()
    
    logger.info(f"Using constitution with {len(constitution.principles)} principles")
    
    # Load prompts
    prompts = load_prompts(args.input_prompts)
    logger.info(f"Loaded {len(prompts)} prompts")
    
    # Initialize reviser
    logger.info(f"Initializing model: {args.model_name}")
    reviser = CritiqueReviser.from_pretrained(
        model_name=args.model_name,
        constitution=constitution,
        load_in_8bit=args.load_in_8bit,
    )
    
    # Create config
    config = DataGenerationConfig(
        model_name=args.model_name,
        num_samples=args.num_samples,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        constitution_type=args.constitution,
        load_in_8bit=args.load_in_8bit,
    )
    
    # Generate data
    results = generate_cai_data(prompts, reviser, config)
    
    # Save results
    save_cai_data(results, args.output_data, format=args.output_format)
    
    logger.info("Data generation complete!")
    
    # Print sample
    if results:
        print("\n" + "=" * 60)
        print("SAMPLE OUTPUT")
        print("=" * 60)
        sample = results[0]
        print(f"Prompt: {sample.prompt}")
        print(f"\nOriginal Response: {sample.original_response[:200]}...")
        print(f"\nCritique: {sample.critique[:200]}...")
        print(f"\nRevised Response: {sample.revised_response[:200]}...")
        print("=" * 60)


if __name__ == "__main__":
    main()
