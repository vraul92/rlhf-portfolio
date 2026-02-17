"""
DPO Model Utilities

Utility functions for model loading, saving, and inference with DPO-trained models.
"""

import torch
from typing import Optional, List, Dict, Any, Union
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
    GenerationConfig,
)
from peft import PeftModel
import logging

logger = logging.getLogger(__name__)


class DPOInference:
    """Inference wrapper for DPO-trained models.
    
    This class provides a clean interface for generating text with
    DPO-fine-tuned models, handling the LoRA adapter loading and
    generation configuration.
    
    Example:
        ```python
        model = DPOInference.from_pretrained("./dpo_output/final")
        response = model.generate("What is machine learning?")
        ```
    """
    
    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        device: Optional[str] = None,
    ):
        """Initialize the inference wrapper.
        
        Args:
            model: The language model (with LoRA adapter)
            tokenizer: Tokenizer for encoding/decoding
            device: Device to use for inference
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        # Move model to device if not already
        if not hasattr(model, 'device_map'):
            self.model = self.model.to(self.device)
        
        self.model.eval()
        
        # Default generation config
        self.generation_config = GenerationConfig(
            max_new_tokens=256,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    
    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        base_model_name: Optional[str] = None,
        device: Optional[str] = None,
        load_in_8bit: bool = False,
    ) -> "DPOInference":
        """Load a DPO-trained model from a checkpoint.
        
        Args:
            model_path: Path to the saved model/adapter
            base_model_name: Base model name (read from config if None)
            device: Device to use
            load_in_8bit: Whether to load in 8-bit mode
            
        Returns:
            DPOInference instance
        """
        import json
        from pathlib import Path
        
        model_path = Path(model_path)
        
        # Load config to get base model name
        config_path = model_path / "dpo_config.json"
        if config_path.exists():
            with open(config_path) as f:
                config = json.load(f)
            base_model_name = base_model_name or config.get("model_name")
        
        if base_model_name is None:
            raise ValueError(
                "base_model_name must be provided or found in dpo_config.json"
            )
        
        logger.info(f"Loading base model: {base_model_name}")
        
        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        # Load base model
        load_kwargs = {
            "torch_dtype": torch.float16 if device != "cpu" else torch.float32,
        }
        if load_in_8bit and device != "cpu":
            load_kwargs["load_in_8bit"] = True
            load_kwargs["device_map"] = "auto"
        
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            **load_kwargs
        )
        
        # Load LoRA adapter
        logger.info(f"Loading LoRA adapter from {model_path}")
        model = PeftModel.from_pretrained(base_model, model_path)
        
        # Merge adapter for faster inference (optional)
        # model = model.merge_and_unload()
        
        return cls(model, tokenizer, device)
    
    def generate(
        self,
        prompt: str,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        **kwargs
    ) -> str:
        """Generate a response for a given prompt.
        
        Args:
            prompt: Input prompt
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            **kwargs: Additional generation arguments
            
        Returns:
            Generated text (completion only)
        """
        # Encode prompt
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
        ).to(self.device)
        
        prompt_length = inputs["input_ids"].shape[1]
        
        # Update generation config
        gen_config = self.generation_config
        if max_new_tokens is not None:
            gen_config.max_new_tokens = max_new_tokens
        if temperature is not None:
            gen_config.temperature = temperature
        if top_p is not None:
            gen_config.top_p = top_p
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                generation_config=gen_config,
                **kwargs
            )
        
        # Decode only the new tokens
        generated_tokens = outputs[0][prompt_length:]
        response = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        
        return response
    
    def generate_batch(
        self,
        prompts: List[str],
        max_new_tokens: Optional[int] = None,
        **kwargs
    ) -> List[str]:
        """Generate responses for multiple prompts.
        
        Args:
            prompts: List of input prompts
            max_new_tokens: Maximum tokens to generate
            **kwargs: Additional generation arguments
            
        Returns:
            List of generated responses
        """
        responses = []
        for prompt in prompts:
            response = self.generate(prompt, max_new_tokens, **kwargs)
            responses.append(response)
        return responses
    
    def compare_responses(
        self,
        prompt: str,
        num_samples: int = 3,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """Generate multiple responses to compare.
        
        Args:
            prompt: Input prompt
            num_samples: Number of responses to generate
            **kwargs: Generation parameters
            
        Returns:
            List of response dictionaries with metadata
        """
        responses = []
        
        for i in range(num_samples):
            response = self.generate(prompt, **kwargs)
            responses.append({
                "sample": i + 1,
                "response": response,
                "prompt": prompt,
            })
        
        return responses
    
    def set_generation_config(self, **kwargs) -> None:
        """Update the generation configuration.
        
        Args:
            **kwargs: Generation config parameters
        """
        for key, value in kwargs.items():
            if hasattr(self.generation_config, key):
                setattr(self.generation_config, key, value)
            else:
                logger.warning(f"Unknown generation config parameter: {key}")


def load_model_for_inference(
    model_path: str,
    **kwargs
) -> DPOInference:
    """Convenience function to load a model for inference.
    
    Args:
        model_path: Path to the saved model
        **kwargs: Additional arguments for DPOInference.from_pretrained
        
    Returns:
        DPOInference instance
    """
    return DPOInference.from_pretrained(model_path, **kwargs)


def format_chat_prompt(
    user_message: str,
    system_message: Optional[str] = None,
    chat_template: Optional[str] = None,
) -> str:
    """Format a prompt for chat models.
    
    Args:
        user_message: User's input message
        system_message: Optional system instruction
        chat_template: Optional custom template
        
    Returns:
        Formatted prompt string
    """
    if chat_template:
        return chat_template.format(
            system=system_message or "",
            user=user_message
        )
    
    parts = []
    if system_message:
        parts.append(f"System: {system_message}")
    parts.append(f"Human: {user_message}")
    parts.append("Assistant:")
    
    return "\n".join(parts)


class ModelComparator:
    """Compare outputs from multiple models side-by-side.
    
    Useful for evaluating DPO-trained models against baselines.
    """
    
    def __init__(self, models: Dict[str, DPOInference]):
        """Initialize with multiple models.
        
        Args:
            models: Dictionary mapping model names to DPOInference instances
        """
        self.models = models
    
    def compare(
        self,
        prompt: str,
        **generation_kwargs
    ) -> Dict[str, Any]:
        """Generate and compare responses from all models.
        
        Args:
            prompt: Input prompt
            **generation_kwargs: Generation parameters
            
        Returns:
            Dictionary with all responses
        """
        results = {"prompt": prompt, "responses": {}}
        
        for name, model in self.models.items():
            response = model.generate(prompt, **generation_kwargs)
            results["responses"][name] = response
        
        return results
    
    def compare_batch(
        self,
        prompts: List[str],
        **generation_kwargs
    ) -> List[Dict[str, Any]]:
        """Compare responses for multiple prompts.
        
        Args:
            prompts: List of prompts
            **generation_kwargs: Generation parameters
            
        Returns:
            List of comparison results
        """
        return [self.compare(p, **generation_kwargs) for p in prompts]
