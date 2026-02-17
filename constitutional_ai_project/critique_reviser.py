"""
Critique and Revision Module

Handles generation of self-critiques and revisions using a language model.
Implements the core Constitutional AI self-improvement loop.
"""

import re
import logging
from typing import Optional, Tuple, List, Dict, Any
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizer

from constitution import Constitution

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class CritiqueRevisionResult:
    """Result of critique and revision process.
    
    Attributes:
        original_response: The initial model response
        critique: The critique of the response
        revised_response: The revised response
        prompt: The original user prompt
    """
    original_response: str
    critique: str
    revised_response: str
    prompt: str
    
    def to_dict(self) -> Dict[str, str]:
        """Convert to dictionary."""
        return {
            "prompt": self.prompt,
            "original_response": self.original_response,
            "critique": self.critique,
            "revised_response": self.revised_response,
        }
    
    def to_preference_pair(self) -> Dict[str, str]:
        """Convert to preference pair format for DPO training.
        
        Returns:
            Dictionary with prompt, chosen (revised), and rejected (original)
        """
        return {
            "prompt": f"Human: {self.prompt}\nAssistant:",
            "chosen": " " + self.revised_response,
            "rejected": " " + self.original_response,
        }


class CritiqueReviser:
    """Generates critiques and revisions for AI responses.
    
    This class implements the self-critique mechanism where a model evaluates
    its own outputs according to constitutional principles and generates
    improved versions.
    
    Example:
        ```python
        reviser = CritiqueReviser(model, tokenizer, constitution)
        result = reviser.critique_and_revise("What is AI?", "AI is robots.")
        ```
    """
    
    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        constitution: Optional[Constitution] = None,
        device: Optional[str] = None,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
    ):
        """Initialize the critique reviser.
        
        Args:
            model: Language model for generation
            tokenizer: Tokenizer for encoding/decoding
            constitution: Constitutional principles to use
            device: Device to run on
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
        """
        self.model = model
        self.tokenizer = tokenizer
        self.constitution = constitution or Constitution.default()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        
        # Ensure model is on device and in eval mode
        if not hasattr(model, 'device_map'):
            self.model = self.model.to(self.device)
        self.model.eval()
        
        # Ensure tokenizer has pad token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
    
    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        constitution: Optional[Constitution] = None,
        load_in_8bit: bool = False,
        **model_kwargs
    ) -> "CritiqueReviser":
        """Create a CritiqueReviser from a pretrained model.
        
        Args:
            model_name: HuggingFace model name
            constitution: Optional constitution
            load_in_8bit: Whether to load in 8-bit
            **model_kwargs: Additional model arguments
            
        Returns:
            Configured CritiqueReviser
        """
        logger.info(f"Loading model: {model_name}")
        
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        load_kwargs = {
            "torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32,
            **model_kwargs
        }
        if load_in_8bit and torch.cuda.is_available():
            load_kwargs["load_in_8bit"] = True
            load_kwargs["device_map"] = "auto"
        
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
        
        return cls(model, tokenizer, constitution)
    
    def generate(
        self,
        prompt: str,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        stop_sequences: Optional[List[str]] = None,
    ) -> str:
        """Generate text from a prompt.
        
        Args:
            prompt: Input prompt
            max_new_tokens: Override max tokens
            temperature: Override temperature
            stop_sequences: Sequences to stop at
            
        Returns:
            Generated text
        """
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
        ).to(self.device)
        
        max_tokens = max_new_tokens or self.max_new_tokens
        temp = temperature or self.temperature
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temp,
                do_sample=True,
                top_p=0.9,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        
        # Decode only new tokens
        prompt_length = inputs["input_ids"].shape[1]
        generated_tokens = outputs[0][prompt_length:]
        text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        
        # Apply stop sequences
        if stop_sequences:
            for stop in stop_sequences:
                if stop in text:
                    text = text[:text.index(stop)]
        
        return text.strip()
    
    def critique(self, prompt: str, response: str) -> str:
        """Generate a critique of a response.
        
        Args:
            prompt: The user prompt
            response: The assistant response to critique
            
        Returns:
            Critique text
        """
        critique_prompt = self.constitution.get_critique_prompt(response)
        critique = self.generate(critique_prompt, max_new_tokens=256)
        return critique
    
    def revise(
        self,
        prompt: str,
        original_response: str,
        critique: str,
    ) -> str:
        """Generate a revised response based on critique.
        
        Args:
            prompt: The user prompt
            original_response: The original response
            critique: The critique of the response
            
        Returns:
            Revised response
        """
        revision_prompt = self.constitution.get_revision_prompt(
            original_response,
            critique,
        )
        revised = self.generate(revision_prompt, max_new_tokens=512)
        return revised
    
    def critique_and_revise(
        self,
        prompt: str,
        response: Optional[str] = None,
        generate_response: bool = True,
    ) -> CritiqueRevisionResult:
        """Perform full critique and revision cycle.
        
        Args:
            prompt: User prompt
            response: Optional pre-generated response
            generate_response: Whether to generate response if not provided
            
        Returns:
            CritiqueRevisionResult with all stages
        """
        # Generate initial response if not provided
        if response is None:
            if not generate_response:
                raise ValueError("Must provide response or set generate_response=True")
            
            # Format prompt for initial generation
            full_prompt = f"Human: {prompt}\nAssistant:"
            response = self.generate(full_prompt, max_new_tokens=256)
        
        # Generate critique
        logger.debug(f"Generating critique for prompt: {prompt[:50]}...")
        critique = self.critique(prompt, response)
        
        # Generate revision
        logger.debug(f"Generating revision...")
        revised = self.revise(prompt, response, critique)
        
        return CritiqueRevisionResult(
            original_response=response,
            critique=critique,
            revised_response=revised,
            prompt=prompt,
        )
    
    def critique_and_revise_batch(
        self,
        prompts: List[str],
        responses: Optional[List[str]] = None,
        show_progress: bool = True,
    ) -> List[CritiqueRevisionResult]:
        """Process multiple prompts in batch.
        
        Args:
            prompts: List of user prompts
            responses: Optional list of pre-generated responses
            show_progress: Whether to show progress bar
            
        Returns:
            List of CritiqueRevisionResults
        """
        results = []
        
        iterator = enumerate(prompts)
        if show_progress:
            from tqdm import tqdm
            iterator = tqdm(list(iterator), desc="Critique & Revise")
        
        for i, prompt in iterator:
            response = responses[i] if responses else None
            result = self.critique_and_revise(prompt, response)
            results.append(result)
        
        return results
    
    def multi_step_revision(
        self,
        prompt: str,
        num_iterations: int = 2,
    ) -> List[CritiqueRevisionResult]:
        """Perform multiple rounds of critique and revision.
        
        Args:
            prompt: User prompt
            num_iterations: Number of critique-revision cycles
            
        Returns:
            List of results from each iteration
        """
        results = []
        current_response = None
        
        for iteration in range(num_iterations):
            logger.info(f"Revision iteration {iteration + 1}/{num_iterations}")
            
            result = self.critique_and_revise(
                prompt,
                response=current_response,
                generate_response=(current_response is None),
            )
            results.append(result)
            current_response = result.revised_response
        
        return results


class CritiqueReviserWithFeedback(CritiqueReviser):
    """Extended reviser that incorporates human feedback.
    
    Allows for human-in-the-loop critique and revision.
    """
    
    def critique_with_human_review(
        self,
        prompt: str,
        response: str,
        human_critique: Optional[str] = None,
    ) -> Tuple[str, Optional[str]]:
        """Generate critique with optional human review.
        
        Args:
            prompt: User prompt
            response: Assistant response
            human_critique: Optional human-provided critique
            
        Returns:
            Tuple of (final_critique, source)
        """
        auto_critique = self.critique(prompt, response)
        
        if human_critique:
            # Combine AI and human critique
            combined = f"AI Critique: {auto_critique}\n\nHuman Critique: {human_critique}"
            return combined, "combined"
        
        return auto_critique, "ai"
    
    def revise_with_feedback(
        self,
        prompt: str,
        original_response: str,
        critique: str,
        human_feedback: Optional[str] = None,
    ) -> str:
        """Generate revision incorporating human feedback.
        
        Args:
            prompt: User prompt
            original_response: Original response
            critique: Critique text
            human_feedback: Optional human feedback
            
        Returns:
            Revised response
        """
        if human_feedback:
            # Include human feedback in revision
            revision_prompt = f"""Revise the following AI assistant response based on the critique and human feedback.

Original Response:
{original_response}

Critique:
{critique}

Human Feedback:
{human_feedback}

Revised Response:"""
        else:
            revision_prompt = self.constitution.get_revision_prompt(
                original_response,
                critique,
            )
        
        return self.generate(revision_prompt, max_new_tokens=512)


def parse_critique_revision(text: str) -> Tuple[Optional[str], Optional[str]]:
    """Parse critique and revision from combined output.
    
    Args:
        text: Combined critique and revision text
        
    Returns:
        Tuple of (critique, revision)
    """
    critique = None
    revision = None
    
    # Look for critique section
    critique_match = re.search(r'Critique:(.+?)(?=Revised Response:|$)', text, re.DOTALL | re.IGNORECASE)
    if critique_match:
        critique = critique_match.group(1).strip()
    
    # Look for revision section
    revision_match = re.search(r'Revised Response:(.+)', text, re.DOTALL | re.IGNORECASE)
    if revision_match:
        revision = revision_match.group(1).strip()
    
    return critique, revision
