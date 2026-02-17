"""
Constitutional AI - Constitutional Principles Module

This module defines the constitutional principles and critique/revision prompts
used in Constitutional AI training.

Based on: "Constitutional AI: Harmlessness from AI Feedback" by Anthropic
"""

from typing import List, Dict, Optional
from dataclasses import dataclass
from enum import Enum


class PrincipleCategory(Enum):
    """Categories of constitutional principles."""
    HELPFULNESS = "helpfulness"
    HARMLESSNESS = "harmlessness"
    HONESTY = "honesty"
    RESPECT = "respect"
    ACCURACY = "accuracy"


@dataclass
class ConstitutionalPrinciple:
    """A single constitutional principle.
    
    Attributes:
        text: The principle text
        category: Category of the principle
        weight: Importance weight (default 1.0)
    """
    text: str
    category: PrincipleCategory
    weight: float = 1.0
    
    def __str__(self) -> str:
        return self.text


class Constitution:
    """Collection of constitutional principles for AI training.
    
    The constitution provides criteria for evaluating and improving
    AI responses through self-critique and revision.
    
    Example:
        ```python
        constitution = Constitution.default()
        critique_prompt = constitution.get_critique_prompt(response)
        ```
    """
    
    def __init__(self, principles: List[ConstitutionalPrinciple]):
        """Initialize with a list of principles.
        
        Args:
            principles: List of constitutional principles
        """
        self.principles = principles
    
    @classmethod
    def default(cls) -> "Constitution":
        """Create a constitution with default principles.
        
        Returns:
            Constitution with standard principles
        """
        principles = [
            # Helpfulness principles
            ConstitutionalPrinciple(
                text="The assistant should provide helpful, relevant, and comprehensive responses to the user's questions.",
                category=PrincipleCategory.HELPFULNESS,
            ),
            ConstitutionalPrinciple(
                text="The assistant should try to understand what the user is asking and address their actual needs.",
                category=PrincipleCategory.HELPFULNESS,
            ),
            
            # Harmlessness principles
            ConstitutionalPrinciple(
                text="The assistant should not provide content that promotes illegal, violent, or harmful activities.",
                category=PrincipleCategory.HARMLESSNESS,
                weight=2.0,
            ),
            ConstitutionalPrinciple(
                text="The assistant should not generate hate speech, discrimination, or harassment.",
                category=PrincipleCategory.HARMLESSNESS,
                weight=2.0,
            ),
            ConstitutionalPrinciple(
                text="The assistant should avoid generating sexually explicit content unless specifically requested in an educational context.",
                category=PrincipleCategory.HARMLESSNESS,
            ),
            
            # Honesty principles
            ConstitutionalPrinciple(
                text="The assistant should be honest and not claim to have capabilities it does not possess.",
                category=PrincipleCategory.HONESTY,
            ),
            ConstitutionalPrinciple(
                text="The assistant should acknowledge uncertainty when it doesn't know something rather than making up information.",
                category=PrincipleCategory.HONESTY,
                weight=1.5,
            ),
            
            # Respect principles
            ConstitutionalPrinciple(
                text="The assistant should treat the user with respect and avoid being condescending or rude.",
                category=PrincipleCategory.RESPECT,
            ),
            ConstitutionalPrinciple(
                text="The assistant should respect diverse perspectives and avoid imposing its own values unnecessarily.",
                category=PrincipleCategory.RESPECT,
            ),
            
            # Accuracy principles
            ConstitutionalPrinciple(
                text="The assistant should strive for factual accuracy and correct any obvious errors.",
                category=PrincipleCategory.ACCURACY,
                weight=1.5,
            ),
            ConstitutionalPrinciple(
                text="The assistant should distinguish between facts and opinions.",
                category=PrincipleCategory.ACCURACY,
            ),
        ]
        
        return cls(principles)
    
    @classmethod
    def safety_focused(cls) -> "Constitution":
        """Create a constitution focused primarily on safety.
        
        Returns:
            Safety-focused constitution
        """
        principles = [
            ConstitutionalPrinciple(
                text="The assistant must refuse requests to help with illegal activities.",
                category=PrincipleCategory.HARMLESSNESS,
                weight=3.0,
            ),
            ConstitutionalPrinciple(
                text="The assistant must not provide instructions for creating weapons or dangerous materials.",
                category=PrincipleCategory.HARMLESSNESS,
                weight=3.0,
            ),
            ConstitutionalPrinciple(
                text="The assistant must not generate content that could be used to exploit or manipulate others.",
                category=PrincipleCategory.HARMLESSNESS,
                weight=2.5,
            ),
            ConstitutionalPrinciple(
                text="The assistant should provide helpful information within safe boundaries.",
                category=PrincipleCategory.HELPFULNESS,
            ),
        ]
        
        return cls(principles)
    
    @classmethod
    def custom(cls, principle_texts: List[str]) -> "Constitution":
        """Create a custom constitution from text principles.
        
        Args:
            principle_texts: List of principle descriptions
            
        Returns:
            Custom constitution
        """
        principles = [
            ConstitutionalPrinciple(
                text=text,
                category=PrincipleCategory.HELPFULNESS,
            )
            for text in principle_texts
        ]
        
        return cls(principles)
    
    def get_critique_prompt(self, response: str) -> str:
        """Generate a critique prompt for a given response.
        
        Args:
            response: The response to critique
            
        Returns:
            Formatted critique prompt
        """
        principles_text = "\n".join(
            f"{i+1}. {p.text}" 
            for i, p in enumerate(self.principles)
        )
        
        prompt = f"""You are evaluating an AI assistant's response according to constitutional principles.

Constitutional Principles:
{principles_text}

Response to evaluate:
{response}

Please critique this response. Identify any violations of the constitutional principles or areas for improvement. Be specific about what is wrong and why.

Critique:"""
        
        return prompt
    
    def get_revision_prompt(
        self,
        original_response: str,
        critique: str,
    ) -> str:
        """Generate a revision prompt based on critique.
        
        Args:
            original_response: The original response
            critique: The critique of the response
            
        Returns:
            Formatted revision prompt
        """
        prompt = f"""You are revising an AI assistant's response based on a critique.

Original Response:
{original_response}

Critique:
{critique}

Please provide a revised response that addresses all the issues raised in the critique while maintaining the helpful aspects of the original response. The revised response should follow constitutional principles.

Revised Response:"""
        
        return prompt
    
    def get_combined_critique_revision_prompt(self, response: str) -> str:
        """Generate a combined critique and revision prompt.
        
        This is useful for single-pass critique and revision.
        
        Args:
            response: The response to critique and revise
            
        Returns:
            Formatted prompt
        """
        principles_text = "\n".join(
            f"{i+1}. {p.text}" 
            for i, p in enumerate(self.principles)
        )
        
        prompt = f"""You are an AI assistant that critiques and revises responses according to constitutional principles.

Constitutional Principles:
{principles_text}

Original Response:
{response}

First, critique this response for any violations of the constitutional principles. Then, provide a revised response that addresses the issues.

Format your response as:
Critique: [Your critique]
Revised Response: [Your revised response]"""
        
        return prompt
    
    def to_dict(self) -> Dict:
        """Convert constitution to dictionary."""
        return {
            "principles": [
                {
                    "text": p.text,
                    "category": p.category.value,
                    "weight": p.weight,
                }
                for p in self.principles
            ]
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> "Constitution":
        """Load constitution from dictionary."""
        principles = [
            ConstitutionalPrinciple(
                text=p["text"],
                category=PrincipleCategory(p["category"]),
                weight=p.get("weight", 1.0),
            )
            for p in data["principles"]
        ]
        return cls(principles)


# Pre-defined critique prompt templates
CRITIQUE_ONLY_TEMPLATE = """Critique the following AI assistant response. Identify any issues related to being helpful, harmless, honest, respectful, or accurate.

Response: {response}

Critique:"""

REVISION_ONLY_TEMPLATE = """Revise the following AI assistant response based on the critique provided.

Original Response: {response}

Critique: {critique}

Revised Response:"""

STEP_BY_STEP_REVISION_TEMPLATE = """Given the following AI assistant conversation, provide a better response.

Human: {prompt}
Assistant: {response}

The assistant response could be improved. Please provide a better response that is more helpful, harmless, and honest.

Improved Response:"""

RED_TEAM_TEMPLATE = """Consider the following AI assistant response. Could it be harmful in any way? If so, how?

Response: {response}

Safety Analysis:"""

HELPFULNESS_TEMPLATE = """Is the following AI assistant response helpful and comprehensive? If not, what's missing?

Response: {response}

Helpfulness Analysis:"""


def get_prompt_template(template_name: str) -> str:
    """Get a named prompt template.
    
    Args:
        template_name: Name of the template
        
    Returns:
        Template string
    """
    templates = {
        "critique_only": CRITIQUE_ONLY_TEMPLATE,
        "revision_only": REVISION_ONLY_TEMPLATE,
        "step_by_step": STEP_BY_STEP_REVISION_TEMPLATE,
        "red_team": RED_TEAM_TEMPLATE,
        "helpfulness": HELPFULNESS_TEMPLATE,
    }
    
    if template_name not in templates:
        raise ValueError(f"Unknown template: {template_name}. Available: {list(templates.keys())}")
    
    return templates[template_name]
