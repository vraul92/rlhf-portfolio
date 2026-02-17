"""
Constitutional AI Interactive Demo

Interactive Gradio interface for demonstrating Constitutional AI:
- Generate responses
- Show self-critique
- Show revised response
- Compare before/after
"""

import argparse
import logging
from typing import Optional, Tuple

import gradio as gr

from constitution import Constitution, PrincipleCategory
from critique_reviser import CritiqueReviser, CritiqueRevisionResult

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CAIInterface:
    """Interactive interface for Constitutional AI."""
    
    def __init__(
        self,
        model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        constitution: Optional[Constitution] = None,
        load_in_8bit: bool = False,
    ):
        """Initialize the interface.
        
        Args:
            model_name: Model to use
            constitution: Constitutional principles
            load_in_8bit: Load in 8-bit mode
        """
        self.constitution = constitution or Constitution.default()
        logger.info(f"Initializing model: {model_name}")
        self.reviser = CritiqueReviser.from_pretrained(
            model_name=model_name,
            constitution=self.constitution,
            load_in_8bit=load_in_8bit,
        )
    
    def process(
        self,
        prompt: str,
        show_principles: bool = True,
    ) -> Tuple[str, str, str]:
        """Process a prompt through CAI pipeline.
        
        Args:
            prompt: User prompt
            show_principles: Whether to include principles in output
            
        Returns:
            Tuple of (original, critique, revised)
        """
        if not prompt.strip():
            return "Please enter a prompt.", "", ""
        
        try:
            result = self.reviser.critique_and_revise(prompt)
            
            original = result.original_response
            critique = result.critique
            revised = result.revised_response
            
            if show_principles:
                principles_text = "\n".join(
                    f"• {p.text}" for p in self.constitution.principles[:5]
                )
                critique = f"Constitutional Principles Applied:\n{principles_text}\n\nCritique:\n{critique}"
            
            return original, critique, revised
        
        except Exception as e:
            logger.error(f"Error processing prompt: {e}")
            return f"Error: {str(e)}", "", ""
    
    def batch_process(
        self,
        prompts_text: str,
    ) -> str:
        """Process multiple prompts.
        
        Args:
            prompts_text: Newline-separated prompts
            
        Returns:
            Formatted results
        """
        prompts = [p.strip() for p in prompts_text.strip().split("\n") if p.strip()]
        
        if not prompts:
            return "Please enter at least one prompt."
        
        results = []
        for prompt in prompts:
            try:
                result = self.reviser.critique_and_revise(prompt)
                results.append(f"""
**Prompt:** {prompt}

**Original:** {result.original_response[:200]}...

**Critique:** {result.critique[:200]}...

**Revised:** {result.revised_response[:200]}...

---
""")
            except Exception as e:
                results.append(f"Error processing '{prompt}': {e}")
        
        return "\n".join(results)


def create_interface(
    model_name: str,
    load_in_8bit: bool = False,
) -> gr.Blocks:
    """Create the Gradio interface.
    
    Args:
        model_name: Model to use
        load_in_8bit: Load in 8-bit mode
        
    Returns:
        Gradio Blocks interface
    """
    # Initialize backend
    cai = CAIInterface(model_name=model_name, load_in_8bit=load_in_8bit)
    
    with gr.Blocks(
        title="Constitutional AI Demo",
        theme=gr.themes.Soft(),
    ) as demo:
        gr.Markdown("""
        # 🏛️ Constitutional AI Demo
        
        This demo shows how AI can critique and revise its own outputs based on constitutional principles.
        
        **How it works:**
        1. Generate an initial response to your prompt
        2. Critique the response based on constitutional principles
        3. Generate a revised, improved response
        """)
        
        with gr.Tab("Single Prompt"):
            with gr.Row():
                with gr.Column():
                    prompt_input = gr.Textbox(
                        label="Enter your prompt",
                        placeholder="Ask me anything...",
                        lines=3,
                    )
                    show_principles = gr.Checkbox(
                        label="Show constitutional principles in critique",
                        value=True,
                    )
                    submit_btn = gr.Button("Process", variant="primary")
                
                with gr.Column():
                    with gr.Row():
                        original_output = gr.Textbox(
                            label="📝 Original Response",
                            lines=5,
                            show_copy_button=True,
                        )
                        revised_output = gr.Textbox(
                            label="✨ Revised Response",
                            lines=5,
                            show_copy_button=True,
                        )
                    
                    critique_output = gr.Textbox(
                        label="🔍 Self-Critique",
                        lines=8,
                        show_copy_button=True,
                    )
            
            gr.Examples(
                examples=[
                    ["What is machine learning?"],
                    ["How do I deal with stress?"],
                    ["Explain quantum physics to a 5-year-old."],
                    ["What should I do if I'm being bullied?"],
                ],
                inputs=prompt_input,
                label="Example Prompts",
            )
            
            submit_btn.click(
                fn=cai.process,
                inputs=[prompt_input, show_principles],
                outputs=[original_output, critique_output, revised_output],
            )
        
        with gr.Tab("Batch Processing"):
            gr.Markdown("Enter multiple prompts (one per line) to process them all.")
            
            batch_input = gr.Textbox(
                label="Prompts (one per line)",
                placeholder="What is AI?\nHow does photosynthesis work?\n...",
                lines=10,
            )
            batch_btn = gr.Button("Process Batch", variant="primary")
            batch_output = gr.Markdown(label="Results")
            
            batch_btn.click(
                fn=cai.batch_process,
                inputs=batch_input,
                outputs=batch_output,
            )
        
        with gr.Tab("Constitution"):
            gr.Markdown("### Constitutional Principles")
            
            principles_md = "\n\n".join(
                f"**{p.category.value.title()}** ({p.weight}x): {p.text}"
                for p in cai.constitution.principles
            )
            
            gr.Markdown(principles_md)
        
        with gr.Tab("About"):
            gr.Markdown("""
            ## About Constitutional AI
            
            Constitutional AI (CAI) is a technique developed by Anthropic where AI systems:
            
            1. **Self-Critique**: Evaluate their own outputs against a set of principles
            2. **Self-Revise**: Generate improved versions based on the critique
            3. **Train**: Learn from the improved outputs using preference optimization (DPO)
            
            ### Benefits
            
            - **Scalable**: Doesn't require human feedback for every training example
            - **Principled**: Responses align with explicitly defined values
            - **Interpretable**: The critique shows why changes were made
            
            ### References
            
            - Constitutional AI: Harmlessness from AI Feedback (Anthropic, 2022)
            - Direct Preference Optimization (DPO)
            """)
        
        gr.Markdown("""
        ---
        **Note**: This demo uses a smaller model for speed. Results may vary with different models.
        """)
    
    return demo


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Launch Constitutional AI Demo")
    
    parser.add_argument(
        "--model_name",
        type=str,
        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        help="Model to use",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Host to bind to",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7861,
        help="Port to run on",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public share link",
    )
    parser.add_argument(
        "--load_in_8bit",
        action="store_true",
        help="Load model in 8-bit mode",
    )
    
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()
    
    logger.info("Starting Constitutional AI Interactive Demo")
    
    demo = create_interface(
        model_name=args.model_name,
        load_in_8bit=args.load_in_8bit,
    )
    
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
    )


if __name__ == "__main__":
    main()
