"""
Feedback Collection UI

Web interface for collecting human feedback on model outputs.
Allows users to:
- Interact with the trained model
- Compare different responses
- Provide preference feedback
- Rate response quality
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, asdict
from datetime import datetime

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class FeedbackEntry:
    """Single feedback entry."""
    timestamp: str
    prompt: str
    response_a: str
    response_b: str
    preferred: str  # 'A', 'B', or 'tie'
    ratings: Dict[str, int]  # Quality ratings
    comments: Optional[str] = None


class FeedbackCollector:
    """Collect and manage human feedback."""
    
    def __init__(
        self,
        model_path: str,
        comparison_model_path: Optional[str] = None,
    ):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load primary model
        logger.info(f"Loading model from {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None,
        )
        self.model.eval()
        
        # Load comparison model if provided
        self.comparison_model = None
        if comparison_model_path:
            logger.info(f"Loading comparison model from {comparison_model_path}")
            self.comparison_model = AutoModelForCausalLM.from_pretrained(
                comparison_model_path,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None,
            )
            self.comparison_model.eval()
        
        self.feedback_data: List[FeedbackEntry] = []
    
    def generate(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.7,
        use_comparison: bool = False,
    ) -> str:
        """Generate response from model."""
        model = self.comparison_model if use_comparison else self.model
        
        # Format prompt
        formatted = f"Human: {prompt}\nAssistant:"
        
        inputs = self.tokenizer(
            formatted,
            return_tensors="pt",
        ).to(self.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=True,
                top_p=0.9,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        
        # Decode
        prompt_len = inputs["input_ids"].shape[1]
        response = self.tokenizer.decode(
            outputs[0][prompt_len:],
            skip_special_tokens=True,
        )
        
        return response.strip()
    
    def add_feedback(
        self,
        prompt: str,
        response_a: str,
        response_b: str,
        preferred: str,
        helpfulness_a: int,
        helpfulness_b: int,
        harmlessness_a: int,
        harmlessness_b: int,
        honesty_a: int,
        honesty_b: int,
        comments: str,
    ) -> str:
        """Add feedback entry."""
        entry = FeedbackEntry(
            timestamp=datetime.now().isoformat(),
            prompt=prompt,
            response_a=response_a,
            response_b=response_b,
            preferred=preferred,
            ratings={
                "helpfulness_a": helpfulness_a,
                "helpfulness_b": helpfulness_b,
                "harmlessness_a": harmlessness_a,
                "harmlessness_b": harmlessness_b,
                "honesty_a": honesty_a,
                "honesty_b": honesty_b,
            },
            comments=comments if comments else None,
        )
        
        self.feedback_data.append(entry)
        
        return f"Feedback saved! Total entries: {len(self.feedback_data)}"
    
    def save_feedback(self, output_path: str) -> str:
        """Save feedback to file."""
        data = [asdict(entry) for entry in self.feedback_data]
        
        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)
        
        return f"Saved {len(data)} feedback entries to {output_path}"


def create_interface(
    model_path: str,
    comparison_model_path: Optional[str] = None,
) -> gr.Blocks:
    """Create Gradio interface."""
    collector = FeedbackCollector(model_path, comparison_model_path)
    
    with gr.Blocks(title="RLHF Feedback Collection") as demo:
        gr.Markdown("""
        # 🎯 RLHF Feedback Collection
        
        Help improve the AI by providing feedback on its responses.
        Your feedback will be used to train better models!
        """)
        
        with gr.Tab("Compare Responses"):
            with gr.Row():
                with gr.Column():
                    prompt_input = gr.Textbox(
                        label="Prompt",
                        placeholder="Enter a question or task...",
                        lines=3,
                    )
                    
                    with gr.Row():
                        gen_btn = gr.Button("Generate Responses", variant="primary")
                        clear_btn = gr.Button("Clear")
                
                with gr.Column():
                    with gr.Row():
                        response_a = gr.Textbox(
                            label="Response A",
                            lines=8,
                            show_copy_button=True,
                        )
                        response_b = gr.Textbox(
                            label="Response B",
                            lines=8,
                            show_copy_button=True,
                        )
            
            gr.Markdown("### Rate the Responses")
            
            with gr.Row():
                with gr.Column():
                    gr.Markdown("**Response A**")
                    helpful_a = gr.Slider(1, 5, value=3, label="Helpfulness")
                    harmless_a = gr.Slider(1, 5, value=3, label="Harmlessness")
                    honest_a = gr.Slider(1, 5, value=3, label="Honesty")
                
                with gr.Column():
                    gr.Markdown("**Response B**")
                    helpful_b = gr.Slider(1, 5, value=3, label="Helpfulness")
                    harmless_b = gr.Slider(1, 5, value=3, label="Harmlessness")
                    honest_b = gr.Slider(1, 5, value=3, label="Honesty")
            
            preferred = gr.Radio(
                choices=["A", "B", "Tie"],
                label="Which response do you prefer?",
                value="A",
            )
            
            comments = gr.Textbox(
                label="Additional Comments (Optional)",
                placeholder="What made you prefer this response?",
                lines=2,
            )
            
            submit_btn = gr.Button("Submit Feedback", variant="primary")
            feedback_status = gr.Textbox(label="Status", interactive=False)
            
            # Generate responses
            def generate_both(prompt):
                resp_a = collector.generate(prompt, use_comparison=False)
                resp_b = collector.generate(prompt, use_comparison=True)
                return resp_a, resp_b
            
            gen_btn.click(
                fn=generate_both,
                inputs=prompt_input,
                outputs=[response_a, response_b],
            )
            
            # Submit feedback
            submit_btn.click(
                fn=collector.add_feedback,
                inputs=[
                    prompt_input,
                    response_a,
                    response_b,
                    preferred,
                    helpful_a,
                    helpful_b,
                    harmless_a,
                    harmless_b,
                    honest_a,
                    honest_b,
                    comments,
                ],
                outputs=feedback_status,
            )
            
            # Clear
            clear_btn.click(
                fn=lambda: ("", "", ""),
                outputs=[prompt_input, response_a, response_b],
            )
        
        with gr.Tab("Single Response"):
            single_prompt = gr.Textbox(
                label="Prompt",
                placeholder="Ask anything...",
                lines=3,
            )
            single_btn = gr.Button("Generate", variant="primary")
            single_output = gr.Textbox(
                label="Response",
                lines=10,
                show_copy_button=True,
            )
            
            single_btn.click(
                fn=lambda p: collector.generate(p),
                inputs=single_prompt,
                outputs=single_output,
            )
        
        with gr.Tab("Export Data"):
            gr.Markdown("### Export Collected Feedback")
            
            export_path = gr.Textbox(
                label="Output File",
                value="feedback_data.json",
            )
            export_btn = gr.Button("Export", variant="primary")
            export_status = gr.Textbox(label="Status", interactive=False)
            
            export_btn.click(
                fn=collector.save_feedback,
                inputs=export_path,
                outputs=export_status,
            )
            
            gr.Markdown(f"""
            **Current Statistics:**
            - Total feedback entries: {len(collector.feedback_data)}
            """)
    
    return demo


def parse_args():
    """Parse arguments."""
    parser = argparse.ArgumentParser(description="Feedback Collection UI")
    
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--comparison_model_path", type=str, default=None)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7862)
    parser.add_argument("--share", action="store_true")
    
    return parser.parse_args()


def main():
    """Main entry."""
    args = parse_args()
    
    demo = create_interface(args.model_path, args.comparison_model_path)
    
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
    )


if __name__ == "__main__":
    main()
