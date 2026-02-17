"""
Gradio Web Interface for DPO Model Inference

Interactive UI for testing DPO-trained models with customizable generation
parameters and comparison features.
"""

import argparse
import json
import logging
from typing import Optional, List, Dict, Any, Tuple
from pathlib import Path

import gradio as gr
import torch

from dpo_model import DPOInference, format_chat_prompt

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global model cache
_model_cache: Dict[str, DPOInference] = {}


def load_model(model_path: str, base_model: Optional[str] = None) -> DPOInference:
    """Load or retrieve model from cache.
    
    Args:
        model_path: Path to the model
        base_model: Optional base model name
        
    Returns:
        DPOInference instance
    """
    cache_key = f"{model_path}:{base_model}"
    
    if cache_key not in _model_cache:
        logger.info(f"Loading model from {model_path}")
        model = DPOInference.from_pretrained(
            model_path,
            base_model_name=base_model,
        )
        _model_cache[cache_key] = model
    
    return _model_cache[cache_key]


def generate_response(
    prompt: str,
    system_message: str,
    model_path: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
    base_model: Optional[str] = None,
) -> str:
    """Generate a response using the DPO model.
    
    Args:
        prompt: User input prompt
        system_message: System instruction
        model_path: Path to the model
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        top_p: Nucleus sampling parameter
        top_k: Top-k sampling parameter
        repetition_penalty: Repetition penalty
        base_model: Optional base model name
        
    Returns:
        Generated response
    """
    try:
        model = load_model(model_path, base_model)
        
        # Format prompt
        if system_message.strip():
            formatted_prompt = format_chat_prompt(prompt, system_message)
        else:
            formatted_prompt = f"Human: {prompt}\nAssistant:"
        
        # Generate
        response = model.generate(
            prompt=formatted_prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
        )
        
        return response.strip()
    
    except Exception as e:
        logger.error(f"Generation error: {e}")
        return f"Error: {str(e)}"


def compare_models(
    prompt: str,
    system_message: str,
    model_a_path: str,
    model_b_path: str,
    max_new_tokens: int,
    temperature: float,
    base_model_a: Optional[str] = None,
    base_model_b: Optional[str] = None,
) -> Tuple[str, str]:
    """Compare outputs from two models side-by-side.
    
    Args:
        prompt: User input
        system_message: System message
        model_a_path: Path to first model
        model_b_path: Path to second model
        max_new_tokens: Max tokens
        temperature: Temperature
        base_model_a: Base model for A
        base_model_b: Base model for B
        
    Returns:
        Tuple of (model_a_response, model_b_response)
    """
    try:
        # Format prompt
        if system_message.strip():
            formatted_prompt = format_chat_prompt(prompt, system_message)
        else:
            formatted_prompt = f"Human: {prompt}\nAssistant:"
        
        # Load models
        model_a = load_model(model_a_path, base_model_a)
        model_b = load_model(model_b_path, base_model_b)
        
        # Generate from both
        response_a = model_a.generate(
            formatted_prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        response_b = model_b.generate(
            formatted_prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        
        return response_a.strip(), response_b.strip()
    
    except Exception as e:
        logger.error(f"Comparison error: {e}")
        return f"Error: {str(e)}", f"Error: {str(e)}"


def create_ui(model_path: str, base_model: Optional[str] = None) -> gr.Blocks:
    """Create the Gradio interface.
    
    Args:
        model_path: Default model path
        base_model: Default base model name
        
    Returns:
        Gradio Blocks interface
    """
    with gr.Blocks(title="DPO Model Inference", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # 🎯 DPO Model Inference
            
            Interact with your DPO-trained language model. This interface allows you to:
            - Generate responses with customizable parameters
            - Compare outputs between models
            - Test different system prompts and configurations
            """
        )
        
        with gr.Tab("Single Model"):
            with gr.Row():
                with gr.Column(scale=2):
                    prompt_input = gr.Textbox(
                        label="Prompt",
                        placeholder="Enter your question or prompt here...",
                        lines=4,
                    )
                    system_input = gr.Textbox(
                        label="System Message (Optional)",
                        placeholder="You are a helpful assistant...",
                        lines=2,
                    )
                    
                    with gr.Row():
                        model_path_input = gr.Textbox(
                            label="Model Path",
                            value=model_path,
                        )
                        base_model_input = gr.Textbox(
                            label="Base Model (Optional)",
                            value=base_model or "",
                            placeholder="Auto-detect from config",
                        )
                    
                    generate_btn = gr.Button("Generate", variant="primary")
                
                with gr.Column(scale=3):
                    output_text = gr.Textbox(
                        label="Response",
                        lines=12,
                        show_copy_button=True,
                    )
            
            with gr.Accordion("Advanced Parameters", open=False):
                with gr.Row():
                    max_tokens_slider = gr.Slider(
                        minimum=16,
                        maximum=1024,
                        value=256,
                        step=16,
                        label="Max New Tokens",
                    )
                    temperature_slider = gr.Slider(
                        minimum=0.1,
                        maximum=2.0,
                        value=0.7,
                        step=0.1,
                        label="Temperature",
                    )
                
                with gr.Row():
                    top_p_slider = gr.Slider(
                        minimum=0.1,
                        maximum=1.0,
                        value=0.9,
                        step=0.05,
                        label="Top-p (Nucleus Sampling)",
                    )
                    top_k_slider = gr.Slider(
                        minimum=1,
                        maximum=100,
                        value=50,
                        step=1,
                        label="Top-k",
                    )
                    repetition_slider = gr.Slider(
                        minimum=1.0,
                        maximum=2.0,
                        value=1.0,
                        step=0.1,
                        label="Repetition Penalty",
                    )
            
            # Examples
            gr.Examples(
                examples=[
                    ["What are the benefits of exercise?", "You are a health expert."],
                    ["Explain quantum computing in simple terms.", ""],
                    ["Write a Python function to calculate fibonacci numbers.", ""],
                ],
                inputs=[prompt_input, system_input],
                label="Example Prompts",
            )
            
            generate_btn.click(
                fn=generate_response,
                inputs=[
                    prompt_input,
                    system_input,
                    model_path_input,
                    max_tokens_slider,
                    temperature_slider,
                    top_p_slider,
                    top_k_slider,
                    repetition_slider,
                    base_model_input,
                ],
                outputs=output_text,
            )
        
        with gr.Tab("Model Comparison"):
            with gr.Row():
                with gr.Column():
                    compare_prompt = gr.Textbox(
                        label="Prompt",
                        placeholder="Enter a prompt to compare models...",
                        lines=4,
                    )
                    compare_system = gr.Textbox(
                        label="System Message",
                        placeholder="Optional system message...",
                        lines=2,
                    )
                    
                    with gr.Row():
                        model_a_path = gr.Textbox(
                            label="Model A Path",
                            value=model_path,
                        )
                        model_a_base = gr.Textbox(
                            label="Model A Base (Optional)",
                            value=base_model or "",
                        )
                    
                    with gr.Row():
                        model_b_path = gr.Textbox(
                            label="Model B Path",
                            placeholder="Path to comparison model...",
                        )
                        model_b_base = gr.Textbox(
                            label="Model B Base (Optional)",
                            value=base_model or "",
                        )
                    
                    compare_max_tokens = gr.Slider(
                        minimum=16,
                        maximum=512,
                        value=256,
                        step=16,
                        label="Max Tokens",
                    )
                    compare_temperature = gr.Slider(
                        minimum=0.1,
                        maximum=2.0,
                        value=0.7,
                        step=0.1,
                        label="Temperature",
                    )
                    
                    compare_btn = gr.Button("Compare Models", variant="primary")
                
                with gr.Column():
                    with gr.Row():
                        with gr.Column():
                            gr.Markdown("### Model A")
                            output_a = gr.Textbox(
                                label="",
                                lines=10,
                                show_copy_button=True,
                            )
                        with gr.Column():
                            gr.Markdown("### Model B")
                            output_b = gr.Textbox(
                                label="",
                                lines=10,
                                show_copy_button=True,
                            )
            
            compare_btn.click(
                fn=compare_models,
                inputs=[
                    compare_prompt,
                    compare_system,
                    model_a_path,
                    model_b_path,
                    compare_max_tokens,
                    compare_temperature,
                    model_a_base,
                    model_b_base,
                ],
                outputs=[output_a, output_b],
            )
        
        with gr.Tab("Model Info"):
            gr.Markdown("### Loaded Models")
            model_info = gr.JSON(
                value={"cached_models": list(_model_cache.keys())},
                label="Cached Models",
            )
            
            refresh_btn = gr.Button("Refresh")
            
            def refresh_info():
                return {"cached_models": list(_model_cache.keys())}
            
            refresh_btn.click(fn=refresh_info, outputs=model_info)
        
        gr.Markdown(
            """
            ---
            **Note:** This interface loads models into memory for fast inference. 
            Large models may require significant GPU memory.
            """
        )
    
    return demo


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Launch DPO Model Inference UI")
    
    parser.add_argument(
        "--model_path",
        type=str,
        default="./dpo_output/final",
        help="Path to the DPO-trained model",
    )
    parser.add_argument(
        "--base_model",
        type=str,
        default=None,
        help="Base model name (if not in config)",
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
        default=7860,
        help="Port to run on",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public share link",
    )
    
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    args = parse_args()
    
    logger.info(f"Starting DPO Inference UI")
    logger.info(f"Default model path: {args.model_path}")
    
    # Create UI
    demo = create_ui(args.model_path, args.base_model)
    
    # Launch
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        show_error=True,
    )


if __name__ == "__main__":
    main()
