"""
SatQuery AI - Qwen2-VL-2B-Instruct Remote Sensing VQA Inference API
Gradio App designed for Hugging Face Spaces & SatQuery FastAPI Backend Integration.
"""

import os
import torch
from PIL import Image
import gradio as gr
from transformers import (
    Qwen2VLForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig,
)
from peft import PeftModel

MODEL_ID = os.getenv("BASE_MODEL_ID", "Qwen/Qwen2-VL-2B-Instruct")
ADAPTER_PATH = os.getenv("ADAPTER_PATH", "./qwen2_vl_rsvqa_lora")

print(f"Loading base model: {MODEL_ID} and adapter: {ADAPTER_PATH}")

device = "cuda" if torch.cuda.is_available() else "cpu"

# 4-bit Quantization Config for T4 GPU Hugging Face Space
if device == "cuda":
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
    )
else:
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float32,
    )

# Load PEFT LoRA adapter if present
if os.path.exists(ADAPTER_PATH):
    try:
        model = PeftModel.from_pretrained(model, ADAPTER_PATH)
        print("Successfully loaded fine-tuned Qwen2-VL LoRA adapter weights!")
    except Exception as e:
        print(f"Loading adapter fallback (using base model): {e}")

processor = AutoProcessor.from_pretrained(MODEL_ID)
model.eval()

def predict_vqa(image: Image.Image, question: str) -> str:
    """Inference function processing satellite image and question."""
    if image is None:
        return "Please upload or provide a satellite image."
    if not question or not question.strip():
        question = "Describe the primary geographic and structural features in this satellite image."

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image.convert("RGB")},
                {"type": "text", "text": question.strip()},
            ],
        }
    ]
    
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(
        text=[text],
        images=[image.convert("RGB")],
        return_tensors="pt",
    ).to(device)

    # Generate response
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
        )
        
    # Decode output
    output_text = processor.batch_decode(
        generated_ids[:, inputs.input_ids.shape[1]:],
        skip_special_tokens=True,
    )[0].strip()

    return output_text

# Define Gradio Interface & API Endpoints
demo = gr.Interface(
    fn=predict_vqa,
    inputs=[
        gr.Image(type="pil", label="Satellite Raster Image"),
        gr.Textbox(
            label="Remote Sensing VQA Question",
            placeholder="e.g., What is the primary infrastructure? Is there a water body?",
            value="Describe the land cover and visible infrastructure in this satellite tile.",
        ),
    ],
    outputs=gr.Textbox(label="Fine-Tuned Qwen2-VL Answer", lines=4),
    title="🛰️ SatQuery AI - Fine-Tuned Qwen2-VL Remote Sensing VQA",
    description="Fine-tuned Qwen2-VL-2B-Instruct model (4-bit QLoRA) on VRSBench/RSVQA datasets for satellite image intelligence.",
    api_name="predict",
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
