"""
SatQuery AI - PaliGemma-3B Remote Sensing VQA Fine-Tuning Pipeline
Using 4-bit QLoRA (BitsAndBytes) on Hugging Face PEFT/Transformers
Optimized for 15GB T4 GPU (Google Colab free tier).
"""

import os
import argparse
import logging
from dataclasses import dataclass
from typing import Dict, Any, List, Optional
from PIL import Image, ImageDraw

import torch
from torch.utils.data import Dataset
from transformers import (
    PaliGemmaProcessor,
    PaliGemmaForConditionalGeneration,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("paligemma_rsvqa_trainer")

# ============================================================================
# 1. DATASET DEFINITION & REMOTE SENSING VQA LOADER
# ============================================================================

def create_synthetic_rsvqa_samples() -> List[Dict[str, Any]]:
    """Generates synthetic Remote-Sensing VQA pairs modeled after VRSBench/RSVQA."""
    samples = []
    
    # 1. Airport Scene
    img_airport = Image.new("RGB", (448, 448), color=(35, 45, 60))
    draw = ImageDraw.Draw(img_airport)
    draw.rectangle([100, 180, 350, 220], fill=(80, 85, 95)) # Runway
    draw.rectangle([50, 50, 120, 120], fill=(120, 130, 145)) # Terminal
    
    samples.append({
        "image": img_airport,
        "question": "What is the primary infrastructure visible in the center of the satellite image?",
        "answer": "An airport runway strip with adjacent terminal facilities.",
    })
    samples.append({
        "image": img_airport,
        "question": "Is there an airport runway present in this scene?",
        "answer": "Yes, a paved runway is clearly visible in the central area.",
    })

    # 2. Coastal / Water Body Scene
    img_water = Image.new("RGB", (448, 448), color=(20, 75, 50)) # Forest/land
    draw_w = ImageDraw.Draw(img_water)
    draw_w.polygon([(0, 200), (200, 150), (448, 300), (448, 448), (0, 448)], fill=(15, 35, 80)) # Water body
    
    samples.append({
        "image": img_water,
        "question": "What land cover type dominates the southern half of the satellite tile?",
        "answer": "A large coastal water body with low spectral reflectance.",
    })
    samples.append({
        "image": img_water,
        "question": "Is there a water reservoir or shoreline present?",
        "answer": "Yes, a prominent shoreline separates the northern vegetation from the southern water body.",
    })

    # 3. Urban Development Scene
    img_urban = Image.new("RGB", (448, 448), color=(60, 65, 70))
    draw_u = ImageDraw.Draw(img_urban)
    for x in range(50, 400, 60):
        for y in range(50, 400, 60):
            draw_u.rectangle([x, y, x + 40, y + 40], fill=(180, 190, 200)) # Buildings
            
    samples.append({
        "image": img_urban,
        "question": "Describe the density of built-up structures in this scene.",
        "answer": "High-density residential and commercial urban grid layout with dense building footprints.",
    })
    samples.append({
        "image": img_urban,
        "question": "Has urban construction expanded across the grid?",
        "answer": "Yes, dense built-up structures are uniformly distributed across the tile.",
    })

    return samples

class RemoteSensingVQADataset(Dataset):
    """
    Dataset class formatting Remote-Sensing VQA pairs:
    Prefix formatted as: '<image> Answer the question: {question}'
    Target formatted as: '{answer}'
    """
    def __init__(self, samples: List[Dict[str, Any]], processor: PaliGemmaProcessor):
        self.samples = samples
        self.processor = processor

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.samples[idx]
        image = item["image"].convert("RGB")
        question = item["question"]
        answer = item["answer"]
        
        # Standard PaliGemma instruction format
        prompt = f"<image> Answer the question: {question}"
        
        return {
            "image": image,
            "prompt": prompt,
            "target": answer,
        }

@dataclass
class PaliGemmaDataCollator:
    """
    Custom collator that tokenizes text and processes images using PaliGemmaProcessor,
    masking prompt input tokens with -100 in labels so loss is only computed on the answer.
    """
    processor: PaliGemmaProcessor

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        images = [item["image"] for item in batch]
        prompts = [item["prompt"] for item in batch]
        targets = [item["target"] for item in batch]

        # Process inputs (images + prompts with target suffix)
        inputs = self.processor(
            images=images,
            text=prompts,
            suffix=targets,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )

        labels = inputs["input_ids"].clone()
        
        # Tokenize only prompts to find prefix length for loss masking
        prompt_tokens = self.processor.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )
        
        # Mask prompt and padding tokens with -100
        for i, p_len in enumerate(prompt_tokens["attention_mask"].sum(dim=1)):
            labels[i, :p_len] = -100
            
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        inputs["labels"] = labels
        return inputs

# ============================================================================
# 2. TRAINING PIPELINE
# ============================================================================

def train(
    model_id: str = "google/paligemma-3b-pt-448",
    output_dir: str = "./paligemma_rsvqa_lora",
    epochs: int = 3,
    batch_size: int = 2,
    gradient_accumulation_steps: int = 8,
    lr: float = 2e-4,
):
    logger.info(f"Initializing PaliGemma 4-bit QLoRA fine-tuning for model: {model_id}")
    
    # 1. 4-bit Quantization Configuration (QLoRA)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    # 2. Load Processor and 4-bit Base Model
    processor = PaliGemmaProcessor.from_pretrained(model_id)
    model = PaliGemmaForConditionalGeneration.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )

    # Prepare model for k-bit training (freeze base weights)
    model = prepare_model_for_kbit_training(model)

    # 3. LoRA Configuration targeting Attention Projections
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 4. Load Dataset
    raw_samples = create_synthetic_rsvqa_samples()
    # Duplicate samples for training demonstration
    train_samples = raw_samples * 10
    val_samples = raw_samples * 2
    
    train_dataset = RemoteSensingVQADataset(train_samples, processor)
    val_dataset = RemoteSensingVQADataset(val_samples, processor)
    collator = PaliGemmaDataCollator(processor=processor)

    # 5. Training Arguments (T4 Colab Memory Budget < 6GB VRAM)
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=5,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        optim="paged_adamw_8bit",
        report_to="none",
        dataloader_num_workers=0,
    )

    # 6. Initialize Trainer & Train
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collator,
    )

    logger.info("Starting model training...")
    trainer.train()

    # 7. Save LoRA Adapter & Processor
    logger.info(f"Saving fine-tuned LoRA adapter to {output_dir}")
    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    logger.info("Training complete and adapter successfully saved!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PaliGemma-3B Remote Sensing VQA Fine-Tuning")
    parser.add_argument("--model_id", type=str, default="google/paligemma-3b-pt-448")
    parser.add_argument("--output_dir", type=str, default="./paligemma_rsvqa_lora")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()

    train(
        model_id=args.model_id,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )
