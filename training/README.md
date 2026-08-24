# SatQuery AI - Qwen2-VL-2B-Instruct Remote Sensing VQA Fine-Tuning Pipeline 🛰️

Production-ready pipeline to fine-tune **Qwen/Qwen2-VL-2B-Instruct** on Remote Sensing Vision-Language datasets (**xiang709/VRSBench / RSVQA / BigEarthNet format**) using **4-bit QLoRA (BitsAndBytes + PEFT)**.

---

## 🚀 Quick Links & Files

| File | Description |
| :--- | :--- |
| [`qwen2_vl_rsvqa_finetuning.ipynb`](./qwen2_vl_rsvqa_finetuning.ipynb) | Standalone Google Colab Jupyter Notebook with interactive execution, evaluation, and Gradio Space deployment. |
| [`train_qwen_qlora.py`](./train_qwen_qlora.py) | Standalone CLI Python script for headless training on GPU clusters or local servers. |
| [`gradio_app.py`](./gradio_app.py) | Gradio Web UI & REST API app to deploy as a free Hugging Face Space endpoint. |

---

## ⚡ Hardware & Memory Budget

- **Target Compute**: 1x NVIDIA T4 GPU (15GB VRAM) &mdash; **100% compatible with Google Colab free tier**.
- **Base Model**: `Qwen/Qwen2-VL-2B-Instruct` (2.2B Parameters).
- **Quantization**: 4-bit NF4 (`BitsAndBytesConfig` with double quantization).
- **Peak Training VRAM**: **~5.5 GB** (under batch size 2, gradient accumulation 8).
- **LoRA Target Modules**: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`.

---

## 📊 Multi-Specialist Architecture

SatQuery AI employs task-tailored specialist prompting and inference with Qwen2-VL:

1. **`SINGLE_IMAGE_GROUNDING`**: Extracts normalized bounding boxes `[ymin, xmin, ymax, xmax]` on a 0–1000 scale and projects them to geospatial GeoJSON features.
2. **`CROSS_MODAL_FUSION`**: Ingests Optical multispectral reflectance + SAR microwave backscatter to resolve features through cloud cover.
3. **`BITEMPORAL_CHANGE`**: Ingests chronological T1 (Baseline) and T2 (Post-Event) acquisitions to classify transitions and measure surface modifications.

---

## 🛠️ Step-by-Step Execution

### Option A: Run in Google Colab

1. Open [Google Colab](https://colab.research.google.com/).
2. Select **File > Upload notebook** and upload [`qwen2_vl_rsvqa_finetuning.ipynb`](./qwen2_vl_rsvqa_finetuning.ipynb).
3. Change Runtime: **Runtime > Change runtime type > T4 GPU**.
4. Run all cells (`Ctrl + F9`).

---

### Option B: Run Standalone Python Script

```bash
# 1. Install dependencies
pip install "transformers>=4.45.0" "accelerate>=0.34.0" "qwen-vl-utils>=0.0.8" "peft>=0.12.0" "bitsandbytes>=0.43.0" datasets gradio pillow

# 2. Run fine-tuning script
python training/train_qwen_qlora.py \
    --model_id Qwen/Qwen2-VL-2B-Instruct \
    --output_dir ./qwen2_vl_rsvqa_lora \
    --epochs 3 \
    --batch_size 2 \
    --lr 2e-4
```
