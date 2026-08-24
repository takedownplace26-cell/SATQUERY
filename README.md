# SatQuery AI - Unified Geospatial Multimodal Intelligence Platform

**SatQuery AI** is an advanced Earth Observation (EO) and Remote Sensing multimodal AI system designed to analyze satellite imagery through natural language queries. It combines an **Agentic Intent Router**, a **Hybrid Vision-Language Model Manager (Gemini 2.5/1.5 Flash + Local Qwen2-VL-7B-Instruct)**, a **Specialist Tool Registry**, and a **Next.js 14 Geospatial Intelligence Dashboard**.

---

## 🌟 Key Architecture & "Best of Both Worlds" Features

```
                                  +---------------------------------------------+
                                  |         Next.js 14 Leaflet Dashboard         |
                                  |  - Split-screen comparison swipe slider      |
                                  |  - Real-time GeoJSON bounding box overlays  |
                                  |  - Auditable Execution Trace display cards  |
                                  |  - Formatted PDF / JSON Intelligence export  |
                                  +----------------------+----------------------+
                                                         | (REST API / Axios)
                                                         v
                                  +---------------------------------------------+
                                  |            FastAPI Backend Engine           |
                                  |           (Modular /api/v1 Router)          |
                                  +----------------------+----------------------+
                                                         |
                                                         v
                                  +---------------------------------------------+
                                  |          Agentic Intent Controller          |
                                  |    - Dynamic multi-intent classification    |
                                  |    - Auditable ExecutionTrace formatting    |
                                  +----------------------+----------------------+
                                                         |
                   +-------------------------------------+-------------------------------------+
                   |                                     |                                     |
                   v                                     v                                     v
+------------------------------------+  +---------------------------------+  +----------------------------------+
|   Text-Guided Grounding Tool       |  |  Cross-Modal Optical-SAR Fusion |  |  Bi-Temporal Change Detection   |
|   - Spatial localization           |  |  - Spectral NDVI + SAR Radar    |  |  - Chronological T1 vs T2 delta  |
|   - GeoJSON Bounding Box & Polygon |  |  - All-weather cloud penetr.    |  |  - Semantic transition categories|
+------------------+-----------------+  +----------------+----------------+  +-----------------+----------------+
                   |                                     |                                     |
                   +-------------------------------------+-------------------------------------+
                                                         |
                                                         v
                                  +---------------------------------------------+
                                  |         Hybrid Model Manager Engine         |
                                  |   - Cloud Multimodal: Gemini 2.5 / 1.5      |
                                  |   - Local Multimodal: Qwen2-VL-7B-Instruct  |
                                  |   - Natural Language Response Synthesizer   |
                                  +---------------------------------------------+
```

1. **Next.js 14 Intelligence Dashboard**:
   - Split-screen swipe comparison slider for bi-temporal acquisitions and Optical+SAR pairs.
   - Interactive Leaflet map with dynamically drawn GeoJSON polygons and bounding boxes.
   - Multi-raster drag-and-drop uploader with real-time modality detection (SAR vs Optical, CRS, pixel resolution).
   - Conversational chat interface with collapsible **Auditable Execution Trace** cards.
   - Intelligence Report generation (downloadable JSON and formatted printable PDF).

2. **Agentic Controller & Intent Routing**:
   - Classifies queries into 4 core remote-sensing tasks:
     - `text_guided_grounding`: Spatial localization and bounding box extraction.
     - `bitemporal_change_detection`: Comparative multi-temporal delta analysis (T1 vs T2).
     - `optical_sar_fusion`: Joint spectral reflectance and microwave radar synthesis.
     - `single_image_vqa`: General scene identification and visual question answering.
   - Outputs strict, auditable `ExecutionTrace` with tool name, input configuration, confidence scores, and rationale.

3. **Hybrid Model Manager**:
   - **Google Gemini 2.5 Flash / 1.5 Flash**: Lightning-fast multimodal vision reasoning and conversational synthesis.
   - **Qwen2-VL-7B-Instruct (4-bit QLoRA / PEFT)**: Standalone offline / self-hosted vision-language inference.

4. **Geospatial Processor**:
   - 2%-98% percentile min-max contrast stretch for SAR and Optical GeoTIFF rasters.
   - Automated co-registration and spatial overlap Intersection-over-Union (IoU) calculator.

---

## 🚀 Quickstart Guide

### Prerequisites
- **Python 3.10+**
- **Node.js 18+ & npm**
- (Optional) **Google Gemini API Key** (set in `.env`)

---

### Backend Setup (FastAPI)

```bash
# 1. Navigate to backend directory
cd backend

# 2. (Optional) Create and activate virtual environment
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

# 3. Install backend dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env and insert your GEMINI_API_KEY if available

# 5. Start FastAPI development server
python -m uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```
Backend API will be accessible at `http://127.0.0.1:8000` with Swagger documentation at `http://127.0.0.1:8000/docs`.

---

### Frontend Setup (Next.js)

```bash
# 1. Navigate to frontend directory
cd frontend

# 2. Install dependencies
npm install

# 3. Start Next.js development server
npm run dev
```
Open `http://localhost:3000` in your browser to access the SatQuery AI dashboard.

---

## 🧪 Testing & Verification

Run the test suite from the project root:

```bash
# Run Agentic Controller routing tests
python -m pytest backend/test_agent_controller.py

# Run Geospatial ingestion & contrast stretch tests
python -m pytest backend/test_geospatial.py

# Run Specialist tools tests
python -m pytest backend/test_specialist_tools.py

# Run Official ISRO/MoES Benchmark Scorecard
python backend/judge_evaluation_benchmark.py
```

---

## 🧠 Fine-Tuning & Model Training (`/training`)

The `/training` folder contains standalone scripts and Google Colab notebooks for training custom Vision-Language models on satellite benchmarks:
- `qwen2_vl_rsvqa_finetuning.ipynb`: 4-bit QLoRA fine-tuning for Qwen2-VL on RSVQA / LEVIR-CC.
- `train_qwen_qlora.py`: Headless training script for local GPU clusters.
- `paligemma_rsvqa_finetuning.ipynb` & `train_paligemma_lora.py`: PaliGemma parameter-efficient fine-tuning.
- `gradio_app.py`: Standalone Gradio demo interface.

---

## 📄 License
MIT License. Developed for SatQuery AI.
