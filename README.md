# 🏛️ Cultural Heritage Vision-Language Model

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Transformers-4.37+-orange.svg)](https://huggingface.co/docs/transformers)
[![LoRA](https://img.shields.io/badge/LoRA-PEFT-green.svg)](https://huggingface.co/docs/peft)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](http://makeapullrequest.com)

> **Fine-tuned Qwen2-VL-2B with LoRA for museum-grade, multilingual cultural heritage artifact descriptions**

---

## 🌟 Overview

This project fine-tunes **Qwen2-VL-2B**, a state-of-the-art vision-language model, using **LoRA** (Low-Rank Adaptation) to generate **museum-grade, multilingual descriptions** of cultural heritage artifacts. The model analyzes visual elements and produces structured, professional descriptions suitable for museum catalogs, accessibility tools, and educational resources.

### 🎯 Why This Matters

| Challenge | Solution |
|-----------|----------|
| 📝 Manual artifact documentation is time-consuming | Automated description generation |
| 🌐 Museums need multilingual content | Built-in support for 4+ languages |
| ♿ Accessibility for blind visitors | Rich visual descriptions |
| 📊 Consistent cataloging standards | Structured, museum-grade language |
| 🔬 Research documentation | Quick, standardized artifact analysis |

---

## 🏗️ System Architecture

### High-Level Architecture
┌─────────────────────────────────────────────────────────────────────────────────┐
│ CULTURAL HERITAGE VLM SYSTEM │
├─────────────────────────────────────────────────────────────────────────────────┤
│ │
│ ┌──────────────────┐ ┌──────────────────────────────────────────────────┐ │
│ │ INPUT LAYER │ │ PROCESSING PIPELINE │ │
│ │ │ │ │ │
│ │ ┌────────────┐ │ │ ┌─────────────┐ ┌──────────────────────┐ │ │
│ │ │ Image │──┼────┼─▶│ Vision │ │ Qwen2-VL Model │ │ │
│ │ │ (512x512) │ │ │ │ Encoder │───▶│ (2B Parameters) │ │ │
│ │ └────────────┘ │ │ └─────────────┘ │ │ │ │
│ │ │ │ │ ┌────────────────┐ │ │ │
│ │ ┌────────────┐ │ │ │ │ LoRA Adapter │ │ │ │
│ │ │ Prompt │──┼────┼────────────────────▶│ │ (745K params) │ │ │ │
│ │ │ (Text) │ │ │ │ └────────────────┘ │ │ │
│ │ └────────────┘ │ │ │ │ │ │
│ │ │ │ │ ┌────────────────┐ │ │ │
│ │ ┌────────────┐ │ │ │ │ Multilingual │ │ │ │
│ │ │ Language │──┼────┼────────────────────▶│ │ Decoder │──┼───┼──▶
│ │ │ Selector │ │ │ │ └────────────────┘ │ │ │
│ │ └────────────┘ │ │ └──────────────────────┘ │ │
│ └──────────────────┘ └──────────────────────────────────────────────────┘ │
│ │
│ ┌──────────────────────────────────────────────────────────────────────────┐ │
│ │ OUTPUT LAYER │ │
│ │ │ │
│ │ ┌──────────────────────────────────────────────────────────────────┐ │ │
│ │ │ Museum-Grade Multilingual Description │ │ │
│ │ │ │ │ │
│ │ │ 📝 Visual Elements: ... │ │ │
│ │ │ 🏗️ Materials: ... │ │ │
│ │ │ 🎨 Craftsmanship: ... │ │ │
│ │ │ 🌍 Cultural Significance: ... │ │ │
│ │ └──────────────────────────────────────────────────────────────────┘ │ │
│ └──────────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────────┘

text

### Model Architecture
┌─────────────────────────────────────────────────────────────────────────────────┐
│ QWEN2-VL MODEL ARCHITECTURE │
├─────────────────────────────────────────────────────────────────────────────────┤
│ │
│ ┌─────────────────────────────────────────────────────────────────────────┐ │
│ │ VISION ENCODER │ │
│ │ ┌─────────────┐ ┌─────────────┐ ┌───────────────────────────────┐ │ │
│ │ │ Vision │ │ Vision │ │ Vision Transformer │ │ │
│ │ │ Transformer│──▶ Encoder │──▶ Layers (32 blocks) │ │ │
│ │ │ (ViT) │ │ (Project) │ │ - Self-Attention │ │ │
│ │ └─────────────┘ └─────────────┘ │ - Feed-Forward │ │ │
│ │ │ - Layer Norm │ │ │
│ │ └───────────────────────────────┘ │ │
│ └─────────────────────────────────────────────────────────────────────────┘ │
│ │ │
│ ▼ │
│ ┌─────────────────────────────────────────────────────────────────────────┐ │
│ │ TEXT ENCODER (Qwen2) │ │
│ │ ┌─────────────┐ ┌─────────────┐ ┌───────────────────────────────┐ │ │
│ │ │ Tokenizer │ │ Embedding │ │ Transformer Layers │ │ │
│ │ │ (BPE) │──▶ Layer │──▶ (32 blocks) │ │ │
│ │ │ 151K vocab│ │ 1536 dim │ │ - Multi-Head Attention │ │ │
│ │ └─────────────┘ └─────────────┘ │ - Feed-Forward │ │ │
│ │ │ - Layer Norm │ │ │
│ │ └───────────────────────────────┘ │ │
│ └─────────────────────────────────────────────────────────────────────────┘ │
│ │ │
│ ▼ │
│ ┌─────────────────────────────────────────────────────────────────────────┐ │
│ │ MULTIMODAL FUSION │ │
│ │ ┌─────────────────────────────────────────────────────────────────┐ │ │
│ │ │ Cross-Attention Layer │ │ │
│ │ │ - Vision features fused with text features │ │ │
│ │ │ - Joint representation learning │ │ │
│ │ └─────────────────────────────────────────────────────────────────┘ │ │
│ └─────────────────────────────────────────────────────────────────────────┘ │
│ │ │
│ ▼ │
│ ┌─────────────────────────────────────────────────────────────────────────┐ │
│ │ LORA ADAPTERS (Fine-Tuning) │ │
│ │ ┌─────────────────────────────────────────────────────────────────┐ │ │
│ │ │ Target Modules: q_proj, v_proj, k_proj │ │ │
│ │ │ - Rank: 4 │ │ │
│ │ │ - Alpha: 16 │ │ │
│ │ │ - Dropout: 0.05 │ │ │
│ │ │ - Trainable: 745,472 params (0.03%) │ │ │
│ │ └─────────────────────────────────────────────────────────────────┘ │ │
│ └─────────────────────────────────────────────────────────────────────────┘ │
│ │ │
│ ▼ │
│ ┌─────────────────────────────────────────────────────────────────────────┐ │
│ │ OUTPUT GENERATION │ │
│ │ ┌─────────────────────────────────────────────────────────────────┐ │ │
│ │ │ Autoregressive Decoding │ │ │
│ │ │ - Temperature: 0.8 │ │ │
│ │ │ - Top-p: 0.9 │ │ │
│ │ │ - Max tokens: 256-512 │ │ │
│ │ │ - Repetition Penalty: 1.05 │ │ │
│ │ └─────────────────────────────────────────────────────────────────┘ │ │
│ └─────────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────────┘

text

### Data Flow Diagram
┌─────────────────────────────────────────────────────────────────────────────────┐
│ DATA FLOW DIAGRAM │
├─────────────────────────────────────────────────────────────────────────────────┤
│ │
│ ┌──────────────────────────────────────────────────────────────────────────┐ │
│ │ 1. DATA PREPARATION │ │
│ │ │ │
│ │ ┌──────────────┐ ┌──────────────┐ ┌──────────────────────────┐ │ │
│ │ │ Raw Images │────▶│ Annotation │────▶│ LLaVA Format JSON │ │ │
│ │ │ (Artifacts) │ │ (Metadata) │ │ (Conversations) │ │ │
│ │ └──────────────┘ └──────────────┘ └──────────────────────────┘ │ │
│ └──────────────────────────────────────────────────────────────────────────┘ │
│ │ │
│ ▼ │
│ ┌──────────────────────────────────────────────────────────────────────────┐ │
│ │ 2. TRAINING │ │
│ │ │ │
│ │ ┌──────────────┐ ┌──────────────┐ ┌──────────────────────────┐ │ │
│ │ │ Load Model │────▶│ Apply LoRA │────▶│ Fine-tune on Dataset │ │ │
│ │ │ (Qwen2-VL) │ │ (PEFT) │ │ (Cultural Heritage) │ │ │
│ │ └──────────────┘ └──────────────┘ └──────────────────────────┘ │ │
│ │ │ │
│ │ ┌──────────────┐ ┌──────────────┐ ┌──────────────────────────┐ │ │
│ │ │ Merge LoRA │────▶│ Save Model │────▶│ Export for Inference │ │ │
│ │ │ Weights │ │ (Merged) │ │ (Ready to Use) │ │ │
│ │ └──────────────┘ └──────────────┘ └──────────────────────────┘ │ │
│ └──────────────────────────────────────────────────────────────────────────┘ │
│ │ │
│ ▼ │
│ ┌──────────────────────────────────────────────────────────────────────────┐ │
│ │ 3. INFERENCE │ │
│ │ │ │
│ │ ┌──────────────┐ ┌──────────────┐ ┌──────────────────────────┐ │ │
│ │ │ Input Image │────▶│ Process │────▶│ Generate Description │ │ │
│ │ │ (Artifact) │ │ (Processor) │ │ (Model Inference) │ │ │
│ │ └──────────────┘ └──────────────┘ └──────────────────────────┘ │ │
│ │ │ │
│ │ ┌──────────────┐ ┌──────────────┐ ┌──────────────────────────┐ │ │
│ │ │ Structured │────▶│ Display │────▶│ Museum-Grade │ │ │
│ │ │ Output │ │ Results │ │ Description │ │ │
│ │ └──────────────┘ └──────────────┘ └──────────────────────────┘ │ │
│ └──────────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────────┘

text

### Technology Stack
┌─────────────────────────────────────────────────────────────────────────────────┐
│ TECHNOLOGY STACK │
├─────────────────────────────────────────────────────────────────────────────────┤
│ │
│ ┌─────────────────────────────────────────────────────────────────────────┐ │
│ │ FRAMEWORKS & LIBRARIES │ │
│ │ │ │
│ │ ┌──────────────────────┐ ┌──────────────────────────────────────────┐ │ │
│ │ │ PyTorch 2.0+ │ │ Transformers 4.37+ │ │ │
│ │ │ - Deep Learning │ │ - Model Loading │ │ │
│ │ │ - GPU Acceleration │ │ - Training Pipeline │ │ │
│ │ └──────────────────────┘ └──────────────────────────────────────────┘ │ │
│ │ │ │
│ │ ┌──────────────────────┐ ┌──────────────────────────────────────────┐ │ │
│ │ │ PEFT (LoRA) │ │ Accelerate │ │ │
│ │ │ - Parameter-Efficient│ │ - Multi-GPU Training │ │ │
│ │ │ - Fine-Tuning │ │ - Mixed Precision │ │ │
│ │ └──────────────────────┘ └──────────────────────────────────────────┘ │ │
│ │ │ │
│ │ ┌──────────────────────┐ ┌──────────────────────────────────────────┐ │ │
│ │ │ BitsAndBytes │ │ Datasets │ │ │
│ │ │ - QLoRA Quantization│ │ - Data Loading │ │ │
│ │ │ - 4-bit Training │ │ - Preprocessing │ │ │
│ │ └──────────────────────┘ └──────────────────────────────────────────┘ │ │
│ └─────────────────────────────────────────────────────────────────────────┘ │
│ │
│ ┌─────────────────────────────────────────────────────────────────────────┐ │
│ │ MODEL COMPONENTS │ │
│ │ │ │
│ │ ┌──────────────────────┐ ┌──────────────────────────────────────────┐ │ │
│ │ │ Base Model │ │ Fine-Tuned Model │ │ │
│ │ │ Qwen/Qwen2-VL-2B │ │ Cultural Heritage VLM │ │ │
│ │ │ - 2.2B Params │ │ - 745K Trainable Params │ │ │
│ │ │ - Vision-Language │ │ - LoRA Adapted │ │ │
│ │ └──────────────────────┘ └──────────────────────────────────────────┘ │ │
│ └─────────────────────────────────────────────────────────────────────────┘ │
│ │
│ ┌─────────────────────────────────────────────────────────────────────────┐ │
│ │ DEPLOYMENT │ │
│ │ │ │
│ │ ┌──────────────────────┐ ┌──────────────────────────────────────────┐ │ │
│ │ │ CLI │ │ Web Interface │ │ │
│ │ │ - Inference Script │ │ - Gradio App │ │ │
│ │ │ - Training Script │ │ - Interactive Demo │ │ │
│ │ └──────────────────────┘ └──────────────────────────────────────────┘ │ │
│ └─────────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────────┘

text

---

## ✨ Key Features

### 🖼️ Vision Understanding
- **Composition Analysis**: Shape, layout, symmetry, spatial relationships
- **Material Recognition**: Visible materials (metal, wood, ceramic, jade, textile)
- **Color Analysis**: Color schemes, patina, glazes, pigments
- **Craftsmanship Assessment**: Detail, precision, manufacturing techniques
- **Style Identification**: Artistic style, period characteristics, cultural influences

### 🏛️ Museum-Grade Language
- **Structured Output**: Organized by visual elements, materials, craftsmanship, cultural significance
- **Professional Terminology**: Museum-quality vocabulary and phrasing
- **Factual Accuracy**: Based on visible features, not hallucinated
- **Accessible Language**: Clear descriptions suitable for general audiences

### 🌍 Multilingual Support
| Language | Code | Status |
|----------|------|--------|
| 🇺🇸 English | `en` | ✅ Full Support |
| 🇰🇷 Korean | `ko` | ✅ Full Support |
| 🇨🇳 Chinese | `zh` | ✅ Full Support |
| 🇯🇵 Japanese | `ja` | ✅ Full Support |

### ⚡ Efficient Training
- **LoRA Fine-Tuning**: Only 0.03% trainable parameters (~745K)
- **QLoRA Quantization**: 4-bit quantization for memory efficiency
- **Gradient Checkpointing**: Reduced memory usage during training
- **CPU Training**: Works on CPU (GPU optional but faster)

---

## 🎬 Demo

### Web Interface (Gradio)

```bash
# Install Gradio
pip install gradio

# Launch the web interface
python app.py

# Open http://localhost:7860 in your browser
