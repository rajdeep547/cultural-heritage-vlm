# 🏛️ Cultural Heritage Vision-Language Model

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Transformers-4.37+-orange.svg)](https://huggingface.co/docs/transformers)
[![LoRA](https://img.shields.io/badge/LoRA-PEFT-green.svg)](https://huggingface.co/docs/peft)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](http://makeapullrequest.com)

> **Fine-tuned Qwen2-VL-2B with LoRA for museum-grade, multilingual cultural heritage artifact descriptions**

## 📌 Table of Contents
- [Overview](#-overview)
- [Key Features](#-key-features)
- [Demo](#-demo)
- [Technical Architecture](#-technical-architecture)
- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [Dataset](#-dataset)
- [Training](#-training)
- [Inference](#-inference)
- [Model Performance](#-model-performance)
- [Project Structure](#-project-structure)
- [Use Cases](#-use-cases)
- [Future Improvements](#-future-improvements)
- [Contributing](#-contributing)
- [License](#-license)
- [Acknowledgments](#-acknowledgments)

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
# Launch the web interface
python app.py

# Open http://localhost:7860 in your browser
