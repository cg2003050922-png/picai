<p align="center">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License">
  <img src="https://img.shields.io/badge/Python-3.10+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/GPU-NVIDIA%206GB+-orange.svg" alt="GPU">
  <img src="https://img.shields.io/badge/Languages-5-brightgreen.svg" alt="i18n">
</p>

<h1 align="center">PicAI — AI Image Processing SaaS</h1>
<p align="center">Turn-key AI image tools website with built-in monetization</p>

---

## What You Get

A complete, production-ready AI image processing website. **Just deploy and start earning.**

| Tool | Technology | Quality |
|------|-----------|---------|
| ✂️ **Background Removal** | BiRefNet (224MB) | Hair-level precision |
| 🔍 **Image Upscaling** | Real-ESRGAN | 2x / 4x super resolution |
| ✨ **Face Restoration** | GFPGAN v1.4 | Face enhance + denoise |

## Monetization (Built-in)

| Method | Coverage | Status |
|--------|----------|--------|
| 💳 **Stripe** | Global credit cards + WeChat Pay + Alipay | Plug & play |
| 💚 **WeChat Pay** | China mainland | Manual activation |
| 💙 **Alipay** | China mainland | Manual activation |
| 🔑 **Activation Codes** | All users | Admin-generated |

**Pricing tiers included:**
- Free: 3 uses/day/tool
- Pro ¥9.9/mo: Unlimited
- Yearly ¥49: 70% discount
- Lifetime ¥99: One-time

## Features

- 🌐 **5 Languages**: zh-CN, zh-TW, en, ja, ko
- 📱 **Responsive**: Works on desktop, tablet, mobile
- 🎨 **Clean UI**: Modern minimal design
- 🔒 **Privacy-first**: GPU processing, no image storage
- 📊 **Usage tracking**: Per-IP daily limits
- 🎯 **SEO-friendly**: Server-rendered HTML
- ⚡ **Lazy loading**: Models loaded on demand (fits 6GB VRAM)

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌────────────┐
│  Cloud VPS   │────▶│  GPU Server   │────▶│  AI Models  │
│  (web+pay)  │     │  (optional)   │     │  (local)    │
└─────────────┘     └──────────────┘     └────────────┘
```

Two deployment modes:
1. **All-in-one**: Everything on one GPU server (recommended)
2. **Split**: Web on cheap VPS + AI on GPU server

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run (models download automatically on first use)
python server.py

# 3. Open http://localhost:8081
```

First request downloads models (~550MB total), subsequent requests are fast.

## Directory Structure

```
picai/
├── server.py            # Full AI backend (GPU required)
├── server_cloud.py      # Web + payment only (no GPU needed)
├── index.html           # SPA frontend (5 languages)
├── requirements.txt     # Python dependencies
├── .env.example         # Configuration template
├── render.yaml          # One-click Render.com deploy
└── CLAUDE.md            # Full documentation
```

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | FastAPI + Uvicorn |
| AI Models | ONNX Runtime + PyTorch |
| Frontend | Vanilla JS SPA (zero dependencies) |
| Payments | Stripe Checkout |
| Deployment | Render / Railway / Docker |

## Requirements

- Python 3.10+
- NVIDIA GPU 6GB+ VRAM (RTX 3060 or better)
- CUDA 12.x
- Windows / Linux / macOS (CPU mode available, slower)

## Who Is This For?

- Developers who want to launch an AI SaaS quickly
- Agencies selling AI tools to clients
- Entrepreneurs entering the AI tools market
- Anyone wanting a ready-made AI image processing business

## Support

Full documentation in `CLAUDE.md`. Includes deployment guides, API reference, and customization tips.

---

<p align="center"><b>Launch your AI business today. Code is ready.</b></p>
