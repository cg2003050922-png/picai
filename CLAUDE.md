# project4-ai-image-tools — AI 图片处理工具箱

## 功能
3 合 1 AI 图片处理网站，免费增值模式：
1. **AI 去背景** — rembg + BiRefNet-general-lite (224MB)
2. **AI 图片放大** — Real-ESRGAN ncnn-vulkan (2x/4x)
3. **AI 画质修复** — GFPGAN v1.4 人脸修复

## 支付系统部署指南

### 方案一：Stripe（国际 + 国内通吃）← 推荐

Stripe Checkout 一次接入支持全球支付方式：
- 💳 信用卡 (Visa / Mastercard / Amex / JCB)
- 💚 微信支付 (自动对中文用户显示)
- 💙 支付宝 (自动对中文用户显示)
- 🏦 欧洲本地支付 (SEPA / iDEAL / Bancontact)

**部署步骤：**

```bash
# 1. 注册 Stripe 账号
#    https://dashboard.stripe.com/register

# 2. 在 Stripe Dashboard 创建产品
#    Products → Add Product
#    创建 3 个 Price（monthly / yearly / lifetime）
#    记录每个 Price 的 ID (price_xxxxxxxxxxxxx)

# 3. 获取 API 密钥
#    Developers → API keys
#    复制 Secret key (sk_live_...)

# 4. 设置 Webhook（用于自动激活 VIP）
#    Developers → Webhooks → Add endpoint
#    URL: https://你的域名/api/stripe-webhook
#    Events: checkout.session.completed
#    复制 Signing secret (whsec_...)

# 5. 配置环境变量
cp .env.example .env
# 编辑 .env 填入真实密钥

# 6. 本地测试用 Stripe 测试密钥
#    sk_test_... + 测试卡号 4242 4242 4242 4242
```

### 方案二：微信 / 支付宝手动激活（国内备选）

适用于没有 Stripe 账号的国内场景：
1. 用户点击「微信支付 / 支付宝」→ 看到金额信息
2. 用户手动转账到你的微信/支付宝收款码
3. 你在后台生成激活码发给用户：
   ```bash
   curl -X POST http://localhost:8081/api/vip/generate \
     -H "Content-Type: application/json" \
     -d '{"key":"aibapu2024","plan":"monthly","count":1}'
   ```
4. 用户在前端输入激活码完成激活

### 管理员工具

```bash
# 查看 VIP 状态
curl http://localhost:8081/api/vip/status?key=aibapu2024

# 生成月卡激活码 (5个)
curl -X POST http://localhost:8081/api/vip/generate \
  -H "Content-Type: application/json" \
  -d '{"key":"aibapu2024","plan":"monthly","count":5}'

# 生成年卡激活码
curl -X POST http://localhost:8081/api/vip/generate \
  -H "Content-Type: application/json" \
  -d '{"key":"aibapu2024","plan":"yearly","count":3}'
```

### 定价

| 方案 | 国内 (¥) | 国际 ($) |
|------|---------|---------|
| 月度 | ¥9.9 | $1.5 |
| 年度 | ¥49 | $7 |
| 永久 | ¥99 | $15 |
2. **AI 图片放大** — Real-ESRGAN ncnn-vulkan (2x/4x)
3. **AI 画质修复** — GFPGAN v1.4 人脸修复 + 降噪

## 启动方式
```bash
cd "e:\Claude code工作区\project4-ai-image-tools"
source "../project1-audio2sheetmusic/venv/Scripts/activate"
python server.py
# 浏览器访问 http://localhost:8081
```

## 项目结构
```
project4-ai-image-tools/
├── server.py              ← FastAPI 后端 (3个模型懒加载)
├── index.html             ← SPA 前端 (3-Tab 暗色主题)
├── requirements.txt       ← Python 依赖
├── render.yaml            ← 部署配置 (Render.com)
├── CLAUDE.md              ← 本文档
│
├── model/                 ← 模型权重 (gitignored)
│   ├── realesrgan/        ← Real-ESRGAN ncnn-vulkan 可执行文件
│   └── gfpgan_weights/    ← GFPGAN v1.4 权重 (~330MB)
│
├── output/                ← 临时文件 (gitignored)
├── test_images/           ← 测试图片 (gitignored)
└── static/                ← 静态资源
```

## API 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/` | SPA 前端页面 |
| GET | `/api/health` | GPU状态 + 当前加载模型 |
| GET | `/api/usage` | 当前IP剩余免费次数 |
| POST | `/api/remove-bg` | 去背景 (image + fmt) |
| POST | `/api/upscale` | 超分放大 (image + scale + model) |
| POST | `/api/restore` | 人脸修复 (image + mode) |
| POST | `/api/unload` | 卸载当前模型释放 VRAM |

### 调用示例
```bash
# 去背景
curl -X POST http://localhost:8081/api/remove-bg \
  -F "image=@photo.jpg" -F "fmt=png"

# 2x 放大
curl -X POST http://localhost:8081/api/upscale \
  -F "image=@small.jpg" -F "scale=2" -F "model=photo"

# 人脸修复
curl -X POST http://localhost:8081/api/restore \
  -F "image=@old_photo.jpg" -F "mode=face"
```

## 模型详情

| 工具 | 模型 | VRAM | 首次下载 | 推理速度 |
|------|------|------|---------|---------|
| 去背景 | BiRefNet-general-lite | ~2GB | 224MB (自动) | ~15s (GPU) |
| 放大 2x | realesr-animevideov3-x2 | ~1GB | 已打包 | ~1s |
| 放大 4x | realesrgan-x4plus | ~2GB | 已打包 | ~4s |
| 修复 | GFPGAN v1.4 | ~4.2GB | 330MB (自动) | ~5s (GPU) |

## 免费用量
- 每工具每 IP 每天 3 次
- 超限返回 HTTP 429
- 数据存储在 `usage.json`

## 依赖
使用 project1 的 Python venv (需额外安装 rembg, gfpgan, basicsr)

## 已知问题
- torchvision 0.21+ 与 basicsr 不兼容，已通过 shim 修复 (`torchvision/transforms/functional_tensor.py`)
- Real-ESRGAN 2x photo 模式暂用 anime 模型替代 (效果仍可接受)
- GFPGAN 首次启动需下载 330MB 权重

## 硬件环境
| 组件 | 值 |
|------|-----|
| GPU | NVIDIA RTX 3060 Laptop (6GB VRAM) |
| CUDA | 12.4 |
| PyTorch | 2.6.0+cu124 |
| Python | 3.10.11 |
| OS | Windows 11 Pro |

## 语言
支持 zh-CN
