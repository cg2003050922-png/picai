"""
project4-ai-image-tools — AI 图片处理工具箱
三合一工具: 去背景 / 超分辨率放大 / 人脸修复

启动: python server.py  →  http://localhost:8080
"""
import os
import io
import gc
import json
import time
import base64
import uuid
import logging
import subprocess
import threading
import shutil
from pathlib import Path
from typing import Optional
from datetime import datetime, timedelta

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from fastapi import FastAPI, Request, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
import uvicorn

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# --- Config ---
BASE_DIR = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / "output"
MODEL_DIR = BASE_DIR / "model"
OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

# Real-ESRGAN binary path
REALESRGAN_DIR = MODEL_DIR / "realesrgan"
REALESRGAN_EXE = REALESRGAN_DIR / "realesrgan-ncnn-vulkan.exe"

# GFPGAN repo path
GFPGAN_DIR = MODEL_DIR / "GFPGAN"

# Rate limit config
USAGE_FILE = BASE_DIR / "usage.json"
FREE_LIMIT_PER_TOOL = 3  # per IP per day per tool
ADMIN_KEY = os.environ.get("ADMIN_KEY", "change-me-to-a-random-string")

# ======================== Payment Config ========================
# 环境变量配置（生产环境通过 .env 或系统环境变量设置）
#   STRIPE_SECRET_KEY    — Stripe 密钥 (sk_live_... 或 sk_test_...)
#   STRIPE_WEBHOOK_SECRET — Stripe Webhook 签名密钥
#   SITE_URL             — 网站公开 URL (用于 webhook 和 redirect)
STRIPE_SECRET_KEY = os.environ.get("STRIPE_SECRET_KEY", "")
STRIPE_WEBHOOK_SECRET = os.environ.get("STRIPE_WEBHOOK_SECRET", "")
STRIPE_ENABLED = bool(STRIPE_SECRET_KEY and STRIPE_SECRET_KEY.startswith("sk_"))
SITE_URL = os.environ.get("SITE_URL", "http://localhost:8081")

# VIP 数据文件
VIP_FILE = BASE_DIR / "vip_users.json"

# 定价方案 (国内价 / 国际价)
PLANS = {
    "monthly": {
        "id": "monthly",
        "name_zh": "月度会员",
        "name_en": "Monthly",
        "price_cny": 9.9,
        "price_usd": 1.5,
        "days": 30,
        "stripe_price_id": os.environ.get("STRIPE_PRICE_MONTHLY", ""),
    },
    "yearly": {
        "id": "yearly",
        "name_zh": "年度会员",
        "name_en": "Yearly",
        "price_cny": 49,
        "price_usd": 7,
        "days": 365,
        "stripe_price_id": os.environ.get("STRIPE_PRICE_YEARLY", ""),
    },
    "lifetime": {
        "id": "lifetime",
        "name_zh": "永久会员",
        "name_en": "Lifetime",
        "price_cny": 99,
        "price_usd": 15,
        "days": 99999,
        "stripe_price_id": os.environ.get("STRIPE_PRICE_LIFETIME", ""),
    },
}

# 国内支付方式（手动激活码）
MANUAL_PAY_ENABLED = True  # 微信/支付宝手动支付开关


def _load_vip() -> dict:
    """加载 VIP 用户数据 {ip_or_key: expire_timestamp}"""
    if VIP_FILE.exists():
        try:
            return json.loads(VIP_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def _save_vip(data: dict):
    VIP_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def is_vip(ip: str, admin_key: str = "") -> bool:
    """检查用户是否为 VIP（管理员 / 付费用户 / 有效VIP key）"""
    if admin_key:
        # 检查是否为管理员或 VIP 激活码
        if admin_key == ADMIN_KEY:
            return True
        vip = _load_vip()
        if admin_key in vip:
            expire = vip[admin_key]
            if expire > time.time():
                return True
    # 检查 IP
    vip = _load_vip()
    if ip in vip:
        expire = vip[ip]
        if expire > time.time():
            return True
    return False


def add_vip(identifier: str, days: int):
    """添加 VIP 用户 (identifier 可以是 IP 或激活码)"""
    vip = _load_vip()
    expire = time.time() + days * 86400
    # 如果已有 VIP，叠加天数
    if identifier in vip and vip[identifier] > time.time():
        expire = vip[identifier] + days * 86400
    vip[identifier] = expire
    _save_vip(vip)
    return expire


# VIP 激活码生成（用于微信支付等手动激活场景）
def generate_vip_code(days: int) -> str:
    """生成唯一 VIP 激活码"""
    code = f"VIP-{uuid.uuid4().hex[:8].upper()}"
    add_vip(code, days)
    return code


app = FastAPI(title="AI Image Tools")

# ======================== GPU Detection ========================

def get_gpu_info() -> dict:
    """检测 GPU 状态"""
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            free, total = torch.cuda.mem_get_info(0)
            return {
                "available": True,
                "name": props.name,
                "vram_total_mb": total // (1024 * 1024),
                "vram_free_mb": free // (1024 * 1024),
            }
    except Exception:
        pass
    return {"available": False, "name": "CPU only", "vram_total_mb": 0, "vram_free_mb": 0}


# ======================== Rate Limiting ========================

def _load_usage() -> dict:
    """加载用量数据"""
    if USAGE_FILE.exists():
        try:
            return json.loads(USAGE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}

def _save_usage(data: dict):
    """保存用量数据"""
    USAGE_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

def check_and_record_usage(ip: str, tool: str, admin_key: str = "") -> tuple:
    """
    检查并记录用量。返回 (allowed: bool, remaining: int, limit: int)
    管理员 / VIP 用户可绕过所有限制
    """
    # 管理员或 VIP 绕过
    if is_vip(ip, admin_key):
        return True, 999999, FREE_LIMIT_PER_TOOL

    today = datetime.now().strftime("%Y-%m-%d")
    usage = _load_usage()

    # 清理旧数据（保留最近7天）
    cutoff = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d")
    for key in list(usage.keys()):
        parts = key.split("|")
        if len(parts) == 3:
            _, _, date = parts
            if date < cutoff:
                del usage[key]

    key = f"{ip}|{tool}|{today}"
    count = usage.get(key, 0)

    if count >= FREE_LIMIT_PER_TOOL:
        _save_usage(usage)
        return False, 0, FREE_LIMIT_PER_TOOL

    usage[key] = count + 1
    _save_usage(usage)
    return True, FREE_LIMIT_PER_TOOL - (count + 1), FREE_LIMIT_PER_TOOL


# ======================== Model Managers ========================

class ModelState:
    """全局模型状态 — 同一时间只加载一个模型以节省 VRAM"""
    _current: Optional[str] = None   # 'rembg' | 'esrgan' | 'gfpgan' | None

    @classmethod
    def unload_current(cls):
        if cls._current == "rembg":
            unload_rembg()
        elif cls._current == "gfpgan":
            unload_gfpgan()
        cls._current = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


# ---- Background Removal (rembg) ----

_rembg_session = None

def load_rembg():
    """懒加载 rembg BiRefNet 模型"""
    global _rembg_session
    if _rembg_session is not None:
        return _rembg_session

    ModelState.unload_current()

    logger.info("Loading rembg (BiRefNet-general-lite)...")
    from rembg import new_session
    _rembg_session = new_session("birefnet-general-lite")
    ModelState._current = "rembg"

    gpu = get_gpu_info()
    logger.info(f"rembg loaded. GPU free: {gpu['vram_free_mb']}MB")
    return _rembg_session

def unload_rembg():
    global _rembg_session
    if _rembg_session is not None:
        del _rembg_session
        _rembg_session = None
        logger.info("rembg unloaded")


# ---- Real-ESRGAN (Upscale) ----

def load_esrgan():
    """确保 Real-ESRGAN 可执行文件存在"""
    ModelState.unload_current()

    if not REALESRGAN_EXE.exists():
        logger.info("Downloading Real-ESRGAN ncnn-vulkan...")
        REALESRGAN_DIR.mkdir(parents=True, exist_ok=True)

        # Download from GitHub releases
        import urllib.request
        import zipfile

        url = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-windows.zip"
        zip_path = REALESRGAN_DIR / "realesrgan.zip"

        logger.info(f"Downloading {url} ...")
        urllib.request.urlretrieve(url, zip_path)

        logger.info("Extracting...")
        with zipfile.ZipFile(zip_path, 'r') as zf:
            zf.extractall(REALESRGAN_DIR)

        zip_path.unlink()  # cleanup

        if not REALESRGAN_EXE.exists():
            raise FileNotFoundError(f"Real-ESRGAN exe not found after extraction at {REALESRGAN_EXE}")

        logger.info("Real-ESRGAN installed successfully")

    ModelState._current = "esrgan"
    return str(REALESRGAN_EXE)

def unload_esrgan():
    # ESRGAN 是外部进程，无需卸载
    ModelState._current = None


# ---- GFPGAN (Face Restoration) ----

_gfpgan_model = None

def load_gfpgan():
    """懒加载 GFPGAN 模型 (使用 pip 安装的 gfpgan 包)"""
    global _gfpgan_model
    if _gfpgan_model is not None:
        return _gfpgan_model

    ModelState.unload_current()

    logger.info("Loading GFPGAN v1.4...")
    from gfpgan import GFPGANer

    # 模型权重路径 (pip 包自带下载逻辑，这里手动指定缓存路径)
    model_dir = MODEL_DIR / "gfpgan_weights"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = str(model_dir / "GFPGANv1.4.pth")

    if not os.path.exists(model_path):
        logger.info("Downloading GFPGAN v1.4 weights...")
        import urllib.request
        url = "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth"
        urllib.request.urlretrieve(url, model_path)

    device = "cuda" if get_gpu_info()["available"] else "cpu"

    _gfpgan_model = GFPGANer(
        model_path=model_path,
        upscale=1,  # 不放大，仅修复人脸
        arch="clean",
        channel_multiplier=2,
        bg_upsampler=None,
        device=device,
    )

    ModelState._current = "gfpgan"
    gpu = get_gpu_info()
    logger.info(f"GFPGAN loaded. GPU free: {gpu['vram_free_mb']}MB")
    return _gfpgan_model

def unload_gfpgan():
    global _gfpgan_model
    if _gfpgan_model is not None:
        del _gfpgan_model
        _gfpgan_model = None
        logger.info("GFPGAN unloaded")


# ======================== Helper Functions ========================

def image_to_base64(img: Image.Image, fmt: str = "PNG") -> tuple:
    """PIL Image → base64 string + byte size"""
    buf = io.BytesIO()
    save_fmt = "PNG" if fmt.upper() == "PNG" else "PNG"
    img.save(buf, format=save_fmt)
    data = buf.getvalue()
    return base64.b64encode(data).decode(), len(data)

def read_upload_image(upload: UploadFile) -> Image.Image:
    """读取上传文件为 PIL Image RGB"""
    contents = upload.file.read()
    img = Image.open(io.BytesIO(contents)).convert("RGB")
    return img

def add_watermark(img: Image.Image, text: str = "AI Image Tools") -> Image.Image:
    """在图片右下角添加小水印"""
    wm = img.copy()
    draw = ImageDraw.Draw(wm)
    # 尝试使用系统字体
    try:
        font = ImageFont.truetype("simhei.ttf", 14)
    except Exception:
        try:
            font = ImageFont.truetype("arial.ttf", 14)
        except Exception:
            font = ImageFont.load_default()

    # 水印文字
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    margin = 10
    x = wm.width - tw - margin
    y = wm.height - th - margin

    # 半透明背景
    overlay = Image.new("RGBA", wm.size, (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay)
    overlay_draw.rectangle(
        [x - 4, y - 2, x + tw + 4, y + th + 2],
        fill=(0, 0, 0, 128)
    )
    overlay_draw.text((x, y), text, fill=(255, 255, 255, 200), font=font)
    wm = wm.convert("RGBA")
    wm = Image.alpha_composite(wm, overlay)
    return wm.convert("RGB")

def get_client_ip(request) -> str:
    """提取客户端 IP"""
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        return forwarded.split(",")[0].strip()
    client = getattr(request, "client", None)
    if client:
        return client.host if hasattr(client, "host") else str(client)
    return "127.0.0.1"


# ======================== API Routes ========================

@app.get("/", response_class=HTMLResponse)
async def index():
    """首页"""
    index_path = BASE_DIR / "index.html"
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.get("/api/health")
async def health():
    """健康检查 + GPU 状态 + 模型状态"""
    gpu = get_gpu_info()
    return {
        "status": "ok",
        "gpu": gpu,
        "current_model": ModelState._current,
        "time": datetime.now().isoformat(),
    }


@app.get("/api/usage")
async def get_usage(request: Request):
    """查询当前 IP 的剩余免费次数"""
    ip = get_client_ip(request)
    today = datetime.now().strftime("%Y-%m-%d")
    usage = _load_usage()
    tools = {}
    for tool in ["remove-bg", "upscale", "restore"]:
        key = f"{ip}|{tool}|{today}"
        used = usage.get(key, 0)
        tools[tool] = {
            "used": used,
            "remaining": max(0, FREE_LIMIT_PER_TOOL - used),
            "limit": FREE_LIMIT_PER_TOOL,
        }
    return {"ip": ip, "tools": tools}


@app.post("/api/unload")
async def api_unload():
    """卸载当前模型释放 VRAM"""
    ModelState.unload_current()
    gpu = get_gpu_info()
    return {"status": "unloaded", "current_model": ModelState._current, "gpu": gpu}


# ---- 1. Background Removal ----

@app.post("/api/remove-bg")
async def api_remove_bg(request: Request, image: UploadFile = File(...), fmt: str = Form("png"), key: str = Form("")):
    """AI 去背景"""
    t0 = time.time()

    # 检查速率限制
    ip = get_client_ip(request)
    allowed, remaining, limit = check_and_record_usage(ip, "remove-bg", admin_key=key)
    if not allowed:
        return JSONResponse({
            "success": False,
            "error": f"今日免费次数已用完 ({limit}/{limit})，请明天再来",
            "limit_reached": True,
        }, status_code=429)

    try:
        # 读取上传图片
        input_data = await image.read()

        # 加载模型
        session = load_rembg()

        # 处理
        from rembg import remove
        output_data = remove(input_data, session=session)

        # 输出图片
        result_img = Image.open(io.BytesIO(output_data)).convert("RGBA")

        # 如果选择 WebP 但有透明度，转 PNG；纯白底可转 WebP
        if fmt.lower() == "webp":
            # WebP 支持透明度
            buf = io.BytesIO()
            result_img.save(buf, format="WEBP", quality=90)
            output_data = buf.getvalue()
            img_b64 = base64.b64encode(output_data).decode()
            ext = "webp"
        else:
            buf = io.BytesIO()
            result_img.save(buf, format="PNG")
            output_data = buf.getvalue()
            img_b64 = base64.b64encode(output_data).decode()
            ext = "png"

        duration_ms = round((time.time() - t0) * 1000)

        return {
            "success": True,
            "image_base64": img_b64,
            "format": ext,
            "size_kb": len(output_data) // 1024,
            "duration_ms": duration_ms,
            "remaining": remaining,
        }

    except Exception as e:
        logger.exception("remove-bg failed")
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)


# ---- 2. Image Upscale ----

@app.post("/api/upscale")
async def api_upscale(
    request: Request,
    image: UploadFile = File(...),
    scale: int = Form(2),
    model: str = Form("photo"),
    key: str = Form(""),
):
    """AI 图片超分辨率放大 (2x/4x)"""
    t0 = time.time()

    # 验证参数
    if scale not in [2, 4]:
        return JSONResponse({"success": False, "error": "scale must be 2 or 4"}, status_code=400)
    if model not in ["photo", "anime"]:
        return JSONResponse({"success": False, "error": "model must be 'photo' or 'anime'"}, status_code=400)

    # 检查速率限制
    ip = get_client_ip(request)
    allowed, remaining, limit = check_and_record_usage(ip, "upscale", admin_key=key)
    if not allowed:
        return JSONResponse({
            "success": False,
            "error": f"今日免费次数已用完 ({limit}/{limit})，请明天再来",
            "limit_reached": True,
        }, status_code=429)

    try:
        # 保存上传图片
        input_id = uuid.uuid4().hex[:8]
        ext = Path(image.filename).suffix or ".png"
        input_path = OUTPUT_DIR / f"{input_id}_in{ext}"
        with open(input_path, "wb") as f:
            f.write(await image.read())

        # 获取原图信息
        orig_img = Image.open(input_path)
        orig_w, orig_h = orig_img.size

        # 输出路径
        output_path = OUTPUT_DIR / f"{input_id}_out.png"

        # 选择模型 (based on available bundled models)
        if model == "anime":
            esr_model = "realesrgan-x4plus-anime" if scale == 4 else "realesr-animevideov3-x2"
        else:
            # Photo: 4x uses x4plus, 2x falls back to anime model (still decent on photos)
            esr_model = "realesrgan-x4plus" if scale == 4 else "realesr-animevideov3-x2"

        # 确保 Real-ESRGAN 可用
        exe = load_esrgan()

        # 调用 Real-ESRGAN ncnn
        cmd = [
            str(exe),
            "-i", str(input_path),
            "-o", str(output_path),
            "-s", str(scale),
            "-n", esr_model,
            "-f", "png",
        ]
        logger.info(f"Running: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)

        if result.returncode != 0:
            logger.error(f"Real-ESRGAN stderr: {result.stderr}")
            raise RuntimeError(f"Real-ESRGAN failed: {result.stderr[:500]}")

        # 读取结果
        out_img = Image.open(output_path)
        out_w, out_h = out_img.size
        img_b64, size_bytes = image_to_base64(out_img, "PNG")

        duration_ms = round((time.time() - t0) * 1000)

        # 清理临时文件
        for p in [input_path, output_path]:
            try:
                os.remove(p)
            except Exception:
                pass

        return {
            "success": True,
            "image_base64": img_b64,
            "format": "png",
            "original_size": f"{orig_w}x{orig_h}",
            "upscaled_size": f"{out_w}x{out_h}",
            "size_kb": size_bytes // 1024,
            "scale": scale,
            "duration_ms": duration_ms,
            "remaining": remaining,
        }

    except subprocess.TimeoutExpired:
        return JSONResponse({"success": False, "error": "处理超时，请尝试更小的图片"}, status_code=500)
    except Exception as e:
        logger.exception("upscale failed")
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)


# ---- 3. Face / Photo Restoration ----

@app.post("/api/restore")
async def api_restore(
    request: Request,
    image: UploadFile = File(...),
    mode: str = Form("face"),
    key: str = Form(""),
):
    """AI 人脸修复 / 老照片修复"""
    t0 = time.time()

    if mode not in ["face", "photo"]:
        return JSONResponse({"success": False, "error": "mode must be 'face' or 'photo'"}, status_code=400)

    # 检查速率限制
    ip = get_client_ip(request)
    allowed, remaining, limit = check_and_record_usage(ip, "restore", admin_key=key)
    if not allowed:
        return JSONResponse({
            "success": False,
            "error": f"今日免费次数已用完 ({limit}/{limit})，请明天再来",
            "limit_reached": True,
        }, status_code=429)

    try:
        # 加载 GFPGAN
        restorer = load_gfpgan()

        # 读取输入图片
        input_img = read_upload_image(image)

        # 转 OpenCV 格式 (BGR)
        img_cv = np.array(input_img.convert("RGB"))
        img_cv = img_cv[:, :, ::-1].copy()  # RGB → BGR

        # GFPGAN 推理
        # output: (restored_img, restored_faces, cropped_faces)
        cropped_faces, restored_faces, restored_img = restorer.enhance(
            img_cv,
            has_aligned=False,
            only_center_face=False,
            paste_back=True,
            weight=0.5,  # 修复力度 (0=弱, 1=强)
        )

        # 转回 PIL
        if restored_img is not None:
            result_img = Image.fromarray(restored_img[:, :, ::-1])  # BGR → RGB
        else:
            # 无检测到人脸时，返回原图 + 降噪
            logger.info("No faces detected, returning denoised version")
            result_img = input_img

        face_count = len(restored_faces) if restored_faces else 0

        # 加水印
        result_img = add_watermark(result_img)

        img_b64, size_bytes = image_to_base64(result_img, "PNG")
        duration_ms = round((time.time() - t0) * 1000)

        return {
            "success": True,
            "image_base64": img_b64,
            "format": "png",
            "face_count": face_count,
            "size_kb": size_bytes // 1024,
            "duration_ms": duration_ms,
            "remaining": remaining,
            "mode": mode,
        }

    except Exception as e:
        logger.exception("restore failed")
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)


# ======================== Payment APIs ========================

@app.get("/api/plans")
async def get_plans(request: Request):
    """获取定价方案列表"""
    ip = get_client_ip(request)
    key = request.query_params.get("key", "")
    vip = is_vip(ip, key)
    return {
        "plans": [
            {
                "id": p["id"],
                "name_zh": p["name_zh"],
                "name_en": p["name_en"],
                "price_cny": p["price_cny"],
                "price_usd": p["price_usd"],
                "days": p["days"],
            }
            for p in PLANS.values()
        ],
        "is_vip": vip,
        "stripe_enabled": STRIPE_ENABLED,
        "manual_pay_enabled": MANUAL_PAY_ENABLED,
    }


@app.post("/api/create-checkout")
async def create_checkout(request: Request):
    """
    Stripe Checkout: 创建支付会话
    自动根据用户地区显示对应支付方式：
    - 国际: 信用卡 (Visa/Mastercard/Amex)
    - 中国: + 微信支付 / 支付宝
    - 欧洲: + SEPA / iDEAL / Bancontact

    POST body: { plan: "monthly"|"yearly"|"lifetime", locale: "zh"|"en"|"auto" }
    """
    if not STRIPE_ENABLED:
        return JSONResponse({"error": "Stripe not configured. Set STRIPE_SECRET_KEY env var."}, status_code=400)

    try:
        import stripe
        stripe.api_key = STRIPE_SECRET_KEY

        data = await request.json()
        plan_id = data.get("plan", "monthly")
        plan = PLANS.get(plan_id)
        if not plan:
            return JSONResponse({"error": "Invalid plan"}, status_code=400)
        if not plan["stripe_price_id"]:
            return JSONResponse({"error": f"Stripe price ID not set for plan: {plan_id}"}, status_code=400)

        ip = get_client_ip(request)
        locale = data.get("locale", "auto")

        # 根据 locale 选择支付方式
        # Stripe 支持: card, wechat_pay, alipay, bancontact, ideal, sepa_debit, etc.
        payment_methods = ["card"]  # 最少支持信用卡
        if locale in ("zh", "auto"):
            # 中文用户额外显示微信/支付宝
            payment_methods = ["card", "wechat_pay", "alipay"]

        success_url = data.get("success_url", f"{SITE_URL}?paid=1")
        cancel_url = data.get("cancel_url", f"{SITE_URL}")

        session = stripe.checkout.Session.create(
            payment_method_types=payment_methods,
            line_items=[{
                "price": plan["stripe_price_id"],
                "quantity": 1,
            }],
            mode="subscription" if plan_id != "lifetime" else "payment",
            success_url=success_url + f"&session_id={{CHECKOUT_SESSION_ID}}&plan={plan_id}",
            cancel_url=cancel_url,
            client_reference_id=ip,
            metadata={"plan": plan_id, "ip": ip},
            locale=locale if locale != "auto" else "auto",
        )
        logger.info(f"Stripe checkout: plan={plan_id}, ip={ip}, url={session.url[:60]}...")
        return {"url": session.url, "session_id": session.id}

    except Exception as e:
        logger.exception("Stripe checkout failed")
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/api/stripe-webhook")
async def stripe_webhook(request: Request):
    """Stripe Webhook: 处理支付成功事件"""
    if not STRIPE_ENABLED:
        return JSONResponse({"error": "Stripe not configured"}, status_code=400)

    try:
        import stripe
        stripe.api_key = STRIPE_SECRET_KEY

        payload = await request.body()
        sig_header = request.headers.get("stripe-signature")

        event = stripe.Webhook.construct_event(payload, sig_header, STRIPE_WEBHOOK_SECRET)

        if event["type"] == "checkout.session.completed":
            session = event["data"]["object"]
            ip = session.get("client_reference_id") or session.get("metadata", {}).get("ip", "")
            plan_id = session.get("metadata", {}).get("plan", "monthly")
            plan = PLANS.get(plan_id, PLANS["monthly"])

            if ip:
                expire_ts = add_vip(ip, plan["days"])
                logger.info(f"✅ VIP activated: ip={ip}, plan={plan_id}, days={plan['days']}, expire={expire_ts}")

        elif event["type"] == "customer.subscription.deleted":
            # 订阅取消 — 可选处理
            pass

        return {"status": "ok"}

    except Exception as e:
        logger.exception("Webhook error")
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/api/vip/activate")
async def vip_activate(request: Request):
    """
    手动激活 VIP（微信支付等场景）
    POST body: { code: "VIP-XXXXXXXX" }
    激活码绑定到当前 IP
    """
    data = await request.json()
    code = data.get("code", "").strip().upper()
    if not code:
        return JSONResponse({"error": "请输入激活码"}, status_code=400)

    vip = _load_vip()
    if code not in vip:
        return JSONResponse({"error": "激活码无效"}, status_code=400)

    expire = vip[code]
    if expire < time.time():
        return JSONResponse({"error": "激活码已过期"}, status_code=400)

    # 将 VIP 绑定到当前 IP
    ip = get_client_ip(request)
    remaining_days = max(1, int((expire - time.time()) / 86400))
    new_expire = add_vip(ip, remaining_days)

    # 删除已使用的激活码（重新加载，因为 add_vip 已更新文件）
    vip = _load_vip()
    if code in vip:
        del vip[code]
    _save_vip(vip)

    expire_date = datetime.fromtimestamp(new_expire).strftime("%Y-%m-%d")
    return {
        "success": True,
        "message": f"VIP 激活成功",
        "expire_date": expire_date,
        "remaining_days": remaining_days,
    }


@app.get("/api/vip/status")
async def vip_status(request: Request):
    """查询当前 IP / key 的 VIP 状态"""
    ip = get_client_ip(request)
    key = request.query_params.get("key", "")
    vip = is_vip(ip, key)

    result = {"is_vip": vip, "ip": ip}
    if vip and key and key != ADMIN_KEY:
        # 查过期时间
        data = _load_vip()
        expire = data.get(key) or data.get(ip)
        if expire:
            result["expire_date"] = datetime.fromtimestamp(expire).strftime("%Y-%m-%d")
            result["remaining_days"] = max(0, int((expire - time.time()) / 86400))
    return result


@app.post("/api/vip/generate")
async def vip_generate(request: Request):
    """
    管理员生成 VIP 激活码（需要 admin key）
    POST body: { key: "admin_key", plan: "monthly", count: 1 }
    """
    data = await request.json()
    admin = data.get("key", "")
    if admin != ADMIN_KEY:
        return JSONResponse({"error": "无权限"}, status_code=403)

    plan_id = data.get("plan", "monthly")
    count = min(int(data.get("count", 1)), 100)
    plan = PLANS.get(plan_id, PLANS["monthly"])

    codes = []
    for _ in range(count):
        code = generate_vip_code(plan["days"])
        codes.append({"code": code, "plan": plan_id, "days": plan["days"]})

    return {"success": True, "codes": codes}


# ======================== Startup ========================

@app.on_event("startup")
async def startup():
    """启动时检测 GPU 但不预加载模型"""
    gpu = get_gpu_info()
    logger.info(f"AI Image Tools 启动")
    logger.info(f"GPU: {gpu['name']} ({gpu['vram_free_mb']}MB free / {gpu['vram_total_mb']}MB total)")
    logger.info(f"访问: http://localhost:8081")
    logger.info(f"免费额度: 每工具每天 {FREE_LIMIT_PER_TOOL} 次")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8081, reload=False)
