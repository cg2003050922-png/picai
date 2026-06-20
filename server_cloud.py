"""
PicAI Cloud Server — 轻量版，用于 Render/Railway 部署
只提供页面 + 支付 API，AI 处理由本地 GPU 服务器完成
"""
import os, io, json, time, uuid, logging
from pathlib import Path
from datetime import datetime, timedelta

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
import uvicorn

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent
USAGE_FILE = BASE_DIR / "usage.json"
VIP_FILE = BASE_DIR / "vip_users.json"
FREE_LIMIT = 3
ADMIN_KEY = os.environ.get("ADMIN_KEY", "change-me-to-a-random-string")

# Stripe config
STRIPE_KEY = os.environ.get("STRIPE_SECRET_KEY", "")
STRIPE_WH = os.environ.get("STRIPE_WEBHOOK_SECRET", "")
STRIPE_ON = bool(STRIPE_KEY and STRIPE_KEY.startswith("sk_"))
SITE_URL = os.environ.get("SITE_URL", "http://localhost:8080")

PLANS = {
    "monthly": {"id":"monthly","name_zh":"月度会员","name_en":"Monthly","price_cny":9.9,"price_usd":1.5,"days":30,
                 "stripe_price_id":os.environ.get("STRIPE_PRICE_MONTHLY","")},
    "yearly":  {"id":"yearly","name_zh":"年度会员","name_en":"Yearly","price_cny":49,"price_usd":7,"days":365,
                 "stripe_price_id":os.environ.get("STRIPE_PRICE_YEARLY","")},
    "lifetime":{"id":"lifetime","name_zh":"永久会员","name_en":"Lifetime","price_cny":99,"price_usd":15,"days":99999,
                 "stripe_price_id":os.environ.get("STRIPE_PRICE_LIFETIME","")},
}

app = FastAPI(title="PicAI")

# Helpers
def _load(f):
    try: return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    except: return {}
def _save(f,d): f.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding="utf-8")

def get_ip(r: Request) -> str:
    fwd = r.headers.get("X-Forwarded-For",""); return fwd.split(",")[0].strip() if fwd else (r.client.host if r.client else "127.0.0.1")

def is_vip(ip: str, key: str = "") -> bool:
    if key == ADMIN_KEY: return True
    v = _load(VIP_FILE)
    if key and key in v and v[key] > time.time(): return True
    if ip in v and v[ip] > time.time(): return True
    return False

# ── Page ──
@app.get("/", response_class=HTMLResponse)
async def index():
    return HTMLResponse((BASE_DIR/"index.html").read_text(encoding="utf-8"))

# ── Usage ──
@app.get("/api/health")
async def health():
    return {"status":"ok","mode":"cloud","stripe":STRIPE_ON,"time":datetime.now().isoformat()}

@app.get("/api/usage")
async def usage(r: Request):
    ip = get_ip(r); today = datetime.now().strftime("%Y-%m-%d"); u = _load(USAGE_FILE)
    return {"ip":ip,"tools":{t:{"used":u.get(f"{ip}|{t}|{today}",0),"remaining":max(0,FREE_LIMIT-u.get(f"{ip}|{t}|{today}",0)),"limit":FREE_LIMIT} for t in ["remove-bg","upscale","restore"]}}

# ── AI endpoints (proxy to GPU backend) ──
GPU_BACKEND = os.environ.get("GPU_BACKEND_URL", "")  # e.g. http://gpu-server:8081

async def proxy_ai(request: Request, tool: str):
    """将 AI 请求转发到 GPU 后端服务器"""
    if not GPU_BACKEND:
        return JSONResponse({"success":False,"error":"AI backend not configured"},status_code=503)
    try:
        import httpx
        form = await request.form()
        files = {}
        data = {}
        for key, value in form.items():
            if hasattr(value, 'filename') and value.filename:
                files[key] = (value.filename, await value.read(), value.content_type)
            else:
                data[key] = value
        async with httpx.AsyncClient(timeout=300.0) as client:
            resp = await client.post(f"{GPU_BACKEND}/api/{tool}", data=data, files=files)
            return JSONResponse(resp.json(), status_code=resp.status_code)
    except Exception as e:
        logger.exception(f"AI proxy failed: {tool}")
        return JSONResponse({"success":False,"error":str(e)},status_code=503)

@app.post("/api/remove-bg")
async def remove_bg(request: Request):
    return await proxy_ai(request, "remove-bg")

@app.post("/api/upscale")
async def upscale(request: Request):
    return await proxy_ai(request, "upscale")

@app.post("/api/restore")
async def restore(request: Request):
    return await proxy_ai(request, "restore")

# ── Plans ──
@app.get("/api/plans")
async def plans(r: Request):
    return {"plans":[{"id":p["id"],"name_zh":p["name_zh"],"name_en":p["name_en"],"price_cny":p["price_cny"],"price_usd":p["price_usd"],"days":p["days"]} for p in PLANS.values()],"is_vip":is_vip(get_ip(r),r.query_params.get("key","")),"stripe_enabled":STRIPE_ON,"manual_pay_enabled":True}

# ── Stripe ──
@app.post("/api/create-checkout")
async def checkout(r: Request):
    if not STRIPE_ON: return JSONResponse({"error":"Stripe not configured"},status_code=400)
    try:
        import stripe; stripe.api_key = STRIPE_KEY
        data = await r.json(); plan_id = data.get("plan","monthly"); plan = PLANS.get(plan_id)
        if not plan or not plan["stripe_price_id"]: return JSONResponse({"error":"Invalid plan"},status_code=400)
        ip = get_ip(r); locale = data.get("locale","auto")
        pm = ["card","wechat_pay","alipay"] if locale in ("zh","auto") else ["card"]
        sess = stripe.checkout.Session.create(payment_method_types=pm,line_items=[{"price":plan["stripe_price_id"],"quantity":1}],mode="subscription" if plan_id!="lifetime" else "payment",success_url=data.get("success_url",f"{SITE_URL}?paid=1")+f"&session_id={{CHECKOUT_SESSION_ID}}&plan={plan_id}",cancel_url=data.get("cancel_url",SITE_URL),client_reference_id=ip,metadata={"plan":plan_id,"ip":ip},locale=locale if locale!="auto" else "auto")
        return {"url":sess.url,"session_id":sess.id}
    except Exception as e: logger.exception("stripe"); return JSONResponse({"error":str(e)},status_code=500)

@app.post("/api/stripe-webhook")
async def webhook(r: Request):
    if not STRIPE_ON: return JSONResponse({"error":"not configured"},status_code=400)
    try:
        import stripe; stripe.api_key = STRIPE_KEY
        evt = stripe.Webhook.construct_event(await r.body(),r.headers.get("stripe-signature"),STRIPE_WH)
        if evt["type"]=="checkout.session.completed":
            sess = evt["data"]["object"]; ip = sess.get("client_reference_id",""); plan_id = sess.get("metadata",{}).get("plan","monthly"); plan = PLANS.get(plan_id,PLANS["monthly"])
            if ip:
                v = _load(VIP_FILE)
                v[ip] = time.time() + plan["days"]*86400
                _save(VIP_FILE,v)
                logger.info(f"VIP activated: ip={ip}, plan={plan_id}")
        return {"status":"ok"}
    except Exception as e: logger.exception("webhook"); return JSONResponse({"error":str(e)},status_code=500)

# ── VIP ──
@app.get("/api/vip/status")
async def vip_status(r: Request):
    ip = get_ip(r); k = r.query_params.get("key",""); vip = is_vip(ip,k)
    result = {"is_vip":vip,"ip":ip}
    if vip:
        v = _load(VIP_FILE); expire = v.get(k) or v.get(ip)
        if expire: result["expire_date"] = datetime.fromtimestamp(expire).strftime("%Y-%m-%d"); result["remaining_days"] = max(0,int((expire-time.time())/86400))
    return result

@app.post("/api/vip/activate")
async def activate(r: Request):
    data = await r.json(); code = data.get("code","").strip().upper()
    if not code: return JSONResponse({"error":"请输入激活码"},status_code=400)
    v = _load(VIP_FILE)
    if code not in v: return JSONResponse({"error":"激活码无效"},status_code=400)
    expire = v[code]
    if expire < time.time(): return JSONResponse({"error":"激活码已过期"},status_code=400)
    ip = get_ip(r); days = max(1,int((expire-time.time())/86400))
    v2 = _load(VIP_FILE); v2[ip] = max(v2.get(ip,0), time.time()+days*86400)
    if code in v2: del v2[code]
    _save(VIP_FILE,v2)
    return {"success":True,"message":"VIP 激活成功","expire_date":datetime.fromtimestamp(v2[ip]).strftime("%Y-%m-%d")}

@app.post("/api/vip/generate")
async def generate(r: Request):
    data = await r.json()
    if data.get("key","") != ADMIN_KEY: return JSONResponse({"error":"无权限"},status_code=403)
    plan_id = data.get("plan","monthly"); plan = PLANS.get(plan_id,PLANS["monthly"]); count = min(int(data.get("count",1)),100)
    codes = []; v = _load(VIP_FILE)
    for _ in range(count):
        code = f"VIP-{uuid.uuid4().hex[:8].upper()}"; v[code] = time.time()+plan["days"]*86400; codes.append({"code":code,"plan":plan_id,"days":plan["days"]})
    _save(VIP_FILE,v)
    return {"success":True,"codes":codes}

# ── Startup ──
@app.on_event("startup")
async def startup():
    logger.info(f"PicAI Cloud on {SITE_URL}")
    logger.info(f"Stripe: {'ON' if STRIPE_ON else 'OFF'} | Plans: {list(PLANS.keys())}")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT",8080)))
