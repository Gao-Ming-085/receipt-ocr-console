#!/usr/bin/env python3
"""interactive console for the local minicpm receipt stack: drive it with any photo, browse past runs.

why this exists: the three model servers bind 127.0.0.1, and the repo's serve.sh (docker) does
not match what actually runs (native llama-server -- verify with /proc/<pid>/cmdline), so nothing
outside ssh can point a photo at the stack. bind a private-network address and that network can
drive it; leave the default 127.0.0.1 and nothing can.

no model url is constructed in this file. every model call goes through the author's own
clients.py / agent.py, so there is exactly one definition of how to talk to the models.
"""
import argparse, base64, io, json, os, queue, re, socket, subprocess, sys, threading, time, traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

ARGS = None
ROOT = None
GPU = None
JOBS = {}
JOBLK = threading.Lock()
WAIT = [0]                      # gpu waiters, for the monitor tab
VRAM = {"t": 0.0, "data": None}
CL = AG = None                  # the author's modules, loaded at startup
IMG = None                      # PIL


def load_stack():
    global CL, AG, IMG
    sys.path.insert(0, os.path.join(ROOT, "repo", "agent"))
    sys.path.insert(0, os.path.join(ROOT, "repo", "tests"))
    import clients, agent
    from PIL import Image
    CL, AG, IMG = clients, agent, Image


def data2img(s):
    if isinstance(s, str) and s.startswith("data:"):
        s = s.split(",", 1)[1]
    return IMG.open(io.BytesIO(base64.b64decode(s))).convert("RGB")


def first_existing(*cands):
    for c in cands:
        if c and os.path.exists(c):
            return c
    return None


def ds_file(ds, sub):
    return first_existing(os.path.join(ROOT, "repo", "data", ds, sub),
                          os.path.join(ROOT, "data", ds, sub))


def ds_img(ds, rid):
    for d in (os.path.join(ROOT, "repo", "data", ds), os.path.join(ROOT, "data", ds)):
        for ext in ("png", "jpg", "jpeg"):
            p = os.path.join(d, "img", "%s.%s" % (rid, ext))
            if os.path.exists(p):
                return p
    return None


def tcp_ok(url, timeout=1.0):
    try:
        host, port = url.split("//", 1)[-1].rstrip("/").split(":")
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except Exception:
        return False


def vram():
    if time.time() - VRAM["t"] < 3 and VRAM["data"] is not None:
        return VRAM["data"]
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=8)
        used, total = [float(x) for x in out.stdout.strip().split(",")[:2]]
        VRAM["data"] = {"used_mib": used, "total_mib": total, "free_mib": total - used}
    except Exception as e:
        VRAM["data"] = {"error": str(e)[:200]}
    VRAM["t"] = time.time()
    return VRAM["data"]


def health():
    servers = {n: {"url": u, "up": tcp_ok(u)} for n, u in (("ocr", CL.OCR), ("jev", CL.JEV), ("v47", CL.V47))}
    with JOBLK:
        jobs = sorted(JOBS.values(), key=lambda j: -j["started"])[:25]
    return {"servers": servers, "gpu": vram(), "waiting": GPUQ.qsize(),
            "max_concurrent": ARGS.max_concurrent, "jobs": jobs, "time": time.strftime("%F %T")}


# ---------------------------------------------------------------- gpu serialisation
GPUQ = queue.Queue()


def gpu_worker():
    """ONE thread runs every model call, forever.

    not just serialisation: clients.render() caches a playwright browser and the playwright
    sync api is bound to the thread that started it, so running model calls on the
    per-request threads of ThreadingHTTPServer dies with "cannot switch to a different
    thread (which happens to have exited)" once the first such thread exits.
    """
    while True:
        fn, box, ev = GPUQ.get()
        try:
            box["result"] = fn()
        except BaseException as e:
            box["error"] = "%s: %s" % (type(e).__name__, str(e)[:400])
        finally:
            ev.set()
            GPUQ.task_done()


def with_gpu(fn):
    """hand the job to the gpu thread and block for its result."""
    box, ev = {}, threading.Event()
    GPUQ.put((fn, box, ev))
    ev.wait()
    if "error" in box:
        raise RuntimeError(box["error"])
    return box["result"]


# ---------------------------------------------------------------- model operations
def op_ocr(img, prompt="Text Recognition:", sample=False, max_tokens=4096):
    text, dt = CL.ocr(img, prompt=prompt, sample=bool(sample), max_tokens=int(max_tokens or 4096))
    return {"text": text, "seconds": round(dt, 2), "sample": bool(sample)}


def op_region(img, box, do_jev=True):
    """the agent's own read path: crop, snap to whitespace, ocr, then jev the candidate."""
    crop, px = AG.crop_box(img, box)
    if crop is None:
        raise ValueError("box too small")
    text, dt = CL.ocr(crop)
    out = {"text": text, "seconds": round(dt, 2),
           "px": [round(v, 1) for v in px], "crop_wh": list(crop.size)}
    if do_jev:
        out["confidence"] = round(AG.safe_jev(crop, text), 3)
        out["note"] = "low confidence, try a tighter box" if out["confidence"] < AG.LOW else "ok"
    return out


def op_jev(img, text):
    t = time.time()
    score = CL.jev(img, text)
    return {"score": round(score, 4), "seconds": round(time.time() - t, 2)}


def op_v47(img, prompt, max_tokens=2048):
    """one shot through the author's chat(): no tools, so nothing can loop."""
    msgs = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": CL.data_url(CL.brain_view(img))}},
        {"type": "text", "text": prompt or "Transcribe everything visible on this receipt."}]}]
    msg, tm = AG.chat(msgs, tools=None, max_tokens=int(max_tokens or 2048))
    return {"content": msg.get("content") or "", "reasoning": msg.get("reasoning_content") or "",
            "tool_calls": msg.get("tool_calls") or [], "timings": tm}


# ---------------------------------------------------------------- agent jobs
def safe_name(s):
    s = re.sub(r"[^A-Za-z0-9_.-]", "_", str(s or "job"))
    return (s[:48] or "job") + "-" + time.strftime("%H%M%S")


def new_agent_job(img, name):
    jid = safe_name(name)
    up = os.path.join(ROOT, "logs", "web", "uploads")
    os.makedirs(up, exist_ok=True)
    path = os.path.join(up, jid + ".png")
    img.save(path)
    with JOBLK:
        JOBS[jid] = {"id": jid, "state": "queued", "started": time.time(),
                     "image": path, "wh": list(img.size)}
    threading.Thread(target=agent_worker, args=(jid, path), daemon=True).start()
    return jid


def launch_agent(jid, path):
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = os.path.join(ROOT, "tests", "localdeps", "alsa", "usr", "lib", "x86_64-linux-gnu")
    logp = os.path.join(ROOT, "logs", "web", "%s.log" % jid)
    with open(logp, "wb") as logf:
        p = subprocess.Popen(["bash", os.path.join(ROOT, "tests", "run_e2e.sh"), path, jid, "web_" + jid],
                             cwd=ROOT, env=env, stdout=logf, stderr=subprocess.STDOUT)
        with JOBLK:
            JOBS[jid].update(state="running", pid=p.pid, log=logp)
        rc = p.wait()
    rec = first_existing(os.path.join(ROOT, "repo", "runs", "cord_web_%s.jsonl" % jid))
    with JOBLK:
        JOBS[jid].update(state="done" if rec else "failed", record=rec, rc=rc,
                         wall=round(time.time() - JOBS[jid]["started"], 1))


def agent_worker(jid, path):
    try:
        with_gpu(lambda: launch_agent(jid, path))
    except Exception:
        import traceback
        with JOBLK:
            JOBS[jid].update(state="failed", error=traceback.format_exc()[-800:])


# ---------------------------------------------------------------- runs / ground truth
RUNCACHE = {}
RUNCACHE_LK = threading.Lock()


def list_runs():
    d = os.path.join(ROOT, "repo", "runs")
    out = []
    try:
        names = sorted(os.listdir(d))
    except Exception:
        return out
    for n in names:
        if not n.endswith(".jsonl"):
            continue
        p = os.path.join(d, n)
        try:
            mt = os.stat(p).st_mtime
        except Exception:
            continue
        key = "%s:%s" % (n, mt)
        with RUNCACHE_LK:
            rows = RUNCACHE.get(key)
        if rows is None:
            rows = []
            try:
                with open(p) as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            r = json.loads(line)
                        except Exception:
                            continue
                        rows.append({"file": n, "id": r.get("id"), "mode": r.get("mode"),
                                     "seconds": r.get("seconds"), "wall": r.get("wall"),
                                     "n_tools": len(r.get("tools") or []),
                                     "n_turns": len(r.get("trace") or []),
                                     "has_entry": bool(r.get("entry")),
                                     "error": (r.get("error") or "")[:160]})
            except Exception:
                rows = []
            with RUNCACHE_LK:
                RUNCACHE.clear()
                RUNCACHE[key] = rows
        out.extend(rows)
    return out


def get_record(fname, rid):
    if "/" in fname or ".." in fname or not fname.endswith(".jsonl"):
        raise ValueError("bad file")
    p = os.path.join(ROOT, "repo", "runs", fname)
    if not os.path.exists(p):
        raise ValueError("no such file")
    with open(p) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("id") == rid:
                return r
    raise ValueError("no such id in %s" % fname)


def gt_map(ds):
    p = ds_file(ds, "gt.jsonl")
    if not p:
        return {}
    out = {}
    with open(p) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            out[r.get("id")] = r.get("entry") or r
    return out


def pdf2png(data_url, page=1, long_side=1600):
    """Rasterize one PDF page to a PNG data URL. Runs in the request thread:
    it is CPU-only and never touches the GPU, so it stays off the worker queue."""
    import pymupdf
    if "," in data_url[:64]:
        data_url = data_url.split(",", 1)[1]
    raw = base64.b64decode(data_url)
    doc = pymupdf.open(stream=raw, filetype="pdf")
    try:
        n = doc.page_count
        if not n:
            raise ValueError("PDF has no pages")
        i = max(1, min(int(page or 1), n)) - 1
        pg = doc[i]
        zoom = float(long_side) / max(float(pg.rect.width), float(pg.rect.height))
        zoom = max(0.5, min(zoom, 4.0))
        pix = pg.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
        return {"image": "data:image/png;base64," + base64.b64encode(pix.tobytes("png")).decode(),
                "pages": n, "page": i + 1, "w": pix.width, "h": pix.height}
    finally:
        doc.close()


# ---------------------------------------------------------------- http
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *a):
        sys.stderr.write("%s %s %s\n" % (time.strftime("%H:%M:%S"), self.address_string(), fmt % a))

    def send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(data)
        except Exception:
            pass

    def authed(self, q):
        if not ARGS.token:
            return True
        got = (q.get("token") or [""])[0] or self.headers.get("x-token", "")
        return got == ARGS.token

    def q(self):
        return parse_qs(urlparse(self.path).query)

    def body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if not n:
            return {}
        raw = self.rfile.read(n)
        try:
            return json.loads(raw.decode())
        except Exception:
            raise ValueError("body must be json")

    def do_GET(self):
        u = urlparse(self.path)
        q = self.q()
        p = u.path
        if p in ("/", "/index.html"):
            return self.send(200, HTML.encode(), "text/html; charset=utf-8")
        if not self.authed(q):
            return self.send(401, {"error": "need ?token= (or x-token header)"})
        try:
            if p in ("/health", "/api/health"):
                return self.send(200, health())
            if p == "/api/runs":
                return self.send(200, {"runs": list_runs()})
            if p == "/api/run":
                return self.send(200, get_record((q.get("file") or [""])[0], (q.get("id") or [""])[0]))
            if p == "/api/gt":
                return self.send(200, {"gt": gt_map((q.get("ds") or ["cord"])[0])})
            if p == "/api/jobs":
                with JOBLK:
                    return self.send(200, {"jobs": sorted(JOBS.values(), key=lambda j: -j["started"])})
            if p == "/api/job":
                jid = (q.get("id") or [""])[0]
                with JOBLK:
                    j = JOBS.get(jid)
                    j = dict(j) if j else None
                if not j:
                    return self.send(404, {"error": "no such job"})
                if j.get("record"):
                    try:
                        j["result"] = get_record("cord_web_%s.jsonl" % jid, jid)
                    except Exception as e:
                        j["result_error"] = str(e)[:200]
                return self.send(200, j)
            if p == "/api/compare":
                import uicmp
                ds = (q.get("ds") or ["cord"])[0]
                rid = (q.get("id") or [""])[0]
                rec_a = get_record((q.get("a") or [""])[0], rid)
                rec_b, fb = None, (q.get("b") or [""])[0]
                if fb:
                    try:
                        rec_b = get_record(fb, rid)
                    except Exception as e:
                        rec_b = {"id": rid, "error": str(e)[:200]}
                return self.send(200, uicmp.build(ds_file(ds, "gt.jsonl"), rid, rec_a, rec_b))
            if p == "/api/img":
                path = ds_img((q.get("ds") or ["cord"])[0], (q.get("id") or [""])[0])
                if not path:
                    return self.send(404, {"error": "no such image"})
                with open(path, "rb") as f:
                    return self.send(200, f.read(), "image/png")
            if p == "/api/upload":
                path = os.path.join(ROOT, "logs", "web", "uploads", re.sub(r"[^A-Za-z0-9_.-]", "", (q.get("name") or [""])[0]))
                if not path.startswith(os.path.join(ROOT, "logs", "web", "uploads")) or not os.path.exists(path):
                    return self.send(404, {"error": "no such upload"})
                with open(path, "rb") as f:
                    return self.send(200, f.read(), "image/png")
            return self.send(404, {"error": "no such path"})
        except Exception as e:
            return self.send(400, {"error": "%s: %s" % (type(e).__name__, str(e)[:300])})

    def do_POST(self):
        p = urlparse(self.path).path
        q = self.q()
        if not self.authed(q):
            return self.send(401, {"error": "need ?token= (or x-token header)"})
        try:
            b = self.body()
            if p == "/api/agent":
                img = data2img(b.get("image") or "")
                return self.send(200, {"job": new_agent_job(img, b.get("name") or "web")})
            if p == "/api/pdf2png":
                return self.send(200, pdf2png(b.get("file") or "", b.get("page") or 1))
            img = data2img(b.get("image") or "")
            if p == "/api/ocr":
                r = with_gpu(lambda: op_ocr(img, b.get("prompt") or "Text Recognition:",
                                            b.get("sample"), b.get("max_tokens")))
            elif p == "/api/region":
                box = b.get("box") or [0, 0, 1000, 1000]
                if not (isinstance(box, list) and len(box) == 4):
                    raise ValueError("box must be [x1,y1,x2,y2] in 0-1000")
                r = with_gpu(lambda: op_region(img, box, b.get("jev", True)))
            elif p == "/api/jev":
                txt = b.get("text")
                if not isinstance(txt, str) or not txt.strip():
                    raise ValueError("text required")
                target = img
                bx = b.get("box")
                if isinstance(bx, list) and len(bx) == 4 and list(bx) != [0, 0, 1000, 1000]:
                    crop, _px = AG.crop_box(img, bx)
                    if crop is not None:
                        target = crop
                r = with_gpu(lambda: op_jev(target, txt))
            elif p == "/api/v47":
                r = with_gpu(lambda: op_v47(img, b.get("prompt"), b.get("max_tokens")))
            else:
                return self.send(404, {"error": "no such path"})
            if r is None:
                return self.send(500, {"error": "empty result"})
            if isinstance(r, dict) and r.get("_error"):
                return self.send(502, r)
            return self.send(200, r)
        except ValueError as e:
            return self.send(400, {"error": str(e)[:300]})
        except Exception as e:
            return self.send(500, {"error": "%s: %s" % (type(e).__name__, str(e)[:400])})


HTML = r"""<!doctype html>
<html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>minicpm receipt console</title>
<style>
:root{--bg:#0d1017;--pan:#151a24;--pan2:#1b2230;--ln:#28303f;--fg:#dfe6f0;--dim:#8494ab;--ac:#5ad1b0;--warn:#e8b04a;--bad:#ef6a6a;--ok:#5ad18a}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:13px/1.55 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
header{display:flex;gap:14px;align-items:center;padding:9px 14px;background:var(--pan);border-bottom:1px solid var(--ln);position:sticky;top:0;z-index:9;flex-wrap:wrap}
h1{font-size:13px;margin:0;font-weight:600;letter-spacing:.03em}
.dot{display:inline-block;width:7px;height:7px;border-radius:50%;margin-right:4px;vertical-align:middle}
.up{background:var(--ok)}.down{background:var(--bad)}
.tabs{display:flex;gap:4px;margin-left:auto}
.tabs button{background:transparent;border:1px solid var(--ln);color:var(--dim);padding:4px 11px;border-radius:5px;cursor:pointer;font:inherit}
.tabs button.on{background:var(--ac);color:#06110d;border-color:var(--ac);font-weight:600}
main{padding:14px;max-width:1680px;margin:0 auto}
.pane{background:var(--pan);border:1px solid var(--ln);border-radius:8px;padding:12px;margin-bottom:12px}
.row{display:flex;gap:12px;align-items:flex-start;flex-wrap:wrap}
.col{flex:1;min-width:320px}
h2{font-size:11px;text-transform:uppercase;letter-spacing:.09em;color:var(--dim);margin:0 0 8px}
button.act{background:var(--pan2);border:1px solid var(--ln);color:var(--fg);padding:6px 11px;border-radius:5px;cursor:pointer;font:inherit;margin:0 4px 4px 0}
button.act:hover{border-color:var(--ac);color:var(--ac)}
button.act:disabled{opacity:.4;cursor:wait}
input,select,textarea{background:var(--pan2);border:1px solid var(--ln);color:var(--fg);border-radius:5px;padding:5px 8px;font:inherit;width:100%}
label{display:block;color:var(--dim);font-size:11px;margin:7px 0 3px}
pre{white-space:pre-wrap;word-break:break-word;background:var(--pan2);border:1px solid var(--ln);border-radius:6px;padding:9px;margin:0;max-height:340px;overflow:auto}
#drop{border:1.5px dashed var(--ln);border-radius:8px;padding:22px;text-align:center;color:var(--dim);cursor:pointer}
#drop.has{padding:0;border-style:solid;overflow:hidden;line-height:0;position:relative}
#drop img{max-width:100%;max-height:62vh;display:block}
#ov{position:absolute;left:0;top:0;pointer-events:none}
.boxinfo{font-size:11px;color:var(--dim);margin-top:5px}
table{border-collapse:collapse;width:100%;font-size:12px}
th,td{border-bottom:1px solid var(--ln);padding:4px 7px;text-align:left;vertical-align:top}
th{color:var(--dim);font-weight:500;font-size:11px;text-transform:uppercase;letter-spacing:.05em}
.mono{font-variant-numeric:tabular-nums}
.tag{display:inline-block;padding:0 5px;border-radius:3px;font-size:11px;background:var(--pan2);border:1px solid var(--ln);color:var(--dim)}
.good{color:var(--ok)}.bad{color:var(--bad)}.warn{color:var(--warn)}
.turn{border:1px solid var(--ln);border-radius:6px;padding:8px;margin-bottom:7px;background:var(--pan2)}
.turn h3{margin:0 0 5px;font-size:11px;color:var(--dim);font-weight:500}
.kv{display:grid;grid-template-columns:110px 1fr;gap:2px 9px;font-size:12px}
.kv b{color:var(--dim);font-weight:500}
.bar{height:5px;background:var(--pan2);border-radius:3px;overflow:hidden;border:1px solid var(--ln)}
.bar i{display:block;height:100%;background:var(--ac)}
.hide{display:none}
small{color:var(--dim)}

.big{width:100%;padding:14px;font-size:15px;font-weight:600;background:var(--ac,#5ad1b0);color:#06231d;border:0;border-radius:8px;cursor:pointer;margin-bottom:8px}
.big:disabled{opacity:.45;cursor:default}
.adv{margin-top:12px;border-top:1px solid var(--bd,#2a2f3a);padding-top:10px}
.pg{min-width:26px;padding:2px 6px;margin:0 2px}
.pg.on{border-color:var(--ac,#5ad1b0);color:var(--ac,#5ad1b0)}
.adv summary{cursor:pointer;color:var(--mu,#8b93a1);font-size:13px}
</style></head><body>
<header>
  <h1>minicpm receipt console</h1>
  <span id="hp"><span class="dot"></span>checking</span>
  <span class="mono" id="vram"></span>
  <span class="tabs">
    <button data-t="run" class="on">執行</button>
    <button data-t="res">結果</button>
    <button data-t="mon">監控</button>
  </span>
</header>
<main>
<section id="t-run">
  <div class="row">
    <div class="col" style="flex:1.1">
      <div class="pane">
        <h2>收據照片</h2>
        <div id="drop">把收據圖片拖進來、按這裡選檔、或 Ctrl+V 貼上<br><small>PNG / JPG / WEBP · 然後按下方「執行 OCR」，不用框選</small><input type="file" id="f" accept="image/*,application/pdf" class="hide"></div>
        <div class="boxinfo" id="boxinfo">尚未框選 — 在圖上拖曳可框一個區域（只對 OCR 框選 / Jev 生效）</div>
      </div>
    </div>
    <div class="col">
      <div class="pane">
        <h2>執行 <small id="ostat"></small></h2>
        <button class="big" id="go">執行 OCR</button>
        <div id="jobline" class="boxinfo"></div>
        <details class="adv">
          <summary>進階（prompt、框選、其他模式）</summary>
          <label>prompt（OCR / V47 用）</label>
          <input id="prompt" value="Text Recognition:">
          <div class="row" style="gap:8px">
            <div style="flex:1"><label>max_tokens</label><input id="mt" value="2048"></div>
            <div style="flex:1"><label>box（0-1000，留預設全圖）</label><input id="boxv" value="0,0,1000,1000"></div>
          </div>
          <div style="margin-top:11px">
            <button class="act" data-op="ocr">OCR 全圖</button>
            <button class="act" data-op="region">OCR 框選＋Jev</button>
            <button class="act" data-op="ocrs">OCR 全圖（sampling）</button>
            <button class="act" data-op="jev">Jev 評分</button>
            <button class="act" data-op="v47">V47 單次</button>
            <button class="act" data-op="agent" style="border-color:var(--warn);color:var(--warn)">完整 agent（90-300s）</button>
          </div>
          <label>Jev 要評的文字（會用上面框選的區域，沒框就用全圖）</label>
          <textarea id="jevtext" rows="3" placeholder="貼要驗證的文字"></textarea>
        </details>
      </div>
      <div class="pane"><h2>輸出</h2><pre id="out">—</pre></div>
    </div>
  </div>
</section>
<section id="t-res" class="hide">
  <div class="pane">
    <h2>結果瀏覽器</h2>
    <div class="row">
      <div style="flex:1"><label>run 檔（我們）</label><select id="fA"></select></div>
      <div style="flex:1"><label>對照 run 檔（作者）</label><select id="fB"></select></div>
      <div style="flex:1"><label>receipt</label><select id="rid"></select></div>
      <div style="flex:0"><label>&nbsp;</label><button class="act" id="load">載入</button></div>
    </div>
    <div class="row" style="margin-top:9px">
      <div style="flex:1"><label>GT run 檔</label><select id="fG"></select></div>
      <div style="flex:1"><label>GT 欄位</label><input id="gtf" value="items,subtotal,tax,service,discount,total"></div>
    </div>
  </div>
  <div class="row">
    <div class="col" style="flex:0 0 340px"><div class="pane"><h2>照片</h2><div id="rimg"></div><div id="rmeta" class="boxinfo"></div></div></div>
    <div class="col"><div class="pane"><h2>欄位對照</h2><div id="cmp"></div></div></div>
  </div>
  <div class="pane"><h2>逐 turn（content 與 thinking 分開；空欄位是老實的空）</h2><div id="turns"></div></div>
</section>
<section id="t-mon" class="hide">
  <div class="pane"><h2>堆疊</h2><div id="mh"></div></div>
  <div class="pane"><h2>工作</h2><div id="mj"></div></div>
  <div class="pane"><h2>/health 原始</h2><pre id="mraw"></pre></div>
</section>
</main>
<script>
"""
HTML += r"""
let TOK = localStorage.getItem('mcTok') || '';
if(!TOK){ TOK = prompt('console token') || ''; localStorage.setItem('mcTok', TOK); }
const $=s=>document.querySelector(s);
async function api(p,opt){ opt=opt||{}; const sep=p.includes('?')?'&':'?';
  const r=await fetch(p+sep+'token='+encodeURIComponent(TOK),opt);
  const j=await r.json().catch(()=>({error:'non-json '+r.status}));
  if(!r.ok) throw new Error(j.error||('http '+r.status)); return j; }
function post(p,b){ return api(p,{method:'POST',headers:{'content-type':'application/json','x-token':TOK},body:JSON.stringify(b)}); }
const esc=s=>String(s==null?'':s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
document.querySelectorAll('.tabs button').forEach(b=>b.onclick=()=>{
  document.querySelectorAll('.tabs button').forEach(x=>x.classList.toggle('on',x===b));
  ['run','res','mon'].forEach(t=>$('#t-'+t).classList.toggle('hide',t!==b.dataset.t));
  if(b.dataset.t==='res') initRes();
  if(b.dataset.t==='mon') mon(); });
let H=null;
async function health(){ try{ H=await api('/health'); }catch(e){ H={error:e.message}; }
  const s=(H||{}).servers||{}; let h='';
  for(const k of ['ocr','jev','v47']) h+=`<span class="dot ${s[k]&&s[k].up?'up':'down'}"></span>${k} `;
  $('#hp').innerHTML=h; const g=(H||{}).gpu||{};
  $('#vram').textContent=g.used_mib!=null?`VRAM ${Math.round(g.used_mib)}/${Math.round(g.total_mib)} MiB · free ${Math.round(g.free_mib)} · 排隊 ${H.waiting||0}`:''; }
health(); setInterval(health,4000);
let DATA=null,BOX=null,imgEl=null,drag=null;
const drop=$('#drop');
drop.onclick=()=>{ if(!DATA) $('#f').click(); };
$('#f').onchange=e=>loadBlob(e.target.files[0]);
['dragover','dragenter'].forEach(t=>drop.addEventListener(t,e=>{e.preventDefault();drop.style.borderColor='var(--ac)';}));
['dragleave','drop'].forEach(t=>drop.addEventListener(t,e=>{e.preventDefault();drop.style.borderColor='';}));
drop.addEventListener('drop',e=>loadBlob(e.dataTransfer.files[0]));
document.addEventListener('paste',e=>{ const it=[...((e.clipboardData||{}).items||[])].find(i=>i.type.startsWith('image/')); if(it) loadBlob(it.getAsFile()); });
let PDFSRC=null;
function loadBlob(b){ if(!b) return; const isPdf=(b.type==='application/pdf'||/\.pdf$/i.test(b.name||''));
  const r=new FileReader();
  r.onload=async()=>{ if(!isPdf){ PDFSRC=null; return setImg(r.result); }
    PDFSRC=r.result; $('#boxinfo').textContent='PDF \u8f49\u5716\u4e2d\u2026';
    try{ const d=await post('/api/pdf2png',{file:PDFSRC,page:1});
      setImg(d.image); pageBar(d);
    }catch(e){ PDFSRC=null; $('#boxinfo').textContent='PDF \u8f49\u5716\u5931\u6557\uff1a'+e.message; } };
  r.readAsDataURL(b); }
function pageBar(d, act){ if(d.pages<2){ $('#boxinfo').textContent='\u5df2\u8f49\u5716 '+d.w+'\u00d7'+d.h+' \u00b7 \u76f4\u63a5\u6309\u300c\u57f7\u884c OCR\u300d'; return; }
  let h='PDF \u5171 '+d.pages+' \u9801\uff0c\u9ede\u9078\u8981\u8b80\u7684\u4e00\u9801\uff1a';
  for(let i=1;i<=Math.min(d.pages,16);i++) h+='<button class="pg" data-pg="'+i+'">'+i+'</button> ';
  $('#boxinfo').innerHTML=h; markPg(act||1);
  document.querySelectorAll('.pg').forEach(x=>x.onclick=async()=>{ const k=+x.dataset.pg;
    $('#boxinfo').textContent='\u8f49\u7b2c '+k+' \u9801\u2026';
    try{ const dd=await post('/api/pdf2png',{file:PDFSRC,page:k}); setImg(dd.image); pageBar(dd, k); }
    catch(e){ $('#boxinfo').textContent='\u8f49\u5716\u5931\u6557\uff1a'+e.message; } }); }
function markPg(k){ document.querySelectorAll('.pg').forEach(y=>y.classList.toggle('on',+y.dataset.pg===k)); }
function setImg(u){ DATA=u; drop.classList.add('has'); drop.innerHTML='<img id="im"><canvas id="ov"></canvas>';
  imgEl=$('#im'); imgEl.src=u; imgEl.onload=sizeOv; BOX=null; $('#boxv').value='0,0,1000,1000';
  $('#boxinfo').textContent='已載入 — 在圖上拖曳可框區域'; $('#out').textContent='—'; }
function sizeOv(){ const c=$('#ov'); if(!c) return; c.width=imgEl.clientWidth; c.height=imgEl.clientHeight; drawOv(); }
function drawOv(){ const c=$('#ov'); if(!c) return; const g=c.getContext('2d'); g.clearRect(0,0,c.width,c.height);
  if(!BOX) return; g.strokeStyle='#5ad1b0'; g.lineWidth=1.5;
  g.strokeRect(BOX[0]/1000*c.width,BOX[1]/1000*c.height,(BOX[2]-BOX[0])/1000*c.width,(BOX[3]-BOX[1])/1000*c.height); }
function drawRect(a,b,x,y){ const c=$('#ov'); if(!c) return; const g=c.getContext('2d'); drawOv();
  g.strokeStyle='#e8b04a'; g.setLineDash([4,3]); g.strokeRect(Math.min(a,x),Math.min(b,y),Math.abs(x-a),Math.abs(y-b)); g.setLineDash([]); }
drop.addEventListener('mousedown',e=>{ if(!DATA) return; const r=drop.getBoundingClientRect(); drag=[e.clientX-r.left,e.clientY-r.top]; });
drop.addEventListener('mousemove',e=>{ if(!drag) return; const r=drop.getBoundingClientRect(); drawRect(drag[0],drag[1],e.clientX-r.left,e.clientY-r.top); });
drop.addEventListener('mouseup',e=>{ if(!drag) return; const r=drop.getBoundingClientRect();
  const w=imgEl.clientWidth||1,h=imgEl.clientHeight||1; let b=[drag[0],drag[1],e.clientX-r.left,e.clientY-r.top]; drag=null;
  BOX=[b[0]/w*1000,b[1]/h*1000,b[2]/w*1000,b[3]/h*1000].map(v=>Math.round(Math.max(0,Math.min(1000,v))));
  if(BOX[2]<BOX[0]){const t=BOX[0];BOX[0]=BOX[2];BOX[2]=t;} if(BOX[3]<BOX[1]){const t=BOX[1];BOX[1]=BOX[3];BOX[3]=t;}
  $('#boxv').value=BOX.join(','); $('#boxinfo').textContent='box = '+BOX.join(', ')+'  (0-1000)'; drawOv(); });
function boxNow(){ const v=$('#boxv').value.split(',').map(Number); return (v.length===4&&v.every(n=>isFinite(n)))?v:[0,0,1000,1000]; }
async function run(op){ if(!DATA) return alert('先載入圖片');
  const bs=[...document.querySelectorAll('[data-op],#go')]; bs.forEach(b=>b.disabled=true); $('#ostat').textContent='執行中…'; const t0=Date.now();
  try{ let r;
    if(op==='ocr') r=await post('/api/ocr',{image:DATA,prompt:$('#prompt').value});
    else if(op==='ocrs') r=await post('/api/ocr',{image:DATA,prompt:$('#prompt').value,sample:true});
    else if(op==='region') r=await post('/api/region',{image:DATA,box:boxNow()});
    else if(op==='jev') r=await post('/api/jev',{image:DATA,text:$('#jevtext').value,box:boxNow()});
    else if(op==='v47') r=await post('/api/v47',{image:DATA,prompt:$('#prompt').value,max_tokens:+$('#mt').value||2048});
    else if(op==='agent'){ r=await post('/api/agent',{image:DATA,name:'web'});
      $('#jobline').textContent='job '+r.job+' 已排隊（每 5 秒更新，完整 agent 約 90-300 秒）'; poll(r.job);
      bs.forEach(b=>b.disabled=false); return; }
    $('#ostat').textContent=((Date.now()-t0)/1000).toFixed(1)+'s'; $('#out').textContent=JSON.stringify(r,null,1);
  }catch(e){ $('#ostat').textContent='失敗'; $('#out').textContent='ERROR '+e.message; }
  bs.forEach(b=>b.disabled=false); }
document.querySelectorAll('[data-op]').forEach(b=>b.onclick=()=>run(b.dataset.op));
$('#go').onclick=()=>run('ocr');
async function poll(jid){ try{ const j=await api('/api/job?id='+encodeURIComponent(jid));
    $('#jobline').textContent='job '+jid+' — '+j.state+(j.wall?(' — '+j.wall+'s'):'');
    if(j.result){ $('#out').textContent=JSON.stringify(j.result,null,1); $('#ostat').textContent='完成'; return; }
    if(j.state==='failed'){ $('#out').textContent='FAILED — 見 '+j.log; return; }
  }catch(e){ $('#jobline').textContent='job '+jid+' 查詢失敗: '+e.message; return; }
  setTimeout(()=>poll(jid),5000); }
let RUNS=null,RESINIT=false;
async function initRes(){ if(RESINIT) return; RESINIT=true;
  try{ const d=await api('/api/runs'); RUNS=d.runs||[]; }catch(e){ return $('#t-res .pane').innerHTML='<span class=bad>'+esc(e.message)+'</span>'; }
  const files=[...new Set(RUNS.map(r=>r.file))].sort();
  const opt=files.map(f=>`<option>${esc(f)}</option>`).join('');
  $('#fA').innerHTML=opt; $('#fB').innerHTML=opt; $('#fG').innerHTML=opt;
  const has=f=>files.includes(f);
  $('#fA').value=has('cord_agentfix.jsonl')?'cord_agentfix.jsonl':files[0];
  $('#fB').value=has('cord_agent.jsonl')?'cord_agent.jsonl':files[0];
  $('#fG').value=$('#fB').value;
  fillIds(); $('#fA').onchange=fillIds; $('#load').onclick=loadCmp; }
function fillIds(){ const f=$('#fA').value;
  const ids=[...new Set(RUNS.filter(r=>r.file===f).map(r=>r.id))].sort();
  $('#rid').innerHTML=ids.map(i=>`<option>${esc(i)}</option>`).join(''); }
const norm=v=>v==null?'':String(v).replace(/\s+/g,' ').trim();
const itemTxt=e=>((e||{}).items||[]).map(i=>norm(i.name)+' x'+norm(i.qty)+' ='+norm(i.price)).join(' | ');
function cell(gv,av){ const a=norm(av),g=norm(gv); if(!a&&a!=='') return '<span class=bad>—</span>';
  return a===g?'<span class=good>'+esc(a)+'</span>':'<span class=bad>'+esc(a)+'</span>'; }
function mark(f, v){ if(!f) return '<small>&mdash;</small>';
  if(f.ok === null || f.ok === undefined) return esc(v) || '<small>&mdash;</small>';
  return f.ok ? '<span class=good>'+esc(v)+' &#10003;</span>'
              : '<span class=bad>'+esc(v)+' &#10007; (GT '+esc(f.gold)+')</span>'; }
function badge(n, x){ if(!x || x.error) return '<span class=tag>'+n+': \u7121\u8cc7\u6599</span> ';
  return '<span class=tag>'+n+' '+(x.exact?'<span class=good>exact</span>':'<span class=bad>miss</span>')
    +' &middot; item_f1 '+x.item_f1+' &middot; price_f1 '+x.price_f1+' &middot; '+x.reads+' \u8b80\u53d6'
    +' &middot; '+x.turns+' turn &middot; '+x.seconds+'s '
    +(x.flagged?'&middot; <span class=warn>\u5df2\u6a19\u8a18\u5f85\u8907\u6838</span>':'')+'</span> '; }
function itemsTable(g, a, b){ let t='<table><tr><th>#</th><th>GT</th><th>qty</th><th>price</th><th>A</th><th>qty</th><th>price</th><th>B</th><th>qty</th><th>price</th></tr>';
  const n=Math.max(g.length,a.length,b.length);
  for(let i=0;i<n;i++){ const gi=g[i]||{}, ai=a[i]||{}, bi=b[i]||{};
    t+='<tr><td>'+(i+1)+'</td><td class=mono>'+esc(gi.name||'')+'</td><td class=mono>'+esc(gi.qty||'')+'</td><td class=mono>'+esc(gi.price||'')
      +'</td><td class=mono>'+esc(ai.name||'')+'</td><td class=mono>'+esc(ai.qty||'')+'</td><td class=mono>'+esc(ai.price||'')
      +'</td><td class=mono>'+esc(bi.name||'')+'</td><td class=mono>'+esc(bi.qty||'')+'</td><td class=mono>'+esc(bi.price||'')+'</td></tr>'; }
  return t+'</table>'; }
function turns(tr){ let u='';
  for(const x of tr){ const tm=x.timings||{}, tc=x.tool_calls||[];
    u+='<div class="turn"><h3>turn '+x.turn+' \u00b7 \u751f\u6210 '+(tm.predicted_n||0)+' tok / '+Math.round(tm.predicted_ms||0)+'ms \u00b7 prompt '
      +(tm.prompt_n||0)+' tok \u00b7 \u5de5\u5177 '+tc.length+(x.leaked_tool_call_markers?' \u00b7 <span class=warn>\u6e05\u6389\u904e\u5916\u6d29\u6a19\u8a18</span>':'')+'</h3>';
    u+='<div class="kv"><b>content</b><span>'+(x.content?esc(x.content):'<small>\uff08\u7a7a\uff09</small>')+'</span>';
    u+='<b>thinking</b><span>'+(x.thinking?esc(String(x.thinking).slice(0,1500)):'<small>\uff08\u7a7a\uff09</small>')+'</span></div>';
    if(tc.length) u+='<pre>'+tc.map(c=>esc((c.function||{}).name)+' '+esc((c.function||{}).arguments)).join('\n')+'</pre>';
    u+='</div>'; }
  return u||'<small>\u7121 trace</small>'; }

async function loadCmp(){ const id=$('#rid').value, fA=$('#fA').value, fB=$('#fB').value;
  $('#rimg').innerHTML='<img src="/api/img?ds=cord&id='+encodeURIComponent(id)+'&token='+encodeURIComponent(TOK)+'" style="max-width:100%">';
  const d=await api('/api/compare?ds=cord&id='+encodeURIComponent(id)+'&a='+encodeURIComponent(fA)+'&b='+encodeURIComponent(fB)).catch(e=>({_e:e.message}));
  if(d._e){ $('#cmp').innerHTML='<span class=bad>'+esc(d._e)+'</span>'; $('#turns').innerHTML=''; return; }
  const G=d.gt_display||{}, A=d.a||{}, B=d.b||{};
  $('#rmeta').innerHTML=badge('A',A)+(d.b?badge('B',B):'');
  let t='<table><tr><th>\u6b04\u4f4d</th><th>GT</th><th>A '+esc(fA)+'</th>'+(d.b?'<th>B '+esc(fB)+'</th>':'')+'</tr>';
  for(const f of ['total','subtotal','tax'])
    t+='<tr><td>'+f+'</td><td class=mono>'+esc(G[f]||'')+'</td><td class=mono>'+mark(A.fields&&A.fields[f],(A.fields[f]||{}).shown)+'</td>'
      +(d.b?'<td class=mono>'+mark(B.fields&&B.fields[f],(B.fields[f]||{}).shown)+'</td>':'')+'</tr>';
  t+='<tr><td>discount</td><td class=mono>'+esc(G.discount||'')+'</td><td class=mono>'+esc((A.entry||{}).discount||'')+'</td>'
    +(d.b?'<td class=mono>'+esc((B.entry||{}).discount||'')+'</td>':'')+'</tr></table>';
  t+=itemsTable(G.items||[], A.items||[], B.items||[]);
  const rv=(A.review||[]); if(rv.length) t+='<div class=note>\u5f85\u8907\u6838\u6a19\u8a18\uff1a'+esc(JSON.stringify(rv).slice(0,600))+'</div>';
  $('#cmp').innerHTML=t;
  $('#turns').innerHTML=turns(A.trace||[]); }


async function mon(){ const h=await api('/health').catch(e=>({error:e.message}));
  $('#mraw').textContent=JSON.stringify(h,null,1);
  const s=h.servers||{}; let t='<table><tr><th>server</th><th>url</th><th>狀態</th></tr>';
  for(const k of ['ocr','jev','v47']) t+=`<tr><td>${k}</td><td class="mono">${esc((s[k]||{}).url||'')}</td><td class="${(s[k]||{}).up?'good':'bad'}">${(s[k]||{}).up?'up':'DOWN'}</td></tr>`;
  $('#mh').innerHTML=t+'</table>';
  const g=h.gpu||{}; $('#mh').innerHTML+=`<div class="boxinfo">VRAM ${Math.round(g.used_mib||0)} / ${Math.round(g.total_mib||0)} MiB · 同時上限 ${h.max_concurrent} · 排隊 ${h.waiting||0}</div>`;
  const j=h.jobs||[]; let u='<table><tr><th>id</th><th>狀態</th><th>秒</th><th>紀錄</th></tr>';
  for(const x of j) u+=`<tr><td class="mono">${esc(x.id)}</td><td class="${x.state==='done'?'good':(x.state==='failed'?'bad':'warn')}">${esc(x.state)}</td><td class="mono">${x.wall||''}</td><td class="mono"><small>${esc(x.record||x.log||'')}</small></td></tr>`;
  $('#mj').innerHTML=u+'</table>'; }
setInterval(()=>{ if(!$('#t-mon').classList.contains('hide')) mon(); },5000);
</script></body></html>"""


def main():
    global ARGS, ROOT, GPU
    ap = argparse.ArgumentParser(description="minicpm receipt console")
    ap.add_argument("--bind", default="127.0.0.1", help="leave 127.0.0.1 unless you mean to expose it")
    ap.add_argument("--port", type=int, default=18700)
    ap.add_argument("--token", default="", help="required for any non-localhost bind")
    ap.add_argument("--max-concurrent", type=int, default=1)
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    ARGS = ap.parse_args()
    ROOT = os.path.abspath(ARGS.root)
    GPU = threading.Semaphore(max(1, ARGS.max_concurrent))
    if ARGS.max_concurrent > 1:
        print("note: --max-concurrent >1 ignored, the jev renderer is single-threaded")
    threading.Thread(target=gpu_worker, daemon=True).start()
    load_stack()
    if ARGS.bind not in ("127.0.0.1", "localhost") and not ARGS.token:
        sys.exit("refusing to bind %s without --token" % ARGS.bind)
    print("uiserve http://%s:%d  root=%s  concurrent=%d" % (ARGS.bind, ARGS.port, ROOT, ARGS.max_concurrent))
    print("stack: ocr=%s jev=%s v47=%s" % (CL.OCR, CL.JEV, CL.V47))
    sys.stdout.flush()
    ThreadingHTTPServer((ARGS.bind, ARGS.port), H).serve_forever()


if __name__ == "__main__":
    main()
