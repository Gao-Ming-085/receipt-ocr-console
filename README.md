# Receipt OCR Console

**EN** — A single-file browser console for a local MiniCPM receipt-OCR stack. Drop a receipt
photo (or PDF) and drive three loopback-only `llama-server` models from any machine on your
private network: OCR, region crop + verifier, a thinking VLM one-shot, and a full multi-turn
tool-calling agent. Plus a results browser with ground-truth diffing and a GPU-stack monitor.
Pure Python stdlib on the server; no build step, no framework, no CDN.

**中文** — 把只綁 `127.0.0.1` 的三台本地模型服務變成一個瀏覽器控制台。丟一張收據照片（或 PDF）
進去就能跑 OCR、框選＋驗證器、思考型 VLM 單次、以及完整的多輪 tool-calling agent；另有附
ground-truth 比對的結果瀏覽器與 GPU 監控。伺服器端純 stdlib，沒有框架、沒有前端建置、不抓 CDN。

```
your laptop / phone (same private network)
        │  http://<private-ip>:18700/   token-gated
        ▼
┌──────────────────────────────────────────────┐
│ uiserve.py   (stdlib http.server, one file)  │
│   · static page + JSON API                   │
│   · one GPU worker thread  ← serialises VRAM │
│   · PDF → PNG (pymupdf, CPU only)            │
└───────┬───────────────┬───────────────┬──────┘
        ▼               ▼               ▼
  127.0.0.1:18610  127.0.0.1:18611  127.0.0.1:18612
  OCR model        verifier model   thinking VLM
        (all three bind loopback only; the console is the only door)
```

## 為什麼需要它

三台模型服務只綁 `127.0.0.1`，要試一張新照片就得先 scp 到主機、再 ssh 進去跑腳本。
這個控制台把那道門檻拿掉：**開瀏覽器、丟檔案、按執行**。

它刻意**不自己組任何 inference URL**。所有模型呼叫都走上游 repo 既有的 `clients.py` /
`agent.py`，「怎麼跟模型說話」在全專案只有一份定義。

## 需求

- 上游：一個 `repo/agent/clients.py`、`repo/agent/agent.py`、`repo/tests/score.py` 的收據評測 repo
  （本專案放進該 repo 的 `repo/tests/` 下即可，路徑假設見「安裝」）
- Python 3.10+，`Pillow`
- 三台已啟動的 `llama-server`（或任何 `clients.py` 指向的相容服務）
- 可選：`pymupdf`（吃 PDF）、`playwright`（結果分頁的截圖渲染與本專案的 QA）

## 安裝

```bash
# 假設你的評測 repo 長這樣（uiserve.py 用 __file__ 的兩層父目錄當 ROOT）：
#   <project>/repo/tests/uiserve.py
#   <project>/repo/tests/uiserve.sh
#   <project>/repo/tests/uicmp.py
#   <project>/repo/agent/clients.py
cp uiserve.py uiserve.sh uicmp.py <project>/repo/tests/
chmod +x <project>/repo/tests/uiserve.sh
```

## 執行

```bash
cd <project>
./repo/tests/uiserve.sh start      # 預設 127.0.0.1:18700，只有本机能连
./repo/tests/uiserve.sh status
./repo/tests/uiserve.sh token      # 印出自動產生的 token
./repo/tests/uiserve.sh stop
```

要讓其他裝置連入，綁一個**你自己控制的私網位址**（VPN／tailnet／內網 IP）：

```bash
BIND=100.x.y.z PORT=18700 ./repo/tests/uiserve.sh start
```

**絕對不要 `BIND=0.0.0.0`。** 需要跨網段就放 Tailscale/VPN 那一側，不要開 LAN 或公網。

## 安全模型

| 項目 | 做法 |
|---|---|
| 綁定位址 | 預設 `127.0.0.1`。`--bind` 非 loopback 而沒給 token 時**直接拒絕啟動** |
| 認證 | 啟動時從 `/dev/urandom` 產生 28 字元 token 存 `logs/web/token`（`umask 077`）；所有 `/api/*` 都要 `?token=` 或 `x-token` |
| 例外 | 靜態頁面 `/` 不需要 token——它是一個不含資料的空殼，資料全在 `/api/*` 後面 |
| 並行 | `--max-concurrent 1`：三台模型共用一張 12G VRAM 的卡，併發會 OOM |
| 上傳 | 只收圖片與 PDF；PDF 在伺服器端轉成 PNG 後才進模型 |
| 日誌 | `logs/web/` 建議加進你上遊 repo 的 `.gitignore` |

## 使用流程（三步）

1. 把收據 **PDF 或圖片**拖進「執行」分頁（或 `Ctrl+V` 貼上）
2. 多頁 PDF 就點一下要讀的那一頁
3. 按 **執行 OCR**

其他六種模式（框選＋驗證器、sampling、驗證器評分、VLM 單次、完整 agent、prompt／max_tokens／box）
收在同分頁摺疊的「**進階**」裡。預設走全圖，**不需要框選**。

「結果」分頁可選過往 run，顯示欄位級 ground-truth 判定；「監控」分頁看三台服務的
`/props`、VRAM、agent queue 深度。

## API

全部 POST 收 JSON、GET 收 query string，皆需 token。

| 路由 | 用途 |
|---|---|
| `GET /api/health` | 存活與設定 |
| `GET /api/monitor` | 三台服務 `/props`、VRAM、queue 深度 |
| `GET /api/runs` | 過往 run 清單 |
| `GET /api/run?ds=&id=` | 單個 run 的輸出 |
| `GET /api/img?ds=&id=` | 該 run 的輸入圖 |
| `GET /api/compare?ds=&id=` | 欄位級 GT 判定 |
| `POST /api/pdf2png` | `{file: <dataURL>, page: n}` → PNG dataURL ＋頁數 |
| `POST /api/ocr` | `{image, prompt, sample, max_tokens}` |
| `POST /api/region` | 框選 OCR ＋驗證器 |
| `POST /api/jev` | 驗證器評分 |
| `POST /api/v47` | 思考型 VLM 單次 |
| `POST /api/agent` | 送出完整 agent 任務（非同步） |
| `GET /api/job?id=` | agent 任務進度 |

## PDF 支援

伺服器端用 `pymupdf` 把頁面光柵化（長邊上限 1600px），**只吃第一頁以外的頁碼會自動夾到範圍內**。
這步純 CPU，不進 GPU queue。

上游 venv 若是 `uv` 建的，通常**沒有 pip**，要用 uv：

```bash
uv pip install --python <project>/venv/bin/python pymupdf
```

注意 `pymupdf` 這個 meta 套件會連帶拉進 `onnxruntime`、`networkx`、`protobuf` 等約 9 個套件
（約 +200MB）。只要核心可先移除多餘的：

```bash
uv pip uninstall --python <project>/venv/bin/python \
  pymupdf-layout pymupdf4llm tabulate onnxruntime networkx protobuf psutil flatbuffers
```

不想在伺服器裝任何東西，就把 PDF 在客戶端轉成圖片再上傳；伺服器只收圖片的路徑完全不受影響。

## 八個真的咬到我的坑

留下來省你時間。前四條是**「別假設，去查」**，後四條是實作陷阱。

1. **`serve.sh` 不是真正的啟動檔。** repo 裡的 docker 版啟動腳本跟實際跑的東西不一樣——
   實際是原生 `llama-server`。查法：`tr '\0' ' ' < /proc/<pid>/cmdline`。
   照 `serve.sh` 去改參數會改到一個沒在跑的檔案。
2. **`--jinja` 是 no-op。** 這個 llama.cpp build 預設就啟用 jinja 模板，加不加一樣。
   查法：`llama-server --help` ＋ 比對 `/props` 回來的模板雜湊。我曾經花時間假設「少了 `--jinja`
   導致輸出空」，量出來是錯的。
3. **OCR 模型的 `--reasoning off` 是多餘的。** `/props` 顯示 `reasoning_format: "none"`、
   `supports_reasoning_effort: false`——它根本沒有 reasoning 通道可關。
4. **「content 全空」是錯的。** 我一度斷言某個模型的輸出 100% 空 content；實際統計是
   53/121 同時有 content＋thinking、53 兩者皆空、4 只有 content、11 兩者皆空＝**44% 空**。
   結論：先寫十行統計再下判斷。
5. **playwright 的 sync API 綁死起始執行緒。** `ThreadingHTTPServer` 每個 request 一條執行緒，
   結果「第一次呼叫正常、之後每次換執行緒就炸」。解法：**一條常駐 GPU worker 執行緒 ＋
   `queue.Queue`**，所有模型呼叫都丟同一條。
6. **semaphore 重複 acquire 會死鎖。** `GPU.acquire()` 之後又 `with GPU:`，在
   `--max-concurrent 1` 下永遠卡死。封裝成只用 `with_gpu(fn)`。
7. **內嵌 JS 要用 Python 的 raw string。** 一般字串裡 JS 的 `\s`、`\n` 會被 Python 先吃掉。
   整段 HTML 用 `r"""…"""`，分段時記得「關一段、再開一段」。
8. **重繪會把鄰居一起清掉。** 截圖預覽與分頁選單同掛在一個容器時，`el.textContent = …`
   會連同選單按鈕一起抹除——第一次載入順序剛好正確，所以 bug 只在「切頁」時才浮現。

另有兩個資料面的小坑：ground truth 的欄位是 `gt_parse` 不是 `entry`；比對前一定要過
`score.digits()`／`score.name_key()` 正規化，否則全是假陽性。

## 怎麼驗的

沒有 GUI 也能做瀏覽器 QA：用 `playwright` 的 headless chromium 載入頁面、收 `pageerror`、
把三個分頁點一遍、截圖。上面第 8 條就是這樣被抓出來的。

```bash
python - <<'PY'
from playwright.sync_api import sync_playwright
with sync_playwright() as pw:
    b = pw.chromium.launch(); pg = b.new_page()
    errs = []; pg.on("pageerror", errs.append)
    pg.on("dialog", lambda d: d.accept(open("logs/web/token").read().strip()))
    pg.goto("http://127.0.0.1:18700/", wait_until="load")
    pg.set_input_files("#f", "receipt.pdf")      # 丟檔
    pg.click("#go"); pg.wait_for_timeout(9000)   # 執行
    print(pg.inner_text("#out")); print("errors:", errs)
    b.close()
PY
```

## 極簡部署（不想用 wrapper）

```bash
python repo/tests/uiserve.py --bind 127.0.0.1 --port 18700 \
  --token "$(openssl rand -base64 32 | tr -dc 'A-Za-z0-9' | head -c 28)" --max-concurrent 1
```

## 這個專案不做的事

- 不做多用戶、不做權限分級——它是**一個人在自己私網用的內部工具**，要公開暴露請自己加 reverse proxy ＋ auth
- 不碰你的模型、不動你的 `data/`／`models/`、不寫任何上游檔案（只新增三個檔）
- 不自訂 inference 端點（見「為什麼需要它」）
- 沒有前端框架，也沒有建置步驟；代價是 HTML/JS 全在一個字串裡，要改樣式請自備耐心

## 檔案

| 檔 | 行 | 內容 |
|---|---|---|
| `uiserve.py` | ~770 | 伺服器、三個分頁的 HTML/JS、GPU worker、PDF 轉換 |
| `uiserve.sh` | ~40 | start／stop／status／token，含 token 自動產生 |
| `uicmp.py` | ~70 | 欄位級 GT 判定（**故意 import 上游 `score.py`**，不複製一份判定邏輯） |

## License

未附授權條款。
