# 下载链路修复实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 修复步骤①下载两个故障：cookies 会话被 YouTube 拒绝时匿名回退（download_service）、yt-dlp 升级 2026.11.23（含 requirements pin）、run.sh 注入 macOS 系统代理为环境变量。

**Architecture:** 三处独立小改：v2 `download_service._sync_download` 内窄匹配回退（TDD，mock yt_dlp.YoutubeDL）；SmartSubtitleSync venv 升级 yt-dlp 并改 pin；run.sh 在启动 main.py 前解析 `scutil --proxy` 并按端口存活探测决定 export。

**Tech Stack:** pytest（v2 子树 asyncio 用例 + mock.patch）、uv pip、bash/scutil/nc。

**Spec:** `docs/superpowers/specs/2026-11-26-download-fix-design.md`

## Global Constraints

- v2 子树测试命令：在 `SmartSubtitleSync/` 下 `.venv/bin/python -m pytest video_translator/tests -q`（全 mock 不联网）。
- 回退匹配串固定 `"page needs to be reloaded"`（大小写不敏感比较），仅当 ydl_opts 含 `cookiesfrombrowser`；只重试一次；重试 opts 去掉 cookiesfrombrowser、其余原样保留。
- yt-dlp 目标版本 `2026.11.23`（requirements.txt:69 同步）。
- run.sh 保持 `set -euo pipefail` 语义：代理解析失败不得导致脚本退出（探测放 `if` 条件内）。
- 注释默认不写。
- 提交策略沿用上一计划裁定（方案 b）：全部改动留在工作区由用户下次提交一并处理，不单独提交。

## Review Focus

1. 其它 DownloadError（网络超时/格式缺失）不应触发匿名回退 —— 测试：mock 抛不含匹配串的 DownloadError，断言原样上抛且 YoutubeDL 只构造一次。
2. cookiesfrombrowser 未配置时即便错误串匹配也不应"回退"（无可去项，避免无意义二次请求）—— 测试：opts 无 cookies 时错误直接上抛。
3. 回退成功后仍走完 playlist 解包/文件名解析/input.mp4 重命名全链路 —— 测试：回退路径返回的 info 走到 rename，断言返回 path 为 input.mp4。
4. Clash 未运行时 run.sh 不得 export 死代理地址（否则 bilibili 等国内源全挂）—— 手工验证：`HTTPSProxy` 指向但端口关时不注入（nc 探测）；无法自动化（依赖系统状态），实现走 review 代码审读 + 现场验证注入与非注入两态。
5. 升级 yt-dlp 后 EJS opts（js_runtimes/remote_components）仍被接受 —— 升级后跑 v2 子树套件 + 真实网络冒烟覆盖。

---

### Task 1: download_service cookies 匿名回退（TDD）

**Files:**
- Modify: `SmartSubtitleSync/video_translator/video_translator/services/download_service.py`（`_sync_download` 87-101 段）
- Test: `SmartSubtitleSync/video_translator/tests/test_download_service.py`

**Interfaces:**
- Consumes: `_sync_download(url: str, ydl_opts: dict, output_dir: Path) -> dict`（既有）；`yt_dlp.utils.DownloadError`（调用时 import）。
- Produces: 行为不变的 `_sync_download` 签名；新增行为：首次 `extract_info` 抛 DownloadError 且 `str(e)` 小写含 `"page needs to be reloaded"` 且 `"cookiesfrombrowser" in ydl_opts` 时，构造去 cookies 的副本 opts 重建 YoutubeDL 重试一次，`logger.warning` 记录回退；其余错误原样上抛。

- [ ] **Step 1: 写失败测试（TestDownloadVideo 类后新增类 TestCookieFallback）**

mock 蓝图：`patch("yt_dlp.YoutubeDL", ...)` 换成工厂类，每次实例化把 opts 存入
`calls` 列表并返回上下文对象；上下文的 `extract_info` 按 `calls` 序号决定行为
（第 1 次抛 `yt_dlp.utils.DownloadError("ERROR: [youtube] abc: The page needs to
be reloaded.")`，第 2 次返回 `{"title": "T", "duration": 10,
"extractor_key": "Youtube", "id": "abc"}`），`prepare_filename` 返回
`tmp_path/"input.mp4"`（预创建）。`_sync_download` 用真实函数、opts 复制
download_service 里 ydl_opts 全量（含 cookiesfrombrowser/js_runtimes/
remote_components）。三个用例：

1. `test_cookie_reload_error_falls_back_anonymous`：`_sync_download` → 正常返回
   dict；`len(calls) == 2`；`calls[0]` 含 `cookiesfrombrowser`、`calls[1]` 不含
   且保留 `js_runtimes`。
2. `test_other_download_error_not_retried`：`extract_info` 抛
   `DownloadError("HTTP Error 404: Not Found")` → `pytest.raises` 原样上抛；
   `len(calls) == 1`。
3. `test_no_cookies_no_fallback`：opts 去掉 `cookiesfrombrowser`、抛 reload 错误
   → 上抛；`len(calls) == 1`。

- [ ] **Step 2: 跑测试确认失败**

Run: `.venv/bin/python -m pytest video_translator/tests/test_download_service.py -q`
Expected: FAIL（新用例：回退未发生——calls 长度 1 且直接 raise）

- [ ] **Step 3: 实现（download_service.py `_sync_download`）**

将首段 `with yt_dlp.YoutubeDL(ydl_opts) as ydl: info = ydl.extract_info(url, download=True)` 改为带回退的结构：

```python
    import yt_dlp

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
    except yt_dlp.utils.DownloadError as e:
        if ("page needs to be reloaded" not in str(e).lower()
                or "cookiesfrombrowser" not in ydl_opts):
            raise
        logger.warning(
            "cookies 会话被 YouTube 拒绝（page needs to be reloaded），"
            "已去除 cookies 匿名重试: " + url)
        anon_opts = {k: v for k, v in ydl_opts.items()
                     if k != "cookiesfrombrowser"}
        with yt_dlp.YoutubeDL(anon_opts) as ydl:
            info = ydl.extract_info(url, download=True)
```

（后续 playlist 解包/prepare_filename 段不动）

- [ ] **Step 4: 跑测试确认通过**

Run: `.venv/bin/python -m pytest video_translator/tests/test_download_service.py -q`
Expected: PASS（原 8 用例 + 新 3 用例）

- [ ] **Step 5: 不提交（方案 b），报告完成**

### Task 2: yt-dlp 升级 2026.11.23

**Files:**
- Modify: `SmartSubtitleSync/requirements.txt:69`

**Interfaces:**
- Produces: venv 内 yt-dlp==2026.11.23；requirements pin 同步。

- [ ] **Step 1: 改 pin**

`yt-dlp==2026.8.19` → `yt-dlp==2026.11.23`

- [ ] **Step 2: 安装**

Run: `uv pip install 'yt-dlp==2026.11.23'`
Expected: 成功；`.venv/bin/python -c "import yt_dlp; print(yt_dlp.version.__version__)"` → 2026.11.23

- [ ] **Step 3: 回归（v2 套件 + 主套件快速档）**

Run: `.venv/bin/python -m pytest video_translator/tests -q`
Expected: PASS
Run: `.venv/bin/pytest tests -m "not model" -q`
Expected: PASS（无回归）

- [ ] **Step 4: 不提交，报告完成**

### Task 3: run.sh 系统代理注入 + 端到端验证

**Files:**
- Modify: `SmartSubtitleSync/scripts/run.sh`（依赖检查通过后、启动前插入）

**Interfaces:**
- Produces: main.py 及全部子进程可见 `http_proxy`/`https_proxy`/`all_proxy`（形如
  `http://127.0.0.1:7897`）与 `no_proxy="localhost,127.0.0.1"`；代理端口不通时
  全部不设置（保持直连）。

- [ ] **Step 1: 实现注入段（插在"启动主窗口"echo 之前）**

```bash
# macOS 系统代理 → 环境变量（Python 栈不读系统设置）；端口不通则不注入
PROXY_HOST="$(scutil --proxy | awk '/HTTPSProxy/{h=$3} /HTTPSPort/{p=$3} END{if(h&&p)print h" "p}')"
if [ -n "$PROXY_HOST" ]; then
  set -- $PROXY_HOST
  if nc -z -w 1 "$1" "$2" >/dev/null 2>&1; then
    export http_proxy="http://$1:$2" https_proxy="http://$1:$2" \
           all_proxy="http://$1:$2" no_proxy="localhost,127.0.0.1"
    echo "[run] 检测到系统代理 $1:$2，已注入环境变量"
  fi
fi
```

- [ ] **Step 2: 验证两态**

- 当前代理在跑：`bash -c 'source 逻辑段后 env | grep -c proxy'` 或直接运行脚本
  片段打印注入行 → 注入态 OK
- `nc` 探测不通过态：用错误端口模拟（改 host 为 127.0.0.2 临时验证 awk+nc 分支
  不注入、脚本不因 set -e 退出）
Expected: 注入态打印注入行；非注入态静默通过且无 export

- [ ] **Step 3: 真实网络冒烟（回退路径 E2E）**

Run（SmartSubtitleSync 下，代理 env 显式带上，对故障 URL 真跑下载到临时目录）:

```bash
https_proxy=http://127.0.0.1:7897 http_proxy=http://127.0.0.1:7897 \
.venv/bin/python -c "
import asyncio
from pathlib import Path
from video_translator.services.download_service import download_video
r = asyncio.run(download_video('https://www.youtube.com/shorts/m7l0XlZI7tQ',
                               Path('/tmp/dl_smoke'), progress_callback=None))
print('SMOKE OK:', r['title'], r['path'])"
```

Expected: SMOKE OK + warning 日志含"匿名重试"（真实触发回退）或直接成功（升级后
首次即过）；/tmp/dl_smoke/input.mp4 存在

- [ ] **Step 4: 重启 GUI 验证注入生效**

kill 旧 GUI → `./scripts/run.sh`（后台）→ `ps eww <pid> | grep -o http_proxy` 确认
进程环境带代理；用户在工作台重跑步骤① 人工验收
Expected: 进程 env 含 http_proxy；用户侧下载成功

- [ ] **Step 5: 不提交，报告完成（含 SmartSubtitleSync/CLAUDE.md 例外③ 一行说明是否补充由用户定）**
