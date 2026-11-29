# 下载链路修复：cookies 回退 + yt-dlp 升级 + GUI 代理注入（短设计）

日期：2026-11-26　状态：已确认（对话中批准"升级 + 回退 + 代理注入"组合）

## 意图与动机

两个已定位根因的故障（证据见当次调试记录）：

- **A（GUI Read timed out）**：Python/yt-dlp 只认代理环境变量、不读 macOS 系统代理；
  GUI 从无代理 shell 启动时 yt-dlp 直连 googlevideo 被 GFW 掐断。系统代理实为
  127.0.0.1:7897（Clash 混合端口）且经它 0.6s 可达 YouTube。
- **B（The page needs to be reloaded）**：`download_service.py` 的
  `cookiesfrombrowser: ("chrome",)` 让 YouTube playability 校验拒绝（Chrome 登录态
  cookies 陈旧/被风控）；二分实验证实仅此一项即触发、去掉即匿名成功
  （yt-dlp 2026.8.19，最新 2026.11.23）。

## 目标 / 非目标

- 目标：① run.sh 启动时把 macOS 系统代理注入为环境变量（端口存活才注入）；
  ② `_sync_download` 遇 "page needs to be reloaded" 且配置了 cookies 时，去掉
  cookies 匿名重试一次并记 warning 日志；③ yt-dlp 升级到 2026.11.23 并更新
  requirements pin。
- 非目标：不引入代理配置项/GUI 设置；不做 cookies 自动刷新；不改变下载目录与
  重命名约定；不动 v2 子树其它文件。

## 方案取舍

- 回退触发条件：**仅匹配 "page needs to be reloaded" 且 ydl_opts 含
  cookiesfrombrowser**——窄匹配避免掩盖其它错误（网络超时等仍走原有
  async_retry 语义）；匿名重试保留 EJS/PO-token 项（与 cookies 无关）；只重试一次。
- 代理注入位置：run.sh（GUI 及 v2 子进程全继承），优于改 v2 代码读系统代理
  （v2 子树少动）。存活探测失败（Clash 未开）则不注入，保持直连行为不破坏
  bilibili 等国内源。
- 升级 vs 只改代码：升级可能治好 cookies 路径（未验证）但不保证；回退逻辑是
  确定有效的兜底。两者叠加，长期仍具备 cookies 能力（上游修好后首次尝试即成功）。
- video_translator 子树新增"例外③"（download_service cookies 回退），与既有
  例外①②同性质：zimu 内为工作流可用性而改，不回传 v2 原仓库。

## 验收

- v2 子树单测：cookies 回退命中（mock YoutubeDL 第一次抛
  DownloadError("...page needs to be reloaded")、第二次成功）→ 返回结果且
  重试 opts 无 cookiesfrombrowser；非该错误不重试直接上抛。
- 真实网络冒烟：带代理 env 对故障 URL 实跑 download（匿名回退路径打通）。
- `.venv` yt-dlp==2026.11.23；requirements.txt 同步；SmartSubtitleSync 快速套件
  与 v2 子树套件全绿。
- run.sh 注入后启动的 GUI 进程 `http_proxy` 非空（进程环境可见）。
