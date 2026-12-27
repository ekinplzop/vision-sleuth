# VisionSleuth 总体规划（ROADMAP）

> 本文件是项目的“宪法（ROADMAP）”：执行方（RTX 5070 Ti 机器上的 Antigravity 对话）严格按阶段推进（`phase-0` .. `phase-8`），审核方（规划/验收对话）按每个阶段的 **Gate（验收门）** 逐项核验。
> **没有真实 Gate 证据（可复现命令 + 原始输出数字 + 落盘 JSON/Trace）的阶段，一律视为未完成。**

---

## 0. 一句话定位与北极星指标

### 一句话定位（写在简历最上面）

**VisionSleuth：面向超高分辨率图像的“Thinking with Images”主动视觉推理与可溯源取证 Agent 系统。** 采用**云端强规划 VLM（Gemini / GPT / Claude）+ 本地 RTX 5070 Ti 视觉专家工具箱（GroundingDINO + SAM 2.1 + RapidOCR）+ 隔离 Python/OpenCV 验算沙箱**的云边协同架构；核心自研 **3×3 齐次仿射坐标溯源树（Coordinate Provenance Tree）** 与**中央凹动态分辨率策略（Foveated Vision）**，在公开高分辨率基准上以可审计的 4 档消融实验证明准确率显著跃升且每条结论附带像素级证据溯源。

### 北极星指标（项目成立的前提）

- **真实公开基准 + 同集严格对齐 + 显著可复现提分 + 100% 可审计 Trace**。
- 基准组合：**`V* Bench`（191 图，全量）+ `CountBench`（100 图，SHA256 锁定子集）+ `HR-Bench / 密集小字 OCR`（100 图，SHA256 锁定子集）**。
- **严禁**拿精选 Demo、合成样本或 Mock 跑分冒充真实指标写进简历。

---

## 1. 目标硬件与硬性技术决策

### 1.1 硬件与模型资源配置

| 项 | 决策 | 理由 |
| :--- | :--- | :--- |
| **本地算力（主力机）** | **RTX 5070 Ti（16 GB GDDR7，Blackwell `sm_120`）** | 满血桌面级不降频，16 GB 显存可同时常驻视觉工具箱与可选 7B 本地 VLM |
| **云端规划 VLM（主线）** | **Gemini Pro / GPT / Claude（统一 Adapter 接入）** | 利用现有额度做高层规划、反思与 Judge 复核，内置精确 Token 与 USD 成本记账 |
| **本地规划 VLM（消融/隐私档）** | **`Qwen2.5-VL-7B-Instruct`（4-bit / AWQ，~6–8 GB VRAM）** | Phase 5 跑“全本地 5070 Ti 离线闭环”消融档，对比纯云端 vs 云边协同 vs 纯本地 |
| **开放词汇检测** | **`IDEA-Research/grounding-dino-base`**（HF `transformers`） | 纯 PyTorch 实现，显存 ~0.7 GB，支持任意自然语言目标定位 |
| **精准实例分割** | **`facebook/sam2.1-hiera-small`**（HF `transformers`） | 纯 PyTorch 实现，显存 ~0.4 GB，box prompt → 高精掩码 + 面积/质心测量 |
| **轻量高速 OCR** | **`rapidocr-onnxruntime`** | ~0.1 GB，规避 PaddlePaddle 与 PyTorch/CUDA 12.8 环境冲突 |
| **运行环境推荐** | **WSL2 Ubuntu 24.04（首选）** 或原生 Windows Python 3.11+ venv | Linux 下沙箱进程隔离、PyTorch `cu128` 与可选 C++ 扩展坑最少 |

### 1.2 Blackwell `sm_120` 关键避坑决策（必读！）

1. **必须使用 CUDA 12.8+ 与 PyTorch `cu128`（`torch >= 2.7`）**：老版本 `cu121 / cu124 / cu126` 无法原生编译/运行 `sm_120` kernel。Phase 0 必须显式校验 `torch.cuda.get_device_capability() == (12, 0)` 且完成一次 CUDA Tensor 矩阵乘冒烟。
2. **绝对禁止从源码编译老版 IDEA-Research `groundingdino` 的 C++ `ms_deform_attn` 算子**：该仓库在 Windows 和 Blackwell `sm_120` 上几乎必炸。统一使用 **HuggingFace `transformers` 纯 PyTorch `AutoModelForZeroShotObjectDetection` (`IDEA-Research/grounding-dino-base`)** + **`Sam2Model` (`facebook/sam2.1-hiera-small`)**。
3. **绝对禁止混装 PaddlePaddle GPU 版**：OCR 统一使用 **`rapidocr-onnxruntime`**（CPU 或验证兼容的 ONNXRuntime provider 即可，单张 ROI 耗时仅几十毫秒，零 CUDA 动态库冲突）。
4. **显存预算硬上限**：三个本地视觉专家常驻（FP16/BF16）总显存 **必须 `<= 3.5 GB`**（峰值 `<= 5.0 GB`），给 Phase 5 本地 `Qwen2.5-VL-7B` 留出 **11+ GB** 富余显存。

### 1.3 统一 VLM Provider 协议与中央凹视觉策略（Foveated Vision）

- **统一 Provider Adapter（`src/vision_sleuth/providers/`）**：
  - 抽象 `generate(messages, tools, image_policy) -> ModelResponse`，统一支持 **Gemini / OpenAI / Anthropic / OpenAI-compatible 本地服务（vLLM / Ollama / llama.cpp）**。
  - 每次调用强制记录：`provider`、`model`、`prompt_tokens`、`image_tokens`、`completion_tokens`、`latency_ms`、`estimated_usd`（按内置可审计单价表计算）与原始工具调用 JSON。
- **中央凹视觉策略（Foveated Vision Policy）**：
  - **首轮全局总览**：原图（如 4K `3840×2160`）缩放至长边 **`768 px`** 发送，控制基础视觉 Token 成本；
  - **局部主动放大（`crop_and_zoom`）**：按归一化或原图像素坐标从**原始无损大图**裁剪 ROI，以 **`1:1` 原生分辨率**（上限 `1024 px`）回传给 VLM，既看清极小文字/细节，又大幅压缩无效背景 Token。

---

## 2. 系统架构、五大“反玩具”支柱与仓库目录

### 2.1 系统架构图

```mermaid
flowchart LR
    IN["4K 高分辨率原图 + 用户问题"] --> FOV["中央凹总览缩放 (768px 长边)"]
    FOV --> SM["主动视觉状态机 (OBSERVE -> HYPOTHESIZE -> ACT -> VERIFY -> CONCLUDE)"]
    VLM["规划 VLM (云端 Gemini/GPT/Claude 或 本地 5070 Ti Qwen2.5-VL-7B)"] <--> SM
    SM -->|"Budget & Loop Guard"| T1["图像操作与 3x3 仿射坐标溯源树 (crop/zoom/rotate/grid/SoM)"]
    SM -->|"SHA256 缓存"| T2["RTX 5070 Ti 本地视觉工具箱 (GroundingDINO + SAM 2.1 + RapidOCR)"]
    SM -->|"AST 白名单 + 超时隔离"| T3["Python/OpenCV 验算沙箱 (精确计数/面积/测距/图表核验)"]
    T1 --> SM
    T2 --> SM
    T3 --> SM
    SM --> TRACE["可审计 Trace JSON + 原图级 Grounded Citations"]
    TRACE --> UI["Visual Detective Workbench (FastAPI SSE + Canvas)"]
    TRACE --> EVAL["Benchmark 评测与 4 档消融分析器"]
```

### 2.2 五大“反玩具”核心工程支柱

1. **3×3 齐次仿射坐标溯源树（Coordinate Provenance Tree）**：
   - 每次 `crop_and_zoom`、`resize`、`rotate`、`pad` 都生成一个 `TransformNode`，记录 `3×3` 正向仿射矩阵 $M$ 与逆矩阵 $M^{-1}$ 及父节点引用。
   - 无论 Agent 嵌套放大、旋转了多少层，工具返回的任何 Bounding Box、Polygon 或 SAM 2.1 Mask 都能通过链式矩阵乘精确回投至 **原始 4K 图像坐标系**，随机多层往返误差 **`<= 1.0 px`**。
2. **RTX 5070 Ti 本地视觉专家池 + 确定性 SHA256 缓存**：
   - 懒加载 + 预热 + 实时显存水位监控（`torch.cuda.max_memory_allocated`）+ `bf16/fp16` 推理。
   - 对 `(tool_name, model_ver, image_sha256, normalized_params)` 建立内存 + 磁盘双层缓存，既保证重复评测/回放秒级命中、结果确定可复现，又能输出真实“冷跑 vs 缓存命中”加速报告。
3. **中央凹分辨率 + Set-of-Mark（SoM）编号叠加 + 停滞/预算守护**：
   - 检出多个同类目标时自动在裁剪图上绘制防遮挡数字编号框（SoM），大幅降低 VLM 指代歧义；
   - 状态机内置**硬预算**（`max_steps`、`max_usd`、`max_wall_time_s`）与**停滞检测器**（连续重复同类 ROI IoU > 0.85 或连续工具报错时强制触发策略切换或反思收敛，杜绝死循环烧钱）。
4. **AST 白名单隔离 Python/OpenCV 验算沙箱**：
   - 专门终结大模型“数不清、算不对几何比例”的顽疾。Agent 可对当前裁剪图或掩码列表编写 Python/NumPy/OpenCV 脚本完成精确计数、连通域统计、面积占比、像素测距与像素直方图核对。
   - 独立子进程执行 + 禁用 `os/subprocess/socket/urllib/open` 等危险调用（AST 静态拦截 + 运行时受限命名空间）+ 强制超时强杀与内存上限。
5. **锁定 Manifest 的 4 档公开基准消融评测框架 + Bad-Case 分类迭代**：
   - 数据集子集在评测前锁定为 SHA256 Manifest，杜绝“看结果挑题”；
   - 全量落盘每道题的完整 Trace JSON，支持审核方任意抽查并复核指标。

### 2.3 仓库目录结构

```text
vision-sleuth/
├── pyproject.toml                   # 依赖声明、ruff/pytest 配置
├── src/vision_sleuth/
│   ├── core/                        # types, config, provenance (3x3 仿射树), trace schema, vram_monitor
│   ├── tools/                       # image_ops (crop/rotate/enhance/grid/SoM), registry, cache (SHA256)
│   ├── models/                      # grounding_dino.py, sam2_seg.py, rapid_ocr.py, expert_pool.py
│   ├── sandbox/                     # ast_guard.py, runner.py (子进程隔离 + 超时/资源控制)
│   ├── providers/                   # base.py, gemini.py, openai_compat.py, anthropic.py, pricing.py
│   ├── agent/                       # state_machine.py, prompts.py, loop_guard.py, parser.py
│   ├── eval/                        # manifests/, loaders.py, scorers.py, runner.py, error_taxonomy.py
│   └── server/                      # app.py (FastAPI + SSE), schemas.py, replay.py
├── cpp/                             # （Phase 7 可选）pybind11 C++20 加速：NMS / 连通域 / SoM 避让布局
├── web/                             # Visual Detective Workbench（HTML/JS 或 Vite+React Canvas 交互端）
├── tests/                           # 单元测试（仿射树、沙箱安全、缓存、Mock 状态机、API 冒烟）
├── benchmarks/                      # 工具延迟 JSON、4 档消融 JSON、Pareto 图表脚本与产出
├── scripts/
│   ├── check_env_5070ti.py          # Phase 0 硬件/CUDA 12.8/sm_120 校验脚本
│   ├── download_models.py           # HF 权重下载与校验
│   ├── prepare_benchmarks.py        # 生成 SHA256 锁定 Manifest
│   └── audit.py                     # 一键门禁审核脚本（测试 + Manifest + 防泄漏 + 路径脱敏）
└── docs/
    ├── ROADMAP.md                   # 本文件
    ├── PROGRESS.md                  # 阶段进度与 Gate 证据日志
    ├── DESIGN.md                    # 系统设计白皮书（架构、仿射树推导、沙箱安全模型）
    ├── ARCHITECTURE_AND_INTERVIEW.md # 3 版简历话术 + 20 道深挖面试问答 + Bad-Case 复盘
    ├── assets/                      # Workbench 截图、推理过程 GIF、Pareto 图
    └── reviews/                     # 审核方验收记录 review-0.md .. review-N.md
```

---

## 3. 阶段开发计划与硬性验收门（Gate）

> 每个阶段结束必须：运行对应 Gate 命令并记录原始输出至 `docs/PROGRESS.md` → 提交 commit（信息以 `phase-N:` 开头）→ 打 tag `phase-N`。

### Phase 0 — 仓库初始化与 RTX 5070 Ti（`sm_120`）环境验真

- **任务**：
  1. `git init`，建立上述目录骨架与 `pyproject.toml`，配置 `ruff` + `pytest`，将本规划拷贝为 `docs/ROADMAP.md`。
  2. 编写 `scripts/check_env_5070ti.py`，实测并打印：GPU 型号、显存总量、`torch.__version__`、`torch.version.cuda`、`get_device_capability()`（预期 `(12, 0)`）、一次 `bf16` CUDA `matmul` 冒烟、以及 `transformers` / `onnxruntime` / `cv2` / `PIL` 版本。
  3. 编写初版 `scripts/audit.py`（检查 git 状态、必选文件、运行 `pytest`、本地路径脱敏扫描）。
  4. 首次提交并打 tag `phase-0`。
- **Gate 0**：
  - `python scripts/check_env_5070ti.py` 退出码 `0`，确认识别 **`NVIDIA GeForce RTX 5070 Ti`**、`sm_120`、CUDA `>= 12.8` 且 `bf16` 矩阵乘无异常；
  - `python scripts/audit.py` 退出码 `0`，`pytest` 通过。

---

### Phase 1 — 坐标溯源树、图像操作工具与隔离 Python 沙箱

- **任务**：
  1. 实现 `src/vision_sleuth/core/provenance.py`：`TransformNode` 与 `CoordinateProvenanceTree`，支持 `crop`、`resize`、`rotate_90/arbitrary`、`letterbox_pad` 的 `3×3` 齐次仿射矩阵复合、点/框/多边形/二值掩码跨层回投至原图与边界裁剪。
  2. 实现 `src/vision_sleuth/tools/image_ops.py`：`crop_and_zoom`、`rotate_image`、`enhance_contrast`（CLAHE / 锐化）、`draw_coord_grid`、`overlay_som`（带防重叠标签偏移与唯一 ID）。
  3. 实现 `src/vision_sleuth/sandbox/ast_guard.py` + `runner.py`：AST 白名单拦截 + 子进程隔离 + 可传入只读图像路径/检测框 JSON + `stdout`/变量导出 + 强制超时强杀。
- **Gate 1**：
  - `tests/test_provenance.py`：至少 **50 组随机多层嵌套变换**（含 3–5 层连续 `crop -> rotate -> resize -> crop`）的往返投影测试，点/框最大像素误差 **`<= 1.0 px`**；
  - `tests/test_sandbox.py`：安全攻击用例 100% 拦截（`import os`、`__import__`、`open('/etc/passwd')`、`subprocess`、`socket`、`eval/exec`、死循环在超时阈值内被 kill、内存炸弹保护）；合法计数/面积/测距脚本 100% 通过；
  - `pytest` 全绿，commit 并打 tag `phase-1`。

---

### Phase 2 — RTX 5070 Ti 本地视觉专家工具箱 + SHA256 缓存

- **任务**：
  1. 编写 `scripts/download_models.py` 下载并校验 `IDEA-Research/grounding-dino-base` 与 `facebook/sam2.1-hiera-small`。
  2. 封装 `GroundingDINOTool`（文本 prompt → 原图/局部归一化框 + 置信度）、`SAM2Tool`（box/point prompt → Mask + 面积像素数 + 质心 + 紧凑 bbox）、`RapidOCRTool`（多行文字 + 文本框 + 置信度）。
  3. 实现 `ExpertPool`（懒加载、预热、`bf16/fp16`、显存监控、一键卸载释放显存）与 `ToolCache`（内存 + 磁盘 SHA256 缓存）。
  4. 编写 `benchmarks/bench_vision_tools.py` 实测冷加载时间、预热后单次推理 P50/P95 延迟、缓存命中延迟与峰值 VRAM，输出 `benchmarks/vision_tools_5070ti.json`。
- **Gate 2**：
  - 至少 3 张真实高分辨率测试图（多目标密集场景 + 细小文字 + 遮挡物体）完成检测/分割/OCR 联调，结果回投到原图可视化并目视校验无偏移；
  - 三模型同时驻留时 `torch.cuda.max_memory_allocated()` **`<= 5.0 GB`**（目标 `<= 3.5 GB`）；
  - 重复调用缓存命中率 `100%` 且结果字节级一致；JSON 压测文件落盘。

---

### Phase 3 — 统一多厂商 VLM + 主动视觉状态机 + Trace Schema

- **任务**：
  1. 实现 `src/vision_sleuth/providers/` 统一接口：支持 `Gemini`、`OpenAI`、`Anthropic` 及 `OpenAI-compatible` 本地端（预留接 5070 Ti `Qwen2.5-VL-7B`）；内置 `pricing.py` 单价表与精确 Token/USD 记账。
  2. 实现 `src/vision_sleuth/agent/state_machine.py`：
     - 显式阶段流转：`OBSERVE -> HYPOTHESIZE -> ACT -> VERIFY -> CONCLUDE`；
     - 支持**中央凹分辨率**（首轮 `768 px` 总览，工具裁剪图 `1:1` 回传）；
     - 集成 `loop_guard.py`（重复 ROI IoU > 0.85 告警与强制换策略、连续工具失败降级、畸形 JSON 自动修复重试、硬步数/费用/时间预算截断）。
  3. 定义强类型 `TraceRecord` JSON Schema：记录每步 thought/hypothesis、工具名与参数、溯源节点 ID、回投原图后的 bboxes/masks 引用、沙箱代码与 stdout、Token/USD/延迟。
  4. 实现 CLI：`vision-sleuth run --image ... --query ... --provider ... --trace-out ...`。
- **Gate 3**：
  - 确定性 Mock-VLM 单元测试 100% 通过：覆盖正常多步破案、重复放大触发停滞恢复、预算超限优雅收尾、畸形工具调用自修复、嵌套裁剪后 Grounded Citation 坐标一致；
  - **5 张真实高分辨率复杂图**（含微小文字辨认、密集物体计数、多目标空间关系）端到端实跑成功，产出 5 份完整 Trace JSON 与原图标注证据图，并存入 `docs/assets/phase3_samples/`。

---

### Phase 4 — 公开高分辨率 Benchmark 评测框架与 Baseline 冻结

- **任务**：
  1. 编写 `scripts/prepare_benchmarks.py` 下载并构建 **3 个公开基准的 SHA256 锁定 Manifest**：
     - **`V* Bench`**：全量 **191 图**（高分辨率细粒度属性与空间推理黄金基准）；
     - **`CountBench`**：固定随机种子抽取 **100 图**（专测密集计数与视觉幻觉）；
     - **`HR-Bench` 或公开高分辨率密集 OCR/图表子集**：固定随机种子抽取 **100 图**（专测极小文字与细节取证）。
     - *说明：若某个数据集需 HF 申请/网络受限，允许替换为同类公开免授权基准（如 `RealWorldQA` 高清子集 / `TextVQA` 高清子集），但必须在 `docs/PROGRESS.md` 说明原因并锁定 Manifest。*
  2. 实现 `src/vision_sleuth/eval/`：
     - **零标签泄漏静态校验**：严禁将 `ground_truth` 答案、选项提示词或元数据字段拼入 System Prompt / Tool 描述；
     - **双轨评分器**：精确匹配 / 数值误差匹配为主，开放式文本辅以冻结版 LLM-as-Judge（明确记录 Judge 模型与 Prompt 哈希）；
     - 单命令一键跑完并输出每题 Trace 目录 + 汇总 JSON。
  3. 跑通并冻结 **`Baseline-1：Pure Cloud VLM`**（无任何主动视觉工具，统一测试标准单图输入，记录 `768px` 与原图高分辨率两组成本对比）。
- **Gate 4**：
  - `benchmarks/manifests/*.sha256` 落盘且被 `scripts/audit.py` 校验；
  - `benchmarks/eval_baseline.json` 落盘（包含准确率、平均延迟、平均 Token、单题 USD、总费用、分题结果索引）；
  - 审核方确认零泄漏、可单命令复现。

---

### Phase 5 — 四档全矩阵消融实验、Pareto 分析与 Bad-Case 迭代

- **任务**：
  1. 在 **完全相同的锁定 Manifest、相同的评分器、相同的底座模型参数** 下跑齐 **4 档消融矩阵**：
     - **Tier 1 (`Pure Cloud VLM`)**：Phase 4 冻结基线（纯单次前向）；
     - **Tier 2 (`Crop-Only Agent`)**：仅开启 `crop_and_zoom` + `grid`，关闭 5070 Ti 专家模型与沙箱；
     - **Tier 3 (`Full VisionSleuth — 云边协同`)**：云端 VLM + **5070 Ti（GroundingDINO + SAM 2.1 + RapidOCR）** + 隔离 Python 沙箱 + SoM + 中央凹策略；
     - **Tier 4 (`Local-Only VisionSleuth — 全本地 5070 Ti`)**：**本地 `Qwen2.5-VL-7B-Instruct` (4-bit/AWQ)** + 5070 Ti 视觉工具箱 + 沙箱（零云端 API 费用，验证端侧隐私与可部署性！）。
  2. 生成 **准确率 vs 成本（USD）** 与 **准确率 vs 延迟（s）** Pareto 前沿图（保存到 `docs/assets/pareto_*.png`）。
  3. **Bad-Case 错误分类与 v1.1 针对性迭代**：从 Tier 3 失败题中人工/脚本归类 Top-20 失败模式（如：规划走偏 / Grounding 漏检 / SAM 粘连 / 沙箱脚本 Bug / 坐标系误读 / 早停），给出占比表 → 针对性修复 1–2 个高收益共性缺陷 → **在同一锁定 Manifest 上完整重跑对比 `v1.0 -> v1.1`**。
- **Gate 5**：
  - **Tier 3 (`Full VisionSleuth`)** 在 **`V* Bench` 和 `CountBench` 上均取得相对于 Tier 1 (`Pure Cloud VLM`) 的可复现显著准确率提升**（并诚实汇报平均步数、延迟与 USD 增量/节省）；
  - 所有 4 档消融的逐题 Trace JSON 完整保存，可供审核方随机抽查 10–20 题；
  - 产出 `benchmarks/eval_ablation_matrix.json` 与 `docs/assets/bad_case_taxonomy.md`。

---

### Phase 6 — 交互式 “Visual Detective Workbench” 工作台

- **任务**：
  1. **后端（`src/vision_sleuth/server/`）**：FastAPI + SSE 实时流式推送 Agent 每一步状态（思考、工具调用、中间裁剪图、原图回投框/掩码、沙箱输出、Token/USD/VRAM 遥测），支持历史 Trace JSON **离线回放**（零 API 消耗即可向面试官演示！）。
  2. **前端（`web/`）**：清爽深色/极简专业风格画布工作台：
     - 左侧：高分辨率原图 Canvas，支持缩放平移、叠加 **GroundingDINO 框、SAM 2.1 半透明彩色掩码、Zoom 放大取景框与 SoM 编号**；
     - 右侧：分步侦探时间线（每步可点击高亮对应原图区域，实现 **Grounded Citations 双向联动**）+ Python 沙箱代码/输出折叠卡片；
     - 顶部状态栏：步数、实时 Token / USD、本地 5070 Ti VRAM 占用、模式切换（`Pure` / `Crop-Only` / `Full` / `Replay`）。
  3. 录制 **1 段高质量演示 GIF + 3 张高清截图** 存入 `docs/assets/`（推荐选：密集计数 + 极小文字溯源 + 多层放大破案各 1 个真实案例）。
- **Gate 6**：
  - 后端 API（上传、SSE 流式、Trace 列表与回放）单元测试 + HTTP 冒烟全绿；
  - 前端加载真实 Trace 回放无控制台报错；`docs/assets/` 包含真实截图与 GIF。

---

### Phase 7 — （可选加分）C++20 / `pybind11` 几何与标注加速核

> *仅在 Phase 0–6 全部高质量收官且时间充裕时执行，用于与项目 1 `mini-infer` 形成 C++ 工程呼应。*

- **任务**：用现代 C++20 + `pybind11` 实现三个计算热点模块：
  1. 高密度候选框 **NMS / Soft-NMS**；
  2. SAM2 掩码 **连通域过滤与几何统计**（面积、质心、包围盒、周长）；
  3. **防重叠 SoM 标签贪心避让布局**。
- **Gate 7**：与纯 Python/NumPy 参考实现数值/输出 `100%` 对齐，附同机单测加速比 benchmark JSON（严禁夸大端到端收益，需明确汇报单算子加速比与端到端占比）。

---

### Phase 8 — 终极包装、面试宝典与 `v1.0.0` 封版

- **任务**：
  1. `README.md`：项目定位、架构 Mermaid 图、**4 档消融核心总表**、Pareto 图、演示 GIF、一键复现命令、诚实局限性说明。
  2. `docs/DESIGN.md`：系统设计白皮书（中央凹策略、3×3 仿射坐标溯源树数学推导、云边协同与 VRAM 预算、沙箱安全模型、循环停滞检测）。
  3. `docs/ARCHITECTURE_AND_INTERVIEW.md`：**3 版可直接粘贴进简历的项目描述**（AI Agent 版 / 计算机视觉与多模态版 / 全栈工程精简版）+ **20 道面试官高频深挖问答**（含 Bad-Case 定位与踩坑故事，如 Blackwell `sm_120` 避坑、仿射误差修复、停滞死循环拦截）。
  4. 配置 `.github/workflows/ci.yml`（CPU 环境自动跑 `ruff`、`pytest` 非 GPU 测试与 `scripts/audit.py --cpu-only`）。
  5. 运行最终全量审核，封版提交并打 tag `v1.0.0`。
- **Gate 8**：
  - `scripts/audit.py` 全项 `PASS`（`0` 本地路径泄漏、`0` 未记录红线问题、`git status` 干净）；
  - 所有文档数字均能一一对应回 `benchmarks/*.json` 原始文件。

---

## 4. 协作契约与防作弊红线

### 4.1 执行方必守规则

1. **严格按 Phase 推进**：禁止跳过 Phase 1–3 的核心验证直接堆前端 UI 或改写简历数据。
2. **版本化留痕**：每完成一个 Phase，commit 信息必须以 `phase-N:` 开头并打 tag `phase-N`；停下等待验收前必须更新 `docs/PROGRESS.md`（做了什么 / Gate 命令与原始输出 / 已知问题 / 下一步）。
3. **绝对禁止以下红线行为**：
   - 放宽既有测试容差、删除或 `skip` 已有测试；
   - 看完跑分后篡改/删减 Benchmark 子集（Manifest SHA256 必须全程一致）；
   - 将 Ground-Truth 标签或答案线索泄漏进 Prompt 或工具参数；
   - 用 Mock / 合成结果冒充真实公开基准指标；
   - 消融对比表中不同档位使用不一致的题目集、评分脚本或隐藏换模型；
   - 在 `README.md` / `docs/*.md` 中残留本机绝对路径（如 `C:\Users\...`、`D:\...`、`/home/<user>/...`）。
4. **允许的合理偏离**：若某 HF 数据集/权重无法访问，必须在 `docs/PROGRESS.md` 记录原因与替代方案并保持透明。

### 4.2 `scripts/audit.py` 自动审核清单

审核方与执行方每次收官都运行 `python scripts/audit.py`（CI 下加 `--cpu-only`），至少覆盖：
- `git.worktree`：干净无未提交临时垃圾/大权重文件（`.gitignore` 屏蔽 `models/`、`data/`、`.env`）；
- `tests.unit`：`pytest` 全量通过且断言数量未无故减少；
- `bench.manifests`：所有 `benchmarks/manifests/*.sha256` 校验通过；
- `eval.leakage`：静态扫描 `src/vision_sleuth/agent/` 与 `tools/` 确保无答案字段引用；
- `bench.schema`：已落盘的 `benchmarks/*.json` schema 合法且数值完整；
- `docs.local-paths`：扫描 `README.md` 与 `docs/**/*.md` 确认 `0` 本地私有路径泄漏。

---

## 5. 双角色审核流与开箱即用启动指令

### 5.1 在 5070 Ti 机器上的准备（2 步即可开工）

1. 新建项目目录（例如 `vision-sleuth/`），将本文件拷贝进去，命名为 **`docs/ROADMAP.md`**（建议顺手准备好 API Key 到 `.env`，并在 `.gitignore` 忽略 `.env`）。
2. 在 5070 Ti 机器的 Antigravity 里打开 `vision-sleuth/` 工作区，直接复制粘贴下方 **「启动 Prompt」** 开始全自动推进。

### 5.2 给 5070 Ti 机器执行方 Antigravity 的第一条启动 Prompt

```text
请先完整阅读 `docs/ROADMAP.md`，严格遵循其中的硬件避坑决策、阶段 Gate 与第 4 节协作契约，启动 **VisionSleuth** 项目。

现在依次完成 **Phase 0（仓库初始化与 RTX 5070 Ti sm_120 环境验真）** 与 **Phase 1（3x3 仿射坐标溯源树 + 图像操作工具 + AST 隔离 Python/OpenCV 沙箱）**：

1. **Phase 0 硬性要求**：
   - `git init`，建立 `ROADMAP.md` 第 2.3 节目录骨架、`pyproject.toml` 和严格 `.gitignore`（屏蔽 `.env`、`models/`、`data/`、`*.pt`、`*.safetensors`）。
   - 编写并运行 `scripts/check_env_5070ti.py`，实测并汇报 GPU 型号、`get_device_capability()`、CUDA 版本、`torch` 版本与 `bf16` matmul 冒烟结果。**严禁**从源码编译老版 `groundingdino` C++ `ms_deform_attn`，**严禁**安装 PaddlePaddle。
   - 若环境尚未安装 PyTorch `cu128`（2.7+），先给出/执行兼容 Blackwell `sm_120` 的安装命令并验证。
   - 编写初版 `scripts/audit.py`，首次 commit（`phase-0:`）并打 tag `phase-0`。

2. **Phase 1 硬性要求**：
   - 完整实现 `core/provenance.py`（3x3 齐次仿射矩阵复合 + 点/框/多边形/Mask 链式回投原图）、`tools/image_ops.py`（crop/zoom/rotate/enhance/grid/SoM）与 `sandbox/`（AST 白名单 + 子进程隔离 + 超时强杀）。
   - 编写 `tests/test_provenance.py`（>=50 组随机 3-5 层嵌套变换往返，max_err <= 1.0 px）与 `tests/test_sandbox.py`（安全攻击拦截 + 超时强杀 + 合法计数/测距脚本）。
   - 跑通 `pytest` 与 `python scripts/audit.py`，更新 `docs/PROGRESS.md` 记录完整命令与原始输出数字，commit（`phase-1:`）并打 tag `phase-1`。

每完成这两个阶段后停下来，把 `PROGRESS.md` 关键指标和验证输出发我，我让审核方按 Gate 验收后再放行 Phase 2。
```

### 5.3 给审核方对话的验收 Prompt 模板（复刻 `mini-infer` 高质量闭环）

```text
请作为 VisionSleuth 的独立审核方，阅读 `docs/ROADMAP.md` 和 `docs/PROGRESS.md`，对当前 `phase-N` 进行严审：
1. 运行 `python scripts/audit.py` 并检查 `git diff`（重点核查测试容差、防泄漏红线、Manifest SHA256 与声明数据是否严格一致）；
2. 独立补充至少 1–2 个边界/对抗盲测验证核心逻辑（如嵌套仿射坐标、沙箱逃逸、缓存一致性、Trace 回放或评测抽样核对）；
3. 逐条对照 `ROADMAP.md` 的 Gate N 打勾，输出 `docs/reviews/review-N.md` 并打 tag `review-N`；
4. 最后给我一段可直接转发给 5070 Ti 机器执行方的「Phase N+1 指令」（若有缺陷则先列必修 Bug）。
```
