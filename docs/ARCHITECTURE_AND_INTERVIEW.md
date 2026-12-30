# VisionSleuth — Resume Editions & Deep Technical Interview Playbook

Everything in this guide is grounded directly in verified artifacts (`benchmarks/*.json`, `docs/PROGRESS.md`, `docs/assets/bad_case_taxonomy.md`). Every metric can be cross-checked line-by-line against committed files in this repository.

---

## A. Three Paste-Ready Resume Project Descriptions

### 版本一：AI Agent / 多模态大模型应用工程师版

**VisionSleuth — 超高分辨率主动视觉推理与可溯源取证 Agent 系统**（Python / PyTorch / FastAPI / SSE / C++20）
- **主动视觉状态机（Thinking with Images）**：针对单次全图送入云端 VLM 导致的 Token 膨胀与小目标漏看，设计 `OBSERVE → HYPOTHESIZE → ACT → VERIFY → CONCLUDE` 闭环状态机，结合中央凹策略（`768px` 全局概览 + `1024px` 按需局部裁剪）与 `LoopGuard`（预算熔断、IoU≥0.85 停滞检测、JSON 工具调用自动修复）。
- **像素级可溯源证据链**：构建 `3×3 float64` 齐次仿射坐标溯源树，完整跟踪 `crop` / 像素中心 `resize` / 任意角度 `rotate` / `letterbox_pad` 链式变换；60 组 3–5 层随机嵌套往返测试代数误差 **`2.050e-13 px`**、像素误差 **`0.2008 px`**、Mask 往返 **`IoU 0.9960`**。
- **纵深防御代码沙箱与云边协同**：实现 AST 白名单（禁 `ast.Match`、校验属性/别名/参数名）+ CPython C 层 `sys.addaudithook` + `python -I` 子进程 + 内存 base64 传图 + `512 MB` Windows Job Object / POSIX `RLIMIT_AS` + 超时强杀沙箱（**36/36** 逃逸攻击拦截、死循环 **`1012.2 ms`** 强杀）；本地 RTX 5070 Ti（`bf16`）驻留 GroundingDINO + SAM 2.1 + CPU RapidOCR 仅 **`603.75 MB`**（峰值 **`1.20 GB`**），配合 SHA256 L1/L2 原子缓存达成 **100%** 字节级命中。
- **严谨消融评测与 Bad-Case 迭代**：在 3 份 SHA256 锁定无泄漏 Manifest（共 `391` 题 × `6` 档 = **`2,346`** 次评测，`0` 错误）上，云边协同 `Tier 3 v1.0` 在 `V* Bench` 达到 **`93.72%`**（较 `768px` **`+14.14 pp`**，较原生 4K **`+2.62 pp`**，图像 Token **`-31.5%`**）；通过 26 例失败归因迭代 `v1.1` 将 `CountBenchQA` 从 `91.00%` 提升至 **`94.00%`**（整体延迟 `15.31 s → 12.79 s`，费用 **`-10.2%`**），同时诚实记录端侧 `3B` 离线基线（`28.39%`, `$0`）的能力边界。

### 版本二：计算机视觉 / 多模态系统与推理加速版

**VisionSleuth — 面向 RTX 5070 Ti 的云边协同视觉取证与 C++20 加速系统**（C++20 / pybind11 / PyTorch cu128 / OpenCV / GroundingDINO / SAM 2.1）
- **Blackwell `sm_120` 高效本地专家池**：基于 PyTorch `2.11.0+cu128`（`bf16`）与 `transformers 5.27.1` 部署 GroundingDINO-base（P50 **`119.93 ms`**）、SAM 2.1 hiera-small（P50 **`57.88 ms`**）及 CPU ONNXRuntime RapidOCR（P50 **`193.86 ms`**, `0 MB` VRAM），规避老版 `ms_deform_attn` 编译与 PaddlePaddle 依赖；三模型同驻显存仅 **`603.75 MB`**，峰值 **`1225.94 MB` (`1.1972 GB`)**。
- **C++20 / `pybind11` 几何与标注加速核**：使用 MSVC 14.44 `/std:c++20 /O2 /fp:precise /W4` 实现 `nms`、`soft_nms`（Gaussian / Linear）、两遍融合 Union-Find `mask_connected_components` 与 IEEE 754 `llrint` 对齐的 `som_greedy_layout`；与 Python/NumPy 参考实现 **100%** 精确对齐，单算子 P50 加速比达 **`7.15×–388.58×`**（`nms_2000` `2.85 ms`, `soft_nms_linear_1000` `1.62 ms`, `mask_cc_1024×1024` 较 OpenCV+NumPy **`7.15×`**, `som_layout_500` `3.44 ms`）。
- **精确仿射坐标溯源与缓存**：推导并实现像素中心对齐（$\frac{1}{2}(s-1)$ 偏移）的 `3×3` 仿射矩阵树与 `zlib_b64_u8` 无损掩码 L2 原子缓存（L1 提速 **`48.68×–169.61×`**，L2 提速 **`12.40×–36.07×`**）。
- **可复现多模态评测基准**：完成 391 题四档消融矩阵，云边协同 `V* Bench` 达 **`93.72%`**（图像 Token 节省 **`31.5%`**），并基于 Amdahl 定律诚实量化单算子 CPU 加速与云端 VLM 端到端延时的占比差异。

### 版本三：全栈 AI 工程精简版

**VisionSleuth — 可视化主动视觉推理工作台**（FastAPI / SSE / HTML5 Canvas / Python / C++20）
- 设计云边协同多步视觉取证 Agent（云端多模态 VLM + 本地 RTX 5070 Ti GroundingDINO/SAM 2.1/OCR），`V* Bench` 达 **`93.72%`**（较 `768px` **`+14.14 pp`**, McNemar `p=7.43e-6`；较原生全图 **`+2.62 pp`** 且图像 Token **`-31.5%`**）。
- 实现 `3×3` 仿射坐标溯源树（嵌套误差 **`0.20 px`**）、四层隔离 Python/OpenCV 沙箱（AST + C 层 `sys.addaudithook`，**36/36** 攻击拦截）及 C++20 `pybind11` 加速核（单算子 **`7.15×–388.58×`** 完全对齐）。
- 开发 **FastAPI + SSE Visual Detective Workbench**：支持实时流式遥测（步数/Token/USD/VRAM）、零 API 成本离线 Trace 回放、目录穿越防护、DINO/SAM/Zoom/SoM 图层开关与原图-时间线双向点击联动（无头 Edge 验证 `0` 报错）。
- 建立自动化门禁 `scripts/audit.py` + GitHub Actions CI（90 项单元/GPU/对齐测试全绿、3 份 SHA256 Manifest 防篡改、0 泄漏、0 本地路径残留）。

---

## B. 20 Deep-Dive Technical Interview Q&As

### Q1. 为什么做“主动视觉推理（Thinking with Images）”，而不是直接把 4K 原图塞进云端 VLM？
直接送入原生高分图有三个问题：一是 Vision Token 开销陡增（在 191 题 `V* Bench` 上，`tier1_pure_fullres` 平均 **`2659.92` img tok/题**，是 `768px` 的 `5.38×`）；二是远距离小文字/细粒度目标仍易被全局注意力淹没；三是无法产出可验证的局部坐标和代码证据。VisionSleuth 采用 `768px` 中央凹概览按需放大到 `1024px`，在真正高分辨率的 `V* Bench`（`191/191 >= 1024px`，均值 `2246×1583`）上不仅把准确率从 `79.58%` 推到 **`93.72%`**（McNemar **`p = 7.43e-6`**），相比原生全图 `91.10%` 也高出 **`+2.62 pp`**（`p = 0.442`），并把图像 Token 砍掉 **`31.5%`**（`1823.27`），附带可点击的像素级 Citation。相比之下，`CountBenchQA`（仅 `12/100 >= 1024px`）和 `OCRBench`（仅 `1/100 >= 1024px`）大多是小图，因此主动裁剪增益主要集中在 `V* Bench`。

### Q2. 为什么 `resize` 仿射矩阵的平移项是 $\frac{1}{2}(s_x - 1)$ 而不是 `0`？
因为在 OpenCV 和图像几何里，像素索引 $(x, y)$ 代表像素格子的**中心**，连续图像域是 $[-0.5, W-0.5]$。要让缩放前后边界严格对齐，必须满足 $x_{\text{dst}} + 0.5 = s_x (x_{\text{src}} + 0.5)$，解出来正是 $x_{\text{dst}} = s_x x_{\text{src}} + 0.5(s_x - 1)$。忽略这半像素偏移后，在 `crop → resize → rotate → letterbox` 4–5 层嵌套往返中会累积肉眼可见的漂移。加入该项后，我们 60 组随机 3–5 层变换的代数误差降到了 **`2.050e-13 px`**，像素往返最大误差仅 **`0.2008 px`**。

### Q3. 为什么 bbox 回投原图要变换 4 个角点，而不是只变换左上角和右下角？
一旦中间链路包含任意角度 `rotate`（如纠正歪斜路牌），原来的左上/右下角不再是旋转后轴对齐包围盒（AABB）的极值点。如果只投两个角点，得到的原图框会面积收缩甚至反序。变换全部 4 个角点后取 `[min x, min y, max x, max y]` 才能保证原图 AABB 完整包住目标区域。

### Q4. Binary Mask 是怎么回投原图的？为什么 IoU 是 `0.9960` 而不是 `1.0000`？
通过沿溯源树累乘逆矩阵 $M_{0 \leftarrow n}$，调用 `cv2.warpAffine(..., M[:2, :], (W_root, H_root))` 再阈值二值化。由于任意角度旋转与非整数缩放涉及离散像素网格重采样，边缘 1 像素会发生亚像素量化，因此不会是严格 `1.0000`；实测 Mask 往返 **`IoU = 0.9960`**、质心误差仅 **`0.0211 px`**。

### Q5. 在 RTX 5070 Ti（Blackwell `sm_120`）上部署视觉模型踩过什么真实坑？
三个实坑：
1. 老版 `groundingdino` 的 C++ CUDA 算子 `ms_deform_attn` 编译链繁琐且对 `sm_120` 不友好，直接改用原生 `transformers 5.27.1` 的 `GroundingDinoForObjectDetection` + `Sam2Model`（PyTorch `2.11.0+cu128`, `bf16`）；
2. `transformers 5.x` 接口变更：`post_process_grounded_object_detection` 参数从 `box_threshold` 变成 `threshold` 且返回键为 `"text_labels"`；`Sam2Processor` 在 `bf16` 下需先 `pred_masks.float().cpu()` 再做 `post_process_masks`；
3. 规避重型且易冲突的 PaddlePaddle，改用 CPU 版 `rapidocr-onnxruntime 1.4.4`（`0 MB` VRAM）。

### Q6. 大模型权重下载时 `hf-xet` 卡死怎么解决的？
在当前网络环境下 `hf-xet` 会卡在 `0 MB`，而部分镜像大文件又会 302 跳回主站。我们在 `scripts/download_models.py` 中强制 `HF_HUB_DISABLE_XET=1`，切换到支持原生 HTTP-Range `206` 的 **ModelScope CDN**，用 8 线程并发分段下载并做 SHA256 校验，稳定拉下 `grounding-dino-base`（`890.2 MB`）、`sam2.1-hiera-small`（`175.8 MB`）和 `Qwen2.5-VL-3B-Instruct`（`7.0 GB`）。同时补充抓回了 SAM 2.1 缺失的 `preprocessor_config.json` 与 `video_preprocessor_config.json`。

### Q7. 讲一个真实的缓存一致性 Bug：`RapidOCRTool` 冷启动 L2 Miss 是怎么定位的？
缓存 Key 由 `(image_sha256, tool_name, model_version, canonical_params_json)` 组成。最初 `RapidOCRTool` 在构造函数里写了占位版本号，直到 `.load()` 才更新成真实包版本，导致冷启动 `ExpertPool` 查询 L2 磁盘缓存时 Key 不一致而 Miss。修复方案是在 `__init__` 中立即通过 `importlib.metadata.version("rapidocr-onnxruntime")` 解析版本，修完后 L1/L2 命中率均为 **`100%`** 且字节完全一致。

### Q8. SAM2 的二值掩码怎么进 L2 磁盘缓存？为什么用原子写？
直接存二维 JSON 数组体积爆炸且慢，我们采用无损 `zlib_b64_u8` 压缩编码存入原子写 JSON（先写临时文件再 `os.replace`），避免并发或进程崩溃留下半截损坏 JSON。实测 L2 读取 P50 仅 **`4.67 ms`**（相对未缓存 `57.88 ms` 提速 **`12.40×`**），且 `byte_equal_l2 = True`。

### Q9. 三层隔离沙箱具体防住了哪些攻击？为什么光靠 AST 白名单不够？
AST 白名单（`ast_guard.py`）在执行前拦截危险导入（`os`/`subprocess`/`socket`/`urllib`/`mro`/`bltns`/`enum`/`codecs`）、`match/case`（防止 `MatchClass.kwd_attrs` 绕过）、私有/黑名单 `asname`/`arg`/`keyword`、属性反射逃逸（`Image.os.spawnv`/`Image.io.FileIO`/`getattr`/`globals`/`__subclasses__`）、文件读写（`open`/`cv2.imwrite`/`np.save`/`np.savez`/`np.fromregex`/`cv2.FileStorage`）与超大代码（`32 KB` / `2000` 节点）。同时在 `exec()` 前挂载 CPython C 层 **`sys.addaudithook`** 永久硬拦截 `open`、`os.*`、`subprocess.*`、`ctypes.*`、`socket.*`、`winreg.*` 与非白名单 `import`。叠加 `python -I` 隔离进程 + 内存 base64 传图 + **`512 MB` Windows Job Object / POSIX `RLIMIT_AS`** + 硬超时强杀，实测 **36/36** 攻击拦截、死循环 **`1012.2 ms`** 强杀、**2/2** 内存炸弹捕获为 `MemoryError`。

### Q10. `LoopGuard` 怎么防止 Agent 反复放大同一个地方陷入死循环？
除了硬预算（`max_steps`、`max_usd`、`max_wall_time_s`、`max_consecutive_errors`），我们记录每次有效裁剪在原图坐标下的 bbox，新裁剪请求若与历史裁剪 **IoU ≥ 0.85** 则判定为**视觉停滞（stagnation）**，注入纠偏提示要求换工具或给出结论；对轻微畸形的 JSON 工具调用则先尝试自动修复（限 `max_json_retries`），而不是直接崩溃。

### Q11. 你们在构建 Benchmark 时发现过什么数据泄漏或不可用问题？怎么处理的？
两个关键发现：
1. `nielsr/countbench` 的原图 URL 大量失效，且 caption 文本本身直接泄露了数量词；我们果断切换为自带图片且问答无泄漏的 **`vikhyatk/CountBenchQA`**（`100` 题，`seed=42`）。
2. `DreamMr/HR-Bench` 的 Viewer API 返回 `404`/`401`/空行，我们在 `docs/PROGRESS.md` 和 `README.md` 透明记录原因，改用 `echo840/OCRBench`（`100` 题，`seed=42`）作为 `hr_bench` 锁定替代集。

### Q12. `Tier 3 v1.0 → v1.1` 的真实得失是什么？为什么不隐藏 `V*` 掉了 `3.14 pp`？
`v1.0` 共有 `26 / 391` 个失败题，前两大根因是 `early_stop`（`38.5%`）和在 `run_python_sandbox` 里盲目做 OpenCV 阈值连通域计数（`15.4%`）。`v1.1` 做了两件事：一是要求计数优先走 `detect_objects(..., overlay_som=True)`，这直接把 **`CountBenchQA` 从 `91.00%` 拉到 `94.00%` (`+3.00 pp`, McNemar `p = 0.508`, `N=100`)**、整体延迟从 `15.31 s` 降到 **`12.79 s`**、总费用 **`-10.2%`**；二是一刀切加了“回答前必须 crop”，结果对原本 `768px` 就已清晰的 `V*` 题产生了过度裁剪，导致 `V*` 从 `93.72%` 滑落到 `90.58%`（McNemar `p = 0.307`, `N=191`）。**保留真实权衡比粉饰指标更重要**——工程结论很清晰：生产版应保留 SoM 计数规则，同时把强制裁剪改为仅在低置信度时触发。

### Q13. 为什么 `tier2_crop_only` 在整体 Micro（`93.86%`）上甚至略高于 `tier3_full_hybrid`（`93.35%`）？
分数据集看就一目了然：在真正考验超高分局部定位的 **`V* Bench`** 上，`tier3_full_hybrid` v1.0 是全场最高 **`93.72%`**（比 `tier2_crop_only` `92.15%` 高 **`+1.57 pp`**，比原生 4K `91.10%` 高 **`+2.62 pp`**）。整体微平均被 `CountBenchQA` 中 `v1.0` 的 4 道盲目 OpenCV 计数题（`-4%`）拉低了；一旦在 `v1.1` 修好计数策略，`CountBenchQA` 就追平到 `94.00%`。

### Q14. `Tier 4` 全本地 `Qwen2.5-VL-3B-Instruct` 只有 `28.39%`，跑它有什么意义？
第一，它证明了在 RTX 5070 Ti 上完全可以零 OOM、**`$0.0000` API 成本**跑通本地多模态推理（`V*` 平均 `0.71 s/q`）；第二，它用真实数据量化了**小参数量规划器的瓶颈在多轮工具调用可靠性（JSON 格式与规划遵循）而非显存**——这是云边协同（强规划在云端、密集感知在本地 5070 Ti）相比纯小模型端侧方案高出 **`+65 pp`** 的直接证据。

### Q15. C++20 核里 `mask_connected_components` 的 Python 参考已经用了 `cv2.connectedComponentsWithStats`（本身是 C++），为什么你的 C++20 版本还能快 `7.15×`？
因为 Python 参考实现在 `connectedComponentsWithStats` 之后，还需要额外做 `np.pad`、4 次整图布尔平移相加、乘掩码、`np.bincount` 来算暴露边界周长，再加上 Python 循环组装 dict——产生了多次 `1024×1024` 内存遍历和临时数组分配。我们的 C++20 版本在第二遍 Union-Find 路径解析时**融合（fuse）**了面积、质心、包围盒和 4 邻域暴露边周长统计，只多一次极轻量的缓存友好扫描，因此在 `1024×1024` 上把 P50 从 `19.89 ms` 降到了 **`2.78 ms` (`7.15×`)**，且所有字段 100% 精确一致。

### Q16. 怎么保证 C++20 的 `som_greedy_layout` 和 Python 的 `round()` 在 `.5` 边界上完全一致？
Python 的 `round()` 使用 **IEEE 754 银行家舍入（round-half-to-even）**，而 C++ 的 `std::round()` 是 half-away-from-zero，边界值会出现 1 像素差异。我们在 C++20 里显式使用了 `std::llrint()`（在默认 IEEE 754 舍入模式下即为 round-half-to-even），并对负数 `floor_div2` 场景配合 `std::max(0, ...)` 对齐语义，因此 `N=300` 密集聚簇测试达到 **`np.array_equal`**。

### Q17. 单算子加速比高达 `388.58×`，端到端也快了 388 倍吗？
**绝对不是（Amdahl 定律）**。`388.58×` 衡量的是 `N=2000` 密集框 CPU 贪心 NMS 从 `1106.22 ms` 降到 `2.85 ms` 的**单算子**收益。在本地 GPU 推理中，GroundingDINO P50 为 `119.93 ms`、SAM 2.1 为 `57.88 ms`、RapidOCR 为 `193.86 ms`；在云边协同多轮对话中，云端 VLM 网络与解码总耗时为 `12.79–15.31 s`。C++20 核的核心价值是消除高密度目标/拥挤 SoM 场景下可能发生的秒级 CPU 尾延迟尖峰。

### Q18. Phase 6 工作台接 Phase 3 真实 Trace 时遇到哪些适配问题？怎么做的安全防护？
Phase 3 输出的是嵌套的 `TraceRecord`（坐标在 `citations[].root_bbox`、`tool_executions[]` 里藏着 `sandbox_code`/`sandbox_stdout`、标签带 `#1 ...` 前缀、图片仅记录 `image_name`）。我们在 `server/replay.py` 里做了兼容归一化层：统一提取 `root_bbox`、`som_id`、`image_tokens` 与 `total_estimated_usd`，并用 `TraceStore(traces_dir, uploads_dir=...)` 安全解析 `/api/uploads/<image_name>`；同时用 `validate_safe_id()` 和 `resolve_safe_child()` 严格拦截 `/`, `\`, `..`, `%2e%2e` 与目录逃逸（全返回 `400`）。

### Q19. 跑 `2,346` 次云端评测时遇到中转站 SSL 断流怎么办？仓库里每题 Token 明细都能直接重算吗？
首轮 `v1.0` 评测因为中转站 `[SSL: UNEXPECTED_EOF_WHILE_READING]` 出现 11 次瞬时错误。我们在 `openai_compat.py` 里针对 `(httpx.TimeoutException, httpx.TransportError)` 增加了 **4 次指数退避重试**，配合 `scripts/run_eval.py` 的逐题持久化断点续跑，最终 6 档 × 391 题全部以 **`0 errors`** 干净冻结。**关于可复核口径**：`benchmarks/eval_*.json` 提交了全部 `2,346` 条逐题记录的预测、参考答案、正确性、延迟、USD、`stop_reason` 与 `tools_used`，可直接重算准确率、费用、延迟及 McNemar p 值；完整 `traces/` 目录未入库（`.gitignore`），Token 指标以评测级汇总（`avg_prompt_tokens` / `avg_image_tokens` / `avg_completion_tokens`）呈现，并辅以 `docs/assets/eval_trace_samples/` 下 `18` 份脱敏完整 Trace JSON 样本供抽查。

### Q20. 如果继续做 `VisionSleuth v2.0`，最值得投入的 3 个方向是什么？
1. **自适应门控策略（解决 `v1.0 → v1.1` 权衡）**：保留 `v1.1` 的 SoM 计数规则，并基于概览图熵值 / 目标尺度或首轮置信度动态决定是否强制 `crop_and_zoom`，兼得 `V* 93.7%+` 与 `CountBenchQA 94%+`。
2. **更强本地端侧规划器**：在 RTX 5070 Ti `16 GB` 显存内把 `Qwen2.5-VL-3B` 升级到 `7B/8B` 量化模型（AWQ/EXL2）或做工具调用 SFT/DPO 微调，缩小与云边协同 `65 pp` 的差距。
3. **动态分辨率 + 视频帧溯源**：将 `3×3` 仿射溯源树扩展为 `(t, 3×3)` 时空溯源图，把同一套 `ExpertPool`、缓存、沙箱和 Workbench 无缝复用到长视频细粒度取证。
