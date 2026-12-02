# InklingEngine

InklingEngine 是面向 Inkling 2 Mini 模型的 NVIDIA GPU 推理引擎。本仓库基于上游 InklingEngine（原 Rust + CUDA 实现，保留于 `crates/` 目录作为参照实现），提供完整的 Zig 0.17.1 宿主实现（`build.zig`、`src/core/`、`src/cuda/`、`src/engine/`、`src/server/`、`src/main.zig`）以及面向 NVIDIA RTX 3090（Ampere `sm_86`）的 CUDA 核函数目录（`kernels/`）。

> InklingEngine 为独立项目，与 Thinking Machines Lab 无隶属或背书关系。

## 1. 项目定位与仓库结构

### 目标模型架构

- **模型**：Inkling 2 Mini（GGUF 架构标识 `inkling2` / `inkling2_loop`）。
- **网络拓扑**：24 个物理层，其中核心 12 层循环执行 3 遍，共 48 个逻辑计算步（pass）；前馈网络采用 128 选 8 MoE。
- **注意力与位置编码**：40 个滑窗注意力层（FP16 KV Cache）与 8 个全注意力层（支持量化 KV Cache）；不使用 RoPE，采用学习式相对位置偏置（learned relative position bias）与 attention sink。

### Zig 宿主实现特性

Zig 实现（版本 `0.5.2`，最低要求 Zig `0.17.1`）不依赖外部 C/Rust 运行时库与外部 HTTP 框架：

- **CUDA 运行时加载**：通过动态加载 `libcuda.so.1`（CUDA Driver API）与 NVML 直接管理设备内存、流、事件与 CUDA Graph。
- **GGUF 解析**：内置 GGUF v2/v3 `mmap` 解析器，支持张量元数据读取与零拷贝权重映射。
- **分词与模板**：纯 Zig 实现 o200k BPE 分词器（在 579,263 段 Unicode 测试语料上与 Python `regex` 基准保持 0 差异）与聊天模板渲染器（与 Jinja oracle 保持 0 差异）。
- **量化编解码**：完整实现 18 种 GGML 量化格式的标量解码与权重重排，数值输出与 Rust 参照实现逐比特一致。
- **全功能扩展**：纯 Zig 原生覆盖 OpenAI 兼容 HTTP/SSE 服务端、JSON Schema 结构化输出约束解码、多模态视觉编码、LoRA 适配器加载、DSpark/DFlash2 投机解码、多流批处理以及分层 CPU MoE 卸载。

### 目录结构

| 路径 | 说明 |
|---|---|
| `build.zig` / `build.zig.zon` | Zig 构建脚本与包清单 |
| `src/core/` | GGUF 解析、配置加载、o200k 分词器、聊天模板与 `.npy` 读取 |
| `src/cuda/` | CUDA Driver API 与 NVML 动态绑定封装 |
| `src/engine/` | 量化编解码（`codecs.zig`）、权重重排（`repack.zig`）、GPU 剖析（`profile.zig`）、`.ink3090` 打包（`pack3090.zig`）、DFlash2 投机解码（`dflash2.zig`）、DSpark 投机解码（`dspark.zig`）、多流批处理（`parallel.zig`）、LoRA 适配器（`lora.zig`）、图像解码与视觉编码（`image.zig`、`vision.zig`）、CPU MoE 卸载规划与执行（`offload.zig`、`cpu_moe.zig`） |
| `src/server/` | 纯 Zig OpenAI 兼容 HTTP/SSE 服务端（`root.zig`）、请求/响应与鉴权协议（`protocol.zig`）、JSON Schema 约束解码（`structured.zig`） |
| `src/main.zig` | CLI 入口与全部 23 个子命令实现 |
| `kernels/` | CUDA `.cu` / `.cuh` 核函数源码 |
| `crates/` | 保留的上游 Rust + CUDA 参照实现 |
| `docs/` | 模型结构、服务端与性能说明文档 |
| `tests/` / `tools/` | 测试语料、参考脚本与辅助工具 |

## 2. 构建方式与环境依赖

### 环境依赖

- **Zig**：`0.17.1`
- **CUDA Toolkit**：`nvcc`（已验证 CUDA `13.0.88` + GCC `15.3.0`）
- **NVIDIA 驱动**：Linux 环境需可动态加载 `libcuda.so.1`（建议支持 CUDA 12.8+）

### 常用构建命令

```sh
# 针对指定计算能力（如 RTX 3090 sm_86）编译 fatbin 与 ReleaseFast 可执行文件
zig build -Dcuda-archs=86 -Doptimize=ReleaseFast

# 输出 ptxas 寄存器与 local memory spill 统计
zig build -Dcuda-archs=86 -Doptimize=ReleaseFast -Dptxas-verbose=true

# 复用已编译好的 CUDA fatbin
zig build -Dfatbin=/path/to/inkling_kernels.fatbin -Doptimize=ReleaseFast

# 无 GPU 宿主环境编译（嵌入空 fatbin）
zig build -Dno-cuda=true -Doptimize=ReleaseFast

# 离线单元测试（共 42 项；test-core 默认联动 test-engine 与 test-server）
zig build test-core -Dno-cuda=true
zig build test-engine -Dno-cuda=true
zig build test-server -Dno-cuda=true
```

构建产物默认输出至 `zig-out/bin/inkling`。`build.zig` 支持通过环境变量 `NVCC`（或 `CUDA_PATH`）与 `NVCC_CCBIN` 指定编译器路径。

### NixOS / Nix 构建示例

在 NixOS 或纯 Nix 开发环境中，可通过 `NVCC_PREPEND_FLAGS` 与 `NVCC_CCBIN` 显式传入头文件与宿主机 GCC 路径：

```sh
nix shell nixpkgs#zig nixpkgs#cudaPackages.cuda_nvcc nixpkgs#cudaPackages.cuda_cudart nixpkgs#cudaPackages.cuda_crt nixpkgs#cudaPackages.cuda_cccl nixpkgs#gcc15 --command env \
  NVCC_CCBIN="$(command -v g++)" \
  NVCC_PREPEND_FLAGS="-I${CUDA_CRT_INC} -I${CUDA_CUDART_INC} -I${CUDA_CCCL_INC}" \
  zig build -Dcuda-archs=86 -Doptimize=ReleaseFast
```

若使用独立 flake 或 `nix develop` 环境，将上述 `-I` 参数替换为对应 store 路径下的 `include` 目录即可。

## 3. CLI 子命令与核心参数

全局选项位于子命令之前：

```sh
inkling [--top-k 4..8] [--kv K[:V] | --kv-k K --kv-v V] [--offload auto|off|none|all|N] [--parallel 1..8] [--lora PATH] [--draft PATH] [--draft-n N] [--draft-tree W] COMMAND ...
```

### 核心全局选项

- `--kv <fmt>` / `--kv-k <fmt>` / `--kv-v <fmt>`：设置全注意力层 KV Cache 存储格式，可选 `q4`、`q5`、`q6`、`q8`、`f16`（默认 `q6`）。在 `bench` 子命令中 `--kv` 支持逗号分隔列表（如 `--kv q4,q6,q8`）。也可通过环境变量 `INKLING_KV`、`INKLING_KV_K`、`INKLING_KV_V`、`INKLING_KV_LIST` 配置。
- `--offload <auto|off|none|all|N>`：设置 MoE 专家权重 CPU 卸载策略（默认 `auto`；也可通过 `INKLING_OFFLOAD` 配置）。
- `--draft <path>`：加载草稿模型路径（环境变量 `INKLING_DRAFT`）。传入目录时加载 DFlash2 草稿模型，传入 `.gguf` 文件时加载 DSpark 草稿模型。
- `--draft-n <N>`：设置链式草稿步长 `N`（支持 `1..7`，默认 `3`；环境变量 `INKLING_DRAFT_N`）。
- `--draft-tree <W>`：设置 DFlash2 晶格树宽度 `W`（支持 `0..16`，默认 `8`；设为 `0` 时切换回链式草稿模式；环境变量 `INKLING_DRAFT_TREE`）。
- `--parallel <1..8>`：设置批处理并发流数量（支持 `1..8`，环境变量 `INKLING_PARALLEL`）。
- `--lora <path>`：加载 llama.cpp 格式的 GGUF LoRA 适配器文件（环境变量 `INKLING_LORA`）。
- `--top-k <4..8>`：设置 MoE 路由激活专家数（默认 `8`；注意在 `serve` 子命令之后出现的 `--top-k` 表示采样参数而非 MoE 路由数）。设为小于 `8` 属于实验性路由裁剪，会引入输出精度损失。

### 子命令列表（共 23 个）

以下子命令与选项均与 [src/main.zig](src/main.zig) 实际解析逻辑对应：

| 子命令 | 用法与支持选项 | 说明 |
|---|---|---|
| `serve` | `inkling serve MODEL [--mmproj PATH] [--ctx 131072] [--host 127.0.0.1] [--port 8080] [--api-key K] [--model-id ID] [--insecure-no-auth] [--cors] [--silent] [--reasoning-budget N] [--no-loop-guard] [--temp 0.8] [--top-p 0.95] [--top-k 40] [--min-p 0.05] [--repeat-penalty 1.0] [--repeat-last-n 64]` | 启动 OpenAI 兼容 HTTP/SSE 服务端（默认 `--ctx 131072`、`--host 127.0.0.1`、`--port 8080`，`--api-key` 可由 `INKLING_API_KEY` 提供） |
| `generate` | `inkling generate MODEL PROMPT_OR_FILE [MAX_NEW] [--temp T] [--seed N] [--ctx N] [--draft DIR]` | 单流文本生成（`PROMPT_OR_FILE` 可为文本或 UTF-8 文件路径，默认最大生成 64 token、`--ctx 16384`） |
| `bench` | `inkling bench MODEL [--ctx N] [--fill LIST] [--gen N] [--kv LIST] [--draft DIR]` | 测试不同上下文深度（`--fill` 逗号分隔，如 `0,8k,32k,128k`）的 Prefill 与 Decode 吞吐 |
| `spectest` | `inkling spectest MODEL DRAFT [--tree W] [--gen N] [--prompt TEXT] [--probe-cascade] [--profile-tree]` | 对比无草稿、链式与晶格树投机解码的匹配前缀、接受率与各阶段 GPU 耗时 |
| `profile` | `inkling profile MODEL [--ctx N] [--fill LIST] [--steps 32] [--kv q6]` | 基于 `cuEventElapsedTime` 输出 Prefill 与 Decode 逐阶段、逐核函数 GPU 耗时统计 |
| `partest` | `inkling partest MODEL [128]` | 验证多流并发批处理（需配合 `--parallel`）的输出一致性与吞吐 |
| `visiontest` | `inkling visiontest MODEL MMPROJ [400]` | 验证 `--mmproj` 视觉编码输出形状与数值精度，并统计不同分辨率编码耗时 |
| `cpumoetest` | `inkling cpumoetest MODEL` | 验证分层 CPU MoE 卸载与 CUDA Graph 主机回调的数值一致性与耗时（未传 `--offload` 时默认 `.all`） |
| `chaintest` | `inkling chaintest MODEL` | 验证链式投机解码短链 argmax 输出一致性 |
| `kvstudy` | `inkling kvstudy MODEL [32768]` | 评测不同 KV Cache 量化配置在指定上下文位置上的 top-1 一致率 |
| `gemmtest` | `inkling gemmtest MODEL` | 校验量化矩阵乘法核函数数值误差与延迟 |
| `attnbench` | `inkling attnbench DEPTH [q6] [200]` | 测量指定上下文深度下的注意力核函数耗时与精度 |
| `smoke` | `inkling smoke` | 运行基础核函数（含 AXPY 与 LoRA 核函数）无模型冒烟测试 |
| `specbench` | `inkling specbench MODEL [4096]` | 评测不同草稿步长或树宽在指定深度下的投机解码吞吐 |
| `codectest` | `inkling codectest MODEL [OUT_DIR]` | 校验 CPU 标量反量化与 CUDA 核函数反量化数值误差，并导出供 `tools/codec_oracle.py` 对比的数据 |
| `cachetest` | `inkling cachetest MODEL` | 验证前缀复用（extension / snapshot / repeat）与采样种子可复现性 |
| `validate` | `inkling validate MODEL DUMP [--prefill]` | 对照 `.npy` 参考导出目录计算逐位置 KL 散度与 top-1 一致率 |
| `tokenize` | `inkling tokenize MODEL FILE [--special]` | 对输入文件分词并执行往返解码一致性校验 |
| `inspect` | `inkling inspect MODEL` | 输出 GGUF 元数据、模型配置、48 步调度序列、按量化类型统计的权重体积与理论带宽上限 |
| `rendertest` | `inkling rendertest CASES` | 读取 JSON 测试集并输出聊天模板渲染结果 |
| `vraminfo` | `inkling vraminfo` | 查询 CUDA 与 NVML 报告的显存总量与可用显存 |
| `pack-3090` | `inkling pack-3090 INPUT.gguf OUTPUT.ink3090 [--profile=0\|1]` | 将 GGUF 打包为 `.ink3090` v1 离线格式（默认 `--profile=1`） |
| `version` | `inkling version`（或 `-V` / `--version`） | 输出当前版本号 |

## 4. RTX 3090 (`sm_86`) 优化架构与纯 Zig 扩展能力

### 无损核心优化

1. **AD-Q4_K 权重拆分与异步上传**：对 `Q4_K` 与 `Q5_0` 权重执行平面分离（scale 与 quant 分离为 SoA 布局），结合复用线程池与双缓冲锁页内存（pinned memory）异步 DMA 上传，缩短模型加载时间并提升访存合并度。
2. **单 Graph 零主机同步 DFlash2 晶格树投机解码**：将草稿选择（`ink_df_select_tree`）、独立暂存 KV 的树注意力（`ink_attn_tree`）、沿父链回溯的树状短卷积与设备端验收提交（`ink_tree_verify_commit`）整合入单 CUDA Graph，消除解码环路内的主机同步开销。
3. **树验证专项 `sm_86` 核函数**（以下核函数均经 `ptxas` 验证为 `0 B` local memory spill）：
   - `ink_moe_gate_up_tree_ad_u`（63 regs）与 `ink_moe_down_tree_ad_u`（62 regs）：统一采用 `TM=8, PD=3` 三级预取 `dp4a` 微核。
   - `ink_gemm_q8_m16n32`（75 regs）与 `ink_mv_q8q_b9`（96 regs）：面向树验证混合短批投影的量化矩阵乘法与向量乘法核函数。
   - `ink_router_tree`（34 regs）与 `ink_topk_route_tree`（33 regs）：融合 MoE 路由打分与并行前缀和重排。
   - `ink_attn_prefill`：利用 GQA 三头共享 KV 减少重复加载；同时消除了每轮 192 次暂存 D2D 拷贝，并在空分片顶层增加早退路径。
4. **内置 GPU 剖析**：`inkling profile` 使用 `cuEventElapsedTime` 采集并汇总 Prefill 与 Decode 各个算子阶段及核函数的实际 GPU 耗时。

### 实验性低比特离线格式（`.ink3090` v1）

`pack-3090` 子命令可将源 GGUF 转换为单 Slab 布局的 `.ink3090` v1 文件：

- `--profile=0`：无损预重排格式，保留源量化精度并消除运行时重排开销。
- `--profile=1`：实验性低比特二次量化格式，将 `Wq`、`Wgate`、`Wo`、`W_out` 重量化为 `Q4_3090`，MoE 专家重量化为 `Q3_3090`（平均 `3.44 bpw`，整模型体积 `11.2 GB`；在 `--ctx 131072 --kv q6` 下总显存占用 `13.8 GiB`，较原 GGUF 减少 `4.5 GiB`）。

**精度边界说明**：实测表明 `--profile=1` 的二次低比特量化以及 `--top-k < 8` 的路由裁剪均会引入事实准确度退化与复杂逻辑推理失误。需要高准确度或生产级输出的场景应使用原 GGUF 无损路径（或 `--profile=0`）并保持默认 `--top-k 8`。

### 纯 Zig 服务端与扩展能力

- **OpenAI HTTP/SSE 服务端（`src/server/`）**：基于 Zig `0.17.1` `std.Io.net` 与 `std.http.Server` 实现，零外部 HTTP 框架依赖；支持 `GET/HEAD /health`、`GET/HEAD /v1/models`、`POST /v1/chat/completions`、`POST /v1/completions`；非 loopback 监听强制要求鉴权（`--api-key` 或显式 `--insecure-no-auth`）；支持 CORS opt-in（`--cors`）、请求体上限校验、SSE 流式输出与客户端断连取消、单流与 `--parallel 1..8` 批调度、`LoopGuard`、`ReasoningBudget` 与工具调用流式解析。
- **纯 Zig 结构化输出约束解码（`src/server/structured.zig`）**：零 `llguidance` 依赖，支持 `response_format` 的 `text`、`json_object` 与 `json_schema`；覆盖 `type`、`properties`、`required`、`additionalProperties`、`items`、`enum`、`const`、`anyOf`、`oneOf`、本地 `$defs`/`definitions` `$ref`、`minItems`/`maxItems`、`minLength`/`maxLength`；在思考阶段不加约束，进入 `<|content_text|>` 后按 `u32` 词表位集掩码执行逐 token 约束。
- **多模态视觉（`src/engine/image.zig` + `vision.zig`）**：纯 Zig 解码 PNG、Baseline JPEG、24/32-bit BMP 与 GIF 首帧，支持 `--mmproj`（`clip` / `inkling2v`）ViT 编码与服务端有上限图像嵌入缓存。
- **LoRA / DSpark / CPU MoE Offload**：支持 llama.cpp 格式 GGUF LoRA（Q/K/V/O 目标张量，偶数 rank `<= 64`）、DSpark `.gguf` 草稿模型，以及基于常驻线程池、Zig `@Vector` SIMD 与 `cuLaunchHostFunc` CUDA Graph 回调的分层 CPU MoE 卸载。

## 5. 实测性能与正确性基线

以下全部实测数据均在同一测试条件下采集：

- **测试环境**：Linux（`cer3`），NVIDIA RTX 3090 24 GiB，驱动 `595.112.07` / CUDA `13.0.88`
- **模型与配置**：`Inkling-2-Mini-Uncensored-AD-Q4_K.gguf`，`--kv q6`，`--ctx 131072`

### 无草稿性能对比（R0 Rust vs Zig 无损 vs 实验 `.ink3090` Profile 1）

| 指标 | R0 Rust (GGUF) | Zig 无损 (GGUF) | Zig 实验 `.ink3090` P1 (`K=8`) | Zig 实验 `.ink3090` P1 (`K=4`) |
|---|---|---|---|---|
| 预热页缓存加载耗时 | 11.6 s | 4.1 s | 2.65 s | 2.65 s |
| 0k Decode | 142.2 tok/s | 145.0 tok/s | 175.7 tok/s | 203.2 tok/s |
| 128k Decode | 104.7 tok/s | 106.1 tok/s | 121.8 tok/s | 133.8 tok/s |
| 8k Prefill | 3,612 tok/s | 4,536 tok/s | 4,988 tok/s | — |
| 32k Prefill | 3,160 tok/s | 3,862 tok/s | 4,191 tok/s | — |
| 128k Prefill | 2,114 tok/s | 2,421 tok/s | 2,552 tok/s | — |

> 注：`.ink3090` Profile 1 在冷盘状态下的加载耗时约为 `22.6 s`（受限于约 `0.5 GB/s` 的磁盘读取吞吐）。

### 无损 DFlash2 晶格树投机解码实测（原 GGUF `AD-Q4_K`，`K=8`）

对比基线为同环境下 R0 无草稿与 Rust DFlash2（`176.9 tok/s`）：

| 测试场景 | 生成长度 | 树宽 `W` | 实测吞吐 | 每轮耗时 / 加速比备注 |
|---|---|---|---|---|
| 红黑树 C 实现 | 256 tok | `W=6` | 278.3 tok/s | 17.69 ms/pass，256/256 token 完全匹配 |
| 红黑树 C 实现 | 256 tok | `W=8` | 263.0 tok/s | 19.47 ms/pass，256/256 token 完全匹配 |
| 红黑树 C 实现 | 256 tok | `W=12` | 252.5 tok/s | 21.57 ms/pass，256/256 token 完全匹配 |
| 英文 CUDA 科普 | 256 tok | `W=6` | 191.6 tok/s | — |
| 英文 CUDA 科普 | 256 tok | `W=8` | 189.9 tok/s | — |
| 32k 长上下文 | 128 tok | `W=8` | 298.3 tok/s | 2.40×（vs R0 无草稿 124.4 tok/s） |
| 128k 长上下文 | 128 tok | `W=8` | 234.8 tok/s | 2.24×（vs R0 无草稿 104.8 tok/s） |
| 128k 长上下文 | 128 tok | `W=10` | 239.8 tok/s | 2.29×（vs R0 无草稿 104.8 tok/s） |

> 注：中文散文生成受限于 DFlash2 草稿接受率（平均 2.1–2.3 tok/pass），实测吞吐约 `123–127 tok/s`，中文散文场景建议关闭 `--draft`。

### 回归校验与 6 题能力验证

- **算子与缓存回归**：`codectest` 6/6 张量误差 `0.000e0`；`cachetest` 3/3 全部通过；无草稿 `generate` 输出与 Rust 参照实现 `654/655` 字节一致。
- **6 题能力评测**（涵盖 Python 区间合并、LRU 缓存、多步数学计算、三盒逻辑推理、CUDA 事实问答、严格 JSON Schema 输出）：
  - Rust R0、Zig Tier 1 无损、Zig 无损 DFlash2 `W=8` 与 `W=12` 均取得 **6/6 通过**。
  - 终版 `W=8` 在 6 题上的总生成耗时为 `10.34 s`，有效均值 `258.1 tok/s`；`W=12` 总生成耗时为 `11.34 s`，有效均值 `236.6 tok/s`。
  - 实验性 `.ink3090` Profile 1 与 `K < 8` 配置在该评测中出现事实或逻辑推理失误（得分为 `4/6` 至 `5/6`）。

### 全功能与服务端真机验收（`cer3` RTX 3090）

- **Live Zig `inkling serve`**：
  - `/health` 返回 `200`；`/v1/models` 鉴权校验未带密钥返回 `401`、带有效密钥返回 `200`。
  - 非流式与 SSE 流式输出均正常工作；`tools/server_smoke.py` 三轮工具调用全过。
  - 单流与 4 槽 JSON Schema 约束输出均严格通过。
  - 4 路并发请求（3 路 SSE + 1 路 JSON）全部返回 `200` 且零串话，合计吞吐 `252.3 tok/s`（`992 tok / 3.931 s`）；客户端断连取消后服务端正常恢复。
- **多模态视觉（`mmproj-Inkling-2-Mini-Uncensored-F16.gguf`）**：
  - `visiontest 400` 投影输出形状 `{2304, 100}`，与 Rust 参照实现抽样最大绝对差 `0.0004`（总和差 `0.0404%`）。
  - 图像编码耗时：640×640 为 `22.9 ms`（Rust `38.5 ms`）、1280×1280 为 `97.9 ms`（Rust `132.6 ms`）、2560×2560 为 `723.2 ms`（Rust `848.4 ms`）。
  - Live `tools/vision_smoke.py` 两轮通过：首轮耗时 `0.80 s`（准确识别图形与文字），次轮耗时 `0.43 s`（命中图像嵌入与 194 token 提示词缓存）。
- **CLI GPU 扩展回归**：
  - `smoke`：AXPY 与 LoRA 核函数测试 0 mismatch。
  - `partest --parallel 4`：64/64 输出一致，吞吐 `260.3 tok/s`。
  - `chaintest`：短链 argmax `19/19` 一致。
  - `gemmtest`：最大数值误差 `9.537e-7`。
  - `cpumoetest --offload 2`：CUDA Graph 内执行 16 次 CPU MoE 回调并完成校验。
  - `attnbench`：数值误差 `0`。
  - `kvstudy`：1,024 位置 `q6` 配置 top-1 一致率 `98.24%`。
  - 无损 DFlash2 `W=8` 红黑树测试：`262.7 tok/s`（`256/256` token 完全匹配）。

## 6. 当前范围与限制

### Zig 端已覆盖能力

纯 Zig 实现已完整覆盖推理引擎、OpenAI 兼容服务端与全部 23 个 CLI 子命令，包括单流与多流（`--parallel 1..8`）推理、DFlash2 与 DSpark 投机解码、GGUF/LoRA/多模态视觉加载、JSON Schema 结构化输出约束、分层 CPU MoE 卸载、GPU 剖析、回归校准与 `.ink3090` 离线打包。

### 已知边界与参照实现说明

- **图像解码边界**：纯 Zig 图像解码当前支持 PNG、Baseline JPEG、24/32-bit BMP 与 GIF 首帧，不支持 WebP 与渐进式 JPEG。
- **结构化输出边界**：纯 Zig JSON Schema 引擎覆盖常用 Schema 关键字子集（`type`、`properties`、`required`、`additionalProperties`、`items`、`enum`、`const`、`anyOf`、`oneOf`、本地 `$defs`/`definitions` `$ref`、`minItems`/`maxItems`、`minLength`/`maxLength`），不等价于完整 `llguidance` 任意正则或 CFG 语法。
- **CPU Offload 组合限制**：CPU MoE offload 不与 `--parallel`（多流批处理）、`--draft`（投机解码）或 `.ink3090` 打包模型同时启用。
- **上游参照实现**：`crates/` 目录保留作上游 Rust + CUDA 参照实现。

## 上游来源与许可证

- **上游项目**：基于 InklingEngine 原 Rust + CUDA 引擎（保留于 `crates/` 目录）。
- **模型与资产**：Inkling 2 Mini（Thinking Machines Lab，Apache-2.0）、GGUF 转换与量化（Unsloth / AtomicChat，Apache-2.0）、DFlash2 草稿模型（Inco AI，Apache-2.0）、参照实现参考（`llama.cpp` Unsloth 分支，MIT）。
- **许可证**：本仓库采用 [MIT License](LICENSE)，第三方声明见 [NOTICE](NOTICE)。
