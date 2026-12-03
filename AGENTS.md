# Agent 操作指南（`InklingEngine`）

## 1. 双远端边界与上游对照基线
- **远端分工**：`origin` 指向公开上游 `ManyGlue0/InklingEngine`（保留 `crates/` 作为 Rust + CUDA 逐比特与逐词元参考基线，**严禁推送 `origin` 或删除参照代码**）；自有 Zig `0.17.1` + Ampere `sm_86` 主干位于 `main` 分支，仅允许推送个人远端 `fork`（`https://github.com/p3psi-boo/InklingEngine.git`）。
- **文档与产物卫生**：遵循 `$coding-skills`（零代码注释，维护内联 `zig build test-*` 用例，不拆独立单测文件）；`README.md` 与 `docs/` 统一使用客观技术术语与平实陈述句，**严禁使用任何营销宣传辞令**；严禁将 `.zig-cache/`、`zig-out/`、`*.fatbin`、`*.ink3090` 或模型权重提交入库。

## 2. `cer3` 真机 RTX 3090 评测与声明式持久化红线
- **空卡评测守卫**：开发机 `cmcc-work` 无 NVIDIA GPU；CUDA 编译、吞吐压测与线上服务运行于 `cer3`（RTX 3090 24 GiB，`sm_86`）。`cer3` 常驻 `inkling-server.service`（监听 `0.0.0.0:8080`，占用约 20.4 GiB 显存，经 Nginx `:80` 暴露 `http://inkling-server.internal` 与旧别名 `http://gemma-server.internal`）；执行真机压测或质量对比前须先核实空闲显存，经授权临时停服评测后必须恢复原服务。
- **NixOS 声明式持久化**：`cer3` 为 NixOS 主机（`/etc/systemd/system` 只读），持久化服务与打包配置统一修改 `~/nixcfg/hosts/cer3/{default.nix,services/inkling-server.nix,pkgs/inkling-engine/default.nix}` 并在 `cer3` 本机执行整机切换，**严禁手写 unit/drop-in 或拿临时单元冒充持久化**。在 `cer3` 拉取 Hugging Face 大权重遇默认解析 TLS 中断时，优先核实可达 IPv4 CDN 节点并用 `aria2c -c` 续传校验精确字节数与 `GGUF` 魔数，禁止经开发机慢速 SSH 流式中转。
- **核函数无损与零溢出门禁**：长批（Prefill）与短批（Prompt Cache 命中）核函数分支必须保持一致的浮点乘加缩放归约顺序，防止触发 `PromptCacheMismatch`；新增或修改 `sm_86` 核函数必须开启 `-Dptxas-verbose=true` 确认 `0 B spill`，且 `block_threads * regs <= 65536`。

## 3. 本地离线与真机编译校验命令
- **`cmcc-work` 无卡离线校验（默认 `$PATH` 无 `zig`，须经 `nix shell` 调用；日常改动免加 `ReleaseFast`，可按模块单跑 `test-server` 或 `test-engine`）**：
  ```bash
  nix shell nixpkgs#zig -c sh -c 'zig fmt --check src build.zig && zig build test-core -Dno-cuda=true'
  ```
- **`cer3` 真机 `sm_86` 编译与寄存器溢出核验**：
  ```bash
  zig build -Dcuda-archs=86 -Doptimize=ReleaseFast -Dptxas-verbose=true
  ```
