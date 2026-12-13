# Strata Lab

用 Rust 管理本地 GGUF 小模型、运行多轮聊天、生成文本和比较推理速度。推理由 [RustingStrata v1.8.2](https://github.com/RustingStudio/RustingStrata/releases/tag/v1.8.2) 官方可执行程序完成。项目不内置第二套推理内核，也不需要启动 HTTP 服务。

## 首次运行

需要支持 Rust 2024 的稳定工具链。NVIDIA 路径需要驱动及可加载的 NVRTC。Windows x64 在仓库根目录打开 PowerShell 7.4 或更新版本，执行下列命令。

```powershell
./scripts/setup-strata.ps1
cargo run -- list
cargo run -- chat --model qwen3_5.0_8b_q4 --think false --ctx 4096 --chunk 256
```

脚本只在首次运行时下载官方程序，在本地 .runtime 目录按固定 SHA-256 核验，只设置当前会话的 STRATA_BIN。新终端重新运行该脚本即可。已有安装或使用 Linux 时，将 rustingstrata 放入 PATH，或将 STRATA_BIN 设为其完整路径。驱动之外的 NVRTC 可通过上游的 STRATA_NVRTC 指定。首次运行可能花几分钟编译内核。

聊天期间引擎常驻，输入多行可连续对话，Ctrl+C 退出，重新启动清空历史。默认 GPU 后端为 CUDA，也可显式传 --backend vulkan。模型选择顺序为紧跟子命令的 --model、GEN_MODEL、模型表里标星的默认项。保留原默认的 Qwen3.5 4B。--model 也可直接接本地 .gguf 文件路径。

## 权重和缓存

- 运行 `cargo run -- list` 查看 5 款 Qwen 和两种 Bonsai 2B。默认模型表在编译时嵌入，STRATA_MODELS 可指向自定义 TOML。
- 对注册名，先从 STRATA_MODEL_DIR 匹配文件名，再查 Hugging Face 缓存，未命中时下载。可用 `cargo run -- fetch --model bonsai.ptq1` 提前准备。设置 HF_HUB_OFFLINE=1 可禁止此项目联网取权重或模板。
- 大模型按需下载。权重、缓存、运行程序和含本机路径的原始报告请放在仓库外或被忽略的目录中。

## 实验

```powershell
cargo run -- chat --model bonsai.q2 --think false --ctx 4096 --chunk 256
cargo run -- generate --model qwen3_5.2b_q4 --prompt "长江发源于" -n 64
cargo run -- bench --model bonsai.ptq1 --pp 38,428 --tg 64 --reps 5 --ctx 4096 --chunk 256 --json-out before.json
cargo run -- calibrate --model bonsai.ptq1 --pp 38,428 --tg 64 --samples 8 --reps 2
cargo run -- bench --model bonsai.ptq1 --pp 38,428 --tg 64 --reps 5 --ctx 4096 --json-out after.json
cargo run --example compare -- before.json after.json
```

generate 原样续写提示，不自动包聊天模板。可通过 --prompt - 从标准输入读入。各子命令的 --help 由上游提供。校准会写上游缓存，后续运行优先使用显式参数。比较前固定权重、输入、后台负载和引擎版本。示例中的前后配置同时涉及分块大小和校准，若只测校准收益，两次 bench 都不要传 --chunk。compare 核对模型文件名、后端、上下文、KV 格式、生成长度、轮数和输入长度顺序，不能验证权重哈希、实际提示内容或输出质量。

## 可选工具实验

`cargo run --example agent -- "读取指定文件并概括"` 会允许模型使用文件读取和网页抓取工具，仅在可信环境中显式使用。普通 chat 不注册这些工具。工具循环通过 tokenizer_repo 取聊天模板，每轮把完整历史交给 generate 进程，按轮输出并限制工具结果为 4096 字符。该模式会重新加载模型，未复用跨轮 KV。Bonsai 条目仅供原生聊天、生成和基准使用。

## 开发验证

```sh
cargo fmt --all -- --check
cargo test --all-targets
cargo clippy --all-targets
```

默认测试无需 GPU、模型或已安装的引擎。CLI 测试用独立进程检查参数边界、输入输出与退出状态。带 ignored 标记的测试可能读取模型、访问网络或调用工具。引擎和权重分别适用各自的许可。
