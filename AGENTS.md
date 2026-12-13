# candle-llm-chat 协作指引

## 思维规则

遇到问题时先用中文思考和分析，理清思路后再输出英文代码或文档。分析过程使用中文，保持思维连贯性。

## 项目定位

Rust 本地推理实验室。在消费级显卡上跑通前沿开源小模型，优先 0.5B 到 9B。先查上游发布包和实际源码，已有实现优先复用。上游补齐架构后，先对照固定输入的输出、数值和性能，再删除本地实现。

只维护当前实验需要的模型。淘汰时一起移除注册项、专用代码、示例与文档，不保留兼容别名。保留通用数值回归测试。工具调用只作为实验。模型缓存、私人配置和仓库代码分开管理。

### 不做什么（Anti-goals）

以下方向明确排除在项目边界之外：

- **不做 web 服务 / API 服务器** — 没有 HTTP 接口，没有数据库，没有用户管理
- **不做生产部署** — 不需要高并发、负载均衡、监控告警、容器化
- **不做模型训练 / 微调 / LoRA** — 只做推理
- **不做平台级抽象** — 不需要插件系统、动态加载、热更新
- **不做跨模型兼容适配层** — 能跑哪个模型就写哪个模型的代码，不追求统一接口覆盖所有架构

## 实现与验证

- Rust 2024，Candle 0.11，默认 CUDA。tokenizers 负责流式解码，hf-hub 管理缓存。
- 入口为 ChatPipeline。当前支持 Qwen3.5 文本架构的单文件 GGUF 和 Safetensors。模型列表以 models.toml 为准，详情见 README.md。
- 修改后运行 cargo test --lib --tests 和 cargo test --no-default-features --lib。用真实模型核对 chat、check_turns 或 compare_prefix_logits。记录版本、量化格式、设备、参数与未测项。

## 编码规范

- 命名：Rust 标准命名风格（snake_case 变量/函数，PascalCase 类型/ trait）
- 错误处理：使用 `anyhow::Result` / `anyhow::Error`，避免 `unwrap()`/`expect()`
- 注释：不写 WHAT（代码本身表达意图），仅在 WHY 不明确时加注释（隐藏约束、微妙不变量、workaround）
- 导入顺序：标准库 → 第三方 crate → 内部模块（空行分隔）
- 新增功能不要引入不必要的抽象、重构或超前设计

## 测试策略

- **单元测试**（无 `#[ignore]`）：无需 GPU/网络，`cargo test` 可运行。覆盖 registry 解析、工具调用解析、文件读取、HTML 提取、chat 模板渲染
- **集成测试**（`#[ignore]`）：需实际模型下载、GPU 或网络。手动运行 `cargo test -- --ignored`

## 模型配置

使用 qwen3_5.<变体>，仅一个条目设为默认。tokenizer_repo 缺省时使用 model_repo。

## 操作禁区

- 不要修改 `models.toml` 中非当前任务相关的模型配置
- 不要提交 `.env`、模型权重文件、大型二进制文件到 git
- 不要运行 git push --force，除非用户明确要求
- 不要修改 `[lints.rust]` 配置（全局抑制 unused 警告是故意的）
- 不要删除 `Cargo.lock` 的 `.gitignore` 条目（不锁定依赖版本）

## 注意事项

- 所有模型加载测试都是 `#[ignore]`（需下载 GB 级文件 + CUDA）
- `Cargo.lock` 不提交（在 `.gitignore` 中）
- 关键环境变量：`HF_ENDPOINT`（镜像）、`HF_TOKEN`（认证）、`HTTPS_PROXY`（代理）
- 集成测试中使用 `ProxyGuard` / `HfEndpointGuard`（RAII 模式）管理环境变量
- flash-attn feature 需要代理才能编译（需 clone NVIDIA cutlass）
