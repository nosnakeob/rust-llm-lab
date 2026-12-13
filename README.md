# candle-llm-chat · Rust 本地推理实验室

用 Rust 在消费级显卡上跑通前沿开源小模型。优先复用 Candle、tokenizers 和 hf-hub，在上游缺少对应架构时保留最小的本地实现。常规实验关注 0.5B 到 9B 的文本模型、推理正确性与资源占用。工具调用作为可选实验。

## 当前模型

在仓库根目录运行命令。模型注册表为 models.toml，默认架构名 qwen3_5 指向 4B。以下条目使用单文件 Q4_K_M GGUF。

| GEN_MODEL | 模型 | 用途 |
|---|---|---|
| qwen3_5.0_8b_q4 | Qwen3.5 0.8B | 快速回归 |
| qwen3_5.2b_q4 | Qwen3.5 2B | 多轮实验 |
| qwen3_5.4b_q4 | Qwen3.5 4B | 默认模型 |
| qwen3_5.9b_q4 | Qwen3.5 9B | 同系列大一档的对照 |
| qwen3_5.38_9b_abl25_q4 | MegaPanchamZ Qwen3.8 9B Abliterated-25 | 基于 Qwen3.5 架构的社区蒸馏衍生版 |

首次运行按需下载权重与配置。GGUF 使用内置 tokenizer，聊天模板优先读 tokenizer_config.json，缺失时读取 chat_template.jinja。自定义 Safetensors 条目应使用 Qwen3.5 的 config.json、tokenizer.json 和配套权重。tokenizer_repo 省略时使用 model_repo。

## 运行

Rust 2024，默认启用 CUDA。纯 CPU 加 --no-default-features。Flash Attention 可按需加 --features flash-attn。PowerShell 示例：

```powershell
$env:GEN_MODEL = 'qwen3_5.2b_q4'
cargo run --example chat -- --interactive
cargo run --example chat -- "用一句话介绍长江"
cargo run --example check_turns
```

交互时用 /clear 清除历史，用 /exit 退出。9B 显存紧张时，可在单独的 PowerShell 会话使用以下设置。

```powershell
$env:GEN_MODEL = 'qwen3_5.38_9b_abl25_q4'
$env:Q35_EMBED_DTYPE = 'packed'
$env:Q35_CUDA_GRAPH = '0'
$env:Q35_KV_CAP = '2048'
cargo run --example chat -- --interactive
```

## 验证与性能

```powershell
cargo test --no-default-features --lib
cargo test --lib --tests
$env:GEN_MODEL = 'qwen3_5.0_8b_q4'
cargo test --test qwen3_5_e2e compare_prefix_logits -- --ignored --nocapture
$env:BENCH_MODEL = $env:GEN_MODEL
cargo run --release --example bench_qwen3_5
```

compare_prefix_logits 需要真实权重。CUDA 默认使用 DMMV 参考路径对比整段和分段计算。设置 CHECK_FAST_QUANT=1 后检查快速量化路径，2B 曾出现分段差异，故缓存复用默认关闭。bench_qwen3_5 预热后报告多轮中位数，解码吞吐排除首 token。对比时固定模型、提示、量化、温度、长度、构建类型与设备负载。

### 推理开关

| 环境变量 | 默认 | 作用 |
| --- | --- | --- |
| `Q35_CUDA_GRAPH` | 开 | decode 步走 CUDA Graph 捕获+重放；`=0` 退回 eager（排查图路径与 eager 不一致时用） |
| `Q35_KV_CAP` | 4096 | 固定容量 KV 缓冲的槽数，取 `min(值, 模型上下文长度)`；超出直接报错 |
| `Q35_REUSE` | 关 | 设为 1 后固定 KV 路径核对 token 前缀，必要时恢复 assistant 标记前的 GDN 检查点。 |
| `Q35_BUCKETS` | 关 | 设为 1 后 CUDA Graph 从 512 起按上下文向上扩容，保留一个图。 |
| `Q35_GPU_TOPP` | 关 | 设为 1 后试用分块 GPU 候选，无法证明候选完整时回退全量分布。 |
| `Q35_EMBED_DTYPE` | f32 | f16 降低显存。packed 保留主机量化行，按需解量化，需 Q35_CUDA_GRAPH=0。 |
| `CHAT_TOOL_TOKENS` | 1024 | 每条工具结果保留的 token 上限，超过后追加截断提示。 |
| `Q35_PERF` | 关 | 打印 `[q35-alloc]` 等分配/计时打点 |
| `Q35_BUCKET_CHECK` | 关 | 校验分桶路径与普通路径输出一致 |


## 代码入口

- src/pipe.rs 管理对话、分词、推理和流式解码。
- src/model/qwen3_5 包含 GGUF、Safetensors、GDN 和可选的 CUDA Graph 路径。
- src/agent.rs 和 src/tools 提供可选的工具调用实验。运行前先检查工具访问范围。

### 自定义推理参数

```rust
use candle_llm_chat::{model::config::InferenceConfig, pipe::ChatPipeline};

let config = InferenceConfig {
    temperature: 0.7,
    sample_len: 2000,
    repeat_penalty: 1.1,
    ..Default::default()
};

let mut pipe = ChatPipeline::new("qwen3_5.9b_q4", config).await?;
```

### 自定义工具

```rust
use candle_llm_chat::{agent::Agent, tools::{Tool, ToolDef}};

struct MyTool;

impl Tool for MyTool {
    fn name(&self) -> &str { "my_tool" }
    fn definition(&self) -> ToolDef {
        ToolDef::new("my_tool", "我的自定义工具", serde_json::json!({
            "type": "object",
            "properties": {
                "input": {"type": "string"}
            }
        }))
    }
    fn execute(&self, args: &serde_json::Value) -> anyhow::Result<String> {
        Ok(format!("收到: {}", args))
    }
}

let mut agent = Agent::new().await?;
agent.register_tool(MyTool)?;
```


## 许可证

MIT