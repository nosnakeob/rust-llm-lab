//! 最简对话示例：流式打印模型输出
//!
//! 运行：
//!   cargo run --release --example chat
//!   cargo run --release --example chat -- "介绍一下你自己"
//!
//! 第一次运行会从 HuggingFace 下载模型（国内建议先设 HF_ENDPOINT=https://hf-mirror.com）。

use anyhow::Result;
use candle_llm_chat::pipe::ChatPipeline;
use futures_util::{StreamExt, pin_mut};
use std::io::Write;

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            if std::env::args().nth(1).as_deref() == Some("--interactive") {
                "warn"
            } else {
                "candle_llm_chat=info"
            },
        )
        .init();

    let prompt = std::env::args().skip(1).collect::<Vec<_>>().join(" ");
    let prompt = if prompt.is_empty() {
        "介绍一下你自己".to_string()
    } else {
        prompt
    };

    // 默认模型是 models.toml 里 [qwen3_5] 下 default = true 的那个；
    // 设 GEN_MODEL=<registry 键> 可指定，例如 GEN_MODEL=qwen3_5.38_9b_abl25_q4
    let mut pipe = match std::env::var("GEN_MODEL") {
        Ok(id) if !id.trim().is_empty() => ChatPipeline::with_default_config(&id).await?,
        _ => ChatPipeline::default().await?,
    };

    if prompt == "--interactive" {
        let mut line = String::new();
        loop {
            print!("\nYou> ");
            std::io::stdout().flush()?;
            line.clear();
            if std::io::stdin().read_line(&mut line)? == 0 {
                break;
            }
            match line.trim() {
                "/exit" | "/quit" => break,
                "/clear" => {
                    pipe.clear_history()?;
                    continue;
                }
                "" => continue,
                text => {
                    if let Err(e) = respond(&mut pipe, text).await {
                        eprintln!("{e}");
                    }
                }
            }
        }
        Ok(())
    } else {
        respond(&mut pipe, &prompt).await
    }
}

async fn respond(pipe: &mut ChatPipeline, prompt: &str) -> Result<()> {
    let stream = pipe.chat(prompt);
    pin_mut!(stream);

    let mut out = std::io::stdout();
    while let Some(chunk) = stream.next().await {
        print!("{}", chunk?);
        out.flush()?;
    }
    println!();

    Ok(())
}
