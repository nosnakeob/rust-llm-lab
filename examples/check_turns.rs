use anyhow::{Result, ensure};
use candle_llm_chat::{model::config::InferenceConfig, pipe::ChatPipeline};
use futures_util::{StreamExt, pin_mut};

#[tokio::main]
async fn main() -> Result<()> {
    let id = std::env::var("GEN_MODEL").unwrap_or_else(|_| "qwen3_5.0_8b_q4".into());
    let config = InferenceConfig {
        temperature: 0.,
        sample_len: 32,
        ..Default::default()
    };
    println!("device={:?}", config.device);
    let mut pipe = ChatPipeline::new(&id, config).await?;
    let mut baseline = String::new();
    let a = std::env::var("TURN_ONE").unwrap_or_else(|_| "请只用数字回答，17加25等于多少？".into());
    let b = std::env::var("TURN_TWO").unwrap_or_else(|_| "再加8呢？只回答数字。".into());
    let first = a.as_str();
    for (i, prompt) in [first, b.as_str(), first].iter().enumerate() {
        if i == 2 {
            pipe.clear_history()?;
            {
                let s = pipe.chat("这条消息将中断");
                pin_mut!(s);
                s.next().await.transpose()?;
            }
        }
        let mut answer = String::new();
        {
            let s = pipe.chat(prompt);
            pin_mut!(s);
            while let Some(chunk) = s.next().await {
                answer.push_str(&chunk?);
            }
        }
        let stats = pipe.last_decode_stats().unwrap();
        println!(
            "turn={i} answer={answer:?} stats={stats:?} tps={:.2}",
            stats.tok_per_sec()
        );
        ensure!(!answer.trim().is_empty());
        if i == 0 {
            baseline = answer.clone();
        }
        if i == 2 {
            ensure!(
                answer == baseline && stats.reused_tokens == 0,
                "cancel/reset mismatch"
            );
        }
    }
    Ok(())
}
