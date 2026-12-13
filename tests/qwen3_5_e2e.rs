//! Qwen3.5（Gated DeltaNet 混合架构）真实推理验证
//!
//! 运行: cargo test --lib -- --ignored qwen3_5
//! 首次运行会从 HF 下载模型（走 HF_ENDPOINT=hf-mirror 可加速）
#[cfg(test)]
mod tests {
    use anyhow::Result;
    use candle_llm_chat::pipe::ChatPipeline;
    use futures_util::{StreamExt, pin_mut};

    /// 验证 GGUF 量化版 Qwen3.5-0.8B 的完整对话链路：
    /// 模型加载 → chat template 渲染 → GDN 线性注意力前向 → 流式输出 → 多轮上下文
    /// 这是 qwen3_5 实现正确性的最小验证闸门。
    #[tokio::test]
    #[ignore] // 需要下载模型 + GPU
    async fn qwen3_5_0_8b_chat() -> Result<()> {
        tracing_subscriber::fmt()
            .with_max_level(tracing::Level::INFO)
            .init();
        let mut pipe = ChatPipeline::with_default_config("qwen3_5.0_8b_q4").await?;

        let prompts = vec![
            "你好，请用一句话介绍你自己",
            "我刚才让你做什么了？", // 考察多轮记忆
        ];

        let mut full_answer = String::new();
        for prompt in prompts {
            println!("\n=== 用户: {prompt}");
            let stream = pipe.chat(prompt);
            pin_mut!(stream);

            let mut answer = String::new();
            while let Some(token) = stream.next().await {
                let t = token?;
                print!("{t}");
                answer.push_str(&t);
            }
            println!();
            assert!(!answer.trim().is_empty(), "模型输出为空");
            full_answer.push_str(&answer);
        }

        // 基本合理性：回答应为可读文本而非乱码/空转
        let printable_ratio = full_answer.chars().filter(|c| !c.is_control()).count() as f64
            / full_answer.chars().count() as f64;
        assert!(
            printable_ratio > 0.9,
            "输出疑似乱码（不可打印字符占比过高）: {full_answer}"
        );

        Ok(())
    }
}

#[tokio::test]
#[ignore = "requires cached GGUF weights"]
async fn compare_prefix_logits() -> anyhow::Result<()> {
    use candle::{D, Device, Tensor};
    use candle_llm_chat::model::{config::ModelLoader, registry::ModelRegistry};
    // Isolated test process: use the same reference matmul for all prefill
    // shapes. CHECK_FAST_QUANT=1 also measures shape-sensitive CUDA kernels.
    #[cfg(feature = "cuda")]
    if std::env::var_os("CHECK_FAST_QUANT").is_none() {
        candle::quantized::cuda::set_force_dmmv(true);
    }
    let device = Device::cuda_if_available(0)?;
    let reg = ModelRegistry::new()?;
    let key = std::env::var("GEN_MODEL").unwrap_or_else(|_| "qwen3_5.0_8b_q4".to_owned());
    let info = reg.get(&key)?;
    let (mut model, _) = ModelLoader::load(info, &device).await?;
    let x = Tensor::new(&[[42u32, 113, 201, 288, 512, 634, 721, 819]], &device)?;
    let full = model.forward(&x, 0)?.flatten_all()?.copy()?;
    model.reset_kv_cache()?;
    model.forward(&x.narrow(1, 0, 5)?, 0)?;
    model.save_prefix()?;
    model.forward(&x.narrow(1, 0, 2)?, 5)?;
    model.restore_prefix()?;
    let split = model.forward(&x.narrow(1, 5, 3)?, 5)?.flatten_all()?;
    model.reset_kv_cache()?;
    model.forward(&x.narrow(1, 0, 5)?, 0)?;
    let direct = model.forward(&x.narrow(1, 5, 3)?, 5)?.flatten_all()?;
    let restore_diff = (&direct - &split)?.abs()?.max_all()?.to_scalar::<f32>()?;
    println!("restore_diff={restore_diff}");
    assert!(restore_diff < 1e-5);
    let diff = (&full - &split)?.abs()?.max_all()?.to_scalar::<f32>()?;
    let top = |t: &Tensor| -> candle::Result<_> {
        let values = t.to_vec1::<f32>()?;
        let mut ids = (0..values.len()).collect::<Vec<_>>();
        ids.select_nth_unstable_by(10, |&a, &b| values[b].total_cmp(&values[a]));
        ids.truncate(10);
        ids.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
        Ok(ids)
    };
    println!(
        "{key} max_abs={diff} full={:?} split={:?}",
        top(&full)?,
        top(&split)?
    );
    assert_eq!(
        full.argmax(D::Minus1)?.to_scalar::<u32>()?,
        split.argmax(D::Minus1)?.to_scalar::<u32>()?
    );
    assert!(diff.is_finite() && diff < 0.05);
    Ok(())
}
