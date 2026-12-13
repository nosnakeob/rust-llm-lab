use crate::model::ModelInference;
use crate::model::hub::HubInfo;
use crate::utils::hf::{fetch, model_repo};
use crate::utils::load::{download_safetensors, load_tokenizer};
use anyhow::Result;
use candle::quantized::gguf_file::Content;
use candle::quantized::tokenizer::TokenizerFromGguf;
use candle::{DType, Device};
use candle_nn::VarBuilder;

use std::fs::File;
use tokenizers::Tokenizer;

/// 推理参数配置
#[derive(Debug, Clone)]
pub struct InferenceConfig {
    /// The length of the sample to generate (in tokens).
    pub sample_len: usize,

    /// The temperature used to generate samples, use 0 for greedy sampling.
    pub temperature: f64,

    /// Nucleus sampling probability cutoff.
    pub top_p: Option<f64>,

    /// The seed to use when generating random samples.
    pub seed: u64,

    /// Penalty to be applied for repeating tokens, 1. means no penalty.
    pub repeat_penalty: f32,

    /// The context size to consider for the repeat penalty.
    pub repeat_last_n: usize,

    /// The device to use for inference.
    pub device: Device,
}

impl Default for InferenceConfig {
    fn default() -> Self {
        Self {
            sample_len: 1000,
            // temp 0.7 + top_p 0.8：Qwen3.5 词表 248k，无 top_p 截断时长尾噪声
            // 会采进重复吸引子（实测 0.8B 无截断时输出死循环，贪心/top_p 均正常）
            temperature: 0.7,
            top_p: Some(0.8),
            seed: 299792458,
            repeat_penalty: 1.1,
            repeat_last_n: 64,
            device: candle::Device::cuda_if_available(0).unwrap(),
        }
    }
}

fn check_gguf_arch(arch: &str) -> Result<()> {
    if arch != "qwen35" {
        bail!("unsupported GGUF architecture: {arch}")
    }
    Ok(())
}

/// 模型加载器 - 专门负责模型相关操作
pub struct ModelLoader;

impl ModelLoader {
    /// 一次性加载所有需要的组件
    pub async fn load(
        hub_info: &HubInfo,
        device: &Device,
    ) -> Result<(Box<dyn ModelInference>, Tokenizer)> {
        if hub_info.model_file.ends_with(".gguf") {
            Self::load_gguf(hub_info, device).await
        } else {
            Self::load_safetensors(hub_info, device).await
        }
    }

    /// 加载 GGUF 量化模型
    async fn load_gguf(
        hub_info: &HubInfo,
        device: &Device,
    ) -> Result<(Box<dyn ModelInference>, Tokenizer)> {
        let model_pth = fetch(&model_repo(&hub_info.model_repo)?, &hub_info.model_file).await?;

        let mut file = File::open(model_pth)?;
        let ct = Content::read(&mut file)?;

        // 从 GGUF metadata 读取架构名，比 repo 名匹配更准确
        let arch = ct
            .metadata
            .get("general.architecture")
            .and_then(|v| v.to_string().ok())
            .cloned()
            .unwrap_or_default();

        check_gguf_arch(&arch)?;
        let tokenizer = Tokenizer::from_gguf(&ct)?;
        let model = crate::model::qwen3_5::QuantizedModelWeights::from_gguf(ct, &mut file, device)?;
        Ok((Box::new(model), tokenizer))
    }

    /// 加载 Safetensors 完整模型 暂时支持qwen
    async fn load_safetensors(
        hub_info: &HubInfo,
        device: &Device,
    ) -> Result<(Box<dyn ModelInference>, Tokenizer)> {
        let repo = model_repo(&hub_info.model_repo)?;

        // 加载配置文件
        let config_path = fetch(&repo, "config.json").await?;
        let config_content = std::fs::read(&config_path)?;

        let v: serde_json::Value = serde_json::from_slice(&config_content)?;
        if v["model_type"] != "qwen3_5" {
            bail!("expected qwen3_5 config")
        }
        let config: crate::model::qwen3_5::Config = serde_json::from_value(v)?;
        // 加载模型权重文件（单文件优先，缺失时回退分片）
        let model_files = download_safetensors(&repo, &hub_info.model_file).await?;

        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&model_files, DType::BF16, device)? };

        let model = Box::new(crate::model::qwen3_5::ModelForCausalLM::new(&config, vb)?);

        let tokenizer = load_tokenizer(&hub_info.tokenizer_repo).await?;

        Ok((model, tokenizer))
    }
}

#[test]
fn only_qwen35_gguf() {
    assert!(check_gguf_arch("qwen35").is_ok());
    for arch in ["qwen3", "qwen2", "llama", ""] {
        assert!(check_gguf_arch(arch).is_err());
    }
}
