use serde::Deserialize;

/// models.toml单个仓库配置（原始配置）
#[serde_inline_default]
#[derive(Debug, Clone, Deserialize)]
pub struct HubInfoRaw {
    pub model_repo: String,
    #[serde_inline_default("model.safetensors".to_string())]
    pub model_file: String,
    pub tokenizer_repo: Option<String>,
    #[serde(default)]
    pub default: bool,
}

/// 处理后的模型配置（tokenizer_repo 已确定）
#[derive(Debug, Clone)]
pub struct HubInfo {
    pub model_repo: String,
    pub model_file: String,
    pub tokenizer_repo: String,
    pub default: bool,
}

impl From<HubInfoRaw> for HubInfo {
    fn from(raw: HubInfoRaw) -> Self {
        Self {
            model_repo: raw.model_repo.clone(),
            model_file: raw.model_file,
            tokenizer_repo: raw.tokenizer_repo.unwrap_or(raw.model_repo),
            default: raw.default,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;

    #[test]
    fn test_hub_info_conversion() -> Result<()> {
        // tokenizer_repo 为 None 时应自动填充为 model_repo
        let raw = HubInfoRaw {
            model_repo: "Qwen/Qwen3.5-2B".to_string(),
            model_file: "model.safetensors".to_string(),
            tokenizer_repo: None,
            default: true,
        };

        let hub_info = HubInfo::from(raw);

        assert_eq!(hub_info.model_repo, "Qwen/Qwen3.5-2B");
        assert_eq!(hub_info.model_file, "model.safetensors");
        assert_eq!(hub_info.tokenizer_repo, "Qwen/Qwen3.5-2B");
        assert!(hub_info.default);

        Ok(())
    }
}
