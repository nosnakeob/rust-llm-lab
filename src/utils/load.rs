use crate::utils::hf::{fetch, fetch_many, model_repo};
use anyhow::{Error, Result};
use hf_hub::repository::{HFRepository, RepoTypeModel};
use std::{fs::File, path::PathBuf};
use tokenizers::Tokenizer;

/// 加载 tokenizer.json（走 hf-hub 1.0 的缓存与鉴权，不再使用 tokenizers 的 http feature）
pub async fn load_tokenizer(repo: &str) -> Result<Tokenizer> {
    let path = fetch(&model_repo(repo)?, "tokenizer.json").await?;
    Tokenizer::from_file(path).map_err(|e| Error::msg(e.to_string()))
}

/// 下载 safetensors 权重文件；单文件缺失时回退到分片 index.json
pub async fn download_safetensors(
    repo: &HFRepository<RepoTypeModel>,
    filename: &str,
) -> Result<Vec<PathBuf>> {
    match fetch(repo, filename).await {
        Ok(single) => Ok(vec![single]),
        Err(_) => repo.get_safetensors().await,
    }
}

/// HFRepository 的扩展 trait，提供 safetensors 分片加载
pub trait ApiRepoExt {
    /// 从 HuggingFace Hub 加载 safetensors 模型文件
    ///
    /// 根据 model.safetensors.index.json 文件加载所有分片的 safetensors 文件
    fn get_safetensors(&self) -> impl std::future::Future<Output = Result<Vec<PathBuf>>> + Send;
}

impl ApiRepoExt for HFRepository<RepoTypeModel> {
    async fn get_safetensors(&self) -> Result<Vec<PathBuf>> {
        let json_file = "model.safetensors.index.json";
        let json_path = fetch(self, json_file).await?;
        let json_file_handle = File::open(json_path)?;
        let json: serde_json::Value = serde_json::from_reader(&json_file_handle)?;

        // 提取 weight_map
        let weight_map = match json.get("weight_map") {
            None => anyhow::bail!("no weight map in {json_file}"),
            Some(serde_json::Value::Object(map)) => map,
            Some(_) => anyhow::bail!("weight map in {json_file} is not a map"),
        };

        // 收集所有唯一的 safetensors 文件名
        let mut safetensors_files: Vec<String> = weight_map
            .values()
            .filter_map(|v| v.as_str().map(|s| s.to_string()))
            .collect::<std::collections::HashSet<_>>()
            .into_iter()
            .collect();
        safetensors_files.sort();

        // 并发下载所有文件
        fetch_many(self, &safetensors_files).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 验证 chat template JSON 解析逻辑（不需要网络）
    #[test]
    fn test_chat_template_parsing() -> Result<()> {
        let mock_config = r#"
        {
            "chat_template": "{{ bos_token }}{% for message in messages %}{% if message['role'] == 'user' %}{{ '<|im_start|>user\\n' + message['content'] + '<|im_end|>\\n<|im_start|>assistant\\n' }}{% elif message['role'] == 'assistant' %}{{ message['content'] + '<|im_end|>\\n' }}{% endif %}{% endfor %}",
            "eos_token_id": 151643
        }
        "#;

        let json: serde_json::Value = serde_json::from_str(mock_config)?;
        let chat_template = json["chat_template"].as_str().unwrap();

        assert!(chat_template.contains("im_start"));
        assert!(chat_template.contains("user"));
        assert!(chat_template.contains("assistant"));

        Ok(())
    }

    /// 验证 GGUF 模型下载（需要网络和磁盘空间）
    #[tokio::test]
    #[ignore]
    async fn test_load_gguf() -> Result<()> {
        let registry = crate::model::registry::ModelRegistry::new()?;
        let hub_info = registry.get("qwen3_5.4b_q4")?;
        let model_path = fetch(&model_repo(&hub_info.model_repo)?, &hub_info.model_file).await?;
        assert!(model_path.exists());
        Ok(())
    }

    /// 验证 safetensors 分片文件加载（需要网络和磁盘空间）
    #[tokio::test]
    #[ignore]
    async fn test_hub_load_safetensors() -> Result<()> {
        let repo = model_repo("Qwen/Qwen3.5-9B")?;
        let paths = repo.get_safetensors().await?;
        assert!(!paths.is_empty());
        Ok(())
    }
}
