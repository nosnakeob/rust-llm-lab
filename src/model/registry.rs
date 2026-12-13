use crate::model::hub::{HubInfo, HubInfoRaw};
use anyhow::Result;
use serde::Deserialize;
use std::collections::HashMap;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Catalog {
    qwen3_5: HashMap<String, HubInfoRaw>,
}

#[derive(Debug)]
pub struct ModelRegistry {
    models: HashMap<String, HubInfo>,
    default: String,
}

impl ModelRegistry {
    pub fn new() -> Result<Self> {
        let raw: Catalog = config::Config::builder()
            .add_source(config::File::with_name("models.toml"))
            .build()?
            .try_deserialize()?;
        Self::from_catalog(raw)
    }

    fn from_catalog(raw: Catalog) -> Result<Self> {
        let mut defaults = raw.qwen3_5.iter().filter(|(_, m)| m.default);
        let Some((name, _)) = defaults.next() else {
            bail!("missing default model")
        };
        if defaults.next().is_some() {
            bail!("multiple default models")
        }
        let default = name.clone();
        let models = raw
            .qwen3_5
            .into_iter()
            .map(|(k, v)| (k, v.into()))
            .collect();
        Ok(Self { models, default })
    }

    pub fn get(&self, id: &str) -> Result<&HubInfo> {
        let name = if id == "qwen3_5" {
            &self.default
        } else {
            id.strip_prefix("qwen3_5.")
                .ok_or_else(|| anyhow!("unknown model: {id}"))?
        };
        self.models
            .get(name)
            .ok_or_else(|| anyhow!("unknown model: {id}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn current_models_only() -> Result<()> {
        let r = ModelRegistry::new()?;
        assert_eq!(r.get("qwen3_5")?.model_file, "Qwen3.5-4B-Q4_K_M.gguf");
        for variant in ["0_8b_q4", "2b_q4", "4b_q4", "9b_q4", "38_9b_abl25_q4"] {
            let m = r.get(&format!("qwen3_5.{variant}"))?;
            assert!(m.model_file.ends_with(".gguf"));
            assert_ne!(m.tokenizer_repo, m.model_repo);
        }
        for id in [
            "qwen3",
            "qwen3_moe.32b_q4",
            "qwen3_vl.2b_base",
            "qwen3_5.38_27b_q2k",
            "qwen3_5.missing",
        ] {
            assert!(r.get(id).is_err());
        }
        Ok(())
    }
    #[test]
    fn reject_ambiguous_defaults() {
        for flag in [false, true] {
            let v = serde_json::json!({"qwen3_5":{"a":{"model_repo":"a","default":flag},"b":{"model_repo":"b","default":flag}}});
            assert!(ModelRegistry::from_catalog(serde_json::from_value(v).unwrap()).is_err());
        }
    }
}
