//! RustingStrata model selection and process launch for local GGUF experiments.
#[macro_use]
extern crate anyhow;
pub mod agent;
pub mod pipe;
pub mod tools;
pub mod utils;

use anyhow::{Context, Result};
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    env,
    ffi::{OsStr, OsString},
    path::{Path, PathBuf},
    process::Command,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    pub model_repo: String,
    pub model_file: String,
    tokenizer_repo: Option<String>,
    #[serde(default)]
    pub default: bool,
}
pub struct Catalog(BTreeMap<String, Model>);
impl Catalog {
    pub fn load() -> Result<Self> {
        let source = match env::var_os("STRATA_MODELS") {
            Some(path) => std::fs::read_to_string(path).context("无法读取 STRATA_MODELS")?,
            None => include_str!("../models.toml").to_owned(),
        };
        Self::parse(&source)
    }
    fn parse(source: &str) -> Result<Self> {
        let groups: BTreeMap<String, BTreeMap<String, Model>> = toml::from_str(source)?;
        let mut entries = BTreeMap::new();
        for (group, list) in groups {
            for (key, m) in list {
                ensure!(
                    !group.contains('.')
                        && !key.contains('.')
                        && !key.is_empty()
                        && !group.is_empty(),
                    "invalid model key"
                );
                ensure!(
                    m.model_file.ends_with(".gguf")
                        && !m.model_file.contains(['/', '\\', ':'])
                        && !m.model_repo.is_empty(),
                    "invalid GGUF entry {group}.{key}"
                );
                entries.insert(format!("{group}.{key}"), m);
            }
        }
        ensure!(
            entries.values().filter(|m| m.default).count() == 1,
            "models.toml 必须指定一个默认模型"
        );
        Ok(Self(entries))
    }
    pub fn entries(&self) -> impl Iterator<Item = (&String, &Model)> {
        self.0.iter()
    }
    pub fn default_id(&self) -> &str {
        self.entries()
            .find(|(_, m)| m.default)
            .expect("validated default")
            .0
    }
    pub fn get(&self, id: &str) -> Result<&Model> {
        self.0
            .get(id)
            .with_context(|| format!("未注册模型 {id}，运行 strata-lab list 查看"))
    }
    pub async fn resolve(&self, id: &OsStr) -> Result<PathBuf> {
        let path = Path::new(id);
        if path
            .extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("gguf"))
        {
            ensure!(path.is_file(), "找不到 GGUF 文件 {}", path.display());
            return Ok(path.to_owned());
        }
        let m = self.get(id.to_str().context("模型 ID 无效")?)?;
        if let Some(root) = env::var_os("STRATA_MODEL_DIR") {
            let local = PathBuf::from(root).join(&m.model_file);
            if local.is_file() {
                return Ok(local);
            }
        }
        let repo = utils::hf::model_repo(&m.model_repo)?;
        utils::hf::fetch(&repo, &m.model_file).await
    }
}

pub fn executable() -> OsString {
    env::var_os("STRATA_BIN").unwrap_or_else(|| "rustingstrata".into())
}

/// Build an argv vector without shell interpolation. Chat is a single resident process.
pub fn engine(op: &str, model: &Path, args: &[OsString]) -> Result<Command> {
    ensure!(
        matches!(op, "chat" | "generate" | "bench" | "calibrate"),
        "未知操作 {op}"
    );
    ensure!(
        !args
            .iter()
            .any(|a| a == "--model" || a.to_string_lossy().starts_with("--model=")),
        "--model 只能指定一次，且须紧跟子命令"
    );
    let bin = executable();
    let mut cmd = Command::new(bin);
    cmd.arg(op).arg("--model").arg(model);
    if op != "calibrate" {
        cmd.arg("--gpu");
    }
    if !args
        .iter()
        .any(|s| s == "--backend" || s.to_string_lossy().starts_with("--backend="))
    {
        cmd.args(["--backend", "cuda"]);
    }
    cmd.args(args);
    Ok(cmd)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn catalog() {
        let data = include_str!("../models.toml");
        let c = Catalog::parse(data).unwrap();
        assert_eq!(c.default_id(), "qwen3_5.4b_q4");
        assert!(c.get("bonsai.ptq1").is_ok());
        assert!(Catalog::parse(&data.replace("default = true", "default = false")).is_err());
        assert!(Catalog::parse(&format!("{data}\ndefault = true")).is_err());
        assert!(Catalog::parse(&data.replace("Qwen3.5-4B-Q4_K_M.gguf", "../evil.gguf")).is_err());
    }
    #[test]
    fn calibration_has_its_own_options() {
        let cmd = engine("calibrate", Path::new("m.gguf"), &[]).unwrap();
        assert!(!cmd.get_args().any(|a| a == "--gpu"));
        assert!(engine("chat", Path::new("m.gguf"), &["--model=x".into()]).is_err());
    }
}
