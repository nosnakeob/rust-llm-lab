//! hf-hub 1.0 访问层
//!
//! hf-hub 1.0 删掉了旧的 `Api` / `ApiRepo`，改成 `HFClient` + `HFRepository<T>`：
//! - 构造不需要 async，`HFClient::new()` 从环境变量读 HF_TOKEN / HF_ENDPOINT；
//! - 客户端内部持有一个 reqwest::Client（连接池），clone 很便宜 —— 全进程复用一个即可，
//!   不用每处 `ApiBuilder::from_env().build()` 各建一份；
//! - 文件名用 `download(...)`，返回值就是缓存目录里的 PathBuf（老 `get` 的替代）。

use std::sync::OnceLock;

use anyhow::{Context, Result};
use hf_hub::repository::{HFRepository, RepoTypeModel};
use hf_hub::{HFClient, split_id};

static CLIENT: OnceLock<HFClient> = OnceLock::new();

/// 全局共享的 HF 客户端
///
/// 第一次调用时构建。注意：HF_ENDPOINT / HF_TOKEN 在首次构建时读取并固定，
/// 之后修改环境变量不会影响已构建的客户端。
pub fn client() -> Result<HFClient> {
    if let Some(client) = CLIENT.get() {
        return Ok(client.clone());
    }
    let client = build_client()?;
    // 并发首调时可能被别的线程抢先写入，取其值即可（两者配置一致）
    Ok(CLIENT.get_or_init(|| client.clone()).clone())
}

fn build_client() -> Result<HFClient> {
    let mut builder = HFClient::builder();
    // hf-hub 1.0 falls back to /tmp when Windows has USERPROFILE but no HOME.
    if cfg!(windows)
        && [
            "HF_HUB_CACHE",
            "HUGGINGFACE_HUB_CACHE",
            "HF_HOME",
            "XDG_CACHE_HOME",
            "HOME",
        ]
        .iter()
        .all(|key| std::env::var_os(key).is_none())
        && let Some(home) = std::env::var_os("USERPROFILE")
    {
        builder = builder.cache_dir(std::path::PathBuf::from(home).join(".cache/huggingface/hub"));
    }
    // 镜像站（hf-mirror）不认 HF_TOKEN：带上 token 会直接 401，
    // 所以指向非官方 endpoint 时只保留匿名客户端，让缓存里的匿名文件继续可用。
    if let Ok(endpoint) = std::env::var("HF_ENDPOINT") {
        if !endpoint.is_empty() && !endpoint.contains("huggingface.co") {
            return builder
                .endpoint(endpoint)
                .token("")
                .build()
                .context("构建镜像站 HFClient 失败");
        }
    }
    builder.build().context("构建 HFClient 失败")
}

/// 取模型仓库句柄，`repo_id` 形如 `"Qwen/Qwen3.5-2B"`
pub fn model_repo(repo_id: &str) -> Result<HFRepository<RepoTypeModel>> {
    let (owner, name) = split_id(repo_id);
    Ok(client()?.model(owner, name))
}

/// 下载单个文件，返回本地缓存路径
///
/// hf-hub 1.0 的下载接口是 bon builder 风格，必须 `.send()` 才会真正发请求。
pub async fn fetch(
    repo: &HFRepository<RepoTypeModel>,
    filename: &str,
) -> Result<std::path::PathBuf> {
    // 先只查本地缓存：命中就直接返回，完全不走网络。
    // hf-hub 的 download_file 默认会先发 HEAD 校验，命中缓存也要一次往返；
    // 手工放过缓存的文件（例如用 curl 下载后按 snapshots/<sha>/ 布局放置）更是会被
    // 当成未缓存重下 9 GB。local_files_only 走 resolve_from_cache_only，raw refs/main
    // + snapshot 存在即命中。
    if let Ok(path) = repo
        .download_file()
        .filename(filename)
        .local_files_only(true)
        .send()
        .await
    {
        eprintln!("[hf] hit {filename}");
        return Ok(path);
    }
    eprintln!("[hf] miss {filename} -> network");
    let t0 = std::time::Instant::now();
    let r = repo.download_file().filename(filename).send().await;
    eprintln!("[hf] done {filename} {:.1}s", t0.elapsed().as_secs_f32());
    Ok(r?)
}

/// 并发下载多个文件，保持入参顺序
pub async fn fetch_many(
    repo: &HFRepository<RepoTypeModel>,
    filenames: &[String],
) -> Result<Vec<std::path::PathBuf>> {
    let futures = filenames
        .iter()
        .map(|f| repo.download_file().filename(f).send());
    Ok(futures_util::future::try_join_all(futures).await?)
}
