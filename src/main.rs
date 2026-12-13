use anyhow::{Context, Result, ensure};
use std::{env, ffi::OsString};
use strata_lab::{Catalog, engine};

const HELP: &str = "strata-lab list
strata-lab <chat|generate|bench|calibrate|fetch> [--model ID或路径] [RustingStrata 参数...]
示例  strata-lab chat --model qwen3_5.0_8b_q4 --think false
      strata-lab bench --model bonsai.ptq1 --chunk 256 --pp 38,428 --tg 64
环境变量  STRATA_BIN、STRATA_MODEL_DIR、STRATA_MODELS、GEN_MODEL、HF_HUB_OFFLINE";

#[tokio::main]
async fn main() -> Result<()> {
    let mut it = env::args_os().skip(1);
    let op = it.next().unwrap_or_else(|| "--help".into());
    let op = op.to_str().context("无效子命令")?;
    if matches!(op, "-h" | "--help" | "help") {
        println!("{HELP}");
        return Ok(());
    }
    let catalog = Catalog::load()?;
    if op == "list" {
        for (id, m) in catalog.entries() {
            println!(
                "{} {}  {}",
                if m.default { "*" } else { " " },
                id,
                m.model_file
            );
        }
        return Ok(());
    }
    ensure!(
        matches!(op, "chat" | "generate" | "bench" | "calibrate" | "fetch"),
        "{HELP}"
    );
    let mut args: Vec<OsString> = it.collect();
    let id = if args.first().is_some_and(|s| s == "--model") {
        ensure!(args.len() >= 2, "--model 需要 ID 或路径");
        let id = args.remove(1);
        args.remove(0);
        id
    } else {
        env::var_os("GEN_MODEL").unwrap_or_else(|| catalog.default_id().into())
    };
    ensure!(
        !args
            .iter()
            .any(|a| a == "--model" || a.to_string_lossy().starts_with("--model=")),
        "--model ID 必须紧跟子命令且不可重复"
    );
    if op == "fetch" {
        ensure!(args.is_empty(), "{HELP}");
        println!("{}", catalog.resolve(&id).await?.display());
        return Ok(());
    }
    let mut cmd = if args.len() == 1 && (args[0] == "-h" || args[0] == "--help") {
        let mut c = std::process::Command::new(strata_lab::executable());
        c.args([op, "--help"]);
        c
    } else {
        engine(op, &catalog.resolve(&id).await?, &args)?
    };
    let status = cmd
        .status()
        .context("无法启动 RustingStrata，请安装官方 CLI 或设置 STRATA_BIN")?;
    if !status.success() {
        std::process::exit(status.code().unwrap_or(1))
    }
    Ok(())
}
