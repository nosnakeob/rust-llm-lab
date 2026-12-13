//! Run this test binary again as a fake CLI. No GPU or downloads required.
use std::{
    env, fs,
    io::{Read, Write},
    process::{Command, Stdio},
};

fn main() {
    if let Some(mode) = env::var_os("LAB_TEST_ENGINE") {
        let a: Vec<_> = env::args_os().skip(1).collect();
        assert_eq!(a[0], mode);
        assert_eq!(a[1], "--model");
        assert_eq!(a[2], env::var_os("EXPECTED_MODEL").unwrap());
        assert_eq!(a[3], "--gpu");
        assert_eq!(a[4], "--backend");
        if mode == "chat" {
            assert_eq!(a[5], "cuda");
            let mut text = String::new();
            std::io::stdin().read_to_string(&mut text).unwrap();
            assert_eq!(text, "你好\n第二轮\n");
            print!("两轮");
        } else if mode == "bench" {
            assert_eq!(a[5], "vulkan");
            assert_eq!(&a[6..], ["--pp", "38,428", "--tg", "64"]);
        } else {
            assert_eq!(a[7], "hello & echo test");
            std::process::exit(23);
        }
        return;
    }
    let dir = env::temp_dir().join(format!("strata test {}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let path = dir.join("Ternary-Bonsai-2-2B-PTQ1_0.gguf");
    fs::write(&path, b"GGUF").unwrap();
    let run = |op: &str| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_strata-lab"));
        c.env_remove("STRATA_MODELS")
            .env_remove("GEN_MODEL")
            .env("HF_HUB_OFFLINE", "1")
            .env("STRATA_MODEL_DIR", &dir)
            .env("STRATA_BIN", env::current_exe().unwrap())
            .env("LAB_TEST_ENGINE", op)
            .env("EXPECTED_MODEL", &path)
            .arg(op);
        c
    };
    let mut child = run("chat")
        .arg("--model")
        .arg(&path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all("你好\n第二轮\n".as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    assert_eq!(out.stdout, "两轮".as_bytes());
    assert!(
        run("bench")
            .args([
                "--model",
                "bonsai.ptq1",
                "--backend",
                "vulkan",
                "--pp",
                "38,428",
                "--tg",
                "64"
            ])
            .status()
            .unwrap()
            .success()
    );
    assert_eq!(
        run("generate")
            .env("GEN_MODEL", "bonsai.ptq1")
            .args(["--prompt", "hello & echo test"])
            .status()
            .unwrap()
            .code(),
        Some(23)
    );
    for bad in ["invalid.id", "missing.gguf"] {
        let o = run("chat").args(["--model", bad]).output().unwrap();
        assert!(!o.status.success());
        assert!(String::from_utf8_lossy(&o.stderr).contains(bad));
    }
    let misplaced = run("chat")
        .args(["--ctx", "512", "--model", "other"])
        .output()
        .unwrap();
    assert!(!misplaced.status.success());
    assert!(String::from_utf8_lossy(&misplaced.stderr).contains("--model"));
    fs::remove_file(path).unwrap();
    fs::remove_dir(dir).unwrap();
    println!("CLI checks passed");
}
