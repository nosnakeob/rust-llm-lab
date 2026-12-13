//! The optional tool loop uses one isolated generation per turn.
//! For persistent KV and interactive streaming, use the native chat command.
use crate::{
    Catalog, engine,
    utils::chat::{ChatContext, Message, Role},
};
use anyhow::{Context, Result, ensure};
use std::{ffi::OsStr, path::PathBuf, process::Stdio};
use tokio::io::AsyncWriteExt;

pub struct ChatPipeline {
    model: PathBuf,
    ctx: ChatContext,
}

impl ChatPipeline {
    pub async fn with_default_config(id: &str) -> Result<Self> {
        let catalog = Catalog::load()?;
        let m = catalog.get(id)?;
        let repo = m
            .tokenizer_repo
            .as_deref()
            .context("工具实验需要配置 tokenizer_repo")?;
        let model = catalog.resolve(OsStr::new(id)).await?;
        Ok(Self {
            model,
            ctx: ChatContext::from_repo(repo).await?,
        })
    }
    pub fn clear_history(&mut self) {
        self.ctx.clear_history()
    }
    pub fn inject_system_prompt(&mut self, prompt: &str) {
        if let Some(first) = self.ctx.messages.first_mut()
            && matches!(first.role, Role::System)
        {
            first.content = prompt.into();
        } else {
            self.ctx
                .messages
                .insert(0, Message::new(Role::System, prompt));
        }
    }
    pub fn push_user_message(&mut self, prompt: &str) {
        self.ctx.push_message(Role::User, prompt);
    }
    pub fn push_tool_result(&mut self, result: &str) {
        let mut chars = result.chars();
        let mut text: String = chars.by_ref().take(4096).collect();
        if chars.next().is_some() {
            text.push_str("…[工具结果已截断]")
        }
        self.ctx.push_tool(&text)
    }
    pub async fn chat_full(&mut self) -> Result<String> {
        let prompt = self.ctx.render()?;
        let cmd = engine(
            "generate",
            &self.model,
            &["--prompt".into(), "-".into(), "-n".into(), "1024".into()],
        )?;
        let mut child = tokio::process::Command::from(cmd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .context("启动 RustingStrata 失败")?;
        let mut input = child.stdin.take().context("缺少标准输入")?;
        input.write_all(prompt.as_bytes()).await?;
        drop(input);
        let output = child.wait_with_output().await?;
        ensure!(
            output.status.success(),
            "RustingStrata failed: {}",
            output.status
        );
        let answer = String::from_utf8(output.stdout)?.trim_end().to_owned();
        ensure!(!answer.is_empty(), "模型没有生成文本");
        self.ctx.push_assistant(&answer);
        Ok(answer)
    }
    pub fn chat<'a>(
        &'a mut self,
        prompt: &'a str,
    ) -> impl futures_core::Stream<Item = Result<String>> + 'a {
        async_stream::try_stream! {
            let n=self.ctx.messages.len();
            self.push_user_message(prompt);
            let result=self.chat_full().await;
            if result.is_err(){self.ctx.messages.truncate(n)}
            yield result?;
        }
    }
}
