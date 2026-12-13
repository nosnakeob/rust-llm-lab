use anyhow::Result;
use candle::Tensor;
pub mod config;
pub mod hub;
pub mod qwen3_5;
pub mod registry;

pub trait ModelInference {
    fn forward(&mut self, x: &Tensor, index_pos: usize) -> Result<Tensor>;

    fn reset_kv_cache(&mut self) -> Result<()>;
    fn save_prefix(&mut self) -> Result<()> {
        Ok(())
    }
    fn restore_prefix(&mut self) -> Result<()> {
        Ok(())
    }
    fn prefix_reuse(&self) -> bool {
        false
    }
    fn context_limit(&self) -> Option<usize> {
        None
    }

    /// 是否支持 CUDA Graph 单 token 前向（默认否）。
    ///
    /// 目前只有 Qwen3.5（自实现的混合线性注意力）支持：它的 KV 缓冲容量固定、
    /// 解码步的全部形状与取值都不含 host 常量，可以整步捕获成一张图。
    fn supports_graph(&self) -> bool {
        false
    }

    /// CUDA Graph 单 token 前向（只处理 seq_len == 1 的解码步）。
    fn forward_token(&mut self, _token: u32, _index_pos: usize) -> Result<Tensor> {
        anyhow::bail!("该模型不支持 CUDA Graph 单 token 前向")
    }
}
