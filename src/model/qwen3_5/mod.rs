pub mod chunked_scan;
pub mod dense;
#[cfg(feature = "cuda")]
pub mod graph;
pub mod kv_buffer;
pub mod quantized;

pub use dense::{Config, Config as Qwen3_5Config, ModelForCausalLM};
pub use quantized::ModelWeights as QuantizedModelWeights;

use crate::model::ModelInference;

use candle::Tensor;

impl ModelInference for ModelForCausalLM {
    fn forward(&mut self, x: &Tensor, index_pos: usize) -> anyhow::Result<Tensor> {
        self.forward(x, index_pos).map_err(anyhow::Error::msg)
    }

    fn reset_kv_cache(&mut self) -> anyhow::Result<()> {
        self.clear_kv_cache();
        Ok(())
    }
}

impl ModelInference for QuantizedModelWeights {
    fn save_prefix(&mut self) -> anyhow::Result<()> {
        self.checkpoint()?;
        Ok(())
    }
    fn restore_prefix(&mut self) -> anyhow::Result<()> {
        self.rewind()?;
        Ok(())
    }
    fn prefix_reuse(&self) -> bool {
        !self::quantized::use_concat_kv()
    }
    fn context_limit(&self) -> Option<usize> {
        Some(self.input_limit())
    }
    fn forward(&mut self, x: &Tensor, index_pos: usize) -> anyhow::Result<Tensor> {
        self.forward(x, index_pos).map_err(anyhow::Error::msg)
    }

    fn reset_kv_cache(&mut self) -> anyhow::Result<()> {
        self.clear_kv_cache();
        Ok(())
    }

    fn supports_graph(&self) -> bool {
        // 图捕获只对 CUDA 有意义；CPU 上退回 eager
        self::quantized::graph_enabled()
            && self.device().is_cuda()
            && !self::quantized::use_concat_kv()
    }

    #[cfg(feature = "cuda")]
    fn forward_token(&mut self, token: u32, index_pos: usize) -> anyhow::Result<Tensor> {
        self.forward_graph(token, index_pos)
            .map_err(|e| anyhow::anyhow!("forward_graph: {e}"))
    }
}

/// 把 dim 上的 n 个头平铺成 repeats*n 个：第 h 个输出头取第 h % n 个输入头。
fn tile_heads(t: &Tensor, repeats: usize, dim: usize) -> candle::Result<Tensor> {
    if repeats == 1 {
        return Ok(t.clone());
    }
    let mut dims = t.dims().to_vec();
    dims[dim] *= repeats;
    let final_dims = dims.clone();
    let t = t.unsqueeze(dim)?;
    let mut expand_dims = t.dims().to_vec();
    expand_dims[dim] = repeats;
    let expanded = t.expand(expand_dims.as_slice())?;
    expanded.reshape(final_dims.as_slice())
}
