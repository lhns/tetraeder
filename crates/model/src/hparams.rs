//! Qwen3 MoE hyperparameters, tensor index and the placement description from a GGUF header.

use crate::attn::AttnHparams;
use crate::convert::format_of;
use crate::gguf::{Gguf, GgufError, Slab, TensorInfo};
use std::collections::BTreeMap;
use std::path::Path;
use tetraeder_plan::{Format, ModelDesc, Plan, RoleSize, UnitId, UnitSize};

pub const ARCH: &str = "qwen3moe";

/// Hyperparameters of a `qwen3moe` model (keys as llama.cpp writes them).
#[derive(Debug, Clone, PartialEq)]
pub struct Hparams {
    pub name: String,
    pub n_layer: u32,
    pub n_ctx_train: u32,
    pub n_embd: u32,
    pub n_head: u32,
    pub n_head_kv: u32,
    /// Per-head width of Q, K and V.
    pub head_dim: u32,
    pub n_rot: u32,
    pub n_expert: u32,
    pub n_expert_used: u32,
    pub n_ff_exp: u32,
    pub n_vocab: u32,
    pub rms_eps: f32,
    pub rope_freq_base: f32,
    /// True when the model has no `output.weight` and reuses the token embedding.
    pub tied_output: bool,
}

/// Tensor names of the architecture.
pub mod names {
    pub const TOK_EMBD: &str = "token_embd.weight";
    pub const OUTPUT_NORM: &str = "output_norm.weight";
    pub const OUTPUT: &str = "output.weight";

    pub fn layer(il: u32, what: &str) -> String {
        format!("blk.{il}.{what}.weight")
    }
}

/// The three stacked expert tensors of a layer, in the order the expert FFN uses them.
pub const EXPERT_TENSORS: [&str; 3] = ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"];

impl Hparams {
    /// The fields attention and the KV cache read.
    pub fn attn(&self) -> AttnHparams {
        AttnHparams {
            n_layer: self.n_layer,
            n_embd: self.n_embd,
            n_head: self.n_head,
            n_head_kv: self.n_head_kv,
            head_dim: self.head_dim,
            n_rot: self.n_rot,
            n_ctx_train: self.n_ctx_train,
            n_vocab: self.n_vocab,
            rms_eps: self.rms_eps,
            rope_freq_base: self.rope_freq_base,
        }
    }

    pub fn from_gguf(g: &Gguf) -> Result<Hparams, GgufError> {
        let arch = g.str("general.architecture")?;
        if arch != ARCH {
            return Err(GgufError::Corrupt(format!(
                "architecture `{arch}`, expected `{ARCH}`"
            )));
        }
        let k = |s: &str| format!("{ARCH}.{s}");
        let n_head = g.u64(&k("attention.head_count"))? as u32;
        let n_embd = g.u64(&k("embedding_length"))? as u32;
        let head_dim =
            g.u64_or(&k("attention.key_length"), (n_embd / n_head.max(1)) as u64)? as u32;
        let value_len = g.u64_or(&k("attention.value_length"), head_dim as u64)? as u32;
        if value_len != head_dim {
            return Err(GgufError::Corrupt("key and value lengths differ".into()));
        }
        if g.get(&k("rope.scaling.type"))
            .is_some_and(|v| !matches!(v, crate::gguf::Value::Str(s) if s == "none"))
        {
            return Err(GgufError::Corrupt("rope scaling is not supported".into()));
        }
        let tok = g.tensor(names::TOK_EMBD)?;
        Ok(Hparams {
            name: g.str("general.name").unwrap_or(ARCH).to_string(),
            n_layer: g.u64(&k("block_count"))? as u32,
            n_ctx_train: g.u64(&k("context_length"))? as u32,
            n_embd,
            n_head,
            n_head_kv: g.u64(&k("attention.head_count_kv"))? as u32,
            head_dim,
            n_rot: g.u64_or(&k("rope.dimension_count"), head_dim as u64)? as u32,
            n_expert: g.u64(&k("expert_count"))? as u32,
            n_expert_used: g.u64(&k("expert_used_count"))? as u32,
            n_ff_exp: g.u64(&k("expert_feed_forward_length"))? as u32,
            n_vocab: tok.ne[1] as u32,
            rms_eps: g.f32(&k("attention.layer_norm_rms_epsilon"))?,
            rope_freq_base: g.f32_or(&k("rope.freq_base"), 10000.0)?,
            tied_output: !g.has_tensor(names::OUTPUT),
        })
    }
}

/// Where one expert's weights live in the file: the gate, up and down slabs of one layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertSlabs {
    /// Gate, up and down, in [`EXPERT_TENSORS`] order.
    pub parts: [Slab; 3],
}

impl ExpertSlabs {
    pub fn bytes(&self) -> u64 {
        self.parts.iter().map(|p| p.len).sum()
    }
}

/// A parsed GGUF with the architecture's hyperparameters.
#[derive(Debug)]
pub struct ModelFile {
    pub path: std::path::PathBuf,
    pub gguf: Gguf,
    pub hparams: Hparams,
}

impl ModelFile {
    pub fn open(path: impl AsRef<Path>) -> Result<ModelFile, GgufError> {
        let gguf = Gguf::open(path.as_ref())?;
        let hparams = Hparams::from_gguf(&gguf)?;
        Ok(ModelFile {
            path: path.as_ref().to_path_buf(),
            gguf,
            hparams,
        })
    }

    pub fn layer_tensor(&self, il: u32, what: &str) -> Result<&TensorInfo, GgufError> {
        self.gguf.tensor(&names::layer(il, what))
    }

    /// Byte ranges of expert `e` of layer `il` (what ADR 0031's I/O reads per slot).
    pub fn expert_slabs(&self, il: u32, e: u32) -> Result<ExpertSlabs, GgufError> {
        let mut parts = [Slab {
            shard: 0,
            offset: 0,
            len: 0,
        }; 3];
        for (p, name) in parts.iter_mut().zip(EXPERT_TENSORS) {
            let t = self.layer_tensor(il, name)?;
            *p = t.slab(e as u64).ok_or_else(|| {
                GgufError::Corrupt(format!("expert {e} out of range in `{name}`"))
            })?;
        }
        Ok(ExpertSlabs { parts })
    }

    /// Bytes of one expert's gate, up and down slab, per layer (Q4_K_M widens `ffn_down` in some
    /// layers, so the layers differ).
    pub fn expert_bytes_per_layer(&self) -> Result<Vec<u64>, GgufError> {
        (0..self.hparams.n_layer)
            .map(|il| Ok(self.expert_slabs(il, 0)?.bytes()))
            .collect()
    }

    /// Slots per layer that `bytes` buys: the same count in every layer, so
    /// `floor(bytes / sum over layers of one expert's bytes)`, capped at the expert count.
    pub fn slots_for_bytes(&self, bytes: u64) -> Result<u64, GgufError> {
        let per_slot: u64 = self.expert_bytes_per_layer()?.iter().sum();
        Ok((bytes / per_slot.max(1)).min(self.hparams.n_expert as u64))
    }

    /// Unit sizes for the placement plan (`plan::ModelDesc`). All layers are alike; the sizes come
    /// from layer 0. The source format of a unit is the type of its largest tensor.
    pub fn model_desc(&self) -> Result<ModelDesc, GgufError> {
        let h = &self.hparams;
        let size = |ts: &[&TensorInfo], matmul: bool| -> Result<UnitSize, GgufError> {
            let params: u64 = ts.iter().map(|t| t.n_elements()).sum();
            // Matmul weights cost 2 FLOPs per parameter per token; embedding lookups and norms
            // are negligible.
            let flops: u64 = ts
                .iter()
                .filter(|t| matmul && t.ne[1] > 1)
                .map(|t| t.n_elements())
                .sum();
            Ok(UnitSize {
                params,
                flops_per_token: 2.0 * flops as f64,
                source_format: main_format(ts)?,
                roles: Vec::new(),
            })
        };
        let get = |w: &str| self.layer_tensor(0, w);
        let tok = self.gguf.tensor(names::TOK_EMBD)?;
        let out_norm = self.gguf.tensor(names::OUTPUT_NORM)?;

        let attn = size(
            &[
                get("attn_norm")?,
                get("attn_q")?,
                get("attn_k")?,
                get("attn_v")?,
                get("attn_output")?,
                get("attn_q_norm")?,
                get("attn_k_norm")?,
            ],
            true,
        )?;
        let attn = UnitSize {
            roles: roles(
                "attn",
                &[
                    ("q", get("attn_q")?, 1),
                    ("k", get("attn_k")?, 1),
                    ("v", get("attn_v")?, 1),
                    ("o", get("attn_output")?, 1),
                ],
            )?,
            ..attn
        };
        let mlp = size(&[get("ffn_norm")?, get("ffn_gate_inp")?], true)?;
        // One expert: its slab of each stacked tensor. Active FLOPs per token per expert.
        let n_exp = h.n_expert as u64;
        let stacked = [
            get("ffn_gate_exps")?,
            get("ffn_up_exps")?,
            get("ffn_down_exps")?,
        ];
        let expert_params = stacked.iter().map(|t| t.n_elements()).sum::<u64>() / n_exp;
        let expert = UnitSize {
            params: expert_params,
            flops_per_token: 2.0 * expert_params as f64,
            source_format: main_format(&stacked)?,
            roles: roles(
                "expert",
                &[
                    ("gate", stacked[0], n_exp),
                    ("up", stacked[1], n_exp),
                    ("down", stacked[2], n_exp),
                ],
            )?,
        };
        let head = if h.tied_output {
            size(&[out_norm], false)?
        } else {
            size(&[out_norm, self.gguf.tensor(names::OUTPUT)?], true)?
        };
        Ok(ModelDesc {
            name: h.name.clone(),
            layers: h.n_layer,
            heads: h.n_head,
            kv_heads: h.n_head_kv,
            experts: h.n_expert,
            experts_used: h.n_expert_used,
            embed: size(&[tok], false)?,
            attn,
            mlp,
            expert: Some(expert),
            head,
            layer_sizes: Vec::new(),
            // K and V, F16.
            kv_bytes_per_token_per_layer: 2 * 2 * (h.n_head_kv * h.head_dim) as u64,
            // F32 hidden state.
            activation_bytes_per_token: 4 * h.n_embd as u64,
        })
    }
}

/// Roles of a unit: `(name, tensor, units per tensor)`, params per unit.
fn roles(kind: &str, parts: &[(&str, &TensorInfo, u64)]) -> Result<Vec<RoleSize>, GgufError> {
    parts
        .iter()
        .map(|(name, t, per)| {
            Ok(RoleSize {
                name: format!("{kind}.{name}"),
                params: t.n_elements() / per,
                source_format: plan_format(t)?,
            })
        })
        .collect()
}

/// GGUF tensor of each weight role (ADR 0047).
const ROLE_TENSORS: [(&str, &str); 7] = [
    ("attn.q", "attn_q"),
    ("attn.k", "attn_k"),
    ("attn.v", "attn_v"),
    ("attn.o", "attn_output"),
    ("expert.gate", "ffn_gate_exps"),
    ("expert.up", "ffn_up_exps"),
    ("expert.down", "ffn_down_exps"),
];

impl ModelFile {
    /// Target format of every weight tensor the plan's first replica assigns (`LoadOptions::formats`,
    /// `tetraeder quant formats`). Norms and the router are not listed; they keep their format.
    /// Experts of one layer and role share a stacked tensor, so they must share a format.
    pub fn tensor_formats(&self, plan: &Plan) -> Result<BTreeMap<String, Format>, GgufError> {
        let desc = self.model_desc()?;
        let mut out: BTreeMap<String, Format> = BTreeMap::new();
        for (unit, uf) in plan.unit_formats(&desc, 0) {
            let (layer, kind) = match unit {
                UnitId::Embed => {
                    out.insert(names::TOK_EMBD.into(), uf.format);
                    continue;
                }
                UnitId::Head => {
                    if !self.hparams.tied_output {
                        out.insert(names::OUTPUT.into(), uf.format);
                    }
                    continue;
                }
                UnitId::Mlp(_) => continue,
                UnitId::Attn(l) => (l, "attn."),
                UnitId::Expert(l, _) => (l, "expert."),
            };
            for (role, tensor) in ROLE_TENSORS.iter().filter(|(r, _)| r.starts_with(kind)) {
                let f = uf.roles.get(*role).copied().unwrap_or(uf.format);
                let name = names::layer(layer, tensor);
                if let Some(prev) = out.insert(name.clone(), f)
                    && prev != f
                {
                    return Err(GgufError::Corrupt(format!(
                        "experts of `{name}` get both {prev:?} and {f:?}; one stacked tensor has one format"
                    )));
                }
            }
        }
        Ok(out)
    }
}

fn plan_format(t: &TensorInfo) -> Result<Format, GgufError> {
    format_of(t.ty).ok_or_else(|| {
        GgufError::Corrupt(format!(
            "tensor `{}` has unplanned type {}",
            t.name,
            t.ty.name()
        ))
    })
}

/// The format of the unit's largest tensor (norms and routers stay F32 and are tiny).
fn main_format(ts: &[&TensorInfo]) -> Result<Format, GgufError> {
    let t = ts
        .iter()
        .max_by_key(|t| t.nbytes)
        .expect("a unit has tensors");
    plan_format(t)
}
