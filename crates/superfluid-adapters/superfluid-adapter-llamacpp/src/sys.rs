//! llama.cpp's C API, found and loaded at run time from the llama.cpp its project publishes.

#![allow(non_camel_case_types)]

use std::cell::Cell;
use std::ffi::{c_char, c_void, CStr, CString};
use std::mem::MaybeUninit;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

pub type llama_token = i32;
pub type llama_pos = i32;
pub type llama_seq_id = i32;

#[repr(C)]
pub struct llama_model {
    _p: [u8; 0],
}
#[repr(C)]
pub struct llama_context {
    _p: [u8; 0],
}
#[repr(C)]
pub struct llama_vocab {
    _p: [u8; 0],
}
#[repr(C)]
pub struct llama_memory_i {
    _p: [u8; 0],
}
#[repr(C)]
pub struct ggml_backend_device {
    _p: [u8; 0],
}
#[repr(C)]
pub struct ggml_backend_reg {
    _p: [u8; 0],
}
#[repr(C)]
pub struct gguf_context {
    _p: [u8; 0],
}
#[repr(C)]
pub struct ggml_context {
    _p: [u8; 0],
}
#[repr(C)]
pub struct ggml_tensor {
    _p: [u8; 0],
}
#[repr(C)]
pub struct llama_model_tensor_buft_override {
    _p: [u8; 0],
}
#[repr(C)]
pub struct llama_model_kv_override {
    _p: [u8; 0],
}
#[repr(C)]
pub struct llama_sampler_seq_config {
    _p: [u8; 0],
}

pub type llama_memory_t = *mut llama_memory_i;
pub type ggml_backend_dev_t = *mut ggml_backend_device;
pub type ggml_backend_reg_t = *mut ggml_backend_reg;

pub type ggml_log_level = u32;
pub type ggml_backend_dev_type = u32;
pub type gguf_type = u32;
pub type llama_token_attr = u32;
pub type ggml_type = u32;
pub type llama_split_mode = u32;
pub type llama_load_mode = i32;
pub const LLAMA_LOAD_MODE_NONE: llama_load_mode = 0;
pub type llama_lazy_mode = u32;
pub type llama_context_type = u32;
pub type llama_rope_scaling_type = i32;
pub type llama_pooling_type = i32;
pub type llama_attention_type = i32;
pub type llama_flash_attn_type = i32;

// The values the options map to, as llama.h and ggml.h number them.
pub const LLAMA_SPLIT_MODE_NONE: llama_split_mode = 0;
pub const LLAMA_SPLIT_MODE_LAYER: llama_split_mode = 1;
pub const LLAMA_SPLIT_MODE_ROW: llama_split_mode = 2;
pub const LLAMA_SPLIT_MODE_TENSOR: llama_split_mode = 3;
pub const LLAMA_LOAD_MODE_AUTO: llama_load_mode = -1;
pub const LLAMA_LOAD_MODE_MMAP: llama_load_mode = 1;
pub const LLAMA_LOAD_MODE_MLOCK: llama_load_mode = 2;
pub const LLAMA_LOAD_MODE_MMAP_MLOCK: llama_load_mode = 3;
pub const LLAMA_LOAD_MODE_DIRECT_IO: llama_load_mode = 4;
pub const LLAMA_LAZY_MODE_OFF: llama_lazy_mode = 0;
pub const LLAMA_LAZY_MODE_AUTO: llama_lazy_mode = 1;
pub const LLAMA_LAZY_MODE_ON: llama_lazy_mode = 2;
pub const LLAMA_ROPE_SCALING_TYPE_NONE: llama_rope_scaling_type = 0;
pub const LLAMA_ROPE_SCALING_TYPE_LINEAR: llama_rope_scaling_type = 1;
pub const LLAMA_ROPE_SCALING_TYPE_YARN: llama_rope_scaling_type = 2;
pub const LLAMA_ROPE_SCALING_TYPE_LONGROPE: llama_rope_scaling_type = 3;
pub const LLAMA_FLASH_ATTN_TYPE_AUTO: llama_flash_attn_type = -1;
pub const LLAMA_FLASH_ATTN_TYPE_DISABLED: llama_flash_attn_type = 0;
pub const LLAMA_FLASH_ATTN_TYPE_ENABLED: llama_flash_attn_type = 1;
pub const GGML_TYPE_F32: ggml_type = 0;
pub const GGML_TYPE_F16: ggml_type = 1;
pub const GGML_TYPE_Q4_0: ggml_type = 2;
pub const GGML_TYPE_Q4_1: ggml_type = 3;
pub const GGML_TYPE_Q5_0: ggml_type = 6;
pub const GGML_TYPE_Q5_1: ggml_type = 7;
pub const GGML_TYPE_Q8_0: ggml_type = 8;
pub const GGML_TYPE_IQ4_NL: ggml_type = 20;
pub const GGML_TYPE_BF16: ggml_type = 30;

pub const GGML_BACKEND_DEVICE_TYPE_CPU: ggml_backend_dev_type = 0;
pub const GGML_BACKEND_DEVICE_TYPE_GPU: ggml_backend_dev_type = 1;
pub const GGML_BACKEND_DEVICE_TYPE_IGPU: ggml_backend_dev_type = 2;
pub const LLAMA_TOKEN_ATTR_UNUSED: llama_token_attr = 2;
pub const LLAMA_TOKEN_ATTR_CONTROL: llama_token_attr = 8;
pub const LLAMA_TOKEN_ATTR_USER_DEFINED: llama_token_attr = 16;
pub const GGUF_TYPE_UINT32: gguf_type = 4;
pub const GGUF_TYPE_INT32: gguf_type = 5;
pub const GGUF_TYPE_BOOL: gguf_type = 7;
pub const GGUF_TYPE_ARRAY: gguf_type = 9;

pub type ggml_log_callback = Option<unsafe extern "C" fn(level: ggml_log_level, text: *const c_char, user_data: *mut c_void)>;
pub type llama_progress_callback = Option<unsafe extern "C" fn(progress: f32, user_data: *mut c_void) -> bool>;
pub type ggml_backend_sched_eval_callback = Option<unsafe extern "C" fn(t: *mut ggml_tensor, ask: bool, user_data: *mut c_void) -> bool>;
pub type ggml_abort_callback = Option<unsafe extern "C" fn(data: *mut c_void) -> bool>;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct llama_model_params {
    pub devices: *mut ggml_backend_dev_t,
    pub tensor_buft_overrides: *const llama_model_tensor_buft_override,
    pub n_gpu_layers: i32,
    pub split_mode: llama_split_mode,
    pub load_mode: llama_load_mode,
    pub lazy_mode: llama_lazy_mode,
    pub main_gpu: i32,
    pub tensor_split: *const f32,
    pub progress_callback: llama_progress_callback,
    pub progress_callback_user_data: *mut c_void,
    pub kv_overrides: *const llama_model_kv_override,
    pub vocab_only: bool,
    pub check_tensors: bool,
    pub use_extra_bufts: bool,
    pub no_host: bool,
    pub no_alloc: bool,
    pub load_mtp: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct llama_context_params {
    pub n_ctx: u32,
    pub n_batch: u32,
    pub n_ubatch: u32,
    pub n_seq_max: u32,
    pub n_rs_seq: u32,
    pub n_outputs_max: u32,
    pub n_outputs_max_per_seq: u32,
    pub n_threads: i32,
    pub n_threads_batch: i32,
    pub ctx_type: llama_context_type,
    pub rope_scaling_type: llama_rope_scaling_type,
    pub pooling_type: llama_pooling_type,
    pub attention_type: llama_attention_type,
    pub flash_attn_type: llama_flash_attn_type,
    pub rope_freq_base: f32,
    pub rope_freq_scale: f32,
    pub yarn_ext_factor: f32,
    pub yarn_attn_factor: f32,
    pub yarn_beta_fast: f32,
    pub yarn_beta_slow: f32,
    pub yarn_orig_ctx: u32,
    pub defrag_thold: f32,
    pub cb_eval: ggml_backend_sched_eval_callback,
    pub cb_eval_user_data: *mut c_void,
    pub type_k: ggml_type,
    pub type_v: ggml_type,
    pub abort_callback: ggml_abort_callback,
    pub abort_callback_data: *mut c_void,
    pub embeddings: bool,
    pub offload_kqv: bool,
    pub no_perf: bool,
    pub op_offload: bool,
    pub swa_full: bool,
    pub kv_unified: bool,
    pub samplers: *mut llama_sampler_seq_config,
    pub n_samplers: usize,
    pub ctx_other: *mut llama_context,
}

/// `llama_context_params` as llama.cpp lays it out from b11480 on: one field,
/// `moe_cache_size`, inserted after `type_v` and before the abort callback, which
/// moves every field after it by eight bytes. (b11479's struct is still b11284's.)
#[repr(C)]
#[derive(Clone, Copy)]
pub struct llama_context_params_v2 {
    pub n_ctx: u32,
    pub n_batch: u32,
    pub n_ubatch: u32,
    pub n_seq_max: u32,
    pub n_rs_seq: u32,
    pub n_outputs_max: u32,
    pub n_outputs_max_per_seq: u32,
    pub n_threads: i32,
    pub n_threads_batch: i32,
    pub ctx_type: llama_context_type,
    pub rope_scaling_type: llama_rope_scaling_type,
    pub pooling_type: llama_pooling_type,
    pub attention_type: llama_attention_type,
    pub flash_attn_type: llama_flash_attn_type,
    pub rope_freq_base: f32,
    pub rope_freq_scale: f32,
    pub yarn_ext_factor: f32,
    pub yarn_attn_factor: f32,
    pub yarn_beta_fast: f32,
    pub yarn_beta_slow: f32,
    pub yarn_orig_ctx: u32,
    pub defrag_thold: f32,
    pub cb_eval: ggml_backend_sched_eval_callback,
    pub cb_eval_user_data: *mut c_void,
    pub type_k: ggml_type,
    pub type_v: ggml_type,
    /// b11480 and later: device cache for experts kept in host memory, 0 = off.
    pub moe_cache_size: usize,
    pub abort_callback: ggml_abort_callback,
    pub abort_callback_data: *mut c_void,
    pub embeddings: bool,
    pub offload_kqv: bool,
    pub no_perf: bool,
    pub op_offload: bool,
    pub swa_full: bool,
    pub kv_unified: bool,
    pub samplers: *mut llama_sampler_seq_config,
    pub n_samplers: usize,
    pub ctx_other: *mut llama_context,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct llama_batch {
    pub n_tokens: i32,
    pub token: *mut llama_token,
    pub embd: *mut f32,
    pub pos: *mut llama_pos,
    pub n_seq_id: *mut i32,
    pub seq_id: *mut *mut llama_seq_id,
    pub logits: *mut i8,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct gguf_init_params {
    pub no_alloc: bool,
    pub ctx: *mut *mut ggml_context,
}

macro_rules! library_api {
    (@symbol $name:ident) => { concat!(stringify!($name), "\0").as_bytes() };
    (@symbol $name:ident, $symbol:literal) => { concat!($symbol, "\0").as_bytes() };
    ($( fn $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) $(-> $ret:ty)? $(= $symbol:literal)? ; )*) => {
        struct Api {
            $( $name: unsafe extern "C" fn($($ty),*) $(-> $ret)?, )*
        }

        impl Api {
            fn resolve(libs: &[libloading::Library]) -> Result<Api, String> {
                Ok(Api {
                    $(
                        $name: {
                            let symbol: &[u8] = library_api!(@symbol $name $(, $symbol)?);
                            libs.iter()
                                // SAFETY: the symbol is llama.cpp's C function of
                                // this name, whose signature is the header's.
                                .find_map(|lib| unsafe { lib.get::<unsafe extern "C" fn($($ty),*) $(-> $ret)?>(symbol).ok().map(|f| *f) })
                                .ok_or_else(|| stringify!($name).to_string())?
                        },
                    )*
                })
            }
        }

        $(
            /// # Safety
            /// The C function's contract (llama.cpp's headers); llama.cpp is
            /// loaded (see [`load`]).
            #[allow(clippy::too_many_arguments)]
            #[inline]
            pub unsafe fn $name($($arg: $ty),*) $(-> $ret)? {
                // SAFETY: forwarded under the caller's contract.
                unsafe { (loaded().api.$name)($($arg),*) }
            }
        )*
    };
}

/// `llama_context_params` as llama.cpp lays it out from b12191 on: `moe_cache_cpu_share`,
/// a float, follows `moe_cache_size`, and with the padding before the abort callback
/// moves every field after it by another eight bytes. (b12190's struct is still b11480's.)
#[repr(C)]
#[derive(Clone, Copy)]
pub struct llama_context_params_v3 {
    pub n_ctx: u32,
    pub n_batch: u32,
    pub n_ubatch: u32,
    pub n_seq_max: u32,
    pub n_rs_seq: u32,
    pub n_outputs_max: u32,
    pub n_outputs_max_per_seq: u32,
    pub n_threads: i32,
    pub n_threads_batch: i32,
    pub ctx_type: llama_context_type,
    pub rope_scaling_type: llama_rope_scaling_type,
    pub pooling_type: llama_pooling_type,
    pub attention_type: llama_attention_type,
    pub flash_attn_type: llama_flash_attn_type,
    pub rope_freq_base: f32,
    pub rope_freq_scale: f32,
    pub yarn_ext_factor: f32,
    pub yarn_attn_factor: f32,
    pub yarn_beta_fast: f32,
    pub yarn_beta_slow: f32,
    pub yarn_orig_ctx: u32,
    /// `defrag_thold`, a float, up to b12345; padding from b12346 on, which the
    /// library may leave uninitialized. So the bytes are handed back to it as they
    /// came and never read here as a float.
    pub defrag_thold: MaybeUninit<f32>,
    pub cb_eval: ggml_backend_sched_eval_callback,
    pub cb_eval_user_data: *mut c_void,
    pub type_k: ggml_type,
    pub type_v: ggml_type,
    /// b11480 and later: device cache for experts kept in host memory, 0 = off.
    pub moe_cache_size: usize,
    /// b12191 and later: the share of that cache's misses computed on the CPU, 0 = none.
    pub moe_cache_cpu_share: f32,
    pub abort_callback: ggml_abort_callback,
    pub abort_callback_data: *mut c_void,
    pub embeddings: bool,
    pub offload_kqv: bool,
    pub no_perf: bool,
    pub op_offload: bool,
    pub swa_full: bool,
    pub kv_unified: bool,
    pub samplers: *mut llama_sampler_seq_config,
    pub n_samplers: usize,
    pub ctx_other: *mut llama_context,
}

/// `llama_context_params` as llama.cpp lays it out from b13576 on: `kv_offload_dir`,
/// a pointer, follows `moe_cache_cpu_share` and moves every field after it by another
/// eight bytes. (b13574's struct, the build before it, is still b12191's.)
#[repr(C)]
#[derive(Clone, Copy)]
pub struct llama_context_params_v4 {
    pub n_ctx: u32,
    pub n_batch: u32,
    pub n_ubatch: u32,
    pub n_seq_max: u32,
    pub n_rs_seq: u32,
    pub n_outputs_max: u32,
    pub n_outputs_max_per_seq: u32,
    pub n_threads: i32,
    pub n_threads_batch: i32,
    pub ctx_type: llama_context_type,
    pub rope_scaling_type: llama_rope_scaling_type,
    pub pooling_type: llama_pooling_type,
    pub attention_type: llama_attention_type,
    pub flash_attn_type: llama_flash_attn_type,
    pub rope_freq_base: f32,
    pub rope_freq_scale: f32,
    pub yarn_ext_factor: f32,
    pub yarn_attn_factor: f32,
    pub yarn_beta_fast: f32,
    pub yarn_beta_slow: f32,
    pub yarn_orig_ctx: u32,
    pub cb_eval: ggml_backend_sched_eval_callback,
    pub cb_eval_user_data: *mut c_void,
    pub type_k: ggml_type,
    pub type_v: ggml_type,
    /// b11480 and later: device cache for experts kept in host memory, 0 = off.
    pub moe_cache_size: usize,
    /// b12191 and later: the share of that cache's misses computed on the CPU, 0 = none.
    pub moe_cache_cpu_share: f32,
    /// b13576 and later: directory of a file the K/V of sparse attention layers is
    /// mapped from, null = off.
    pub kv_offload_dir: *const c_char,
    pub abort_callback: ggml_abort_callback,
    pub abort_callback_data: *mut c_void,
    pub embeddings: bool,
    pub offload_kqv: bool,
    pub no_perf: bool,
    pub op_offload: bool,
    pub swa_full: bool,
    pub kv_unified: bool,
    pub samplers: *mut llama_sampler_seq_config,
    pub n_samplers: usize,
    pub ctx_other: *mut llama_context,
}

/// `llama_context_params` as llama.cpp lays it out from b13733 on: `type_act`, a third
/// `ggml_type`, follows `type_v`, and with its padding moves every field after it by
/// another eight bytes. (b13732's struct, the build before it, is still b13576's.)
#[repr(C)]
#[derive(Clone, Copy)]
pub struct llama_context_params_v5 {
    pub n_ctx: u32,
    pub n_batch: u32,
    pub n_ubatch: u32,
    pub n_seq_max: u32,
    pub n_rs_seq: u32,
    pub n_outputs_max: u32,
    pub n_outputs_max_per_seq: u32,
    pub n_threads: i32,
    pub n_threads_batch: i32,
    pub ctx_type: llama_context_type,
    pub rope_scaling_type: llama_rope_scaling_type,
    pub pooling_type: llama_pooling_type,
    pub attention_type: llama_attention_type,
    pub flash_attn_type: llama_flash_attn_type,
    pub rope_freq_base: f32,
    pub rope_freq_scale: f32,
    pub yarn_ext_factor: f32,
    pub yarn_attn_factor: f32,
    pub yarn_beta_fast: f32,
    pub yarn_beta_slow: f32,
    pub yarn_orig_ctx: u32,
    pub cb_eval: ggml_backend_sched_eval_callback,
    pub cb_eval_user_data: *mut c_void,
    pub type_k: ggml_type,
    pub type_v: ggml_type,
    /// b13733 and later: the type activations are computed in, F32 by default.
    pub type_act: ggml_type,
    /// b11480 and later: device cache for experts kept in host memory, 0 = off.
    pub moe_cache_size: usize,
    /// b12191 and later: the share of that cache's misses computed on the CPU, 0 = none.
    pub moe_cache_cpu_share: f32,
    /// b13576 and later: directory of a file the K/V of sparse attention layers is
    /// mapped from, null = off.
    pub kv_offload_dir: *const c_char,
    pub abort_callback: ggml_abort_callback,
    pub abort_callback_data: *mut c_void,
    pub embeddings: bool,
    pub offload_kqv: bool,
    pub no_perf: bool,
    pub op_offload: bool,
    pub swa_full: bool,
    pub kv_unified: bool,
    pub samplers: *mut llama_sampler_seq_config,
    pub n_samplers: usize,
    pub ctx_other: *mut llama_context,
}

/// `llama_context_params` as llama.cpp lays it out from b13758 on: `moe_cache_host_size`
/// follows `moe_cache_cpu_share` and moves every field after it by another eight
/// bytes. (b13755's struct, the release before it, is still b13733's.)
#[repr(C)]
#[derive(Clone, Copy)]
pub struct llama_context_params_v6 {
    pub n_ctx: u32,
    pub n_batch: u32,
    pub n_ubatch: u32,
    pub n_seq_max: u32,
    pub n_rs_seq: u32,
    pub n_outputs_max: u32,
    pub n_outputs_max_per_seq: u32,
    pub n_threads: i32,
    pub n_threads_batch: i32,
    pub ctx_type: llama_context_type,
    pub rope_scaling_type: llama_rope_scaling_type,
    pub pooling_type: llama_pooling_type,
    pub attention_type: llama_attention_type,
    pub flash_attn_type: llama_flash_attn_type,
    pub rope_freq_base: f32,
    pub rope_freq_scale: f32,
    pub yarn_ext_factor: f32,
    pub yarn_attn_factor: f32,
    pub yarn_beta_fast: f32,
    pub yarn_beta_slow: f32,
    pub yarn_orig_ctx: u32,
    pub cb_eval: ggml_backend_sched_eval_callback,
    pub cb_eval_user_data: *mut c_void,
    pub type_k: ggml_type,
    pub type_v: ggml_type,
    /// b13733 and later: the type activations are computed in, F32 by default.
    pub type_act: ggml_type,
    /// b11480 and later: device cache for experts kept in host memory, 0 = off.
    pub moe_cache_size: usize,
    /// b12191 and later: the share of that cache's misses computed on the CPU, 0 = none.
    pub moe_cache_cpu_share: f32,
    /// b13758 and later: a host memory tier between that cache and the model files,
    /// 0 = off.
    pub moe_cache_host_size: usize,
    /// b13576 and later: directory of a file the K/V of sparse attention layers is
    /// mapped from, null = off.
    pub kv_offload_dir: *const c_char,
    pub abort_callback: ggml_abort_callback,
    pub abort_callback_data: *mut c_void,
    pub embeddings: bool,
    pub offload_kqv: bool,
    pub no_perf: bool,
    pub op_offload: bool,
    pub swa_full: bool,
    pub kv_unified: bool,
    pub samplers: *mut llama_sampler_seq_config,
    pub n_samplers: usize,
    pub ctx_other: *mut llama_context,
}

library_api! {
    fn llama_backend_init();
    fn llama_max_devices() -> usize;
    fn llama_log_set(log_callback: ggml_log_callback, user_data: *mut c_void);
    fn llama_model_default_params() -> llama_model_params;
    fn llama_context_default_params() -> llama_context_params;
    fn llama_model_load_from_file(path_model: *const c_char, params: llama_model_params) -> *mut llama_model;
    fn llama_model_free(model: *mut llama_model);
    fn llama_init_from_model(model: *mut llama_model, params: llama_context_params) -> *mut llama_context;
    // The same two functions under the b11480, b12191, b13576, b13733 and b13758 layouts: which pair to
    // call is decided once, from the defaults the library returns (see `ContextLayout`).
    fn llama_context_default_params_v2() -> llama_context_params_v2 = "llama_context_default_params";
    fn llama_init_from_model_v2(model: *mut llama_model, params: llama_context_params_v2) -> *mut llama_context = "llama_init_from_model";
    fn llama_context_default_params_v3() -> llama_context_params_v3 = "llama_context_default_params";
    fn llama_init_from_model_v3(model: *mut llama_model, params: llama_context_params_v3) -> *mut llama_context = "llama_init_from_model";
    fn llama_context_default_params_v4() -> llama_context_params_v4 = "llama_context_default_params";
    fn llama_init_from_model_v4(model: *mut llama_model, params: llama_context_params_v4) -> *mut llama_context = "llama_init_from_model";
    fn llama_context_default_params_v5() -> llama_context_params_v5 = "llama_context_default_params";
    fn llama_init_from_model_v5(model: *mut llama_model, params: llama_context_params_v5) -> *mut llama_context = "llama_init_from_model";
    fn llama_context_default_params_v6() -> llama_context_params_v6 = "llama_context_default_params";
    fn llama_init_from_model_v6(model: *mut llama_model, params: llama_context_params_v6) -> *mut llama_context = "llama_init_from_model";
    fn llama_free(ctx: *mut llama_context);
    fn llama_model_get_vocab(model: *const llama_model) -> *const llama_vocab;
    fn llama_model_size(model: *const llama_model) -> u64;
    fn llama_model_n_layer(model: *const llama_model) -> i32;
    fn llama_model_n_head(model: *const llama_model) -> i32;
    fn llama_model_n_head_kv(model: *const llama_model) -> i32;
    fn llama_model_n_embd(model: *const llama_model) -> i32;
    fn llama_model_meta_val_str(model: *const llama_model, key: *const c_char, buf: *mut c_char, buf_size: usize) -> i32;
    fn llama_model_is_recurrent(model: *const llama_model) -> bool;
    fn llama_model_is_hybrid(model: *const llama_model) -> bool;
    fn llama_model_chat_template(model: *const llama_model, name: *const c_char) -> *const c_char;
    fn llama_n_ctx(ctx: *const llama_context) -> u32;
    fn llama_n_ctx_seq(ctx: *const llama_context) -> u32;
    fn llama_get_memory(ctx: *const llama_context) -> llama_memory_t;
    fn llama_memory_seq_rm(mem: llama_memory_t, seq_id: llama_seq_id, p0: llama_pos, p1: llama_pos) -> bool;
    fn llama_memory_seq_cp(mem: llama_memory_t, seq_id_src: llama_seq_id, seq_id_dst: llama_seq_id, p0: llama_pos, p1: llama_pos);
    fn llama_memory_seq_pos_max(mem: llama_memory_t, seq_id: llama_seq_id) -> llama_pos;
    fn llama_state_seq_get_size(ctx: *mut llama_context, seq_id: llama_seq_id) -> usize;
    fn llama_state_seq_get_data(ctx: *mut llama_context, dst: *mut u8, size: usize, seq_id: llama_seq_id) -> usize;
    fn llama_state_seq_set_data(ctx: *mut llama_context, src: *const u8, size: usize, dest_seq_id: llama_seq_id) -> usize;
    fn llama_batch_init(n_tokens: i32, embd: i32, n_seq_max: i32) -> llama_batch;
    fn llama_batch_free(batch: llama_batch);
    fn llama_decode(ctx: *mut llama_context, batch: llama_batch) -> i32;
    fn llama_synchronize(ctx: *mut llama_context);
    fn llama_get_logits_ith(ctx: *mut llama_context, i: i32) -> *mut f32;
    fn llama_vocab_n_tokens(vocab: *const llama_vocab) -> i32;
    fn llama_vocab_is_eog(vocab: *const llama_vocab, token: llama_token) -> bool;
    fn llama_vocab_get_text(vocab: *const llama_vocab, token: llama_token) -> *const c_char;
    fn llama_vocab_get_attr(vocab: *const llama_vocab, token: llama_token) -> llama_token_attr;
    fn llama_vocab_bos(vocab: *const llama_vocab) -> llama_token;
    fn llama_vocab_eos(vocab: *const llama_vocab) -> llama_token;
    fn llama_tokenize(vocab: *const llama_vocab, text: *const c_char, text_len: i32, tokens: *mut llama_token, n_tokens_max: i32, add_special: bool, parse_special: bool) -> i32;
    fn llama_token_to_piece(vocab: *const llama_vocab, token: llama_token, buf: *mut c_char, length: i32, lstrip: i32, special: bool) -> i32;
    fn gguf_init_from_file(fname: *const c_char, params: gguf_init_params) -> *mut gguf_context;
    fn gguf_free(ctx: *mut gguf_context);
    fn gguf_find_key(ctx: *const gguf_context, key: *const c_char) -> i64;
    fn gguf_get_kv_type(ctx: *const gguf_context, key_id: i64) -> gguf_type;
    fn gguf_get_arr_type(ctx: *const gguf_context, key_id: i64) -> gguf_type;
    fn gguf_get_arr_n(ctx: *const gguf_context, key_id: i64) -> usize;
    fn gguf_get_arr_data(ctx: *const gguf_context, key_id: i64) -> *const c_void;
    fn ggml_backend_load_all_from_path(dir_path: *const c_char);
    fn ggml_backend_dev_count() -> usize;
    fn ggml_backend_dev_get(index: usize) -> ggml_backend_dev_t;
    fn ggml_backend_dev_name(device: ggml_backend_dev_t) -> *const c_char;
    fn ggml_backend_dev_description(device: ggml_backend_dev_t) -> *const c_char;
    fn ggml_backend_dev_memory(device: ggml_backend_dev_t, free: *mut usize, total: *mut usize);
    fn ggml_backend_dev_type(device: ggml_backend_dev_t) -> ggml_backend_dev_type;
    fn ggml_backend_dev_backend_reg(device: ggml_backend_dev_t) -> ggml_backend_reg_t;
    fn ggml_backend_reg_name(reg: ggml_backend_reg_t) -> *const c_char;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Library {
    pub path: PathBuf,
    pub version: String,
}

struct Loaded {
    _libs: Vec<libloading::Library>,
    api: Api,
    info: Library,
    layout: ContextLayout,
}

static LOADED: OnceLock<Result<Loaded, String>> = OnceLock::new();
static NAMED: Mutex<Option<PathBuf>> = Mutex::new(None);
static SELF_DIR: Mutex<Option<PathBuf>> = Mutex::new(None);

pub fn set_library(path: PathBuf) {
    *NAMED.lock().expect("llama.cpp name") = Some(path);
}

pub fn set_own_directory(dir: PathBuf) {
    *SELF_DIR.lock().expect("llama.cpp directory") = Some(dir);
}

/// The files a library called `stem` (`libllama`) may be: llama.cpp's Windows
/// builds name theirs without the `lib` (`llama.dll`).
pub fn file_names(stem: &str) -> Vec<String> {
    if cfg!(windows) {
        vec![format!("{}.dll", stem.strip_prefix("lib").unwrap_or(stem))]
    } else if cfg!(target_os = "macos") {
        vec![format!("{stem}.dylib"), format!("{stem}.0.dylib")]
    } else {
        vec![format!("{stem}.so"), format!("{stem}.so.0")]
    }
}

pub fn candidates() -> (Vec<PathBuf>, bool) {
    let named = NAMED
        .lock()
        .expect("llama.cpp name")
        .clone()
        .or_else(|| std::env::var_os("SUPERFLUID_LLAMA_LIB").filter(|p| !p.is_empty()).map(PathBuf::from));
    if let Some(p) = named {
        return (vec![p], true);
    }
    let mut dirs = Vec::new();
    let own = SELF_DIR
        .lock()
        .expect("llama.cpp directory")
        .clone()
        .or_else(|| std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)));
    if let Some(dir) = own {
        dirs.push(dir.clone());
        dirs.push(dir.join("..").join("lib"));
    }
    if let Some(home) = runtime_home(std::env::var_os("SUPERFLUID_HOME"), std::env::home_dir().map(Into::into)) {
        dirs.push(superfluid_adapter_kit::install::through_link(&home.join("runtimes").join("llamacpp").join("current")).join("lib"));
    }
    (dirs, false)
}

fn runtime_home(superfluid_home: Option<std::ffi::OsString>, home: Option<std::ffi::OsString>) -> Option<PathBuf> {
    let set = |v: Option<std::ffi::OsString>| v.filter(|v| !v.is_empty()).map(PathBuf::from);
    set(superfluid_home).or_else(|| set(home).map(|h| h.join(".superfluid")))
}

fn libllama_in(dir: &Path) -> Option<PathBuf> {
    file_names("libllama").into_iter().map(|n| dir.join(n)).find(|p| p.is_file())
}

pub fn load() -> Result<Library, String> {
    match LOADED.get_or_init(open) {
        Ok(l) => Ok(l.info.clone()),
        Err(e) => Err(e.clone()),
    }
}

/// Opens the library at `path`, with the libraries it links found beside it.
/// The Windows loader looks for those beside the program, not the library,
/// unless asked: llama.dll links the ggml.dll in its own directory.
///
/// # Safety
/// As `libloading::Library::new`: the library's initializers run.
unsafe fn open_library(path: &Path) -> Result<libloading::Library, libloading::Error> {
    #[cfg(windows)]
    {
        use libloading::os::windows::{Library, LOAD_WITH_ALTERED_SEARCH_PATH};
        // The altered search wants an absolute path.
        let path = superfluid_adapter_kit::install::canonical(path).unwrap_or_else(|_| path.to_path_buf());
        // SAFETY: per this function's contract.
        unsafe { Library::load_with_flags(&path, LOAD_WITH_ALTERED_SEARCH_PATH) }.map(Into::into)
    }
    #[cfg(not(windows))]
    // SAFETY: per this function's contract.
    unsafe {
        libloading::Library::new(path)
    }
}

fn open() -> Result<Loaded, String> {
    let (dirs, named) = candidates();
    let libllama = if named {
        let p = &dirs[0];
        if p.is_dir() {
            libllama_in(p).ok_or_else(|| format!("{} holds no {}", p.display(), file_names("libllama")[0]))?
        } else {
            p.clone()
        }
    } else {
        // The places looked in (beside this worker, and the default install) are the same everywhere: the fix is what is said.
        dirs.iter().find_map(|d| libllama_in(d)).ok_or_else(|| {
            "llama.cpp not found: install it with `superfluid runtime install llamacpp`, or name a build with SUPERFLUID_LLAMA_LIB"
                .to_string()
        })?
    };
    let dir = libllama.parent().map(Path::to_path_buf).unwrap_or_default();
    // SAFETY: loading a shared library runs its initializers; llama.cpp's
    // are its static registrations, safe to run once in this process.
    let lib = unsafe { open_library(&libllama) }.map_err(|e| {
        // Windows names the library asked for, never the one of its own it could not find.
        let lacks = if cfg!(windows) { crate::vcruntime::missing(&dir, &crate::vcruntime::system_dir()) } else { Vec::new() };
        match lacks.is_empty() {
            true => format!("{}: {e}", libllama.display()),
            false => format!("{}: {e} ({})", libllama.display(), crate::vcruntime::advice(&lacks)),
        }
    })?;
    let mut libs = vec![lib];
    for stem in ["libggml", "libggml-base"] {
        if let Some(p) = file_names(stem).into_iter().map(|n| dir.join(n)).find(|p| p.is_file()) {
            // SAFETY: as above; already loaded as libllama's dependency.
            if let Ok(l) = unsafe { open_library(&p) } {
                libs.push(l);
            }
        }
    }
    let api = Api::resolve(&libs).map_err(|missing| {
        format!(
            "{} is a llama.cpp this adapter cannot drive: it has no {missing} (install a build it lists as tested)",
            libllama.display()
        )
    })?;
    // SAFETY: the two getters take nothing and return a struct by value
    // (see `returned`).
    let (context, model) = unsafe { (returned(api.llama_context_default_params as *const ()), returned(api.llama_model_default_params as *const ())) };
    let layout = match (context_layout_of(&context.0), model_layout_differs(&model.0)) {
        (Ok(layout), None) => layout,
        (Err(differs), _) | (_, Some(differs)) => {
            return Err(format!(
                "{} is a llama.cpp this adapter cannot drive: its parameter structs are not laid out as the tested builds' are \
                 ({differs}), so it would be driven through the wrong fields (install a build the adapter lists as tested)",
                libllama.display()
            ))
        }
    };
    // A build that appends a field keeps every default where it was, so the
    // reading above passes it; but its getter would write past the struct
    // declared here, and its init would read past the one handed to it.
    if let Some(longer) = longer_than_declared(&context, layout, &model) {
        return Err(format!(
            "{} is a llama.cpp this adapter cannot drive: its {longer} is longer than the tested builds', so its \
             functions would write and read past the struct the adapter passes (install a build the adapter lists as tested)",
            libllama.display()
        ));
    }
    // SAFETY: an optional query with no arguments, looked up by name.
    let reported = unsafe {
        libs[0]
            .get::<unsafe extern "C" fn() -> *const c_char>(b"llama_version\0")
            .ok()
            .map(|f| f())
            .filter(|p| !p.is_null())
            .map(|p| CStr::from_ptr(p).to_string_lossy().into_owned())
    };
    let version = match (manifest_version(&dir), reported) {
        (Some(build), _) => format!("llama.cpp {build}"),
        (None, Some(v)) => format!("llama.cpp {v}"),
        (None, None) => format!("llama.cpp (unversioned build {})", libllama.display()),
    };
    let loaded = Loaded { _libs: libs, api, info: Library { path: libllama, version }, layout };
    // SAFETY: plain FFI on the library just resolved; either callback counts
    // error lines and takes no user data.
    unsafe { (loaded.api.llama_log_set)(Some(if keeps_log() { shown } else { quiet }), std::ptr::null_mut()) };
    // SAFETY: registry queries and the loader, on the library just resolved.
    unsafe {
        if (loaded.api.ggml_backend_dev_count)() == 0 {
            let path = CString::new(dir.to_string_lossy().as_bytes()).map_err(|_| "a NUL in the library path".to_string())?;
            (loaded.api.ggml_backend_load_all_from_path)(path.as_ptr());
        }
    }
    Ok(loaded)
}

fn keeps_log() -> bool {
    std::env::var_os("SUPERFLUID_LLAMA_LOG").is_some_and(|v| v == "1")
}

pub fn quiet_log() {
    if load().is_ok() && !keeps_log() {
        // SAFETY: plain FFI; the callback takes no user data.
        unsafe { (loaded().api.llama_log_set)(Some(quiet), std::ptr::null_mut()) };
    }
}

const LOG_ERROR: ggml_log_level = 4;
const LOG_CONT: ggml_log_level = 5;

static ERRORS: Mutex<(Vec<String>, bool)> = Mutex::new((Vec::new(), false));

thread_local! {
    /// The error lines llama.cpp has logged on this thread.
    static ERROR_LINES: Cell<u64> = const { Cell::new(0) };
}

/// The log callback that keeps the error lines and drops the rest.
unsafe extern "C" fn quiet(level: ggml_log_level, text: *const c_char, _user: *mut c_void) {
    if text.is_null() {
        return;
    }
    if level == LOG_ERROR {
        ERROR_LINES.with(|n| n.set(n.get() + 1));
    }
    let Ok(mut kept) = ERRORS.lock() else { return };
    let continues = level == LOG_CONT && kept.1;
    kept.1 = level == LOG_ERROR || continues;
    if !kept.1 {
        return;
    }
    // SAFETY: llama.cpp passes a NUL-terminated string that outlives the call.
    let line = unsafe { CStr::from_ptr(text) }.to_string_lossy();
    match kept.0.last_mut() {
        Some(last) if continues || !last.ends_with('\n') => last.push_str(&line),
        _ => kept.0.push(line.into_owned()),
    }
    if kept.0.len() > KEPT_LINES {
        kept.0.remove(0);
    }
}

/// The log callback under `SUPERFLUID_LLAMA_LOG=1`: every line to stderr, as
/// llama.cpp writes them itself, with the error lines counted as [`quiet`]
/// counts them.
unsafe extern "C" fn shown(level: ggml_log_level, text: *const c_char, _user: *mut c_void) {
    use std::io::Write;
    if text.is_null() {
        return;
    }
    if level == LOG_ERROR {
        ERROR_LINES.with(|n| n.set(n.get() + 1));
    }
    // SAFETY: llama.cpp passes a NUL-terminated string that outlives the call.
    let line = unsafe { CStr::from_ptr(text) };
    let _ = std::io::stderr().write_all(line.to_bytes());
}

const KEPT_LINES: usize = 8;

pub fn clear_errors() {
    if let Ok(mut kept) = ERRORS.lock() {
        *kept = (Vec::new(), false);
    }
}

pub fn last_error() -> String {
    last_errors(KEPT_LINES as u64)
}

/// The newest `n` of the error lines kept, joined.
fn last_errors(n: u64) -> String {
    let Ok(kept) = ERRORS.lock() else { return String::new() };
    let from = kept.0.len().saturating_sub(n.min(KEPT_LINES as u64) as usize);
    kept.0[from..].iter().map(|l| l.trim()).filter(|l| !l.is_empty()).collect::<Vec<_>>().join("; ")
}

/// How many error lines llama.cpp has logged on this thread. A backend whose
/// work is queued has no other way to say the device refused it: on Metal a
/// decode returns 0 with its command buffers only committed, and the refusal
/// is an error line from the call that waits for them, which is the read of
/// the step's rows. The count is the thread's own, so an error in another
/// context of the process is not this one's.
pub fn errors_logged() -> u64 {
    ERROR_LINES.with(Cell::get)
}

/// What llama.cpp said in the error lines this thread has logged since
/// `mark`, a value [`errors_logged`] returned; `None` when there were none.
/// The text is empty when the lines went to stderr and were not kept.
pub fn errors_since(mark: u64) -> Option<String> {
    let n = errors_logged().saturating_sub(mark);
    (n > 0).then(|| last_errors(n))
}

const RETURN_ROOM: usize = 1024;
const FILL: u8 = 0xAA;

#[repr(C)]
struct Returned([u8; RETURN_ROOM]);

/// Calls `getter` with [`RETURN_ROOM`] bytes of [`FILL`] as its result buffer.
/// The struct may be laid out differently from the one declared here, so the
/// call is made at the machine level, where a by-value struct of more than
/// two words is written through a caller-supplied pointer: a larger struct
/// still lands in room it was given, and a smaller one leaves the fill, not
/// uninitialized bytes, where the declared fields would be.
///
/// # Safety
/// `getter` is a C function that takes nothing and returns, by value, a
/// struct larger than two machine words and no larger than [`RETURN_ROOM`].
#[cfg(any(target_arch = "aarch64", all(target_arch = "x86_64", any(unix, windows))))]
unsafe fn returned(getter: *const ()) -> Returned {
    let mut room = Returned([FILL; RETURN_ROOM]);
    let out = room.0.as_mut_ptr();
    // SAFETY: per the caller's contract the getter writes at most
    // RETURN_ROOM bytes through the indirect-result register (x8 on AArch64,
    // rdi on x86-64 System V, rcx on x86-64 Windows, whose callee also owns
    // the 32 bytes above its return address) and clobbers no more than a C
    // call may; the stack is call-aligned on entry to an asm block without
    // `nostack`.
    unsafe {
        #[cfg(target_arch = "aarch64")]
        std::arch::asm!("blr {f}", f = in(reg) getter, inout("x8") out => _, clobber_abi("C"));
        #[cfg(all(target_arch = "x86_64", unix))]
        std::arch::asm!("call {f}", f = in(reg) getter, inout("rdi") out => _, clobber_abi("C"));
        #[cfg(all(target_arch = "x86_64", windows))]
        std::arch::asm!("sub rsp, 32", "call {f}", "add rsp, 32", f = in(reg) getter, inout("rcx") out => _, clobber_abi("C"));
    }
    room
}

#[cfg(not(any(target_arch = "aarch64", all(target_arch = "x86_64", any(unix, windows)))))]
compile_error!("superfluid: the llama.cpp adapter reads llama.cpp's parameter defaults on AArch64 and x86-64 only");

/// How the library lays out `llama_context_params`: as the builds up to b11479
/// do, with the field b11480 inserted, with the one b12191 added after it, with
/// the one b13576 added after that, or with those b13733 and then b13758 added
/// before it. Told from the defaults the library returns, read at the declared
/// offsets of each layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContextLayout {
    V1,
    V2,
    V3,
    V4,
    V5,
    V6,
}

macro_rules! field {
    ($bytes:expr, $s:ty, $f:ident, $t:ty) => {{
        let at = std::mem::offset_of!($s, $f);
        <$t>::from_ne_bytes($bytes[at..at + std::mem::size_of::<$t>()].try_into().expect("a field's bytes")) as i64
    }};
}

/// The context defaults a tested build returns, read as the layout `$s` places them.
macro_rules! context_fields {
    ($c:expr, $s:ty) => {
        [
            ("llama_context_params.n_ctx", field!($c, $s, n_ctx, u32), 512),
            ("llama_context_params.n_batch", field!($c, $s, n_batch, u32), 2048),
            ("llama_context_params.n_ubatch", field!($c, $s, n_ubatch, u32), 512),
            ("llama_context_params.n_seq_max", field!($c, $s, n_seq_max, u32), 1),
            ("llama_context_params.rope_scaling_type", field!($c, $s, rope_scaling_type, i32), -1),
            ("llama_context_params.pooling_type", field!($c, $s, pooling_type, i32), -1),
            ("llama_context_params.attention_type", field!($c, $s, attention_type, i32), -1),
            ("llama_context_params.cb_eval", field!($c, $s, cb_eval, usize), 0),
            ("llama_context_params.type_k", field!($c, $s, type_k, i32), 1),
            ("llama_context_params.type_v", field!($c, $s, type_v, i32), 1),
            ("llama_context_params.abort_callback", field!($c, $s, abort_callback, usize), 0),
            ("llama_context_params.embeddings", field!($c, $s, embeddings, u8), 0),
            ("llama_context_params.offload_kqv", field!($c, $s, offload_kqv, u8), 1),
            ("llama_context_params.samplers", field!($c, $s, samplers, usize), 0),
            ("llama_context_params.n_samplers", field!($c, $s, n_samplers, usize), 0),
            ("llama_context_params.ctx_other", field!($c, $s, ctx_other, usize), 0),
        ]
    };
}

fn wrong_fields(fields: &[(&str, i64, i64)]) -> Vec<String> {
    fields
        .iter()
        .filter(|(_, got, tested)| got != tested)
        .map(|(name, got, tested)| format!("{name} defaults to {got} where a tested build's is {tested}"))
        .collect()
}

/// The layout the context defaults fit, else what is wrong with them read as
/// the first layout, which is where a build older than all of them shows itself.
fn context_layout_of(context: &[u8]) -> Result<ContextLayout, String> {
    let v1: [(&str, i64, i64); 16] = context_fields!(context, llama_context_params);
    let as_v1 = wrong_fields(&v1);
    if as_v1.is_empty() {
        return Ok(ContextLayout::V1);
    }
    let v2: [(&str, i64, i64); 16] = context_fields!(context, llama_context_params_v2);
    if wrong_fields(&v2).is_empty() {
        return Ok(ContextLayout::V2);
    }
    let v3: [(&str, i64, i64); 16] = context_fields!(context, llama_context_params_v3);
    if wrong_fields(&v3).is_empty() {
        return Ok(ContextLayout::V3);
    }
    let v4: [(&str, i64, i64); 16] = context_fields!(context, llama_context_params_v4);
    if wrong_fields(&v4).is_empty() {
        return Ok(ContextLayout::V4);
    }
    let v5: [(&str, i64, i64); 16] = context_fields!(context, llama_context_params_v5);
    if wrong_fields(&v5).is_empty() {
        return Ok(ContextLayout::V5);
    }
    let v6: [(&str, i64, i64); 16] = context_fields!(context, llama_context_params_v6);
    if wrong_fields(&v6).is_empty() {
        return Ok(ContextLayout::V6);
    }
    Err(as_v1.join("; "))
}

fn model_layout_differs(model: &[u8]) -> Option<String> {
    let m = model;
    let fields: [(&str, i64, i64); 6] = [
        ("llama_model_params.devices", field!(m, llama_model_params, devices, usize), 0),
        ("llama_model_params.split_mode", field!(m, llama_model_params, split_mode, i32), 1),
        ("llama_model_params.main_gpu", field!(m, llama_model_params, main_gpu, i32), 0),
        ("llama_model_params.progress_callback", field!(m, llama_model_params, progress_callback, usize), 0),
        ("llama_model_params.kv_overrides", field!(m, llama_model_params, kv_overrides, usize), 0),
        ("llama_model_params.vocab_only", field!(m, llama_model_params, vocab_only, u8), 0),
    ];
    let wrong = wrong_fields(&fields);
    (!wrong.is_empty()).then(|| wrong.join("; "))
}

/// What is wrong with both parameter structs' defaults, when the context fits
/// no layout or the model params moved.
#[cfg(test)]
fn layout_differs(context: &[u8], model: &[u8]) -> Option<String> {
    let mut wrong: Vec<String> = context_layout_of(context).err().into_iter().collect();
    wrong.extend(model_layout_differs(model));
    (!wrong.is_empty()).then(|| wrong.join("; "))
}

/// Which getter wrote past the struct its layout declares, as [`returned`]'s
/// fill shows: a struct of the declared size leaves every byte past it as filled.
fn longer_than_declared(context: &Returned, layout: ContextLayout, model: &Returned) -> Option<&'static str> {
    let context_size = match layout {
        ContextLayout::V1 => std::mem::size_of::<llama_context_params>(),
        ContextLayout::V2 => std::mem::size_of::<llama_context_params_v2>(),
        ContextLayout::V3 => std::mem::size_of::<llama_context_params_v3>(),
        ContextLayout::V4 => std::mem::size_of::<llama_context_params_v4>(),
        ContextLayout::V5 => std::mem::size_of::<llama_context_params_v5>(),
        ContextLayout::V6 => std::mem::size_of::<llama_context_params_v6>(),
    };
    let past = |r: &Returned, size: usize| r.0[size..].iter().any(|&b| b != FILL);
    if past(context, context_size) {
        Some("llama_context_params")
    } else if past(model, std::mem::size_of::<llama_model_params>()) {
        Some("llama_model_params")
    } else {
        None
    }
}

/// The layout of the library loaded (see [`load`]).
pub fn context_layout() -> ContextLayout {
    loaded().layout
}

fn manifest_version(lib_dir: &Path) -> Option<String> {
    let text = std::fs::read_to_string(lib_dir.join("..").join("runtime.json")).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    (v["id"] == "llamacpp").then(|| v["version"].as_str().map(str::to_string)).flatten()
}

fn loaded() -> &'static Loaded {
    match LOADED.get() {
        Some(Ok(l)) => l,
        _ => panic!("llama.cpp is not loaded: an entry point skipped sys::load()"),
    }
}

/// # Safety
/// `p` is null or a NUL-terminated string that outlives the call.
pub unsafe fn text(p: *const c_char) -> String {
    if p.is_null() {
        return String::new();
    }
    // SAFETY: per the caller's contract.
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_lines_are_counted_on_the_thread_that_logged_them() {
        let log = |callback: ggml_log_callback, level, text: &CStr| {
            // SAFETY: a NUL-terminated string that outlives the call, and no user data.
            unsafe { callback.unwrap()(level, text.as_ptr(), std::ptr::null_mut()) }
        };
        let mark = errors_logged();
        assert_eq!(errors_since(mark), None);
        log(Some(quiet), 2, c"llama_context: n_ctx = 4096\n");
        log(Some(quiet), 3, c"decode: failed to find a memory slot for batch of size 512\n");
        assert_eq!(errors_logged(), mark, "only error lines count");
        log(Some(quiet), LOG_ERROR, c"ggml_metal_synchronize: error: command buffer 0 failed with status 5\n");
        log(Some(quiet), LOG_ERROR, c"error: Insufficient Memory");
        log(Some(quiet), LOG_CONT, c" (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)\n");
        assert_eq!(errors_logged(), mark + 2, "a continued line is the line it continues");
        assert!(errors_since(mark).is_some());
        log(Some(shown), LOG_ERROR, c"");
        assert_eq!(errors_logged(), mark + 3, "a line that is shown is counted as one that is kept");
        let elsewhere = std::thread::spawn(move || {
            let mark = errors_logged();
            log(Some(quiet), LOG_ERROR, c"llama_decode: failed to decode, ret = -3\n");
            errors_logged() - mark
        });
        assert_eq!(elsewhere.join().unwrap(), 1);
        assert_eq!(errors_logged(), mark + 3, "another thread's errors are not this one's");
    }

    #[test]
    fn the_structs_have_the_headers_layout() {
        assert_eq!(std::mem::size_of::<llama_batch>(), 56);
        assert_eq!(std::mem::size_of::<gguf_init_params>(), 16);
        assert_eq!(std::mem::size_of::<llama_model_params>(), 80);
        assert_eq!(std::mem::size_of::<llama_context_params>(), 160);
        assert_eq!(std::mem::offset_of!(llama_model_params, devices), 0);
        assert_eq!(std::mem::offset_of!(llama_model_params, tensor_buft_overrides), 8);
        assert_eq!(std::mem::offset_of!(llama_model_params, n_gpu_layers), 16);
        assert_eq!(std::mem::offset_of!(llama_model_params, split_mode), 20);
        assert_eq!(std::mem::offset_of!(llama_model_params, load_mode), 24);
        assert_eq!(std::mem::offset_of!(llama_model_params, lazy_mode), 28);
        assert_eq!(std::mem::offset_of!(llama_model_params, main_gpu), 32);
        assert_eq!(std::mem::offset_of!(llama_model_params, tensor_split), 40);
        assert_eq!(std::mem::offset_of!(llama_model_params, progress_callback), 48);
        assert_eq!(std::mem::offset_of!(llama_model_params, progress_callback_user_data), 56);
        assert_eq!(std::mem::offset_of!(llama_model_params, kv_overrides), 64);
        assert_eq!(std::mem::offset_of!(llama_model_params, vocab_only), 72);
        assert_eq!(std::mem::offset_of!(llama_model_params, check_tensors), 73);
        assert_eq!(std::mem::offset_of!(llama_model_params, use_extra_bufts), 74);
        assert_eq!(std::mem::offset_of!(llama_model_params, no_host), 75);
        assert_eq!(std::mem::offset_of!(llama_model_params, no_alloc), 76);
        assert_eq!(std::mem::offset_of!(llama_model_params, load_mtp), 77);
        assert_eq!(std::mem::offset_of!(llama_context_params, n_ctx), 0);
        assert_eq!(std::mem::offset_of!(llama_context_params, n_batch), 4);
        assert_eq!(std::mem::offset_of!(llama_context_params, n_ubatch), 8);
        assert_eq!(std::mem::offset_of!(llama_context_params, n_seq_max), 12);
        assert_eq!(std::mem::offset_of!(llama_context_params, n_rs_seq), 16);
        assert_eq!(std::mem::offset_of!(llama_context_params, n_outputs_max), 20);
        assert_eq!(std::mem::offset_of!(llama_context_params, n_outputs_max_per_seq), 24);
        assert_eq!(std::mem::offset_of!(llama_context_params, n_threads), 28);
        assert_eq!(std::mem::offset_of!(llama_context_params, n_threads_batch), 32);
        assert_eq!(std::mem::offset_of!(llama_context_params, ctx_type), 36);
        assert_eq!(std::mem::offset_of!(llama_context_params, rope_scaling_type), 40);
        assert_eq!(std::mem::offset_of!(llama_context_params, pooling_type), 44);
        assert_eq!(std::mem::offset_of!(llama_context_params, attention_type), 48);
        assert_eq!(std::mem::offset_of!(llama_context_params, flash_attn_type), 52);
        assert_eq!(std::mem::offset_of!(llama_context_params, rope_freq_base), 56);
        assert_eq!(std::mem::offset_of!(llama_context_params, rope_freq_scale), 60);
        assert_eq!(std::mem::offset_of!(llama_context_params, yarn_ext_factor), 64);
        assert_eq!(std::mem::offset_of!(llama_context_params, yarn_attn_factor), 68);
        assert_eq!(std::mem::offset_of!(llama_context_params, yarn_beta_fast), 72);
        assert_eq!(std::mem::offset_of!(llama_context_params, yarn_beta_slow), 76);
        assert_eq!(std::mem::offset_of!(llama_context_params, yarn_orig_ctx), 80);
        assert_eq!(std::mem::offset_of!(llama_context_params, defrag_thold), 84);
        assert_eq!(std::mem::offset_of!(llama_context_params, cb_eval), 88);
        assert_eq!(std::mem::offset_of!(llama_context_params, cb_eval_user_data), 96);
        assert_eq!(std::mem::offset_of!(llama_context_params, type_k), 104);
        assert_eq!(std::mem::offset_of!(llama_context_params, type_v), 108);
        assert_eq!(std::mem::offset_of!(llama_context_params, abort_callback), 112);
        assert_eq!(std::mem::offset_of!(llama_context_params, abort_callback_data), 120);
        assert_eq!(std::mem::offset_of!(llama_context_params, embeddings), 128);
        assert_eq!(std::mem::offset_of!(llama_context_params, offload_kqv), 129);
        assert_eq!(std::mem::offset_of!(llama_context_params, no_perf), 130);
        assert_eq!(std::mem::offset_of!(llama_context_params, op_offload), 131);
        assert_eq!(std::mem::offset_of!(llama_context_params, swa_full), 132);
        assert_eq!(std::mem::offset_of!(llama_context_params, kv_unified), 133);
        assert_eq!(std::mem::offset_of!(llama_context_params, samplers), 136);
        assert_eq!(std::mem::offset_of!(llama_context_params, n_samplers), 144);
        assert_eq!(std::mem::offset_of!(llama_context_params, ctx_other), 152);
        // b11642's layout, as offsetof on its include/llama.h gives: moe_cache_size sits
        // between type_v and the abort callback. The defaults cannot tell that order (all
        // three are zero), so it is pinned here.
        assert_eq!(std::mem::offset_of!(llama_context_params_v2, type_v), 108);
        assert_eq!(std::mem::offset_of!(llama_context_params_v2, moe_cache_size), 112);
        assert_eq!(std::mem::offset_of!(llama_context_params_v2, abort_callback), 120);
        assert_eq!(std::mem::offset_of!(llama_context_params_v2, abort_callback_data), 128);
        assert_eq!(std::mem::offset_of!(llama_context_params_v2, embeddings), 136);
        assert_eq!(std::mem::offset_of!(llama_context_params_v2, offload_kqv), 137);
        assert_eq!(std::mem::offset_of!(llama_context_params_v2, no_perf), 138);
        assert_eq!(std::mem::offset_of!(llama_context_params_v2, op_offload), 139);
        assert_eq!(std::mem::offset_of!(llama_context_params_v2, swa_full), 140);
        assert_eq!(std::mem::offset_of!(llama_context_params_v2, kv_unified), 141);
        assert_eq!(std::mem::offset_of!(llama_context_params_v2, samplers), 144);
        assert_eq!(std::mem::offset_of!(llama_context_params_v2, n_samplers), 152);
        assert_eq!(std::mem::offset_of!(llama_context_params_v2, ctx_other), 160);
        // b12191's layout, as offsetof on its include/llama.h gives: moe_cache_cpu_share, a
        // float, follows moe_cache_size, and the abort callback is aligned past it. The
        // defaults cannot tell the float from the padding (both zero), so it is pinned here.
        assert_eq!(std::mem::offset_of!(llama_context_params_v3, defrag_thold), 84);
        assert_eq!(std::mem::offset_of!(llama_context_params_v3, cb_eval), 88);
        assert_eq!(std::mem::offset_of!(llama_context_params_v3, moe_cache_size), 112);
        assert_eq!(std::mem::offset_of!(llama_context_params_v3, moe_cache_cpu_share), 120);
        assert_eq!(std::mem::offset_of!(llama_context_params_v3, abort_callback), 128);
        assert_eq!(std::mem::offset_of!(llama_context_params_v3, abort_callback_data), 136);
        assert_eq!(std::mem::offset_of!(llama_context_params_v3, embeddings), 144);
        assert_eq!(std::mem::offset_of!(llama_context_params_v3, offload_kqv), 145);
        assert_eq!(std::mem::offset_of!(llama_context_params_v3, no_perf), 146);
        assert_eq!(std::mem::offset_of!(llama_context_params_v3, op_offload), 147);
        assert_eq!(std::mem::offset_of!(llama_context_params_v3, swa_full), 148);
        assert_eq!(std::mem::offset_of!(llama_context_params_v3, kv_unified), 149);
        assert_eq!(std::mem::offset_of!(llama_context_params_v3, samplers), 152);
        assert_eq!(std::mem::offset_of!(llama_context_params_v3, n_samplers), 160);
        assert_eq!(std::mem::offset_of!(llama_context_params_v3, ctx_other), 168);
        // b13576's layout, as offsetof on its include/llama.h gives: kv_offload_dir, a
        // pointer, sits between moe_cache_cpu_share and the abort callback. The defaults
        // cannot tell that order (all are zero), so it is pinned here.
        // Four bytes of padding follow yarn_orig_ctx, where defrag_thold was.
        assert_eq!(std::mem::offset_of!(llama_context_params_v4, yarn_orig_ctx), 80);
        assert_eq!(std::mem::offset_of!(llama_context_params_v4, cb_eval), 88);
        assert_eq!(std::mem::offset_of!(llama_context_params_v4, moe_cache_size), 112);
        assert_eq!(std::mem::offset_of!(llama_context_params_v4, moe_cache_cpu_share), 120);
        assert_eq!(std::mem::offset_of!(llama_context_params_v4, kv_offload_dir), 128);
        assert_eq!(std::mem::offset_of!(llama_context_params_v4, abort_callback), 136);
        assert_eq!(std::mem::offset_of!(llama_context_params_v4, abort_callback_data), 144);
        assert_eq!(std::mem::offset_of!(llama_context_params_v4, embeddings), 152);
        assert_eq!(std::mem::offset_of!(llama_context_params_v4, offload_kqv), 153);
        assert_eq!(std::mem::offset_of!(llama_context_params_v4, no_perf), 154);
        assert_eq!(std::mem::offset_of!(llama_context_params_v4, op_offload), 155);
        assert_eq!(std::mem::offset_of!(llama_context_params_v4, swa_full), 156);
        assert_eq!(std::mem::offset_of!(llama_context_params_v4, kv_unified), 157);
        assert_eq!(std::mem::offset_of!(llama_context_params_v4, samplers), 160);
        assert_eq!(std::mem::offset_of!(llama_context_params_v4, n_samplers), 168);
        assert_eq!(std::mem::offset_of!(llama_context_params_v4, ctx_other), 176);
        // b13733's layout, as offsetof on its include/llama.h gives: type_act, a third
        // four-byte enum after type_v, and four bytes of padding before moe_cache_size.
        assert_eq!(std::mem::offset_of!(llama_context_params_v5, type_k), 104);
        assert_eq!(std::mem::offset_of!(llama_context_params_v5, type_v), 108);
        assert_eq!(std::mem::offset_of!(llama_context_params_v5, type_act), 112);
        assert_eq!(std::mem::offset_of!(llama_context_params_v5, moe_cache_size), 120);
        assert_eq!(std::mem::offset_of!(llama_context_params_v5, moe_cache_cpu_share), 128);
        assert_eq!(std::mem::offset_of!(llama_context_params_v5, kv_offload_dir), 136);
        assert_eq!(std::mem::offset_of!(llama_context_params_v5, abort_callback), 144);
        assert_eq!(std::mem::offset_of!(llama_context_params_v5, abort_callback_data), 152);
        assert_eq!(std::mem::offset_of!(llama_context_params_v5, embeddings), 160);
        assert_eq!(std::mem::offset_of!(llama_context_params_v5, offload_kqv), 161);
        assert_eq!(std::mem::offset_of!(llama_context_params_v5, no_perf), 162);
        assert_eq!(std::mem::offset_of!(llama_context_params_v5, op_offload), 163);
        assert_eq!(std::mem::offset_of!(llama_context_params_v5, swa_full), 164);
        assert_eq!(std::mem::offset_of!(llama_context_params_v5, kv_unified), 165);
        assert_eq!(std::mem::offset_of!(llama_context_params_v5, samplers), 168);
        assert_eq!(std::mem::offset_of!(llama_context_params_v5, n_samplers), 176);
        assert_eq!(std::mem::offset_of!(llama_context_params_v5, ctx_other), 184);
        // b13758's layout, likewise: moe_cache_host_size between moe_cache_cpu_share and
        // kv_offload_dir. The defaults cannot tell that order (all are zero), so it is
        // pinned here.
        assert_eq!(std::mem::offset_of!(llama_context_params_v6, type_act), 112);
        assert_eq!(std::mem::offset_of!(llama_context_params_v6, moe_cache_size), 120);
        assert_eq!(std::mem::offset_of!(llama_context_params_v6, moe_cache_cpu_share), 128);
        assert_eq!(std::mem::offset_of!(llama_context_params_v6, moe_cache_host_size), 136);
        assert_eq!(std::mem::offset_of!(llama_context_params_v6, kv_offload_dir), 144);
        assert_eq!(std::mem::offset_of!(llama_context_params_v6, abort_callback), 152);
        assert_eq!(std::mem::offset_of!(llama_context_params_v6, abort_callback_data), 160);
        assert_eq!(std::mem::offset_of!(llama_context_params_v6, embeddings), 168);
        assert_eq!(std::mem::offset_of!(llama_context_params_v6, offload_kqv), 169);
        assert_eq!(std::mem::offset_of!(llama_context_params_v6, no_perf), 170);
        assert_eq!(std::mem::offset_of!(llama_context_params_v6, op_offload), 171);
        assert_eq!(std::mem::offset_of!(llama_context_params_v6, swa_full), 172);
        assert_eq!(std::mem::offset_of!(llama_context_params_v6, kv_unified), 173);
        assert_eq!(std::mem::offset_of!(llama_context_params_v6, samplers), 176);
        assert_eq!(std::mem::offset_of!(llama_context_params_v6, n_samplers), 184);
        assert_eq!(std::mem::offset_of!(llama_context_params_v6, ctx_other), 192);
        assert_eq!(std::mem::offset_of!(llama_batch, n_tokens), 0);
        assert_eq!(std::mem::offset_of!(llama_batch, token), 8);
        assert_eq!(std::mem::offset_of!(llama_batch, embd), 16);
        assert_eq!(std::mem::offset_of!(llama_batch, pos), 24);
        assert_eq!(std::mem::offset_of!(llama_batch, n_seq_id), 32);
        assert_eq!(std::mem::offset_of!(llama_batch, seq_id), 40);
        assert_eq!(std::mem::offset_of!(llama_batch, logits), 48);
        assert_eq!(std::mem::offset_of!(gguf_init_params, no_alloc), 0);
        assert_eq!(std::mem::offset_of!(gguf_init_params, ctx), 8);
    }

    fn bytes_of<T: Copy>(v: &T) -> Vec<u8> {
        let mut room = vec![0xAAu8; RETURN_ROOM];
        // SAFETY: `v` is a plain C struct, read as its own bytes.
        let own = unsafe { std::slice::from_raw_parts(v as *const T as *const u8, std::mem::size_of::<T>()) };
        room[..own.len()].copy_from_slice(own);
        room
    }

    fn tested_defaults() -> (llama_context_params, llama_model_params) {
        // SAFETY: all-zero is a valid value of both structs (null pointers,
        // `None` callbacks, false, 0).
        let (mut c, mut m): (llama_context_params, llama_model_params) = unsafe { (std::mem::zeroed(), std::mem::zeroed()) };
        c.n_ctx = 512;
        c.n_batch = 2048;
        c.n_ubatch = 512;
        c.n_seq_max = 1;
        c.n_threads = 4;
        c.n_threads_batch = 4;
        c.rope_scaling_type = -1;
        c.pooling_type = -1;
        c.attention_type = -1;
        c.flash_attn_type = -1;
        c.defrag_thold = -1.0;
        c.type_k = 1;
        c.type_v = 1;
        c.offload_kqv = true;
        c.no_perf = true;
        c.op_offload = true;
        c.swa_full = true;
        m.n_gpu_layers = -1;
        m.split_mode = 1;
        (c, m)
    }

    #[test]
    fn the_layout_a_library_uses_is_told_from_its_defaults() {
        let (c, m) = tested_defaults();
        let (context, model) = (bytes_of(&c), bytes_of(&m));
        assert_eq!(context_layout_of(&context), Ok(ContextLayout::V1));
        assert_eq!(model_layout_differs(&model), None);
        // b11480 on: the same defaults with moe_cache_size (0) after type_v.
        let at = std::mem::offset_of!(llama_context_params_v2, moe_cache_size);
        let mut b11480 = context.clone();
        b11480.splice(at..at, [0u8; 8]);
        b11480.truncate(RETURN_ROOM);
        assert_eq!(context_layout_of(&b11480), Ok(ContextLayout::V2));
        assert_eq!(std::mem::size_of::<llama_context_params_v2>(), std::mem::size_of::<llama_context_params>() + 8);
        // b12191 on: moe_cache_cpu_share (0.0) and its padding after moe_cache_size.
        let at = std::mem::offset_of!(llama_context_params_v3, moe_cache_cpu_share);
        let mut b12191 = b11480.clone();
        b12191.splice(at..at, [0u8; 8]);
        b12191.truncate(RETURN_ROOM);
        assert_eq!(context_layout_of(&b12191), Ok(ContextLayout::V3));
        assert_eq!(std::mem::size_of::<llama_context_params_v3>(), std::mem::size_of::<llama_context_params_v2>() + 8);
        // b13576 on: kv_offload_dir (null) after moe_cache_cpu_share.
        let at = std::mem::offset_of!(llama_context_params_v4, kv_offload_dir);
        let mut b13576 = b12191.clone();
        b13576.splice(at..at, [0u8; 8]);
        b13576.truncate(RETURN_ROOM);
        assert_eq!(context_layout_of(&b13576), Ok(ContextLayout::V4));
        assert_eq!(std::mem::size_of::<llama_context_params_v4>(), std::mem::size_of::<llama_context_params_v3>() + 8);
        // b13733 on: type_act (F32, which is 0) and its padding after type_v.
        let at = std::mem::offset_of!(llama_context_params_v5, type_act);
        let mut b13733 = b13576.clone();
        b13733.splice(at..at, [0u8; 8]);
        b13733.truncate(RETURN_ROOM);
        assert_eq!(context_layout_of(&b13733), Ok(ContextLayout::V5));
        assert_eq!(std::mem::size_of::<llama_context_params_v5>(), std::mem::size_of::<llama_context_params_v4>() + 8);
        // b13758 on: moe_cache_host_size (0) after moe_cache_cpu_share.
        let at = std::mem::offset_of!(llama_context_params_v6, moe_cache_host_size);
        let mut b13758 = b13733.clone();
        b13758.splice(at..at, [0u8; 8]);
        b13758.truncate(RETURN_ROOM);
        assert_eq!(context_layout_of(&b13758), Ok(ContextLayout::V6));
        assert_eq!(std::mem::size_of::<llama_context_params_v6>(), std::mem::size_of::<llama_context_params_v5>() + 8);
        // What b12202 showed read as v1: the bools land where v1 has n_samplers.
        let as_v1: [(&str, i64, i64); 16] = context_fields!(&b12191, llama_context_params);
        assert!(wrong_fields(&as_v1).iter().any(|w| w.starts_with("llama_context_params.offload_kqv defaults to 0")), "{as_v1:?}");
        assert!(wrong_fields(&as_v1).iter().any(|w| w.starts_with("llama_context_params.n_samplers defaults to 4311810304")), "{as_v1:?}");
        // A build that fits none is told by the first layout's reading, as before.
        let at = std::mem::offset_of!(llama_context_params, n_rs_seq);
        let mut older = context.clone();
        older.drain(at..at + 12);
        older.extend_from_slice(&[0xAA; 12]);
        let why = context_layout_of(&older).unwrap_err();
        assert!(why.contains("llama_context_params.") && why.contains("where a tested build's is"), "{why}");
        // A v1 image read as v2 misplaces offload_kqv and samplers: what b11642 showed read as v1.
        let as_v2: [(&str, i64, i64); 16] = context_fields!(&context, llama_context_params_v2);
        assert!(wrong_fields(&as_v2).iter().any(|w| w.starts_with("llama_context_params.samplers") || w.starts_with("llama_context_params.offload_kqv")), "{as_v2:?}");
    }

    #[test]
    fn a_library_with_other_struct_layouts_is_told_by_its_defaults() {
        let (c, m) = tested_defaults();
        let (context, model) = (bytes_of(&c), bytes_of(&m));
        assert_eq!(layout_differs(&context, &model), None);

        let at = std::mem::offset_of!(llama_context_params, n_rs_seq);
        let mut older = context.clone();
        older.drain(at..at + 12);
        older.extend_from_slice(&[0xAA; 12]);
        let why = layout_differs(&older, &model).expect("an older layout is not the declared one");
        assert!(why.contains("llama_context_params.") && why.contains("where a tested build's is"), "{why}");

        let at = std::mem::offset_of!(llama_model_params, split_mode);
        let mut newer = model.clone();
        newer.splice(at..at, [7u8, 0, 0, 0]);
        newer.truncate(RETURN_ROOM);
        let why = layout_differs(&context, &newer).expect("a newer layout is not the declared one");
        assert!(why.contains("llama_model_params.split_mode defaults to 7"), "{why}");
    }

    #[test]
    fn a_library_whose_struct_grew_at_the_end_is_refused() {
        let (c, m) = tested_defaults();
        let room = |bytes: Vec<u8>| Returned(bytes.try_into().expect("the room's size"));
        let (context, model) = (bytes_of(&c), bytes_of(&m));
        assert_eq!(longer_than_declared(&room(context.clone()), ContextLayout::V1, &room(model.clone())), None);
        // A field appended with a zero default: every default the layouts are told
        // by stays put, so only the bytes past the struct show it.
        let mut grown = context.clone();
        let end = std::mem::size_of::<llama_context_params>();
        grown[end..end + 8].fill(0);
        assert_eq!(context_layout_of(&grown), Ok(ContextLayout::V1));
        assert_eq!(longer_than_declared(&room(grown), ContextLayout::V1, &room(model.clone())), Some("llama_context_params"));
        let mut grown = model.clone();
        let end = std::mem::size_of::<llama_model_params>();
        grown[end] = 0;
        assert_eq!(model_layout_differs(&grown), None);
        assert_eq!(longer_than_declared(&room(context), ContextLayout::V1, &room(grown)), Some("llama_model_params"));
    }

    #[test]
    fn the_tested_build_is_laid_out_as_declared() {
        if std::env::var_os("SUPERFLUID_LLAMA_LIB").is_none() {
            eprintln!("SKIP: set SUPERFLUID_LLAMA_LIB to a tested llama.cpp");
            return;
        }
        let lib = load().expect("the tested llama.cpp loads");
        // SAFETY: the two getters of the library just loaded.
        let (context, model) = unsafe {
            (returned(loaded().api.llama_context_default_params as *const ()), returned(loaded().api.llama_model_default_params as *const ()))
        };
        assert_eq!(layout_differs(&context.0, &model.0), None, "{}", lib.version);
        let layout = context_layout();
        assert_eq!(longer_than_declared(&context, layout, &model), None, "the getter wrote past its struct, or the room was not the fill");
        eprintln!("{}: context params laid out as {layout:?}", lib.version);
        // SAFETY: the library is loaded; the getter of its own layout is the one called,
        // and a later layout's struct is read into the v1 names this test checks.
        let (c, m) = unsafe {
            // The fields the layouts share, as v1 names them.
            macro_rules! as_v1 {
                ($v:ident) => {{
                    let mut c: llama_context_params = std::mem::zeroed();
                    c.n_ctx = $v.n_ctx;
                    c.n_batch = $v.n_batch;
                    c.n_ubatch = $v.n_ubatch;
                    c.n_seq_max = $v.n_seq_max;
                    c.type_k = $v.type_k;
                    c.type_v = $v.type_v;
                    c.cb_eval = $v.cb_eval;
                    c.abort_callback = $v.abort_callback;
                    c.samplers = $v.samplers;
                    c.ctx_other = $v.ctx_other;
                    c.n_threads = $v.n_threads;
                    c.flash_attn_type = $v.flash_attn_type;
                    c.offload_kqv = $v.offload_kqv;
                    c.no_perf = $v.no_perf;
                    c.op_offload = $v.op_offload;
                    c.swa_full = $v.swa_full;
                    c.kv_unified = $v.kv_unified;
                    c
                }};
            }
            let c = match layout {
                ContextLayout::V1 => llama_context_default_params(),
                ContextLayout::V2 => {
                    let v2 = llama_context_default_params_v2();
                    assert_eq!(v2.moe_cache_size, 0, "b11480's field, off by default");
                    as_v1!(v2)
                }
                ContextLayout::V3 => {
                    let v3 = llama_context_default_params_v3();
                    assert_eq!(v3.moe_cache_size, 0, "b11480's field, off by default");
                    assert_eq!(v3.moe_cache_cpu_share, 0.0, "b12191's field, none by default");
                    as_v1!(v3)
                }
                ContextLayout::V4 => {
                    let v4 = llama_context_default_params_v4();
                    assert_eq!(v4.moe_cache_size, 0, "b11480's field, off by default");
                    assert_eq!(v4.moe_cache_cpu_share, 0.0, "b12191's field, none by default");
                    assert!(v4.kv_offload_dir.is_null(), "b13576's field, off by default");
                    as_v1!(v4)
                }
                ContextLayout::V5 => {
                    let v5 = llama_context_default_params_v5();
                    assert_eq!(v5.moe_cache_size, 0, "b11480's field, off by default");
                    assert_eq!(v5.moe_cache_cpu_share, 0.0, "b12191's field, none by default");
                    assert!(v5.kv_offload_dir.is_null(), "b13576's field, off by default");
                    assert_eq!(v5.type_act, GGML_TYPE_F32, "b13733's field, F32 by default");
                    as_v1!(v5)
                }
                ContextLayout::V6 => {
                    let v6 = llama_context_default_params_v6();
                    assert_eq!(v6.moe_cache_size, 0, "b11480's field, off by default");
                    assert_eq!(v6.moe_cache_cpu_share, 0.0, "b12191's field, none by default");
                    assert!(v6.kv_offload_dir.is_null(), "b13576's field, off by default");
                    assert_eq!(v6.type_act, GGML_TYPE_F32, "b13733's field, F32 by default");
                    assert_eq!(v6.moe_cache_host_size, 0, "b13758's field, off by default");
                    as_v1!(v6)
                }
            };
            (c, llama_model_default_params())
        };
        assert_eq!((c.n_ctx, c.n_batch, c.n_ubatch, c.n_seq_max, c.type_k, c.type_v), (512, 2048, 512, 1, 1, 1));
        assert!(c.cb_eval.is_none() && c.abort_callback.is_none() && c.samplers.is_null() && c.ctx_other.is_null());
        assert!(m.devices.is_null() && m.kv_overrides.is_null() && !m.vocab_only);
        eprintln!(
            "defaults: n_threads {} flash_attn {} n_gpu_layers {} split {} bools {:?}",
            c.n_threads,
            c.flash_attn_type,
            m.n_gpu_layers,
            m.split_mode,
            (c.embeddings, c.offload_kqv, c.no_perf, c.op_offload, c.swa_full, c.kv_unified)
        );
    }

    #[test]
    fn an_empty_home_is_no_home() {
        let os = |s: &str| Some(std::ffi::OsString::from(s));
        assert_eq!(runtime_home(os("/srv/superfluid"), os("/home/u")), Some(PathBuf::from("/srv/superfluid")));
        assert_eq!(runtime_home(os(""), os("/home/u")), Some(PathBuf::from("/home/u/.superfluid")));
        assert_eq!(runtime_home(os(""), os("")), None);
    }

    #[test]
    fn a_named_directory_without_llama_cpp_says_so() {
        let dir = std::env::temp_dir().join(format!("superfluid-llama-sys-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(libllama_in(&dir).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
