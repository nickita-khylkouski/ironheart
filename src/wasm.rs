//! Zero-dependency WebAssembly FFI exports for running IronHeart v4 directly inside Chrome.
//!
//! Build with:
//! `cargo build --target wasm32-unknown-unknown --lib --release --no-default-features`
//!
//! This module deliberately uses raw C-ABI exports instead of `wasm-bindgen`:
//! the browser extension (`extension/background.js`) instantiates the module
//! with an empty import object (`WebAssembly.instantiate(bytes, {})`), so no
//! JS glue / imports may be required. The neural loaders therefore mirror the
//! existing `ironheart_eval` pattern: host JS writes bytes via
//! `ironheart_alloc`, calls a loader, and reads the JSON result back via
//! `ironheart_result_ptr()` / `ironheart_result_len()`.
//!
//! Neural model hot-loading: JS may optionally fetch
//! `models/belief.ihbn`, `models/play.ihbn` and `models/pass.ihbn` and hand
//! the bytes to `load_belief_model` / `load_play_model` / `load_pass_model`
//! (also exported with the `ironheart_` prefix). Each validates the bytes via
//! the canonical loaders in `crate::api` and stores the model in the shared
//! registry used by `GrandmasterBot`. `loaded_models_json` reports which
//! models are live. With no models loaded, evaluations are unchanged.

use std::alloc::{Layout, alloc, dealloc};
use std::cell::RefCell;
use std::slice;

thread_local! {
    static LAST_RESULT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// Allocate `len` bytes in WASM linear memory for host JS to write UTF-8 request JSON.
#[unsafe(no_mangle)]
pub extern "C" fn ironheart_alloc(len: usize) -> *mut u8 {
    let layout = Layout::from_size_align(len.max(1), 1).expect("valid layout");
    unsafe { alloc(layout) }
}

/// Free a buffer previously allocated by `ironheart_alloc`.
#[unsafe(no_mangle)]
pub extern "C" fn ironheart_free(ptr: *mut u8, len: usize) {
    if ptr.is_null() {
        return;
    }
    let layout = Layout::from_size_align(len.max(1), 1).expect("valid layout");
    unsafe { dealloc(ptr, layout) }
}

fn store_result(output: Vec<u8>) -> usize {
    let out_len = output.len();
    LAST_RESULT.with(|cell| {
        *cell.borrow_mut() = output;
    });
    out_len
}

// SAFETY (caller contract): `ptr` points to `len` readable bytes owned by
// host JS for the lifetime of the returned slice.
fn bytes_at<'a>(ptr: *const u8, len: usize) -> &'a [u8] {
    if ptr.is_null() || len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(ptr, len) }
    }
}

/// Escape a string for embedding inside a JSON string literal.
fn json_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn load_result(result: Result<String, String>) -> usize {
    match result {
        Ok(json) => store_result(json.into_bytes()),
        Err(e) => {
            store_result(format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape(&e)).into_bytes())
        }
    }
}

/// Evaluate a UTF-8 JSON `EvalRequest` at `(ptr, len)` and store the UTF-8 JSON `EvalResponse`.
/// Returns the byte length of the response; fetch its pointer via `ironheart_result_ptr()`.
#[unsafe(no_mangle)]
pub extern "C" fn ironheart_eval(ptr: *const u8, len: usize) -> usize {
    let input = std::str::from_utf8(bytes_at(ptr, len)).unwrap_or("");
    store_result(crate::api::evaluate_json(input).into_bytes())
}

/// Evaluate an optimal PlayOK moon choice (`-26` vs `+26`) from a UTF-8 JSON
/// `MoonChoiceRequest` at `(ptr, len)`; result via the shared result buffer.
#[unsafe(no_mangle)]
pub extern "C" fn ironheart_eval_moon_choice(ptr: *const u8, len: usize) -> usize {
    let input = std::str::from_utf8(bytes_at(ptr, len)).unwrap_or("");
    store_result(crate::api::evaluate_moon_choice_json(input).into_bytes())
}

/// Pointer to the UTF-8 JSON bytes produced by the most recent `ironheart_eval` call.
#[unsafe(no_mangle)]
pub extern "C" fn ironheart_result_ptr() -> *const u8 {
    LAST_RESULT.with(|cell| cell.borrow().as_ptr())
}

/// Byte length of the UTF-8 JSON bytes produced by the most recent `ironheart_eval` call.
#[unsafe(no_mangle)]
pub extern "C" fn ironheart_result_len() -> usize {
    LAST_RESULT.with(|cell| cell.borrow().len())
}

// ---------------------------------------------------------------------------
// Neural `.ihbn` model hot-loading.
//
// Each loader reads `len` raw `.ihbn` bytes at `ptr` (written by host JS via
// `ironheart_alloc`), validates + stores the model via `crate::api`, and
// leaves a JSON result (`{"ok":true,...}` or `{"ok":false,"error":...}`) in
// the shared result buffer. The spec-named exports are also aliased with the
// `ironheart_` prefix used by the rest of this module.
// ---------------------------------------------------------------------------

fn load_belief_model_impl(ptr: *const u8, len: usize) -> usize {
    load_result(crate::api::load_belief_model(bytes_at(ptr, len)))
}

fn load_play_model_impl(ptr: *const u8, len: usize) -> usize {
    load_result(crate::api::load_play_model(bytes_at(ptr, len)))
}

fn load_pass_model_impl(ptr: *const u8, len: usize) -> usize {
    load_result(crate::api::load_pass_model(bytes_at(ptr, len)))
}

fn loaded_models_json_impl() -> usize {
    store_result(crate::api::loaded_models_json().into_bytes())
}

/// Validate + hot-load a belief `.ihbn` model from `(ptr, len)` bytes.
#[unsafe(no_mangle)]
pub extern "C" fn load_belief_model(ptr: *const u8, len: usize) -> usize {
    load_belief_model_impl(ptr, len)
}

/// Alias of [`load_belief_model`] following this module's `ironheart_` prefix.
#[unsafe(no_mangle)]
pub extern "C" fn ironheart_load_belief_model(ptr: *const u8, len: usize) -> usize {
    load_belief_model_impl(ptr, len)
}

/// Validate + hot-load a play `.ihbn` model from `(ptr, len)` bytes.
#[unsafe(no_mangle)]
pub extern "C" fn load_play_model(ptr: *const u8, len: usize) -> usize {
    load_play_model_impl(ptr, len)
}

/// Alias of [`load_play_model`] following this module's `ironheart_` prefix.
#[unsafe(no_mangle)]
pub extern "C" fn ironheart_load_play_model(ptr: *const u8, len: usize) -> usize {
    load_play_model_impl(ptr, len)
}

/// Validate + hot-load a pass `.ihbn` model from `(ptr, len)` bytes.
#[unsafe(no_mangle)]
pub extern "C" fn load_pass_model(ptr: *const u8, len: usize) -> usize {
    load_pass_model_impl(ptr, len)
}

/// Alias of [`load_pass_model`] following this module's `ironheart_` prefix.
#[unsafe(no_mangle)]
pub extern "C" fn ironheart_load_pass_model(ptr: *const u8, len: usize) -> usize {
    load_pass_model_impl(ptr, len)
}

/// Store `{"belief":bool,"play":bool,"pass":bool}` for the loaded models in
/// the shared result buffer and return its byte length.
#[unsafe(no_mangle)]
pub extern "C" fn loaded_models_json() -> usize {
    loaded_models_json_impl()
}

/// Alias of [`loaded_models_json`] following this module's `ironheart_` prefix.
#[unsafe(no_mangle)]
pub extern "C" fn ironheart_loaded_models_json() -> usize {
    loaded_models_json_impl()
}

/// Unload all neural models; subsequent evaluations use heuristic/PIMC only.
#[unsafe(no_mangle)]
pub extern "C" fn ironheart_clear_loaded_models() -> usize {
    crate::api::clear_loaded_models();
    store_result(crate::api::loaded_models_json().into_bytes())
}
