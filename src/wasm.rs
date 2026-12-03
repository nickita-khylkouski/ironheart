//! Zero-dependency WebAssembly FFI exports for running IronHeart v4 directly inside Chrome.
//!
//! Build with:
//! `cargo build --target wasm32-unknown-unknown --lib --release --no-default-features`

use std::alloc::{alloc, dealloc, Layout};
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

/// Evaluate a UTF-8 JSON `EvalRequest` at `(ptr, len)` and store the UTF-8 JSON `EvalResponse`.
/// Returns the byte length of the response; fetch its pointer via `ironheart_result_ptr()`.
#[unsafe(no_mangle)]
pub extern "C" fn ironheart_eval(ptr: *const u8, len: usize) -> usize {
    let bytes = if ptr.is_null() || len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(ptr, len) }
    };
    let input = std::str::from_utf8(bytes).unwrap_or("");
    let output = crate::api::evaluate_json(input).into_bytes();
    let out_len = output.len();
    LAST_RESULT.with(|cell| {
        *cell.borrow_mut() = output;
    });
    out_len
}

/// Evaluate an optimal PlayOK moon choice (`-26` vs `+26`) from a UTF-8 JSON
/// `MoonChoiceRequest` at `(ptr, len)`; result via the shared result buffer.
#[unsafe(no_mangle)]
pub extern "C" fn ironheart_eval_moon_choice(ptr: *const u8, len: usize) -> usize {
    let bytes = if ptr.is_null() || len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(ptr, len) }
    };
    let input = std::str::from_utf8(bytes).unwrap_or("");
    let output = crate::api::evaluate_moon_choice_json(input).into_bytes();
    let out_len = output.len();
    LAST_RESULT.with(|cell| {
        *cell.borrow_mut() = output;
    });
    out_len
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
