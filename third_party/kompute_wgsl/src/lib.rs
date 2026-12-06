use std::ffi::{c_char, CString};
use std::slice;

use naga::back::spv as spv_out;
use naga::back::wgsl;
use naga::back::{pipeline_constants, PipelineConstants};
use naga::front::spv;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{AddressSpace, ResourceBinding, ScalarKind, StorageAccess, TypeInner};

fn write_error(err: &str, err_buf: *mut c_char, err_buf_len: usize) {
    if err_buf.is_null() || err_buf_len == 0 {
        return;
    }
    let bytes = err.as_bytes();
    let copy_len = bytes.len().min(err_buf_len - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), err_buf as *mut u8, copy_len);
        *err_buf.add(copy_len) = 0;
    }
}

fn finish_module_to_wgsl(
    mut module: naga::Module,
    push_binding: u32,
    spec_ids: *const u32,
    spec_words: *const u32,
    spec_count: usize,
    out_has_push: *mut u8,
) -> Result<String, String> {
    let mut has_push = false;
    for (_, var) in module.global_variables.iter_mut() {
        match &mut var.space {
            AddressSpace::Immediate => {
                has_push = true;
                var.space = AddressSpace::Uniform;
                var.binding = Some(ResourceBinding {
                    group: 0,
                    binding: push_binding,
                });
            }
            AddressSpace::Storage { access } => {
                if *access == StorageAccess::STORE {
                    *access = StorageAccess::LOAD | StorageAccess::STORE;
                }
            }
            _ => {}
        }
    }
    if !out_has_push.is_null() {
        unsafe {
            *out_has_push = if has_push { 1 } else { 0 };
        }
    }

    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    let info = validator
        .validate(&module)
        .map_err(|e| format!("Naga validate failed: {e:?}"))?;

    if spec_count > 0 && !spec_ids.is_null() && !spec_words.is_null() && !module.overrides.is_empty() {
        let ids = unsafe { slice::from_raw_parts(spec_ids, spec_count) };
        let words = unsafe { slice::from_raw_parts(spec_words, spec_count) };

        let mut constants: PipelineConstants = PipelineConstants::new();
        for (idx, &spec_id) in ids.iter().enumerate() {
            let word = words[idx];
            if let Some((_, ov)) = module.overrides.iter().find(|(_, o)| o.id == Some(spec_id as u16)) {
                let value = match module.types[ov.ty].inner {
                    TypeInner::Scalar(scalar) => match scalar.kind {
                        ScalarKind::Float => f32::from_bits(word) as f64,
                        ScalarKind::Sint => (word as i32) as f64,
                        ScalarKind::Uint => word as f64,
                        ScalarKind::Bool => {
                            if word != 0 {
                                1.0
                            } else {
                                0.0
                            }
                        }
                        _ => word as f64,
                    },
                    _ => f32::from_bits(word) as f64,
                };
                let key = ov
                    .name
                    .clone()
                    .unwrap_or_else(|| spec_id.to_string());
                if ov.id.is_some() {
                    constants.insert(spec_id.to_string(), value);
                } else {
                    constants.insert(key, value);
                }
            }
        }

        if !constants.is_empty() {
            let (processed_mod, processed_info) =
                pipeline_constants::process_overrides(&module, &info, None, &constants)
                    .map_err(|e| format!("Override evaluation failed: {e}"))?;
            return wgsl::write_string(&processed_mod, &processed_info, wgsl::WriterFlags::empty())
                .map_err(|e| format!("WGSL write failed: {e}"));
        }
    }

    wgsl::write_string(&module, &info, wgsl::WriterFlags::empty())
        .map_err(|e| format!("WGSL write failed: {e}"))
}

#[no_mangle]
pub extern "C" fn kp_spirv_to_wgsl(
    spirv_words: *const u32,
    word_count: usize,
    push_binding: u32,
    spec_ids: *const u32,
    spec_words: *const u32,
    spec_count: usize,
    out_has_push: *mut u8,
    err_buf: *mut c_char,
    err_buf_len: usize,
) -> *mut c_char {
    if spirv_words.is_null() || word_count == 0 {
        write_error("empty SPIR-V input", err_buf, err_buf_len);
        return std::ptr::null_mut();
    }
    let words = unsafe { slice::from_raw_parts(spirv_words, word_count) };
    let bytes: &[u8] = unsafe {
        slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * std::mem::size_of::<u32>())
    };

    let options = spv::Options {
        adjust_coordinate_space: false,
        strict_capabilities: false,
        block_ctx_dump_prefix: None,
    };

    let module = match spv::parse_u8_slice(bytes, &options) {
        Ok(m) => m,
        Err(e) => {
            write_error(&format!("SPIR-V parse failed: {e}"), err_buf, err_buf_len);
            return std::ptr::null_mut();
        }
    };

    match finish_module_to_wgsl(module, push_binding, spec_ids, spec_words, spec_count, out_has_push) {
        Ok(wgsl_str) => match CString::new(wgsl_str) {
            Ok(cstr) => cstr.into_raw(),
            Err(e) => {
                write_error(&format!("CString failed: {e}"), err_buf, err_buf_len);
                std::ptr::null_mut()
            }
        },
        Err(e) => {
            write_error(&e, err_buf, err_buf_len);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn kp_glsl_to_wgsl(
    glsl_src: *const c_char,
    push_binding: u32,
    out_has_push: *mut u8,
    err_buf: *mut c_char,
    err_buf_len: usize,
) -> *mut c_char {
    if glsl_src.is_null() {
        write_error("null GLSL source", err_buf, err_buf_len);
        return std::ptr::null_mut();
    }
    let src = match unsafe { std::ffi::CStr::from_ptr(glsl_src) }.to_str() {
        Ok(s) => s,
        Err(e) => {
            write_error(&format!("invalid UTF-8 GLSL: {e}"), err_buf, err_buf_len);
            return std::ptr::null_mut();
        }
    };

    let mut parser = naga::front::glsl::Frontend::default();
    let opts = naga::front::glsl::Options::from(naga::ShaderStage::Compute);
    let module = match parser.parse(&opts, src) {
        Ok(m) => m,
        Err(e) => {
            write_error(&format!("GLSL parse failed: {e:?}"), err_buf, err_buf_len);
            return std::ptr::null_mut();
        }
    };

    match finish_module_to_wgsl(module, push_binding, std::ptr::null(), std::ptr::null(), 0, out_has_push) {
        Ok(wgsl_str) => match CString::new(wgsl_str) {
            Ok(cstr) => cstr.into_raw(),
            Err(e) => {
                write_error(&format!("CString failed: {e}"), err_buf, err_buf_len);
                std::ptr::null_mut()
            }
        },
        Err(e) => {
            write_error(&e, err_buf, err_buf_len);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn kp_wgsl_free(ptr: *mut c_char) {
    if !ptr.is_null() {
        unsafe {
            let _ = CString::from_raw(ptr);
        }
    }
}

#[no_mangle]
pub extern "C" fn kp_glsl_to_spirv(
    glsl_src: *const c_char,
    out_words: *mut *mut u32,
    out_word_count: *mut usize,
    err_buf: *mut c_char,
    err_buf_len: usize,
) -> i32 {
    if glsl_src.is_null() || out_words.is_null() || out_word_count.is_null() {
        write_error("invalid null argument", err_buf, err_buf_len);
        return 0;
    }
    let src = match unsafe { std::ffi::CStr::from_ptr(glsl_src) }.to_str() {
        Ok(s) => s,
        Err(e) => {
            write_error(&format!("invalid UTF-8 GLSL: {e}"), err_buf, err_buf_len);
            return 0;
        }
    };

    let mut parser = naga::front::glsl::Frontend::default();
    let opts = naga::front::glsl::Options::from(naga::ShaderStage::Compute);
    let module = match parser.parse(&opts, src) {
        Ok(m) => m,
        Err(e) => {
            write_error(&format!("GLSL parse failed: {e:?}"), err_buf, err_buf_len);
            return 0;
        }
    };

    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::IMMEDIATES);
    let info = match validator.validate(&module) {
        Ok(i) => i,
        Err(e) => {
            write_error(&format!("Naga validate failed: {e:?}"), err_buf, err_buf_len);
            return 0;
        }
    };

    let spv_opts = spv_out::Options {
        lang_version: (1, 3),
        flags: spv_out::WriterFlags::empty(),
        ..Default::default()
    };
    let words = match spv_out::write_vec(&module, &info, &spv_opts, None) {
        Ok(w) => w,
        Err(e) => {
            write_error(&format!("SPIR-V write failed: {e:?}"), err_buf, err_buf_len);
            return 0;
        }
    };

    let len = words.len();
    let mut boxed = words.into_boxed_slice();
    let ptr = boxed.as_mut_ptr();
    std::mem::forget(boxed);
    unsafe {
        *out_words = ptr;
        *out_word_count = len;
    }
    1
}

#[no_mangle]
pub extern "C" fn kp_spirv_free(words: *mut u32, word_count: usize) {
    if !words.is_null() && word_count > 0 {
        unsafe {
            let _ = Box::from_raw(std::ptr::slice_from_raw_parts_mut(words, word_count));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;

    #[test]
    fn test_glsl_spirv_wgsl_push_and_storage() {
        let glsl = CString::new(
            "#version 450\nlayout(push_constant) uniform PC { float k; } pc;\nlayout(local_size_x = 1) in;\nlayout(set = 0, binding = 0) buffer Out { float outv[]; };\nvoid main() { outv[0] = pc.k; }\n",
        )
        .unwrap();
        let mut words: *mut u32 = std::ptr::null_mut();
        let mut word_count: usize = 0;
        let mut err = [0 as c_char; 512];
        assert_eq!(
            kp_glsl_to_spirv(glsl.as_ptr(), &mut words, &mut word_count, err.as_mut_ptr(), err.len()),
            1
        );
        let mut has_push: u8 = 0;
        let wgsl_ptr = kp_spirv_to_wgsl(
            words,
            word_count,
            31,
            std::ptr::null(),
            std::ptr::null(),
            0,
            &mut has_push,
            err.as_mut_ptr(),
            err.len(),
        );
        kp_spirv_free(words, word_count);
        assert!(!wgsl_ptr.is_null());
        assert_eq!(has_push, 1);
        let wgsl = unsafe { CStr::from_ptr(wgsl_ptr) }.to_str().unwrap().to_owned();
        kp_wgsl_free(wgsl_ptr);
        assert!(wgsl.contains("@binding(31)"));
        assert!(wgsl.contains("var<uniform>"));
        assert!(wgsl.contains("read_write"));
    }

    #[test]
    fn test_spirv_spec_constants_lowering() {
        const SPEC_SPV: [u32; 276] = [
            0x7230203, 0x10000, 0x8000b, 0x24, 0x0, 0x20011, 0x1, 0x6000b, 0x1, 0x4c534c47, 0x6474732e,
            0x3035342e, 0x0, 0x3000e, 0x0, 0x1, 0x6000f, 0x5, 0x4, 0x6e69616d, 0x0, 0xb, 0x60010,
            0x4, 0x11, 0x1, 0x1, 0x1, 0x30003, 0x2, 0x1c2, 0x40005, 0x4, 0x6e69616d, 0x0, 0x40005,
            0x8, 0x65646e69, 0x78, 0x80005, 0xb, 0x475f6c67, 0x61626f6c, 0x766e496c, 0x7461636f,
            0x496e6f69, 0x44, 0x30005, 0x12, 0x61, 0x40006, 0x12, 0x0, 0x6170, 0x30005, 0x14, 0x0,
            0x40005, 0x18, 0x656e4f63, 0x0, 0x30005, 0x1c, 0x62, 0x40006, 0x1c, 0x0, 0x6270, 0x30005,
            0x1e, 0x0, 0x40005, 0x20, 0x6f775463, 0x0, 0x40047, 0xb, 0xb, 0x1c, 0x40047, 0x11, 0x6,
            0x4, 0x30047, 0x12, 0x3, 0x50048, 0x12, 0x0, 0x23, 0x0, 0x40047, 0x14, 0x21, 0x0, 0x40047,
            0x14, 0x22, 0x0, 0x40047, 0x18, 0x1, 0x0, 0x40047, 0x1b, 0x6, 0x4, 0x30047, 0x1c, 0x3,
            0x50048, 0x1c, 0x0, 0x23, 0x0, 0x40047, 0x1e, 0x21, 0x1, 0x40047, 0x1e, 0x22, 0x0, 0x40047,
            0x20, 0x1, 0x1, 0x40047, 0x23, 0xb, 0x19, 0x20013, 0x2, 0x30021, 0x3, 0x2, 0x40015, 0x6,
            0x20, 0x0, 0x40020, 0x7, 0x7, 0x6, 0x40017, 0x9, 0x6, 0x3, 0x40020, 0xa, 0x1, 0x9,
            0x4003b, 0xa, 0xb, 0x1, 0x4002b, 0x6, 0xc, 0x0, 0x40020, 0xd, 0x1, 0x6, 0x30016, 0x10,
            0x20, 0x3001d, 0x11, 0x10, 0x3001e, 0x12, 0x11, 0x40020, 0x13, 0x2, 0x12, 0x4003b, 0x13,
            0x14, 0x2, 0x40015, 0x15, 0x20, 0x1, 0x4002b, 0x15, 0x16, 0x0, 0x40032, 0x10, 0x18,
            0x3f800000, 0x40020, 0x19, 0x2, 0x10, 0x3001d, 0x1b, 0x10, 0x3001e, 0x1c, 0x1b, 0x40020,
            0x1d, 0x2, 0x1c, 0x4003b, 0x1d, 0x1e, 0x2, 0x40032, 0x10, 0x20, 0x3f800000, 0x4002b, 0x6,
            0x22, 0x1, 0x6002c, 0x9, 0x23, 0x22, 0x22, 0x22, 0x50036, 0x2, 0x4, 0x0, 0x3, 0x200f8,
            0x5, 0x4003b, 0x7, 0x8, 0x7, 0x50041, 0xd, 0xe, 0xb, 0xc, 0x4003d, 0x6, 0xf, 0xe,
            0x3003e, 0x8, 0xf, 0x4003d, 0x6, 0x17, 0x8, 0x60041, 0x19, 0x1a, 0x14, 0x16, 0x17,
            0x3003e, 0x1a, 0x18, 0x4003d, 0x6, 0x1f, 0x8, 0x60041, 0x19, 0x21, 0x1e, 0x16, 0x1f,
            0x3003e, 0x21, 0x20, 0x100fd, 0x10038,
        ];
        let spec_ids = [0u32, 1u32];
        let spec_words = [5.0f32.to_bits(), 0.3f32.to_bits()];
        let mut has_push: u8 = 1;
        let mut err = [0 as c_char; 512];
        let wgsl_ptr = kp_spirv_to_wgsl(
            SPEC_SPV.as_ptr(),
            SPEC_SPV.len(),
            31,
            spec_ids.as_ptr(),
            spec_words.as_ptr(),
            spec_ids.len(),
            &mut has_push,
            err.as_mut_ptr(),
            err.len(),
        );
        assert!(!wgsl_ptr.is_null(), "err={}", unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy());
        assert_eq!(has_push, 0);
        let wgsl = unsafe { CStr::from_ptr(wgsl_ptr) }.to_str().unwrap().to_owned();
        kp_wgsl_free(wgsl_ptr);
        assert!(wgsl.contains("5f") || wgsl.contains("5.0"), "wgsl:\n{wgsl}");
        assert!(wgsl.contains("0.3"), "wgsl:\n{wgsl}");
    }
}
