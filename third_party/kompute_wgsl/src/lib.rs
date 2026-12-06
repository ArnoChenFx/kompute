use std::collections::HashMap;
use std::ffi::{c_char, CString};
use std::slice;

use naga::back::spv as spv_out;
use naga::back::wgsl;
use naga::back::{pipeline_constants, PipelineConstants};
use naga::front::spv;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{
    AddressSpace, ArraySize, BinaryOperator, Expression, Handle, Literal, ResourceBinding,
    Scalar, ScalarKind, Statement, StorageAccess, Type, TypeInner, VectorSize,
};

#[derive(Clone, Copy)]
enum SpvTypeKind {
    Bool,
    Sint,
    Uint,
    Float,
}

fn eval_spec_op(
    sub_op: u32,
    args: &[u32],
    res_ty: SpvTypeKind,
    arg_tys: &[SpvTypeKind],
) -> Option<(u32, bool)> {
    let as_bool = |w: u32| w != 0;
    let b_word = |b: bool| if b { 1u32 } else { 0u32 };
    let res_is_bool = matches!(res_ty, SpvTypeKind::Bool);
    match sub_op {
        // ConvertFToU / ConvertFToS / ConvertSToF / ConvertUToF / UConvert / SConvert / FConvert / Bitcast
        109 if !args.is_empty() => Some(((f32::from_bits(args[0]) as u32), false)),
        110 if !args.is_empty() => Some((((f32::from_bits(args[0]) as i32) as u32), false)),
        111 if !args.is_empty() => Some((((args[0] as i32) as f32).to_bits(), false)),
        112 if !args.is_empty() => Some(((args[0] as f32).to_bits(), false)),
        113 | 114 | 115 | 124 if !args.is_empty() => Some((args[0], res_is_bool)),
        // SNegate / FNegate
        126 if !args.is_empty() => Some(((-(args[0] as i32)) as u32, false)),
        127 if !args.is_empty() => Some(((-f32::from_bits(args[0])).to_bits(), false)),
        // IAdd / FAdd / ISub / FSub / IMul / FMul / UDiv / SDiv / FDiv / UMod / SRem / SMod
        128 if args.len() >= 2 => Some((args[0].wrapping_add(args[1]), false)),
        129 if args.len() >= 2 => Some(((f32::from_bits(args[0]) + f32::from_bits(args[1])).to_bits(), false)),
        130 if args.len() >= 2 => Some((args[0].wrapping_sub(args[1]), false)),
        131 if args.len() >= 2 => Some(((f32::from_bits(args[0]) - f32::from_bits(args[1])).to_bits(), false)),
        132 if args.len() >= 2 => Some((args[0].wrapping_mul(args[1]), false)),
        133 if args.len() >= 2 => Some(((f32::from_bits(args[0]) * f32::from_bits(args[1])).to_bits(), false)),
        134 if args.len() >= 2 && args[1] != 0 => Some((args[0] / args[1], false)),
        135 if args.len() >= 2 && (args[1] as i32) != 0 => Some((((args[0] as i32).wrapping_div(args[1] as i32)) as u32, false)),
        136 if args.len() >= 2 => Some(((f32::from_bits(args[0]) / f32::from_bits(args[1])).to_bits(), false)),
        137 if args.len() >= 2 && args[1] != 0 => Some((args[0] % args[1], false)),
        138 if args.len() >= 2 && (args[1] as i32) != 0 => Some((((args[0] as i32).wrapping_rem(args[1] as i32)) as u32, false)),
        139 if args.len() >= 2 && (args[1] as i32) != 0 => Some((((args[0] as i32).rem_euclid(args[1] as i32)) as u32, false)),
        // LogicalEqual / LogicalNotEqual / LogicalOr / LogicalAnd / LogicalNot
        164 if args.len() >= 2 => Some((b_word(as_bool(args[0]) == as_bool(args[1])), true)),
        165 if args.len() >= 2 => Some((b_word(as_bool(args[0]) != as_bool(args[1])), true)),
        166 if args.len() >= 2 => Some((b_word(as_bool(args[0]) || as_bool(args[1])), true)),
        167 if args.len() >= 2 => Some((b_word(as_bool(args[0]) && as_bool(args[1])), true)),
        168 if !args.is_empty() => Some((b_word(!as_bool(args[0])), true)),
        // Select
        169 if args.len() >= 3 => {
            let chosen = if as_bool(args[0]) { args[1] } else { args[2] };
            Some((chosen, res_is_bool))
        }
        // Integer comparisons
        170 if args.len() >= 2 => Some((b_word(args[0] == args[1]), true)),
        171 if args.len() >= 2 => Some((b_word(args[0] != args[1]), true)),
        172 if args.len() >= 2 => Some((b_word(args[0] > args[1]), true)),
        173 if args.len() >= 2 => Some((b_word((args[0] as i32) > (args[1] as i32)), true)),
        174 if args.len() >= 2 => Some((b_word(args[0] >= args[1]), true)),
        175 if args.len() >= 2 => Some((b_word((args[0] as i32) >= (args[1] as i32)), true)),
        176 if args.len() >= 2 => Some((b_word(args[0] < args[1]), true)),
        177 if args.len() >= 2 => Some((b_word((args[0] as i32) < (args[1] as i32)), true)),
        178 if args.len() >= 2 => Some((b_word(args[0] <= args[1]), true)),
        179 if args.len() >= 2 => Some((b_word((args[0] as i32) <= (args[1] as i32)), true)),
        // Float comparisons
        180 if args.len() >= 2 => Some((b_word(f32::from_bits(args[0]) == f32::from_bits(args[1])), true)),
        182 if args.len() >= 2 => Some((b_word(f32::from_bits(args[0]) != f32::from_bits(args[1])), true)),
        184 if args.len() >= 2 => Some((b_word(f32::from_bits(args[0]) < f32::from_bits(args[1])), true)),
        186 if args.len() >= 2 => Some((b_word(f32::from_bits(args[0]) > f32::from_bits(args[1])), true)),
        188 if args.len() >= 2 => Some((b_word(f32::from_bits(args[0]) <= f32::from_bits(args[1])), true)),
        190 if args.len() >= 2 => Some((b_word(f32::from_bits(args[0]) >= f32::from_bits(args[1])), true)),
        // Shifts & Bitwise
        194 if args.len() >= 2 => Some((args[0].wrapping_shr(args[1]), false)),
        195 if args.len() >= 2 => Some((((args[0] as i32).wrapping_shr(args[1])) as u32, false)),
        196 if args.len() >= 2 => Some((args[0].wrapping_shl(args[1]), false)),
        197 if args.len() >= 2 => Some((args[0] | args[1], res_is_bool)),
        198 if args.len() >= 2 => Some((args[0] ^ args[1], res_is_bool)),
        199 if args.len() >= 2 => Some((args[0] & args[1], res_is_bool)),
        200 if !args.is_empty() => Some((!args[0], false)),
        _ => {
            let _ = arg_tys;
            None
        }
    }
}

/// Folds OpSpecConstant / OpSpecConstantOp into OpConstant / OpConstantTrue / OpConstantFalse
/// when OpSpecConstantOp (opcode 52) is present, since naga spv-in does not support SpecConstantOp.
fn fold_spec_constant_ops(
    words: &[u32],
    spec_ids: *const u32,
    spec_words: *const u32,
    spec_count: usize,
) -> Option<Vec<u32>> {
    if words.len() < 5 || words[0] != 0x07230203 {
        return None;
    }

    let mut has_spec_op = false;
    let mut idx = 5usize;
    while idx < words.len() {
        let wc = (words[idx] >> 16) as usize;
        let op = words[idx] & 0xffff;
        if wc == 0 || idx + wc > words.len() {
            return None;
        }
        if op == 52 {
            has_spec_op = true;
            break;
        }
        idx += wc;
    }
    if !has_spec_op {
        return None;
    }

    let mut spec_override: HashMap<u32, u32> = HashMap::new();
    if spec_count > 0 && !spec_ids.is_null() && !spec_words.is_null() {
        let ids = unsafe { slice::from_raw_parts(spec_ids, spec_count) };
        let vals = unsafe { slice::from_raw_parts(spec_words, spec_count) };
        for (i, &sid) in ids.iter().enumerate() {
            spec_override.insert(sid, vals[i]);
        }
    }

    // Pass 1: collect SpecId decorations
    let mut spec_id_map: HashMap<u32, u32> = HashMap::new();
    idx = 5;
    while idx < words.len() {
        let wc = (words[idx] >> 16) as usize;
        let op = words[idx] & 0xffff;
        if op == 71 && wc >= 4 && words[idx + 2] == 1 {
            spec_id_map.insert(words[idx + 1], words[idx + 3]);
        }
        idx += wc;
    }

    // Pass 2: rewrite SpecConstant* and SpecConstantOp into OpConstant*
    let mut out = Vec::with_capacity(words.len());
    out.extend_from_slice(&words[..5]);

    let mut types: HashMap<u32, SpvTypeKind> = HashMap::new();
    let mut val_types: HashMap<u32, SpvTypeKind> = HashMap::new();
    let mut consts: HashMap<u32, u32> = HashMap::new();

    idx = 5;
    while idx < words.len() {
        let wc = (words[idx] >> 16) as usize;
        let op = words[idx] & 0xffff;
        match op {
            20 if wc >= 2 => {
                types.insert(words[idx + 1], SpvTypeKind::Bool);
                out.extend_from_slice(&words[idx..idx + wc]);
            }
            21 if wc >= 4 => {
                let kind = if words[idx + 3] != 0 {
                    SpvTypeKind::Sint
                } else {
                    SpvTypeKind::Uint
                };
                types.insert(words[idx + 1], kind);
                out.extend_from_slice(&words[idx..idx + wc]);
            }
            22 if wc >= 3 => {
                types.insert(words[idx + 1], SpvTypeKind::Float);
                out.extend_from_slice(&words[idx..idx + wc]);
            }
            41 if wc >= 3 => {
                consts.insert(words[idx + 2], 1);
                val_types.insert(words[idx + 2], SpvTypeKind::Bool);
                out.extend_from_slice(&words[idx..idx + wc]);
            }
            42 if wc >= 3 => {
                consts.insert(words[idx + 2], 0);
                val_types.insert(words[idx + 2], SpvTypeKind::Bool);
                out.extend_from_slice(&words[idx..idx + wc]);
            }
            43 if wc == 4 => {
                consts.insert(words[idx + 2], words[idx + 3]);
                if let Some(&tk) = types.get(&words[idx + 1]) {
                    val_types.insert(words[idx + 2], tk);
                }
                out.extend_from_slice(&words[idx..idx + wc]);
            }
            48 | 49 if wc >= 3 => {
                let ty = words[idx + 1];
                let id = words[idx + 2];
                let default_val = op == 48;
                let active = spec_id_map
                    .get(&id)
                    .and_then(|sid| spec_override.get(sid))
                    .map(|&w| w != 0)
                    .unwrap_or(default_val);
                let new_op = if active { 41u32 } else { 42u32 };
                out.push((3u32 << 16) | new_op);
                out.push(ty);
                out.push(id);
                consts.insert(id, if active { 1 } else { 0 });
                val_types.insert(id, SpvTypeKind::Bool);
            }
            50 if wc == 4 => {
                let ty = words[idx + 1];
                let id = words[idx + 2];
                let val = spec_id_map
                    .get(&id)
                    .and_then(|sid| spec_override.get(sid))
                    .copied()
                    .unwrap_or(words[idx + 3]);
                out.push((4u32 << 16) | 43u32);
                out.push(ty);
                out.push(id);
                out.push(val);
                consts.insert(id, val);
                if let Some(&tk) = types.get(&ty) {
                    val_types.insert(id, tk);
                }
            }
            52 if wc >= 4 => {
                let ty = words[idx + 1];
                let id = words[idx + 2];
                let sub_op = words[idx + 3];
                let operand_ids = &words[idx + 4..idx + wc];
                let mut arg_vals = Vec::with_capacity(operand_ids.len());
                let mut arg_tys = Vec::with_capacity(operand_ids.len());
                let mut ok = true;
                for &op_id in operand_ids {
                    if let Some(&v) = consts.get(&op_id) {
                        arg_vals.push(v);
                        arg_tys.push(val_types.get(&op_id).copied().unwrap_or(SpvTypeKind::Uint));
                    } else {
                        ok = false;
                        break;
                    }
                }
                let res_ty = types.get(&ty).copied().unwrap_or(SpvTypeKind::Uint);
                if ok {
                    if let Some((val, is_bool)) = eval_spec_op(sub_op, &arg_vals, res_ty, &arg_tys) {
                        if is_bool || matches!(res_ty, SpvTypeKind::Bool) {
                            let new_op = if val != 0 { 41u32 } else { 42u32 };
                            out.push((3u32 << 16) | new_op);
                            out.push(ty);
                            out.push(id);
                        } else {
                            out.push((4u32 << 16) | 43u32);
                            out.push(ty);
                            out.push(id);
                            out.push(val);
                        }
                        consts.insert(id, val);
                        val_types.insert(id, res_ty);
                    } else {
                        out.extend_from_slice(&words[idx..idx + wc]);
                    }
                } else {
                    out.extend_from_slice(&words[idx..idx + wc]);
                }
            }
            71 if wc >= 4 && words[idx + 2] == 1 => {
                // Strip Decoration::SpecId for specialized constants
            }
            _ => {
                out.extend_from_slice(&words[idx..idx + wc]);
            }
        }
        idx += wc;
    }

    Some(out)
}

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

fn ensure_type(module: &mut naga::Module, ty: Type) -> Handle<Type> {
    module.types.insert(ty, naga::Span::UNDEFINED)
}

fn map_h(remap: &HashMap<Handle<Expression>, Handle<Expression>>, h: Handle<Expression>) -> Handle<Expression> {
    remap.get(&h).copied().unwrap_or(h)
}

fn remap_expr_operands(expr: &mut Expression, remap: &HashMap<Handle<Expression>, Handle<Expression>>) {
    match expr {
        Expression::Access { base, index } => {
            *base = map_h(remap, *base);
            *index = map_h(remap, *index);
        }
        Expression::AccessIndex { base, .. } => *base = map_h(remap, *base),
        Expression::Splat { value, .. } => *value = map_h(remap, *value),
        Expression::Swizzle { vector, .. } => *vector = map_h(remap, *vector),
        Expression::Compose { components, .. } => {
            for c in components.iter_mut() {
                *c = map_h(remap, *c);
            }
        }
        Expression::Load { pointer } => *pointer = map_h(remap, *pointer),
        Expression::ImageSample {
            image,
            sampler,
            coordinate,
            array_index,
            depth_ref,
            level,
            ..
        } => {
            *image = map_h(remap, *image);
            *sampler = map_h(remap, *sampler);
            *coordinate = map_h(remap, *coordinate);
            if let Some(a) = array_index {
                *a = map_h(remap, *a);
            }
            if let Some(d) = depth_ref {
                *d = map_h(remap, *d);
            }
            match level {
                naga::SampleLevel::Exact(e) | naga::SampleLevel::Bias(e) => *e = map_h(remap, *e),
                naga::SampleLevel::Gradient { x, y } => {
                    *x = map_h(remap, *x);
                    *y = map_h(remap, *y);
                }
                _ => {}
            }
        }
        Expression::ImageLoad {
            image,
            coordinate,
            array_index,
            sample,
            level,
        } => {
            *image = map_h(remap, *image);
            *coordinate = map_h(remap, *coordinate);
            if let Some(a) = array_index {
                *a = map_h(remap, *a);
            }
            if let Some(s) = sample {
                *s = map_h(remap, *s);
            }
            if let Some(l) = level {
                *l = map_h(remap, *l);
            }
        }
        Expression::ImageQuery { image, query } => {
            *image = map_h(remap, *image);
            if let naga::ImageQuery::Size { level: Some(l) } = query {
                *l = map_h(remap, *l);
            }
        }
        Expression::Unary { expr: inner, .. } => *inner = map_h(remap, *inner),
        Expression::Binary { left, right, .. } => {
            *left = map_h(remap, *left);
            *right = map_h(remap, *right);
        }
        Expression::Select {
            condition,
            accept,
            reject,
        } => {
            *condition = map_h(remap, *condition);
            *accept = map_h(remap, *accept);
            *reject = map_h(remap, *reject);
        }
        Expression::Derivative { expr: inner, .. } => *inner = map_h(remap, *inner),
        Expression::Relational { argument, .. } => *argument = map_h(remap, *argument),
        Expression::Math {
            arg,
            arg1,
            arg2,
            arg3,
            ..
        } => {
            *arg = map_h(remap, *arg);
            if let Some(a) = arg1 {
                *a = map_h(remap, *a);
            }
            if let Some(a) = arg2 {
                *a = map_h(remap, *a);
            }
            if let Some(a) = arg3 {
                *a = map_h(remap, *a);
            }
        }
        Expression::As { expr: inner, .. } => *inner = map_h(remap, *inner),
        Expression::ArrayLength(arr) => *arr = map_h(remap, *arr),
        _ => {}
    }
}

fn rewrite_block_vec3_packed(
    block: &mut naga::Block,
    expressions: &mut naga::Arena<Expression>,
    remap: &HashMap<Handle<Expression>, Handle<Expression>>,
    emit_spans: &HashMap<Handle<Expression>, Vec<Handle<Expression>>>,
    packed_elem_arr: &HashMap<Handle<Expression>, Handle<Expression>>,
) {
    let old_stmts: Vec<Statement> = std::mem::replace(block, naga::Block::new()).to_vec();
    let mut new_stmts = Vec::with_capacity(old_stmts.len());

    let push_emit_handles = |out: &mut Vec<Statement>, hs: &[Handle<Expression>], exprs: &naga::Arena<Expression>| {
        let mut first: Option<Handle<Expression>> = None;
        let mut prev: Option<Handle<Expression>> = None;
        for &h in hs {
            if matches!(
                exprs[h],
                Expression::Literal(_)
                    | Expression::Constant(_)
                    | Expression::Override(_)
                    | Expression::ZeroValue(_)
                    | Expression::FunctionArgument(_)
                    | Expression::GlobalVariable(_)
                    | Expression::LocalVariable(_)
            ) {
                if let (Some(f), Some(l)) = (first, prev) {
                    out.push(Statement::Emit(naga::Range::new_from_bounds(f, l)));
                }
                first = None;
                prev = None;
                continue;
            }
            if let Some(p) = prev {
                if h.index() == p.index() + 1 {
                    prev = Some(h);
                } else {
                    if let Some(f) = first {
                        out.push(Statement::Emit(naga::Range::new_from_bounds(f, p)));
                    }
                    first = Some(h);
                    prev = Some(h);
                }
            } else {
                first = Some(h);
                prev = Some(h);
            }
        }
        if let (Some(f), Some(l)) = (first, prev) {
            out.push(Statement::Emit(naga::Range::new_from_bounds(f, l)));
        }
    };

    for mut stmt in old_stmts {
        match &mut stmt {
            Statement::Block(b) => {
                rewrite_block_vec3_packed(b, expressions, remap, emit_spans, packed_elem_arr);
                new_stmts.push(stmt);
            }
            Statement::If { condition, accept, reject } => {
                *condition = map_h(remap, *condition);
                rewrite_block_vec3_packed(accept, expressions, remap, emit_spans, packed_elem_arr);
                rewrite_block_vec3_packed(reject, expressions, remap, emit_spans, packed_elem_arr);
                new_stmts.push(stmt);
            }
            Statement::Switch { selector, cases } => {
                *selector = map_h(remap, *selector);
                for c in cases.iter_mut() {
                    rewrite_block_vec3_packed(&mut c.body, expressions, remap, emit_spans, packed_elem_arr);
                }
                new_stmts.push(stmt);
            }
            Statement::Loop { body, continuing, break_if } => {
                rewrite_block_vec3_packed(body, expressions, remap, emit_spans, packed_elem_arr);
                rewrite_block_vec3_packed(continuing, expressions, remap, emit_spans, packed_elem_arr);
                if let Some(b) = break_if {
                    *b = map_h(remap, *b);
                }
                new_stmts.push(stmt);
            }
            Statement::Emit(range) => {
                let mut to_emit = Vec::new();
                for old_h in range.clone() {
                    if let Some(hs) = emit_spans.get(&old_h) {
                        to_emit.extend_from_slice(hs);
                    } else if let Some(&new_h) = remap.get(&old_h) {
                        to_emit.push(new_h);
                    }
                }
                push_emit_handles(&mut new_stmts, &to_emit, expressions);
            }
            Statement::Store { pointer, value } if packed_elem_arr.contains_key(pointer) => {
                let old_ptr = *pointer;
                let elem_h = map_h(remap, old_ptr);
                let arr_ptr = map_h(remap, packed_elem_arr[&old_ptr]);
                let val_h = map_h(remap, *value);
                for c in 0..3u32 {
                    let c_lit = expressions.append(Expression::Literal(Literal::U32(c)), naga::Span::UNDEFINED);
                    let idx_h = expressions.append(
                        Expression::Binary {
                            op: BinaryOperator::Add,
                            left: elem_h,
                            right: c_lit,
                        },
                        naga::Span::UNDEFINED,
                    );
                    let dst_ptr = expressions.append(
                        Expression::Access {
                            base: arr_ptr,
                            index: idx_h,
                        },
                        naga::Span::UNDEFINED,
                    );
                    let comp_val = expressions.append(
                        Expression::AccessIndex {
                            base: val_h,
                            index: c,
                        },
                        naga::Span::UNDEFINED,
                    );
                    new_stmts.push(Statement::Emit(naga::Range::new_from_bounds(idx_h, comp_val)));
                    new_stmts.push(Statement::Store {
                        pointer: dst_ptr,
                        value: comp_val,
                    });
                }
            }
            Statement::Store { pointer, value } => {
                *pointer = map_h(remap, *pointer);
                *value = map_h(remap, *value);
                new_stmts.push(stmt);
            }
            Statement::Return { value } => {
                if let Some(v) = value {
                    *v = map_h(remap, *v);
                }
                new_stmts.push(stmt);
            }
            Statement::ImageStore { image, coordinate, array_index, value } => {
                *image = map_h(remap, *image);
                *coordinate = map_h(remap, *coordinate);
                if let Some(a) = array_index {
                    *a = map_h(remap, *a);
                }
                *value = map_h(remap, *value);
                new_stmts.push(stmt);
            }
            Statement::Atomic { pointer, value, result, fun } => {
                *pointer = map_h(remap, *pointer);
                *value = map_h(remap, *value);
                if let Some(r) = result {
                    *r = map_h(remap, *r);
                }
                if let naga::AtomicFunction::Exchange { compare: Some(cmp) } = fun {
                    *cmp = map_h(remap, *cmp);
                }
                new_stmts.push(stmt);
            }
            Statement::Call { arguments, result, .. } => {
                for a in arguments.iter_mut() {
                    *a = map_h(remap, *a);
                }
                if let Some(r) = result {
                    *r = map_h(remap, *r);
                }
                new_stmts.push(stmt);
            }
            _ => {
                new_stmts.push(stmt);
            }
        }
    }
    *block = naga::Block::from_vec(new_stmts);
}

fn rewrite_function_vec3_packed(
    func: &mut naga::Function,
    packed_arrays: &HashMap<Handle<Type>, (Handle<Type>, Scalar)>,
    packed_globals: &HashMap<Handle<naga::GlobalVariable>, Handle<Type>>,
    packed_struct_members: &HashMap<(Handle<Type>, u32), Handle<Type>>,
    global_types: &HashMap<Handle<naga::GlobalVariable>, Handle<Type>>,
) {
    let mut arr_ptrs: HashMap<Handle<Expression>, Handle<Type>> = HashMap::new();
    let mut elem_ptrs: HashMap<
        Handle<Expression>,
        (Handle<Expression>, Option<Handle<Expression>>, Option<u32>, Handle<Type>, Scalar),
    > = HashMap::new();
    let mut comp_ptrs: HashMap<
        Handle<Expression>,
        (Handle<Expression>, Option<Handle<Expression>>, Option<u32>),
    > = HashMap::new();
    let mut load_exprs: HashMap<Handle<Expression>, (Handle<Expression>, Handle<Type>)> = HashMap::new();

    for (h, expr) in func.expressions.iter() {
        match *expr {
            Expression::GlobalVariable(gv) => {
                if let Some(&old_arr_ty) = packed_globals.get(&gv) {
                    arr_ptrs.insert(h, old_arr_ty);
                }
            }
            Expression::AccessIndex { base, index } => {
                if let Expression::GlobalVariable(gv) = func.expressions[base] {
                    if let Some(&struct_ty) = global_types.get(&gv) {
                        if let Some(&old_arr_ty) = packed_struct_members.get(&(struct_ty, index)) {
                            arr_ptrs.insert(h, old_arr_ty);
                        }
                    }
                } else if let Some(&old_arr_ty) = arr_ptrs.get(&base) {
                    let (vec_ty, scalar) = packed_arrays[&old_arr_ty];
                    elem_ptrs.insert(h, (base, None, Some(index), vec_ty, scalar));
                } else if elem_ptrs.contains_key(&base) {
                    comp_ptrs.insert(h, (base, None, Some(index)));
                }
            }
            Expression::Access { base, index } => {
                if let Some(&old_arr_ty) = arr_ptrs.get(&base) {
                    let (vec_ty, scalar) = packed_arrays[&old_arr_ty];
                    elem_ptrs.insert(h, (base, Some(index), None, vec_ty, scalar));
                } else if elem_ptrs.contains_key(&base) {
                    comp_ptrs.insert(h, (base, Some(index), None));
                }
            }
            Expression::Load { pointer } => {
                if let Some(&(_, _, _, vec_ty, _)) = elem_ptrs.get(&pointer) {
                    load_exprs.insert(h, (pointer, vec_ty));
                }
            }
            _ => {}
        }
    }

    if elem_ptrs.is_empty() {
        return;
    }

    // Rebuild expressions strictly in topological handle order so no ForwardDependency can arise
    let old_exprs = std::mem::take(&mut func.expressions);
    let mut new_exprs = naga::Arena::new();
    let mut remap: HashMap<Handle<Expression>, Handle<Expression>> = HashMap::new();
    let mut emit_spans: HashMap<Handle<Expression>, Vec<Handle<Expression>>> = HashMap::new();
    let mut packed_elem_arr: HashMap<Handle<Expression>, Handle<Expression>> = HashMap::new();
    for (&elem_h, &(arr_h, _, _, _, _)) in &elem_ptrs {
        packed_elem_arr.insert(elem_h, arr_h);
    }

    for (old_h, expr_ref) in old_exprs.iter() {
        let mut expr = expr_ref.clone();
        if let Some(&(_, idx_dyn, idx_const, _, _)) = elem_ptrs.get(&old_h) {
            let mut emitted = Vec::new();
            let idx_u32 = if let Some(d) = idx_dyn {
                let cast_h = new_exprs.append(
                    Expression::As {
                        expr: map_h(&remap, d),
                        target: Scalar::U32,
                    },
                    naga::Span::UNDEFINED,
                );
                emitted.push(cast_h);
                cast_h
            } else {
                new_exprs.append(
                    Expression::Literal(Literal::U32(idx_const.unwrap_or(0))),
                    naga::Span::UNDEFINED,
                )
            };
            let lit3 = new_exprs.append(Expression::Literal(Literal::U32(3)), naga::Span::UNDEFINED);
            let mul_h = new_exprs.append(
                Expression::Binary {
                    op: BinaryOperator::Multiply,
                    left: idx_u32,
                    right: lit3,
                },
                naga::Span::UNDEFINED,
            );
            emitted.push(mul_h);
            remap.insert(old_h, mul_h);
            emit_spans.insert(old_h, emitted);
        } else if let Some(&(elem_h, comp_dyn, comp_const)) = comp_ptrs.get(&old_h) {
            let mut emitted = Vec::new();
            let arr_ptr = map_h(&remap, elem_ptrs[&elem_h].0);
            let new_elem_h = map_h(&remap, elem_h);
            let comp_u32 = if let Some(cd) = comp_dyn {
                let cast_h = new_exprs.append(
                    Expression::As {
                        expr: map_h(&remap, cd),
                        target: Scalar::U32,
                    },
                    naga::Span::UNDEFINED,
                );
                emitted.push(cast_h);
                cast_h
            } else {
                new_exprs.append(
                    Expression::Literal(Literal::U32(comp_const.unwrap_or(0))),
                    naga::Span::UNDEFINED,
                )
            };
            let sum_h = new_exprs.append(
                Expression::Binary {
                    op: BinaryOperator::Add,
                    left: new_elem_h,
                    right: comp_u32,
                },
                naga::Span::UNDEFINED,
            );
            let ptr_h = new_exprs.append(
                Expression::Access {
                    base: arr_ptr,
                    index: sum_h,
                },
                naga::Span::UNDEFINED,
            );
            emitted.push(sum_h);
            emitted.push(ptr_h);
            remap.insert(old_h, ptr_h);
            emit_spans.insert(old_h, emitted);
        } else if let Some(&(elem_h, vec_ty)) = load_exprs.get(&old_h) {
            let mut emitted = Vec::new();
            let arr_ptr = map_h(&remap, elem_ptrs[&elem_h].0);
            let new_elem_h = map_h(&remap, elem_h);
            let mut loaded = Vec::with_capacity(3);
            for c in 0..3u32 {
                let c_lit = new_exprs.append(Expression::Literal(Literal::U32(c)), naga::Span::UNDEFINED);
                let idx_h = new_exprs.append(
                    Expression::Binary {
                        op: BinaryOperator::Add,
                        left: new_elem_h,
                        right: c_lit,
                    },
                    naga::Span::UNDEFINED,
                );
                let ptr_h = new_exprs.append(
                    Expression::Access {
                        base: arr_ptr,
                        index: idx_h,
                    },
                    naga::Span::UNDEFINED,
                );
                let val_h = new_exprs.append(
                    Expression::Load { pointer: ptr_h },
                    naga::Span::UNDEFINED,
                );
                emitted.push(idx_h);
                emitted.push(ptr_h);
                emitted.push(val_h);
                loaded.push(val_h);
            }
            let comp_h = new_exprs.append(
                Expression::Compose {
                    ty: vec_ty,
                    components: loaded,
                },
                naga::Span::UNDEFINED,
            );
            emitted.push(comp_h);
            remap.insert(old_h, comp_h);
            emit_spans.insert(old_h, emitted);
        } else {
            remap_expr_operands(&mut expr, &remap);
            let new_h = new_exprs.append(expr, naga::Span::UNDEFINED);
            remap.insert(old_h, new_h);
        }
    }

    func.expressions = new_exprs;
    for (_, lv) in func.local_variables.iter_mut() {
        if let Some(init) = &mut lv.init {
            *init = map_h(&remap, *init);
        }
    }
    let old_named = std::mem::take(&mut func.named_expressions);
    for (k, v) in old_named {
        func.named_expressions.insert(map_h(&remap, k), v);
    }

    rewrite_block_vec3_packed(
        &mut func.body,
        &mut func.expressions,
        &remap,
        &emit_spans,
        &packed_elem_arr,
    );
}

/// Lower storage `array<vec3<T>>` with 12-byte stride (scalar layout) into tightly packed `array<T>`
/// so WebGPU WGSL matches C++ 12-byte Eigen::Vector3f arrays instead of 16-byte vec3 alignment.
fn lower_packed_vec3_storage_arrays(module: &mut naga::Module) {
    let mut packed_arrays: HashMap<Handle<Type>, (Handle<Type>, Scalar)> = HashMap::new();
    let mut packed_type_replacements: Vec<(Handle<Type>, ArraySize, Scalar)> = Vec::new();

    for (h, ty) in module.types.iter() {
        if let TypeInner::Array {
            base,
            size,
            stride: 12,
        } = ty.inner
        {
            if let TypeInner::Vector {
                size: VectorSize::Tri,
                scalar,
            } = module.types[base].inner
            {
                if scalar.width == 4 {
                    packed_arrays.insert(h, (base, scalar));
                    packed_type_replacements.push((h, size, scalar));
                }
            }
        }
    }

    if packed_arrays.is_empty() {
        return;
    }

    let mut global_types: HashMap<Handle<naga::GlobalVariable>, Handle<Type>> = HashMap::new();
    let mut packed_globals: HashMap<Handle<naga::GlobalVariable>, Handle<Type>> = HashMap::new();
    let mut packed_struct_members: HashMap<(Handle<Type>, u32), Handle<Type>> = HashMap::new();

    for (gv_h, gv) in module.global_variables.iter() {
        if !matches!(gv.space, AddressSpace::Storage { .. }) {
            continue;
        }
        global_types.insert(gv_h, gv.ty);
        if packed_arrays.contains_key(&gv.ty) {
            packed_globals.insert(gv_h, gv.ty);
        } else if let TypeInner::Struct { ref members, .. } = module.types[gv.ty].inner {
            for (m_idx, m) in members.iter().enumerate() {
                if packed_arrays.contains_key(&m.ty) {
                    packed_struct_members.insert((gv.ty, m_idx as u32), m.ty);
                }
            }
        }
    }

    if packed_globals.is_empty() && packed_struct_members.is_empty() {
        return;
    }

    for (_, func) in module.functions.iter_mut() {
        rewrite_function_vec3_packed(
            func,
            &packed_arrays,
            &packed_globals,
            &packed_struct_members,
            &global_types,
        );
    }
    for ep in module.entry_points.iter_mut() {
        rewrite_function_vec3_packed(
            &mut ep.function,
            &packed_arrays,
            &packed_globals,
            &packed_struct_members,
            &global_types,
        );
    }

    // Replace array<vec3<T>> (stride 12) in-place so existing struct handles keep valid topological order
    for (old_arr_h, size, scalar) in packed_type_replacements {
        let existing_scalar = module
            .types
            .iter()
            .find_map(|(h, t)| (t.inner == TypeInner::Scalar(scalar)).then_some(h));
        let scalar_ty_h = match existing_scalar {
            Some(h) => h,
            None => ensure_type(
                module,
                Type {
                    name: None,
                    inner: TypeInner::Scalar(scalar),
                },
            ),
        };
        let new_size = match size {
            ArraySize::Dynamic => ArraySize::Dynamic,
            ArraySize::Pending(ov) => ArraySize::Pending(ov),
            ArraySize::Constant(n) => {
                ArraySize::Constant(std::num::NonZeroU32::new(n.get().saturating_mul(3)).unwrap())
            }
        };
        let old_name = module.types[old_arr_h].name.clone();
        module.types.replace(
            old_arr_h,
            Type {
                name: old_name,
                inner: TypeInner::Array {
                    base: scalar_ty_h,
                    size: new_size,
                    stride: 4,
                },
            },
        );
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
    let mut push_handles = Vec::new();
    for (handle, var) in module.global_variables.iter_mut() {
        match &mut var.space {
            AddressSpace::Immediate => {
                push_handles.push(handle);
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

    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    lower_packed_vec3_storage_arrays(&mut module);
    let info = validator
        .validate(&module)
        .map_err(|e| format!("Naga validate failed: {e:?}"))?;

    let has_push = !push_handles.is_empty()
        && push_handles.iter().any(|h| {
            (0..module.entry_points.len()).any(|ep| !info.get_entry_point(ep)[*h].is_empty())
        });
    if !out_has_push.is_null() {
        unsafe {
            *out_has_push = if has_push { 1 } else { 0 };
        }
    }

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
    let specialized = fold_spec_constant_ops(words, spec_ids, spec_words, spec_count);
    let active_words = specialized.as_deref().unwrap_or(words);
    let bytes: &[u8] = unsafe {
        slice::from_raw_parts(
            active_words.as_ptr() as *const u8,
            active_words.len() * std::mem::size_of::<u32>(),
        )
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

    #[test]
    fn test_packed_vec3_scalar_lowering() {
        const V3_SPV: [u32; 275] = [
            0x7230203, 0x10000, 0x8000b, 0x2a, 0x0, 0x20011, 0x1, 0x6000b, 0x1, 0x4c534c47, 0x6474732e,
            0x3035342e, 0x0, 0x3000e, 0x0, 0x1, 0x6000f, 0x5, 0x4, 0x6e69616d, 0x0, 0xb, 0x60010,
            0x4, 0x11, 0x40, 0x1, 0x1, 0x30003, 0x2, 0x1c2, 0x80004, 0x455f4c47, 0x735f5458,
            0x616c6163, 0x6c625f72, 0x5f6b636f, 0x6f79616c, 0x7475, 0x40005, 0x4, 0x6e69616d, 0x0,
            0x30005, 0x8, 0x786469, 0x80005, 0xb, 0x475f6c67, 0x61626f6c, 0x766e496c, 0x7461636f,
            0x496e6f69, 0x44, 0x30005, 0x13, 0x76, 0x50005, 0x15, 0x5f667562, 0x705f6e69, 0x736f,
            0x50006, 0x15, 0x0, 0x705f6e69, 0x736f, 0x30005, 0x17, 0x0, 0x40047, 0xb, 0xb, 0x1c,
            0x40047, 0x14, 0x6, 0xc, 0x30047, 0x15, 0x3, 0x50048, 0x15, 0x0, 0x23, 0x0, 0x40047,
            0x17, 0x21, 0x0, 0x40047, 0x17, 0x22, 0x0, 0x40047, 0x29, 0xb, 0x19, 0x20013, 0x2,
            0x30021, 0x3, 0x2, 0x40015, 0x6, 0x20, 0x0, 0x40020, 0x7, 0x7, 0x6, 0x40017, 0x9, 0x6,
            0x3, 0x40020, 0xa, 0x1, 0x9, 0x4003b, 0xa, 0xb, 0x1, 0x4002b, 0x6, 0xc, 0x0, 0x40020,
            0xd, 0x1, 0x6, 0x30016, 0x10, 0x20, 0x40017, 0x11, 0x10, 0x3, 0x40020, 0x12, 0x7, 0x11,
            0x3001d, 0x14, 0x11, 0x3001e, 0x15, 0x14, 0x40020, 0x16, 0x2, 0x15, 0x4003b, 0x16,
            0x17, 0x2, 0x40015, 0x18, 0x20, 0x1, 0x4002b, 0x18, 0x19, 0x0, 0x40020, 0x1b, 0x2,
            0x11, 0x4002b, 0x10, 0x1e, 0x3f800000, 0x40020, 0x1f, 0x7, 0x10, 0x4002b, 0x6, 0x27,
            0x40, 0x4002b, 0x6, 0x28, 0x1, 0x6002c, 0x9, 0x29, 0x27, 0x28, 0x28, 0x50036, 0x2,
            0x4, 0x0, 0x3, 0x200f8, 0x5, 0x4003b, 0x7, 0x8, 0x7, 0x4003b, 0x12, 0x13, 0x7, 0x50041,
            0xd, 0xe, 0xb, 0xc, 0x4003d, 0x6, 0xf, 0xe, 0x3003e, 0x8, 0xf, 0x4003d, 0x6, 0x1a,
            0x8, 0x60041, 0x1b, 0x1c, 0x17, 0x19, 0x1a, 0x4003d, 0x11, 0x1d, 0x1c, 0x3003e, 0x13,
            0x1d, 0x50041, 0x1f, 0x20, 0x13, 0xc, 0x4003d, 0x10, 0x21, 0x20, 0x50081, 0x10, 0x22,
            0x21, 0x1e, 0x50041, 0x1f, 0x23, 0x13, 0xc, 0x3003e, 0x23, 0x22, 0x4003d, 0x6, 0x24,
            0x8, 0x4003d, 0x11, 0x25, 0x13, 0x60041, 0x1b, 0x26, 0x17, 0x19, 0x24, 0x3003e, 0x26,
            0x25, 0x100fd, 0x10038,
        ];
        let mut has_push: u8 = 0;
        let mut err = [0 as c_char; 512];
        let wgsl_ptr = kp_spirv_to_wgsl(
            V3_SPV.as_ptr(),
            V3_SPV.len(),
            31,
            std::ptr::null(),
            std::ptr::null(),
            0,
            &mut has_push,
            err.as_mut_ptr(),
            err.len(),
        );
        assert!(
            !wgsl_ptr.is_null(),
            "err={}",
            unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy()
        );
        let wgsl = unsafe { CStr::from_ptr(wgsl_ptr) }.to_str().unwrap().to_owned();
        kp_wgsl_free(wgsl_ptr);
        assert!(wgsl.contains("array<f32>"), "wgsl:\n{wgsl}");
        assert!(!wgsl.contains("array<vec3<f32>>"), "wgsl:\n{wgsl}");
    }
}
