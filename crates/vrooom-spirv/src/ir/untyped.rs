// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! `SPV_KHR_untyped_pointers`: validation, and lowering to typed pointers.
//!
//! The extension defines an access through an untyped pointer as the same access through an
//! `OpTypePointer` with the same storage class and the type named by the instruction. This pass
//! applies that definition to the parsed module, so layout, validation, the JIT and its analyses
//! only ever see typed pointer instructions:
//!
//! - `OpUntypedVariableKHR` is a variable whose pointee is its Data Type (done by the parser).
//! - `OpUntyped*AccessChainKHR` and `OpUntypedArrayLengthKHR` become their typed counterparts
//!   on a base pointer retyped to the Base Type (or Structure) operand.
//! - `OpLoad`, `OpStore`, `OpCopyMemory` and `OpAtomic*` get a pointer retyped to the accessed type.
//! - `OpPtrDiff` on untyped pointers counts bytes.
//!
//! Retyping is an `OpBitcast` that keeps the pointer's descriptor, bounds and read-only state. It is
//! left out when the pointer is known to point to the wanted type already, which is the common case
//! for the result of an access chain. Declared types do not change: an untyped pointer keeps its
//! `SpirvType::Pointer` with pointee 0, so `OpSelect`, `OpPhi` and calls still see matching types.

use super::*;

/// Pointee of `OpTypeUntypedPointerKHR` in [`SpirvType::Pointer`]; 0 is never a valid id.
pub(super) const UNTYPED_POINTEE: u32 = 0;

type Result<T> = core::result::Result<T, SpirvDecodeError>;

fn invalid<T>(id: u32, reason: &'static str) -> Result<T> {
    Err(SpirvDecodeError::InvalidUntypedPointer { id, reason })
}

pub(super) fn lower_untyped_pointers(
    module: &mut SpirvModule,
    untyped_types: &HashSet<u32>,
    has_untyped_ops: bool,
    max_seen_id: u32,
) -> Result<()> {
    if untyped_types.is_empty() && !has_untyped_ops {
        return Ok(());
    }
    if !module.untyped_pointers {
        return invalid(
            0,
            "untyped pointer instructions require UntypedPointersKHR capability",
        );
    }
    // `validate_for_jit` rejects id 0 too, but only after this pass, which gives it a meaning.
    if module.types.contains_key(&UNTYPED_POINTEE) {
        return invalid(UNTYPED_POINTEE, "id 0 is not a valid type");
    }
    for &ty in untyped_types {
        match module.types.get(&ty) {
            Some(SpirvType::Pointer {
                storage_class:
                    StorageClass::StorageBuffer
                    | StorageClass::Uniform
                    | StorageClass::PushConstant
                    | StorageClass::Workgroup
                    | StorageClass::PhysicalStorageBuffer
                    | StorageClass::Image,
                ..
            }) => {}
            // UniformConstant is valid only with the descriptor heaps of VK_EXT_descriptor_heap.
            _ => return invalid(ty, "storage class is not supported for untyped pointers"),
        }
    }
    // The bound in the header may be too low, but it covers the ids made for spec constants.
    let next_id = module.header.bound.max(max_seen_id.saturating_add(1));
    let mut pass = Pass {
        module,
        untyped_types,
        value_types: HashMap::new(),
        known_pointees: HashMap::new(),
        pointer_types: HashMap::new(),
        next_id,
    };
    pass.lower_variables()?;
    pass.lower_functions()?;
    let bound = pass.next_id;
    module.header.bound = bound;
    Ok(())
}

fn bitcast_inst(ty: u32, id: u32, operand: u32) -> SpirvInst {
    SpirvInst {
        op: Op::Bitcast,
        result_type: Some(ty),
        result_id: Some(id),
        operands: vec![ty, id, operand],
    }
}

/// Compute a CFG reverse post-order (RPO) over `blocks` starting from `blocks[0]`, followed by
/// any unreachable blocks in their original binary order. Iterative DFS avoids stack overflows
/// on deep CFGs.
fn block_rpo_order(blocks: &[SpirvBlock]) -> Vec<usize> {
    if blocks.is_empty() {
        return Vec::new();
    }
    let mut label_to_idx: HashMap<u32, usize> = HashMap::with_capacity(blocks.len());
    for (idx, blk) in blocks.iter().enumerate() {
        label_to_idx.entry(blk.label_id).or_insert(idx);
    }
    let mut visited = vec![false; blocks.len()];
    let mut postorder = Vec::with_capacity(blocks.len());
    let mut stack: Vec<(usize, bool)> = Vec::with_capacity(blocks.len());
    visited[0] = true;
    stack.push((0, false));
    while let Some((idx, expanded)) = stack.pop() {
        if expanded {
            postorder.push(idx);
            continue;
        }
        stack.push((idx, true));
        // Push successors in reverse so the first successor is visited first.
        match &blocks[idx].terminator {
            BlockTerminator::Branch(t) => {
                if let Some(&ni) = label_to_idx.get(t) {
                    if !visited[ni] {
                        visited[ni] = true;
                        stack.push((ni, false));
                    }
                }
            }
            BlockTerminator::BranchConditional {
                true_block,
                false_block,
                ..
            } => {
                for t in [*false_block, *true_block] {
                    if let Some(&ni) = label_to_idx.get(&t) {
                        if !visited[ni] {
                            visited[ni] = true;
                            stack.push((ni, false));
                        }
                    }
                }
            }
            BlockTerminator::Switch {
                default_block,
                targets,
                ..
            } => {
                for &(_, t) in targets.iter().rev() {
                    if let Some(&ni) = label_to_idx.get(&t) {
                        if !visited[ni] {
                            visited[ni] = true;
                            stack.push((ni, false));
                        }
                    }
                }
                if let Some(&ni) = label_to_idx.get(default_block) {
                    if !visited[ni] {
                        visited[ni] = true;
                        stack.push((ni, false));
                    }
                }
            }
            BlockTerminator::Return
            | BlockTerminator::ReturnValue(_)
            | BlockTerminator::Kill
            | BlockTerminator::Unreachable => {}
        }
    }
    postorder.reverse();
    if postorder.len() < blocks.len() {
        for (idx, &v) in visited.iter().enumerate() {
            if !v {
                postorder.push(idx);
            }
        }
    }
    postorder
}

struct Pass<'a> {
    module: &'a mut SpirvModule,
    untyped_types: &'a HashSet<u32>,
    /// Declared type of every value.
    value_types: HashMap<u32, u32>,
    /// What an untyped pointer is known to point to: variables, results of access chains, and
    /// copies of both.
    known_pointees: HashMap<u32, u32>,
    /// Pointer types made by this pass: `(storage class, pointee, ArrayStride)` to id.
    pointer_types: HashMap<(u32, u32, Option<u32>), u32>,
    next_id: u32,
}

impl Pass<'_> {
    fn new_id(&mut self) -> Result<u32> {
        let id = self.next_id;
        match id.checked_add(1) {
            Some(next) => self.next_id = next,
            None => return invalid(id, "module id bound is too large"),
        }
        Ok(id)
    }

    fn pointer(&self, ty: u32) -> Option<(StorageClass, u32)> {
        match self.module.types.get(&ty)? {
            &SpirvType::Pointer {
                storage_class,
                pointee_ty,
            } => Some((storage_class, pointee_ty)),
            _ => None,
        }
    }

    fn array_stride(&self, ty: u32) -> Option<u32> {
        self.module.decorations.get(&ty)?.array_stride
    }

    fn typed_pointer(
        &mut self,
        sc: StorageClass,
        pointee_ty: u32,
        stride: Option<u32>,
    ) -> Result<u32> {
        let key = (sc as u32, pointee_ty, stride);
        if let Some(&id) = self.pointer_types.get(&key) {
            return Ok(id);
        }
        let id = self.new_id()?;
        self.module.types.insert(
            id,
            SpirvType::Pointer {
                storage_class: sc,
                pointee_ty,
            },
        );
        if stride.is_some() {
            self.module.decorations.entry(id).or_default().array_stride = stride;
        }
        self.pointer_types.insert(key, id);
        Ok(id)
    }

    fn is_untyped(&self, value: u32) -> bool {
        self.value_types
            .get(&value)
            .is_some_and(|ty| self.untyped_types.contains(ty))
    }

    /// Storage class and pointee of a pointer value; the pointee is 0 if it is not known.
    fn pointer_value(&self, value: u32) -> Option<(StorageClass, u32)> {
        let (sc, declared) = self.pointer(*self.value_types.get(&value)?)?;
        let pointee_ty = self.known_pointees.get(&value).copied();
        Some((sc, pointee_ty.unwrap_or(declared)))
    }

    fn lower_variables(&mut self) -> Result<()> {
        for (&id, c) in &self.module.consts {
            if let Some(ty) = c.ty_id(None) {
                self.value_types.insert(id, ty);
            }
        }
        for var in self.module.global_vars.values() {
            self.value_types.insert(var.id, var.ptr_ty);
            if !self.untyped_types.contains(&var.ptr_ty) {
                continue;
            }
            if !self.module.types.contains_key(&var.pointee_ty) {
                return invalid(var.id, "untyped variable needs a Data Type");
            }
            if self.pointer(var.ptr_ty).map(|(sc, _)| sc) != Some(var.storage_class) {
                return invalid(var.id, "variable and its type differ in storage class");
            }
            if matches!(
                var.storage_class,
                StorageClass::PhysicalStorageBuffer | StorageClass::Image
            ) {
                return invalid(var.id, "storage class is not supported for variables");
            }
            self.known_pointees.insert(var.id, var.pointee_ty);
        }
        Ok(())
    }

    fn lower_functions(&mut self) -> Result<()> {
        let mut functions = core::mem::take(&mut self.module.functions);
        let mut ids: Vec<u32> = functions.keys().copied().collect();
        ids.sort_unstable();
        let global_value_types = self.value_types.clone();
        let global_known_pointees = self.known_pointees.clone();
        let mut seen_ids: HashSet<u32> = global_value_types.keys().copied().collect();
        for id in ids {
            let Some(func) = functions.get_mut(&id) else {
                continue;
            };
            self.value_types = global_value_types.clone();
            self.known_pointees = global_known_pointees.clone();
            for var in &func.local_vars {
                if self.untyped_types.contains(&var.ptr_ty) {
                    return invalid(var.id, "storage class is not supported for variables");
                }
            }
            let declared = func
                .params
                .iter()
                .copied()
                .chain(func.local_vars.iter().map(|v| (v.ptr_ty, v.id)))
                .chain(
                    func.blocks
                        .iter()
                        .flat_map(|b| b.instructions.iter().filter_map(SpirvInst::result_pair)),
                );
            for (ty, def_id) in declared {
                if !seen_ids.insert(def_id) {
                    return invalid(def_id, "duplicate result id");
                }
                self.value_types.insert(def_id, ty);
                self.known_pointees.remove(&def_id);
            }
            // Traverse blocks in CFG reverse post-order from the entry block so defs
            // strictly dominate uses even when non-entry blocks appear out of order in binary.
            let order = block_rpo_order(&func.blocks);
            for b_idx in order {
                let block = &mut func.blocks[b_idx];
                let mut out = Vec::with_capacity(block.instructions.len());
                for inst in core::mem::take(&mut block.instructions) {
                    let inst = self.lower_inst(inst, &mut out)?;
                    out.push(inst);
                }
                block.instructions = out;
            }
        }
        self.module.functions = functions;
        Ok(())
    }

    fn is_block_array(&self, ty: u32) -> bool {
        match self.module.types.get(&ty) {
            Some(SpirvType::Array { elem_ty, .. } | SpirvType::RuntimeArray { elem_ty, .. }) => {
                matches!(
                    self.module.types.get(elem_ty),
                    Some(
                        SpirvType::Struct { is_block: true, .. }
                            | SpirvType::Struct {
                                is_buffer_block: true,
                                ..
                            }
                    )
                )
            }
            _ => false,
        }
    }

    /// Storage class and known pointee of `ptr`, if it may be accessed as a `pointee_ty`.
    fn check_retype(&self, ptr: u32, pointee_ty: u32) -> Result<(StorageClass, u32)> {
        let Some((sc, current)) = self.pointer_value(ptr) else {
            return invalid(ptr, "operand is not a pointer");
        };
        // An array of blocks is an array of descriptors, not memory that has a layout.
        if current != pointee_ty
            && (self.is_block_array(current) || self.is_block_array(pointee_ty))
        {
            return invalid(ptr, "an array of blocks can only be accessed as that array");
        }
        Ok((sc, current))
    }

    /// `ptr`, or a retyped copy of it, as a pointer to `pointee_ty`.
    fn retype(&mut self, ptr: u32, pointee_ty: u32, out: &mut Vec<SpirvInst>) -> Result<u32> {
        let (sc, current) = self.check_retype(ptr, pointee_ty)?;
        if current == pointee_ty {
            return Ok(ptr);
        }
        let ty = self.typed_pointer(sc, pointee_ty, None)?;
        self.bitcast(ptr, ty, out)
    }

    /// Like [`Self::retype`], for the instructions whose result depends on the array stride, which
    /// is a decoration of the pointer's declared type.
    fn retype_strided(
        &mut self,
        ptr: u32,
        pointee_ty: u32,
        stride: u32,
        out: &mut Vec<SpirvInst>,
    ) -> Result<u32> {
        let (sc, _) = self.check_retype(ptr, pointee_ty)?;
        let ty = self.typed_pointer(sc, pointee_ty, Some(stride))?;
        self.bitcast(ptr, ty, out)
    }

    fn bitcast(&mut self, ptr: u32, ty: u32, out: &mut Vec<SpirvInst>) -> Result<u32> {
        let id = self.new_id()?;
        self.value_types.insert(id, ty);
        out.push(bitcast_inst(ty, id, ptr));
        Ok(id)
    }

    /// Type reached from `ty` by an access chain with `indexes`.
    fn walk(&self, mut ty: u32, indexes: &[u32]) -> Result<u32> {
        for &index in indexes {
            ty = match self.module.types.get(&ty) {
                Some(SpirvType::Struct { member_tys, .. }) => {
                    let member = self
                        .module
                        .const_as_u32(index)
                        .and_then(|m| member_tys.get(m as usize));
                    match member {
                        Some(&member_ty) => member_ty,
                        None => return invalid(index, "bad struct member index in access chain"),
                    }
                }
                Some(
                    SpirvType::Vector { elem_ty, .. }
                    | SpirvType::Array { elem_ty, .. }
                    | SpirvType::RuntimeArray { elem_ty, .. }
                    | SpirvType::Matrix {
                        col_ty: elem_ty, ..
                    },
                ) => *elem_ty,
                _ => return invalid(ty, "access chain indexes a type without members"),
            };
        }
        Ok(ty)
    }

    /// Lower one access chain whose indexes start at operand `first_index`; returns the operands
    /// of the instruction without its Base Type.
    fn lower_access_chain(
        &mut self,
        inst: &SpirvInst,
        first_index: usize,
        out: &mut Vec<SpirvInst>,
    ) -> Result<Vec<u32>> {
        let ops = &inst.operands;
        let (Some((res_ty, id)), true) = (inst.result_pair(), ops.len() >= first_index) else {
            return invalid(0, "access chain is missing operands");
        };
        let (base_ty, base) = (ops[2], ops[3]);
        if !self.untyped_types.contains(&res_ty) {
            return invalid(
                id,
                "result of an untyped access chain must be an untyped pointer",
            );
        }
        if !self.module.types.contains_key(&base_ty) || self.pointer(base_ty).is_some() {
            return invalid(id, "Base Type must be a non-pointer type");
        }
        let leaf_ty = self.walk(base_ty, &ops[first_index..])?;
        let base = if first_index == 5 {
            let stride = self
                .value_types
                .get(&base)
                .and_then(|&ty| self.array_stride(ty))
                .unwrap_or_else(|| self.module.type_byte_size(base_ty).max(1));
            self.retype_strided(base, base_ty, stride, out)?
        } else {
            self.retype(base, base_ty, out)?
        };
        self.known_pointees.insert(id, leaf_ty);
        let mut operands = vec![res_ty, id, base];
        operands.extend_from_slice(&ops[4..]);
        Ok(operands)
    }

    fn lower_inst(&mut self, mut inst: SpirvInst, out: &mut Vec<SpirvInst>) -> Result<SpirvInst> {
        let is_untyped =
            |s: &Self, i: usize| inst.operands.get(i).is_some_and(|&id| s.is_untyped(id));
        // Pointer operand to retype and the type it is accessed as.
        let access = match inst.op {
            Op::UntypedAccessChainKHR
            | Op::UntypedInBoundsAccessChainKHR
            | Op::UntypedPtrAccessChainKHR
            | Op::UntypedInBoundsPtrAccessChainKHR => {
                let (op, first_index) = match inst.op {
                    Op::UntypedAccessChainKHR => (Op::AccessChain, 4),
                    Op::UntypedInBoundsAccessChainKHR => (Op::InBoundsAccessChain, 4),
                    Op::UntypedPtrAccessChainKHR => (Op::PtrAccessChain, 5),
                    _ => (Op::InBoundsPtrAccessChain, 5),
                };
                inst.operands = self.lower_access_chain(&inst, first_index, out)?;
                inst.op = op;
                return Ok(inst);
            }
            Op::UntypedArrayLengthKHR => {
                let &[res_ty, id, struct_ty, ptr, member] = inst.operands.as_slice() else {
                    return invalid(0, "OpUntypedArrayLengthKHR needs five operands");
                };
                let is_last_runtime_array = match self.module.types.get(&struct_ty) {
                    Some(SpirvType::Struct { member_tys, .. }) => {
                        member as usize + 1 == member_tys.len()
                            && matches!(
                                self.module.types.get(&member_tys[member as usize]),
                                Some(SpirvType::RuntimeArray { .. })
                            )
                    }
                    _ => false,
                };
                if !is_last_runtime_array {
                    return invalid(
                        id,
                        "Array member must be the runtime array ending Structure",
                    );
                }
                let ptr = self.retype(ptr, struct_ty, out)?;
                inst.op = Op::ArrayLength;
                inst.operands = vec![res_ty, id, ptr, member];
                return Ok(inst);
            }
            Op::ImageTexelPointer if inst.operands.len() >= 5 => {
                let (res_ty, id) = (inst.operands[0], inst.operands[1]);
                if self.untyped_types.contains(&res_ty) {
                    let image = self
                        .pointer_value(inst.operands[2])
                        .and_then(|(_, image_ty)| self.module.types.get(&image_ty));
                    let (Some(&SpirvType::Image { sampled_ty, .. }), Some((sc, _))) =
                        (image, self.pointer(res_ty))
                    else {
                        return invalid(id, "Image must point to an image");
                    };
                    // The JIT checks the texel type, so the typed result needs an id of its own.
                    let typed = self.typed_pointer(sc, sampled_ty, None)?;
                    let texel = self.new_id()?;
                    inst.operands[..2].copy_from_slice(&[typed, texel]);
                    (inst.result_type, inst.result_id) = (Some(typed), Some(texel));
                    out.push(inst);
                    return Ok(bitcast_inst(res_ty, id, texel));
                }
                return Ok(inst);
            }
            Op::CopyObject => {
                // The copy points to the same thing, so what is known about it stays known.
                let source = inst.operands.get(2);
                let known = source.and_then(|id| self.known_pointees.get(id)).copied();
                if let (Some(id), Some(pointee_ty)) = (inst.result_id, known) {
                    self.known_pointees.insert(id, pointee_ty);
                }
                return Ok(inst);
            }
            Op::PtrDiff if is_untyped(self, 2) != is_untyped(self, 3) => {
                let id = inst.result_id.unwrap_or(0);
                return invalid(id, "OpPtrDiff on a typed and an untyped pointer");
            }
            Op::PtrDiff if is_untyped(self, 2) => {
                let byte = self.byte_type()?;
                for i in 2..inst.operands.len().min(4) {
                    inst.operands[i] = self.retype_strided(inst.operands[i], byte, 1, out)?;
                }
                return Ok(inst);
            }
            Op::CopyMemory => match (is_untyped(self, 0), is_untyped(self, 1)) {
                (false, false) => None,
                (true, true) => {
                    return invalid(inst.operands[0], "OpCopyMemory needs a typed pointer")
                }
                (dst, _) => {
                    let (untyped, typed) = if dst { (0, 1) } else { (1, 0) };
                    let ty = inst
                        .operands
                        .get(typed)
                        .and_then(|&id| self.pointer_value(id))
                        .map(|(_, pointee)| pointee);
                    Some((untyped, ty))
                }
            },
            Op::Store if is_untyped(self, 0) => Some((0, self.operand_type(&inst, 1))),
            Op::AtomicStore if is_untyped(self, 0) => Some((0, self.operand_type(&inst, 3))),
            Op::Load
            | Op::AtomicLoad
            | Op::AtomicExchange
            | Op::AtomicCompareExchange
            | Op::AtomicCompareExchangeWeak
            | Op::AtomicIIncrement
            | Op::AtomicIDecrement
            | Op::AtomicIAdd
            | Op::AtomicISub
            | Op::AtomicSMin
            | Op::AtomicUMin
            | Op::AtomicSMax
            | Op::AtomicUMax
            | Op::AtomicAnd
            | Op::AtomicOr
            | Op::AtomicXor
            | Op::AtomicFAddEXT
            | Op::AtomicFMinEXT
            | Op::AtomicFMaxEXT
                if is_untyped(self, 2) =>
            {
                Some((2, inst.result_type))
            }
            _ => None,
        };
        if let Some((operand, ty)) = access {
            let ptr = inst.operands[operand];
            let Some(ty) = ty.filter(|&ty| ty != UNTYPED_POINTEE) else {
                return invalid(ptr, "the accessed type is unknown");
            };
            if self.is_block_array(ty) {
                return invalid(ptr, "an array of blocks cannot be loaded, stored or copied");
            }
            inst.operands[operand] = self.retype(ptr, ty, out)?;
        }
        Ok(inst)
    }

    fn operand_type(&self, inst: &SpirvInst, i: usize) -> Option<u32> {
        self.value_types.get(inst.operands.get(i)?).copied()
    }

    fn byte_type(&mut self) -> Result<u32> {
        let byte = |ty: &SpirvType| {
            matches!(
                ty,
                SpirvType::Int {
                    width: 8,
                    signed: false
                }
            )
        };
        let existing = self
            .module
            .types
            .iter()
            .filter(|(_, ty)| byte(ty))
            .map(|(&id, _)| id);
        if let Some(id) = existing.min() {
            return Ok(id);
        }
        let id = self.new_id()?;
        self.module.types.insert(
            id,
            SpirvType::Int {
                width: 8,
                signed: false,
            },
        );
        Ok(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_inst(op: Op, operands: &[u32]) -> Vec<u32> {
        let mut out = Vec::with_capacity(1 + operands.len());
        out.push((((1 + operands.len()) as u32) << 16) | (op as u32));
        out.extend_from_slice(operands);
        out
    }

    #[test]
    fn untyped_lowering_traverses_blocks_in_cfg_rpo() {
        // Non-entry blocks appear out of order in the binary: [%entry, %B1, %B2]
        // with CFG `%entry -> %B2 -> %B1`. %B2 copies the untyped image variable via
        // OpCopyObject and %B1 consumes that copy in OpImageTexelPointer.
        let mut w = vec![crate::SPIRV_MAGIC, 0x0001_0600, 0, 50, 0];
        w.extend(mk_inst(Op::Capability, &[1])); // Shader
        w.extend(mk_inst(Op::Capability, &[4473])); // UntypedPointersKHR
        w.extend(mk_inst(Op::MemoryModel, &[0, 1])); // Logical GLSL450
        w.extend(mk_inst(Op::EntryPoint, &[5, 20, 0x6e69_616d, 0, 15]));
        w.extend(mk_inst(Op::ExecutionMode, &[20, 17, 1, 1, 1]));
        w.extend(mk_inst(Op::TypeVoid, &[1]));
        w.extend(mk_inst(Op::TypeFunction, &[2, 1]));
        w.extend(mk_inst(Op::TypeInt, &[3, 32, 0])); // u32
        w.extend(mk_inst(Op::TypeVector, &[4, 3, 2])); // uvec2
        w.extend(mk_inst(Op::Constant, &[3, 5, 0])); // 0u
        w.extend(mk_inst(Op::ConstantComposite, &[4, 6, 5, 5])); // uvec2(0, 0)
                                                                 // Image2D R32ui (StorageImage: sampled=2, format=33)
        w.extend(mk_inst(Op::TypeImage, &[7, 3, 1, 0, 0, 0, 2, 33]));
        w.extend(mk_inst(Op::TypePointer, &[8, 0, 7])); // UniformConstant *Image
        w.extend(mk_inst(Op::TypeUntypedPointerKHR, &[9, 11])); // UntypedPtr Image
        w.extend(mk_inst(Op::Variable, &[8, 15, 0])); // uniform image2D
        w.extend(mk_inst(Op::Function, &[1, 20, 0, 2]));
        // %entry -> %B2
        w.extend(mk_inst(Op::Label, &[21]));
        w.extend(mk_inst(Op::Branch, &[23]));
        // %B1 appears BEFORE %B2 in binary, consumes %30 defined in %B2
        w.extend(mk_inst(Op::Label, &[22]));
        w.extend(mk_inst(Op::ImageTexelPointer, &[9, 31, 30, 6, 5]));
        w.extend(mk_inst(Op::Load, &[3, 32, 31]));
        w.extend(mk_inst(Op::Return, &[]));
        // %B2 defines %30 (OpCopyObject of %15) and branches to %B1
        w.extend(mk_inst(Op::Label, &[23]));
        w.extend(mk_inst(Op::CopyObject, &[8, 30, 15]));
        w.extend(mk_inst(Op::Branch, &[22]));
        w.extend(mk_inst(Op::FunctionEnd, &[]));

        let m = SpirvModule::from_words(&w)
            .expect("RPO lowering must propagate known_pointees from %B2 to %B1");
        m.validate_for_jit()
            .expect("lowered out-of-order untyped module must validate");
    }
}
