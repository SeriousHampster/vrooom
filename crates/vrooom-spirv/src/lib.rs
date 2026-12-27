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

//! Spec-driven SPIR-V grammar tables and zero-allocation streaming binary decoder.

pub mod generated;
pub mod ir;

pub use generated::grammar;
pub use ir::{
    BlockTerminator, Decorations, EntryPoint, GeomInputTopology, GeomOutputTopology, MergeInfo,
    SpirvBlock, SpirvConst, SpirvFunction, SpirvInst, SpirvModule, SpirvType,
    SpirvValidationError, SpirvVar, MAX_GEOMETRY_INVOCATIONS, MAX_GEOMETRY_OUTPUT_VERTICES,
};
pub use grammar::{
    BuiltIn, Capability, Decoration, Dim, ExecutionMode, ExecutionModel, GlslStd450Op, Op, OpInfo,
    StorageClass, SPIRV_MAGIC,
};

/// Errors produced when validating or iterating a raw SPIR-V word stream.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SpirvDecodeError {
    TooShort,
    InvalidMagic(u32),
    InvalidSchema(u32),
    ZeroWordCount { offset: usize },
    TruncatedInstruction { offset: usize, word_count: usize },
    TooFewOperands { offset: usize, op: Op, word_count: usize, min_words: usize },
    UnknownOpcode { offset: usize, raw_opcode: u16 },
    DecorationBudgetExceeded { offset: usize },
    InvalidConstituentId { offset: usize },
}

/// Parsed 5-word SPIR-V binary header.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SpirvHeader {
    pub version_major: u8,
    pub version_minor: u8,
    pub generator: u32,
    pub bound: u32,
    pub schema: u32,
}

/// Zero-allocation view of a single decoded SPIR-V instruction.
#[derive(Copy, Clone, Debug)]
pub struct InstructionView<'a> {
    pub offset: usize,
    pub op: Op,
    pub words: &'a [u32],
}

impl<'a> InstructionView<'a> {
    #[inline]
    pub fn operands(&self) -> &'a [u32] {
        &self.words[1..]
    }

    #[inline]
    pub fn result_type(&self) -> Option<u32> {
        let info = self.op.info();
        if info.has_result_type {
            self.words.get(1).copied()
        } else {
            None
        }
    }

    #[inline]
    pub fn result_id(&self) -> Option<u32> {
        let info = self.op.info();
        if !info.has_result_id {
            return None;
        }
        let idx = if info.has_result_type { 2 } else { 1 };
        self.words.get(idx).copied()
    }
}

/// Zero-allocation view over a validated SPIR-V binary slice.
#[derive(Copy, Clone, Debug)]
pub struct SpirvModuleView<'a> {
    pub header: SpirvHeader,
    pub words: &'a [u32],
}

impl<'a> SpirvModuleView<'a> {
    pub fn parse(words: &'a [u32]) -> Result<Self, SpirvDecodeError> {
        if words.len() < 5 {
            return Err(SpirvDecodeError::TooShort);
        }
        if words[0] != SPIRV_MAGIC {
            return Err(SpirvDecodeError::InvalidMagic(words[0]));
        }
        let version = words[1];
        let header = SpirvHeader {
            version_major: ((version >> 16) & 0xff) as u8,
            version_minor: ((version >> 8) & 0xff) as u8,
            generator: words[2],
            bound: words[3],
            schema: words[4],
        };
        if header.schema != 0 {
            return Err(SpirvDecodeError::InvalidSchema(header.schema));
        }
        Ok(Self { header, words })
    }

    pub fn instructions(&self) -> InstructionIter<'a> {
        InstructionIter {
            words: self.words,
            cursor: 5,
        }
    }
}

pub struct InstructionIter<'a> {
    words: &'a [u32],
    cursor: usize,
}

impl<'a> Iterator for InstructionIter<'a> {
    type Item = Result<InstructionView<'a>, SpirvDecodeError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.cursor >= self.words.len() {
            return None;
        }
        let offset = self.cursor;
        let first = self.words[offset];
        let word_count = (first >> 16) as usize;
        let raw_opcode = (first & 0xffff) as u16;
        if word_count == 0 {
            self.cursor = self.words.len();
            return Some(Err(SpirvDecodeError::ZeroWordCount { offset }));
        }
        if offset + word_count > self.words.len() {
            self.cursor = self.words.len();
            return Some(Err(SpirvDecodeError::TruncatedInstruction {
                offset,
                word_count,
            }));
        }
        self.cursor = offset + word_count;
        match Op::from_u16(raw_opcode) {
            Some(op) => {
                let min_words = 1 + op.info().fixed_operand_count as usize;
                if word_count < min_words {
                    self.cursor = self.words.len();
                    return Some(Err(SpirvDecodeError::TooFewOperands {
                        offset,
                        op,
                        word_count,
                        min_words,
                    }));
                }
                Some(Ok(InstructionView {
                    offset,
                    op,
                    words: &self.words[offset..offset + word_count],
                }))
            }
            None => Some(Err(SpirvDecodeError::UnknownOpcode { offset, raw_opcode })),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_minimal_spirv_stream() {
        let inst = |op: Op, operands: &[u32]| -> Vec<u32> {
            let wc = (operands.len() + 1) as u32;
            let mut out = vec![(wc << 16) | (op as u16 as u32)];
            out.extend_from_slice(operands);
            out
        };

        let mut binary = vec![
            SPIRV_MAGIC,
            0x0001_0600, // SPIR-V 1.6
            0,
            10, // bound
            0,
        ];
        binary.extend(inst(Op::Capability, &[Capability::Shader as u32]));
        binary.extend(inst(Op::TypeVoid, &[1]));
        binary.extend(inst(Op::TypeFloat, &[2, 32]));
        binary.extend(inst(Op::FAdd, &[2, 3, 4, 5]));

        let module = SpirvModuleView::parse(&binary).expect("valid header");
        assert_eq!(module.header.version_major, 1);
        assert_eq!(module.header.version_minor, 6);

        let ops: Vec<_> = module.instructions().map(|r| r.unwrap()).collect();
        assert_eq!(ops.len(), 4);
        assert_eq!(ops[0].op, Op::Capability);
        assert_eq!(ops[1].result_id(), Some(1));
        assert_eq!(ops[2].result_id(), Some(2));
        assert_eq!(ops[3].op, Op::FAdd);
        assert_eq!(ops[3].result_type(), Some(2));
        assert_eq!(ops[3].result_id(), Some(3));
    }
}
