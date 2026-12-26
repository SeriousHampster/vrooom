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

#![no_main]

use std::collections::HashMap;

use libfuzzer_sys::fuzz_target;
use vrooom_spirv::SpirvModule;

fuzz_target!(|data: &[u8]| {
    if data.len() < 20 || data.len() > 256 * 1024 {
        return;
    }

    // Interpret either raw `.spv` bytes (if magic matches at offset 0) or derive a small
    // specialization-override table from a short prefix before the SPIR-V stream.
    let mut spec_overrides = HashMap::new();
    let spv_bytes = if data.len() >= 20
        && u32::from_le_bytes([data[0], data[1], data[2], data[3]]) == vrooom_spirv::SPIRV_MAGIC
    {
        data
    } else {
        let n_spec = (data[0] as usize) & 0x3;
        let mut cursor = 1usize;
        for _ in 0..n_spec {
            if cursor + 12 > data.len() {
                break;
            }
            let spec_id = u32::from_le_bytes([
                data[cursor],
                data[cursor + 1],
                data[cursor + 2],
                data[cursor + 3],
            ]) & 0x3F;
            let val = u64::from_le_bytes([
                data[cursor + 4],
                data[cursor + 5],
                data[cursor + 6],
                data[cursor + 7],
                data[cursor + 8],
                data[cursor + 9],
                data[cursor + 10],
                data[cursor + 11],
            ]);
            spec_overrides.insert(spec_id, val);
            cursor += 12;
        }
        &data[cursor..]
    };

    let n_words = spv_bytes.len() / 4;
    if n_words < 5 {
        return;
    }
    let mut words = Vec::with_capacity(n_words);
    for chunk in spv_bytes.chunks_exact(4) {
        words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }

    if let Ok(module) = SpirvModule::from_words_with_spec(&words, &spec_overrides) {
        let _ = module.validate_for_jit();
        for &ty_id in module.types.keys().take(256) {
            let _ = module.type_byte_size(ty_id);
            let _ = module.type_alignment(ty_id);
        }
    }
});
