// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

#include "openvino/core/shape.hpp"
#include "openvino/core/type/element_type.hpp"

namespace intel_npu::dsl {

// A DSL contract blob: a graph of an OpenVINO model (its ports) served by the kernels of a DSL model package instead of
// a compiled network. The blob is small and holds no weights: it names the package (a directory of model.json, kernel
// ELFs and weight files) and the facts of the package's K/V caches that the plugin reads and writes. Written by the
// npu_dsl repository (eng/models_e2e/nano5/ov_contract/make_blobs.py); the layout is text after the magic line:
//   NPUDSLOV
//   version 1
//   role decode|prefill|split|keeper
//   model <name>                 the DSL model (manifest name), checked against the package
//   package <dir>                relative to the directory of WEIGHTS_PATH (or NPU_DSL_PACKAGE_ROOT), or absolute
//   seq <rows of a call>
//   hidden <H>
//   kv_layers <N>                the own-KV layers whose K/V the graph has ports for
//   layer_types <t0> ...         0 sliding, 1 full, per own-KV layer
//   kv_heads <NK>  head_dim <D>  (one key per line)
//   ring <R> <M>                 a sliding layer's cache: position p in slot p % R, slots < M mirrored at R + slot
//   window <W>  max_tokens <T>  max_seq <P>
//   host_ring <L>                optional: the host keeps position p of a sliding layer in slot p % L of its buffers
//   (what a
//                                resync reads; without it a call the kernels hold no session for is refused)
//   in|out <element type> <d0,d1,...> <friendly name> <name;name;...|->     (names and friendly names %-escape space,
//   ';' and '%') end
constexpr char contract_magic[] = "NPUDSLOV\n";
constexpr std::size_t contract_magic_size = sizeof(contract_magic) - 1;

struct ContractPort {
    std::string friendlyName;
    std::unordered_set<std::string> names;
    ov::element::Type type;
    ov::Shape shape;
};

struct ContractDesc {
    std::uint32_t version = 0;
    std::string role;
    std::string model;
    std::string package;
    std::uint32_t seq = 0, hidden = 0, kvLayers = 0, kvHeads = 0, headDim = 0;
    std::vector<int> layerTypes;
    std::uint32_t ringSlots = 0, ringMirror = 0, window = 0, maxTokens = 0, maxSeq = 0;
    std::uint32_t hostRing = 0;
    std::vector<ContractPort> inputs, outputs;
};

bool is_contract_blob(const void* data, std::size_t size);
ContractDesc parse_contract(const char* data, std::size_t size);

}  // namespace intel_npu::dsl
