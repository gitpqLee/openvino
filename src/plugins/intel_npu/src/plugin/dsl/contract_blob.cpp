// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "dsl/contract_blob.hpp"

#include <cstring>
#include <sstream>

#include "openvino/core/except.hpp"

namespace intel_npu::dsl {

namespace {

std::string unescape(const std::string& s) {
    std::string out;
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size()) {
            out.push_back(static_cast<char>(std::stoi(s.substr(i + 1, 2), nullptr, 16)));
            i += 2;
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> out;
    std::string item;
    std::istringstream in(s);
    while (std::getline(in, item, sep)) {
        if (!item.empty()) {
            out.push_back(item);
        }
    }
    return out;
}

std::uint32_t u32(const std::string& key, const std::string& value) {
    try {
        const auto v = std::stoull(value);
        OPENVINO_ASSERT(v <= 0xFFFFFFFFull, "out of range");
        return static_cast<std::uint32_t>(v);
    } catch (const std::exception&) {
        OPENVINO_THROW("DSL contract blob: ", key, " is not an unsigned number: ", value);
    }
}

ContractPort port(std::istringstream& line) {
    std::string type, dims, friendly, names;
    line >> type >> dims >> friendly >> names;
    OPENVINO_ASSERT(!names.empty(), "DSL contract blob: a port line needs a type, a shape, a friendly name and names");
    ContractPort p;
    p.type = ov::element::Type(type);
    for (const auto& d : split(dims, ',')) {
        p.shape.push_back(std::stoull(d));
    }
    p.friendlyName = unescape(friendly);
    if (names != "-") {
        for (const auto& n : split(names, ';')) {
            p.names.insert(unescape(n));
        }
    }
    return p;
}

}  // namespace

bool is_contract_blob(const void* data, std::size_t size) {
    return data && size >= contract_magic_size && std::memcmp(data, contract_magic, contract_magic_size) == 0;
}

ContractDesc parse_contract(const char* data, std::size_t size) {
    OPENVINO_ASSERT(is_contract_blob(data, size), "DSL contract blob: no NPUDSLOV magic");
    std::istringstream in(std::string(data + contract_magic_size, size - contract_magic_size));
    ContractDesc d;
    bool ended = false;
    for (std::string text; std::getline(in, text);) {
        if (text.empty()) {
            continue;
        }
        std::istringstream line(text);
        std::string key;
        line >> key;
        std::string value;
        if (key == "end") {
            ended = true;
            break;
        } else if (key == "in") {
            d.inputs.push_back(port(line));
        } else if (key == "out") {
            d.outputs.push_back(port(line));
        } else if (key == "layer_types") {
            for (int t; line >> t;) {
                d.layerTypes.push_back(t);
            }
        } else if (key == "ring") {
            std::string r, m;
            line >> r >> m;
            d.ringSlots = u32("ring", r);
            d.ringMirror = u32("ring", m);
        } else {
            line >> value;
            if (key == "version") {
                d.version = u32(key, value);
            } else if (key == "role") {
                d.role = value;
            } else if (key == "model") {
                d.model = value;
            } else if (key == "package") {
                d.package = unescape(value);
            } else if (key == "seq") {
                d.seq = u32(key, value);
            } else if (key == "hidden") {
                d.hidden = u32(key, value);
            } else if (key == "kv_layers") {
                d.kvLayers = u32(key, value);
            } else if (key == "kv_heads") {
                d.kvHeads = u32(key, value);
            } else if (key == "head_dim") {
                d.headDim = u32(key, value);
            } else if (key == "window") {
                d.window = u32(key, value);
            } else if (key == "max_tokens") {
                d.maxTokens = u32(key, value);
            } else if (key == "max_seq") {
                d.maxSeq = u32(key, value);
            } else if (key == "host_ring") {
                d.hostRing = u32(key, value);
            }  // an unknown key is a later version's: ignored
        }
    }
    OPENVINO_ASSERT(ended, "DSL contract blob: truncated (no end line)");
    OPENVINO_ASSERT(d.version == 1, "DSL contract blob: version ", d.version, ", the plugin reads 1");
    OPENVINO_ASSERT(d.role == "decode" || d.role == "prefill" || d.role == "split" || d.role == "keeper",
                    "DSL contract blob: unknown role ",
                    d.role);
    OPENVINO_ASSERT(!d.package.empty() && !d.model.empty(), "DSL contract blob: no package or model");
    OPENVINO_ASSERT(d.role == "keeper" || (d.seq && d.hidden && d.kvLayers && d.kvHeads && d.headDim && d.ringSlots &&
                                           d.window && d.maxTokens && d.maxSeq && d.layerTypes.size() == d.kvLayers),
                    "DSL contract blob: incomplete geometry");
    return d;
}

}  // namespace intel_npu::dsl
