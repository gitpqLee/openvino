// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "dsl/contract_blob.hpp"
#include "dsl/dsl_model.hpp"
#include "openvino/core/type/float16.hpp"

namespace intel_npu::dsl {

// The OpenVINO graph contract of a KV-core model (the AICore backend's decode / prefill / split blobs of Nano v5)
// served by a DSL package's two stages: hdecode (an embedding row at `pos` -> the final-normed hidden) and hfill
// (embedding rows at pos0.. -> the K/V caches of the own-KV layers). The host keeps K/V in its own buffers and builds
// the masks from them; the kernels keep their own caches (the shadow), one runner session per sequence, found by the
// address of the host's KV buffers. The algorithm, and what it needs of the host, is npu_dsl's
// eng/models_e2e/nano5/ov_contract/contract.py (checked there against OpenVINO CPU); this file follows it.
// A call the kernels hold no session for (a prefix the host restored into new buffers, a session dropped, a rewind past
// the rings) rebuilds the session's caches from the host's past_key_values (resync); NPU_DSL_RESYNC=0 refuses it.

struct Geometry {
    std::uint32_t hidden = 0, kvLayers = 0, kvHeads = 0, headDim = 0, ringSlots = 0, ringMirror = 0, window = 0,
                  maxTokens = 0, maxSeq = 0;
    std::vector<int> layerTypes;  // 0 sliding (a ring), 1 full
    std::uint32_t firstFull = 0;

    explicit Geometry(const ContractDesc& d);
    Geometry() = default;
    bool full(std::uint32_t layer) const {
        return layerTypes.at(layer) == 1;
    }
    // the slot of position p in a layer's cache (a ring's first copy)
    std::uint64_t slot(std::uint32_t layer, std::uint64_t p) const {
        return full(layer) ? p : p % ringSlots;
    }
    // how far back a rewind stays exact: the ring must still hold the window before the new position
    std::uint32_t rewindLimit() const {
        return ringSlots - window + 1;
    }
};

// The host's K or V of one layer: [1, NK, T, D] f16, possibly an ROI (strides in bytes).
struct KeyView {
    const std::uint8_t* data = nullptr;
    std::size_t positions = 0;
    std::size_t headStride = 0, posStride = 0;

    const ov::float16* row(std::uint32_t head, std::uint64_t slot) const {
        return reinterpret_cast<const ov::float16*>(data + head * headStride + slot * posStride);
    }
};

// The host's KV of a call: past_key_values.<i>.{key,value} of every own-KV layer (empty views when not f16), and its
// sliding layers' slot rule (0: unknown, no resync).
struct HostKv {
    std::vector<KeyView> k, v;
    std::uint32_t ring = 0;
};

struct ContractSession {
    std::unique_ptr<DslSession> session;
    std::uint32_t length = 0;  // positions the caches hold: 0 .. length - 1
    std::uint64_t used = 0;    // when last resolved (the least recently used session goes first)
    ov::float16* hin = nullptr;
    ov::float16* hout = nullptr;
    ov::float16* hrows = nullptr;
    std::vector<ov::float16*> k, vt;  // own-KV layer i: K [NK, slots_i, D], V^T [NK, D, slots_i]
    std::vector<std::uint64_t> slots;
};

class ContractEngine final {
public:
    // The engine of a package directory, one per process (the decode, prefill, split and keeper blobs of every tier
    // share its weights).
    static std::shared_ptr<ContractEngine> open(const std::string& packageDir,
                                                const ContractDesc& desc,
                                                ov::ICore* core);
    ~ContractEngine();

    const Geometry& geometry() const {
        return m_geometry;
    }
    std::mutex& mutex() {
        return m_mutex;
    }

    // The session of the host's KV buffers at `key` for a call at pos0 (contract.py SessionRegistry.resolve): the
    // host's K of the first full layer is checked against it, a session that moved buffers is adopted, else the
    // session is rebuilt from the host's KV (resync). Under mutex().
    ContractSession& resolve(const void* key, std::uint32_t pos0, const HostKv& host);
    void fill(ContractSession& s, const ov::float16* rows, std::uint32_t n, std::uint32_t pos0);
    void decode(ContractSession& s, const ov::float16* row, std::uint32_t pos, ov::float16* hidden);

private:
    ContractEngine(std::shared_ptr<DslModel> model, const Geometry& g, bool verify);
    std::unique_ptr<ContractSession> newSession();
    ContractSession& sessionOf(const void* key);
    bool matches(const ContractSession& s, const KeyView* fullKey, std::uint32_t pos0) const;
    bool rewindable(const ContractSession& s, std::uint32_t pos0) const;
    void resync(ContractSession& s, std::uint32_t pos0, const HostKv& host);

    std::shared_ptr<DslModel> m_model;
    Geometry m_geometry;
    bool m_verify = true;
    bool m_resync = true;  // NPU_DSL_RESYNC
    std::uint64_t m_resyncs = 0;
    std::size_t m_maxSessions = 4;  // NPU_DSL_MAX_SESSIONS
    std::uint64_t m_clock = 0;
    std::mutex m_mutex;
    std::map<const void*, std::unique_ptr<ContractSession>> m_sessions;
};

// The package directory a blob names: NPU_DSL_PACKAGE (the whole path) when set; else the blob's `package`, absolute,
// or relative to the directory of the import's WEIGHTS_PATH, else to NPU_DSL_PACKAGE_ROOT, else to the current
// directory.
std::string resolve_package(const ContractDesc& desc, const std::string& weightsPath);

}  // namespace intel_npu::dsl
