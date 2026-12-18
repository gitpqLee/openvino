// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "dsl/contract.hpp"

#include <cstdlib>
#include <cstring>
#include <filesystem>

#include "intel_npu/utils/logger/logger.hpp"
#include "openvino/core/except.hpp"

namespace intel_npu::dsl {

namespace {

constexpr const char* stage_decode = "hdecode";
constexpr const char* stage_fill = "hfill";

std::string env(const char* name) {
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string();
}

std::size_t envSize(const char* name, std::size_t fallback) {
    const auto v = env(name);
    return v.empty() ? fallback : static_cast<std::size_t>(std::stoull(v));
}

}  // namespace

Geometry::Geometry(const ContractDesc& d)
    : hidden(d.hidden),
      kvLayers(d.kvLayers),
      kvHeads(d.kvHeads),
      headDim(d.headDim),
      ringSlots(d.ringSlots),
      ringMirror(d.ringMirror),
      window(d.window),
      maxTokens(d.maxTokens),
      maxSeq(d.maxSeq),
      layerTypes(d.layerTypes) {
    OPENVINO_ASSERT(layerTypes.size() == kvLayers,
                    "DSL contract: ",
                    layerTypes.size(),
                    " layer types for ",
                    kvLayers,
                    " KV layers");
    OPENVINO_ASSERT(
        ringSlots > window && ringMirror <= ringSlots && maxTokens > 0 && hidden > 0 && kvHeads > 0 && headDim > 0,
        "DSL contract: inconsistent geometry");
    std::uint32_t i = 0;
    while (i < kvLayers && layerTypes[i] != 1) {
        ++i;
    }
    OPENVINO_ASSERT(i < kvLayers, "DSL contract: no full-attention layer");
    firstFull = i;
}

std::string resolve_package(const ContractDesc& desc, const std::string& weightsPath) {
    namespace fs = std::filesystem;
    const auto forced = env("NPU_DSL_PACKAGE");
    if (!forced.empty()) {
        return forced;
    }
    const fs::path p(desc.package);
    if (p.is_absolute()) {
        return p.string();
    }
    std::vector<fs::path> bases;
    if (!weightsPath.empty()) {
        bases.push_back(fs::path(weightsPath).parent_path());
    }
    const auto root = env("NPU_DSL_PACKAGE_ROOT");
    if (!root.empty()) {
        bases.emplace_back(root);
    }
    bases.push_back(fs::current_path());
    for (const auto& b : bases) {
        const auto c = b / p;
        if (fs::exists(c / "model.json")) {
            return c.string();
        }
    }
    std::string tried;
    for (const auto& b : bases) {
        tried += " " + (b / p).string();
    }
    OPENVINO_THROW("DSL contract: package '",
                   desc.package,
                   "' not found (no model.json in:",
                   tried,
                   "); set NPU_DSL_PACKAGE to its directory");
}

std::shared_ptr<ContractEngine> ContractEngine::open(const std::string& packageDir,
                                                     const ContractDesc& desc,
                                                     ov::ICore* core) {
    // the blobs of every tier and role share one engine: one copy of the weights on the device, the sessions found
    // across tiers
    static std::mutex cacheMutex;
    static std::map<std::string, std::weak_ptr<ContractEngine>> cache;
    std::lock_guard<std::mutex> lock(cacheMutex);
    const auto key = std::filesystem::weakly_canonical(packageDir).string() + "|" + desc.model;
    if (auto e = cache[key].lock()) {
        const Geometry g(desc);
        OPENVINO_ASSERT(g.kvLayers == e->m_geometry.kvLayers && g.ringSlots == e->m_geometry.ringSlots &&
                            g.hidden == e->m_geometry.hidden,
                        "DSL contract: two blobs name the package ",
                        packageDir,
                        " with different geometry");
        return e;
    }
    auto model = std::make_shared<DslModel>(RunnerLib::load(), packageDir, desc.model, core);
    const auto& info = model->info();
    OPENVINO_ASSERT(info.max_tokens >= desc.maxTokens,
                    "DSL contract: the package fills ",
                    info.max_tokens,
                    " rows a launch, the blob says ",
                    desc.maxTokens);
    const bool verify = env("NPU_DSL_KV_VERIFY") != "0";
    std::shared_ptr<ContractEngine> e(new ContractEngine(std::move(model), Geometry(desc), verify));
    cache[key] = e;
    return e;
}

ContractEngine::ContractEngine(std::shared_ptr<DslModel> model, const Geometry& g, bool verify)
    : m_model(std::move(model)),
      m_geometry(g),
      m_verify(verify),
      m_resync(env("NPU_DSL_RESYNC") != "0"),
      m_maxSessions(envSize("NPU_DSL_MAX_SESSIONS", 4)) {}

ContractEngine::~ContractEngine() {
    m_sessions.clear();  // the sessions before the model they share
}

std::unique_ptr<ContractSession> ContractEngine::newSession() {
    const auto& g = m_geometry;
    auto s = std::make_unique<ContractSession>();
    s->session = std::make_unique<DslSession>(m_model);
    const auto& api = s->session->api();
    auto* h = s->session->handle();
    auto io = [&](const char* name, std::uint64_t need) {
        std::uint64_t bytes = 0;
        void* p = api.runner_io(h, name, &bytes);
        OPENVINO_ASSERT(p, "DSL contract: the package has no ", name, ": ", api.runner_error(h));
        OPENVINO_ASSERT(bytes >= need, "DSL contract: ", name, " holds ", bytes, " bytes, ", need, " needed");
        return static_cast<ov::float16*>(p);
    };
    s->hin = io("io:HIn", g.hidden * 2);
    s->hout = io("io:HOut", g.hidden * 2);
    s->hrows = io("io:HRows", std::uint64_t(g.maxTokens) * g.hidden * 2);

    s->k.assign(g.kvLayers, nullptr);
    s->vt.assign(g.kvLayers, nullptr);
    s->slots.assign(g.kvLayers, 0);
    std::vector<std::uint64_t> kBytes(g.kvLayers, 0), vBytes(g.kvLayers, 0);
    const std::uint32_t n = api.runner_state_count(h);
    for (std::uint32_t i = 0; i < n; ++i) {
        npudsl_state_info st{};
        st.struct_size = sizeof(st);
        s->session->check(api.runner_state(h, i, &st), "state");
        if (st.layer < 0 || static_cast<std::uint32_t>(st.layer) >= g.kvLayers || !st.name) {
            continue;
        }
        if (std::strcmp(st.name, "KCache") == 0) {
            s->k[st.layer] = static_cast<ov::float16*>(st.data);
            kBytes[st.layer] = st.bytes;
        } else if (std::strcmp(st.name, "VCacheT") == 0) {
            s->vt[st.layer] = static_cast<ov::float16*>(st.data);
            vBytes[st.layer] = st.bytes;
        }
    }
    const std::uint64_t row = std::uint64_t(g.kvHeads) * g.headDim * 2;
    for (std::uint32_t l = 0; l < g.kvLayers; ++l) {
        OPENVINO_ASSERT(s->k[l] && s->vt[l], "DSL contract: the package has no K / V cache state of layer ", l);
        OPENVINO_ASSERT(kBytes[l] == vBytes[l] && kBytes[l] % row == 0,
                        "DSL contract: layer ",
                        l,
                        ": K and V caches differ in size");
        s->slots[l] = kBytes[l] / row;
        const std::uint64_t need = g.full(l) ? std::uint64_t(g.maxSeq) : std::uint64_t(g.ringSlots) + g.ringMirror;
        OPENVINO_ASSERT(s->slots[l] >= need,
                        "DSL contract: layer ",
                        l,
                        " caches ",
                        s->slots[l],
                        " slots, ",
                        need,
                        " expected");
    }
    return s;
}

bool ContractEngine::matches(const ContractSession& s, const KeyView* fullKey, std::uint32_t pos0) const {
    if (!m_verify || !fullKey || !fullKey->data || pos0 - 1 >= fullKey->positions) {
        return true;
    }
    const auto& g = m_geometry;
    const std::uint32_t l = g.firstFull;
    const std::uint64_t p = pos0 - 1;
    for (std::uint32_t h = 0; h < g.kvHeads; ++h) {
        const auto* host = fullKey->data + h * fullKey->headStride + p * fullKey->posStride;
        const auto* mine = s.k[l] + (std::uint64_t(h) * s.slots[l] + g.slot(l, p)) * g.headDim;
        if (std::memcmp(host, mine, std::size_t(g.headDim) * 2) != 0) {
            return false;
        }
    }
    return true;
}

bool ContractEngine::rewindable(const ContractSession& s, std::uint32_t pos0) const {
    return s.length >= pos0 && s.length - pos0 <= m_geometry.rewindLimit();
}

ContractSession& ContractEngine::sessionOf(const void* key) {
    auto it = m_sessions.find(key);
    if (it != m_sessions.end()) {
        return *it->second;
    }
    if (m_sessions.size() >= m_maxSessions) {  // the least recently used sequence goes (its caches are hundreds of MB)
        auto oldest = m_sessions.begin();
        for (auto o = m_sessions.begin(); o != m_sessions.end(); ++o) {
            if (o->second->used < oldest->second->used) {
                oldest = o;
            }
        }
        m_sessions.erase(oldest);
    }
    return *(m_sessions[key] = newSession());
}

ContractSession& ContractEngine::resolve(const void* key, std::uint32_t pos0, const HostKv& host) {
    const auto& g = m_geometry;
    const KeyView* fullKey = g.firstFull < host.k.size() && host.k[g.firstFull].data ? &host.k[g.firstFull] : nullptr;
    if (pos0 == 0) {
        auto& s = sessionOf(key);
        s.length = 0;
        s.used = ++m_clock;
        return s;
    }
    auto it = m_sessions.find(key);
    ContractSession* s = it == m_sessions.end() ? nullptr : it->second.get();
    if (s && rewindable(*s, pos0) && matches(*s, fullKey, pos0)) {
        s->length = pos0;
        s->used = ++m_clock;
        return *s;
    }
    for (auto o = m_sessions.begin(); o != m_sessions.end(); ++o) {
        // the sequence moved to other buffers (a tier switch): adopt its session
        if (o->second.get() != s && rewindable(*o->second, pos0) && matches(*o->second, fullKey, pos0)) {
            auto moved = std::move(o->second);
            m_sessions.erase(o);
            auto& slot = m_sessions[key];
            slot = std::move(moved);
            slot->length = pos0;
            slot->used = ++m_clock;
            return *slot;
        }
    }
    if (!m_resync) {
        OPENVINO_THROW("DSL contract: the call continues a sequence at position ",
                       pos0,
                       ", but the kernels hold ",
                       s ? std::to_string(s->length) + " positions" : std::string("no sequence"),
                       " for these KV buffers (and no other sequence matches their K at position ",
                       pos0 - 1,
                       "); the host must start a sequence at position 0 (NPU_DSL_RESYNC=0)");
    }
    auto& r = sessionOf(key);
    resync(r, pos0, host);
    r.used = ++m_clock;
    return r;
}

void ContractEngine::resync(ContractSession& s, std::uint32_t pos0, const HostKv& host) {
    // the session's caches from the host's: every position < pos0 of a full layer (host slot p), the last host.ring
    // positions of a sliding layer (host slot p % host.ring; the earlier ones are outside every later query's window)
    const auto& g = m_geometry;
    OPENVINO_ASSERT(host.ring >= g.window,
                    "DSL contract: a resync at position ",
                    pos0,
                    " needs the host's sliding-layer ring (host_ring of the blob, at least the window ",
                    g.window,
                    "), the blob gives ",
                    host.ring);
    OPENVINO_ASSERT(host.k.size() == g.kvLayers && host.v.size() == g.kvLayers,
                    "DSL contract: a resync needs the K / V of every KV layer");
    const std::size_t D = g.headDim;
    for (std::uint32_t l = 0; l < g.kvLayers; ++l) {
        const auto& hk = host.k[l];
        const auto& hv = host.v[l];
        OPENVINO_ASSERT(hk.data && hv.data, "DSL contract: a resync needs f16 past_key_values of layer ", l);
        const std::uint64_t first = g.full(l) || pos0 <= host.ring ? 0 : pos0 - host.ring;
        const std::uint64_t slots = s.slots[l];
        for (std::uint64_t p = first; p < pos0; ++p) {
            const std::uint64_t hs = g.full(l) ? p : p % host.ring;
            OPENVINO_ASSERT(hs < hk.positions && hs < hv.positions,
                            "DSL contract: a resync of layer ",
                            l,
                            " needs slot ",
                            hs,
                            " of the host's KV, the call's past has ",
                            hk.positions);
            const std::uint64_t mine = g.slot(l, p);
            const bool mirrored = !g.full(l) && mine < g.ringMirror;
            for (std::uint32_t h = 0; h < g.kvHeads; ++h) {
                const ov::float16* kr = hk.row(h, hs);
                const ov::float16* vr = hv.row(h, hs);
                ov::float16* kc = s.k[l] + std::uint64_t(h) * slots * D;
                ov::float16* vc = s.vt[l] + std::uint64_t(h) * D * slots;
                std::memcpy(kc + mine * D, kr, D * 2);
                if (mirrored) {
                    std::memcpy(kc + (mine + g.ringSlots) * D, kr, D * 2);
                }
                for (std::size_t d = 0; d < D; ++d) {
                    vc[d * slots + mine] = vr[d];
                    if (mirrored) {
                        vc[d * slots + mine + g.ringSlots] = vr[d];
                    }
                }
            }
        }
    }
    s.length = pos0;
    ++m_resyncs;
    Logger("NPUDSLContract", Logger::global().level())
        .info("resync %llu: the kernels' caches of %u positions rebuilt from the host's KV",
              static_cast<unsigned long long>(m_resyncs),
              pos0);
}

void ContractEngine::fill(ContractSession& s, const ov::float16* rows, std::uint32_t n, std::uint32_t pos0) {
    const auto& g = m_geometry;
    const auto& api = s.session->api();
    auto* h = s.session->handle();
    for (std::uint32_t r0 = 0; r0 < n; r0 += g.maxTokens) {
        const std::uint32_t m = (std::min)(g.maxTokens, n - r0);
        std::memcpy(s.hrows, rows + std::size_t(r0) * g.hidden, std::size_t(m) * g.hidden * 2);
        s.session->check(api.stage_set(h, stage_fill, "n_prompt", m), "hfill n_prompt");
        s.session->check(api.stage_set(h, stage_fill, "pos0", pos0 + r0), "hfill pos0");
        s.session->check(api.stage_run(h, stage_fill, 0), "hfill");
    }
}

void ContractEngine::decode(ContractSession& s, const ov::float16* row, std::uint32_t pos, ov::float16* hidden) {
    const auto& api = s.session->api();
    auto* h = s.session->handle();
    std::memcpy(s.hin, row, std::size_t(m_geometry.hidden) * 2);
    s.session->check(api.stage_set(h, stage_decode, "pos", pos), "hdecode pos");
    s.session->check(api.stage_run(h, stage_decode, 0), "hdecode");
    std::memcpy(hidden, s.hout, std::size_t(m_geometry.hidden) * 2);
}

}  // namespace intel_npu::dsl
