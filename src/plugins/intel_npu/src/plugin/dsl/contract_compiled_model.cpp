// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "dsl/contract_compiled_model.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <ostream>

#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "openvino/runtime/properties.hpp"

namespace intel_npu::dsl {

namespace {

std::shared_ptr<ov::Model> make_model(const ContractDesc& d) {
    ov::ParameterVector params;
    ov::ResultVector results;
    for (const auto& p : d.inputs) {
        auto param = std::make_shared<ov::op::v0::Parameter>(p.type, p.shape);
        param->set_friendly_name(p.friendlyName);
        param->output(0).get_tensor().set_names(p.names);
        params.push_back(std::move(param));
    }
    // a result needs a parent: a one-element constant, its tensor replaced by one of the port's shape and names
    for (const auto& p : d.outputs) {
        auto dummy = std::make_shared<ov::op::v0::Constant>(p.type, ov::Shape{1});
        auto result = std::make_shared<ov::op::v0::Result>(dummy);
        result->output(0).set_tensor_ptr(std::make_shared<ov::descriptor::Tensor>(p.type, p.shape, p.names));
        result->set_friendly_name(p.friendlyName);
        results.push_back(std::move(result));
    }
    auto model = std::make_shared<ov::Model>(results, params, d.model + "_" + d.role);
    return model;
}

std::string text_property(const ov::AnyMap& properties, const std::string& key) {
    const auto it = properties.find(key);
    return it == properties.end() ? std::string() : it->second.as<std::string>();
}

// A row of `n` values of any of the port types the graphs use, as f16
void to_f16(const ov::ITensor& t, std::size_t offset, std::size_t n, ov::float16* out) {
    const auto type = t.get_element_type();
    if (type == ov::element::f16) {
        std::memcpy(out, static_cast<const ov::float16*>(t.data()) + offset, n * 2);
    } else if (type == ov::element::f32) {
        const float* in = static_cast<const float*>(t.data()) + offset;
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = ov::float16(in[i]);
        }
    } else {
        OPENVINO_THROW("DSL contract: an input of type ", type, " where f32 or f16 is expected");
    }
}

float value_at(const ov::ITensor& t, std::size_t index) {
    const auto type = t.get_element_type();
    if (type == ov::element::f32) {
        return static_cast<const float*>(t.data())[index];
    }
    if (type == ov::element::f16) {
        return static_cast<float>(static_cast<const ov::float16*>(t.data())[index]);
    }
    OPENVINO_THROW("DSL contract: a mask of type ", type);
}

std::int64_t int_at(const ov::ITensor& t, std::size_t index) {
    const auto type = t.get_element_type();
    if (type == ov::element::i32) {
        return static_cast<const std::int32_t*>(t.data())[index];
    }
    if (type == ov::element::i64) {
        return static_cast<const std::int64_t*>(t.data())[index];
    }
    OPENVINO_THROW("DSL contract: position_ids of type ", type);
}

void zero(ov::ITensor& t) {
    std::memset(t.data(), 0, t.get_byte_size());
}

}  // namespace

ContractCompiledModel::ContractCompiledModel(ContractDesc desc,
                                             std::vector<char> blob,
                                             const std::shared_ptr<const ov::IPlugin>& plugin,
                                             const ov::AnyMap& properties)
    : ContractCompiledModel(make_model(desc), std::move(desc), std::move(blob), plugin, properties) {}

ContractCompiledModel::ContractCompiledModel(std::shared_ptr<ov::Model> model,
                                             ContractDesc desc,
                                             std::vector<char> blob,
                                             const std::shared_ptr<const ov::IPlugin>& plugin,
                                             const ov::AnyMap& properties)
    : ov::ICompiledModel(model, plugin),
      m_model(std::move(model)),
      m_desc(std::move(desc)),
      m_blob(std::move(blob)) {
    // an input the kernels do not take (a LoRA adapter's lora_embedding*, ...) is refused: they would run without it
    if (m_desc.role != "keeper") {
        for (const auto& p : m_desc.inputs) {
            const bool known = std::any_of(p.names.begin(), p.names.end(), [](const std::string& n) {
                return n == "embeddings" || n == "position_ids" || n == "attention_mask_global" ||
                       n == "attention_mask_local" || n.rfind("past_key_values.", 0) == 0;
            });
            OPENVINO_ASSERT(known,
                            "DSL contract: unsupported input ",
                            p.friendlyName,
                            " (the DSL kernels take embeddings, position_ids, the attention masks and past_key_values; "
                            "LoRA adapters are not supported)");
        }
    }
    const auto core = plugin->get_core();
    OPENVINO_ASSERT(core, "DSL contract: the plugin has no core (it must be loaded by an ov::Core)");
    const auto package = resolve_package(m_desc, text_property(properties, ov::weights_path.name()));
    // the keeper's engine too: it holds the weights while the host switches tiers, as the NPUW keeper does
    m_engine = ContractEngine::open(package, m_desc, core.get());
}

std::shared_ptr<ov::ICompiledModel> ContractCompiledModel::try_import(const char* data,
                                                                      std::size_t size,
                                                                      const std::shared_ptr<const ov::IPlugin>& plugin,
                                                                      const ov::AnyMap& properties) {
    if (!is_contract_blob(data, size)) {
        return nullptr;
    }
    auto desc = parse_contract(data, size);
    return std::make_shared<ContractCompiledModel>(std::move(desc),
                                                   std::vector<char>(data, data + size),
                                                   plugin,
                                                   properties);
}

void ContractCompiledModel::export_model(std::ostream& stream) const {
    stream.write(m_blob.data(), static_cast<std::streamsize>(m_blob.size()));
}

ov::Any ContractCompiledModel::get_property(const std::string& name) const {
    if (name == ov::supported_properties.name()) {
        return decltype(ov::supported_properties)::value_type{
            ov::PropertyName{ov::supported_properties.name(), ov::PropertyMutability::RO},
            ov::PropertyName{ov::model_name.name(), ov::PropertyMutability::RO},
            ov::PropertyName{ov::execution_devices.name(), ov::PropertyMutability::RO},
            ov::PropertyName{ov::loaded_from_cache.name(), ov::PropertyMutability::RO},
            ov::PropertyName{ov::optimal_number_of_infer_requests.name(), ov::PropertyMutability::RO}};
    }
    if (name == ov::model_name.name()) {
        return decltype(ov::model_name)::value_type{m_model->get_friendly_name()};
    }
    if (name == ov::execution_devices.name()) {
        return decltype(ov::execution_devices)::value_type{"NPU"};
    }
    if (name == ov::loaded_from_cache.name()) {
        return true;
    }
    if (name == ov::optimal_number_of_infer_requests.name()) {
        return decltype(ov::optimal_number_of_infer_requests)::value_type{1};
    }
    OPENVINO_THROW("DSL contract: unsupported compiled-model property ", name);
}

std::shared_ptr<ov::ISyncInferRequest> ContractCompiledModel::create_sync_infer_request() const {
    return std::make_shared<ContractInferRequest>(
        std::static_pointer_cast<const ContractCompiledModel>(shared_from_this()));
}

ContractInferRequest::ContractInferRequest(const std::shared_ptr<const ContractCompiledModel>& compiledModel)
    : ov::ISyncInferRequest(compiledModel),
      m_compiledModel(compiledModel) {
    auto alloc = [this](const ov::Output<const ov::Node>& port) {
        allocate_tensor(port, [&port](ov::SoPtr<ov::ITensor>& t) {
            t = ov::make_tensor(port.get_element_type(), port.get_shape());
        });
    };
    for (const auto& p : get_inputs()) {
        alloc(p);
    }
    for (const auto& p : get_outputs()) {
        alloc(p);
    }
}

ov::SoPtr<ov::ITensor> ContractInferRequest::input(const std::string& name) const {
    for (const auto& p : get_inputs()) {
        if (p.get_names().count(name)) {
            return get_tensor(p);
        }
    }
    return {};
}

ov::SoPtr<ov::ITensor> ContractInferRequest::output(const std::string& name) const {
    for (const auto& p : get_outputs()) {
        if (p.get_names().count(name)) {
            return get_tensor(p);
        }
    }
    return {};
}

void ContractInferRequest::infer() {
    const auto& desc = m_compiledModel->desc();
    if (desc.role == "keeper") {
        return;
    }
    auto& engine = *m_compiledModel->engine();
    const auto& g = engine.geometry();
    const bool exactRows = [] {
        const char* v = std::getenv("NPU_DSL_PREFILL_EXACT_ROWS");
        return v && std::string(v) == "1";
    }();

    const auto emb = input("embeddings");
    const auto pos = input("position_ids");
    const auto maskLocal = input("attention_mask_local");
    const auto pastKey0 = input("past_key_values.0.key");
    OPENVINO_ASSERT(
        emb && pos && maskLocal && pastKey0,
        "DSL contract: the graph lacks embeddings, position_ids, attention_mask_local or past_key_values.0.key");
    const auto& es = emb->get_shape();
    OPENVINO_ASSERT(es.size() == 3 && es[0] == 1 && es[2] == g.hidden,
                    "DSL contract: embeddings must be [1, S, ",
                    g.hidden,
                    "]");
    const std::size_t S = es[1];
    OPENVINO_ASSERT(emb->is_continuous() && pos->is_continuous() && maskLocal->is_continuous(),
                    "DSL contract: embeddings, position_ids and attention_mask_local must be dense tensors");

    // the call's rows: consecutive positions from pos0, the valid ones a prefix (a row is valid when its own column of
    // the sliding mask is 0)
    OPENVINO_ASSERT(pos->get_size() == S, "DSL contract: position_ids must hold S = ", S, " positions");
    const std::int64_t pos0 = int_at(*pos, 0);
    OPENVINO_ASSERT(pos0 >= 0, "DSL contract: a negative position");
    for (std::size_t r = 1; r < S; ++r) {
        OPENVINO_ASSERT(int_at(*pos, r) == pos0 + static_cast<std::int64_t>(r),
                        "DSL contract: position_ids must be consecutive from the first");
    }
    const auto& ms = maskLocal->get_shape();
    OPENVINO_ASSERT(ms.size() == 4 && ms[2] == S && ms.back() >= S,
                    "DSL contract: attention_mask_local must be [1, 1, S, past + S]");
    const std::size_t past = ms.back() - S;
    std::size_t n = 0;
    for (std::size_t r = 0; r < S; ++r) {
        const bool valid = value_at(*maskLocal, r * ms.back() + past + r) == 0.0f;
        OPENVINO_ASSERT(!valid || n == r, "DSL contract: the valid rows of a call must be a prefix");
        n += valid ? 1 : 0;
    }
    OPENVINO_ASSERT(n > 0, "DSL contract: a call without a valid row");
    OPENVINO_ASSERT(pos0 + static_cast<std::int64_t>(n) <= g.maxSeq,
                    "DSL contract: positions up to ",
                    pos0 + static_cast<std::int64_t>(n) - 1,
                    "; the kernels' tables hold ",
                    g.maxSeq);

    m_rows.resize(n * g.hidden);
    to_f16(*emb, 0, n * g.hidden, m_rows.data());

    const auto hidden = output("hidden_states");
    std::vector<ov::SoPtr<ov::ITensor>> dk(g.kvLayers), dv(g.kvLayers);
    for (std::uint32_t i = 0; i < g.kvLayers; ++i) {
        dk[i] = output("updated_key_values." + std::to_string(i) + ".key");
        dv[i] = output("updated_key_values." + std::to_string(i) + ".value");
        OPENVINO_ASSERT(dk[i] && dv[i], "DSL contract: the graph lacks the K / V outputs of layer ", i);
        OPENVINO_ASSERT(dk[i]->is_continuous() && dv[i]->is_continuous(),
                        "DSL contract: the K / V outputs must be dense tensors");
        OPENVINO_ASSERT(dk[i]->get_element_type() == ov::element::f16 || dk[i]->get_element_type() == ov::element::f32,
                        "DSL contract: K / V outputs must be f16 or f32");
    }
    for (const auto& p :
         get_outputs()) {  // the split graph's residual tap (and anything else the contract does not produce) is zero
        const auto& names = p.get_names();
        const bool known =
            names.count("hidden_states") || std::any_of(names.begin(), names.end(), [](const std::string& s) {
                return s.rfind("updated_key_values.", 0) == 0;
            });
        if (!known) {
            zero(*get_tensor(p));
        }
    }

    // the host's KV (f16 views, ROIs allowed): the first full layer's K is checked, every layer's read on a resync
    HostKv host;
    host.ring = desc.hostRing;
    host.k.resize(g.kvLayers);
    host.v.resize(g.kvLayers);
    auto view = [&](const std::string& name, KeyView& kv) {
        const auto t = input(name);
        if (!t || t->get_element_type() != ov::element::f16) {
            return;
        }
        const auto& sh = t->get_shape();
        const auto st = t->get_strides();
        OPENVINO_ASSERT(sh.size() == 4 && sh[1] == g.kvHeads && sh[3] == g.headDim && st[3] == 2,
                        "DSL contract: ",
                        name,
                        " must be [1, NK, T, D] with dense rows");
        kv.data = static_cast<const std::uint8_t*>(t->data());
        kv.positions = sh[2];
        kv.headStride = st[1];
        kv.posStride = st[2];
    };
    for (std::uint32_t i = 0; i < g.kvLayers; ++i) {
        view("past_key_values." + std::to_string(i) + ".key", host.k[i]);
        view("past_key_values." + std::to_string(i) + ".value", host.v[i]);
    }
    std::lock_guard<std::mutex> lock(engine.mutex());
    auto& s = engine.resolve(pastKey0->data(), static_cast<std::uint32_t>(pos0), host);
    const auto p0 = static_cast<std::uint32_t>(pos0);
    const auto nn = static_cast<std::uint32_t>(n);

    auto writeHidden = [&](std::size_t r) {
        if (hidden->get_element_type() == ov::element::f16) {
            std::memcpy(static_cast<ov::float16*>(hidden->data()) + r * g.hidden, m_hidden.data(), g.hidden * 2);
        } else {
            float* out = static_cast<float*>(hidden->data()) + r * g.hidden;
            for (std::uint32_t i = 0; i < g.hidden; ++i) {
                out[i] = static_cast<float>(m_hidden[i]);
            }
        }
    };
    m_hidden.resize(g.hidden);
    if (hidden) {
        OPENVINO_ASSERT(hidden->is_continuous(), "DSL contract: hidden_states must be a dense tensor");
        zero(*hidden);
    }
    if (desc.role == "decode") {
        OPENVINO_ASSERT(hidden, "DSL contract: the decode graph has no hidden_states");
        engine.decode(s, m_rows.data(), p0, m_hidden.data());
        writeHidden(0);
    } else if (desc.role == "split") {
        engine.fill(s, m_rows.data(), nn, p0);
    } else {  // prefill: the rows before the last valid one only fill the caches; the last goes through decode for its
              // hidden state
        OPENVINO_ASSERT(hidden, "DSL contract: the prefill graph has no hidden_states");
        const std::uint32_t last = exactRows ? 0 : nn - 1;
        engine.fill(s, m_rows.data(), last, p0);
        for (std::uint32_t r = last; r < nn; ++r) {
            engine.decode(s, m_rows.data() + std::size_t(r) * g.hidden, p0 + r, m_hidden.data());
            writeHidden(r);
        }
    }
    s.length = p0 + nn;

    // the deltas: updated_key_values.<i>[0, :, r, :] = the kernels' K / V of position pos0 + r (the pad rows zero)
    const std::size_t D = g.headDim;
    for (std::uint32_t i = 0; i < g.kvLayers; ++i) {
        auto& k = *dk[i];
        auto& v = *dv[i];
        zero(k);
        zero(v);
        const auto& ksh = k.get_shape();
        OPENVINO_ASSERT(ksh.size() == 4 && ksh[1] == g.kvHeads && ksh[2] == S && ksh[3] == D,
                        "DSL contract: a K / V output must be [1, NK, S, D]");
        const bool f16 = k.get_element_type() == ov::element::f16;
        const std::uint64_t slots = s.slots[i];
        for (std::uint32_t h = 0; h < g.kvHeads; ++h) {
            const ov::float16* kc = s.k[i] + std::uint64_t(h) * slots * D;
            const ov::float16* vc = s.vt[i] + std::uint64_t(h) * D * slots;
            for (std::uint32_t r = 0; r < nn; ++r) {
                const std::uint64_t slot = g.slot(i, p0 + r);
                const std::size_t o = (std::size_t(h) * S + r) * D;
                if (f16) {
                    auto* ko = static_cast<ov::float16*>(k.data()) + o;
                    auto* vo = static_cast<ov::float16*>(v.data()) + o;
                    std::memcpy(ko, kc + slot * D, D * 2);
                    for (std::size_t d = 0; d < D; ++d) {
                        vo[d] = vc[d * slots + slot];
                    }
                } else {
                    auto* ko = static_cast<float*>(k.data()) + o;
                    auto* vo = static_cast<float*>(v.data()) + o;
                    for (std::size_t d = 0; d < D; ++d) {
                        ko[d] = static_cast<float>(kc[slot * D + d]);
                        vo[d] = static_cast<float>(vc[d * slots + slot]);
                    }
                }
            }
        }
    }
}

}  // namespace intel_npu::dsl
