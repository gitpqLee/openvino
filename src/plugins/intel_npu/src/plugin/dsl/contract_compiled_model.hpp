// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "dsl/contract.hpp"
#include "openvino/runtime/icompiled_model.hpp"
#include "openvino/runtime/iplugin.hpp"
#include "openvino/runtime/isync_infer_request.hpp"

namespace intel_npu::dsl {

// An imported DSL contract blob (contract_blob.hpp): the graph of its ports, served by the package's engine
// (contract.hpp).
class ContractCompiledModel final : public ov::ICompiledModel {
public:
    ContractCompiledModel(ContractDesc desc,
                          std::vector<char> blob,
                          const std::shared_ptr<const ov::IPlugin>& plugin,
                          const ov::AnyMap& properties);

    void export_model(std::ostream& stream) const override;  // the blob as imported
    std::shared_ptr<const ov::Model> get_runtime_model() const override {
        return m_model;
    }
    void set_property(const ov::AnyMap&) override {}
    ov::Any get_property(const std::string& name) const override;

    const ContractDesc& desc() const {
        return m_desc;
    }
    const std::shared_ptr<ContractEngine>& engine() const {
        return m_engine;
    }

    // Imports `data` when it is a contract blob; null otherwise (the caller goes on to the other formats).
    static std::shared_ptr<ov::ICompiledModel> try_import(const char* data,
                                                          std::size_t size,
                                                          const std::shared_ptr<const ov::IPlugin>& plugin,
                                                          const ov::AnyMap& properties);

protected:
    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override;

private:
    ContractCompiledModel(std::shared_ptr<ov::Model> model,
                          ContractDesc desc,
                          std::vector<char> blob,
                          const std::shared_ptr<const ov::IPlugin>& plugin,
                          const ov::AnyMap& properties);

    std::shared_ptr<ov::Model> m_model;
    ContractDesc m_desc;
    std::vector<char> m_blob;
    std::shared_ptr<ContractEngine> m_engine;
};

class ContractInferRequest final : public ov::ISyncInferRequest {
public:
    explicit ContractInferRequest(const std::shared_ptr<const ContractCompiledModel>& compiledModel);

    void infer() override;
    std::vector<ov::SoPtr<ov::IVariableState>> query_state() const override {
        return {};
    }
    std::vector<ov::ProfilingInfo> get_profiling_info() const override {
        return {};
    }

private:
    ov::SoPtr<ov::ITensor> input(const std::string& name) const;
    ov::SoPtr<ov::ITensor> output(const std::string& name) const;

    std::shared_ptr<const ContractCompiledModel> m_compiledModel;
    std::vector<ov::float16> m_rows, m_hidden;
};

}  // namespace intel_npu::dsl
