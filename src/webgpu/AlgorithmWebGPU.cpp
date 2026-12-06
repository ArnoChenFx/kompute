// SPDX-License-Identifier: Apache-2.0

#include "kompute/Algorithm.hpp"
#include "kompute/Image.hpp"
#include "kompute/Tensor.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <stdexcept>
#include <string>

extern "C" {
char* kp_spirv_to_wgsl(const uint32_t* spirv_words,
                       size_t word_count,
                       uint32_t push_binding,
                       const uint32_t* spec_ids,
                       const uint32_t* spec_words,
                       size_t spec_count,
                       uint8_t* out_has_push,
                       char* err_buf,
                       size_t err_buf_len);
void kp_wgsl_free(char* ptr);
}

namespace kp {

namespace {

void
collectWgslBindings(const std::string& wgslSrc,
                    uint32_t pushBinding,
                    std::vector<uint32_t>& outBindings)
{
    size_t pos = 0;
    while ((pos = wgslSrc.find("@binding(", pos)) != std::string::npos) {
        pos += 9;
        uint32_t b = 0;
        bool hasDigits = false;
        while (pos < wgslSrc.size() &&
               std::isdigit(static_cast<unsigned char>(wgslSrc[pos]))) {
            hasDigits = true;
            b = b * 10u + static_cast<uint32_t>(wgslSrc[pos] - '0');
            ++pos;
        }
        if (hasDigits && b != pushBinding) {
            if (std::find(outBindings.begin(), outBindings.end(), b) ==
                outBindings.end()) {
                outBindings.push_back(b);
            }
        }
    }
    std::sort(outBindings.begin(), outBindings.end());
}

wgpu::BindGroup
createAlgorithmBindGroup(const wgpu::Device& device,
                         const wgpu::BindGroupLayout& layout,
                         const std::vector<std::shared_ptr<Memory>>& memObjects,
                         const vk::ShaderModule& shaderMod,
                         const void* pushData,
                         uint32_t pushBytes,
                         std::vector<wgpu::Buffer>& keepalive)
{
    std::vector<wgpu::BindGroupEntry> entries;
    entries.reserve(shaderMod.storageBindings.size() + 1);

    for (const uint32_t b : shaderMod.storageBindings) {
        if (b >= memObjects.size() || !memObjects[b]) {
            throw std::runtime_error(
              "Kompute WebGPU missing bound memory object at binding");
        }
        const std::shared_ptr<Memory>& mem = memObjects[b];
        wgpu::BindGroupEntry entry{};
        entry.binding = b;
        if (mem->type() == Memory::Type::eImage) {
            auto img = std::static_pointer_cast<Image>(mem);
            // View is stored inside mPrimaryImage->texture view
            auto tex = img->getPrimaryImage();
            if (!tex || !tex->texture) {
                throw std::runtime_error("Kompute WebGPU uninitialized Image");
            }
            entry.textureView = tex->texture.CreateView();
        } else {
            auto tensor = std::static_pointer_cast<Tensor>(mem);
            auto buf = tensor->getPrimaryBuffer();
            if (!buf || !buf->buffer) {
                throw std::runtime_error("Kompute WebGPU uninitialized Tensor");
            }
            entry.buffer = buf->buffer;
            entry.offset = 0;
            entry.size = buf->byteSize;
        }
        entries.push_back(entry);
    }

    if (shaderMod.hasPushConstants) {
        const uint32_t alignedSize = std::max<uint32_t>(4, (pushBytes + 3u) & ~3u);
        wgpu::BufferDescriptor uDesc{};
        uDesc.size = alignedSize;
        uDesc.usage = wgpu::BufferUsage::Uniform;
        uDesc.mappedAtCreation = true;
        wgpu::Buffer uBuf = device.CreateBuffer(&uDesc);
        if (void* mapped = uBuf.GetMappedRange(0, alignedSize)) {
            std::memset(mapped, 0, alignedSize);
            if (pushData && pushBytes > 0) {
                std::memcpy(mapped, pushData, pushBytes);
            }
        }
        uBuf.Unmap();
        keepalive.push_back(uBuf);

        wgpu::BindGroupEntry pushEntry{};
        pushEntry.binding = shaderMod.pushBinding;
        pushEntry.buffer = uBuf;
        pushEntry.offset = 0;
        pushEntry.size = alignedSize;
        entries.push_back(pushEntry);
    }

    wgpu::BindGroupDescriptor bgDesc{};
    bgDesc.layout = layout;
    bgDesc.entryCount = entries.size();
    bgDesc.entries = entries.data();
    return device.CreateBindGroup(&bgDesc);
}

} // namespace

Algorithm::~Algorithm() noexcept
{
    this->destroy();
}

bool
Algorithm::isInit()
{
    return this->mPipeline && this->mPipeline->pipeline &&
           this->mDescriptorSetLayout && this->mDescriptorSetLayout->layout &&
           this->mShaderModule && this->mShaderModule->module;
}

void
Algorithm::destroy()
{
    if (this->mPushConstantsData) {
        free(this->mPushConstantsData);
        this->mPushConstantsData = nullptr;
        this->mPushConstantsSize = 0;
        this->mPushConstantsDataTypeMemorySize = 0;
    }
    if (this->mSpecializationConstantsData) {
        free(this->mSpecializationConstantsData);
        this->mSpecializationConstantsData = nullptr;
        this->mSpecializationConstantsSize = 0;
        this->mSpecializationConstantsDataTypeMemorySize = 0;
    }

    this->mPipeline = nullptr;
    this->mFreePipeline = false;
    this->mPipelineCache = nullptr;
    this->mFreePipelineCache = false;
    this->mPipelineLayout = nullptr;
    this->mFreePipelineLayout = false;
    this->mShaderModule = nullptr;
    this->mFreeShaderModule = false;
    this->mDescriptorSet = nullptr;
    this->mFreeDescriptorSet = false;
    this->mDescriptorSetLayout = nullptr;
    this->mFreeDescriptorSetLayout = false;
    this->mDescriptorPool = nullptr;
    this->mFreeDescriptorPool = false;
}

void
Algorithm::createParameters()
{
    // Pipeline layout is inferred directly from compiled WGSL in createPipeline()
    this->mDescriptorPool = std::make_shared<vk::DescriptorPool>();
    this->mFreeDescriptorPool = true;
    this->mDescriptorSetLayout = std::make_shared<vk::DescriptorSetLayout>();
    this->mFreeDescriptorSetLayout = true;
    this->mDescriptorSet = std::make_shared<vk::DescriptorSet>();
    this->mFreeDescriptorSet = true;
}

void
Algorithm::createShaderModule()
{
    if (!this->mDevice || !this->mDevice->device) {
        throw std::runtime_error("Kompute WebGPU Algorithm device is null");
    }

    const uint32_t pushBinding =
      std::max<uint32_t>(31u, static_cast<uint32_t>(this->mMemObjects.size()));

    std::vector<uint32_t> specIds;
    std::vector<uint32_t> specWords;
    if (this->mSpecializationConstantsSize > 0 &&
        this->mSpecializationConstantsData != nullptr) {
        const auto* rawBytes =
          static_cast<const uint8_t*>(this->mSpecializationConstantsData);
        for (uint32_t i = 0; i < this->mSpecializationConstantsSize; ++i) {
            specIds.push_back(i);
            uint32_t word = 0;
            const size_t copyBytes = std::min<size_t>(
              sizeof(uint32_t), this->mSpecializationConstantsDataTypeMemorySize);
            std::memcpy(
              &word,
              rawBytes + static_cast<size_t>(i) *
                           this->mSpecializationConstantsDataTypeMemorySize,
              copyBytes);
            specWords.push_back(word);
        }
    }

    uint8_t hasPush = 0;
    char errBuf[1024] = {};
    char* wgslRaw = kp_spirv_to_wgsl(this->mSpirv.data(),
                                     this->mSpirv.size(),
                                     pushBinding,
                                     specIds.empty() ? nullptr : specIds.data(),
                                     specWords.empty() ? nullptr : specWords.data(),
                                     specIds.size(),
                                     &hasPush,
                                     errBuf,
                                     sizeof(errBuf));
    if (!wgslRaw) {
        throw std::runtime_error(
          std::string("Kompute WebGPU SPIR-V -> WGSL failed: ") + errBuf);
    }

    const std::string wgslSrc(wgslRaw);
    kp_wgsl_free(wgslRaw);

    wgpu::ShaderSourceWGSL wgslDesc{};
    wgslDesc.code = wgslSrc.c_str();
    wgpu::ShaderModuleDescriptor smDesc{};
    smDesc.nextInChain = &wgslDesc;
    wgpu::ShaderModule shaderMod = this->mDevice->device.CreateShaderModule(&smDesc);
    if (!shaderMod) {
        throw std::runtime_error("Kompute WebGPU CreateShaderModule failed");
    }

    this->mShaderModule = std::make_shared<vk::ShaderModule>();
    this->mShaderModule->module = shaderMod;
    this->mShaderModule->hasPushConstants = (hasPush != 0);
    this->mShaderModule->pushBinding = pushBinding;
    collectWgslBindings(wgslSrc, pushBinding, this->mShaderModule->storageBindings);
    this->mFreeShaderModule = true;
}

void
Algorithm::createPipeline()
{
    if (!this->mShaderModule || !this->mShaderModule->module) {
        throw std::runtime_error("Kompute WebGPU ShaderModule not initialized");
    }

    wgpu::ComputePipelineDescriptor cpDesc{};
    cpDesc.layout = nullptr; // auto-infer storage access & uniform bindings
    cpDesc.compute.module = this->mShaderModule->module;
    cpDesc.compute.entryPoint = "main";

    wgpu::ComputePipeline pipeline =
      this->mDevice->device.CreateComputePipeline(&cpDesc);
    if (!pipeline) {
        throw std::runtime_error("Kompute WebGPU CreateComputePipeline failed");
    }

    this->mPipeline = std::make_shared<vk::Pipeline>();
    this->mPipeline->pipeline = pipeline;
    this->mFreePipeline = true;

    this->mPipelineLayout = std::make_shared<vk::PipelineLayout>();
    this->mFreePipelineLayout = true;
    this->mPipelineCache = std::make_shared<vk::PipelineCache>();
    this->mFreePipelineCache = true;

    if (!this->mDescriptorSetLayout) {
        this->mDescriptorSetLayout = std::make_shared<vk::DescriptorSetLayout>();
        this->mFreeDescriptorSetLayout = true;
    }
    this->mDescriptorSetLayout->layout = pipeline.GetBindGroupLayout(0);
}

void
Algorithm::recordBindCore(const vk::CommandBuffer& commandBuffer)
{
    auto& cmd = const_cast<vk::CommandBuffer&>(commandBuffer);
    for (const std::shared_ptr<Memory>& mem : this->mMemObjects) {
        if (mem && (mem->memoryType() == Memory::MemoryTypes::eHost ||
                    mem->memoryType() == Memory::MemoryTypes::eDeviceAndHost)) {
            if (std::find(cmd.hostSyncObjects.begin(),
                          cmd.hostSyncObjects.end(),
                          mem.get()) == cmd.hostSyncObjects.end()) {
                cmd.hostSyncObjects.push_back(mem.get());
            }
        }
    }

    commandBuffer.ensurePass();
    commandBuffer.pass.SetPipeline(this->mPipeline->pipeline);

    if (!this->mShaderModule->hasPushConstants) {
        wgpu::BindGroup bg = createAlgorithmBindGroup(
          commandBuffer.device,
          this->mDescriptorSetLayout->layout,
          this->mMemObjects,
          *this->mShaderModule,
          nullptr,
          0,
          const_cast<vk::CommandBuffer&>(commandBuffer).pendingStagingKeepalive);
        commandBuffer.pass.SetBindGroup(0, bg);
    }
}

void
Algorithm::recordBindPush(const vk::CommandBuffer& commandBuffer)
{
    if (!this->mShaderModule->hasPushConstants) {
        return;
    }
    commandBuffer.ensurePass();
    const uint32_t pushBytes =
      this->mPushConstantsSize * this->mPushConstantsDataTypeMemorySize;
    wgpu::BindGroup bg = createAlgorithmBindGroup(
      commandBuffer.device,
      this->mDescriptorSetLayout->layout,
      this->mMemObjects,
      *this->mShaderModule,
      this->mPushConstantsData,
      pushBytes,
      const_cast<vk::CommandBuffer&>(commandBuffer).pendingStagingKeepalive);
    commandBuffer.pass.SetBindGroup(0, bg);
}

void
Algorithm::recordDispatch(const vk::CommandBuffer& commandBuffer)
{
    commandBuffer.ensurePass();
    commandBuffer.pass.DispatchWorkgroups(
      this->mWorkgroup[0], this->mWorkgroup[1], this->mWorkgroup[2]);
}

void
Algorithm::setWorkgroup(const Workgroup& workgroup, uint32_t minSize)
{
    if (workgroup[0] > 0) {
        this->mWorkgroup = { workgroup[0],
                             workgroup[1] > 0 ? workgroup[1] : 1,
                             workgroup[2] > 0 ? workgroup[2] : 1 };
    } else {
        this->mWorkgroup = { minSize, 1, 1 };
    }
}

const Workgroup&
Algorithm::getWorkgroup()
{
    return this->mWorkgroup;
}

const std::vector<std::shared_ptr<Memory>>&
Algorithm::getMemObjects()
{
    return this->mMemObjects;
}

} // namespace kp
