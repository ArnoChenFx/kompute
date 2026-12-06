// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifdef KOMPUTE_OPT_WEBGPU

#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include <webgpu/webgpu_cpp.h>

#ifndef KOMPUTE_DISABLE_VK_DEBUG_LAYERS
#define KOMPUTE_DISABLE_VK_DEBUG_LAYERS 1
#endif

#ifndef VK_EXT_SCALAR_BLOCK_LAYOUT_EXTENSION_NAME
#define VK_EXT_SCALAR_BLOCK_LAYOUT_EXTENSION_NAME "VK_EXT_scalar_block_layout"
#endif

namespace kp {
class Memory;
class OpBase;
typedef std::array<uint32_t, 3> Workgroup;
typedef std::vector<float> Constants;
} // namespace kp

// WebGPU backend compatibility types preserving Vulkan-style Kompute signatures
namespace vk {

enum class PhysicalDeviceType : uint32_t
{
    eOther = 0,
    eIntegratedGpu = 1,
    eDiscreteGpu = 2,
    eVirtualGpu = 3,
    eCpu = 4
};

enum class MemoryHeapFlagBits : uint32_t
{
    eDeviceLocal = 1u << 0
};

struct MemoryHeapFlags
{
    uint32_t mask = 0;
    constexpr MemoryHeapFlags() = default;
    constexpr MemoryHeapFlags(uint32_t m) : mask(m) {}
    constexpr MemoryHeapFlags(MemoryHeapFlagBits bit)
      : mask(static_cast<uint32_t>(bit))
    {
    }
    constexpr MemoryHeapFlags operator|(MemoryHeapFlags other) const
    {
        return MemoryHeapFlags(mask | other.mask);
    }
    constexpr uint32_t operator&(MemoryHeapFlags other) const
    {
        return mask & other.mask;
    }
    explicit constexpr operator bool() const { return mask != 0; }
};

struct MemoryHeap
{
    size_t size = 0;
    MemoryHeapFlags flags;
};

struct PhysicalDeviceMemoryProperties
{
    uint32_t memoryHeapCount = 1;
    MemoryHeap memoryHeaps[16]{};
};

struct PhysicalDeviceLimits
{
    uint32_t maxComputeWorkGroupCount[3] = { 65535, 65535, 65535 };
    uint32_t maxComputeWorkGroupInvocations = 256;
    uint32_t maxComputeWorkGroupSize[3] = { 256, 256, 64 };
};

struct PhysicalDeviceProperties
{
    PhysicalDeviceType deviceType = PhysicalDeviceType::eDiscreteGpu;
    std::array<char, 256> deviceName{};
    uint32_t apiVersion = 0;
    uint32_t driverVersion = 0;
    uint32_t vendorID = 0;
    uint32_t deviceID = 0;
    PhysicalDeviceLimits limits{};
};

enum class AccessFlagBits : uint32_t
{
    eNone = 0,
    eShaderRead = 1u << 0,
    eShaderWrite = 1u << 1,
    eTransferRead = 1u << 2,
    eTransferWrite = 1u << 3,
    eHostRead = 1u << 4,
    eHostWrite = 1u << 5,
    eMemoryRead = 1u << 6,
    eMemoryWrite = 1u << 7
};

enum class PipelineStageFlagBits : uint32_t
{
    eAllCommands = 1u << 0,
    eComputeShader = 1u << 1,
    eTransfer = 1u << 2,
    eHost = 1u << 3
};

enum class ImageTiling : uint32_t
{
    eOptimal = 0,
    eLinear = 1
};

enum class DescriptorType : uint32_t
{
    eStorageBuffer = 0,
    eStorageImage = 1
};

enum class QueueFlagBits : uint32_t
{
    eCompute = 1u << 0
};

struct QueueFlags
{
    uint32_t mask = 0;
    constexpr QueueFlags() = default;
    constexpr QueueFlags(uint32_t m) : mask(m) {}
    constexpr QueueFlags(QueueFlagBits bit)
      : mask(static_cast<uint32_t>(bit))
    {
    }
    constexpr uint32_t operator&(QueueFlags other) const
    {
        return mask & other.mask;
    }
    explicit constexpr operator bool() const { return mask != 0; }
};

struct QueueFamilyProperties
{
    QueueFlags queueFlags{ QueueFlagBits::eCompute };
    uint32_t queueCount = 1;
};

enum class ImageLayout : uint32_t
{
    eUndefined = 0,
    eGeneral = 1,
    eTransferSrcOptimal = 2,
    eTransferDstOptimal = 3
};

enum class Format : uint32_t
{
    eUndefined = 0,
    eR8G8B8A8Unorm = 1,
    eR32Sfloat = 2
};

using DeviceSize = uint64_t;
using BufferUsageFlags = uint32_t;
using ImageUsageFlags = uint32_t;
using MemoryPropertyFlags = uint32_t;

struct PhysicalDevice;

struct Instance
{
    wgpu::Instance instance;
    std::vector<PhysicalDevice> enumeratePhysicalDevices() const;
};

struct PhysicalDevice
{
    wgpu::Adapter adapter;
    PhysicalDeviceProperties properties;
    PhysicalDeviceMemoryProperties memoryProperties;

    PhysicalDeviceProperties getProperties() const { return properties; }
    PhysicalDeviceMemoryProperties getMemoryProperties() const
    {
        return memoryProperties;
    }
    std::vector<QueueFamilyProperties> getQueueFamilyProperties() const
    {
        return { QueueFamilyProperties{} };
    }
};

inline std::vector<PhysicalDevice>
Instance::enumeratePhysicalDevices() const
{
    return { PhysicalDevice{} };
}

struct Queue
{
    wgpu::Queue queue;
};

struct Device
{
    wgpu::Instance instance;
    wgpu::Adapter adapter;
    wgpu::Device device;
    wgpu::Queue queue;
};

struct DeviceMemory
{
    std::vector<uint8_t> hostData;
    wgpu::Buffer stagingReadback;
    uint64_t gpuByteSize = 0;
};

struct Buffer
{
    wgpu::Buffer buffer;
    uint64_t byteSize = 0;
};

struct Image
{
    wgpu::Texture texture;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t channels = 0;
    uint64_t byteSize = 0;
};

struct ImageView
{
    wgpu::TextureView view;
};

struct ShaderModule
{
    wgpu::ShaderModule module;
    bool hasPushConstants = false;
    uint32_t pushBinding = 31;
    std::vector<uint32_t> storageBindings;
    uint32_t readWriteMask = 0;
};

struct Pipeline
{
    wgpu::ComputePipeline pipeline;
};

struct PipelineLayout
{
    wgpu::PipelineLayout layout;
};

struct PipelineCache
{
};

struct DescriptorSetLayout
{
    wgpu::BindGroupLayout layout;
};

struct DescriptorPool
{
};

struct DescriptorSet
{
    wgpu::BindGroup bindGroup;
};

struct DescriptorBufferInfo
{
};

struct DescriptorImageInfo
{
};

struct WriteDescriptorSet
{
};

struct CommandPool
{
};

struct Fence
{
};

struct QueryPool
{
};

struct SubmitInfo
{
};

struct PendingReadback
{
    wgpu::Buffer staging;
    void* hostDst = nullptr;
    size_t byteSize = 0;
    size_t alignedSize = 0;
    size_t rowBytes = 0;
    size_t alignedRowBytes = 0;
    uint32_t rowCount = 1;
    wgpu::Future future{};
};

struct CommandBuffer
{
    wgpu::Device device;
    wgpu::Queue queue;
    wgpu::CommandEncoder encoder;
    wgpu::ComputePassEncoder pass;
    std::vector<wgpu::Buffer> pendingStagingKeepalive;
    std::vector<PendingReadback> pendingReadbacks;
    std::vector<kp::Memory*> hostSyncObjects;
    std::vector<std::shared_ptr<kp::OpBase>> recordedOps;
    bool hasCommands = false;

    void ensurePass() const
    {
        auto* self = const_cast<CommandBuffer*>(this);
        if (!self->pass && self->encoder) {
            self->pass = self->encoder.BeginComputePass();
        }
    }

    void endPass() const
    {
        auto* self = const_cast<CommandBuffer*>(this);
        if (self->pass) {
            self->pass.End();
            self->pass = nullptr;
        }
    }
};

using BufferCopy = uint32_t;
using BufferImageCopy = uint32_t;
using ImageCopy = uint32_t;

} // namespace vk

#else

#include <vulkan/vulkan.hpp>

// Typedefs to simplify interaction with core types
namespace kp {
typedef std::array<uint32_t, 3> Workgroup;
typedef std::vector<float> Constants;
}

// Must be after vulkan is included
#ifndef KOMPUTE_VK_API_VERSION
#ifndef KOMPUTE_VK_API_MAJOR_VERSION
#define KOMPUTE_VK_API_MAJOR_VERSION 1
#endif // KOMPUTE_VK_API_MAJOR_VERSION
#ifndef KOMPUTE_VK_API_MINOR_VERSION
#define KOMPUTE_VK_API_MINOR_VERSION 1
#endif // KOMPUTE_VK_API_MINOR_VERSION
#define KOMPUTE_VK_API_VERSION                                                 \
    VK_MAKE_VERSION(                                                           \
      KOMPUTE_VK_API_MAJOR_VERSION, KOMPUTE_VK_API_MINOR_VERSION, 0)
#endif // KOMPUTE_VK_API_VERSION

#endif // KOMPUTE_OPT_WEBGPU

#if defined(KOMPUTE_BUILD_PYTHON)
#include <pybind11/pybind11.h>
namespace py = pybind11;
// from python/src/main.cpp
extern py::object kp_trace, kp_debug, kp_info, kp_warning, kp_error;
#endif
