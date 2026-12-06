// SPDX-License-Identifier: Apache-2.0

#include "kompute/Manager.hpp"
#include "kompute/logger/Logger.hpp"

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#endif

namespace kp {

namespace {

#ifdef __EMSCRIPTEN__
// clang-format off
EM_ASYNC_JS(int, kp_ensure_webgpu_device_js, (), {
    if (Module['preinitializedWebGPUDevice']) {
        return 1;
    }
    if (typeof navigator === 'undefined' || !navigator.gpu) {
        return 0;
    }
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
        return 0;
    }
    const maxStorage = Math.min(16, (adapter.limits && adapter.limits.maxStorageBuffersPerShaderStage) ? adapter.limits.maxStorageBuffersPerShaderStage : 8);
    const device = await adapter.requestDevice({
        requiredLimits: {
            maxStorageBuffersPerShaderStage: maxStorage,
        },
    });
    Module['preinitializedWebGPUDevice'] = device;
    if (device.adapterInfo && device.adapterInfo.description) {
        Module.__kpWebGpuDeviceName = String(device.adapterInfo.description);
    }
    return 1;
});

EM_JS(void, kp_copy_device_name_js, (char* out_buf, size_t max_len), {
    var name = Module.__kpWebGpuDeviceName || 'WebGPU Compute Device';
    try {
        var dev = Module['preinitializedWebGPUDevice'];
        if (dev && dev.adapterInfo && dev.adapterInfo.description) {
            name = String(dev.adapterInfo.description);
        }
    } catch (e) {}
    stringToUTF8(name, out_buf, max_len);
});

EM_JS(WGPUDevice, kp_import_preinitialized_device_js, (WGPUInstance instancePtr), {
    var dev = Module['preinitializedWebGPUDevice'];
    if (!dev) {
        return 0;
    }
    return WebGPU.importJsDevice(dev, instancePtr);
});
// clang-format on
#endif

wgpu::Instance createWebGpuInstance()
{
    static const wgpu::InstanceFeatureName kFeatures[] = {
        wgpu::InstanceFeatureName::TimedWaitAny,
    };
    wgpu::InstanceLimits limits{};
    limits.timedWaitAnyMaxCount = 64;
    wgpu::InstanceDescriptor desc{};
    desc.requiredFeatureCount = 1;
    desc.requiredFeatures = kFeatures;
    desc.requiredLimits = &limits;
    return wgpu::CreateInstance(&desc);
}

} // namespace

Manager::Manager()
  : Manager(0)
{
}

Manager::Manager(uint32_t physicalDeviceIndex,
                 const std::vector<uint32_t>& familyQueueIndices,
                 const std::vector<std::string>& desiredExtensions)
{
    this->mManageResources = true;

#ifdef KOMPUTE_OPT_THREAD_SAFE_COMPUTE_QUEUE
    this->mSequenceSubmitMutex = std::make_shared<std::mutex>();
#endif

#if !KOMPUTE_OPT_LOG_LEVEL_DISABLED
    logger::setupLogger();
#endif

    this->createInstance();
    this->createDevice(familyQueueIndices, physicalDeviceIndex, desiredExtensions);
}

Manager::Manager(std::shared_ptr<vk::Instance> instance,
                 std::shared_ptr<vk::PhysicalDevice> physicalDevice,
                 std::shared_ptr<vk::Device> device)
{
    this->mManageResources = false;

#ifdef KOMPUTE_OPT_THREAD_SAFE_COMPUTE_QUEUE
    this->mSequenceSubmitMutex = std::make_shared<std::mutex>();
#endif

    this->mInstance = instance;
    this->mPhysicalDevice = physicalDevice;
    this->mDevice = device;

    if (this->mDevice) {
        auto q = std::make_shared<vk::Queue>();
        q->queue = this->mDevice->queue;
        this->mComputeQueueFamilyIndices.push_back(0);
        this->mComputeQueues.push_back(q);
    }

#if !KOMPUTE_OPT_LOG_LEVEL_DISABLED
    logger::setupLogger();
#endif
}

Manager::~Manager()
{
    KP_LOG_DEBUG("Kompute WebGPU Manager Destructor started");
    this->destroy();
}

void
Manager::destroy()
{
    if (this->mDevice == nullptr) {
        return;
    }

    if (this->mManageResources && !this->mManagedSequences.empty()) {
        for (const std::weak_ptr<Sequence>& weakSq : this->mManagedSequences) {
            if (std::shared_ptr<Sequence> sq = weakSq.lock()) {
                sq->destroy();
            }
        }
        this->mManagedSequences.clear();
    }

    if (this->mManageResources && !this->mManagedAlgorithms.empty()) {
        for (const std::weak_ptr<Algorithm>& weakAlg : this->mManagedAlgorithms) {
            if (std::shared_ptr<Algorithm> alg = weakAlg.lock()) {
                alg->destroy();
            }
        }
        this->mManagedAlgorithms.clear();
    }

    if (this->mManageResources && !this->mManagedMemObjects.empty()) {
        for (const std::weak_ptr<Memory>& weakMem : this->mManagedMemObjects) {
            if (std::shared_ptr<Memory> mem = weakMem.lock()) {
                mem->destroy();
            }
        }
        this->mManagedMemObjects.clear();
    }

    this->mComputeQueues.clear();
    this->mComputeQueueFamilyIndices.clear();
    this->mDevice = nullptr;
    this->mPhysicalDevice = nullptr;
    this->mInstance = nullptr;
}

void
Manager::createInstance()
{
    this->mFreeInstance = true;
    this->mInstance = std::make_shared<vk::Instance>();
    this->mInstance->instance = createWebGpuInstance();
    if (!this->mInstance->instance) {
        throw std::runtime_error("Failed to create WebGPU instance");
    }
}

void
Manager::clear()
{
    if (this->mManageResources) {
        this->mManagedMemObjects.erase(
          std::remove_if(begin(this->mManagedMemObjects),
                         end(this->mManagedMemObjects),
                         [](std::weak_ptr<Memory> m) { return m.expired(); }),
          end(this->mManagedMemObjects));
        this->mManagedAlgorithms.erase(
          std::remove_if(begin(this->mManagedAlgorithms),
                         end(this->mManagedAlgorithms),
                         [](std::weak_ptr<Algorithm> a) { return a.expired(); }),
          end(this->mManagedAlgorithms));
        this->mManagedSequences.erase(
          std::remove_if(begin(this->mManagedSequences),
                         end(this->mManagedSequences),
                         [](std::weak_ptr<Sequence> s) { return s.expired(); }),
          end(this->mManagedSequences));
    }
}

void
Manager::createDevice(const std::vector<uint32_t>& /*familyQueueIndices*/,
                      uint32_t /*physicalDeviceIndex*/,
                      const std::vector<std::string>& /*desiredExtensions*/)
{
    if (!this->mInstance || !this->mInstance->instance) {
        throw std::runtime_error("Kompute Manager WebGPU instance is null");
    }

    WGPUDevice rawDevice = nullptr;
#ifdef __EMSCRIPTEN__
    if (!kp_ensure_webgpu_device_js()) {
        throw std::runtime_error("No usable WebGPU device");
    }
    rawDevice = kp_import_preinitialized_device_js(
      this->mInstance->instance.Get());
    if (!rawDevice) {
        rawDevice = emscripten_webgpu_get_device();
    }
#endif
    if (!rawDevice) {
        throw std::runtime_error("Failed to acquire WebGPU device");
    }

    this->mFreeDevice = true;
    this->mPhysicalDevice = std::make_shared<vk::PhysicalDevice>();
    this->mPhysicalDevice->properties.deviceType = vk::PhysicalDeviceType::eDiscreteGpu;
#ifdef __EMSCRIPTEN__
    kp_copy_device_name_js(this->mPhysicalDevice->properties.deviceName.data(),
                           this->mPhysicalDevice->properties.deviceName.size());
#else
    std::snprintf(this->mPhysicalDevice->properties.deviceName.data(),
                  this->mPhysicalDevice->properties.deviceName.size(),
                  "WebGPU Device");
#endif
    this->mPhysicalDevice->memoryProperties.memoryHeapCount = 1;
    this->mPhysicalDevice->memoryProperties.memoryHeaps[0].size = size_t(1) << 30;
    this->mPhysicalDevice->memoryProperties.memoryHeaps[0].flags =
      vk::MemoryHeapFlagBits::eDeviceLocal;

    this->mDevice = std::make_shared<vk::Device>();
    this->mDevice->instance = this->mInstance->instance;
    this->mDevice->device = wgpu::Device::Acquire(rawDevice);
    this->mDevice->queue = this->mDevice->device.GetQueue();

    wgpu::Limits devLimits{};
    if (this->mDevice->device.GetLimits(&devLimits) == wgpu::Status::Success) {
        this->mPhysicalDevice->properties.limits.maxComputeWorkGroupSize[0] =
          devLimits.maxComputeWorkgroupSizeX;
        this->mPhysicalDevice->properties.limits.maxComputeWorkGroupSize[1] =
          devLimits.maxComputeWorkgroupSizeY;
        this->mPhysicalDevice->properties.limits.maxComputeWorkGroupSize[2] =
          devLimits.maxComputeWorkgroupSizeZ;
        this->mPhysicalDevice->properties.limits.maxComputeWorkGroupInvocations =
          devLimits.maxComputeInvocationsPerWorkgroup;
    }

    this->mComputeQueueFamilyIndices.push_back(0);
    auto queue = std::make_shared<vk::Queue>();
    queue->queue = this->mDevice->queue;
    this->mComputeQueues.push_back(queue);
}

std::shared_ptr<Sequence>
Manager::sequence(uint32_t queueIndex, uint32_t totalTimestamps)
{
    std::shared_ptr<std::mutex> submitMutex = nullptr;
#ifdef KOMPUTE_OPT_THREAD_SAFE_COMPUTE_QUEUE
    submitMutex = this->mSequenceSubmitMutex;
#endif
    const uint32_t qIdx = queueIndex < this->mComputeQueues.size() ? queueIndex : 0;
    std::shared_ptr<Sequence> sq{ new kp::Sequence(
      this->mPhysicalDevice,
      this->mDevice,
      this->mComputeQueues[qIdx],
      this->mComputeQueueFamilyIndices[qIdx],
      totalTimestamps,
      submitMutex) };

    if (this->mManageResources) {
        this->mManagedSequences.push_back(sq);
    }
    return sq;
}

vk::PhysicalDeviceProperties
Manager::getDeviceProperties() const
{
    return this->mPhysicalDevice ? this->mPhysicalDevice->getProperties()
                                 : vk::PhysicalDeviceProperties{};
}

std::vector<vk::PhysicalDevice>
Manager::listDevices() const
{
    std::vector<vk::PhysicalDevice> list;
    if (this->mPhysicalDevice) {
        list.push_back(*this->mPhysicalDevice);
    }
    return list;
}

std::shared_ptr<vk::Instance>
Manager::getVkInstance() const
{
    return this->mInstance;
}

} // namespace kp
