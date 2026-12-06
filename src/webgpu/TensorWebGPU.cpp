// SPDX-License-Identifier: Apache-2.0

#include "kompute/Tensor.hpp"
#include "kompute/Image.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace kp {

namespace {
uint64_t
align4_u64(uint64_t value)
{
    return std::max<uint64_t>(4, (value + 3ull) & ~3ull);
}
} // namespace

Tensor::Tensor(std::shared_ptr<vk::PhysicalDevice> physicalDevice,
               std::shared_ptr<vk::Device> device,
               void* data,
               uint32_t elementTotalCount,
               uint32_t elementMemorySize,
               const DataTypes& dataType,
               const MemoryTypes& memoryType)
  : Memory(physicalDevice, device, dataType, memoryType, elementTotalCount, 1)
{
    this->mSize = elementTotalCount;
    this->mDataTypeMemorySize = elementMemorySize;
    this->mDescriptorType = vk::DescriptorType::eStorageBuffer;

    this->reserve();
    this->updateRawData(data);

    // For host-coherent memory types, mirror initial host data straight to the GPU buffer
    if ((memoryType == MemoryTypes::eHost ||
         memoryType == MemoryTypes::eDeviceAndHost) &&
        data != nullptr && this->mPrimaryBuffer && this->mPrimaryBuffer->buffer) {
        const size_t gpuBytes = static_cast<size_t>(this->mPrimaryBuffer->byteSize);
        if (gpuBytes == this->memorySize()) {
            this->mDevice->queue.WriteBuffer(
              this->mPrimaryBuffer->buffer, 0, data, gpuBytes);
        } else {
            std::vector<uint8_t> padded(gpuBytes, 0);
            std::memcpy(padded.data(), data, this->memorySize());
            this->mDevice->queue.WriteBuffer(
              this->mPrimaryBuffer->buffer, 0, padded.data(), gpuBytes);
        }
    }
}

Tensor::Tensor(std::shared_ptr<vk::PhysicalDevice> physicalDevice,
               std::shared_ptr<vk::Device> device,
               uint32_t elementTotalCount,
               uint32_t elementMemorySize,
               const DataTypes& dataType,
               const MemoryTypes& memoryType)
  : Memory(physicalDevice, device, dataType, memoryType, elementTotalCount, 1)
{
    this->mSize = elementTotalCount;
    this->mDataTypeMemorySize = elementMemorySize;
    this->mDescriptorType = vk::DescriptorType::eStorageBuffer;

    this->reserve();
}

Tensor::~Tensor()
{
    if (this->mDevice) {
        this->destroy();
    }
}

void
Tensor::reserve()
{
    if (this->mPrimaryBuffer || this->mPrimaryMemory) {
        this->destroy();
    }
    this->allocateMemoryCreateGPUResources();
}

bool
Tensor::isInit()
{
    return this->mDevice && this->mPrimaryBuffer && this->mPrimaryBuffer->buffer &&
           this->mPrimaryMemory;
}

void
Tensor::allocateMemoryCreateGPUResources()
{
    if (!this->mDevice || !this->mDevice->device) {
        throw std::runtime_error("Kompute WebGPU Tensor device is null");
    }
    const uint64_t byteSize = this->memorySize();
    if (byteSize < 1) {
        throw std::runtime_error(
          "Kompute Tensor attempted to create a zero-sized buffer");
    }
    const uint64_t gpuSize = align4_u64(byteSize);

    wgpu::BufferDescriptor desc{};
    desc.size = gpuSize;
    desc.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst |
                 wgpu::BufferUsage::CopySrc;
    wgpu::Buffer gpuBuf = this->mDevice->device.CreateBuffer(&desc);
    if (!gpuBuf) {
        throw std::runtime_error("Failed to create WebGPU storage buffer");
    }

    this->mPrimaryBuffer = std::make_shared<vk::Buffer>();
    this->mPrimaryBuffer->buffer = gpuBuf;
    this->mPrimaryBuffer->byteSize = gpuSize;
    this->mFreePrimaryBuffer = true;

    this->mPrimaryMemory = std::make_shared<vk::DeviceMemory>();
    this->mPrimaryMemory->gpuByteSize = gpuSize;
    if (this->mMemoryType != MemoryTypes::eStorage) {
        this->mPrimaryMemory->hostData.resize(byteSize, 0);
        this->mRawData = this->mPrimaryMemory->hostData.data();
        this->mUnmapMemory = true;
    }
    this->mFreePrimaryMemory = true;

    if (this->mMemoryType != MemoryTypes::eStorage) {
        this->mStagingBuffer = std::make_shared<vk::Buffer>();
        wgpu::BufferDescriptor rbDesc{};
        rbDesc.size = gpuSize;
        rbDesc.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
        this->mStagingBuffer->buffer = this->mDevice->device.CreateBuffer(&rbDesc);
        this->mStagingBuffer->byteSize = gpuSize;
        this->mFreeStagingBuffer = true;

        this->mStagingMemory = this->mPrimaryMemory;
        this->mFreeStagingMemory = true;
    }
}

void
Tensor::recordCopyFrom(const vk::CommandBuffer& commandBuffer,
                       std::shared_ptr<Tensor> copyFromTensor)
{
    commandBuffer.endPass();
    const uint64_t copySize = std::min(
      this->mPrimaryBuffer->byteSize, copyFromTensor->mPrimaryBuffer->byteSize);
    commandBuffer.encoder.CopyBufferToBuffer(copyFromTensor->mPrimaryBuffer->buffer,
                                             0,
                                             this->mPrimaryBuffer->buffer,
                                             0,
                                             copySize);
}

void
Tensor::recordCopyFrom(const vk::CommandBuffer& commandBuffer,
                       std::shared_ptr<Image> copyFromImage)
{
    commandBuffer.endPass();
    auto imgPtr = copyFromImage->getPrimaryImage();
    if (!imgPtr || !imgPtr->texture) {
        return;
    }
    const uint32_t w = copyFromImage->getX();
    const uint32_t h = copyFromImage->getY();
    const uint32_t ch = copyFromImage->getNumChannels();
    const uint32_t texelBytes = this->dataTypeMemorySize() * ch;
    const uint32_t rowBytes = w * texelBytes;
    const uint32_t alignedRow = ((rowBytes + 255u) & ~255u);

    if (alignedRow == rowBytes) {
        wgpu::BufferDescriptor tempDesc{};
        tempDesc.size = static_cast<uint64_t>(alignedRow) * h;
        tempDesc.usage = wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::CopySrc;
        wgpu::Buffer tempBuf = commandBuffer.device.CreateBuffer(&tempDesc);

        wgpu::TexelCopyTextureInfo src{};
        src.texture = imgPtr->texture;
        wgpu::TexelCopyBufferInfo dst{};
        dst.buffer = tempBuf;
        dst.layout.bytesPerRow = alignedRow;
        dst.layout.rowsPerImage = h;
        wgpu::Extent3D extent{ w, h, 1 };
        commandBuffer.encoder.CopyTextureToBuffer(&src, &dst, &extent);
        commandBuffer.encoder.CopyBufferToBuffer(
          tempBuf, 0, this->mPrimaryBuffer->buffer, 0, this->mPrimaryBuffer->byteSize);
        const_cast<vk::CommandBuffer&>(commandBuffer)
          .pendingStagingKeepalive.push_back(tempBuf);
    } else if ((rowBytes % 4u) == 0u) {
        wgpu::TexelCopyTextureInfo src{};
        src.texture = imgPtr->texture;
        wgpu::TexelCopyBufferInfo dst{};
        dst.buffer = this->mPrimaryBuffer->buffer;
        dst.layout.bytesPerRow = wgpu::kCopyStrideUndefined;
        dst.layout.rowsPerImage = wgpu::kCopyStrideUndefined;
        wgpu::Extent3D extent{ w, 1, 1 };
        for (uint32_t r = 0; r < h; ++r) {
            src.origin = { 0, r, 0 };
            dst.layout.offset = static_cast<uint64_t>(r) * rowBytes;
            commandBuffer.encoder.CopyTextureToBuffer(&src, &dst, &extent);
        }
    } else {
        wgpu::BufferDescriptor tempDesc{};
        tempDesc.size = static_cast<uint64_t>(alignedRow) * h;
        tempDesc.usage = wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::CopySrc;
        wgpu::Buffer tempBuf = commandBuffer.device.CreateBuffer(&tempDesc);

        wgpu::TexelCopyTextureInfo src{};
        src.texture = imgPtr->texture;
        wgpu::TexelCopyBufferInfo dst{};
        dst.buffer = tempBuf;
        dst.layout.bytesPerRow = alignedRow;
        dst.layout.rowsPerImage = h;
        wgpu::Extent3D extent{ w, h, 1 };
        commandBuffer.encoder.CopyTextureToBuffer(&src, &dst, &extent);
        for (uint32_t r = 0; r < h; ++r) {
            commandBuffer.encoder.CopyBufferToBuffer(
              tempBuf,
              static_cast<uint64_t>(r) * alignedRow,
              this->mPrimaryBuffer->buffer,
              static_cast<uint64_t>(r) * rowBytes,
              rowBytes);
        }
        const_cast<vk::CommandBuffer&>(commandBuffer)
          .pendingStagingKeepalive.push_back(tempBuf);
    }
}

void
Tensor::recordCopyFromStagingToDevice(const vk::CommandBuffer& commandBuffer)
{
    if (!this->mRawData || !this->mPrimaryBuffer || !this->mPrimaryBuffer->buffer) {
        return;
    }
    commandBuffer.endPass();

    const size_t byteSize = this->memorySize();
    const uint64_t gpuSize = this->mPrimaryBuffer->byteSize;

    wgpu::BufferDescriptor upDesc{};
    upDesc.size = gpuSize;
    upDesc.usage = wgpu::BufferUsage::CopySrc;
    upDesc.mappedAtCreation = true;
    wgpu::Buffer upBuf = commandBuffer.device.CreateBuffer(&upDesc);
    if (!upBuf) {
        return;
    }
    void* mapped = upBuf.GetMappedRange(0, gpuSize);
    if (mapped) {
        std::memcpy(mapped, this->mRawData, byteSize);
        if (gpuSize > byteSize) {
            std::memset(static_cast<uint8_t*>(mapped) + byteSize, 0, gpuSize - byteSize);
        }
    }
    upBuf.Unmap();

    commandBuffer.encoder.CopyBufferToBuffer(
      upBuf, 0, this->mPrimaryBuffer->buffer, 0, gpuSize);
    const_cast<vk::CommandBuffer&>(commandBuffer)
      .pendingStagingKeepalive.push_back(upBuf);
}

void
Tensor::recordCopyFromDeviceToStaging(const vk::CommandBuffer& commandBuffer)
{
    if (!this->mPrimaryBuffer || !this->mPrimaryBuffer->buffer ||
        !this->mStagingBuffer || !this->mStagingBuffer->buffer || !this->mRawData) {
        return;
    }
    commandBuffer.endPass();
    const uint64_t gpuSize = this->mPrimaryBuffer->byteSize;
    commandBuffer.encoder.CopyBufferToBuffer(
      this->mPrimaryBuffer->buffer, 0, this->mStagingBuffer->buffer, 0, gpuSize);

    vk::PendingReadback rb;
    rb.staging = this->mStagingBuffer->buffer;
    rb.hostDst = this->mRawData;
    rb.byteSize = this->memorySize();
    rb.alignedSize = static_cast<size_t>(gpuSize);
    const_cast<vk::CommandBuffer&>(commandBuffer).pendingReadbacks.push_back(rb);
}

void
Tensor::recordPrimaryMemoryBarrier(const vk::CommandBuffer& commandBuffer,
                                   vk::AccessFlagBits /*srcAccessMask*/,
                                   vk::AccessFlagBits /*dstAccessMask*/,
                                   vk::PipelineStageFlagBits /*srcStageMask*/,
                                   vk::PipelineStageFlagBits /*dstStageMask*/)
{
    commandBuffer.endPass();
}

void
Tensor::recordStagingMemoryBarrier(const vk::CommandBuffer& commandBuffer,
                                   vk::AccessFlagBits /*srcAccessMask*/,
                                   vk::AccessFlagBits /*dstAccessMask*/,
                                   vk::PipelineStageFlagBits /*srcStageMask*/,
                                   vk::PipelineStageFlagBits /*dstStageMask*/)
{
    commandBuffer.endPass();
}

vk::WriteDescriptorSet
Tensor::constructDescriptorSet(vk::DescriptorSet /*descriptorSet*/,
                               uint32_t /*binding*/)
{
    return {};
}

std::shared_ptr<vk::Buffer>
Tensor::getPrimaryBuffer()
{
    return this->mPrimaryBuffer;
}

void
Tensor::destroy()
{
    this->mPrimaryBuffer = nullptr;
    this->mFreePrimaryBuffer = false;
    this->mStagingBuffer = nullptr;
    this->mFreeStagingBuffer = false;
    Memory::destroy();
}

} // namespace kp
