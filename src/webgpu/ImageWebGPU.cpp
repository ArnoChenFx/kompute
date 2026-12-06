// SPDX-License-Identifier: Apache-2.0

#include "kompute/Image.hpp"
#include "kompute/Tensor.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace kp {

namespace {
wgpu::TextureFormat
resolveTextureFormat(Memory::DataTypes dt, uint32_t channels)
{
    switch (dt) {
        case Memory::DataTypes::eFloat:
            if (channels == 1)
                return wgpu::TextureFormat::R32Float;
            if (channels == 2)
                return wgpu::TextureFormat::RG32Float;
            return wgpu::TextureFormat::RGBA32Float;
        case Memory::DataTypes::eInt:
            if (channels == 1)
                return wgpu::TextureFormat::R32Sint;
            if (channels == 2)
                return wgpu::TextureFormat::RG32Sint;
            return wgpu::TextureFormat::RGBA32Sint;
        case Memory::DataTypes::eUnsignedInt:
            if (channels == 1)
                return wgpu::TextureFormat::R32Uint;
            if (channels == 2)
                return wgpu::TextureFormat::RG32Uint;
            return wgpu::TextureFormat::RGBA32Uint;
        case Memory::DataTypes::eUnsignedChar:
        case Memory::DataTypes::eChar:
        default:
            return wgpu::TextureFormat::RGBA8Unorm;
    }
}
} // namespace

void
Image::init(void* data,
            size_t dataSize,
            uint32_t numChannels,
            vk::ImageTiling tiling)
{
    if (numChannels == 0) {
        throw std::runtime_error(
          "Kompute Image attempted to create an image with no channels");
    }
    if (data != nullptr &&
        dataSize < this->getX() * this->getY() * numChannels) {
        throw std::runtime_error(
          "Kompute Image data is smaller than the requested image size");
    }
    if (numChannels > 4 || numChannels == 3) {
        throw std::runtime_error(
          "Kompute Images can only have up to 1, 2 or 4 channels");
    }

    this->mNumChannels = numChannels;
    this->mDescriptorType = vk::DescriptorType::eStorageImage;
    this->mTiling = tiling;
    this->mSize = this->getX() * this->getY() * this->mNumChannels;

    this->reserve();
    this->updateRawData(data);

    if ((this->mMemoryType == MemoryTypes::eHost ||
         this->mMemoryType == MemoryTypes::eDeviceAndHost) &&
        data != nullptr && this->mPrimaryImage && this->mPrimaryImage->texture) {
        wgpu::TexelCopyTextureInfo dst{};
        dst.texture = this->mPrimaryImage->texture;
        wgpu::TexelCopyBufferLayout layout{};
        layout.bytesPerRow = this->getX() * this->mNumChannels * this->dataTypeMemorySize();
        layout.rowsPerImage = this->getY();
        wgpu::Extent3D extent{ this->getX(), this->getY(), 1 };
        this->mDevice->queue.WriteTexture(
          &dst, this->mRawData, this->memorySize(), &layout, &extent);
    }
}

Image::~Image()
{
    if (this->mDevice) {
        this->destroy();
    }
}

void
Image::reserve()
{
    if (this->mPrimaryImage || this->mPrimaryMemory) {
        this->destroy();
    }
    this->allocateMemoryCreateGPUResources();
}

bool
Image::isInit()
{
    return this->mDevice && this->mPrimaryImage && this->mPrimaryImage->texture &&
           this->mImageView && this->mImageView->view;
}

void
Image::allocateMemoryCreateGPUResources()
{
    if (!this->mDevice || !this->mDevice->device) {
        throw std::runtime_error("Kompute WebGPU Image device is null");
    }
    const wgpu::TextureFormat fmt =
      resolveTextureFormat(this->mDataType, this->mNumChannels);

    wgpu::TextureDescriptor texDesc{};
    texDesc.dimension = wgpu::TextureDimension::e2D;
    texDesc.size = { this->getX(), this->getY(), 1 };
    texDesc.format = fmt;
    texDesc.mipLevelCount = 1;
    texDesc.sampleCount = 1;
    texDesc.usage = wgpu::TextureUsage::StorageBinding |
                    wgpu::TextureUsage::TextureBinding |
                    wgpu::TextureUsage::CopyDst | wgpu::TextureUsage::CopySrc;

    wgpu::Texture gpuTex = this->mDevice->device.CreateTexture(&texDesc);
    if (!gpuTex) {
        throw std::runtime_error("Failed to create WebGPU storage image");
    }

    this->mPrimaryImage = std::make_shared<vk::Image>();
    this->mPrimaryImage->texture = gpuTex;
    this->mPrimaryImage->width = this->getX();
    this->mPrimaryImage->height = this->getY();
    this->mPrimaryImage->channels = this->mNumChannels;
    this->mPrimaryImage->byteSize = this->memorySize();
    this->mFreePrimaryImage = true;

    this->mImageView = std::make_shared<vk::ImageView>();
    this->mImageView->view = gpuTex.CreateView();

    this->mPrimaryMemory = std::make_shared<vk::DeviceMemory>();
    if (this->mMemoryType != MemoryTypes::eStorage) {
        this->mPrimaryMemory->hostData.resize(this->memorySize(), 0);
        this->mRawData = this->mPrimaryMemory->hostData.data();
        this->mUnmapMemory = true;
    }
    this->mFreePrimaryMemory = true;
    this->mStagingMemory = this->mPrimaryMemory;
}

void
Image::recordCopyFrom(const vk::CommandBuffer& commandBuffer,
                      std::shared_ptr<Image> copyFromImage)
{
    if (!copyFromImage) {
        throw std::runtime_error("Kompute Image copyFromImage is null");
    }
    if (this->getX() != copyFromImage->getX() ||
        this->getY() != copyFromImage->getY() ||
        this->memorySize() != copyFromImage->memorySize()) {
        throw std::runtime_error(
          "Kompute Image recordCopyFrom called with mismatched image sizes");
    }
    commandBuffer.endPass();
    wgpu::TexelCopyTextureInfo src{};
    src.texture = copyFromImage->getPrimaryImage()->texture;
    wgpu::TexelCopyTextureInfo dst{};
    dst.texture = this->mPrimaryImage->texture;
    wgpu::Extent3D extent{ this->getX(), this->getY(), 1 };
    commandBuffer.encoder.CopyTextureToTexture(&src, &dst, &extent);
}

void
Image::recordCopyFrom(const vk::CommandBuffer& commandBuffer,
                      std::shared_ptr<Tensor> copyFromTensor)
{
    commandBuffer.endPass();
    auto bufPtr = copyFromTensor->getPrimaryBuffer();
    if (!bufPtr || !bufPtr->buffer) {
        return;
    }
    const uint32_t rowBytes =
      this->getX() * this->mNumChannels * this->dataTypeMemorySize();
    const uint32_t alignedRow = ((rowBytes + 255u) & ~255u);

    wgpu::TexelCopyBufferInfo src{};
    src.buffer = bufPtr->buffer;
    src.layout.bytesPerRow = alignedRow;
    src.layout.rowsPerImage = this->getY();
    wgpu::TexelCopyTextureInfo dst{};
    dst.texture = this->mPrimaryImage->texture;
    wgpu::Extent3D extent{ this->getX(), this->getY(), 1 };

    if (alignedRow == rowBytes) {
        commandBuffer.encoder.CopyBufferToTexture(&src, &dst, &extent);
    } else if ((rowBytes % 4u) == 0u) {
        // For single-row GPU-to-Texture copies, bytesPerRow is optional if height == 1
        src.layout.bytesPerRow = wgpu::kCopyStrideUndefined;
        src.layout.rowsPerImage = wgpu::kCopyStrideUndefined;
        extent = { this->getX(), 1, 1 };
        for (uint32_t r = 0; r < this->getY(); ++r) {
            src.layout.offset = static_cast<uint64_t>(r) * rowBytes;
            dst.origin = { 0, r, 0 };
            commandBuffer.encoder.CopyBufferToTexture(&src, &dst, &extent);
        }
    } else if (copyFromTensor->rawData()) {
        // Pack rows into 256-byte aligned staging buffer when row stride isn't 4-byte aligned
        const uint64_t stagingBytes = static_cast<uint64_t>(alignedRow) * this->getY();
        wgpu::BufferDescriptor stDesc{};
        stDesc.size = stagingBytes;
        stDesc.usage = wgpu::BufferUsage::CopySrc;
        stDesc.mappedAtCreation = true;
        wgpu::Buffer stBuf = commandBuffer.device.CreateBuffer(&stDesc);
        auto* dstBytes = static_cast<uint8_t*>(stBuf.GetMappedRange(0, stagingBytes));
        const auto* srcBytes = static_cast<const uint8_t*>(copyFromTensor->rawData());
        for (uint32_t r = 0; r < this->getY(); ++r) {
            std::memcpy(dstBytes + r * alignedRow, srcBytes + r * rowBytes, rowBytes);
        }
        stBuf.Unmap();
        src.buffer = stBuf;
        commandBuffer.encoder.CopyBufferToTexture(&src, &dst, &extent);
        const_cast<vk::CommandBuffer&>(commandBuffer)
          .pendingStagingKeepalive.push_back(stBuf);
    }
}

void
Image::recordCopyFromStagingToDevice(const vk::CommandBuffer& commandBuffer)
{
    if (!this->mRawData || !this->mPrimaryImage || !this->mPrimaryImage->texture) {
        return;
    }
    commandBuffer.endPass();
    const uint32_t rowBytes =
      this->getX() * this->mNumChannels * this->dataTypeMemorySize();
    const uint32_t alignedRow = ((rowBytes + 255u) & ~255u);
    const uint64_t stagingBytes = static_cast<uint64_t>(alignedRow) * this->getY();

    wgpu::BufferDescriptor stDesc{};
    stDesc.size = stagingBytes;
    stDesc.usage = wgpu::BufferUsage::CopySrc;
    stDesc.mappedAtCreation = true;
    wgpu::Buffer stBuf = commandBuffer.device.CreateBuffer(&stDesc);
    auto* dstBytes = static_cast<uint8_t*>(stBuf.GetMappedRange(0, stagingBytes));
    const auto* srcBytes = static_cast<const uint8_t*>(this->mRawData);
    for (uint32_t r = 0; r < this->getY(); ++r) {
        std::memcpy(dstBytes + r * alignedRow, srcBytes + r * rowBytes, rowBytes);
    }
    stBuf.Unmap();

    wgpu::TexelCopyBufferInfo src{};
    src.buffer = stBuf;
    src.layout.bytesPerRow = alignedRow;
    src.layout.rowsPerImage = this->getY();
    wgpu::TexelCopyTextureInfo dst{};
    dst.texture = this->mPrimaryImage->texture;
    wgpu::Extent3D extent{ this->getX(), this->getY(), 1 };
    commandBuffer.encoder.CopyBufferToTexture(&src, &dst, &extent);
    const_cast<vk::CommandBuffer&>(commandBuffer)
      .pendingStagingKeepalive.push_back(stBuf);
}

void
Image::recordCopyFromDeviceToStaging(const vk::CommandBuffer& commandBuffer)
{
    if (!this->mRawData || !this->mPrimaryImage || !this->mPrimaryImage->texture) {
        return;
    }
    commandBuffer.endPass();
    const uint32_t rowBytes =
      this->getX() * this->mNumChannels * this->dataTypeMemorySize();
    const uint32_t alignedRow = ((rowBytes + 255u) & ~255u);
    const uint64_t stagingBytes = static_cast<uint64_t>(alignedRow) * this->getY();

    wgpu::BufferDescriptor rbDesc{};
    rbDesc.size = stagingBytes;
    rbDesc.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
    wgpu::Buffer rbBuf = commandBuffer.device.CreateBuffer(&rbDesc);

    wgpu::TexelCopyTextureInfo src{};
    src.texture = this->mPrimaryImage->texture;
    wgpu::TexelCopyBufferInfo dst{};
    dst.buffer = rbBuf;
    dst.layout.bytesPerRow = alignedRow;
    dst.layout.rowsPerImage = this->getY();
    wgpu::Extent3D extent{ this->getX(), this->getY(), 1 };
    commandBuffer.encoder.CopyTextureToBuffer(&src, &dst, &extent);

    vk::PendingReadback rb;
    rb.staging = rbBuf;
    rb.hostDst = this->mRawData;
    rb.byteSize = this->memorySize();
    rb.alignedSize = static_cast<size_t>(stagingBytes);
    rb.rowBytes = rowBytes;
    rb.alignedRowBytes = alignedRow;
    rb.rowCount = this->getY();
    const_cast<vk::CommandBuffer&>(commandBuffer).pendingReadbacks.push_back(rb);
    const_cast<vk::CommandBuffer&>(commandBuffer)
      .pendingStagingKeepalive.push_back(rbBuf);
}

void
Image::recordPrimaryMemoryBarrier(const vk::CommandBuffer& commandBuffer,
                                  vk::AccessFlagBits /*srcAccessMask*/,
                                  vk::AccessFlagBits /*dstAccessMask*/,
                                  vk::PipelineStageFlagBits /*srcStageMask*/,
                                  vk::PipelineStageFlagBits /*dstStageMask*/)
{
    commandBuffer.endPass();
}

void
Image::recordStagingMemoryBarrier(const vk::CommandBuffer& commandBuffer,
                                  vk::AccessFlagBits /*srcAccessMask*/,
                                  vk::AccessFlagBits /*dstAccessMask*/,
                                  vk::PipelineStageFlagBits /*srcStageMask*/,
                                  vk::PipelineStageFlagBits /*dstStageMask*/)
{
    commandBuffer.endPass();
}

void
Image::recordPrimaryImageBarrier(const vk::CommandBuffer& commandBuffer,
                                 vk::AccessFlagBits /*srcAccessMask*/,
                                 vk::AccessFlagBits /*dstAccessMask*/,
                                 vk::PipelineStageFlagBits /*srcStageMask*/,
                                 vk::PipelineStageFlagBits /*dstStageMask*/,
                                 vk::ImageLayout dstLayout)
{
    commandBuffer.endPass();
    this->mPrimaryImageLayout = dstLayout;
}

vk::WriteDescriptorSet
Image::constructDescriptorSet(vk::DescriptorSet /*descriptorSet*/,
                              uint32_t /*binding*/)
{
    return {};
}

std::shared_ptr<vk::Image>
Image::getPrimaryImage()
{
    return this->mPrimaryImage;
}

vk::ImageLayout
Image::getPrimaryImageLayout()
{
    return this->mPrimaryImageLayout;
}

uint32_t
Image::getNumChannels()
{
    return this->mNumChannels;
}

vk::Format
Image::getFormat()
{
    return vk::Format::eUndefined;
}

void
Image::destroy()
{
    this->mImageView = nullptr;
    this->mPrimaryImage = nullptr;
    this->mFreePrimaryImage = false;
    this->mStagingImage = nullptr;
    this->mFreeStagingImage = false;
    Memory::destroy();
}

} // namespace kp
