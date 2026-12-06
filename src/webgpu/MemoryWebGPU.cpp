// SPDX-License-Identifier: Apache-2.0

#include "kompute/Memory.hpp"
#include "kompute/Image.hpp"
#include "kompute/Tensor.hpp"

#include <cstring>
#include <stdexcept>

namespace kp {

Memory::Memory(std::shared_ptr<vk::PhysicalDevice> physicalDevice,
               std::shared_ptr<vk::Device> device,
               const DataTypes& dataType,
               const MemoryTypes& memoryType,
               uint32_t x,
               uint32_t y)
{
    if (x == 0 || y == 0) {
        throw std::runtime_error(
          "Kompute Memory attempted to create a zero-sized memory object");
    }

    this->mPhysicalDevice = physicalDevice;
    this->mDevice = device;
    this->mDataType = dataType;
    this->mMemoryType = memoryType;
    this->mDataTypeMemorySize = Memory::dataTypeMemorySize(dataType);
    this->mX = x;
    this->mY = y;
}

std::string
Memory::toString(Memory::MemoryTypes dt)
{
    switch (dt) {
        case MemoryTypes::eDevice:
            return "eDevice";
        case MemoryTypes::eHost:
            return "eHost";
        case MemoryTypes::eStorage:
            return "eStorage";
        case MemoryTypes::eDeviceAndHost:
            return "eDeviceAndHost";
        default:
            return "unknown";
    }
}

std::string
Memory::toString(Memory::DataTypes dt)
{
    switch (dt) {
        case DataTypes::eBool:
            return "eBool";
        case DataTypes::eChar:
            return "eChar";
        case DataTypes::eUnsignedChar:
            return "eUnsignedChar";
        case DataTypes::eShort:
            return "eShort";
        case DataTypes::eUnsignedShort:
            return "eUnsignedShort";
        case DataTypes::eInt:
            return "eInt";
        case DataTypes::eUnsignedInt:
            return "eUnsignedInt";
        case DataTypes::eFloat:
            return "eFloat";
        case DataTypes::eDouble:
            return "eDouble";
        default:
            return "unknown";
    }
}

Memory::MemoryTypes
Memory::memoryType()
{
    return this->mMemoryType;
}

uint32_t
Memory::size()
{
    return this->mSize;
}

uint32_t
Memory::dataTypeMemorySize()
{
    return this->mDataTypeMemorySize;
}

uint32_t
Memory::dataTypeMemorySize(DataTypes dt)
{
    switch (dt) {
        case DataTypes::eBool:
            return sizeof(bool);
        case DataTypes::eChar:
            return sizeof(int8_t);
        case DataTypes::eUnsignedChar:
            return sizeof(uint8_t);
        case DataTypes::eShort:
            return sizeof(int16_t);
        case DataTypes::eUnsignedShort:
            return sizeof(uint16_t);
        case DataTypes::eInt:
            return sizeof(int32_t);
        case DataTypes::eUnsignedInt:
            return sizeof(uint32_t);
        case DataTypes::eFloat:
            return sizeof(float);
        case DataTypes::eDouble:
            return sizeof(double);
        case DataTypes::eCustom:
            return 0;
        default:
            throw std::runtime_error("Kompute Memory invalid data type");
    }
}

uint32_t
Memory::memorySize()
{
    return this->mSize * this->mDataTypeMemorySize;
}

Memory::DataTypes
Memory::dataType()
{
    return this->mDataType;
}

void*
Memory::rawData()
{
    return this->mRawData;
}

void
Memory::setData(const void* data, size_t size)
{
    if (this->memoryType() == MemoryTypes::eStorage) {
        throw std::runtime_error(
          "Kompute Memory attempting to setData on eStorage tensor");
    }
    if (size != this->memorySize()) {
        throw std::runtime_error(
          "Kompute Memory attempting to setData with different size");
    }
    this->mapRawData();
    if (this->mRawData && data && size > 0) {
        std::memcpy(this->mRawData, data, size);
    }
}

void
Memory::mapRawData()
{
    if (this->mRawData) {
        return;
    }
    if (this->memoryType() == MemoryTypes::eStorage) {
        throw std::runtime_error(
          "Kompute Memory mapping data not supported on eStorage memory");
    }
    std::shared_ptr<vk::DeviceMemory> mem =
      this->mMemoryType == MemoryTypes::eDevice ? this->mStagingMemory
                                                : this->mPrimaryMemory;
    if (!mem) {
        throw std::runtime_error("Kompute Memory host backing store is null");
    }
    mem->hostData.resize(this->memorySize(), 0);
    this->mRawData = mem->hostData.data();
    this->mUnmapMemory = true;
}

void
Memory::unmapRawData()
{
    this->mUnmapMemory = false;
}

void
Memory::updateRawData(void* data)
{
    if (this->memoryType() != MemoryTypes::eStorage && data != nullptr) {
        this->mapRawData();
        std::memcpy(this->mRawData, data, this->memorySize());
    }
}

vk::MemoryPropertyFlags
Memory::getPrimaryMemoryPropertyFlags()
{
    return 0;
}

vk::MemoryPropertyFlags
Memory::getStagingPreferredMemoryPropertyFlags()
{
    return 0;
}

vk::MemoryPropertyFlags
Memory::getStagingMemoryPropertyFlags()
{
    return 0;
}

void
Memory::recordCopyFrom(const vk::CommandBuffer& commandBuffer,
                       std::shared_ptr<Memory> copyFromMemory)
{
    if (copyFromMemory->dataType() != this->dataType()) {
        throw std::runtime_error("Attempting to copy memory of different types");
    }
    if (copyFromMemory->size() != this->size()) {
        throw std::runtime_error("Attempting to copy memory of different sizes");
    }
    if (copyFromMemory->type() == Memory::Type::eTensor) {
        this->recordCopyFrom(commandBuffer,
                             std::static_pointer_cast<Tensor>(copyFromMemory));
    } else if (copyFromMemory->type() == Memory::Type::eImage) {
        this->recordCopyFrom(commandBuffer,
                             std::static_pointer_cast<Image>(copyFromMemory));
    } else {
        throw std::runtime_error("Kompute Memory unsupported memory type");
    }
}

void
Memory::destroy()
{
    this->mRawData = nullptr;
    this->mSize = 0;
    this->mDataTypeMemorySize = 0;
    this->unmapRawData();

    this->mPrimaryMemory = nullptr;
    this->mFreePrimaryMemory = false;
    this->mStagingMemory = nullptr;
    this->mFreeStagingMemory = false;
    this->mDevice = nullptr;
    this->mPhysicalDevice = nullptr;
}

} // namespace kp
