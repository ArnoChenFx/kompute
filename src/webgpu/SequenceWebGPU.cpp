// SPDX-License-Identifier: Apache-2.0

#include "kompute/Sequence.hpp"
#include "kompute/Tensor.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace kp {

Sequence::Sequence(std::shared_ptr<vk::PhysicalDevice> physicalDevice,
                   std::shared_ptr<vk::Device> device,
                   std::shared_ptr<vk::Queue> computeQueue,
                   uint32_t queueIndex,
                   uint32_t /*totalTimestamps*/,
                   std::shared_ptr<std::mutex> submitMutex) noexcept
{
    this->mPhysicalDevice = physicalDevice;
    this->mDevice = device;
    this->mComputeQueue = computeQueue;
    this->mQueueIndex = queueIndex;
    this->mSubmitMutex = submitMutex;

    this->mCommandPool = std::make_shared<vk::CommandPool>();
    this->mFreeCommandPool = true;
    this->mCommandBuffer = std::make_shared<vk::CommandBuffer>();
    this->mFreeCommandBuffer = true;
    if (this->mDevice) {
        this->mCommandBuffer->device = this->mDevice->device;
        this->mCommandBuffer->queue = this->mDevice->queue;
    }
}

Sequence::~Sequence() noexcept
{
    if (this->mDevice) {
        this->destroy();
    }
}

void
Sequence::begin()
{
    if (this->isRecording()) {
        return;
    }
    if (this->isRunning()) {
        throw std::runtime_error(
          "Kompute Sequence begin called when sequence still running");
    }

    if (this->mCommandBuffer && this->mDevice) {
        this->mCommandBuffer->device = this->mDevice->device;
        this->mCommandBuffer->queue = this->mDevice->queue;
        this->mCommandBuffer->encoder = this->mDevice->device.CreateCommandEncoder();
        this->mCommandBuffer->pass = nullptr;
        this->mCommandBuffer->pendingStagingKeepalive.clear();
        this->mCommandBuffer->pendingReadbacks.clear();
        this->mCommandBuffer->hostSyncObjects.clear();
        this->mCommandBuffer->recordedOps.clear();
        this->mCommandBuffer->hasCommands = false;
    }
    this->mRecording = true;
}

void
Sequence::end()
{
    if (this->isRunning()) {
        throw std::runtime_error(
          "Kompute Sequence end called when sequence still running");
    }
    if (!this->isRecording()) {
        return;
    }
    if (this->mCommandBuffer) {
        this->mCommandBuffer->endPass();
    }
    this->mRecording = false;
}

void
Sequence::clear()
{
    this->mOperations.clear();
    if (this->isRecording()) {
        this->end();
    }
}

std::shared_ptr<Sequence>
Sequence::eval()
{
    return this->evalAsync()->evalAwait();
}

std::shared_ptr<Sequence>
Sequence::eval(std::shared_ptr<OpBase> op)
{
    this->clear();
    return this->record(op)->eval();
}

std::shared_ptr<Sequence>
Sequence::evalAsync()
{
    if (this->isRecording()) {
        this->end();
    }
    if (this->mIsRunning) {
        throw std::runtime_error(
          "Kompute Sequence evalAsync called while still running");
    }

    this->mIsRunning = true;

    for (size_t i = 0; i < this->mOperations.size(); ++i) {
        this->mOperations[i]->preEval(*this->mCommandBuffer);
    }

    if (this->mCommandBuffer && !this->mCommandBuffer->encoder &&
        !this->mCommandBuffer->recordedOps.empty() && this->mDevice) {
        // Replay ops from the most recent recording segment when re-evaluating a submitted sequence
        this->mCommandBuffer->encoder =
          this->mDevice->device.CreateCommandEncoder();
        this->mCommandBuffer->pass = nullptr;
        this->mCommandBuffer->pendingStagingKeepalive.clear();
        this->mCommandBuffer->pendingReadbacks.clear();
        this->mCommandBuffer->hostSyncObjects.clear();
        for (const std::shared_ptr<OpBase>& op :
             this->mCommandBuffer->recordedOps) {
            op->record(*this->mCommandBuffer);
        }
        this->mCommandBuffer->endPass();
    }

    if (this->mCommandBuffer && this->mCommandBuffer->encoder) {
        // Upload host-coherent memory edits before command buffer executes and queue GPU->host readbacks
        for (Memory* mem : this->mCommandBuffer->hostSyncObjects) {
            if (!mem || !mem->rawData()) {
                continue;
            }
            if (mem->type() == Memory::Type::eTensor) {
                auto* t = static_cast<Tensor*>(mem);
                if (auto buf = t->getPrimaryBuffer(); buf && buf->buffer) {
                    const size_t byteSize = t->memorySize();
                    const size_t gpuBytes = static_cast<size_t>(buf->byteSize);
                    if (gpuBytes == byteSize) {
                        this->mDevice->queue.WriteBuffer(
                          buf->buffer, 0, t->rawData(), gpuBytes);
                    } else {
                        std::vector<uint8_t> padded(gpuBytes, 0);
                        std::memcpy(padded.data(), t->rawData(), byteSize);
                        this->mDevice->queue.WriteBuffer(
                          buf->buffer, 0, padded.data(), gpuBytes);
                    }
                    t->recordCopyFromDeviceToStaging(*this->mCommandBuffer);
                }
            } else if (mem->type() == Memory::Type::eImage) {
                auto* img = static_cast<Image*>(mem);
                if (auto tex = img->getPrimaryImage(); tex && tex->texture) {
                    wgpu::TexelCopyTextureInfo dst{};
                    dst.texture = tex->texture;
                    wgpu::TexelCopyBufferLayout layout{};
                    layout.bytesPerRow =
                      img->getX() * img->getNumChannels() * img->dataTypeMemorySize();
                    layout.rowsPerImage = img->getY();
                    wgpu::Extent3D extent{ img->getX(), img->getY(), 1 };
                    this->mDevice->queue.WriteTexture(
                      &dst, img->rawData(), img->memorySize(), &layout, &extent);
                    img->recordCopyFromDeviceToStaging(*this->mCommandBuffer);
                }
            }
        }

        wgpu::CommandBuffer cmd = this->mCommandBuffer->encoder.Finish();
        this->mCommandBuffer->encoder = nullptr;

        if (this->mSubmitMutex) {
            std::lock_guard<std::mutex> lock(*this->mSubmitMutex);
            this->mDevice->queue.Submit(1, &cmd);
        } else {
            this->mDevice->queue.Submit(1, &cmd);
        }

        // Kick off async reads for every pending OpSyncLocal staging buffer
        for (vk::PendingReadback& rb : this->mCommandBuffer->pendingReadbacks) {
            rb.future = rb.staging.MapAsync(
              wgpu::MapMode::Read,
              0,
              rb.alignedSize,
              wgpu::CallbackMode::WaitAnyOnly,
              [](wgpu::MapAsyncStatus, wgpu::StringView) {});
        }
    }

    return shared_from_this();
}

std::shared_ptr<Sequence>
Sequence::evalAsync(std::shared_ptr<OpBase> op)
{
    this->clear();
    this->record(op);
    this->evalAsync();
    return shared_from_this();
}

std::shared_ptr<Sequence>
Sequence::evalAwait(uint64_t waitFor)
{
    if (!this->mIsRunning) {
        return shared_from_this();
    }

    if (this->mCommandBuffer && !this->mCommandBuffer->pendingReadbacks.empty()) {
        std::vector<wgpu::FutureWaitInfo> pending;
        pending.reserve(this->mCommandBuffer->pendingReadbacks.size());
        for (const vk::PendingReadback& rb : this->mCommandBuffer->pendingReadbacks) {
            wgpu::FutureWaitInfo wi{};
            wi.future = rb.future;
            pending.push_back(wi);
        }
        // WaitAny accepts up to 64 futures at a time per Dawn timedWaitAnyMaxCount
        // and returns as soon as ONE future in the batch resolves; loop until all finish.
        while (!pending.empty()) {
            const size_t batch = std::min<size_t>(64, pending.size());
            const wgpu::WaitStatus ws =
              this->mDevice->instance.WaitAny(batch, pending.data(), waitFor);
            if (ws == wgpu::WaitStatus::TimedOut ||
                ws == wgpu::WaitStatus::Error) {
                break;
            }
            std::vector<wgpu::FutureWaitInfo> nextPending;
            nextPending.reserve(pending.size());
            for (const wgpu::FutureWaitInfo& wi : pending) {
                if (!wi.completed) {
                    nextPending.push_back(wi);
                }
            }
            if (nextPending.size() == pending.size()) {
                break;
            }
            pending.swap(nextPending);
        }

        for (vk::PendingReadback& rb : this->mCommandBuffer->pendingReadbacks) {
            const void* mapped = rb.staging.GetConstMappedRange(0, rb.alignedSize);
            if (mapped && rb.hostDst && rb.byteSize > 0) {
                if (rb.alignedRowBytes > rb.rowBytes && rb.rowCount > 1 &&
                    rb.rowBytes > 0) {
                    const auto* src = static_cast<const uint8_t*>(mapped);
                    auto* dst = static_cast<uint8_t*>(rb.hostDst);
                    for (uint32_t r = 0; r < rb.rowCount; ++r) {
                        std::memcpy(dst + static_cast<size_t>(r) * rb.rowBytes,
                                    src + static_cast<size_t>(r) * rb.alignedRowBytes,
                                    rb.rowBytes);
                    }
                } else {
                    std::memcpy(rb.hostDst, mapped, rb.byteSize);
                }
            }
            rb.staging.Unmap();
        }
        this->mCommandBuffer->pendingReadbacks.clear();
    }

    if (this->mCommandBuffer) {
        this->mCommandBuffer->pendingStagingKeepalive.clear();
    }

    this->mIsRunning = false;

    for (size_t i = 0; i < this->mOperations.size(); ++i) {
        this->mOperations[i]->postEval(*this->mCommandBuffer);
    }

    return shared_from_this();
}

void
Sequence::submitCommandBuffer(const vk::SubmitInfo& /*submitInfo*/)
{
}

bool
Sequence::isRunning() const
{
    return this->mIsRunning;
}

bool
Sequence::isRecording() const
{
    return this->mRecording;
}

bool
Sequence::isInit() const
{
    return this->mDevice && this->mCommandPool && this->mCommandBuffer &&
           this->mComputeQueue;
}

void
Sequence::rerecord()
{
    if (this->isRecording()) {
        this->end();
    }
    std::vector<std::shared_ptr<OpBase>> ops = this->mOperations;
    this->mOperations.clear();
    this->begin();
    for (const std::shared_ptr<OpBase>& op : ops) {
        this->record(op);
    }
}

void
Sequence::destroy()
{
    this->mOperations.clear();
    if (this->mCommandBuffer) {
        this->mCommandBuffer->endPass();
        this->mCommandBuffer->encoder = nullptr;
        this->mCommandBuffer->pendingStagingKeepalive.clear();
        this->mCommandBuffer->pendingReadbacks.clear();
        this->mCommandBuffer = nullptr;
    }
    this->mCommandPool = nullptr;
    this->mFreeCommandBuffer = false;
    this->mFreeCommandPool = false;
    this->mDevice = nullptr;
    this->mPhysicalDevice = nullptr;
    this->mComputeQueue = nullptr;
}

std::shared_ptr<Sequence>
Sequence::record(std::shared_ptr<OpBase> op)
{
    this->begin();
    op->record(*this->mCommandBuffer);
    this->mOperations.push_back(op);
    if (this->mCommandBuffer) {
        this->mCommandBuffer->recordedOps.push_back(op);
    }
    return shared_from_this();
}

void
Sequence::createCommandPool()
{
}

void
Sequence::createCommandBuffer()
{
}

void
Sequence::createTimestampQueryPool(uint32_t /*totalTimestamps*/)
{
}

std::vector<std::uint64_t>
Sequence::getTimestamps()
{
    return std::vector<std::uint64_t>(this->mOperations.size() + 1, 0);
}

} // namespace kp
