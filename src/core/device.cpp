#include "lajilao/core/device.hpp"

#include <cuda_runtime.h>
#include <sstream>
#include <utility>

namespace lajilao
{

    void cuda_check(cudaError_t err, const char *expr, const char *file, int line)
    {
        if (err == cudaSuccess)
            return;
        std::ostringstream msg;
        msg << "CUDA error at " << file << ':' << line << " in '" << expr
            << "': " << cudaGetErrorString(err) << " (" << static_cast<int>(err) << ')';
        throw CudaError(msg.str());
    }

    Device::Device(int id) : id_(id) {}

    DeviceInfo Device::info() const
    {
        set_current();
        DeviceInfo out;
        out.id = id_;
        LAJILAO_CUDA_CHECK(cudaDeviceGetAttribute(&out.cc_major, cudaDevAttrComputeCapabilityMajor, id_));
        LAJILAO_CUDA_CHECK(cudaDeviceGetAttribute(&out.cc_minor, cudaDevAttrComputeCapabilityMinor, id_));
        LAJILAO_CUDA_CHECK(cudaDeviceGetAttribute(&out.sm_count, cudaDevAttrMultiProcessorCount, id_));
        size_t free_bytes = 0, total_bytes = 0;
        LAJILAO_CUDA_CHECK(cudaSetDevice(id_));
        LAJILAO_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        (void)free_bytes;
        out.total_mem = total_bytes;
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, id_) == cudaSuccess)
            out.name = prop.name;
        return out;
    }

    bool Device::can_access_peer(int peer) const
    {
        if (peer == id_)
            return false;
        int can = 0;
        if (cudaDeviceCanAccessPeer(&can, id_, peer) != cudaSuccess)
            return false;
        return can != 0;
    }

    bool Device::enable_peer_access(int peer) const
    {
        if (peer == id_)
            return false;
        set_current();
        cudaError_t err = cudaDeviceEnablePeerAccess(peer, 0);
        if (err == cudaSuccess)
            return true;
        if (err == cudaErrorPeerAccessAlreadyEnabled)
        {
            (void)cudaGetLastError();
            return true;
        }
        (void)cudaGetLastError();
        return false;
    }

    Stream::Stream(int device, bool non_blocking) : device_(device)
    {
        Device(device).set_current();
        const unsigned flags = non_blocking ? cudaStreamNonBlocking : 0u;
        LAJILAO_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, flags));
    }

    Stream::~Stream()
    {
        if (!stream_)
            return;
        (void)cudaSetDevice(device_);
        (void)cudaStreamDestroy(stream_);
    }

    Stream::Stream(Stream &&other) noexcept : device_(other.device_), stream_(other.stream_)
    {
        other.stream_ = nullptr;
    }

    Event::Event(int device) : device_(device)
    {
        Device(device).set_current();
        LAJILAO_CUDA_CHECK(cudaEventCreateWithFlags(&event_, cudaEventDisableTiming));
    }

    Event::~Event()
    {
        if (!event_)
            return;
        (void)cudaSetDevice(device_);
        (void)cudaEventDestroy(event_);
    }

    Event::Event(Event &&other) noexcept : device_(other.device_), event_(other.event_)
    {
        other.event_ = nullptr;
    }

    GraphExec::~GraphExec()
    {
        reset();
    }

    GraphExec::GraphExec(GraphExec &&other) noexcept
        : device_(other.device_), graph_(other.graph_), exec_(other.exec_)
    {
        other.graph_ = nullptr;
        other.exec_ = nullptr;
    }

    void GraphExec::begin_capture(cudaStream_t stream)
    {
        reset();
        LAJILAO_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    }

    void GraphExec::end_capture(cudaStream_t stream, int device)
    {
        device_ = device;
        Device(device).set_current();
        cudaGraph_t graph = nullptr;
        LAJILAO_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        graph_ = graph;
        cudaGraphExec_t exec = nullptr;
        LAJILAO_CUDA_CHECK(cudaGraphInstantiate(&exec, graph_, 0));
        exec_ = exec;
        LAJILAO_CUDA_CHECK(cudaGraphDestroy(graph_));
        graph_ = nullptr;
    }

    void GraphExec::launch(cudaStream_t stream) const
    {
        if (!exec_)
            throw CudaError("GraphExec::launch called before capture/instantiate");
        LAJILAO_CUDA_CHECK(cudaGraphLaunch(exec_, stream));
    }

    void GraphExec::reset()
    {
        if (exec_)
        {
            (void)cudaSetDevice(device_);
            (void)cudaGraphExecDestroy(exec_);
            exec_ = nullptr;
        }
        if (graph_)
        {
            (void)cudaSetDevice(device_);
            (void)cudaGraphDestroy(graph_);
            graph_ = nullptr;
        }
    }

    DeviceBuffer::DeviceBuffer(int device, size_t bytes) : device_(device), bytes_(bytes)
    {
        if (bytes == 0)
            return;
        Device(device).set_current();
        cudaError_t err = cudaMalloc(&ptr_, bytes);
        if (err != cudaSuccess)
        {
            std::ostringstream msg;
            msg << "cudaMalloc failed on device " << device << " for " << bytes
                << " bytes (operation=DeviceBuffer::alloc): " << cudaGetErrorString(err);
            throw CudaError(msg.str());
        }
    }

    DeviceBuffer::~DeviceBuffer()
    {
        if (!ptr_)
            return;
        (void)cudaSetDevice(device_);
        (void)cudaFree(ptr_);
    }

    DeviceBuffer::DeviceBuffer(DeviceBuffer &&other) noexcept
        : device_(other.device_), ptr_(other.ptr_), bytes_(other.bytes_)
    {
        other.ptr_ = nullptr;
        other.bytes_ = 0;
    }

    DeviceBuffer &DeviceBuffer::operator=(DeviceBuffer &&other) noexcept
    {
        if (this == &other)
            return *this;
        reset();
        device_ = other.device_;
        ptr_ = other.ptr_;
        bytes_ = other.bytes_;
        other.ptr_ = nullptr;
        other.bytes_ = 0;
        return *this;
    }

    void DeviceBuffer::reset()
    {
        if (!ptr_)
            return;
        (void)cudaSetDevice(device_);
        (void)cudaFree(ptr_);
        ptr_ = nullptr;
        bytes_ = 0;
    }

    void DeviceBuffer::copy_from_host(const void *src, size_t bytes, cudaStream_t stream) const
    {
        if (bytes == 0)
            return;
        if (bytes > bytes_)
            throw CudaError("DeviceBuffer::copy_from_host size exceeds allocation");
        Device(device_).set_current();
        if (stream)
            LAJILAO_CUDA_CHECK(cudaMemcpyAsync(ptr_, src, bytes, cudaMemcpyHostToDevice, stream));
        else
            LAJILAO_CUDA_CHECK(cudaMemcpy(ptr_, src, bytes, cudaMemcpyHostToDevice));
    }

    void DeviceBuffer::copy_to_host(void *dst, size_t bytes, cudaStream_t stream) const
    {
        if (bytes == 0)
            return;
        if (bytes > bytes_)
            throw CudaError("DeviceBuffer::copy_to_host size exceeds allocation");
        Device(device_).set_current();
        if (stream)
            LAJILAO_CUDA_CHECK(cudaMemcpyAsync(dst, ptr_, bytes, cudaMemcpyDeviceToHost, stream));
        else
            LAJILAO_CUDA_CHECK(cudaMemcpy(dst, ptr_, bytes, cudaMemcpyDeviceToHost));
    }

    PinnedHostBuffer::PinnedHostBuffer(size_t bytes) : bytes_(bytes)
    {
        if (bytes == 0)
            return;
        LAJILAO_CUDA_CHECK(cudaHostAlloc(&ptr_, bytes, cudaHostAllocDefault));
    }

    PinnedHostBuffer::~PinnedHostBuffer()
    {
        if (ptr_)
            (void)cudaFreeHost(ptr_);
    }

    PinnedHostBuffer::PinnedHostBuffer(PinnedHostBuffer &&other) noexcept
        : ptr_(other.ptr_), bytes_(other.bytes_)
    {
        other.ptr_ = nullptr;
        other.bytes_ = 0;
    }

    void PinnedHostBuffer::reset()
    {
        if (!ptr_)
            return;
        (void)cudaFreeHost(ptr_);
        ptr_ = nullptr;
        bytes_ = 0;
    }

} // namespace lajilao
