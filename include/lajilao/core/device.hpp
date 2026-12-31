#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <stdexcept>
#include <string>

namespace lajilao
{

    class CudaError : public std::runtime_error
    {
    public:
        using std::runtime_error::runtime_error;
    };

    void cuda_check(cudaError_t err, const char *expr, const char *file, int line);

#define LAJILAO_CUDA_CHECK(expr) ::lajilao::cuda_check((expr), #expr, __FILE__, __LINE__)

    struct DeviceInfo
    {
        int id = -1;
        int cc_major = 0;
        int cc_minor = 0;
        int sm_count = 0;
        size_t total_mem = 0;
        std::string name;
    };

    class Device
    {
    public:
        explicit Device(int id);
        int id() const noexcept { return id_; }
        void set_current() const { LAJILAO_CUDA_CHECK(cudaSetDevice(id_)); }
        DeviceInfo info() const;
        bool can_access_peer(int peer) const;
        bool enable_peer_access(int peer) const;

    private:
        int id_ = 0;
    };

    class Stream
    {
    public:
        explicit Stream(int device, bool non_blocking = true);
        ~Stream();
        Stream(const Stream &) = delete;
        Stream &operator=(const Stream &) = delete;
        Stream(Stream &&other) noexcept;
        Stream &operator=(Stream &&) = delete;

        int device() const noexcept { return device_; }
        cudaStream_t get() const noexcept { return stream_; }
        void synchronize() const { LAJILAO_CUDA_CHECK(cudaStreamSynchronize(stream_)); }

    private:
        int device_ = 0;
        cudaStream_t stream_ = nullptr;
    };

    class Event
    {
    public:
        explicit Event(int device);
        ~Event();
        Event(const Event &) = delete;
        Event &operator=(const Event &) = delete;
        Event(Event &&other) noexcept;
        Event &operator=(Event &&) = delete;

        void record(cudaStream_t stream) const { LAJILAO_CUDA_CHECK(cudaEventRecord(event_, stream)); }
        void wait(cudaStream_t stream) const { LAJILAO_CUDA_CHECK(cudaStreamWaitEvent(stream, event_, 0)); }
        cudaEvent_t get() const noexcept { return event_; }

    private:
        int device_ = 0;
        cudaEvent_t event_ = nullptr;
    };

    // Owning CUDA graph executable captured from a stream and instantiated on one device.
    class GraphExec
    {
    public:
        GraphExec() = default;
        ~GraphExec();
        GraphExec(const GraphExec &) = delete;
        GraphExec &operator=(const GraphExec &) = delete;
        GraphExec(GraphExec &&other) noexcept;
        GraphExec &operator=(GraphExec &&) = delete;

        void begin_capture(cudaStream_t stream);
        void end_capture(cudaStream_t stream, int device);
        void launch(cudaStream_t stream) const;
        void reset();
        cudaGraphExec_t get() const noexcept { return exec_; }

    private:
        int device_ = 0;
        cudaGraph_t graph_ = nullptr;
        cudaGraphExec_t exec_ = nullptr;
    };

    // Owning device allocation bound to an explicit device id.
    class DeviceBuffer
    {
    public:
        DeviceBuffer() = default;
        DeviceBuffer(int device, size_t bytes);
        ~DeviceBuffer();
        DeviceBuffer(const DeviceBuffer &) = delete;
        DeviceBuffer &operator=(const DeviceBuffer &) = delete;
        DeviceBuffer(DeviceBuffer &&other) noexcept;
        DeviceBuffer &operator=(DeviceBuffer &&other) noexcept;

        void reset();
        int device() const noexcept { return device_; }
        size_t bytes() const noexcept { return bytes_; }
        void *data() noexcept { return ptr_; }
        const void *data() const noexcept { return ptr_; }

        template <typename T>
        T *as() noexcept
        {
            return static_cast<T *>(ptr_);
        }
        template <typename T>
        const T *as() const noexcept
        {
            return static_cast<const T *>(ptr_);
        }

        void copy_from_host(const void *src, size_t bytes, cudaStream_t stream = nullptr) const;
        void copy_to_host(void *dst, size_t bytes, cudaStream_t stream = nullptr) const;
        void memset_zero(cudaStream_t stream = nullptr)
        {
            if (bytes_ == 0)
                return;
            LAJILAO_CUDA_CHECK(cudaSetDevice(device_));
            LAJILAO_CUDA_CHECK(cudaMemsetAsync(ptr_, 0, bytes_, stream));
        }

    private:
        int device_ = 0;
        void *ptr_ = nullptr;
        size_t bytes_ = 0;
    };

    class PinnedHostBuffer
    {
    public:
        PinnedHostBuffer() = default;
        explicit PinnedHostBuffer(size_t bytes);
        ~PinnedHostBuffer();
        PinnedHostBuffer(const PinnedHostBuffer &) = delete;
        PinnedHostBuffer &operator=(const PinnedHostBuffer &) = delete;
        PinnedHostBuffer(PinnedHostBuffer &&other) noexcept;
        PinnedHostBuffer &operator=(PinnedHostBuffer &&) = delete;

        void reset();
        size_t bytes() const noexcept { return bytes_; }
        void *data() noexcept { return ptr_; }
        const void *data() const noexcept { return ptr_; }

    private:
        void *ptr_ = nullptr;
        size_t bytes_ = 0;
    };

} // namespace lajilao
