#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace lajilao
{

    // Read-only mmap of a file. Page cache is managed by the OS; no heap copy.
    class MappedFile
    {
    public:
        MappedFile() = default;
        explicit MappedFile(const std::string &path);
        ~MappedFile();
        MappedFile(const MappedFile &) = delete;
        MappedFile &operator=(const MappedFile &) = delete;
        MappedFile(MappedFile &&other) noexcept;
        MappedFile &operator=(MappedFile &&) = delete;

        void open(const std::string &path);
        void close() noexcept;
        const uint8_t *data() const noexcept { return data_; }
        size_t size() const noexcept { return size_; }

    private:
        const uint8_t *data_ = nullptr;
        size_t size_ = 0;
    };

} // namespace lajilao
