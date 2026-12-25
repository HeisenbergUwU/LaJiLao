#include "lajilao/core/mmap_file.hpp"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace lajilao
{

    MappedFile::MappedFile(const std::string &path) { open(path); }

    MappedFile::~MappedFile() { close(); }

    MappedFile::MappedFile(MappedFile &&other) noexcept : data_(other.data_), size_(other.size_)
    {
        other.data_ = nullptr;
        other.size_ = 0;
    }

    void MappedFile::open(const std::string &path)
    {
        close();
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0)
            throw std::runtime_error("cannot open file '" + path + "': " + std::strerror(errno));
        struct stat st{};
        if (::fstat(fd, &st) != 0)
        {
            const int err = errno;
            ::close(fd);
            throw std::runtime_error("cannot stat file '" + path + "': " + std::strerror(err));
        }
        if (st.st_size < 0)
        {
            ::close(fd);
            throw std::runtime_error("invalid file size for '" + path + "'");
        }
        size_ = static_cast<size_t>(st.st_size);
        if (size_ != 0)
        {
            void *p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
            if (p == MAP_FAILED)
            {
                const int err = errno;
                ::close(fd);
                throw std::runtime_error("cannot mmap file '" + path + "': " + std::strerror(err));
            }
            data_ = static_cast<const uint8_t *>(p);
        }
        ::close(fd);
    }

    void MappedFile::close() noexcept
    {
        if (data_)
            ::munmap(const_cast<uint8_t *>(data_), size_);
        data_ = nullptr;
        size_ = 0;
    }

} // namespace lajilao
