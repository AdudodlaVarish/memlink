#pragma once

#include <chrono>
#include <cstddef>
#include <string>
#include <sys/types.h>

namespace gpulink::detail {

using Clock = std::chrono::steady_clock;
using Deadline = Clock::time_point;
using Timeout = std::chrono::milliseconds;

class Socket {
public:
    explicit Socket(int fd = -1) noexcept : fd_(fd) {}
    ~Socket();
    Socket(Socket&& other) noexcept;
    Socket& operator=(Socket&& other) noexcept;

    static Socket connect(const std::string& path, Deadline deadline);
    void read(void* data, std::size_t size, Deadline deadline) const;
    void write(const void* data, std::size_t size, Deadline deadline) const;
    void shutdown_write() const;
    void expect_eof(Deadline deadline) const;
    void reset() noexcept;

    int fd() const noexcept { return fd_; }

private:
    int fd_;
};

class Listener {
public:
    explicit Listener(const std::string& path);
    ~Listener();
    Listener(const Listener&) = delete;
    Listener& operator=(const Listener&) = delete;

    Socket accept(Deadline deadline, pid_t* peer_pid = nullptr);
    void reset() noexcept;

private:
    Socket socket_;
    std::string path_;
    dev_t path_device_{};
    ino_t path_inode_{};
};

} // namespace gpulink::detail
