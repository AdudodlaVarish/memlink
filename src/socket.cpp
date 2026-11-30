#include "socket.hpp"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>

#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

namespace gpulink::detail {
namespace {

[[noreturn]] void system_error(const char* operation, int error = errno) {
    throw std::system_error(error, std::generic_category(), operation);
}

int milliseconds_left(Deadline deadline, const char* operation) {
    const auto remaining = std::chrono::ceil<Timeout>(deadline - Clock::now());
    if (remaining.count() <= 0) {
        throw std::runtime_error(std::string(operation) + ": timed out");
    }
    return static_cast<int>(std::min<Timeout::rep>(remaining.count(), INT_MAX));
}

void wait_fd(int fd, short events, Deadline deadline, const char* operation) {
    for (;;) {
        pollfd poll_fd{fd, events, 0};
        const int result = ::poll(&poll_fd, 1, milliseconds_left(deadline, operation));
        if (result > 0) {
            return;
        }
        if (result < 0 && errno != EINTR) {
            system_error(operation);
        }
    }
}

sockaddr_un address(const std::string& path) {
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (path.empty() || path.size() >= sizeof(addr.sun_path) ||
        path.find('\0') != std::string::npos) {
        throw std::invalid_argument("invalid Unix socket path");
    }
    std::memcpy(addr.sun_path, path.c_str(), path.size() + 1);
    return addr;
}

Socket new_socket() {
    const int fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd == -1) {
        system_error("socket");
    }
    return Socket(fd);
}

pid_t verify_peer(const Socket& socket) {
    ucred peer{};
    socklen_t size = sizeof(peer);
    if (::getsockopt(socket.fd(), SOL_SOCKET, SO_PEERCRED, &peer, &size) == -1) {
        system_error("getsockopt(SO_PEERCRED)");
    }
    if (peer.uid != ::geteuid()) {
        throw std::runtime_error("Unix socket peer has a different effective UID");
    }
    return peer.pid;
}

} // namespace

Socket::~Socket() { reset(); }

Socket::Socket(Socket&& other) noexcept : fd_(std::exchange(other.fd_, -1)) {}

Socket& Socket::operator=(Socket&& other) noexcept {
    if (this != &other) {
        reset();
        fd_ = std::exchange(other.fd_, -1);
    }
    return *this;
}

void Socket::reset() noexcept {
    if (fd_ != -1) {
        ::close(std::exchange(fd_, -1));
    }
}

Socket Socket::connect(const std::string& path, Deadline deadline) {
    const auto addr = address(path);
    for (;;) {
        milliseconds_left(deadline, "connect");
        auto socket = new_socket();
        int result = ::connect(socket.fd(), reinterpret_cast<const sockaddr*>(&addr), sizeof(addr));
        int error = result == 0 ? 0 : errno;
        if (error == EINPROGRESS) {
            wait_fd(socket.fd(), POLLOUT, deadline, "connect");
            socklen_t size = sizeof(error);
            if (::getsockopt(socket.fd(), SOL_SOCKET, SO_ERROR, &error, &size) == -1) {
                system_error("getsockopt(SO_ERROR)");
            }
        }
        if (error == 0) {
            verify_peer(socket);
            return socket;
        }
        if (error == EINTR) {
            continue;
        }
        if (error != ENOENT && error != ECONNREFUSED && error != EAGAIN) {
            system_error("connect", error);
        }
        std::this_thread::sleep_for(Timeout(std::min(10, milliseconds_left(deadline, "connect"))));
    }
}

void Socket::read(void* data, std::size_t size, Deadline deadline) const {
    auto* next = static_cast<unsigned char*>(data);
    while (size != 0) {
        wait_fd(fd_, POLLIN, deadline, "socket read");
        const auto n = ::recv(fd_, next, size, 0);
        if (n == 0) {
            throw std::runtime_error("socket read: peer disconnected");
        }
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN) {
                continue;
            }
            system_error("recv");
        }
        next += n;
        size -= static_cast<std::size_t>(n);
    }
}

void Socket::write(const void* data, std::size_t size, Deadline deadline) const {
    auto* next = static_cast<const unsigned char*>(data);
    while (size != 0) {
        wait_fd(fd_, POLLOUT, deadline, "socket write");
        const auto n = ::send(fd_, next, size, MSG_NOSIGNAL);
        if (n <= 0) {
            if (n < 0 && (errno == EINTR || errno == EAGAIN)) {
                continue;
            }
            system_error("send", n == 0 ? EIO : errno);
        }
        next += n;
        size -= static_cast<std::size_t>(n);
    }
}

void Socket::shutdown_write() const {
    if (::shutdown(fd_, SHUT_WR) == -1) {
        system_error("shutdown(SHUT_WR)");
    }
}

void Socket::expect_eof(Deadline deadline) const {
    for (;;) {
        wait_fd(fd_, POLLIN, deadline, "terminal frame");
        std::uint8_t byte;
        const auto n = ::recv(fd_, &byte, 1, 0);
        if (n == 0) {
            return;
        }
        if (n > 0) {
            throw std::runtime_error("unexpected data after terminal frame");
        }
        if (errno != EINTR && errno != EAGAIN) {
            system_error("recv(terminal frame)");
        }
    }
}

Listener::Listener(const std::string& path) {
    address(path);
    path_ = std::filesystem::absolute(path).string();
    const auto addr = address(path_);
    const auto parent = std::filesystem::path(path_).parent_path();
    struct stat info{};
    if (::stat(parent.c_str(), &info) == -1) {
        system_error("stat(socket directory)");
    }
    if (!S_ISDIR(info.st_mode) || info.st_uid != ::geteuid() || (info.st_mode & 0077) != 0) {
        throw std::runtime_error("socket directory must be private and owned by the current user");
    }
    socket_ = new_socket();
    if (::bind(socket_.fd(), reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == -1) {
        system_error("bind");
    }
    if (::lstat(path_.c_str(), &info) == -1) {
        system_error("lstat(bound socket)");
    }
    path_device_ = info.st_dev;
    path_inode_ = info.st_ino;
    if (::listen(socket_.fd(), 1) == -1) {
        const int error = errno;
        reset();
        system_error("listen", error);
    }
}

Listener::~Listener() { reset(); }

Socket Listener::accept(Deadline deadline, pid_t* peer_pid) {
    for (;;) {
        wait_fd(socket_.fd(), POLLIN, deadline, "accept");
        const int fd = ::accept4(socket_.fd(), nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
        if (fd != -1) {
            Socket peer(fd);
            const auto pid = verify_peer(peer);
            if (peer_pid != nullptr) {
                *peer_pid = pid;
            }
            socket_.reset();
            return peer;
        }
        if (errno != EINTR && errno != EAGAIN) {
            system_error("accept");
        }
    }
}

void Listener::reset() noexcept {
    socket_.reset();
    struct stat info{};
    if (!path_.empty() && ::lstat(path_.c_str(), &info) == 0 &&
        info.st_dev == path_device_ && info.st_ino == path_inode_) {
        ::unlink(path_.c_str());
    }
    path_.clear();
}

} // namespace gpulink::detail
