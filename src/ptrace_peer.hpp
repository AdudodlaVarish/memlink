#pragma once

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <system_error>

#include <sys/prctl.h>
#include <sys/types.h>

namespace gpulink::detail {

class PtracePeer {
public:
    explicit PtracePeer(pid_t pid) {
        if (pid <= 0) {
            throw std::runtime_error("IPC peer does not have a visible PID for PR_SET_PTRACER");
        }
        set(pid, "prctl(PR_SET_PTRACER, consumer PID)");
    }

    ~PtracePeer() {
        if (active_ && ::prctl(PR_SET_PTRACER, 0UL, 0UL, 0UL, 0UL) == -1) {
            std::fprintf(stderr, "prctl(PR_SET_PTRACER, revoke consumer) during cleanup: %s\n",
                         std::strerror(errno));
        }
    }

    PtracePeer(const PtracePeer&) = delete;
    PtracePeer& operator=(const PtracePeer&) = delete;

    void revoke() {
        set(0, "prctl(PR_SET_PTRACER, revoke consumer)");
        active_ = false;
    }

private:
    static void set(pid_t pid, const char* operation) {
        if (::prctl(PR_SET_PTRACER, static_cast<unsigned long>(pid), 0UL, 0UL, 0UL) == -1) {
            throw std::system_error(errno, std::generic_category(), operation);
        }
    }

    bool active_ = true;
};

} // namespace gpulink::detail
