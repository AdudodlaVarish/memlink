#include "gpulink.hpp"

#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

void invalid(const std::function<void()>& call, const char* text) {
    try {
        call();
    } catch (const std::invalid_argument& error) {
        if (std::string(error.what()).find(text) != std::string::npos) return;
        throw;
    }
    throw std::runtime_error(std::string("expected invalid option: ") + text);
}

void accepted_until_connect(gpulink::Options options) {
    try {
        gpulink::Consumer consumer("/tmp/gpulink-api-validation-no-socket", 0, options);
    } catch (const std::invalid_argument&) {
        throw std::runtime_error("valid options rejected before socket connect");
    } catch (const std::exception& error) {
        if (std::string(error.what()).find("connect:") == std::string::npos) throw;
    }
}

void both_reject(gpulink::Options options, const char* reason) {
    invalid([&] { gpulink::Producer producer("/tmp/unused", 4096, 0, options); }, reason);
    invalid([&] { gpulink::Consumer consumer("/tmp/unused", 0, options); }, reason);
}

} // namespace

int main() {
    try {
        for (const auto depth : {std::size_t{0}, std::size_t{3}, std::size_t{100},
                                 std::numeric_limits<std::size_t>::max()}) {
            gpulink::Options options;
            options.queue_depth = depth;
            both_reject(options, "queue_depth");
        }
        gpulink::Options options;
        options.queue_depth = 2;
        both_reject(options, "requires IpcEvents");
        options.sync_mode = gpulink::SyncMode::IpcEvents;
        options.timeout = std::chrono::milliseconds::zero();
        both_reject(options, "control timeout");
        options.timeout = std::chrono::milliseconds(5000);
        options.max_allocation_bytes = 1;
        invalid([&] { gpulink::Producer producer("/tmp/unused", 4096, 0, options); },
                "allocation exceeds configured limit");
        options.max_allocation_bytes = 0;
        both_reject(options, "limits must be positive");

        gpulink::Options accepted;
        accepted.timeout = std::chrono::milliseconds(1);
        accepted_until_connect(accepted);
        options = {};
        options.timeout = std::chrono::milliseconds(1);
        options.sync_mode = gpulink::SyncMode::IpcEvents;
        accepted_until_connect(options);
        options.queue_depth = 2;
        accepted_until_connect(options);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
