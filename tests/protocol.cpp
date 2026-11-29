#include "protocol.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include <sys/socket.h>

using namespace gpulink::detail;
using namespace std::chrono_literals;

namespace {

void require(bool condition, const char* what) {
    if (!condition) {
        throw std::runtime_error(what);
    }
}

template<class Fn>
void rejects(Fn call, std::string_view message) {
    try {
        call();
    } catch (const std::exception& error) {
        if (std::string_view(error.what()).find(message) == std::string_view::npos) {
            throw;
        }
        return;
    }
    throw std::runtime_error("expected failure containing " + std::string(message));
}

std::pair<Socket, Socket> pair() {
    int fds[2];
    if (::socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0, fds) != 0) {
        throw std::runtime_error("socketpair failed");
    }
    return {Socket(fds[0]), Socket(fds[1])};
}

struct Directory {
    Directory() {
        char name[] = "/tmp/gpulink-test-XXXXXX";
        const auto created = ::mkdtemp(name);
        require(created != nullptr, "mkdtemp failed");
        path = created;
    }
    ~Directory() { std::filesystem::remove_all(path); }
    std::filesystem::path path;
};

void pathname_and_timeout() {
    Directory directory;
    const auto path = (directory.path / "channel.sock").string();
    rejects([&] { Socket::connect(path, Clock::now() + 30ms); }, "connect: timed out");
    {
        Listener listener(path);
        rejects([&] { listener.accept(Clock::now() + 30ms); }, "accept: timed out");
        rejects([&] { Listener duplicate(path); }, "bind");
        auto client = Socket::connect(path, Clock::now() + 1s);
        auto server = listener.accept(Clock::now() + 1s);
        rejects([&] { Socket::connect(path, Clock::now() + 30ms); }, "connect: timed out");
        require(std::filesystem::is_socket(path), "pathname removed before close");
        client.reset();
        char byte = 0;
        rejects([&] { server.read(&byte, 1, Clock::now() + 1s); }, "peer disconnected");
        rejects([&] { server.write(&byte, 1, Clock::now() + 1s); }, "send");
    }
    require(!std::filesystem::exists(path), "listener left a socket pathname");
    {
        Listener listener(path);
        std::filesystem::remove(path);
        std::ofstream replacement(path);
        replacement << "keep";
    }
    require(std::filesystem::is_regular_file(path), "listener removed a replacement file");

    using std::filesystem::perms;
    std::filesystem::permissions(directory.path, perms::group_exec, std::filesystem::perm_options::add);
    rejects([&] { Listener public_path((directory.path / "other.sock").string()); }, "private");
}

void framing() {
    auto [left, right] = pair();
    Wire frames(std::move(right), 1s);
    auto writer = std::async(std::launch::async, [&] {
        const std::uint8_t bytes[] = {1, 6, 0, 3, 'b', 'y', 'e'};
        for (const auto byte : bytes) {
            left.write(&byte, 1, Clock::now() + 1s);
        }
    });
    const auto frame = frames.receive();
    writer.get();
    require(frame.type == Type::closed && frame.size == 3 && frame.data[2] == 'e', "bad frame");

    const std::uint8_t wrong_version[] = {2, 1, 0, 0};
    left.write(wrong_version, sizeof(wrong_version), Clock::now() + 1s);
    rejects([&] { frames.receive(); }, "unsupported protocol version");

    const std::uint8_t wrong_type[] = {1, 99, 0, 0};
    left.write(wrong_type, sizeof(wrong_type), Clock::now() + 1s);
    rejects([&] { frames.receive(); }, "unknown control message");

    const std::uint8_t oversized[] = {1, 1, 1, 1};
    left.write(oversized, sizeof(oversized), Clock::now() + 1s);
    rejects([&] { frames.receive(); }, "control frame too large");

    const std::uint8_t truncated[] = {1, 1, 0, 2, 42};
    left.write(truncated, sizeof(truncated), Clock::now() + 1s);
    left.reset();
    rejects([&] { frames.receive(); }, "peer disconnected");
}

void handoff() {
    auto [left, right] = pair();
    Sender sender(std::move(left), 2s);
    Receiver receiver(std::move(right), 2s);
    Offer offer{4};
    offer.uuid.front() = 21;
    offer.handle.back() = 42;
    auto opened = std::async(std::launch::async, [&] { sender.open(offer, true); });
    const auto actual = receiver.offer(true, 4);
    require(actual.capacity == 4 && actual.uuid == offer.uuid && actual.handle == offer.handle,
            "HELLO fields did not round-trip");
    receiver.opened();
    opened.get();
    require(sender.export_pending(), "export exposure was not recorded");

    sender.acquire();
    rejects([&] { sender.publish(0); }, "invalid payload length");
    rejects([&] { sender.publish(5); }, "invalid payload length");
    sender.publish(1);
    auto ready = receiver.receive();
    require(ready && ready->sequence == 1 && ready->bytes == 1, "first READY mismatch");
    auto acquire = std::async(std::launch::async, [&] { sender.acquire(); });
    require(acquire.wait_for(60ms) == std::future_status::timeout, "borrow ended before ACK");
    receiver.release();
    acquire.get();

    for (std::uint64_t sequence = 2; sequence <= 100; ++sequence) {
        if (sequence != 2) {
            sender.acquire();
        }
        sender.publish(4);
        ready = receiver.receive();
        require(ready && ready->sequence == sequence && ready->bytes == 4, "READY mismatch");
        receiver.release();
    }

    auto closing = std::async(std::launch::async, [&] { sender.close(); });
    require(!receiver.receive(), "expected FIN");
    require(closing.wait_for(60ms) == std::future_status::timeout, "close ended before CLOSED");
    receiver.close();
    closing.get();
    require(!sender.export_pending(), "export remained exposed after CLOSED");
}

void rejected_ready(std::uint64_t sequence, std::uint64_t bytes, bool repeated,
                    std::string_view error) {
    auto [left, right] = pair();
    Wire fake(std::move(left), 1s);
    Receiver receiver(std::move(right), 1s);
    std::uint8_t hello[88]{};
    put_u64(hello, 4);
    fake.send(Type::hello, hello, sizeof(hello));
    receiver.offer(true, 4);
    receiver.opened();
    require(fake.receive().type == Type::opened, "missing OPENED");

    std::uint8_t ready[16];
    put_u64(ready, sequence);
    put_u64(ready + 8, bytes);
    fake.send(Type::ready, ready, sizeof(ready));
    if (repeated) {
        require(receiver.receive().has_value(), "missing initial READY");
        receiver.release();
        require(fake.receive().type == Type::ack, "missing ACK");
        fake.send(Type::ready, ready, sizeof(ready));
    }
    rejects([&] { receiver.receive(); }, error);
    receiver.abort(true, error);
    require(fake.receive().type == Type::closed, "failure did not report unmapping");
}

void rejected_ack() {
    auto [left, right] = pair();
    Sender sender(std::move(left), 1s);
    Wire fake(std::move(right), 1s);
    fake.send(Type::opened);
    sender.open(Offer{4}, true);
    sender.acquire();
    sender.publish(4);
    require(fake.receive().type == Type::hello && fake.receive().type == Type::ready,
            "missing HELLO or READY");
    std::uint8_t ack[8];
    put_u64(ack, 2);
    fake.send(Type::ack, ack, sizeof(ack));
    rejects([&] { sender.wait(); }, "invalid ACK sequence");
    require(sender.export_pending(), "invalid ACK falsely proved import closure");
}

void failed_open(Type reply, std::string_view error, bool empty = false) {
    auto [left, right] = pair();
    Sender sender(std::move(left), 35ms);
    Wire fake(std::move(right), 1s);
    if (reply != Type::hello) {
        fake.send(reply, "setup failed", empty ? 0 : 12);
    }
    rejects([&] { sender.open(Offer{4}, true); }, error);
    require(sender.export_pending() == (reply != Type::closed || empty),
            "only CLOSED can certify that there is no mapping");
}

void staged_payload() {
    auto [left, right] = pair();
    Sender sender(std::move(left), 2s);
    Receiver receiver(std::move(right), 2s);
    std::vector<std::uint8_t> payload(1024 * 1024, 42);
    payload.back() = 91;
    std::vector<std::uint8_t> received(payload.size());
    auto worker = std::async(std::launch::async, [&] {
        sender.open(Offer{payload.size()}, false);
        sender.acquire();
        sender.publish(payload.size(), payload.data());
        sender.close();
    });
    receiver.offer(false, payload.size());
    receiver.opened();
    const auto ready = receiver.receive(received.data());
    require(ready && payload == received, "partial payload transfer");
    receiver.release();
    require(!receiver.receive(received.data()), "expected staged FIN");
    receiver.close();
    worker.get();
}

} // namespace

int main() {
    try {
        pathname_and_timeout();
        framing();
        handoff();
        rejected_ready(2, 1, false, "invalid READY sequence");
        rejected_ready(1, 1, true, "invalid READY sequence");
        rejected_ready(1, 0, false, "invalid READY payload length");
        rejected_ready(1, 5, false, "invalid READY payload length");
        rejected_ack();
        failed_open(Type::error, "peer ERROR: setup failed");
        failed_open(Type::closed, "peer CLOSED: setup failed");
        failed_open(Type::closed, "expected OPENED", true);
        failed_open(Type::hello, "timed out");
        staged_payload();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
