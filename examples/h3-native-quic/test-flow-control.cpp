#include "h3-receive-window.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

constexpr size_t MiB = 1024 * 1024;
constexpr uint64_t rtt_us = 100000;

void check(bool condition, const char * description) {
    if (!condition) {
        std::fprintf(stderr, "H3 receive window: %s\n", description);
        std::exit(EXIT_FAILURE);
    }
}

void test_grants_follow_consumption() {
    h3_receive_window rx(4 * MiB, 12 * MiB);
    check(rx.window == 4 * MiB && rx.granted == 4 * MiB, "initial credit");
    check(!rx.update(0, 1000, rtt_us), "a paused application needs no new credit");
    check(!rx.update(MiB - 1, 2000, rtt_us), "batch small reads");
    check(rx.update(MiB, 3000, rtt_us), "grant after draining a quarter window");
    check(rx.granted == 5 * MiB, "grant offset includes consumed bytes");
    check(!rx.update(MiB, 1000000, rtt_us), "a pause must not release more credit");
    check(rx.window == 4 * MiB && rx.granted == 5 * MiB, "unchanged during pause");
}

void test_growth_and_ceiling() {
    h3_receive_window rx(4 * MiB, 12 * MiB);
    rx.update(0, 1000, rtt_us);
    check(rx.update(2 * MiB, 51000, rtt_us), "first fast half-window drain");
    check(rx.window == 8 * MiB && rx.granted == 10 * MiB, "double after fast drain");
    check(rx.update(6 * MiB, 101000, rtt_us), "second fast half-window drain");
    check(rx.window == 12 * MiB && rx.granted == 18 * MiB, "clamp growth to receiver budget");
    check(rx.update(12 * MiB, 151000, rtt_us), "replenish credit at maximum size");
    check(rx.window == 12 * MiB && rx.granted == 24 * MiB, "bounded credit keeps sliding");
}

void test_growth_after_idle() {
    h3_receive_window rx(4 * MiB, 12 * MiB);
    rx.update(0, 1000, rtt_us);
    check(rx.update(2 * MiB, 201000, rtt_us), "slow drain still replenishes credit");
    check(rx.window == 4 * MiB, "slow drain does not justify growth");
    check(rx.update(4 * MiB, 701000, rtt_us), "drain after a long pause");
    check(rx.window == 4 * MiB, "elapsed idle time is included in the sample");
    check(rx.update(6 * MiB, 751000, rtt_us), "subsequent fast sample");
    check(rx.window == 8 * MiB && rx.granted == 14 * MiB, "growth recovers after idle");
}

void test_fixed_ceiling() {
    h3_receive_window rx(4 * MiB, 4 * MiB);
    rx.update(0, 1000, rtt_us);
    check(rx.update(2 * MiB, 2000, rtt_us), "fast reads replenish a fixed budget");
    check(rx.window == 4 * MiB && rx.granted == 6 * MiB, "minimum configured ceiling");
}

} // namespace

int main() {
    test_grants_follow_consumption();
    test_growth_and_ceiling();
    test_growth_after_idle();
    test_fixed_ceiling();
    return EXIT_SUCCESS;
}
