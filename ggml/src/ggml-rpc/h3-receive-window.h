#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

// Single H3 stream. Offsets count bytes read by the application. The memory
// ceiling is a per-connection budget, independent of the sender's pacing rate.
struct h3_receive_window {
    h3_receive_window(size_t initial, size_t maximum)
        : window(initial), granted(initial), maximum(maximum) {}

    bool update(uint64_t consumed, uint64_t now_us, uint64_t rtt_us) {
        if (!sample_started) {
            sample_started = true;
            sample_time = now_us;
            sample_offset = consumed;
        }
        if (consumed - sample_offset >= window / 2) {
            if (now_us - sample_time < rtt_us) {
                window = std::min(maximum, 2 * window);
            }
            sample_time = now_us;
            sample_offset = consumed;
        }

        const uint64_t next = consumed + window;
        if (next - granted < window / 4) return false;
        granted = next;
        return true;
    }

    size_t window;
    uint64_t granted;

private:
    const size_t maximum;
    bool sample_started = false;
    uint64_t sample_time = 0;
    uint64_t sample_offset = 0;
};
