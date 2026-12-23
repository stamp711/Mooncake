// Copyright 2026 KVCache.AI
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <vector>

#include "tent/transport/rdma/slice.h"

namespace mooncake {
namespace tent {

inline constexpr uint64_t kMinReadPacingBurstBytes = 64 * 1024;
inline constexpr uint64_t kDefaultReadPacingBurstBytes = 128 * 1024;

// Per-NIC RDMA_READ rate pacer shared across workers.
struct alignas(64) NicPacer {
    std::atomic<uint64_t> virtual_clock_ns{0};

    // Separate cache line so blocked workers polling refund_seq do not
    // contend with tryAcquire CASes on virtual_clock_ns.
    alignas(64) std::atomic<uint64_t> rate_bps{0};
    std::atomic<uint64_t> refund_seq{0};
    double link_rate_ratio = 0.0;
    uint64_t burst_bytes = kDefaultReadPacingBurstBytes;

    static uint64_t gbpsToBps(double gbps) noexcept {
        return gbps > 0.0 ? static_cast<uint64_t>(gbps * (1e9 / 8.0)) : 0;
    }

    static uint64_t bytesToNs(uint64_t bytes, uint64_t rate) noexcept {
        return static_cast<uint64_t>(
            (static_cast<unsigned __int128>(bytes) * 1000000000ULL) / rate);
    }

    void setRateFromLinkGbps(double effective_gbps) noexcept {
        if (link_rate_ratio > 0.0 && effective_gbps > 0.0) {
            rate_bps.store(gbpsToBps(effective_gbps * link_rate_ratio),
                           std::memory_order_relaxed);
        }
    }

    bool tryAcquire(uint64_t bytes, uint64_t now_ns, uint64_t rate,
                    uint64_t& blocked_until_ns,
                    uint64_t& blocked_seq) noexcept {
        if (rate == 0) return true;
        const uint64_t burst_ns = bytesToNs(burst_bytes, rate);
        const uint64_t cost_ns = bytesToNs(bytes, rate);
        // Load before virtual_clock_ns; pairs with release in releaseUnused.
        const uint64_t seq = refund_seq.load(std::memory_order_acquire);
        uint64_t cur = virtual_clock_ns.load(std::memory_order_relaxed);
        while (true) {
            if (cur > now_ns + burst_ns) {
                blocked_until_ns = cur - burst_ns;
                blocked_seq = seq;
                return false;
            }
            if (virtual_clock_ns.compare_exchange_weak(
                    cur, std::max(cur, now_ns) + cost_ns,
                    std::memory_order_relaxed, std::memory_order_relaxed)) {
                return true;
            }
        }
    }

    void releaseUnused(uint64_t claimed_b, uint64_t sent_b,
                       uint64_t rate) noexcept {
        if (rate == 0 || sent_b >= claimed_b) return;
        const uint64_t refund_ns = bytesToNs(claimed_b - sent_b, rate);
        if (refund_ns == 0) return;
        virtual_clock_ns.fetch_sub(refund_ns, std::memory_order_relaxed);
        refund_seq.fetch_add(1, std::memory_order_release);
    }
};

// Worker-local per-NIC RDMA_READ priority queues.
struct NicReadQueues {
    static constexpr int kNumTiers = PRIO_LOW + 1;

    uint64_t blocked_until_ns = 0;
    uint64_t blocked_seq = 0;

    bool empty() const noexcept {
        for (const auto& tier : tiers_) {
            if (!tier.empty()) return false;
        }
        return true;
    }

    void pushBack(int prio, RdmaSlice* slice) {
        tiers_[std::clamp(prio, 0, kNumTiers - 1)].push_back(slice);
    }

    uint64_t claimBytes(uint64_t burst_cap) const noexcept {
        uint64_t sum = 0;
        for (const auto& tier : tiers_) {
            for (const RdmaSlice* s : tier) {
                if (s->length > burst_cap - sum) {
                    return sum > 0 ? sum : s->length;
                }
                sum += s->length;
                if (sum == burst_cap) return sum;
            }
        }
        return sum;
    }

    // Post contiguous same-path runs up to `budget`, rotating full QPs once.
    template <typename PostFn>
    uint64_t drain(uint64_t budget, PostFn&& post) {
        uint64_t sent = 0;
        for (auto& tier : tiers_) {
            size_t left = tier.size();
            while (left > 0 && tier.front()->length <= budget) {
                batch_.clear();
                RdmaSlice* head = tier.front();
                while (left > 0 && samePath(tier.front(), head) &&
                       tier.front()->length <= budget) {
                    RdmaSlice* s = tier.front();
                    budget -= s->length;
                    tier.pop_front();
                    --left;
                    batch_.push_back(s);
                }
                sent += post(batch_);
                if (!batch_.empty()) {
                    for (RdmaSlice* s : batch_) {
                        budget += s->length;
                        tier.push_back(s);
                    }
                    while (left > 0 && samePath(tier.front(), batch_.front())) {
                        tier.push_back(tier.front());
                        tier.pop_front();
                        --left;
                    }
                }
            }
            if (left > 0) break;
        }
        return sent;
    }

    template <typename DropPred>
    void sweepAndPromote(uint64_t now_ns, uint64_t timeout_ns, bool per_entry,
                         DropPred&& drop) {
        for (auto& tier : tiers_) std::erase_if(tier, drop);
        if (promoteTier(PRIO_MEDIUM, PRIO_HIGH, now_ns, timeout_ns,
                        per_entry) &&
            !per_entry) {
            return;
        }
        promoteTier(PRIO_LOW, PRIO_MEDIUM, now_ns, timeout_ns, per_entry);
    }

   private:
    std::deque<RdmaSlice*> tiers_[kNumTiers];
    std::vector<RdmaSlice*> batch_;

    static bool samePath(const RdmaSlice* a, const RdmaSlice* b) noexcept {
        return a->source_dev_id == b->source_dev_id &&
               a->target_dev_id == b->target_dev_id &&
               a->task->request.target_id == b->task->request.target_id;
    }

    static bool isTimedOut(uint64_t ts, uint64_t now_ns,
                           uint64_t timeout_ns) noexcept {
        return ts > 0 && now_ns >= ts && (now_ns - ts) >= timeout_ns;
    }

    bool promoteTier(int from, int to, uint64_t now_ns, uint64_t timeout_ns,
                     bool per_entry) {
        auto& src = tiers_[from];
        if (src.empty()) return false;
        auto& dst = tiers_[to];
        if (!per_entry) {
            if (!isTimedOut(src.front()->enqueue_ts, now_ns, timeout_ns)) {
                return false;
            }
            dst.insert(dst.end(), src.begin(), src.end());
            src.clear();
            return true;
        }
        bool promoted = false;
        for (size_t n = src.size(); n > 0; --n) {
            RdmaSlice* s = src.front();
            src.pop_front();
            if (isTimedOut(s->enqueue_ts, now_ns, timeout_ns)) {
                dst.push_back(s);
                promoted = true;
            } else {
                src.push_back(s);
            }
        }
        return promoted;
    }
};

}  // namespace tent
}  // namespace mooncake
