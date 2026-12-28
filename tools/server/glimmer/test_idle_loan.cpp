// Phase 2 Glimmer idle-loan gate driver.
//
// Usage: BEL_GLIMMER_IDLE_VMM=1 bel-idle-loan-test <model.gguf> <draft.gguf>
//        [capacity=262144] [scramble_seconds=2] [max_new=32]
//
// Generates greedily from a fixed prompt, lends the VMM tail slab to a
// scramble stand-in, restores it, and generates the same prompt again.
// Reports loan/wake timings and whether the emitted token sequences
// match (structural parity gate). Requires GPU; no pool, no wallet.

#include "glimmer.h"
#include "../idle/scramble.hpp"
#include "common.h" // common_tokenize

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

namespace {

double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Run {
    std::vector<llama_token> tokens;
    glimmer_stats stats;
};

Run generate(glimmer_engine & engine, const std::vector<llama_token> & prompt, int limit) {
    Run r;
    auto emit = [&](llama_token t) {
        r.tokens.push_back(t);
        return true;
    };
    auto cancelled = []() { return false; };
    r.stats = engine.generate(prompt, {}, limit, false, emit, cancelled, nullptr);
    return r;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <draft.gguf> [capacity] [scramble_seconds] [max_new]\n", argv[0]);
        return 2;
    }
    if (!std::getenv("BEL_GLIMMER_IDLE_VMM")) {
        std::fprintf(stderr, "refusing: BEL_GLIMMER_IDLE_VMM=1 is required (VMM slab loan)\n");
        return 2;
    }
    const int capacity = argc > 3 ? std::atoi(argv[3]) : 262144;
    const int scramble_s = argc > 4 ? std::atoi(argv[4]) : 2;
    const int max_new = argc > 5 ? std::atoi(argv[5]) : 32;

    glimmer_config cfg;
    cfg.mode = "agent";
    cfg.draft_path = argv[2];
    cfg.basin_bits = 8;
    cfg.ngram = false;
    cfg.trace = true;

    std::printf("LOAN_TEST loading model %s draft %s capacity=%d\n", argv[1], argv[2], capacity);
    glimmer_engine engine(argv[1], capacity, cfg);
    const auto info = engine.idle_loan_info();
    std::printf("LOAN_INFO vmm=%d page=%zu slab_start=%zu slab_bytes=%zu arena_capacity=%zu stored=%zu\n",
                (int) info.vmm, info.page, info.slab_start, info.slab_bytes, info.arena_capacity, info.stored);
    if (!info.vmm || info.slab_bytes < size_t(2304) * 1024 * 1024) {
        std::fprintf(stderr, "refusing: VMM slab not usable\n");
        return 2;
    }

    const auto * vocab = llama_model_get_vocab(engine.model());
    const std::vector<llama_token> prompt =
        common_tokenize(vocab, "Say hello in one short sentence.", false);
    std::printf("LOAN_TEST prompt_tokens=%zu\n", prompt.size());

    std::printf("LOAN_TEST run1 (baseline)\n");
    Run r1 = generate(engine, prompt, max_new);
    std::printf("RUN1 emitted=%d decode_ms=%.1f prompt_ms=%.1f\n", r1.stats.emitted,
                r1.stats.decode_ms, r1.stats.prompt_ms);
    std::fflush(stdout);

    double t = now_ms();
    const bool begun = engine.idle_loan_begin();
    const double begin_ms = now_ms() - t;
    std::printf("LOAN_BEGIN ok=%d ms=%.1f lent=%d\n", (int) begun, begin_ms, (int) engine.idle_loan_lent());
    if (!begun) {
        std::fprintf(stderr, "loan_begin failed\n");
        return 1;
    }

    ScrambleWorker scramble;
    double stop_ms = 0.0;
    if (!std::getenv("BEL_GLIMMER_TEST_NO_SCRAMBLE")) {
        if (!scramble.start()) {
            std::fprintf(stderr, "scramble start failed\n");
            engine.idle_loan_end();
            return 1;
        }
        std::printf("LOAN_TEST scramble running %d s over %zu MiB\n", scramble_s, scramble.bytes() / 1048576);
        std::this_thread::sleep_for(std::chrono::seconds(scramble_s));
        stop_ms = scramble.stop_and_free();
        std::printf("SCRAMBLE_STOP ms=%.1f\n", stop_ms);
    } else {
        std::printf("LOAN_TEST scramble skipped (BEL_GLIMMER_TEST_NO_SCRAMBLE)\n");
        std::fflush(stdout);
    }

    t = now_ms();
    const bool ended = engine.idle_loan_end();
    const double end_ms = now_ms() - t;
    std::printf("LOAN_END ok=%d ms=%.1f lent=%d\n", (int) ended, end_ms, (int) engine.idle_loan_lent());
    if (!ended) {
        std::fprintf(stderr, "loan_end failed\n");
        return 1;
    }

    std::printf("LOAN_TEST run2 (after loan)\n");
    Run r2 = generate(engine, prompt, max_new);
    std::printf("RUN2 emitted=%d decode_ms=%.1f prompt_ms=%.1f\n", r2.stats.emitted,
                r2.stats.decode_ms, r2.stats.prompt_ms);

    const bool parity = r1.tokens == r2.tokens;
    std::printf("PARITY tokens_identical=%d run1_n=%zu run2_n=%zu\n",
                (int) parity, r1.tokens.size(), r2.tokens.size());
    std::printf("SUMMARY begin_ms=%.1f stop_ms=%.1f end_ms=%.1f parity=%d\n",
                begin_ms, stop_ms, end_ms, (int) parity);
    return parity ? 0 : 1;
}
