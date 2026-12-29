// Measures what an approximation costs: decodes a fixed text one token at a time and records the
// predictions. Takes the worker options of MoEShift and its runtime environment, plus
// FORCED_TEXT, FORCED_OUT, FORCED_BEGIN (tokens read as a batch) and FORCED_N (tokens decoded).
// Compare two recordings with benchmarks/compare-forced.py.
#include "arg.h"
#include "common.h"
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <vector>

int main(int argc, char ** argv) {
    const char * path = getenv("FORCED_TEXT"), * target = getenv("FORCED_OUT");
    const char * first = getenv("FORCED_BEGIN"), * count = getenv("FORCED_N");
    if (!path || !target || !first || !count) {
        fprintf(stderr, "set FORCED_TEXT, FORCED_OUT, FORCED_BEGIN and FORCED_N\n");
        return 1;
    }
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SERVER)) return 1;
    // Same setup as the server.
    setenv("LLAMA_KV_GROW", "1", 1);
    setenv("LLAMA_LES_DECODE_BANK", std::to_string(params.les_decode_bank).c_str(), 1);
    params.n_batch = params.n_ubatch = params.les_prefill_max_tokens;
    params.moe_slot_bank = params.les_prefill_bank;
    params.n_parallel = 1;
    params.warmup = false;
    llama_backend_init();
    auto init = common_init_from_params(params);
    auto * ctx = init->context();
    if (!ctx) return 1;
    std::stringstream text;
    text << std::ifstream(path).rdbuf();
    auto tokens = common_tokenize(ctx, text.str(), true, false);
    const int begin = atoi(first), n = std::min<int>(atoi(count), int(tokens.size()) - begin - 1);
    if (begin < 1 || n < 1) {
        fprintf(stderr, "the text has only %zu tokens\n", tokens.size());
        return 1;
    }
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(init->model())), top = 256;
    FILE * out = fopen(target, "wb");
    if (!out || llama_decode(ctx, llama_batch_get_one(tokens.data(), begin))) return 1;
    std::vector<int> ids(vocab);
    double total = 0;
    for (int i = 0; i < n; ++i) {
        const int64_t start = ggml_time_us();
        if (llama_decode(ctx, llama_batch_get_one(&tokens[begin + i], 1))) return 1;
        const float * logits = llama_get_logits_ith(ctx, -1);
        const float ms = (ggml_time_us() - start)/1000.0f;
        const float peak = *std::max_element(logits, logits + vocab);
        double sum = 0;
        for (int v = 0; v < vocab; ++v) sum += std::exp(double(logits[v] - peak));
        const double norm = peak + std::log(sum);
        const float nll = norm - logits[tokens[begin + i + 1]];
        total += nll;
        for (int v = 0; v < vocab; ++v) ids[v] = v;
        std::partial_sort(ids.begin(), ids.begin() + top, ids.end(), [&](int a, int b) { return logits[a] > logits[b]; });
        fwrite(&nll, 4, 1, out);
        fwrite(&ms, 4, 1, out);
        fwrite(ids.data(), 4, top, out);
        for (int k = 0; k < top; ++k) {
            const float p = logits[ids[k]] - norm;
            fwrite(&p, 4, 1, out);
        }
    }
    fclose(out);
    printf("%d tokens, mean loss %.5f\n", n, total/n);
}
