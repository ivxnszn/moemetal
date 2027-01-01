#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "../ggml/src/ggml-metal/ggml-metal-impl.h"
#include "../ggml/src/ggml-metal/bridge.h"
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <atomic>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

// The dense projection that skips zero inputs must keep every bit of the ordinary one.
static void test_nemo_columns(ggml_backend_t backend) {
    const int k = 12288, m = 3072;
    auto * constant = ggml_init({ggml_tensor_overhead(), nullptr, true});
    auto * weights = ggml_new_tensor_2d(constant, GGML_TYPE_Q8_0, k, m);
    auto weight_buffer = ggml_backend_alloc_ctx_tensors(constant, backend);
    ggml_backend_buffer_set_usage(weight_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    auto * ctx = ggml_init({1024*1024, nullptr, true});
    auto * hidden = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
    auto * squared = ggml_custom_inplace(ctx, ggml_dup(ctx, hidden), nullptr, 0, [](ggml_tensor *, int, int, void *) {}, 1, nullptr);
    squared->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_NEMO_RELU_SQR;
    auto * same = ggml_cont(ctx, squared);
    auto * reference = ggml_mul_mat(ctx, weights, same);
    auto * sparse = ggml_mul_mat(ctx, weights, squared);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, reference);
    ggml_build_forward_expand(graph, sparse);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    std::mt19937 rng(7);
    std::normal_distribution<float> normal;
    std::vector<float> w(size_t(k)*m), x(k), want(m), got(m);
    for (auto & v : w) v = normal(rng);
    std::vector<uint8_t> quantized(ggml_nbytes(weights));
    ggml_quantize_chunk(GGML_TYPE_Q8_0, w.data(), quantized.data(), 0, m, k, nullptr);
    ggml_backend_tensor_set(weights, quantized.data(), 0, quantized.size());
    // From no zero at all to nothing else. About 73% in the model.
    for (float mean : {40.0f, 0.0f, -0.6f, -2.5f, -40.0f}) {
        for (auto & v : x) v = normal(rng) + mean;
        ggml_backend_tensor_set(hidden, x.data(), 0, ggml_nbytes(hidden));
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("Metal sparse projection failed");
        ggml_backend_tensor_get(reference, want.data(), 0, ggml_nbytes(reference));
        ggml_backend_tensor_get(sparse, got.data(), 0, ggml_nbytes(sparse));
        if (want != got) throw std::runtime_error("skipping zero inputs changed the dense projection");
        if (mean > -40 && std::abs(got[0]) == 0) throw std::runtime_error("the dense projection returned nothing");
    }
    ggml_backend_buffer_free(buffer);
    ggml_backend_buffer_free(weight_buffer);
    ggml_free(ctx);
    ggml_free(constant);
}

// Feed identical scores, including ties, to the ordinary Metal sort and the
// single-token router. Reuse the graph to catch stale generations of IDs.
template<int experts, int used>
static void test_decode_router(ggml_backend_t backend) {
    auto * ctx = ggml_init({1024*1024, nullptr, true});
    auto * scores = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, experts);
    auto * sorted = ggml_argsort_top_k(ctx, scores, used);
    auto * reference = ggml_new_graph(ctx);
    ggml_build_forward_expand(reference, sorted);
    auto * activation = ggml_silu(ctx, ggml_scale(ctx, scores, 0.25f));
    ggml_build_forward_expand(reference, activation);

    auto * selected = ggml_argsort_top_k(ctx, scores, used);
    auto * mapped = ggml_map_custom2(ctx, selected, selected,
        [](ggml_tensor * dst, const ggml_tensor * src, const ggml_tensor * pred, int, int, void *) {
            for (int j = 0; j < used; ++j) {
                int32_t id = ((const int32_t *) src->data)[j];
                ((int32_t *) dst->data)[j] = id == ((const int32_t *) pred->data)[j] ? id : -1;
            }
        }, 1, nullptr);
    mapped->op_params[GGML_MOE_SLOT_MARKER_PARAM] = GGML_MOE_SLOT_MARKER;
    mapped->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_MOE_PIPELINE;
    auto * graph = ggml_new_graph(ctx);
    auto * fused = ggml_silu(ctx, ggml_scale(ctx, scores, 0.25f));
    ggml_build_forward_expand(graph, fused);
    ggml_build_forward_expand(graph, mapped);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    std::vector<float> logits(experts);
    for (int step = 0; step < 8; ++step) {
        for (int i = 0; i < experts; ++i) logits[i] = float((i*(13+step))%71 - 35);
        if (experts == 512) logits[511-step] = 100;
        ggml_backend_tensor_set(scores, logits.data(), 0, ggml_nbytes(scores));
        if (ggml_backend_graph_compute(backend, reference) != GGML_STATUS_SUCCESS ||
                ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("Metal router computation failed");
        int32_t want[used], got[used];
        ggml_backend_tensor_get(sorted, want, 0, sizeof(want));
        ggml_backend_tensor_get(mapped, got, 0, sizeof(got));
        for (int i = 0; i < used; ++i) if (want[i] != got[i]) throw std::runtime_error("router order changed");
        std::vector<float> act(experts), ref(experts);
        ggml_backend_tensor_get(activation, ref.data(), 0, ggml_nbytes(activation));
        ggml_backend_tensor_get(fused, act.data(), 0, ggml_nbytes(fused));
        if (act != ref) throw std::runtime_error("scaled SiLU changed the decode activation");
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

// The CPU publishes mapped IDs while Metal can still write earlier router scratch.
static void test_qwen4_slot_storage(ggml_backend_t metal) {
    ggml_context_ptr ctx(ggml_init({1024*1024, nullptr, true}));
    ggml_backend_ptr cpu(ggml_backend_init_by_name("CPU", nullptr));
    if (!cpu) throw std::runtime_error("CPU backend is required");
    ggml_backend_t backends[] = {metal, cpu.get()};
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 2, 128, false, true));
    auto * graph = ggml_new_graph_custom(ctx.get(), 128, false);
    auto * scores = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 256);
    ggml_set_output(scores); // Leave the eight gathered weights as the first reusable block.
    auto * ids = ggml_argsort_top_k(ctx.get(), scores, 8);
    auto * weights = ggml_get_rows(ctx.get(), ggml_reshape_2d(ctx.get(), scores, 1, 256), ids);
    auto * sum = ggml_sum_rows(ctx.get(), ggml_reshape_1d(ctx.get(), weights, 8));
    ggml_build_forward_expand(graph, sum);
    auto * slots = ggml_map_custom1(ctx.get(), ids,
        [](ggml_tensor * dst, const ggml_tensor * src, int, int, void *) {
            for (int i = 0; i < 8; ++i) ((int32_t *) dst->data)[i] = ((const int32_t *) src->data)[i] % 21;
        }, 1, nullptr);
    slots->op_params[GGML_MOE_SLOT_MARKER_PARAM] = GGML_MOE_SLOT_MARKER;
    slots->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_MOE_PIPELINE;
    ggml_build_forward_expand(graph, slots);
    ggml_backend_sched_set_tensor_backend(sched.get(), scores, metal);
    if (!ggml_backend_sched_alloc_graph(sched.get(), graph)) throw std::runtime_error("router allocation failed");
    if (ggml_backend_sched_get_tensor_backend(sched.get(), slots) != metal)
        throw std::runtime_error("slot mapping left the Metal decode graph");
    if (slots->data == weights->data) throw std::runtime_error("CPU slot IDs alias GPU routing weights");

    float logits[256];
    for (int i = 0; i < 256; ++i) logits[i] = float(i);
    ggml_backend_tensor_set(scores, logits, 0, sizeof(logits));
    if (ggml_backend_sched_graph_compute(sched.get(), graph) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("scheduled router computation failed");
    int32_t got[8];
    ggml_backend_tensor_get(slots, got, 0, sizeof(got));
    for (int i = 0; i < 8; ++i)
        if (got[i] != (255 - i) % 21) throw std::runtime_error("incorrect mapped slot");
}

// Both phases must read the same signed slot list. Leave a valid but
// incorrect list in graph storage so accidental reads there are detectable.
template<int rows>
static void test_qwen4_slots(ggml_backend_t backend) {
    auto * ctx = ggml_init({1024*1024, nullptr, true});
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, rows);
    auto * mapped = ggml_map_custom1(ctx, ids,
        [](ggml_tensor * dst, const ggml_tensor * src, int, int, void *) {
            for (int j = 0; j < 8*rows; ++j) {
                const int slot = 7 - ((const int32_t *) src->data)[j];
                ((int32_t *) dst->data)[j] = j % 2 ? -slot - 1 : slot;
            }
        }, 1, nullptr);
    mapped->op_params[GGML_MOE_SLOT_MARKER_PARAM] = GGML_MOE_SLOT_MARKER;
    mapped->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_MOE_PIPELINE;
    auto * weights = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 4, 8);
    auto * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 1, rows);
    auto * ready = ggml_mul_mat_id(ctx, weights, input, mapped);
    auto * late = ggml_mul_mat_id(ctx, weights, input, mapped);
    ready->op_params[GGML_MOE_PHASE_PARAM] = GGML_MOE_PHASE_RESIDENT;
    late->op_params[GGML_MOE_PHASE_PARAM] = GGML_MOE_PHASE_MISSING;
    auto * sum = ggml_add(ctx, ready, late);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, sum);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    std::vector<float> w(256*4*8), x(256*rows);
    for (size_t i = 0; i < x.size(); ++i) x[i] = float(1 + i/256);
    for (size_t i = 0; i < w.size(); ++i) w[i] = float(1 + i/(256*4));
    ggml_backend_tensor_set(weights, w.data(), 0, ggml_nbytes(weights));
    ggml_backend_tensor_set(input, x.data(), 0, ggml_nbytes(input));
    int32_t unused[8*rows] = {};
    ggml_backend_tensor_set(mapped, unused, 0, sizeof(unused));
    int32_t published[256];
    const int32_t * table = published;
    for (int step = 0; step < 16; ++step) {
        int32_t selected[8*rows];
        for (int j = 0; j < 8*rows; ++j) selected[j] = (j + step + 2*(j/8)) % 8;
        // Reuse the same graph with a changing snapshot of the resident slots.
        // On each step the odd columns must be filled only by the missing phase.
        if (step >= 8) {
            for (auto & slot : published) slot = -1;
            for (int j = 0; j < 8*rows; j += 2) published[selected[j]] = 7 - selected[j];
            mapped->op_params[8] = GGML_QWEN4_HITS;
            std::memcpy(mapped->op_params + 9, &table, sizeof(table));
        }
        ggml_backend_tensor_set(ids, selected, 0, sizeof(selected));
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("Qwen4 slot computation failed");
        }
        float result[32*rows];
        ggml_backend_tensor_get(sum, result, 0, sizeof(result));
        ggml_backend_tensor_get(mapped, unused, 0, sizeof(unused));
        for (int i = 0; i < 32*rows; ++i) {
            if (unused[i/4] != 0 || result[i] != 256*(1 + i/32)*(8 - selected[i/4])) {
                throw std::runtime_error("Qwen4 slot list was stale or aliased graph storage");
            }
        }
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

static void test_expert_projection(ggml_backend_t backend, ggml_type type, int k, int m) {
    ggml_context_ptr ctx(ggml_init({1024*1024, nullptr, true}));
    auto * ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 8, 1);
    auto * mapped = ggml_map_custom1(ctx.get(), ids,
        [](ggml_tensor * dst, const ggml_tensor * src, int, int, void *) {
            for (int j = 0; j < 8; ++j) {
                int slot = ((const int32_t *) src->data)[j];
                ((int32_t *) dst->data)[j] = j % 2 ? -slot - 1 : slot;
            }
        }, 1, nullptr);
    mapped->op_params[GGML_MOE_SLOT_MARKER_PARAM] = GGML_MOE_SLOT_MARKER;
    mapped->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_MOE_PIPELINE;
    auto * weights = ggml_new_tensor_3d(ctx.get(), type, k, m, 8);
    auto * input = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, k, k == 512 || k == 4096 ? 8 : 1, 1);
    auto * ready = ggml_mul_mat_id(ctx.get(), weights, input, mapped);
    auto * late = ggml_mul_mat_id(ctx.get(), weights, input, mapped);
    ready->op_params[GGML_MOE_PHASE_PARAM] = GGML_MOE_PHASE_RESIDENT;
    late->op_params[GGML_MOE_PHASE_PARAM] = GGML_MOE_PHASE_MISSING;
    auto * sum = ggml_add(ctx.get(), ready, late);
    auto * plain = ggml_mul_mat_id(ctx.get(), weights, input, ids);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, sum);
    ggml_build_forward_expand(graph, plain);
    ggml_tensor * mix = nullptr;
    ggml_tensor * ref = nullptr;
    auto * probs = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 8);
    if (m == 2048) {
        ggml_tensor * split[] = {ready, probs, late};
        ggml_tensor * joined[] = {plain, probs};
        mix = ggml_custom_4d(ctx.get(), GGML_TYPE_F32, m, 1, 1, 1, split, 3, nullptr, 1, nullptr);
        ref = ggml_custom_4d(ctx.get(), GGML_TYPE_F32, m, 1, 1, 1, joined, 2, nullptr, 1, nullptr);
        for (auto * t : {mix, ref}) {
            t->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_QWEN4_MOE8;
            ggml_build_forward_expand(graph, t);
        }
    }
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx.get(), backend);
    std::vector<uint8_t> bytes(ggml_nbytes(weights));
    uint32_t seed = 42;
    for (auto & b : bytes) b = (seed = seed*1664525u + 1013904223u) >> 24;
    // Keep block scales finite for both quantizations.
    for (size_t i = 0; i < bytes.size(); i += ggml_type_size(type)) {
        if (type == GGML_TYPE_MXFP4) bytes[i] = 120 + bytes[i]%8;
        else bytes[i+1] = 0x20;
    }
    std::vector<float> x(ggml_nelements(input)), got(m*8), expected(m*8);
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(i*0.21f);
    int32_t selected[] = {7, 5, 3, 1, 6, 4, 2, 0};
    float scores[] = {0.01f, 0.15f, 0.07f, 0.19f, 0.09f, 0.10f, 0.21f, 0.18f};
    ggml_backend_tensor_set(probs, scores, 0, sizeof(scores));
    ggml_backend_tensor_set(ids, selected, 0, sizeof(selected));
    ggml_backend_tensor_set(weights, bytes.data(), 0, bytes.size());
    ggml_backend_tensor_set(input, x.data(), 0, ggml_nbytes(input));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("quantized expert computation failed");
    ggml_backend_tensor_get(sum, got.data(), 0, ggml_nbytes(sum));
    ggml_backend_tensor_get(plain, expected.data(), 0, ggml_nbytes(plain));
    if (got != expected) throw std::runtime_error("quantized phase projections changed the Metal reduction");
    if (mix) {
        got.resize(m);
        expected.resize(m);
        ggml_backend_tensor_get(mix, got.data(), 0, ggml_nbytes(mix));
        ggml_backend_tensor_get(ref, expected.data(), 0, ggml_nbytes(ref));
        if (got != expected) throw std::runtime_error("the split expert sum changed the router order");
    }
    ggml_backend_buffer_free(buffer);
}

// Append a single-row router so the preceding nodes use the decode encoder.
// An expert read from the pages of its file must give the same bits as a copy of it in a slot.
static void test_lent_experts(ggml_backend_t backend, ggml_type type) {
    const int slots = 14, experts = 40, used = 10, n = 768, m = 4096;
    const size_t page = getpagesize();
    const size_t up_bytes = ggml_row_size(type, n)*m, bytes = up_bytes + ggml_row_size(type, m)*n;
    const size_t stride = (bytes + page - 1)/page*page;
    std::vector<uint8_t> file(experts*stride);
    uint32_t seed = 7;
    for (auto & b : file) b = (seed = seed*1664525u + 1013904223u) >> 24;
    for (int e = 0; e < experts; ++e)
        for (size_t i = 0; i < bytes; i += ggml_type_size(type)) file[e*stride + i + 1] = 0x20;
    // In NemoChonk's IQ3_S file, 209 experts of 14,336 start with 64 to 288 zero bytes.
    for (int e = 1; e < experts; e += 2) std::fill_n(file.begin() + e*stride, 288, 0);
    char path[] = "/tmp/moemetal-lent-XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0 || unlink(path) || write(fd, file.data(), file.size()) != (ssize_t) file.size())
        throw std::runtime_error("cannot write the expert file");
    auto * pages = (uint8_t *) mmap(nullptr, file.size(), PROT_READ, MAP_SHARED, fd, 0);
    if (pages == MAP_FAILED) throw std::runtime_error("cannot map the expert file");

    ggml_context_ptr base(ggml_init({2*ggml_tensor_overhead(), nullptr, true}));
    auto * copied = ggml_new_tensor_1d(base.get(), GGML_TYPE_I8, slots*stride);
    auto * empty = ggml_new_tensor_1d(base.get(), GGML_TYPE_I8, slots*stride);
    ggml_backend_buffer_ptr bank(ggml_backend_alloc_ctx_tensors(base.get(), backend));
    ggml_backend_buffer_clear(bank.get(), 0);
    void * lender = les_lend_create(empty->data, stride, slots);
    if (!lender) {
        if (__builtin_available(macOS 15.0, *)) throw std::runtime_error("experts cannot be lent, or built with an SDK before macOS 15");
        return;
    }
    if (les_lend_create(empty->data, stride, slots)) throw std::runtime_error("a bank took two lenders");
    size_t inside = 0;
    const auto * second = (const uint8_t *) empty->data + up_bytes;
    if (!les_lend_lookup(second, slots, &inside) || inside != up_bytes || les_lend_lookup(second, 512, &inside) ||
        les_lend_lookup((const uint8_t *) empty->data + stride, slots, &inside)) throw std::runtime_error("lent tensor not recognized");

    ggml_context_ptr ctx(ggml_init({1024*1024, nullptr, true}));
    auto * ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, used, 1);
    auto * x = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n, 1, 1);
    auto * y = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, m, used, 1);
    ggml_tensor weights[4], * out[4][3];
    auto * graph = ggml_new_graph(ctx.get());
    for (int i = 0; i < 4; ++i) {
        const bool down = i % 2;
        ggml_tensor * bank_tensor = i < 2 ? copied : empty;
        auto & w = weights[i];
        w = *ggml_new_tensor_3d(ctx.get(), type, down ? m : n, down ? n : m, slots);
        w.buffer = bank_tensor->buffer;
        w.data = (uint8_t *) bank_tensor->data + (down ? up_bytes : 0);
        w.nb[2] = stride;
        w.nb[3] = stride*slots;
        for (int phase : {GGML_MOE_PHASE_ALL, GGML_MOE_PHASE_RESIDENT, GGML_MOE_PHASE_MISSING}) {
            auto * r = out[i][phase] = ggml_mul_mat_id(ctx.get(), &w, down ? y : x, ids);
            r->op_params[GGML_MOE_PHASE_PARAM] = phase;
            ggml_build_forward_expand(graph, r);
        }
    }
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    std::vector<float> values(m*used);
    for (size_t i = 0; i < values.size(); ++i) values[i] = std::sin(i*0.21f);
    ggml_backend_tensor_set(x, values.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(y, values.data(), 0, ggml_nbytes(y));

    std::vector<int> held(slots);
    for (int round = 0; round < 12; ++round) {
        // Every slot at first, then three at a time, as when experts are evicted.
        std::vector<int> changed;
        std::vector<void *> lent;
        for (int k = 0; k < (round ? 3 : slots); ++k) {
            const int slot = round ? (5*round + k) % slots : k;
            held[slot] = (seed = seed*1664525u + 1013904223u) % experts;
            changed.push_back(slot);
            lent.push_back(pages + held[slot]*stride);
        }
        std::vector<void *> replaced(changed.size());
        les_lend_set(lender, changed.data(), lent.data(), (int) changed.size(), replaced.data());
        for (const int slot : changed) {
            if (!les_lend_holds(lender, slot, pages + held[slot]*stride) ||
                les_lend_holds(lender, slot, pages + (held[slot] + 1)*stride)) throw std::runtime_error("lent slot mixed up");
            ggml_backend_tensor_set(copied, file.data() + held[slot]*stride, slot*stride, stride);
        }
        for (bool pending : {false, true}) {
            int32_t selected[used];
            for (int k = 0; k < used; ++k) {
                selected[k] = (round + 3*k) % slots;
                if (pending && k % 3 == 0) selected[k] = -selected[k] - 1;
            }
            ggml_backend_tensor_set(ids, selected, 0, sizeof(selected));
            if (pending) for (auto & o : out) o[GGML_MOE_PHASE_ALL]->op_params[GGML_MOE_PHASE_PARAM] = GGML_MOE_PHASE_RESIDENT;
            else         for (auto & o : out) o[GGML_MOE_PHASE_ALL]->op_params[GGML_MOE_PHASE_PARAM] = GGML_MOE_PHASE_ALL;
            if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
                throw std::runtime_error("lent expert computation failed");
            for (int i = 0; i < 2; ++i) for (int phase = 0; phase < 3; ++phase) {
                std::vector<float> want(ggml_nelements(out[i][phase])), got(want.size());
                ggml_backend_tensor_get(out[i][phase], want.data(), 0, ggml_nbytes(out[i][phase]));
                ggml_backend_tensor_get(out[i + 2][phase], got.data(), 0, ggml_nbytes(out[i][phase]));
                if (memcmp(want.data(), got.data(), want.size()*sizeof(float)))
                    throw std::runtime_error("an expert lent from its file changed the result");
                const bool none = std::all_of(want.begin(), want.end(), [](float v) { return v == 0; });
                if (none != (phase == GGML_MOE_PHASE_MISSING && !pending)) throw std::runtime_error("lent expert test compares nothing");
            }
        }
        les_lend_retire(lender, replaced.data(), (int) replaced.size());
    }
    if (les_lend_missing(lender)) throw std::runtime_error("a lent expert was reported missing");
    // The GPU reads zeros where an expert is not in memory, and must notice it even for one that starts with zeros.
    const int slot = (int) (std::find_if(held.begin(), held.begin() + used, [](int e) { return e % 2; }) - held.begin());
    if (slot == used) throw std::runtime_error("no expert that starts with zeros was lent");
    const std::vector<uint8_t> absent(page);
    if (pwrite(fd, absent.data(), page, held[slot]*stride) != (ssize_t) page) throw std::runtime_error("cannot change the expert file");
    int32_t selected[used];
    for (int k = 0; k < used; ++k) selected[k] = k;
    ggml_backend_tensor_set(ids, selected, 0, sizeof(selected));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) throw std::runtime_error("lent expert computation failed");
    if (!les_lend_missing(lender)) throw std::runtime_error("the GPU did not notice a missing expert");
    les_lend_clear(lender);
    if (les_lend_missing(lender)) throw std::runtime_error("a cleared lender still reports a missing expert");
    if (les_lend_holds(lender, 0, pages + held[0]*stride)) throw std::runtime_error("a cleared slot still holds an expert");
    les_lend_destroy(lender);
    munmap(pages, file.size());
    close(fd);
}

// As while writing: two layers in one graph, whose missing experts are lent by another thread while the GPU works. The first token finds
// no ticket yet. MTL_SHADER_VALIDATION=1 also rejects experts lent after their work was committed, which gives the right bits without it.
struct late_loans {
    static constexpr int slots = 14, spare = 8, experts = 40, used = 10, layers = 2;
    struct layer {
        late_loans * all;
        void * lender, * base, * ticket;
        int32_t held[slots];
        int32_t published[256]; // Slots that the GPU may use without asking.
        std::vector<void *> replaced;

        void retire() {
            les_lend_retire(lender, replaced.data(), (int) replaced.size());
            replaced.clear();
        }
    } layer[layers];
    const uint8_t * pages;
    size_t stride;
    // Metal's validation reads the residency sets of a queue at each commit without a lock, and crashes if another thread changes one.
    // The driver allows it, and MLX does it too. Under validation, experts are taken back between two steps.
    bool validated;
    std::vector<std::thread> threads;

    static void map(ggml_tensor * dst, const ggml_tensor * src, int, int, void * data) {
        auto & l = *static_cast<struct layer *>(data);
        auto & loans = *l.all;
        if (!l.ticket) for (auto & other : loans.layer) les_io_register(other.ticket = les_io_create(), other.base);
        const auto * wanted = (const int32_t *) src->data;
        std::vector<int> changed;
        std::vector<void *> lent;
        for (int k = 0; k < used; ++k) {
            int slot = l.published[wanted[k]];
            const bool missing = slot < 0;
            if (missing) {
                slot = 0;
                while (std::find(wanted, wanted + used, l.held[slot]) != wanted + used) ++slot;
                l.held[slot] = wanted[k];
                changed.push_back(slot);
                lent.push_back((void *) (loans.pages + wanted[k]*loans.stride));
            }
            ((int32_t *) dst->data)[k] = missing ? -slot - 1 : slot;
        }
        std::fill_n(l.published, 256, -1);
        for (int slot = 0; slot < slots; ++slot) if (l.held[slot] >= 0) l.published[l.held[slot]] = slot;
        if (changed.empty()) return;
        const uint64_t epoch = les_io_begin(l.ticket);
        loans.threads.emplace_back([&l, changed, lent, epoch] {
            usleep(200); // A read.
            l.replaced.resize(changed.size());
            les_lend_set(l.lender, changed.data(), lent.data(), (int) changed.size(), l.replaced.data());
            les_io_signal(l.ticket, epoch);
            if (!l.all->validated) l.retire();
        });
    }
};

static void test_late_loans(ggml_backend_t backend) {
    const int n = 768, m = 4096, slots = late_loans::slots, experts = late_loans::experts, used = late_loans::used;
    const size_t page = getpagesize(), bytes = ggml_row_size(GGML_TYPE_IQ3_S, n)*m, stride = (bytes + page - 1)/page*page;
    std::vector<uint8_t> file(experts*stride);
    uint32_t seed = 11;
    for (auto & b : file) b = (seed = seed*1664525u + 1013904223u) >> 24;
    for (int e = 0; e < experts; ++e)
        for (size_t i = 0; i < bytes; i += ggml_type_size(GGML_TYPE_IQ3_S)) file[e*stride + i + 1] = 0x20;
    char path[] = "/tmp/moemetal-late-XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0 || unlink(path) || write(fd, file.data(), file.size()) != (ssize_t) file.size())
        throw std::runtime_error("cannot write the expert file");
    auto * pages = (uint8_t *) mmap(nullptr, file.size(), PROT_READ, MAP_SHARED, fd, 0);
    if (pages == MAP_FAILED) throw std::runtime_error("cannot map the expert file");

    ggml_context_ptr base(ggml_init({4*ggml_tensor_overhead(), nullptr, true}));
    auto * copied = ggml_new_tensor_1d(base.get(), GGML_TYPE_I8, experts*stride);
    ggml_tensor * empty[late_loans::layers];
    for (auto & t : empty) t = ggml_new_tensor_1d(base.get(), GGML_TYPE_I8, stride);
    ggml_backend_buffer_ptr bank(ggml_backend_alloc_ctx_tensors(base.get(), backend));
    ggml_backend_tensor_set(copied, file.data(), 0, file.size());
    late_loans loans = {};
    loans.pages = pages;
    loans.stride = stride;
    loans.validated = getenv("MTL_SHADER_VALIDATION") && atoi(getenv("MTL_SHADER_VALIDATION"));

    ggml_context_ptr ctx(ggml_init({1024*1024, nullptr, true}));
    auto weights = [&](ggml_tensor * data, int count) {
        auto * w = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_IQ3_S, n, m, count);
        w->buffer = data->buffer;
        w->data = data->data;
        w->nb[2] = stride;
        w->nb[3] = stride*count;
        return w;
    };
    auto * reference = ggml_new_graph(ctx.get()), * graph = ggml_new_graph(ctx.get());
    auto * input = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n, 1, 1);
    ggml_tensor * scores[late_loans::layers], * want[late_loans::layers], * got[late_loans::layers];
    auto * x_want = input, * x_got = input;
    // The next layer reads the output of one expert, so that it cannot start before.
    auto next = [&](ggml_tensor * out) {
        return ggml_reshape_3d(ctx.get(), ggml_soft_max(ctx.get(), ggml_scale(ctx.get(), ggml_view_1d(ctx.get(), out, n, 0), 1e-3f)), n, 1, 1);
    };
    for (int il = 0; il < late_loans::layers; ++il) {
        auto & l = loans.layer[il];
        l = {&loans, les_lend_create(empty[il]->data, stride, slots + late_loans::spare), empty[il]->data, nullptr, {}, {}, {}};
        std::fill_n(l.held, slots, -1);
        std::fill_n(l.published, 256, -1);
        if (!l.lender) { // Before macOS 15, see test_lent_experts.
            munmap(pages, file.size());
            close(fd);
            return;
        }
        scores[il] = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, experts);
        want[il] = ggml_mul_mat_id(ctx.get(), weights(copied, experts), x_want, ggml_argsort_top_k(ctx.get(), scores[il], used));
        ggml_build_forward_expand(reference, want[il]);
        x_want = next(want[il]);

        auto * mapped = ggml_map_custom1(ctx.get(), ggml_argsort_top_k(ctx.get(), scores[il], used), late_loans::map, 1, &l);
        mapped->op_params[GGML_MOE_SLOT_MARKER_PARAM] = GGML_MOE_SLOT_MARKER;
        mapped->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_MOE_PIPELINE;
        const int32_t * table = l.published;
        mapped->op_params[8] = GGML_QWEN4_HITS;
        memcpy(mapped->op_params + 9, &table, sizeof(table));
        mapped->op_params[11] = 256;
        auto * window = weights(empty[il], slots + late_loans::spare);
        auto * resident = ggml_mul_mat_id(ctx.get(), window, x_got, mapped), * missing = ggml_mul_mat_id(ctx.get(), window, x_got, mapped);
        resident->op_params[GGML_MOE_PHASE_PARAM] = GGML_MOE_PHASE_RESIDENT;
        missing->op_params[GGML_MOE_PHASE_PARAM] = GGML_MOE_PHASE_MISSING;
        ggml_build_forward_expand(graph, resident);
        got[il] = ggml_add(ctx.get(), resident, missing);
        ggml_build_forward_expand(graph, got[il]);
        x_got = next(got[il]);
    }
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    std::vector<float> values(n), order(experts), a(m*used), b(m*used);
    for (int i = 0; i < n; ++i) values[i] = std::sin(i*0.21f);
    ggml_backend_tensor_set(input, values.data(), 0, ggml_nbytes(input));
    std::mt19937 rng(5);
    // Another thread keeps lending and taking back slots that no work uses, as reads for the next layers do.
    std::atomic<bool> done{false};
    long swaps = 0;
    std::thread churn([&] {
        for (int i = 0; !done && !loans.validated; ++i, ++swaps) {
            auto & l = loans.layer[i % late_loans::layers];
            const int slot = slots + i/late_loans::layers % late_loans::spare;
            void * expert = (void *) (pages + (i*7 % experts)*stride), * replaced = nullptr;
            les_lend_set(l.lender, &slot, &expert, 1, &replaced);
            les_lend_retire(l.lender, &replaced, 1);
        }
    });
    struct join { std::atomic<bool> & done; std::thread & t; ~join() { done = true; if (t.joinable()) t.join(); } } joined{done, churn};
    const int steps = getenv("LATE_STEPS") ? atoi(getenv("LATE_STEPS")) : 200;
    for (int step = 0; step < steps; ++step) {
        for (auto * t : scores) {
            for (int i = 0; i < experts; ++i) order[i] = i;
            std::shuffle(order.begin(), order.end(), rng);
            ggml_backend_tensor_set(t, order.data(), 0, ggml_nbytes(t));
        }
        if (ggml_backend_graph_compute(backend, reference) != GGML_STATUS_SUCCESS ||
            ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) throw std::runtime_error("late loan computation failed");
        for (auto & t : loans.threads) t.join();
        loans.threads.clear();
        for (auto & l : loans.layer) l.retire();
        for (int il = 0; il < late_loans::layers; ++il) {
            const std::string where = " (step " + std::to_string(step) + ", layer " + std::to_string(il) + ")";
            if (les_lend_missing(loans.layer[il].lender)) throw std::runtime_error("an expert was not lent when the GPU needed it" + where);
            ggml_backend_tensor_get(want[il], a.data(), 0, ggml_nbytes(want[il]));
            ggml_backend_tensor_get(got[il], b.data(), 0, ggml_nbytes(got[il]));
            if (a != b) throw std::runtime_error("late loans changed the result" + where);
        }
    }
    done = true;
    churn.join();
    if (getenv("LATE_STEPS")) printf("%d steps, %ld slots lent and taken back meanwhile\n", steps, swaps);
    for (auto & l : loans.layer) {
        les_lend_destroy(l.lender);
        les_io_destroy(l.ticket);
    }
    munmap(pages, file.size());
    close(fd);
}

static void add_decode_marker(ggml_context * ctx, ggml_cgraph * graph, ggml_tensor * ids) {
    auto * marker = ggml_map_custom1(ctx, ids,
        [](ggml_tensor * dst, const ggml_tensor * src, int, int, void *) {
            std::memcpy(dst->data, src->data, 8*sizeof(int32_t));
        }, 1, nullptr);
    marker->op_params[GGML_MOE_SLOT_MARKER_PARAM] = GGML_MOE_SLOT_MARKER;
    marker->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_MOE_PIPELINE;
    ggml_build_forward_expand(graph, marker);
}

static void test_qwen4_projection(ggml_backend_t backend, ggml_type type, int k, int m) {
    ggml_context_ptr ctx(ggml_init({1024*1024, nullptr, true}));
    auto * ids = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 8);
    auto * weights = ggml_new_tensor_2d(ctx.get(), type, k, m);
    auto * x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, k);
    auto * y = ggml_mul_mat(ctx.get(), weights, x);
    ggml_tensor * streams = nullptr;
    if (k == 256 && m == 8192) {
        streams = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, m);
        ggml_tensor * src[] = {streams, y, x};
        y = ggml_custom_4d(ctx.get(), GGML_TYPE_F32, 2048, 1, 1, 1, src, 3, nullptr, 1, nullptr);
        y->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_QWEN4_MIX4;
    }
    auto * ref = ggml_new_graph(ctx.get());
    auto * fast = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(ref, y);
    ggml_build_forward_expand(fast, y);
    add_decode_marker(ctx.get(), fast, ids);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx.get(), backend);
    std::vector<uint8_t> bytes(ggml_nbytes(weights));
    uint32_t seed = 42;
    for (auto & b : bytes) b = (seed = seed*1664525u + 1013904223u) >> 24;
    for (size_t i = 0; i < bytes.size(); i += ggml_type_size(type)) {
        bytes[i+1] = 0x20;
        if (type == GGML_TYPE_Q5_K) bytes[i+3] = 0x20;
    }
    if (streams) {
        std::vector<float> data(m);
        for (int i = 0; i < m; ++i) data[i] = std::cos(i*0.17f);
        ggml_backend_tensor_set(streams, data.data(), 0, ggml_nbytes(streams));
    }
    std::vector<float> input(k), expected(ggml_nelements(y)), got(expected.size());
    for (int i = 0; i < k; ++i) input[i] = std::sin(i*0.33f);
    int32_t zero[8] = {};
    ggml_backend_tensor_set(ids, zero, 0, sizeof(zero));
    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(weights, bytes.data(), 0, bytes.size());
    if (ggml_backend_graph_compute(backend, ref) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("reference projection failed");
    ggml_backend_tensor_get(y, expected.data(), 0, ggml_nbytes(y));
    ggml_backend_tensor_memset(y, 0xff, 0, ggml_nbytes(y));
    if (ggml_backend_graph_compute(backend, fast) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("decode projection failed");
    ggml_backend_tensor_get(y, got.data(), 0, ggml_nbytes(y));
    if (got != expected) throw std::runtime_error("decode projection changed the Metal reduction");
    ggml_backend_buffer_free(buffer);
}

static void test_qwen4_attention(ggml_backend_t backend, int width) {
    ggml_context_ptr ctx(ggml_init({1024*1024, nullptr, true}));
    auto * ids = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 8);
    auto * key = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_Q8_0, 256, 2, width);
    auto * value = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_Q8_0, 256, 2, width);
    auto * query = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 256, 1, 16);
    auto * mask = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F16, width);
    auto * result = ggml_flash_attn_ext(ctx.get(), query, ggml_permute(ctx.get(), key, 0, 2, 1, 3),
            ggml_permute(ctx.get(), value, 0, 2, 1, 3), mask, 1.0f/16, 0, 0);
    auto * ref = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(ref, result);
    auto * fast = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(fast, result);
    add_decode_marker(ctx.get(), fast, ids);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx.get(), backend);
    std::vector<float> x(ggml_nelements(key));
    std::vector<uint8_t> bytes(ggml_nbytes(key));
    uint32_t seed = 42;
    for (auto * tensor : {key, value, query}) {
        for (auto & f : x) f = (int32_t)(seed = seed*1664525u + 1013904223u)/2147483648.f;
        if (tensor == query) ggml_backend_tensor_set(tensor, x.data(), 0, ggml_nbytes(tensor));
        else {
            ggml_quantize_chunk(GGML_TYPE_Q8_0, x.data(), bytes.data(), 0, 2*width, 256, nullptr);
            ggml_backend_tensor_set(tensor, bytes.data(), 0, bytes.size());
        }
    }
    int32_t zero[8] = {};
    ggml_backend_tensor_set(ids, zero, 0, sizeof(zero));
    std::vector<ggml_fp16_t> bias(width);
    std::vector<float> expected(4096), got(4096);
    for (int step = 0; step < 3; ++step) {
        for (int i = 0; i < width; ++i) bias[i] = ggml_fp32_to_fp16(step && (i/(step == 1 ? 4 : 1))%3 ? -INFINITY : 0);
        ggml_backend_tensor_set(mask, bias.data(), 0, ggml_nbytes(mask));
        if (ggml_backend_graph_compute(backend, ref) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("reference attention failed");
        ggml_backend_tensor_get(result, expected.data(), 0, ggml_nbytes(result));
        ggml_backend_tensor_memset(result, 0xff, 0, ggml_nbytes(result));
        if (ggml_backend_graph_compute(backend, fast) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("sparse attention failed");
        ggml_backend_tensor_get(result, got.data(), 0, ggml_nbytes(result));
        if (got != expected) throw std::runtime_error("sparse Q8_0 attention changed the Metal reduction");
    }
    ggml_backend_buffer_free(buffer);
}

// Compare the prefill shortcuts with the ordinary Metal graph, including a
// partial four-token convolution tile and routes above the 8-bit boundary.
static void test_nemo_prefill(ggml_backend_t backend) {
    constexpr int nt = 65;
    ggml_context_ptr storage(ggml_init({4*1024*1024, nullptr, true}));
    auto * ctx = storage.get();
    auto * graph = ggml_new_graph(ctx);
    std::vector<ggml_tensor *> inputs;
    auto input = [&](int width, int rows, int planes = 1, ggml_type type = GGML_TYPE_F32) {
        auto * t = ggml_new_tensor_3d(ctx, type, width, rows, planes);
        inputs.push_back(t);
        return t;
    };
    struct pair { ggml_tensor * a; ggml_tensor * b; const char * name; };
    std::vector<pair> cases;
    auto compare = [&](ggml_tensor * a, ggml_tensor * b, const char * name) {
        ggml_build_forward_expand(graph, a);
        ggml_build_forward_expand(graph, b);
        cases.push_back({a, b, name});
    };

    auto * routes = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 10, nt);
    auto * table = input(64, 64, 512, GGML_TYPE_MXFP4);
    auto * x = input(64, 1, nt);
    auto * tiled = ggml_mul_mat_id(ctx, table, x, routes);
    tiled->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_QWEN4_TILES;
    compare(ggml_mul_mat_id(ctx, table, x, routes), tiled, "Nemo tiled experts");

    auto * scores = input(256, nt, 4);
    auto * weights = input(4, nt);
    auto * heads = ggml_cont(ctx, ggml_permute(ctx, scores, 2, 1, 0, 3));
    auto * ref = ggml_sum_rows(ctx, ggml_mul(ctx, ggml_relu(ctx, heads), weights));
    auto * visible = input(256, nt, 1, GGML_TYPE_F16);
    ggml_tensor * parts[] = {scores, weights, visible};
    auto * index = ggml_custom_4d(ctx, GGML_TYPE_F32, 256, nt, 1, 1, parts, 3, nullptr, 1, nullptr);
    index->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_NEMO_INDEX4;
    compare(ggml_add(ctx, ggml_cont(ctx, ggml_permute(ctx, ref, 2, 1, 0, 3)), ggml_cast(ctx, visible, GGML_TYPE_F32)),
            index, "Nemo indexer");

    auto * streams = input(3, 3072);
    auto * write = input(1, 3);
    auto * update = input(1, 3072);
    for (auto type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        auto * mix = input(3, 3, 1, type);
        ggml_tensor * hc[] = {streams, mix, write, update};
        auto * out = ggml_custom_4d(ctx, GGML_TYPE_F32, 3, 3072, 1, 1, hc, 4, nullptr, 1, nullptr);
        out->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_NEMO_WRITE;
        compare(ggml_add(ctx, ggml_mul_mat(ctx, mix, streams), ggml_mul_mat(ctx, write, update)), out, "Nemo stream write");
    }
    auto * read = input(3, 1);
    auto * sum = ggml_mul_mat(ctx, read, streams);
    sum->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_NEMO_HC;
    compare(ggml_mul_mat(ctx, read, streams), sum, "Nemo stream read");

    auto * q = input(3072, nt);
    auto * k = input(9216, nt);
    auto * v = input(4608, nt);
    auto * filters = input(4, 16896);
    auto * history = input(3, 16896);
    auto * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, 16896);
    auto * qkv = ggml_concat(ctx, ggml_concat(ctx, q, k, 0), v, 0);
    auto * seq = ggml_concat(ctx, history, ggml_transpose(ctx, qkv), 0);
    ggml_tensor * conv_inputs[] = {q, k, v, filters, history, state};
    auto * mixed = ggml_custom_4d(ctx, GGML_TYPE_F32, 16896, nt, 1, 1, conv_inputs, 6, nullptr, 1, nullptr);
    mixed->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_NEMO_CONV;
    compare(ggml_silu(ctx, ggml_ssm_conv(ctx, seq, filters)), mixed, "Nemo convolution");
    compare(ggml_cont(ctx, ggml_view_2d(ctx, seq, 3, 16896, seq->nb[1], nt*sizeof(float))), state, "Nemo history");

    constexpr int steps = 3*nt, size = 128*128*24;
    auto * query = input(128, 24, steps);
    auto * key = input(128, 24, steps);
    auto * value = input(128, 24, steps);
    auto * beta = input(1, 24, steps);
    auto * gate = input(1, 24, steps);
    auto * initial = input(size, 1);
    auto * plain = ggml_gated_delta_net(ctx, query, key, value, gate, beta, initial);
    auto * cache = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, size);
    auto * q_last = ggml_cont(ctx, ggml_view_3d(ctx, query, 128, 24, nt, query->nb[1], 3*query->nb[2], 2*query->nb[2]));
    auto * g_first = ggml_cont(ctx, ggml_view_2d(ctx, gate, 24, nt, 3*gate->nb[2], 0));
    auto * v_narrow = ggml_cont(ctx, ggml_view_4d(ctx, value, 64, 24, 3, nt, value->nb[1], value->nb[2], 3*value->nb[2], 0));
    ggml_tensor * gdp_inputs[] = {q_last, key, v_narrow, g_first, beta, initial, cache};
    auto * gdp = ggml_custom_4d(ctx, GGML_TYPE_F32, 64*24, nt, 1, 1, gdp_inputs, 7, nullptr, 1, nullptr);
    gdp->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_NEMO_GDP;
    compare(ggml_cont(ctx, ggml_view_3d(ctx, plain, 64, 24, nt, 128*sizeof(float), 3*plain->nb[1], 2*plain->nb[1])),
            gdp, "Nemo GDP values");
    compare(ggml_view_1d(ctx, plain, size, steps*plain->nb[1]), cache, "Nemo GDP state");

    auto * a = input(1536, 1536, 1, GGML_TYPE_Q8_0);
    auto * b = input(1536, 2049);
    auto * split = ggml_mul_mat(ctx, a, b);
    split->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_NEMO_PROJECT;
    compare(ggml_mul_mat(ctx, a, b), split, "Nemo dense projection");

    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx, backend));
    if (!buffer) throw std::runtime_error("Nemo prefill allocation failed");
    std::mt19937 rng(31);
    std::uniform_real_distribution<float> dist(-0.1f, 0.1f);
    for (auto * t : inputs) {
        std::vector<float> data(ggml_nelements(t));
        for (size_t i = 0; i < data.size(); ++i) {
            float f = dist(rng);
            if (t == gate) f = (i/24)%3 == 0 ? -std::abs(f) : 0;
            if (t == beta) f = std::abs(f);
            if ((t == value && i%128 >= 64) || (t == initial && (i/128)%128 >= 64)) f = 0;
            data[i] = f;
        }
        if (t->type == GGML_TYPE_F32) {
            ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
        } else {
            std::vector<uint8_t> bytes(ggml_nbytes(t));
            ggml_quantize_chunk(t->type, data.data(), bytes.data(), 0, ggml_nrows(t), t->ne[0], nullptr);
            ggml_backend_tensor_set(t, bytes.data(), 0, bytes.size());
        }
    }
    int32_t ids[10*nt];
    for (int i = 0; i < 10*nt; ++i) ids[i] = i%10 == 0 ? 511 : (i*37)%511;
    ggml_backend_tensor_set(routes, ids, 0, sizeof(ids));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) throw std::runtime_error("Nemo prefill failed");
    for (const auto & test : cases) {
        std::vector<float> want(ggml_nelements(test.a)), got(ggml_nelements(test.b));
        ggml_backend_tensor_get(test.a, want.data(), 0, ggml_nbytes(test.a));
        ggml_backend_tensor_get(test.b, got.data(), 0, ggml_nbytes(test.b));
        if (want.size() != got.size()) throw std::runtime_error(test.name);
        for (size_t i = 0; i < want.size(); ++i) {
            if (!(std::abs(want[i]-got[i]) <= 1e-5f)) throw std::runtime_error(test.name);
        }
    }
}

// Where the CPU takes a part of the products of a prompt, every bit must stay the one of the GPU, which computes shorter batches
// alone. Dense products of the same input are shared as one. Experts overlap in memory here, to have 512 of them in a small buffer.
struct prompt_product { int k; std::vector<int> outputs; int width; };

static void test_shared_prompt(ggml_backend_t backend, ggml_type type, const std::vector<prompt_product> & products, int tokens) {
    ggml_context_ptr ctx(ggml_init({4*1024*1024, nullptr, true}));
    auto * graph = ggml_new_graph(ctx.get());
    struct part { ggml_tensor * x, * routes; std::vector<ggml_tensor *> y; int first; };
    struct whole { std::vector<ggml_tensor *> weights; std::vector<part> parts; };
    std::vector<whole> cases;
    int shared = 0;
    for (const auto & p : products) {
        const bool routed = p.width > 0;
        whole c;
        for (int n : p.outputs) {
            auto * w = ggml_new_tensor_3d(ctx.get(), type, p.k, n, routed ? 512 : 1);
            if (routed) w->nb[2] = 8*w->nb[1];
            c.weights.push_back(w);
            ++shared;
        }
        auto add = [&](int first, int count) {
            part b = {nullptr, ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 10, count), {}, first};
            b.x = routed ? ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, p.k, p.width, count) : ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, p.k, count);
            for (auto * w : c.weights) {
                auto * y = routed ? ggml_mul_mat_id(ctx.get(), w, b.x, b.routes) : ggml_mul_mat(ctx.get(), w, b.x);
                y->op_params[GGML_MOE_PIPELINE_PARAM] = GGML_QWEN4_TILES;
                ggml_build_forward_expand(graph, y);
                b.y.push_back(y);
            }
            c.parts.push_back(b);
        };
        add(0, tokens);
        for (int i = 0; i < tokens; i += 800) add(i, std::min(800, tokens - i));
        cases.push_back(c);
    }
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer) throw std::runtime_error("shared prompt allocation failed");
    std::vector<int32_t> ids(10*tokens); // One expert for all the tokens, some for many, most for a few.
    for (int i = 0; i < 10*tokens; ++i) ids[i] = i%10 == 0 ? 511 : i%10 < 4 ? (i*7)%23 : (i*37)%511;
    uint32_t seed = 42;
    for (const auto & c : cases) {
        for (auto * w : c.weights) {
            std::vector<uint8_t> bytes(ggml_nbytes(w));
            for (auto & b : bytes) b = (seed = seed*1664525u + 1013904223u) >> 24;
            for (size_t i = 0; i < bytes.size(); i += ggml_type_size(type)) {
                if (type == GGML_TYPE_MXFP4) {
                    bytes[i] = 120 + bytes[i]%8;
                } else { // Down to the scales that lose bits once divided by 16.
                    bytes[i+1] %= 0x20;
                    if (type == GGML_TYPE_Q4_K) bytes[i+3] %= 0x20;
                }
            }
            ggml_backend_tensor_set(w, bytes.data(), 0, bytes.size());
        }
        for (const auto & p : c.parts) {
            std::vector<float> x(ggml_nelements(p.x));
            const size_t begin = x.size()/p.routes->ne[1]*p.first;
            for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin((begin + i)%100003*0.33f);
            ggml_backend_tensor_set(p.x, x.data(), 0, ggml_nbytes(p.x));
            ggml_backend_tensor_set(p.routes, ids.data() + 10*p.first, 0, ggml_nbytes(p.routes));
            for (auto * y : p.y) ggml_backend_tensor_memset(y, 0xff, 0, ggml_nbytes(y));
        }
    }
    const int before = les_shared_products();
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) throw std::runtime_error("shared prompt failed");
    const int done = les_shared_products() - before;
    static const bool on = done > 0; // Off on this chip, or by LLAMA_MOE_PROMPT_SHARE: then for every product.
    if (done != (on ? shared : 0)) throw std::runtime_error(std::string("not all the products of a prompt were shared: ") + ggml_type_name(type));
    if (!on) return;
    for (const auto & c : cases) for (size_t j = 0; j < c.weights.size(); ++j) {
        const auto & all = c.parts[0].y[j];
        std::vector<float> got(ggml_nelements(all)), want(got.size());
        ggml_backend_tensor_get(all, got.data(), 0, ggml_nbytes(all));
        for (size_t i = 1; i < c.parts.size(); ++i) {
            auto * y = c.parts[i].y[j];
            ggml_backend_tensor_get(y, want.data() + got.size()/tokens*c.parts[i].first, 0, ggml_nbytes(y));
        }
        if (!std::all_of(want.begin(), want.end(), [](float v) { return std::isfinite(v); }))
            throw std::runtime_error("shared prompt without a finite reference");
        if (std::memcmp(want.data(), got.data(), want.size()*sizeof(float)))
            throw std::runtime_error(std::string("the CPU changed a product of a prompt: ") + ggml_type_name(type));
    }
}

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    auto backend = ggml_backend_init_by_name("MTL0", nullptr);
    if (!backend) throw std::runtime_error("Metal is required");
    if (argc > 1 && std::string(argv[1]) == "lent") {
        for (auto type : {GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_S}) test_lent_experts(backend, type);
        test_late_loans(backend);
        ggml_backend_free(backend);
        return 0;
    }
    for (auto type : {GGML_TYPE_F32, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_MXFP4})
    for (int rows : {1, 3}) for (int mask = 0; mask < 4; ++mask) {
        const int experts = type == GGML_TYPE_MXFP4 ? 10 : 2;
        const int outputs = 4*experts*rows;
        auto * ctx = ggml_init({1024*1024, nullptr, true});
        auto * weights = ggml_new_tensor_3d(ctx, type, 256, 4, experts);
        auto * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 1, rows);
        auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, experts, rows);
        auto * plain_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, experts, rows);
        auto * plain = ggml_mul_mat_id(ctx, weights, input, plain_ids);
        auto * resident = ggml_mul_mat_id(ctx, weights, input, ids);
        auto * missing = ggml_mul_mat_id(ctx, weights, input, ids);
        resident->op_params[GGML_MOE_PHASE_PARAM] = GGML_MOE_PHASE_RESIDENT;
        missing->op_params[GGML_MOE_PHASE_PARAM] = GGML_MOE_PHASE_MISSING;
        auto * sum = ggml_add(ctx, resident, missing);
        auto * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, sum);
        ggml_build_forward_expand(graph, plain);
        auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        std::vector<float> w(256*4*experts), x(256*rows), result(outputs), ready(outputs), late(outputs), reference(outputs);
        for (size_t i = 0; i < w.size(); ++i) w[i] = std::sin(float(i) * 0.1f);
        for (size_t i = 0; i < x.size(); ++i) x[i] = std::cos(float(i) * 0.2f);
        std::vector<uint8_t> quantized(ggml_nbytes(weights));
        ggml_quantize_chunk(type, w.data(), quantized.data(), 0, 4*experts, 256, nullptr);
        std::vector<int32_t> slots(experts*rows);
        for (int r=0; r<rows; ++r) for (int e=0; e<experts; ++e)
            slots[experts*r+e] = mask & (1<<(e%2)) ? -e-1 : e;
        std::vector<int32_t> unsigned_slots(experts*rows);
        for (int i = 0; i < experts*rows; ++i) unsigned_slots[i] = i%experts;
        ggml_backend_tensor_set(plain_ids, unsigned_slots.data(), 0, ggml_nbytes(plain_ids));
        ggml_backend_tensor_set(weights, quantized.data(), 0, ggml_nbytes(weights));
        ggml_backend_tensor_set(input, x.data(), 0, ggml_nbytes(input));
        ggml_backend_tensor_set(ids, slots.data(), 0, ggml_nbytes(ids));
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("Metal phase computation failed");
        ggml_backend_tensor_get(sum, result.data(), 0, ggml_nbytes(sum));
        ggml_backend_tensor_get(resident, ready.data(), 0, ggml_nbytes(resident));
        ggml_backend_tensor_get(missing, late.data(), 0, ggml_nbytes(missing));
        ggml_backend_tensor_get(plain, reference.data(), 0, ggml_nbytes(plain));
        for (int i=0; i<outputs; ++i) {
            const float expected = reference[i];
            const bool pending = slots[i/4]<0;
            if (!(std::abs(result[i]-expected)<=1e-4f) ||
                !(std::abs(ready[i]-(pending?0:expected))<=1e-4f) ||
                !(std::abs(late[i]-(pending?expected:0))<=1e-4f))
                throw std::runtime_error("resident/missing phase selection changed the expert result");
        }
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
    for (int width : {256, 4096, 6144, 6656}) test_qwen4_attention(backend, width);
    for (auto type : {GGML_TYPE_IQ4_XS, GGML_TYPE_Q5_K}) {
        test_qwen4_projection(backend, type, 2048, 12288);
        test_qwen4_projection(backend, type, 4096, 2048);
    }
    for (auto type : {GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_XS}) {
        test_qwen4_projection(backend, type, 3072, 9216);
    }
    test_decode_router<256, 8>(backend);
    test_decode_router<512, 10>(backend);
    test_nemo_prefill(backend);
    // Every format that the engine shares, at sizes that leave a few rows after the blocks, then the shapes of NemoChonk.
    for (auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GGML_TYPE_MXFP4, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS}) {
        for (int tokens : {2048, 2049, 2081}) {
            test_shared_prompt(backend, type, {{3072, {1536}, 0}, {768, {128}, 1}, {768, {128}, 10}}, tokens);
        }
        test_shared_prompt(backend, type, {{3072, {1536, 3072, 4608, 9216}, 0}, {1536, {3072}, 0}}, 2049);
        test_shared_prompt(backend, type, {{12288, {3072}, 0}, {3072, {12288}, 0}}, 2049);
        test_shared_prompt(backend, type, {{768, {4096}, 1}}, 2049);
        test_shared_prompt(backend, type, {{4096, {768}, 10}}, 2049);
    }
    if (!les_shared_products()) fprintf(stderr, "Prompts are not shared with the CPU here: this part compared nothing. LLAMA_MOE_PROMPT_SHARE=2048 turns it on.\n");
    test_nemo_columns(backend);
    for (int k : {768, 1536, 3072, 4096}) test_qwen4_projection(backend, GGML_TYPE_Q8_0, k, 3072);
    test_qwen4_slot_storage(backend);
    test_qwen4_slots<1>(backend);
    test_qwen4_slots<2>(backend);
    test_qwen4_slots<3>(backend);
    test_qwen4_projection(backend, GGML_TYPE_Q8_0, 8192, 260);
    test_qwen4_projection(backend, GGML_TYPE_Q8_0, 256, 8192);
    for (auto type : {GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_S}) {
        test_expert_projection(backend, type, 2048, 512);
        test_expert_projection(backend, type, 512, 2048);
    }
    for (auto type : {GGML_TYPE_MXFP4, GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_XXS}) {
        test_expert_projection(backend, type, 768, 4096);
        test_expert_projection(backend, type, 4096, 768);
    }
    for (auto type : {GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_S}) test_lent_experts(backend, type);
    test_late_loans(backend);
    ggml_backend_free(backend);
}
