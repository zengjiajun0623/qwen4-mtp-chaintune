// mtp-dump: per-token training data for the Qwen4 MTP head.
// For each input sequence (one line of space-separated token ids, <= n_ctx tokens) writes one record:
//   int32 n
//   int32 tokens[n]
//   bf16  h[n][n_embd_out]        target h_nextn of position k (what MTP reads with token k+1)
//   int32 tgt_top_id[n][K]        target next-token top-K at position k (predicts token k+1), T=1 softmax
//   f16   tgt_top_p [n][K]
//   int32 mtp_top_id[n][K]        llama.cpp MTP output at position k (k >= 1; reads token k and h[k-1],
//   f16   mtp_top_p [n][K]          predicts token k+1); row 0 is zero
// usage: llama-mtp-dump -m model.gguf -i seqs.txt -o out.bin [-ngl 99] [-c 4096] [-k 20] [--n-cpu-moe N]
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static uint16_t to_bf16(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7fff + ((u >> 16) & 1); return (uint16_t) (u >> 16); }
static uint16_t to_f16(float f) {
    // IEEE half, round to nearest; probabilities only (0..1)
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000; int32_t e = ((x >> 23) & 0xff) - 127 + 15; uint32_t m = x & 0x7fffff;
    if (e <= 0) { if (e < -10) return (uint16_t) sign; m |= 0x800000; uint32_t t = 14 - e; uint32_t hm = m >> t; if ((m >> (t - 1)) & 1) hm++; return (uint16_t) (sign | hm); }
    if (e >= 31) return (uint16_t) (sign | 0x7c00);
    uint32_t hm = m >> 13; if (m & 0x1000) { hm++; if (hm == 0x400) { hm = 0; e++; } }
    return (uint16_t) (sign | (e << 10) | hm);
}

static void topk(const float * logits, int n_vocab, int K, int32_t * ids, uint16_t * ps) {
    float mx = -INFINITY; for (int i = 0; i < n_vocab; ++i) mx = std::max(mx, logits[i]);
    double z = 0; for (int i = 0; i < n_vocab; ++i) z += std::exp((double) logits[i] - mx);
    std::vector<int> idx(n_vocab); for (int i = 0; i < n_vocab; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) { return logits[a] > logits[b]; });
    for (int j = 0; j < K; ++j) { ids[j] = idx[j]; ps[j] = to_f16((float) (std::exp((double) logits[idx[j]] - mx) / z)); }
}

int main(int argc, char ** argv) {
    std::string model_path, in_path, out_path; int ngl = 99, n_ctx = 4096, K = 20, n_cpu_moe = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-m") model_path = argv[++i]; else if (a == "-i") in_path = argv[++i]; else if (a == "-o") out_path = argv[++i];
        else if (a == "-ngl") ngl = std::stoi(argv[++i]); else if (a == "-c") n_ctx = std::stoi(argv[++i]);
        else if (a == "-k") K = std::stoi(argv[++i]); else if (a == "--n-cpu-moe") n_cpu_moe = std::stoi(argv[++i]);
    }
    if (model_path.empty() || in_path.empty() || out_path.empty()) { fprintf(stderr, "usage: -m model -i seqs.txt -o out.bin\n"); return 1; }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl; mp.load_mtp = true;
    std::vector<llama_model_tensor_buft_override> ov; std::vector<std::string> pats;
    if (n_cpu_moe > 0) {
        for (int l = 0; l < n_cpu_moe; ++l) pats.push_back("blk\\." + std::to_string(l) + "\\.ffn_(up|down|gate|gate_up)_exps");
        for (auto & p : pats) ov.push_back({ p.c_str(), ggml_backend_cpu_buffer_type() });
        ov.push_back({ nullptr, nullptr }); mp.tensor_buft_overrides = ov.data();
    }
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int n_embd_out = llama_model_n_embd_out(model);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx; cp.n_batch = n_ctx; cp.n_ubatch = 512; cp.n_seq_max = 1; cp.no_perf = true;
    llama_context * tgt = llama_init_from_model(model, cp);
    if (!tgt) { fprintf(stderr, "tgt ctx failed\n"); return 1; }
    llama_set_embeddings_nextn(tgt, true, /*masked*/ false);

    llama_context_params dp = cp; dp.ctx_type = LLAMA_CONTEXT_TYPE_MTP; dp.ctx_other = tgt; dp.n_rs_seq = 0;
    llama_context * dft = llama_init_from_model(model, dp);
    if (!dft) { fprintf(stderr, "mtp ctx failed\n"); return 1; }
    llama_set_embeddings_nextn(dft, true, /*masked*/ false);

    llama_batch_ext * bt = llama_batch_ext_init(tgt);
    llama_batch_ext * bd = llama_batch_ext_init(dft);
    std::ifstream in(in_path); FILE * out = fopen(out_path.c_str(), "wb");
    std::string line; int n_seq = 0; long long n_tok_total = 0;
    fprintf(stderr, "n_vocab %d n_embd_out %d K %d\n", n_vocab, n_embd_out, K);
    while (std::getline(in, line)) {
        std::istringstream ss(line); std::vector<llama_token> toks; int t;
        while (ss >> t) toks.push_back(t);
        const int n = (int) toks.size();
        if (n < 4 || n > n_ctx) continue;
        llama_memory_clear(llama_get_memory(tgt), true);
        llama_memory_clear(llama_get_memory(dft), true);
        llama_batch_ext_clear(bt);
        for (int k = 0; k < n; ++k) {
            int32_t idx = llama_batch_ext_add_token(bt, 0, toks[k]); llama_pos pos = k;
            llama_batch_ext_set_pos(bt, idx, &pos); llama_batch_ext_set_output_logits(bt, idx, true);
        }
        if (llama_process(tgt, LLAMA_PROCESS_TYPE_DECODE, bt)) { fprintf(stderr, "tgt decode failed\n"); return 1; }
        std::vector<float> h((size_t) n * n_embd_out);
        memcpy(h.data(), llama_get_embeddings_nextn(tgt), h.size() * sizeof(float));
        std::vector<int32_t> tid((size_t) n * K); std::vector<uint16_t> tp((size_t) n * K);
        for (int k = 0; k < n; ++k) topk(llama_get_logits_ith(tgt, k), n_vocab, K, &tid[(size_t) k * K], &tp[(size_t) k * K]);

        // MTP: entry k (k = 1..n-1) reads token k and h[k-1], position k
        llama_batch_ext_clear(bd);
        for (int k = 1; k < n; ++k) {
            int32_t idx = llama_batch_ext_add_token(bd, 0, toks[k]); llama_pos pos = k;
            llama_batch_ext_set_pos(bd, idx, &pos);
            llama_batch_ext_set_embd_state(bd, idx, { h.data() + (size_t) (k - 1) * n_embd_out, 1, (size_t) n_embd_out });
            llama_batch_ext_set_output_logits(bd, idx, true);
        }
        if (llama_process(dft, LLAMA_PROCESS_TYPE_DECODE, bd)) { fprintf(stderr, "mtp decode failed\n"); return 1; }
        std::vector<int32_t> mid((size_t) n * K, 0); std::vector<uint16_t> mpp((size_t) n * K, 0);
        for (int k = 1; k < n; ++k) topk(llama_get_logits_ith(dft, k - 1), n_vocab, K, &mid[(size_t) k * K], &mpp[(size_t) k * K]);

        std::vector<uint16_t> hb(h.size()); for (size_t i = 0; i < h.size(); ++i) hb[i] = to_bf16(h[i]);
        fwrite(&n, 4, 1, out); fwrite(toks.data(), 4, n, out); fwrite(hb.data(), 2, hb.size(), out);
        fwrite(tid.data(), 4, tid.size(), out); fwrite(tp.data(), 2, tp.size(), out);
        fwrite(mid.data(), 4, mid.size(), out); fwrite(mpp.data(), 2, mpp.size(), out);
        ++n_seq; n_tok_total += n;
        if (n_seq % 10 == 0) { fflush(out); fprintf(stderr, "seq %d tokens %lld\n", n_seq, n_tok_total); }
    }
    fclose(out);
    fprintf(stderr, "done: %d sequences, %lld tokens\n", n_seq, n_tok_total);
    llama_batch_ext_free(bt); llama_batch_ext_free(bd); llama_free(dft); llama_free(tgt); llama_model_free(model);
    return 0;
}
