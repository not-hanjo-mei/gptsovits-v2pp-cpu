// v2pp: GPT-SoVITS v2ProPlus synthesis on the native engine.
// One binary, three subcommands:
//
//   v2pp say    one-shot synthesis to a wav file
//   v2pp serve  OpenAI-compatible speech API over HTTP
//   v2pp root   assemble an engine root directory from converted assets
//
// All three drive the Host below in-process: it loads weight-only
// packs (W4 GPT, hybrid W4/W8 vits) and runs them on the native
// engine's plans compiled from the packed graph files. Reference
// conditioning (incl. prompt-encoder outputs) comes from offline
// .rpk packs. A request may instead carry ref_wav + ref_text: the
// five tensors are then extracted at runtime (refextract.h) and
// cached by content hash for the life of the process. ref_lang
// picks the prompt language ("zh" default, "en" for English: the
// English G2P port and a zero ref_bert, as upstream). With
// ref_save the tensors are also written to host/refpacks/<hash>.rpk
// and registered in the sidecar rt_index.json, so later processes
// can use them as {"tag": "rt:<hash>"} like any offline pack.

// Socket platform layer for serve: Winsock2 on Windows, POSIX
// sockets elsewhere. The Winsock headers must precede windows.h,
// so this block sits ahead of every other include.
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
using sock_t = SOCKET;
static const sock_t kBadSocket = INVALID_SOCKET;
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
using sock_t = int;
static const sock_t kBadSocket = -1;
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <random>
#include <set>
#include <sstream>

#include "cpu.h"
#include "deess.h"
#include "native_engine.h"
#include "native_pool.h"
#include "g2p.h"
#include "json_min.h"
#include "npz.h"
// The native engine needs only the native core (BlobStore,
// kernel pool) from packed_core.h.
#include "packed_core.h"
#include "refextract.h"
#include "rpk.h"

namespace fs = std::filesystem;

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}
static long rss_kb() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) if (line.rfind("VmRSS:", 0) == 0) return std::stol(line.substr(6));
    return -1;
}
static std::string read_text(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open: " + path);
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
static std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open: " + path);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
static void write_file(const std::string& path, const uint8_t* data, size_t n) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write: " + path);
    f.write((const char*)data, n);
}

// FNV-1a content hash of a runtime reference, mixed in the order
// wav bytes, prompt text bytes, language bytes. This is the hash
// the saved pack file name and the "rt:<hash>" tag derive from.
static std::string ref_content_hex(const uint8_t* wav, size_t wav_n, const std::string& text,
                                   const std::string& lang) {
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&](const uint8_t* p, size_t n) {
        for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    };
    mix(wav, wav_n);
    mix((const uint8_t*)text.data(), text.size());
    mix((const uint8_t*)lang.data(), lang.size());
    char key[24];
    snprintf(key, sizeof key, "%016llx", (unsigned long long)h);
    return key;
}

// ---------------- native engine state ----------------
// The native engine runs a packed-residency configuration
// (W4 GPT pools + E vits pool over one BlobStore), with plans
// compiled from the packed graph files.
struct NativeHost {
    std::shared_ptr<packed::BlobStore> store;
    std::unique_ptr<NativePool> pool_f, pool_s, pool_v;
    std::shared_ptr<nativeeng::Plan> enc, first, stage_a, stage_b, vits;
    // Streaming (packed path only): split vits plans, compiled
    // lazily on the first stream request. vits_split marks that the
    // split graphs belong to this host's vits path.
    std::shared_ptr<nativeeng::Plan> vits_front, vits_dec;
    bool vits_split = false;
};

static std::shared_ptr<nativeeng::Plan> compile_plan_file(const std::string& path, const char* label) {
    auto t0 = Clock::now();
    onnxm::Graph g = onnxm::load_model(path);
    auto p = nativeeng::Plan::compile(g, label);
    std::cerr << "[load] native plan " << label << " compiled in " << (int)ms_since(t0)
              << " ms, " << p->step_count() << " steps; rss " << rss_kb() / 1024 << " MB\n";
    return p;
}

static nativeeng::Tensor ft_from_rpk(const RpkTensor& t) {
    nativeeng::Tensor ft;
    ft.dtype = t.dtype == 1 ? 7 : 1;
    ft.data = t.data.data();
    ft.shape = t.shape;
    return ft;
}
static std::vector<float> ft_to_vec(const nativeeng::Tensor& t) {
    std::vector<float> v;
    v.reserve((size_t)t.numel());
    const float* p = (const float*)t.data;
    if (t.contiguous()) {
        v.assign(p, p + t.numel());
        return v;
    }
    std::vector<int64_t> coord(t.shape.size(), 0);
    for (int64_t i = 0; i < t.numel(); i++) {
        int64_t off = 0;
        for (size_t d = 0; d < coord.size(); d++) off += coord[d] * t.strides[d];
        v.push_back(p[off]);
        for (int d = (int)coord.size() - 1; d >= 0; d--) {
            if (++coord[d] < t.shape[d]) break;
            coord[d] = 0;
        }
    }
    return v;
}

// ---------------- sampling ----------------
static int64_t sample_token(const float* logits, int n, int top_k, double top_p, double temperature,
                            std::mt19937_64& rng, bool greedy) {
    if (greedy || temperature <= 0.0) {
        return std::max_element(logits, logits + n) - logits;
    }
    std::vector<std::pair<float, int>> cand;
    cand.reserve(n);
    float mx = *std::max_element(logits, logits + n);
    for (int i = 0; i < n; i++) cand.push_back({(logits[i] - mx) / (float)temperature, i});
    if (top_k > 0 && top_k < n) {
        std::nth_element(cand.begin(), cand.begin() + top_k, cand.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        cand.resize(top_k);
    }
    double sum = 0;
    std::vector<std::pair<double, int>> sp;
    for (auto& c : cand) { double p = std::exp((double)c.first); sp.push_back({p, c.second}); sum += p; }
    for (auto& pr : sp) pr.first /= sum;
    std::sort(sp.begin(), sp.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<std::pair<double, int>> kept;
    double cum = 0;
    for (auto& pr : sp) {
        kept.push_back(pr);
        cum += pr.first;
        if (cum >= top_p) break;
    }
    double ksum = 0;
    for (auto& pr : kept) ksum += pr.first;
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    double u = uni(rng) * ksum, acc = 0;
    for (auto& pr : kept) { acc += pr.first; if (u <= acc) return pr.second; }
    return kept.back().second;
}

// ---------------- wav ----------------
// The s16le conversion shared by the wav writer and the pcm
// output format: clamp to [-1, 1], round to nearest.
static std::vector<uint8_t> pcm16_bytes(const float* audio, size_t n) {
    std::vector<uint8_t> out(n * 2);
    for (size_t i = 0; i < n; i++) {
        float x = std::max(-1.0f, std::min(1.0f, audio[i]));
        int16_t v = (int16_t)std::lrint(x * 32767.0f);
        out[2 * i] = (uint8_t)(v & 0xFF);
        out[2 * i + 1] = (uint8_t)((v >> 8) & 0xFF);
    }
    return out;
}
static std::vector<uint8_t> wav_bytes(const float* audio, size_t n, int sr) {
    std::vector<uint8_t> out;
    out.reserve(44 + n * 2);
    auto put = [&](const void* p, size_t k) {
        const uint8_t* b = (const uint8_t*)p;
        out.insert(out.end(), b, b + k);
    };
    auto w32 = [&](uint32_t v) { uint8_t b[4] = {(uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24)}; put(b, 4); };
    auto w16 = [&](uint16_t v) { uint8_t b[2] = {(uint8_t)v, (uint8_t)(v >> 8)}; put(b, 2); };
    put("RIFF", 4); w32(36 + (uint32_t)n * 2); put("WAVE", 4);
    put("fmt ", 4); w32(16); w16(1); w16(1); w32(sr); w32(sr * 2); w16(2); w16(16);
    put("data", 4); w32((uint32_t)n * 2);
    auto pcm = pcm16_bytes(audio, n);
    put(pcm.data(), pcm.size());
    return out;
}
static void write_wav(const std::string& path, const float* audio, size_t n, int sr) {
    auto b = wav_bytes(audio, n, sr);
    write_file(path, b.data(), b.size());
}

// Trim leading/trailing near-silence, each side capped (shell behavior: up to 1.3 s).
static std::pair<size_t, size_t> trim_range(const float* a, size_t n, double max_trim_s, int sr) {
    float peak = 0;
    for (size_t i = 0; i < n; i++) peak = std::max(peak, std::fabs(a[i]));
    float thr = peak * 0.0032f;  // about -50 dB of peak
    size_t cap = (size_t)(max_trim_s * sr);
    size_t lead = 0;
    while (lead < n && std::fabs(a[lead]) <= thr && lead < cap) lead++;
    if (lead >= n) return {0, n};
    size_t trail = 0;
    while (trail < n - lead && std::fabs(a[n - 1 - trail]) <= thr && trail < cap) trail++;
    return {lead, n - trail};
}

// The full English G2P chain (eng_g2p.h: tokenizer,
// normalization, POS tagger, CMU/name dicts, wordsegment,
// GRU OOV) for the target-text frontend, loaded from the
// same refextract assets the prompt side uses. Returns
// false when the assets are absent; the caller then keeps
// the legacy G2P (g2p.h) as a fallback.
static bool load_eng_g2p(const std::string& root, eng2p::EngG2P& eng) {
    std::vector<std::string> symbols;
    {
        std::ifstream f(root + "/host/refextract/g2p/symbols_v2.txt");
        if (!f) return false;
        std::string line;
        while (std::getline(f, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            symbols.push_back(line);
        }
        while (!symbols.empty() && symbols.back().empty()) symbols.pop_back();
    }
    std::string err;
    return eng.load(root + "/host/refextract/eng", symbols, err);
}

// True when the UTF-8 text holds at least one CJK ideograph.
static bool contains_cjk(const std::string& s) {
    for (size_t i = 0; i < s.size();) {
        unsigned char c = (unsigned char)s[i];
        uint32_t cp;
        size_t len;
        if (c < 0x80) { i++; continue; }
        else if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; len = 2; }
        else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; len = 3; }
        else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; len = 4; }
        else { i++; continue; }
        if (i + len > s.size()) break;
        for (size_t k = 1; k < len; k++) cp = (cp << 6) | ((unsigned char)s[i + k] & 0x3F);
        if ((cp >= 0x3400 && cp <= 0x4DBF) || (cp >= 0x4E00 && cp <= 0x9FFF) ||
            (cp >= 0xF900 && cp <= 0xFAFF))
            return true;
        i += len;
    }
    return false;
}

// JSON writer matching the style of Go's json.MarshalIndent with
// a one-space indent (sorted keys, via std::map): used to update
// host/refpacks/index.json in `v2pp root` without disturbing the
// entries that are already there.
static void json_write_indented(std::string& out, const Json& j, int depth) {
    auto pad = [&](int d) { out.append((size_t)d, ' '); };
    switch (j.type) {
        case Json::Null: out += "null"; break;
        case Json::Bool: out += j.b ? "true" : "false"; break;
        case Json::Num: {
            if (j.num == std::trunc(j.num) && std::fabs(j.num) < 9e15)
                out += std::to_string((long long)j.num);
            else {
                char b[32];
                snprintf(b, sizeof b, "%.17g", j.num);
                out += b;
            }
            break;
        }
        case Json::Str: out += "\"" + json_escape(j.str) + "\""; break;
        case Json::Arr: {
            if (j.arr.empty()) { out += "[]"; break; }
            out += "[\n";
            for (size_t i = 0; i < j.arr.size(); i++) {
                if (i) out += ",\n";
                pad(depth + 1);
                json_write_indented(out, j.arr[i], depth + 1);
            }
            out += "\n";
            pad(depth);
            out += "]";
            break;
        }
        case Json::Obj: {
            if (j.obj.empty()) { out += "{}"; break; }
            out += "{\n";
            bool first = true;
            for (auto& kv : j.obj) {
                if (!first) out += ",\n";
                first = false;
                pad(depth + 1);
                out += "\"" + json_escape(kv.first) + "\": ";
                json_write_indented(out, kv.second, depth + 1);
            }
            out += "\n";
            pad(depth);
            out += "}";
            break;
        }
    }
}

// ---------------- host ----------------

struct HostOptions {
    int threads = 4;
    // Packed residency is the native engine's only GPT load path
    // (weights stay packed in per-graph pools, fused-dequant
    // kernels; W4 only). fp32_graphs selects the
    // standard-precision load path instead.
    bool fp32_graphs = false;   // standard-precision load path (native engine)
    bool fp16_weights = false;  // fp16 weight storage for the GPT plans (fp32 path only)
};

struct Request {
    std::string text;
    std::string tag;
    std::string ref_wav;               // runtime reference: wav path ...
    std::string ref_text;              // ... and its transcript
    std::string ref_lang = "zh";       // "zh" | "en" ("english"/"chinese" also accepted)
    bool ref_save = false;             // persist a runtime reference as a pack
    int top_k = 20;
    double top_p = 0.9;
    double temperature = 0.85;
    long long seed = 42;
    bool greedy = false;
    bool stream = false;
    int64_t chunk_tokens = 25;
    int64_t chunk_ctx = 8;
    bool deess = true;
    bool softclip = true;
};

struct Timing {
    double g2p = 0, encoder = 0, first = 0, decode = 0, decode_per_step = 0;
    double vits = 0, deess = 0, total = 0;
    double first_audio_ms = -1;
};

struct Result {
    bool ok = false;
    std::string error;
    // Final post-processed samples (deess -> silence trim ->
    // softclip), 32 kHz mono: exactly what the wav writer emits.
    std::vector<float> samples;
    double duration_s = 0;
    long long elapsed_ms = 0;
    int steps = 0;
    std::vector<int64_t> tokens;
    std::string tag_used;
    int g2p_fallback = 0;
    Timing timing;
    bool deess_applied = false, softclip_applied = false, streamed = false;
    int chunks = 0;
    deess::LevelStats levels;
    double rss_mb = 0;
    std::vector<std::string> notes;
};

// Invoked per decoded chunk when streaming, with the raw vits
// output (pre output-chain) of that chunk.
using ChunkSink = std::function<void(const float* samples, size_t n, int chunk_index)>;

struct Host {
    std::string root;
    NativeHost fh;
    G2P g2p;
    eng2p::EngG2P eng_g2p;
    bool eng_ready = false;
    Json index_doc;
    // Sidecar index for runtime-extracted packs saved with
    // ref_save: tag -> {file, audio, text}. Kept apart from
    // index.json so the host never rewrites it.
    struct RtIndexEntry { std::string file, audio, text; };
    std::map<std::string, RtIndexEntry> rt_index;
    std::map<std::string, std::map<std::string, RpkTensor>> refcache;
    // Runtime-extracted references: lazily initialized on the
    // first ref_wav request; results share the pack cache under
    // an "rt:<hash>" key.
    RefExtractor rt_ext;
    bool rt_ext_ready = false, rt_ext_failed = false;
    // Chinese target text: a text-side extractor (Chinese
    // G2P + RoBERTa), lazily initialized on the first
    // request whose text contains CJK.
    RefExtractor zh_ext;
    bool zh_ext_tried = false, zh_ext_ready = false;
    std::set<std::string> rt_saved;

    void load(const std::string& root_, const HostOptions& opts) {
        root = root_;
        if (opts.fp16_weights && !opts.fp32_graphs)
            throw std::runtime_error("--fp16-weights requires --fp32-graphs");
        auto t_boot = Clock::now();
        Json man, man_hybrid;
        if (!opts.fp32_graphs) {
            man = JsonParser(read_text(root + "/wo-packs/manifest.json")).parse();
            man_hybrid = JsonParser(read_text(root + "/wo-packs/manifest_vits_w4hybrid.json")).parse();
        }
        // vits always loads the variant-E hybrid pack (enc_p + quantizer codebook
        // in W8, the rest W4). GPT packs are W4.
        // Packed GPT state: one descriptor pool per graph, all
        // backed by ONE content-addressed BlobStore (packed_core.h).
        cpu::log_features("host");
        std::cerr << "[load] threads=" << opts.threads << "\n";
        // ---- native engine load ----
        {
            packed::set_kernel_threads(opts.threads);
            if (opts.fp32_graphs) {
                // Standard-precision path: compile the raw fp32 graphs
                // from <root>/graphs-fp32/ (the stage decoder file holds
                // the logits variant; see DESIGN.md). No packs, no
                // manifests, no packed lookups.
                auto compile = [&](const std::string& path, const std::string& label, bool f16 = false) {
                    auto t0 = Clock::now();
                    onnxm::Graph g = onnxm::load_model(path);
                    auto p = nativeeng::Plan::compile(g, label, f16 && opts.fp16_weights);
                    std::cerr << "[load] native plan " << label << " compiled in " << (int)ms_since(t0)
                              << " ms, " << p->step_count() << " steps; rss " << rss_kb() / 1024 << " MB\n";
                    return p;
                };
                fh.enc = compile(root + "/graphs-fp32/t2s_encoder_fp32.onnx", "gpt_encoder", true);
                fh.first = compile(root + "/graphs-fp32/t2s_first_stage_decoder_fp32.onnx", "gpt_first", true);
                fh.stage_a = compile(root + "/graphs-fp32/t2s_stage_decoder_fp32.onnx", "gpt_stage_a", true);
                fh.stage_b = compile(root + "/graphs-fp32/t2s_stage_decoder_fp32.onnx", "gpt_stage_b", true);
                fh.vits = compile(root + "/graphs-fp32/vits_fp32.onnx", "vits");
            } else {
                fh.store = std::make_shared<packed::BlobStore>();
                fh.pool_f = std::make_unique<NativePool>(fh.store);
                fh.pool_s = std::make_unique<NativePool>(fh.store);
                fh.pool_v = std::make_unique<NativePool>(fh.store);
                std::map<std::string, bool> filter;
                for (auto f : {"t2s_first_stage_decoder_fp32.onnx", "t2s_stage_decoder_fp32.onnx"}) {
                    Json side = JsonParser(read_text(root + "/host/packed_graphs/" + f + ".json")).parse();
                    for (auto& pi : side.find("packed_inputs")->arr) filter[pi.find("tensor")->as_str()] = true;
                }
                fh.pool_f->filter = filter;
                fh.pool_f->load(root, man, "w4", "gpt_first");
                fh.pool_s->filter = filter;
                fh.pool_s->load(root, man, "w4", "gpt_stage");
                {
                    Json side = JsonParser(read_text(root + "/host/packed_graphs/vits_wnfold.onnx.json")).parse();
                    for (auto& pi : side.find("packed_inputs")->arr) fh.pool_v->filter[pi.find("tensor")->as_str()] = true;
                }
                fh.pool_v->load(root, man_hybrid, "w4hybrid", "sovits_vits");
                std::cerr << "[pool] native: first entries " << fh.pool_f->entries << "; stage entries "
                          << fh.pool_s->entries << "; vits entries " << fh.pool_v->entries
                          << "; store unique " << fh.store->unique_bytes() << " B; rss " << rss_kb() / 1024
                          << " MB\n";
                auto compile = [&](const std::string& path, const std::string& label) {
                    auto t0 = Clock::now();
                    onnxm::Graph g = onnxm::load_model(path);
                    auto p = nativeeng::Plan::compile(g, label);
                    std::cerr << "[load] native plan " << label << " compiled in " << (int)ms_since(t0)
                              << " ms, " << p->step_count() << " steps; rss " << rss_kb() / 1024 << " MB\n";
                    return p;
                };
                fh.enc = compile(root + "/work/wo_graphs/w4/t2s_encoder_fp32.onnx", "gpt_encoder");
                fh.first = compile(root + "/host/packed_graphs/t2s_first_stage_decoder_fp32.onnx", "gpt_first");
                fh.first->set_packed_lookup(fh.pool_f->lookup());
                fh.stage_a = compile(root + "/host/packed_graphs/t2s_stage_decoder_fp32.onnx", "gpt_stage_a");
                fh.stage_a->set_packed_lookup(fh.pool_s->lookup());
                fh.stage_b = compile(root + "/host/packed_graphs/t2s_stage_decoder_fp32.onnx", "gpt_stage_b");
                fh.stage_b->set_packed_lookup(fh.pool_s->lookup());
                fh.vits = compile(root + "/host/packed_graphs/vits_wnfold.onnx", "vits");
                fh.vits->set_packed_lookup(fh.pool_v->lookup());
                fh.vits_split = true;  // split graphs live next to the packed graph
            }  // fp32_graphs / packed load paths
        }

        g2p.load(root + "/host/data");
        eng_ready = load_eng_g2p(root, eng_g2p);
        if (!eng_ready)
            std::cerr << "[load] english assets not found under host/refextract/eng; "
                         "target text uses the legacy g2p\n";
        index_doc = JsonParser(read_text(root + "/host/refpacks/index.json")).parse();
        {
            std::ifstream f(root + "/host/refpacks/rt_index.json");
            if (f) {
                Json doc = JsonParser(std::string((std::istreambuf_iterator<char>(f)),
                                                  std::istreambuf_iterator<char>())).parse();
                if (doc.type == Json::Obj)
                    for (auto& kv : doc.obj) {
                        const Json* file = kv.second.find("file");
                        if (!file) continue;
                        RtIndexEntry e;
                        e.file = file->as_str();
                        if (const Json* a = kv.second.find("audio")) e.audio = a->as_str();
                        if (const Json* t = kv.second.find("text")) e.text = t->as_str();
                        rt_index[kv.first] = e;
                    }
            }
        }
        std::cerr << "[load] g2p + refpack index ready (" << rt_index.size()
                  << " saved runtime refs); boot " << (int)ms_since(t_boot) << " ms; rss " << rss_kb() / 1024 << " MB\n";
    }

    std::string find_tag_file(const std::string& tag) {
        if (const Json* node = index_doc.find(tag)) return node->find("file")->as_str();
        auto it = rt_index.find(tag);
        return it == rt_index.end() ? "" : it->second.file;
    }

    void persist_rt_index() {
        auto esc = [](const std::string& s) {
            std::string o;
            for (char c : s) {
                if (c == '"' || c == '\\') { o += '\\'; o += c; }
                else if ((uint8_t)c < 0x20) { char b[8]; snprintf(b, 8, "\\u%04x", c); o += b; }
                else o += c;
            }
            return o;
        };
        std::string out = "{\n";
        bool first = true;
        for (auto& kv : rt_index) {
            if (!first) out += ",\n";
            first = false;
            out += " \"" + esc(kv.first) + "\": {\"file\": \"" + esc(kv.second.file) +
                   "\", \"audio\": \"" + esc(kv.second.audio) + "\", \"text\": \"" +
                   esc(kv.second.text) + "\"}";
        }
        out += "\n}\n";
        write_file(root + "/host/refpacks/rt_index.json", (const uint8_t*)out.data(), out.size());
    }

    const std::map<std::string, RpkTensor>& get_ref(const std::string& tag) {
        auto it = refcache.find(tag);
        if (it != refcache.end()) return it->second;
        std::string file = find_tag_file(tag);
        if (file.empty()) throw std::runtime_error("tag not in index: " + tag);
        auto rp = load_rpk(root + "/host/refpacks/" + file);
        refcache[tag] = std::move(rp);
        return refcache[tag];
    }

    const std::map<std::string, RpkTensor>& get_ref_rt(const std::string& wav, const std::string& ptext,
                                                       bool save, const std::string& lang) {
        auto wb = read_file(wav);
        std::string key = "rt:" + ref_content_hex(wb.data(), wb.size(), ptext, lang);
        auto it = refcache.find(key);
        if (it == refcache.end()) {
            if (!rt_ext_ready) {
                if (rt_ext_failed) throw std::runtime_error("runtime reference extraction unavailable");
                std::string err;
                if (!rt_ext.init(root + "/host/refextract", err)) {
                    rt_ext_failed = true;
                    throw std::runtime_error("refextract init: " + err);
                }
                rt_ext_ready = true;
            }
            auto t0 = Clock::now();
            auto tensors = rt_ext.extract(wav, ptext, lang);
            std::cerr << "[ref] runtime reference " << key << " extracted in " << (int)ms_since(t0)
                      << " ms; rss " << rss_kb() / 1024 << " MB\n";
            refcache[key] = std::move(tensors);
            it = refcache.find(key);
        }
        if (save && !rt_saved.count(key)) {
            std::string file = key.substr(3) + ".rpk";  // strip "rt:"
            write_rpk(root + "/host/refpacks/" + file, it->second);
            RtIndexEntry e;
            e.file = file;
            e.audio = wav.substr(wav.find_last_of('/') + 1);
            e.text = ptext;
            rt_index[key] = e;
            persist_rt_index();
            rt_saved.insert(key);
            std::cerr << "[ref] saved runtime reference as pack " << file << " (tag " << key << ")\n";
        }
        return it->second;
    }

    void report_arenas() {
        if (!fh.enc) return;
        auto mb = [](size_t b) { return b / 1048576.0; };
        std::cerr << "[native] final arenas MB: enc " << mb(fh.enc->arena_bytes()) << ", first "
                  << mb(fh.first->arena_bytes()) << ", stage_a " << mb(fh.stage_a->arena_bytes())
                  << ", stage_b " << mb(fh.stage_b->arena_bytes()) << ", vits "
                  << mb(fh.vits->arena_bytes()) << "; rss " << rss_kb() / 1024 << " MB\n";
    }

    Result synthesize(const Request& rq, const ChunkSink& sink = nullptr) {
        Result res;
        const int SR = 32000, EOS_ID = 1024, VOCAB = 1025, MAX_STEPS = 500;
        auto t_req = Clock::now();
        try {
            std::string text = rq.text;
            std::string tag = rq.tag;
            std::string ref_wav = rq.ref_wav;
            std::string ref_text = rq.ref_text;
            int top_k = rq.top_k;
            double top_p = rq.top_p;
            double temperature = rq.temperature;
            long long seed = rq.seed;
            bool greedy = rq.greedy;
            // Graph-internal noise (RandomNormalLike in the GPT and
            // vits graphs) draws from a per-plan counter that only
            // ever advances, so without this a request's noise stream
            // -- and with it the graph-sampled first token and the
            // vits audio noise -- depends on everything this process
            // synthesized before it. Resetting per request makes
            // every request see the stream a fresh process's first
            // request sees.
            fh.first->reset_rng();
            fh.stage_a->reset_rng();
            fh.stage_b->reset_rng();
            fh.vits->reset_rng();
            std::vector<std::string> notes;
            bool ref_save = rq.ref_save;
            const std::map<std::string, RpkTensor>* refp = nullptr;
            std::string tag_used = tag;
            if (!ref_wav.empty()) {
                std::string ref_lang = rq.ref_lang;
                if (ref_lang == "english") ref_lang = "en";
                else if (ref_lang == "chinese") ref_lang = "zh";
                if (ref_lang != "zh" && ref_lang != "en")
                    throw std::runtime_error("unsupported ref_lang: " + ref_lang);
                refp = &get_ref_rt(ref_wav, ref_text, ref_save, ref_lang);
                tag_used = "(runtime)";
                notes.push_back("runtime-extracted reference from " + ref_wav +
                                (ref_save ? ", saved as a pack" : ""));
            } else {
                if (tag.empty())
                    throw std::runtime_error("no reference: give a reference pack tag or ref_wav + ref_text");
                if (find_tag_file(tag).empty())
                    throw std::runtime_error("reference pack not found: " + tag);
                refp = &get_ref(tag);
            }
            const auto& ref = *refp;

            // ---- Target text frontend: Chinese text
            // takes the Chinese chain (phones + RoBERTa
            // features); English takes the full English
            // chain when its assets are present, else the
            // legacy frontend (shell behavior: prepend
            // "."). BERT features are zeros outside the
            // Chinese chain; upstream has none there. ----
            auto t0 = Clock::now();
            int fb = 0;
            std::vector<int64_t> text_ids;
            std::vector<float> text_bert;
            bool want_zh = contains_cjk(text);
            if (want_zh && !zh_ext_tried) {
                zh_ext_tried = true;
                std::string err;
                zh_ext_ready = zh_ext.init_text(root + "/host/refextract", err);
                if (!zh_ext_ready)
                    notes.push_back("chinese frontend unavailable (" + err + "); legacy g2p used");
            }
            if (want_zh && zh_ext_ready) {
                zh_ext.frontend_zh(text, text_ids, text_bert);
            } else {
                if (!eng_ready && !want_zh)
                    notes.push_back("english frontend unavailable; legacy g2p used");
                text_ids = eng_ready ? eng_g2p.phones_to_ids(eng2p::u8_to_w(text))
                                     : g2p.text_to_ids("." + text, fb);
                text_bert.assign(text_ids.size() * 1024, 0.0f);
            }
            double t_g2p = ms_since(t0);
            int64_t L = text_ids.size();
            const auto& ref_seq = ref.at("ref_seq");
            const auto& ref_bert = ref.at("ref_bert");
            const auto& ssl = ref.at("ssl_content");

            // ---- GPT encoder ----
            t0 = Clock::now();
            std::map<std::string, nativeeng::Tensor> fenc_out;
            int64_t plen = 0;
            {
                std::map<std::string, nativeeng::Tensor> ein;
                ein.emplace("ref_seq", ft_from_rpk(ref_seq));
                nativeeng::Tensor tt; tt.dtype = 7; tt.data = (const uint8_t*)text_ids.data(); tt.shape = {1, L};
                ein.emplace("text_seq", tt);
                ein.emplace("ref_bert", ft_from_rpk(ref_bert));
                nativeeng::Tensor tb; tb.dtype = 1; tb.data = (const uint8_t*)text_bert.data(); tb.shape = {L, 1024};
                ein.emplace("text_bert", tb);
                ein.emplace("ssl_content", ft_from_rpk(ssl));
                fenc_out = fh.enc->run(ein);
                plen = fenc_out.at("prompts").shape[1];
            }
            double t_enc = ms_since(t0);

            // ---- first stage + decode loop ----
            std::vector<int64_t> gen;
            int steps = 0;
            double t_first = 0, t_dec = 0;
            {
                // Name-bound protocol on native plans (same as
                // tf_check): stage state ping-pongs between
                // two Plan instances so the previous step's outputs
                // feed back as inputs without copies.
                t0 = Clock::now();
                std::map<std::string, nativeeng::Tensor> fin;
                fin.emplace("x", fenc_out.at("x"));
                fin.emplace("prompts", fenc_out.at("prompts"));
                auto fstate = fh.first->run(fin);
                t_first = ms_since(t0);
                fh.enc->release_arena();  // x/prompts were consumed by the first run
                {
                    auto& y0 = fstate.at("y");
                    const int64_t* yd = (const int64_t*)y0.data;
                    gen.push_back(yd[y0.shape[1] - 1]);
                }
                t0 = Clock::now();
                std::mt19937_64 rng((uint64_t)seed);
                // Indexed decode: per-plan slot permutations
                // (built once) replace the per-step name maps.
                // first_out -> stage_in renames y->iy,
                // y_emb->iy_emb, present_*->past_*; stage outputs
                // feed the other stage plan the same way.
                auto slot_of = [](const std::vector<std::string>& names, const std::string& n) {
                    for (size_t i = 0; i < names.size(); i++)
                        if (names[i] == n) return (int)i;
                    return -1;
                };
                auto feed_perm = [&](const std::vector<std::string>& src_out,
                                     const std::vector<std::string>& dst_in) {
                    std::vector<int> perm(dst_in.size(), -1);
                    for (size_t i = 0; i < dst_in.size(); i++) {
                        const std::string& dn = dst_in[i];
                        std::string sn = dn;
                        if (dn == "iy") sn = "y";
                        else if (dn == "iy_emb") sn = "y_emb";
                        else if (dn.rfind("past_k_", 0) == 0) sn = "present_k_" + dn.substr(7);
                        else if (dn.rfind("past_v_", 0) == 0) sn = "present_v_" + dn.substr(7);
                        perm[i] = slot_of(src_out, sn);
                        if (perm[i] < 0) throw std::runtime_error("stage feed: no source for " + dn);
                    }
                    return perm;
                };
                // Stateful KV: one shared cache for both stage
                // plans, fresh per request. The first stage run
                // receives the real past tensors (copied in);
                // later runs pass them as missing and the plans
                // read/append the cache buffers directly.
                static const bool use_kv = std::getenv("V2PP_NO_KV") == nullptr;
                auto kvc = use_kv ? nativeeng::make_kv_cache() : nullptr;
                if (kvc) {
                    fh.stage_a->set_kv_cache(kvc);
                    fh.stage_b->set_kv_cache(kvc);
                }
                auto past_mask_of = [](const std::vector<std::string>& names) {
                    std::vector<char> m(names.size(), 0);
                    for (size_t i = 0; i < names.size(); i++)
                        m[i] = names[i].rfind("past_", 0) == 0;
                    return m;
                };
                const auto& a_in = fh.stage_a->input_names();
                const auto& b_in = fh.stage_b->input_names();
                std::vector<char> past_mask_a = past_mask_of(a_in);
                std::vector<char> past_mask_b = past_mask_of(b_in);
                const auto& a_out = fh.stage_a->output_names();
                const auto& b_out = fh.stage_b->output_names();
                std::vector<int> perm_first_a = feed_perm(fh.first->output_names(), a_in);
                std::vector<int> perm_ab = feed_perm(a_out, b_in);
                std::vector<int> perm_ba = feed_perm(b_out, a_in);
                int y_slot_a = slot_of(a_out, "y"), y_slot_b = slot_of(b_out, "y");
                int lg_slot_a = slot_of(a_out, "logits_penalized");
                int lg_slot_b = slot_of(b_out, "logits_penalized");
                if (y_slot_a < 0 || y_slot_b < 0 || lg_slot_a < 0 || lg_slot_b < 0)
                    throw std::runtime_error("stage outputs missing y/logits_penalized");
                std::vector<nativeeng::Tensor> state(a_in.size());
                {
                    // fstate is in fh.first's output order.
                    const auto& fo = fh.first->output_names();
                    std::vector<nativeeng::Tensor> fvec(fo.size());
                    for (size_t i = 0; i < fo.size(); i++) fvec[i] = fstate.at(fo[i]);
                    for (size_t i = 0; i < state.size(); i++) state[i] = fvec[perm_first_a[i]];
                }
                bool use_a = true;
                while (gen.back() != EOS_ID && steps < MAX_STEPS) {
                    std::vector<nativeeng::Tensor> out =
                        (use_a ? fh.stage_a : fh.stage_b)->run_vec(state);
                    steps++;
                    const auto& lg = out[use_a ? lg_slot_a : lg_slot_b];
                    const float* logits = (const float*)lg.data;
                    size_t lnum = (size_t)lg.numel();
                    const float* last_row = logits + (lnum - VOCAB);
                    int64_t nxt = sample_token(last_row, VOCAB, top_k, top_p, temperature, rng, greedy);
                    auto& yv = out[use_a ? y_slot_a : y_slot_b];
                    int64_t* yd = (int64_t*)yv.data;
                    yd[yv.shape[1] - 1] = nxt;
                    gen.push_back(nxt);
                    const std::vector<int>& perm = use_a ? perm_ab : perm_ba;
                    const std::vector<char>& pmask = use_a ? past_mask_b : past_mask_a;
                    state.assign(perm.size(), nativeeng::Tensor{});
                    for (size_t i = 0; i < perm.size(); i++)
                        state[i] = (use_kv && pmask[i]) ? nativeeng::Tensor{} : out[perm[i]];
                    use_a = !use_a;
                }
                t_dec = ms_since(t0);
                fh.first->release_arena();  // stage plans own the live state now
            }

            // pred_semantic = tokens before first EOS
            std::vector<int64_t> pred;
            for (auto tk : gen) { if (tk >= EOS_ID) break; pred.push_back(tk); }
            if (pred.empty()) throw std::runtime_error("empty semantic sequence");

            // Streaming (native engine, packed vits only):
            // rq.stream runs the vits front once for the
            // latent z, then synthesizes the purely convolutional
            // decoder (split graphs, tools/split_vits.py) in
            // chunks of chunk_tokens tokens, each chunk handed
            // to the chunk sink (raw vits output, pre
            // output-chain) as it lands. Slicing the semantic
            // input itself is unsound (the front aligns text
            // and semantic globally), but the decoder is exactly
            // local: chunk_ctx tokens of latent context on both
            // sides (16 frames at the default) reproduce the
            // one-shot audio bit-exactly (vits_slice_check). The
            // final samples still go through the normal output
            // chain, built from the concatenated chunk audio.
            bool want_stream = rq.stream;
            int64_t chunk_tokens = rq.chunk_tokens;
            int64_t chunk_ctx = rq.chunk_ctx;
            if (chunk_tokens < 1) chunk_tokens = 25;
            if (chunk_ctx < 0) chunk_ctx = 0;
            bool streamed = false;
            double first_audio_ms = -1;
            int n_chunks = 0;

            // ---- vits ----
            t0 = Clock::now();
            std::vector<float> audio_free;
            const float* audio = nullptr;
            size_t n_audio = 0;
            {
                auto make_vits_feed = [&]() {
                    std::map<std::string, nativeeng::Tensor> vin;
                    nativeeng::Tensor vt; vt.dtype = 7; vt.data = (const uint8_t*)text_ids.data(); vt.shape = {1, L};
                    vin.emplace("text_seq", vt);
                    nativeeng::Tensor vp; vp.dtype = 7; vp.data = (const uint8_t*)pred.data(); vp.shape = {1, 1, (int64_t)pred.size()};
                    vin.emplace("pred_semantic", vp);
                    vin.emplace("ge", ft_from_rpk(ref.at("ge")));
                    vin.emplace("ge_advanced", ft_from_rpk(ref.at("ge_advanced")));
                    return vin;
                };
                auto run_vits_full = [&]() {
                    auto vout_f = fh.vits->run(make_vits_feed());
                    std::vector<float> out = ft_to_vec(vout_f.at("audio"));
                    fh.vits->release_arena();  // audio is copied out; drop the vits peak
                    return out;
                };
                const int64_t T = (int64_t)pred.size();
                if (want_stream && fh.vits_split && T > chunk_tokens) {
                    try {
                        if (!fh.vits_front) {
                            fh.vits_front = compile_plan_file(root + "/host/packed_graphs/vits_front.onnx", "vits_front");
                            fh.vits_front->set_packed_lookup(fh.pool_v->lookup());
                            fh.vits_dec = compile_plan_file(root + "/host/packed_graphs/vits_dec.onnx", "vits_dec");
                            fh.vits_dec->set_packed_lookup(fh.pool_v->lookup());
                        }
                        // The vits noise lives in the front plan on
                        // the streaming path; reset it per request
                        // like the one-shot vits plan above.
                        fh.vits_front->reset_rng();
                        fh.vits_dec->reset_rng();
                        const std::string ZN = "/vq_model/Mul_2_output_0";
                        auto fout = fh.vits_front->run(make_vits_feed());
                        const nativeeng::Tensor& zt = fout.at(ZN);
                        if (zt.dtype != 1 || zt.shape.size() != 3)
                            throw std::runtime_error("vits front: unexpected latent shape");
                        const int64_t C = zt.shape[1], F = zt.shape[2];
                        std::vector<float> z = ft_to_vec(zt);
                        fh.vits_front->release_arena();
                        if (F % T) throw std::runtime_error("vits front: latent frames not a multiple of tokens");
                        const int64_t fpt = F / T;              // latent frames per token (2)
                        const int64_t spf = 1280 / fpt;         // samples per latent frame (640)
                        const int64_t chunk_f = chunk_tokens * fpt;
                        const int64_t ctx_f = chunk_ctx * fpt;
                        audio_free.reserve((size_t)T * 1280);
                        std::vector<float> zslice;
                        for (int64_t s = 0; s < F; s += chunk_f) {
                            int64_t e = std::min(F, s + chunk_f);
                            int64_t cs = std::max<int64_t>(0, s - ctx_f);
                            int64_t ce = std::min(F, e + ctx_f);
                            // z is [1, C, F] channel-major: a frame
                            // slice is a per-channel row copy.
                            zslice.assign((size_t)(ce - cs) * C, 0);
                            for (int64_t c = 0; c < C; c++)
                                std::copy(z.begin() + (size_t)c * F + cs, z.begin() + (size_t)c * F + ce,
                                          zslice.begin() + (size_t)c * (ce - cs));
                            std::map<std::string, nativeeng::Tensor> din;
                            nativeeng::Tensor zv; zv.dtype = 1; zv.data = (const uint8_t*)zslice.data(); zv.shape = {1, C, ce - cs};
                            din.emplace(ZN, zv);
                            din.emplace("ge", ft_from_rpk(ref.at("ge")));
                            auto dout = fh.vits_dec->run(din);
                            std::vector<float> raw = ft_to_vec(dout.at("audio"));
                            fh.vits_dec->release_arena();
                            size_t off = (size_t)(s - cs) * spf;
                            size_t len = (size_t)(e - s) * spf;
                            if (raw.size() != (size_t)(ce - cs) * spf)
                                throw std::runtime_error("vits dec chunk length off the spf mapping");
                            if (sink) sink(raw.data() + off, len, n_chunks);
                            audio_free.insert(audio_free.end(), raw.begin() + off, raw.begin() + off + len);
                            n_chunks++;
                            if (first_audio_ms < 0) first_audio_ms = ms_since(t_req);
                        }
                        streamed = true;
                    } catch (const std::exception& e) {
                        notes.push_back(std::string("stream failed, one-shot used: ") + e.what());
                        audio_free.clear();
                        n_chunks = 0;
                        first_audio_ms = -1;
                    }
                }
                if (!streamed) {
                    if (want_stream && !fh.vits_split)
                        notes.push_back("stream not used: split vits graphs only exist on the packed native path");
                    else if (want_stream && T <= chunk_tokens)
                        notes.push_back("stream not used: sequence fits one chunk");
                    audio_free = run_vits_full();
                }
                audio = audio_free.data();
                n_audio = audio_free.size();
            }
            double t_vits = ms_since(t0);

            // Output stage: deess2air before silence trimming.
            // Request field deess (default true) toggles it.
            bool use_deess = rq.deess;
            std::vector<float> processed;
            const float* audio_out = audio;
            double t_deess = 0;
            if (use_deess) {
                processed.assign(audio, audio + n_audio);
                auto td = Clock::now();
                deess::deess2air(processed.data(), n_audio, SR, processed.data());
                t_deess = ms_since(td);
                audio_out = processed.data();
            }

            auto [lo, hi] = trim_range(audio_out, n_audio, 1.3, SR);

            // Final stage (chain amendment): tanh soft clip on the trimmed
            // segment, RMS-preserving; per sentence, no carried state.
            // Request field softclip (default true) toggles it for A/B.
            bool use_softclip = rq.softclip;
            std::vector<float> seg(audio_out + lo, audio_out + hi);
            deess::LevelStats lv{};
            if (use_softclip) {
                lv = deess::softclip(seg.data(), seg.size());
            } else if (!seg.empty()) {
                double pk = 0, acc = 0;
                for (float v : seg) { double a = std::fabs((double)v); if (a > pk) pk = a; acc += (double)v * v; }
                lv.peak_in = lv.peak_out = pk;
                lv.rms_in = lv.rms_out = std::sqrt(acc / (double)seg.size());
            }

            res.ok = true;
            res.samples = std::move(seg);
            res.duration_s = (hi - lo) / (double)SR;
            res.elapsed_ms = (long long)ms_since(t_req);
            res.steps = steps;
            res.tokens = gen;
            res.tag_used = tag_used;
            res.g2p_fallback = fb;
            res.timing.g2p = t_g2p;
            res.timing.encoder = t_enc;
            res.timing.first = t_first;
            res.timing.decode = t_dec;
            res.timing.decode_per_step = steps ? t_dec / steps : 0;
            res.timing.vits = t_vits;
            res.timing.deess = t_deess;
            res.timing.total = ms_since(t_req);
            res.timing.first_audio_ms = first_audio_ms;
            res.deess_applied = use_deess;
            res.softclip_applied = use_softclip;
            res.streamed = streamed;
            res.chunks = n_chunks;
            res.levels = lv;
            res.rss_mb = rss_kb() / 1024.0;
            res.notes = notes;
        } catch (const std::exception& e) {
            res.ok = false;
            res.error = e.what();
            res.elapsed_ms = (long long)ms_since(t_req);
        }
        return res;
    }
};

// ---------------- command line ----------------

// Minimal flag parsing in the shape of Go's flag package: flags
// precede positional arguments, "--" ends flag parsing.
struct CmdArgs {
    std::map<std::string, std::string> opt;
    std::set<std::string> on;
    std::vector<std::string> pos;
    bool help = false;
};
static CmdArgs parse_cmd_args(const std::vector<std::string>& argv,
                              const std::set<std::string>& value_flags,
                              const std::set<std::string>& bool_flags) {
    CmdArgs a;
    bool positional = false;
    for (size_t i = 0; i < argv.size(); i++) {
        std::string tok = argv[i];
        if (positional) { a.pos.push_back(tok); continue; }
        if (tok == "--") { positional = true; continue; }
        if (tok.size() < 2 || tok[0] != '-' || tok == "-") { positional = true; a.pos.push_back(tok); continue; }
        std::string name = tok[1] == '-' ? tok.substr(2) : tok.substr(1);
        std::string inline_val;
        bool has_inline = false;
        if (auto eq = name.find('='); eq != std::string::npos) {
            inline_val = name.substr(eq + 1);
            name = name.substr(0, eq);
            has_inline = true;
        }
        if (name == "h" || name == "help") { a.help = true; continue; }
        if (bool_flags.count(name)) {
            if (!has_inline || inline_val == "true" || inline_val == "1") a.on.insert(name);
            else if (inline_val != "false" && inline_val != "0")
                throw std::runtime_error("bad boolean value for --" + name);
            continue;
        }
        if (value_flags.count(name)) {
            if (has_inline) { a.opt[name] = inline_val; continue; }
            if (i + 1 >= argv.size()) throw std::runtime_error("flag needs an argument: --" + name);
            a.opt[name] = argv[++i];
            continue;
        }
        throw std::runtime_error("unknown flag: --" + name);
    }
    return a;
}
static std::string arg_str(const CmdArgs& a, const char* k, const std::string& d) {
    auto it = a.opt.find(k);
    return it == a.opt.end() ? d : it->second;
}
static long long arg_ll(const CmdArgs& a, const char* k, long long d) {
    auto it = a.opt.find(k);
    return it == a.opt.end() ? d : std::stoll(it->second);
}
static double arg_d(const CmdArgs& a, const char* k, double d) {
    auto it = a.opt.find(k);
    return it == a.opt.end() ? d : std::stod(it->second);
}
static HostOptions engine_opts(const CmdArgs& a) {
    HostOptions o;
    o.threads = (int)arg_ll(a, "threads", 4);
    o.fp32_graphs = a.on.count("fp32-graphs") > 0;
    o.fp16_weights = a.on.count("fp16-weights") > 0;
    return o;
}
static std::string abs_path(const std::string& p) {
    std::error_code ec;
    auto ap = fs::absolute(p, ec);
    return ec ? p : ap.string();
}

// ---------------------------------------------------------------------------
// v2pp say
// ---------------------------------------------------------------------------

static int cmd_say(const std::vector<std::string>& argv) {
    CmdArgs a = parse_cmd_args(argv,
        {"root", "out", "voice", "ref-wav", "ref-text", "ref-lang", "seed",
         "top-k", "top-p", "temperature", "chunk-tokens", "chunk-ctx", "threads"},
        {"ref-save", "greedy", "stream", "fp32-graphs", "fp16-weights", "no-deess", "no-softclip"});
    if (a.help) {
        std::cerr <<
            "usage: v2pp say --root R --out out.wav [flags] <text...>\n"
            "  --voice TAG          reference pack tag (required unless --ref-wav is given)\n"
            "  --ref-wav F --ref-text T [--ref-lang zh|en] [--ref-save]\n"
            "                       extract the reference at runtime instead of --voice\n"
            "  --seed N             sampling seed (default 42)\n"
            "  --greedy             greedy decoding instead of sampling\n"
            "  --top-k N --top-p F --temperature F   sampling controls (20 / 0.9 / 0.85)\n"
            "  --stream [--chunk-tokens N] [--chunk-ctx N]\n"
            "                       stream decoder chunks to <out>.pcm as they land\n"
            "  --threads N --fp32-graphs --fp16-weights   engine load options\n"
            "  --no-deess --no-softclip                  output-stage toggles\n";
        return 0;
    }
    std::string root = arg_str(a, "root", "");
    std::string out = arg_str(a, "out", "");
    std::string text;
    for (size_t i = 0; i < a.pos.size(); i++) { if (i) text += " "; text += a.pos[i]; }
    if (root.empty()) throw std::runtime_error("--root is required");
    if (out.empty()) throw std::runtime_error("--out is required");
    if (text.empty()) throw std::runtime_error("no text to synthesize");
    std::string ref_wav = arg_str(a, "ref-wav", "");
    std::string ref_text = arg_str(a, "ref-text", "");
    if (!ref_wav.empty() && ref_text.empty())
        throw std::runtime_error("--ref-text is required with --ref-wav");
    std::string voice = arg_str(a, "voice", "");
    if (ref_wav.empty() && voice.empty())
        throw std::runtime_error("--voice is required (or give --ref-wav and --ref-text)");

    Host host;
    host.load(root, engine_opts(a));

    Request rq;
    rq.text = text;
    rq.seed = arg_ll(a, "seed", 42);
    if (!ref_wav.empty()) {
        rq.ref_wav = abs_path(ref_wav);
        rq.ref_text = ref_text;
        rq.ref_lang = arg_str(a, "ref-lang", "zh");
        rq.ref_save = a.on.count("ref-save") > 0;
    } else {
        rq.tag = voice;
    }
    rq.greedy = a.on.count("greedy") > 0;
    rq.top_k = (int)arg_ll(a, "top-k", 20);
    rq.top_p = arg_d(a, "top-p", 0.9);
    rq.temperature = arg_d(a, "temperature", 0.85);
    rq.stream = a.on.count("stream") > 0;
    rq.chunk_tokens = arg_ll(a, "chunk-tokens", 25);
    rq.chunk_ctx = arg_ll(a, "chunk-ctx", 8);
    rq.deess = !a.on.count("no-deess");
    rq.softclip = !a.on.count("no-softclip");

    // Streaming chunks land in <out>.pcm (s16le raw vits output,
    // pre output-chain), appended as they are decoded.
    std::ofstream pcm_out;
    ChunkSink sink;
    if (rq.stream) {
        sink = [&](const float* p, size_t n, int) {
            if (!pcm_out.is_open()) pcm_out.open(out + ".pcm", std::ios::binary);
            auto b = pcm16_bytes(p, n);
            pcm_out.write((const char*)b.data(), (std::streamsize)b.size());
            pcm_out.flush();
        };
    }
    Result res = host.synthesize(rq, sink);
    host.report_arenas();
    if (!res.ok) throw std::runtime_error(res.error);
    for (auto& n : res.notes) std::cerr << "note: " << n << "\n";
    {
        auto parent = fs::path(out).parent_path();
        if (!parent.empty()) fs::create_directories(parent);
    }
    write_wav(out, res.samples.data(), res.samples.size(), 32000);
    printf("%s  %.2fs  tag=%s  elapsed=%lldms\n", out.c_str(), res.duration_s,
           res.tag_used.c_str(), res.elapsed_ms);
    return 0;
}

// ---------------------------------------------------------------------------
// v2pp serve
// ---------------------------------------------------------------------------

// send/recv/close wrappers: Winsock takes int lengths, reports
// errors through WSAGetLastError and closes with closesocket;
// POSIX takes size_t, uses errno and close(). Both wrappers keep
// the POSIX return convention the callers use (bytes moved, or a
// value <= 0 on failure).
static long sock_send(sock_t fd, const char* p, size_t n) {
#if defined(_WIN32)
    return ::send(fd, p, (int)n, 0);
#else
    return (long)::send(fd, p, n, 0);
#endif
}
static long sock_recv(sock_t fd, char* p, size_t n) {
#if defined(_WIN32)
    return ::recv(fd, p, (int)n, 0);
#else
    return (long)::recv(fd, p, n, 0);
#endif
}
static void sock_close(sock_t fd) {
#if defined(_WIN32)
    ::closesocket(fd);
#else
    ::close(fd);
#endif
}
static std::string sock_error() {
#if defined(_WIN32)
    return "WSA error " + std::to_string(::WSAGetLastError());
#else
    return strerror(errno);
#endif
}

static bool send_all(sock_t fd, const std::string& data) {
    size_t off = 0;
    while (off < data.size()) {
        long k = sock_send(fd, data.data() + off, data.size() - off);
        if (k <= 0) return false;
        off += (size_t)k;
    }
    return true;
}
static void send_response(sock_t fd, int status, const std::string& ctype, const std::string& body) {
    const char* text = "OK";
    switch (status) {
        case 200: text = "OK"; break;
        case 400: text = "Bad Request"; break;
        case 404: text = "Not Found"; break;
        case 405: text = "Method Not Allowed"; break;
        case 502: text = "Bad Gateway"; break;
        default: text = "Error"; break;
    }
    std::ostringstream os;
    os << "HTTP/1.1 " << status << " " << text << "\r\n"
       << "Content-Type: " << ctype << "\r\n"
       << "Content-Length: " << body.size() << "\r\n"
       << "Connection: close\r\n\r\n" << body;
    send_all(fd, os.str());
}
static void send_api_error(sock_t fd, int status, const std::string& msg) {
    send_response(fd, status, "application/json",
                  "{\"error\":{\"message\":\"" + json_escape(msg) +
                      "\",\"type\":\"invalid_request_error\"}}\n");
}

struct HttpRequest {
    std::string method, path, body;
};
static bool read_http_request(sock_t fd, HttpRequest& rq) {
    std::string buf;
    char tmp[16384];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        long k = sock_recv(fd, tmp, sizeof tmp);
        if (k <= 0) return false;
        buf.append(tmp, (size_t)k);
        if (buf.size() > (1u << 20)) return false;
        hdr_end = buf.find("\r\n\r\n");
    }
    std::string head = buf.substr(0, hdr_end);
    std::string rest = buf.substr(hdr_end + 4);
    size_t eol = head.find("\r\n");
    std::string line = head.substr(0, eol);
    {
        std::istringstream is(line);
        std::string version;
        if (!(is >> rq.method >> rq.path >> version)) return false;
    }
    size_t content_length = 0;
    for (size_t p = eol + 2; p < head.size();) {
        size_t e = head.find("\r\n", p);
        if (e == std::string::npos) e = head.size();
        std::string h = head.substr(p, e - p);
        if (auto colon = h.find(':'); colon != std::string::npos) {
            std::string name = h.substr(0, colon);
            for (auto& c : name) c = (char)tolower((unsigned char)c);
            if (name == "content-length")
                content_length = (size_t)std::strtoull(h.substr(colon + 1).c_str(), nullptr, 10);
        }
        p = e + 2;
    }
    if (content_length > (16u << 20)) return false;
    while (rest.size() < content_length) {
        long k = sock_recv(fd, tmp, sizeof tmp);
        if (k <= 0) return false;
        rest.append(tmp, (size_t)k);
    }
    rq.body = rest.substr(0, content_length);
    if (auto q = rq.path.find('?'); q != std::string::npos) rq.path = rq.path.substr(0, q);
    return true;
}

static void handle_http(Host& host, sock_t fd, const HttpRequest& rq) {
    if (rq.path == "/healthz") {
        send_response(fd, 200, "text/plain; charset=utf-8", "ok");
        return;
    }
    if (rq.path == "/v1/models") {
        send_response(fd, 200, "application/json",
                      "{\"object\":\"list\",\"data\":[{\"id\":\"gpt-sovits-v2pp\",\"object\":\"model\"}]}");
        return;
    }
    if (rq.path != "/v1/audio/speech") {
        send_response(fd, 404, "text/plain; charset=utf-8", "404 page not found\n");
        return;
    }
    if (rq.method != "POST") {
        send_api_error(fd, 405, "POST only");
        return;
    }
    Json body;
    try {
        body = JsonParser(rq.body).parse();
    } catch (const std::exception& e) {
        send_api_error(fd, 400, std::string("invalid JSON body: ") + e.what());
        return;
    }
    // "speed" is accepted and ignored: the engine has no speed input.
    std::string input = body.find("input") ? body.find("input")->as_str() : "";
    {
        std::string t = input;
        size_t b = t.find_first_not_of(" \t\r\n"), e = t.find_last_not_of(" \t\r\n");
        if (b == std::string::npos) {
            send_api_error(fd, 400, "input is required");
            return;
        }
    }
    std::string format = body.find("response_format") ? body.find("response_format")->as_str() : "";
    if (format.empty()) format = "wav";
    if (format != "wav" && format != "pcm") {
        send_api_error(fd, 400, "unsupported response_format " + format + ": only wav and pcm are supported");
        return;
    }
    std::string voice = body.find("voice") ? body.find("voice")->as_str() : "";
    if (voice.empty()) {
        send_api_error(fd, 400, "voice is required");
        return;
    }
    if (host.find_tag_file(voice).empty()) {
        send_api_error(fd, 404, "reference pack not found: " + voice);
        return;
    }
    Request srq;
    srq.text = input;
    srq.tag = voice;
    srq.seed = 42;
    Result res = host.synthesize(srq);
    if (!res.ok) {
        send_api_error(fd, 502, res.error);
        return;
    }
    // Notes are diagnostics, not failures: the in-process result
    // carries a real error field, and the voice was validated
    // above, so notes never mask a bad request.
    for (auto& n : res.notes) std::cerr << "v2pp serve: note: " << n << "\n";
    if (format == "pcm") {
        auto b = pcm16_bytes(res.samples.data(), res.samples.size());
        send_response(fd, 200, "audio/L16", std::string((const char*)b.data(), b.size()));
    } else {
        auto b = wav_bytes(res.samples.data(), res.samples.size(), 32000);
        send_response(fd, 200, "audio/wav", std::string((const char*)b.data(), b.size()));
    }
}

static int cmd_serve(const std::vector<std::string>& argv) {
    CmdArgs a = parse_cmd_args(argv, {"root", "addr", "threads"}, {"fp32-graphs", "fp16-weights"});
    if (a.help) {
        std::cerr <<
            "usage: v2pp serve --root R [--addr :8080] [--threads N] [--fp32-graphs] [--fp16-weights]\n"
            "  POST /v1/audio/speech   {\"model\", \"input\", \"voice\", \"response_format\", \"speed\"}\n"
            "  GET  /v1/models         model list\n"
            "  GET  /healthz           liveness\n";
        return 0;
    }
    std::string root = arg_str(a, "root", "");
    std::string addr = arg_str(a, "addr", ":8080");
    if (root.empty()) throw std::runtime_error("--root is required");

    Host host;
    host.load(root, engine_opts(a));

    std::string host_part, port_part;
    if (auto colon = addr.rfind(':'); colon != std::string::npos) {
        host_part = addr.substr(0, colon);
        port_part = addr.substr(colon + 1);
    } else {
        port_part = addr;
    }
    int port = std::stoi(port_part);
#if defined(_WIN32)
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0)
        throw std::runtime_error("WSAStartup failed");
#endif
    sock_t fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd == kBadSocket) throw std::runtime_error(std::string("socket: ") + sock_error());
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, (const char*)&one, sizeof one);
    sockaddr_in sa{};
    sa.sin_family = AF_INET;
    sa.sin_port = htons((uint16_t)port);
    if (host_part.empty() || host_part == "*") {
        sa.sin_addr.s_addr = INADDR_ANY;
    } else if (inet_pton(AF_INET, host_part.c_str(), &sa.sin_addr) != 1) {
        throw std::runtime_error("bad listen address: " + addr);
    }
    if (bind(fd, (sockaddr*)&sa, sizeof sa) != 0)
        throw std::runtime_error(std::string("bind ") + addr + ": " + sock_error());
    if (listen(fd, 16) != 0)
        throw std::runtime_error(std::string("listen: ") + sock_error());
#if !defined(_WIN32)
    // Windows has no SIGPIPE: a dead peer fails the send instead.
    signal(SIGPIPE, SIG_IGN);
#endif
    std::cerr << "v2pp serve: root=" << root << " listening on " << addr << "\n";
    while (true) {
        sock_t c = accept(fd, nullptr, nullptr);
        if (c == kBadSocket) continue;
        HttpRequest rq;
        if (read_http_request(c, rq)) handle_http(host, c, rq);
        sock_close(c);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// v2pp root
// ---------------------------------------------------------------------------

// copy_path copies a file or directory tree, dereferencing
// symlinks so the assembled root is self-contained.
static void copy_path(const fs::path& src, const fs::path& dst) {
    std::error_code ec;
    auto st = fs::status(src, ec);  // follows symlinks
    if (ec) throw std::runtime_error("cannot stat: " + src.string());
    if (fs::is_directory(st)) {
        fs::create_directories(dst);
        for (auto& e : fs::directory_iterator(src))
            copy_path(e.path(), dst / e.path().filename());
        return;
    }
    if (!fs::is_regular_file(st)) return;  // sockets, devices, fifos: not assets, skip
    auto parent = dst.parent_path();
    if (!parent.empty()) fs::create_directories(parent);
    fs::copy_file(src, dst, fs::copy_options::overwrite_existing);
}

// locate_piece finds one asset piece under --from: either in the
// engine layout (<from>/host/<name>, <from>/wo-packs) or flat
// (<from>/<name>, or <from> itself when marker is present).
static bool locate_piece(const std::string& from, const std::string& name, const std::string& marker,
                         fs::path& found) {
    std::vector<fs::path> candidates;
    if (name == "wo-packs") {
        candidates = {fs::path(from) / "wo-packs", fs::path(from)};
    } else {
        candidates = {fs::path(from) / "host" / name, fs::path(from) / name};
    }
    for (auto& c : candidates) {
        std::error_code ec;
        if (!fs::is_directory(c, ec)) continue;
        if (marker.empty() || fs::exists(c / marker)) { found = c; return true; }
    }
    return false;
}

static int cmd_root(const std::vector<std::string>& argv) {
    CmdArgs a = parse_cmd_args(argv,
        {"from", "out", "voice-name", "ref-wav", "ref-text", "ref-lang"}, {});
    if (a.help) {
        std::cerr <<
            "usage: v2pp root --from ASSETS --out ROOT [--voice-name NAME --ref-wav ref.wav --ref-text \"...\"] [--ref-lang zh]\n";
        return 0;
    }
    std::string from = arg_str(a, "from", "");
    std::string out = arg_str(a, "out", "");
    std::string voice_name = arg_str(a, "voice-name", "");
    std::string ref_wav = arg_str(a, "ref-wav", "");
    std::string ref_text = arg_str(a, "ref-text", "");
    if (from.empty()) throw std::runtime_error("--from is required");
    if (out.empty()) throw std::runtime_error("--out is required");
    if (!voice_name.empty() && (ref_wav.empty() || ref_text.empty()))
        throw std::runtime_error("--voice-name needs --ref-wav and --ref-text");

    // Layout the engine reads, relative to the root:
    //   wo-packs/manifest.json (+ the .npz packs)
    //   host/packed_graphs/*.onnx (+ .json sidecars)
    //   host/data/                 (g2p frontend data)
    //   host/refpacks/index.json   (tag -> {"file": ...}), *.rpk packs
    //   host/refextract/           (runtime extraction assets, optional)
    //   work/wo_graphs/w4/t2s_encoder_fp32.onnx  (GPT encoder template;
    //     the only file read from work/ on this path - the other graph
    //     templates come from host/packed_graphs)
    struct Piece { const char* name; const char* marker; bool required; };
    const Piece pieces[] = {
        {"wo-packs", "manifest.json", true},
        {"packed_graphs", "", true},
        {"data", "", true},
        {"refpacks", "", false},
        {"refextract", "", false},
    };
    for (auto& p : pieces) {
        fs::path dst = fs::path(out) / p.name;
        if (std::string(p.name) != "wo-packs") dst = fs::path(out) / "host" / p.name;
        fs::path src;
        if (!locate_piece(from, p.name, p.marker, src)) {
            if (p.required)
                throw std::runtime_error(std::string("required asset piece \"") + p.name +
                                         "\" not found under " + from);
            std::cerr << "v2pp root: optional piece \"" << p.name << "\" not found, skipped\n";
            continue;
        }
        std::cerr << "v2pp root: " << src.string() << " -> " << dst.string() << "\n";
        try {
            copy_path(src, dst);
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string("copy ") + p.name + ": " + e.what());
        }
    }
    // The GPT encoder graph template: of the whole work/wo_graphs
    // tree (one ~840 MB directory per quantization variant) the
    // default path reads only the w4 encoder, so copy just it.
    fs::path enc_src;
    for (auto c : {fs::path(from) / "work" / "wo_graphs" / "w4" / "t2s_encoder_fp32.onnx",
                   fs::path(from) / "wo_graphs" / "w4" / "t2s_encoder_fp32.onnx"}) {
        if (fs::exists(c)) { enc_src = c; break; }
    }
    if (enc_src.empty())
        throw std::runtime_error("required asset piece \"work/wo_graphs/w4/t2s_encoder_fp32.onnx\" not found under " + from);
    fs::path enc_dst = fs::path(out) / "work" / "wo_graphs" / "w4" / "t2s_encoder_fp32.onnx";
    std::cerr << "v2pp root: " << enc_src.string() << " -> " << enc_dst.string() << "\n";
    try {
        copy_path(enc_src, enc_dst);
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("copy encoder template: ") + e.what());
    }
    // The engine parses host/refpacks/index.json at startup; make
    // sure it exists even when the assets carried no packs.
    fs::path refpacks_dir = fs::path(out) / "host" / "refpacks";
    fs::create_directories(refpacks_dir);
    fs::path index_path = refpacks_dir / "index.json";
    if (!fs::exists(index_path)) write_file(index_path.string(), (const uint8_t*)"{}\n", 3);
    printf("root assembled at %s\n", out.c_str());
    if (voice_name.empty()) return 0;

    // Register the voice: extract the reference tensors in-process
    // on the assembled root, store the pack as
    // host/refpacks/<hash>.rpk, then add the user-facing name for
    // the same file to index.json (the engine resolves tags
    // through index.json first, then rt_index.json). No synthesis
    // request is involved anywhere in this path.
    std::string lang = arg_str(a, "ref-lang", "zh");
    if (lang == "english") lang = "en";
    else if (lang == "chinese") lang = "zh";
    RefExtractor ext;
    {
        std::string err;
        if (!ext.init((fs::path(out) / "host" / "refextract").string(), err))
            throw std::runtime_error("refextract init: " + err);
    }
    std::string wav_abs = abs_path(ref_wav);
    auto tensors = ext.extract(wav_abs, ref_text, lang);
    auto wb = read_file(ref_wav);
    std::string hex = ref_content_hex(wb.data(), wb.size(), ref_text, lang);
    std::string pack_file = hex + ".rpk";
    write_rpk((refpacks_dir / pack_file).string(), tensors);

    Json index_doc = JsonParser(read_text(index_path.string())).parse();
    if (index_doc.type != Json::Obj)
        throw std::runtime_error("parse existing index.json: not a JSON object");
    Json entry;
    entry.type = Json::Obj;
    {
        Json f; f.type = Json::Str; f.str = pack_file;
        Json au; au.type = Json::Str; au.str = fs::path(ref_wav).filename().string();
        Json tx; tx.type = Json::Str; tx.str = ref_text;
        entry.obj["file"] = f;
        entry.obj["audio"] = au;
        entry.obj["text"] = tx;
    }
    index_doc.obj[voice_name] = entry;
    std::string out_json;
    json_write_indented(out_json, index_doc, 0);
    out_json += "\n";
    write_file(index_path.string(), (const uint8_t*)out_json.data(), out_json.size());
    printf("voice \"%s\" registered (pack %s)\n", voice_name.c_str(), pack_file.c_str());
    return 0;
}

// ---------------------------------------------------------------------------

static void usage() {
    std::cerr <<
        "v2pp - command line tool for the gptsovits-v2pp-cpu engine\n"
        "\n"
        "usage:\n"
        "  v2pp say   --root R --out out.wav [--voice <pack>] [--seed 42] [--greedy] <text>\n"
        "  v2pp say   --root R --out out.wav --ref-wav ref.wav --ref-text \"...\" [--ref-lang en] <text>\n"
        "  v2pp serve --root R [--addr :8080]\n"
        "  v2pp root  --from ASSETS --out ROOT [--voice-name NAME --ref-wav ref.wav --ref-text \"...\" [--ref-lang zh]]\n"
        "\n"
        "run \"v2pp <command> -h\" for a command's flags.\n";
}

int main(int argc, char** argv) {
    if (argc < 2) {
        usage();
        return 2;
    }
    std::string cmd = argv[1];
    std::vector<std::string> rest(argv + 2, argv + argc);
    try {
        if (cmd == "say") return cmd_say(rest);
        if (cmd == "serve") return cmd_serve(rest);
        if (cmd == "root") return cmd_root(rest);
        if (cmd == "-h" || cmd == "--help" || cmd == "help") {
            usage();
            return 0;
        }
        usage();
        std::cerr << "v2pp: unknown command \"" << cmd << "\"\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "v2pp: " << e.what() << "\n";
        return 1;
    }
}
