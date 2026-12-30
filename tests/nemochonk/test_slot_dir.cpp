// Project Maya - nemochonk
//
// MAYA_NC_SLOT_DIR: kept conversations as files of their own (none in RAM), taken back from them, limited by count,
// kept across starts, and a file of another key or damaged removed at the start.
#include "nc_backend.h"
#include "nc_convo.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

// extra bytes in each sequence state (a large, unaligned state crosses the direct-I/O chunks)
size_t  g_pad = 0;
uint8_t pad_byte(int64_t len, size_t i) {
    return (uint8_t) ((uint64_t) len * 131u + i * 31u + (i >> 12));
}

void check(bool cond, const char * msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        ++g_fail;
    }
}

struct mock_backend final : nc::backend {
    nc::backend_info info_{};
    int32_t          next_seq_ = 1;
    int32_t          next_rp_  = 1;
    std::map<int32_t, int64_t> seqs_;
    std::map<int32_t, int64_t> rps_;

    mock_backend() {
        info_.name       = "mock";
        info_.n_vocab    = 1024;
        info_.n_embd     = 64;
        info_.n_ctx      = 4096;
        info_.n_threads  = 2;
    }

    const nc::backend_info & info() const override { return info_; }
    nc::backend_memory       memory() const override { return {}; }
    nc::backend_counters     counters() const override { return {}; }

    int32_t seq_new() override {
        const int32_t id = next_seq_++;
        seqs_[id] = 0;
        return id;
    }
    void seq_free(int32_t seq) override { seqs_.erase(seq); }
    void seq_clear(int32_t seq) override { seqs_[seq] = 0; }
    void seq_copy(int32_t src, int32_t dst) override { seqs_[dst] = seqs_[src]; }
    int64_t seq_len(int32_t seq) const override {
        auto it = seqs_.find(seq);
        return it == seqs_.end() ? 0 : it->second;
    }

    nc::append_result append(int32_t seq, const nc::seq_input & in, const nc::append_options & opt) override {
        nc::append_result r{};
        const int64_t start = seqs_[seq];
        seqs_[seq] = start + in.n;
        r.n_done   = in.n;
        for (int64_t sp : opt.snap_at) {
            if (sp > start && sp <= start + in.n) {
                const int32_t rid = next_rp_++;
                rps_[rid] = sp;
                r.snaps.push_back(nc::restore_point{rid, sp, 1024});
            }
        }
        return r;
    }

    nc::restore_point rp_take(int32_t seq) override {
        const int32_t rid = next_rp_++;
        const int64_t pos = seqs_[seq];
        rps_[rid] = pos;
        return nc::restore_point{rid, pos, 1024};
    }
    void rp_free(int32_t rp) override { rps_.erase(rp); }
    void seq_restore(int32_t seq, int32_t rp) override { seqs_[seq] = rps_.at(rp); }

    bool state_io() const override { return true; }
    void seq_write(int32_t seq, std::vector<uint8_t> & out) const override {
        const int64_t len = seq_len(seq);
        out.resize(sizeof(int64_t) + g_pad);
        std::memcpy(out.data(), &len, sizeof(int64_t));
        for (size_t i = 0; i < g_pad; ++i) { out[sizeof(int64_t) + i] = pad_byte(len, i); }
    }
    void seq_read(int32_t seq, const uint8_t * data, size_t n) override {
        if (n != sizeof(int64_t) + g_pad) { throw nc::error("bad mock seq state"); }
        int64_t len = 0;
        std::memcpy(&len, data, sizeof(int64_t));
        for (size_t i = 0; i < g_pad; ++i) {
            if (data[sizeof(int64_t) + i] != pad_byte(len, i)) { throw nc::error("mock seq state bytes differ"); }
        }
        seqs_[seq] = len;
    }
    void rp_write(int32_t rp, std::vector<uint8_t> & out) const override {
        const int64_t pos = rps_.at(rp);
        out.resize(sizeof(int64_t));
        std::memcpy(out.data(), &pos, sizeof(int64_t));
    }
    nc::restore_point rp_read(const uint8_t * data, size_t n) override {
        if (n != sizeof(int64_t)) { throw nc::error("bad mock rp state"); }
        int64_t pos = 0;
        std::memcpy(&pos, data, sizeof(int64_t));
        const int32_t rid = next_rp_++;
        rps_[rid] = pos;
        return nc::restore_point{rid, pos, 1024};
    }
    uint64_t rp_bytes_at(int64_t) const override { return 1024; }
};


namespace fs = std::filesystem;

size_t slot_files(const fs::path & d) {
    size_t n = 0;
    for (const auto & e : fs::directory_iterator(d)) {
        const std::string name = e.path().filename().string();
        n += (name.rfind("nc-", 0) == 0 && name.size() > 5 && name.compare(name.size() - 5, 5, ".slot") == 0) ? 1 : 0;
    }
    return n;
}

// (files are written off the request path: wait for them first)
size_t settled_files(nc::convo & cv, const fs::path & d) {
    cv.settle();
    return slot_files(d);
}

int64_t run_turn(nc::convo & cv, mock_backend & be, const std::vector<int32_t> & ids) {
    std::vector<int64_t> snaps;
    const int64_t        reused = cv.prepare(ids, nc::convo_marks(), snaps, false, {});
    const int64_t        rem    = (int64_t) ids.size() - reused;
    if (rem > 0) {
        nc::seq_input      in{rem, ids.data() + reused, nullptr};
        nc::append_options ao{};
        for (int64_t sp : snaps) {
            if (sp > reused && sp <= (int64_t) ids.size()) { ao.snap_at.push_back(sp); }
        }
        const nc::append_result ar = be.append(cv.seq(), in, ao);
        cv.read(ids, reused, ar.n_done, ar.snaps);
    }
    return reused;
}

std::vector<int32_t> conv(int base, int n) {
    std::vector<int32_t> v((size_t) n);
    for (int i = 0; i < n; ++i) { v[(size_t) i] = base + i; }
    return v;
}

std::vector<int32_t> more(std::vector<int32_t> v, int extra) {
    for (int i = 0; i < extra; ++i) { v.push_back(9000 + i); }
    return v;
}

nc::convo_options opts(const fs::path & d, const std::string & key) {
    nc::convo_options o;
    o.points_max   = 8;
    o.points_bytes = 1024 * 1024;
    o.every        = 10;
    o.keep_max     = 5;
    o.keep_min     = 8;
    o.file         = (d / "unused.ncslots").string();
    o.key          = key;
    o.dir          = d.string();
    o.dir_floor    = 0;
    return o;
}

void test_slot_dir() {
    const fs::path d = fs::temp_directory_path() / "nc_test_slot_dir";
    fs::remove_all(d);
    fs::create_directories(d);
    const std::string key = "maya-nemochonk test|model|arch|kv q8";
    {
        mock_backend be;
        nc::convo    cv(be, opts(d, key), [](const std::string &) {});
        const auto   a = conv(1000, 40), b = conv(2000, 40);
        check(run_turn(cv, be, a) == 0, "A read from 0");
        check(run_turn(cv, be, b) == 0, "B read from 0");
        check(cv.kept() == 1 && settled_files(cv, d) == 1, "A set aside to one file");
        // the same turns with the kept ones in RAM: what is reused must not differ
        int64_t ram = -1;
        {
            mock_backend      be2;
            nc::convo_options o2 = opts(d, key);
            o2.dir.clear();
            o2.file.clear();
            nc::convo cv2(be2, o2, [](const std::string &) {});
            run_turn(cv2, be2, a);
            run_turn(cv2, be2, b);
            ram = run_turn(cv2, be2, more(a, 5));
        }
        const int64_t got = run_turn(cv, be, more(a, 5));
        std::cerr << "A back: dir " << got << ", RAM " << ram << "\n";
        check(got == ram && got >= 30, "A taken back from its file as from RAM");
        check(cv.kept() == 1 && settled_files(cv, d) == 1, "A's file gone, B's written");
        for (int k = 0; k < 6; ++k) {
            check(run_turn(cv, be, conv(3000 + 100 * k, 30)) == 0, "C.. read from 0");
        }
        check(cv.kept() == 5, "five kept (the cap)");
        check(settled_files(cv, d) == cv.kept(), "a file for each kept one and no more");
        cv.save();
        check(settled_files(cv, d) == 6, "save(): the live one joins the five");
    }
    {
        mock_backend be;
        nc::convo    cv(be, opts(d, key), [](const std::string &) {});
        cv.load();
        check(cv.kept() == 6, "a start finds all six");
        const int64_t r1 = run_turn(cv, be, more(conv(3500, 30), 3));
        const int64_t r2 = run_turn(cv, be, more(conv(3400, 30), 3));
        std::cerr << "after the start: " << r1 << ", " << r2 << "\n";
        check(r1 >= 30, "the last live one taken back after the start");
        check(r2 >= 30, "an older kept one taken back after the start");
        check(settled_files(cv, d) == cv.kept(), "files follow the kept list after the start");
    }
    {
        std::ofstream(d / "nc-1-1.slot", std::ios::binary) << "junk";
        std::ofstream(d / "nc-2-2.slot.tmp", std::ios::binary) << "cut";
        const size_t before = slot_files(d);
        mock_backend be;
        nc::convo    cv(be, opts(d, key), [](const std::string &) {});
        cv.load();
        check(cv.kept() == before - 1, "a damaged file is not kept");
        check(settled_files(cv, d) == before - 1 && !fs::exists(d / "nc-2-2.slot.tmp"), "damaged and cut-short files removed");
    }
    {
        mock_backend be;
        nc::convo    cv(be, opts(d, key + " other"), [](const std::string &) {});
        cv.load();
        check(cv.kept() == 0 && settled_files(cv, d) == 0, "another key's files removed");
    }
    fs::remove_all(d);
}

// a branch that differs only in its tail is not written; another conversation sharing the system prompt is
void test_slot_dir_tail() {
    const fs::path d = fs::temp_directory_path() / "nc_test_slot_dir_tail";
    fs::remove_all(d);
    fs::create_directories(d);
    mock_backend be;
    nc::convo    cv(be, opts(d, "k"), [](const std::string &) {});
    const auto   a = conv(1000, 100);
    run_turn(cv, be, a);
    std::vector<int32_t> a2(a.begin(), a.begin() + 85);  // the last 15 left out (the reasoning), a new turn after
    a2 = more(a2, 20);
    check(run_turn(cv, be, a2) >= 80, "the next turn reuses the shared part");
    check(cv.kept() == 0 && settled_files(cv, d) == 0, "a tail-only branch is not written");
    std::vector<int32_t> b(a2.begin(), a2.begin() + 10);  // the same system prompt, another conversation
    for (int i = 0; i < 90; ++i) { b.push_back(5000 + i); }
    run_turn(cv, be, b);
    check(cv.kept() == 1 && settled_files(cv, d) == 1, "another conversation sharing the system prompt is written");
    fs::remove_all(d);
}

// a state of ~40 MiB (not a multiple of 4 KiB) written and read back whole
void test_slot_dir_big() {
    const fs::path d = fs::temp_directory_path() / "nc_test_slot_dir_big";
    fs::remove_all(d);
    fs::create_directories(d);
    g_pad = ((size_t) 40 << 20) + 12345;
    {
        mock_backend be;
        nc::convo    cv(be, opts(d, "k"), [](const std::string &) {});
        const auto   a = conv(1000, 40), b = conv(2000, 40);
        run_turn(cv, be, a);
        run_turn(cv, be, b);
        check(cv.kept() == 1 && settled_files(cv, d) == 1, "a large state written");
        check(run_turn(cv, be, more(a, 5)) >= 30, "a large state read back byte for byte");
        // taken back at once, maybe before its write: from RAM or from the file, the same bytes
        run_turn(cv, be, more(b, 5));
        check(run_turn(cv, be, more(more(a, 5), 5)) >= 30, "a large state taken back at once");
        cv.settle();
    }
    g_pad = 0;
    fs::remove_all(d);
}

// MAYA_NC_SLOT_EVICT=cost: a long conversation outlives short ones that came after it (LRU would give it up first),
// until the floor its evictions raise passes its length
void test_slot_dir_evict_cost() {
    const fs::path d = fs::temp_directory_path() / "nc_test_slot_dir_evict";
    for (int mode = 0; mode < 2; ++mode) {
        fs::remove_all(d);
        fs::create_directories(d);
        nc::convo_options o = opts(d, "k");
        o.keep_max   = 2;
        o.evict_cost = mode == 1;
        mock_backend be;
        nc::convo    cv(be, o, [](const std::string & m) { if (std::getenv("NCDBG")) std::cerr << m << "\n"; });
        const auto   a = conv(1000, 300);
        run_turn(cv, be, a);
        for (int k = 0; k < 4; ++k) { run_turn(cv, be, conv(3000 + 100 * k, 40)); }   // four short ones after it
        check(cv.kept() == 2, "the cap holds");
        const int64_t back = run_turn(cv, be, more(a, 5));
        std::cerr << (mode ? "cost" : "lru") << ": the long one back with " << back << " reused\n";
        if (mode == 1) {
            check(back >= 290, "cost: the long conversation is still kept after four short ones");
        } else {
            check(back == 0, "lru: the long conversation was given up first");
        }
        check(settled_files(cv, d) == cv.kept(), "files follow the kept list");
        for (int k = 0; k < 12; ++k) { run_turn(cv, be, conv(5000 + 100 * k, 40)); }   // its credit runs out
        check(run_turn(cv, be, more(more(a, 5), 3)) == 0, "cost: a long one not used again is given up in the end");
    }
    fs::remove_all(d);
}

}  // namespace

int main() {
    test_slot_dir();
    test_slot_dir_tail();
    test_slot_dir_big();
    test_slot_dir_evict_cost();
    if (g_fail != 0) {
        std::cerr << g_fail << " check(s) FAILED\n";
        return 1;
    }
    std::cout << "nc_test_slot_dir: ALL PASS\n";
    return 0;
}
