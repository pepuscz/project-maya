// Project Maya - qwen4moe
//
// The conversation state of the protocol loop: see nc_convo.h. The file layout is docs/qwen4moe/STATE.md section 4.

#include "nc_convo.h"

#include <algorithm>
#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <system_error>
#include <utility>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#define NC_LIVE_MMAP 1
#endif

namespace nc {

namespace {

std::string fmt(const char * f, ...) {
    char    b[512];
    va_list ap;
    va_start(ap, f);
    const int n = std::vsnprintf(b, sizeof b, f, ap);
    va_end(ap);
    return n < 0 ? std::string() : std::string(b, (size_t) std::min<int>(n, (int) sizeof b - 1));
}

double mib(uint64_t b) {
    return (double) b / (1024.0 * 1024.0);
}

const char     FILE_MAGIC[4] = {'Q', '4', 'C', 'V'};
const uint32_t FILE_VERSION  = 1;
const char     LIVE_MAGIC[4] = {'N', 'C', 'L', 'V'};
const char     DIR_MAGIC[4]  = {'N', 'C', 'S', 'D'};
const uint32_t DIR_VERSION   = 1;
const uint32_t LIVE_VERSION  = 1;

// --- little-endian bytes ---------------------------------------------------------------------------------------
void put_u8(std::vector<uint8_t> & o, uint8_t v) {
    o.push_back(v);
}

void put_u32(std::vector<uint8_t> & o, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        o.push_back((uint8_t) (v >> (8 * i)));
    }
}

void put_u64(std::vector<uint8_t> & o, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        o.push_back((uint8_t) (v >> (8 * i)));
    }
}

void put_bytes(std::vector<uint8_t> & o, const std::vector<uint8_t> & b) {
    put_u64(o, (uint64_t) b.size());
    o.insert(o.end(), b.begin(), b.end());
}

// A reader that checks every length against the bytes left before it uses it.
struct reader {
    const uint8_t * p;
    size_t          left;

    void need(uint64_t n) const {
        if (n > (uint64_t) left) {
            throw error("cut short");
        }
    }
    uint8_t u8() {
        need(1);
        const uint8_t v = p[0];
        ++p;
        --left;
        return v;
    }
    uint32_t u32() {
        need(4);
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            v |= (uint32_t) p[i] << (8 * i);
        }
        p += 4;
        left -= 4;
        return v;
    }
    uint64_t u64() {
        need(8);
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) {
            v |= (uint64_t) p[i] << (8 * i);
        }
        p += 8;
        left -= 8;
        return v;
    }
    // n bytes in place
    const uint8_t * take(uint64_t n) {
        need(n);
        const uint8_t * at = p;
        p += n;
        left -= (size_t) n;
        return at;
    }
};

}  // namespace

uint32_t crc32_of(const uint8_t * data, size_t n, uint32_t crc) {
    static uint32_t table[256];
    static bool     made = [] {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            }
            table[i] = c;
        }
        return true;
    }();
    (void) made;
    crc = ~crc;
    for (size_t i = 0; i < n; ++i) {
        crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
}

struct convo::impl {
    struct point {
        int32_t  id    = -1;
        int64_t  pos   = 0;
        uint64_t used  = 0;
        uint64_t bytes = 0;
        bool     root  = false;
        bool     prot  = false;  // the current prompt's len - 1 or last-turn point: given up just before the root
    };
    struct kept_point {
        int64_t              pos  = 0;
        bool                 root = false;
        std::vector<uint8_t> bytes;
        uint64_t             len  = 0;  // (in a file: the bytes' length, the bytes themselves not in RAM)
    };
    // MAYA_NC_SLOT_DIR: one conversation's file, written by the writer thread after the request that set it aside
    // goes on (its bytes are in RAM only until the file is written)
    struct dir_job {
        std::string                       path;
        std::vector<uint8_t>              head, state;
        std::vector<std::vector<uint8_t>> pts;
        uint64_t                          total  = 0;
        int                               st     = 0;  // 0 waiting, 1 being written, 2 written (or failed), 3 not wanted
        bool                              ok     = false;
        double                            ms     = 0;
    };

    struct kept_conv {
        std::vector<int32_t>      hist;
        std::vector<picture_mark> pics;
        std::vector<uint8_t>      state;
        std::vector<kept_point>   pts;
        uint64_t                  used   = 0;
        double                    gd     = 0;      // MAYA_NC_SLOT_EVICT=cost: its credit (the floor when used + its length)
        bool                      pinned = false;
        std::string               file;            // MAYA_NC_SLOT_DIR: its file (state and points there, not in RAM)
        uint64_t                  disk      = 0;   // that file's length
        uint64_t                  state_len = 0;   // (in a file: the state's length)
        uint64_t                  stamp     = 0;   // when it was set aside (wall clock, ns): the order across starts
        std::shared_ptr<dir_job>  job;             // its file's write, until reap() sees it done

        uint64_t bytes() const {
            if (!file.empty()) {
                return disk;
            }
            uint64_t b = state.size() + hist.size() * sizeof(int32_t);
            for (const kept_point & k : pts) {
                b += k.bytes.size();
            }
            return b;
        }
    };

    backend &     be;
    convo_options o;
    log_fn        log;
    bool          io       = false;
    uint64_t      fallback = 1;  // a point's size when the backend does not say

    int32_t                   seq = -1;
    std::vector<int32_t>      live;
    std::vector<picture_mark> live_pics;
    std::vector<picture_mark> pending_pics;
    std::vector<point>        pts;
    uint64_t             pts_bytes = 0;
    uint64_t             tick      = 0;
    bool                 pinned    = false;
    int64_t              written_n = 0;
    std::vector<int64_t> plan_roots;  // the root points planned for the read in flight
    std::vector<int64_t> plan_prot;   // its len - 1 and last-turn points

    std::vector<kept_conv> kept;
    uint64_t               kept_b = 0;   // what they hold: in RAM, or in their files with MAYA_NC_SLOT_DIR
    // MAYA_NC_SLOT_EVICT=cost (GreedyDual-Size): a kept conversation's credit is this floor when it was last used plus
    // its length (what reading it again costs); the lowest credit is given up first and its credit becomes the floor
    double                 gd_floor = 0;
    uint32_t               dir_serial = 0;
    // the writer thread (MAYA_NC_SLOT_DIR): files are written off the request path
    std::mutex                           wm;
    std::condition_variable              wcv;
    std::deque<std::shared_ptr<dir_job>> wq;
    std::thread                          wt;
    bool                                 wstop = false;
    bool                                 wbusy = false;
    // the steering setting the live and kept conversations were read with (set_steer); 0 = none
    uint32_t steer_key  = 0;
    bool     steer_seen = false;

    impl(backend & b, const convo_options & opt, log_fn l) : be(b), o(opt), log(std::move(l)) {
        io       = be.state_io();
        fallback = std::max<uint64_t>(1, be.memory().state_per_seq);
    }

    ~impl() {
        if (wt.joinable()) {
            {
                std::lock_guard<std::mutex> lk(wm);
                wstop = true;
            }
            wcv.notify_all();
            wt.join();
        }
    }

    void say(const std::string & s) {
        if (log) {
            log(s);
        }
    }

    int32_t get_seq() {
        if (seq < 0) {
            seq = be.seq_new();
            live.clear();
        }
        return seq;
    }

    // --- restore points ----------------------------------------------------------------------------------------
    bool points_on() const { return o.points_max > 0 && o.points_bytes > 0; }

    uint64_t cost_at(int64_t pos) const {
        const uint64_t b = be.rp_bytes_at(pos);
        return b > 0 ? b : fallback;
    }

    void free_point(size_t i) {
        const int32_t id = pts[i].id;
        pts_bytes -= std::min(pts_bytes, pts[i].bytes);
        pts.erase(pts.begin() + (ptrdiff_t) i);
        be.rp_free(id);
    }

    void free_above(int64_t p) {
        for (size_t i = 0; i < pts.size();) {
            if (pts[i].pos > p) {
                free_point(i);
            } else {
                ++i;
            }
        }
    }

    void free_all_points() {
        try {
            free_above(-1);
        } catch (...) {
            pts.clear();
            pts_bytes = 0;
        }
    }

    // gives up the least recently used point: the current prompt's len - 1 and last-turn points only when no other
    // is left, a root one after them; passes < 3 stops earlier (1: neither, 2: no root); false: none left
    bool evict_one(size_t keep = SIZE_MAX, int passes = 3) {
        size_t lru = SIZE_MAX;
        for (int pass = 0; pass < passes && lru == SIZE_MAX; ++pass) {
            for (size_t i = 0; i < pts.size(); ++i) {
                if (i == keep || (pass < 2 && pts[i].root) || (pass == 0 && pts[i].prot)) {
                    continue;
                }
                if (lru == SIZE_MAX || pts[i].used < pts[lru].used) {
                    lru = i;
                }
            }
        }
        if (lru == SIZE_MAX) {
            return false;
        }
        free_point(lru);
        return true;
    }

    bool over(size_t n_more, uint64_t b_more) const {
        return pts.size() + n_more > (size_t) std::max(0, o.points_max) || b_more > o.points_bytes ||
               pts_bytes > o.points_bytes - b_more;
    }

    // Room for n_more points holding b_more bytes, by giving up points; false when even none left is not enough.
    bool make_room(size_t n_more, uint64_t b_more, int passes = 3) {
        while (over(n_more, b_more)) {
            if (!evict_one(SIZE_MAX, passes)) {
                return false;
            }
        }
        return true;
    }

    // Keeps a point the backend took (room was made for it); a backend that says more than it planned is held to the
    // budget at once, the new point given up last.
    void add_point(const restore_point & rp, bool root, bool prot = false, int passes = 3) {
        for (size_t i = 0; i < pts.size(); ++i) {
            if (pts[i].pos == rp.pos) {  // (a newer copy of the same state)
                free_point(i);
                break;
            }
        }
        const uint64_t bytes = rp.bytes > 0 ? rp.bytes : fallback;
        if (!points_on() || bytes > o.points_bytes) {
            be.rp_free(rp.id);
            return;
        }
        pts.push_back(point{rp.id, rp.pos, ++tick, bytes, root, prot});
        pts_bytes += bytes;
        while (over(0, 0) && evict_one(pts.size() - 1, passes)) {
        }
        if (over(0, 0)) {
            free_point(pts.size() - 1);
        }
    }

    // takes a point at the live sequence's length, room made first (by the points evict_one's passes may give up)
    void take_here(bool root, bool prot = false, int passes = 3) {
        const int64_t  len  = (int64_t) live.size();
        const uint64_t cost = cost_at(len);
        if (!points_on() || len <= 0 || cost > o.points_bytes) {
            return;
        }
        for (size_t i = 0; i < pts.size(); ++i) {
            if (pts[i].pos == len) {  // the same state: freed before its replacement is taken
                free_point(i);
                break;
            }
        }
        if (!make_room(1, cost, passes)) {
            return;
        }
        add_point(be.rp_take(get_seq()), root, prot, passes);
    }

    static std::vector<picture_mark> filter_pics_before(const std::vector<picture_mark> & pics, int64_t len) {
        std::vector<picture_mark> out;
        for (const picture_mark & p : pics) {
            if (p.start < len) {
                out.push_back(p);
            }
        }
        return out;
    }

    // --- where a prompt can go on from -------------------------------------------------------------------------
    // the longest usable prefix of ids (shorter than ids, and not past reuse_cap) that a history and its points reach;
    // *at_point: the position of the point used (-1: the history goes on as it is)
    static int64_t reach(const std::vector<int32_t> & hist, const std::vector<int64_t> & positions,
                         const std::vector<int32_t> & ids, int64_t * at_point, int64_t reuse_cap = INT64_MAX) {
        const int64_t n   = (int64_t) ids.size();
        const int64_t cap = std::max<int64_t>(0, std::min<int64_t>(reuse_cap, n));
        const int64_t m   = std::min<int64_t>((int64_t) hist.size(), cap);
        int64_t       lcp = 0;
        while (lcp < m && hist[(size_t) lcp] == ids[(size_t) lcp]) {
            ++lcp;
        }
        *at_point = -1;
        if (lcp == (int64_t) hist.size() && lcp < n) {
            return lcp;
        }
        int64_t best = -1;
        for (int64_t p : positions) {
            if (p <= lcp && p < n && p > best) {
                best = p;
            }
        }
        if (best >= 0) {
            *at_point = best;
            return best;
        }
        return 0;
    }

    std::vector<int64_t> live_positions() const {
        std::vector<int64_t> v;
        for (const point & p : pts) {
            v.push_back(p.pos);
        }
        return v;
    }

    static std::vector<int64_t> kept_positions(const kept_conv & c) {
        std::vector<int64_t> v;
        for (const kept_point & p : c.pts) {
            v.push_back(p.pos);
        }
        return v;
    }

    // --- kept conversations as files (MAYA_NC_SLOT_DIR) ---------------------------------------------------------
    // nc-<stamp>-<n>.slot: NCSD | version | key | stamp | pinned | history | pictures | points (pos, root, length) |
    // the state's length | CRC-32 of all before it; then the state's bytes and the points' bytes, in that order
    static uint64_t wall_ns() {
        return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::system_clock::now().time_since_epoch())
            .count();
    }

    std::vector<uint8_t> dir_head(const kept_conv & c) const {
        std::vector<uint8_t> h;
        h.insert(h.end(), DIR_MAGIC, DIR_MAGIC + 4);
        put_u32(h, DIR_VERSION);
        put_u32(h, (uint32_t) o.key.size());
        h.insert(h.end(), o.key.begin(), o.key.end());
        put_u64(h, c.stamp);
        put_u8(h, c.pinned ? 1 : 0);
        put_u64(h, (uint64_t) c.hist.size());
        for (int32_t t : c.hist) {
            put_u32(h, (uint32_t) t);
        }
        put_u32(h, (uint32_t) c.pics.size());
        for (const picture_mark & m : c.pics) {
            put_u64(h, (uint64_t) m.start);
            put_u64(h, m.digest);
            put_u64(h, (uint64_t) m.span_len);
        }
        put_u32(h, (uint32_t) c.pts.size());
        for (const kept_point & k : c.pts) {
            put_u64(h, (uint64_t) k.pos);
            put_u8(h, k.root ? 1 : 0);
            put_u64(h, (uint64_t) k.bytes.size());
        }
        put_u64(h, (uint64_t) c.state.size());
        put_u32(h, crc32_of(h.data(), h.size()));
        return h;
    }

    // Writes c (its bytes in RAM) to a file of its own in the directory; on success its bytes leave RAM. false:
    // nothing written (said why).
    bool spill(kept_conv & c) {
        namespace fs = std::filesystem;
        std::error_code ec;
        const fs::path  d = fs::u8path(o.dir);
        fs::create_directories(d, ec);
        c.stamp                    = wall_ns();
        const std::vector<uint8_t> h = dir_head(c);
        uint64_t total = h.size() + c.state.size();
        for (const kept_point & k : c.pts) {
            total += k.bytes.size();
        }
        const fs::space_info sp = fs::space(d, ec);
        const uint64_t       due = pending_bytes();  // (files not written yet)
        if (ec || sp.available < total + due || sp.available - total - due < o.dir_floor) {
            say(fmt("maya-nemochonk: slots: a conversation of %zu tokens (%.1f MiB) is not kept: ", c.hist.size(),
                    mib(total)) +
                o.dir + fmt(" would keep less than %.0f MiB free", mib(o.dir_floor)));
            return false;
        }
        const fs::path p =
            d / fmt("nc-%020llu-%u.slot", (unsigned long long) c.stamp, (unsigned) (++dir_serial));
        auto j   = std::make_shared<dir_job>();
        j->path  = p.string();
        j->head  = std::move(h);
        j->total = total;
        c.state_len = c.state.size();
        j->state    = std::move(c.state);
        std::vector<uint8_t>().swap(c.state);
        for (kept_point & k : c.pts) {
            k.len = k.bytes.size();
            j->pts.push_back(std::move(k.bytes));
            std::vector<uint8_t>().swap(k.bytes);
        }
        c.file = j->path;
        c.disk = total;
        c.job  = j;
        {
            std::lock_guard<std::mutex> lk(wm);
            if (!wt.joinable()) {
                wt = std::thread([this] { writer_loop(); });
            }
            wq.push_back(j);
        }
        wcv.notify_all();
        return true;
    }

    // the bytes of files queued or being written
    uint64_t pending_bytes() {
        std::lock_guard<std::mutex> lk(wm);
        uint64_t b = 0;
        for (const kept_conv & c : kept) {
            b += c.job && c.job->st < 2 ? c.job->total : 0;
        }
        return b;
    }

    // Writes j's file: through, then out of the page cache (the cached experts stay where they are). No log here
    // (another thread): reap() says how it went.
    // Direct I/O (Linux O_DIRECT) through an aligned bounce buffer: a slot file never passes the page cache, so
    // writing or reading one evicts none of the cached experts (a buffered 150-400 MiB write did). Elsewhere, or
    // where the file system refuses it, plain I/O.
    static constexpr size_t DIO_ALIGN = 4096;
    static constexpr size_t DIO_CHUNK = (size_t) 16 << 20;

    struct dio_buf {
        uint8_t * p = nullptr;
        dio_buf() {
            void * q = nullptr;
            if (::posix_memalign(&q, DIO_ALIGN, DIO_CHUNK) == 0) {
                p = (uint8_t *) q;
            }
        }
        ~dio_buf() { std::free(p); }
        dio_buf(const dio_buf &)             = delete;
        dio_buf & operator=(const dio_buf &) = delete;
    };

    static bool pwrite_all(int fd, const uint8_t * b, size_t n, uint64_t off) {
        while (n > 0) {
            const ssize_t w = ::pwrite(fd, b, std::min<size_t>(n, (size_t) 1 << 30), (off_t) off);
            if (w < 0 && errno == EINTR) {
                continue;
            }
            if (w <= 0) {
                return false;
            }
            b += w;
            n -= (size_t) w;
            off += (uint64_t) w;
        }
        return true;
    }

    // Writes j's file: direct (aligned part) + buffered (the last < 4 KiB), synced, then the little that was cached
    // dropped. No log here (another thread): reap() says how it went.
    static bool write_file(const dir_job & j) {
        namespace fs = std::filesystem;
        std::error_code ec;
        const fs::path  p = fs::u8path(j.path);
        fs::path        tmp = p;
        tmp += ".tmp";
        const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
        bool      ok = fd >= 0;
        int       fdd = -1;
        dio_buf   buf;
#if defined(__linux__)
        if (ok && buf.p) {
            fdd = ::open(tmp.c_str(), O_WRONLY | O_CLOEXEC | O_DIRECT);
        }
#endif
        uint64_t off  = 0;   // file offset of buf[0]
        size_t   fill = 0;
        const auto put = [&](const uint8_t * b, size_t n) {
            if (fdd < 0) {
                ok = ok && pwrite_all(fd, b, n, off);
                off += n;
                return;
            }
            while (ok && n > 0) {
                const size_t c = std::min(n, DIO_CHUNK - fill);
                std::memcpy(buf.p + fill, b, c);
                fill += c;
                b += c;
                n -= c;
                if (fill == DIO_CHUNK) {
                    ok   = pwrite_all(fdd, buf.p, fill, off);
                    off += fill;
                    fill = 0;
                }
            }
        };
        put(j.head.data(), j.head.size());
        put(j.state.data(), j.state.size());
        for (const std::vector<uint8_t> & b : j.pts) {
            put(b.data(), b.size());
        }
        if (ok && fdd >= 0 && fill > 0) {
            const size_t a = fill & ~(DIO_ALIGN - 1);
            ok = (a == 0 || pwrite_all(fdd, buf.p, a, off)) && pwrite_all(fd, buf.p + a, fill - a, off + a);
        }
        if (fdd >= 0) {
            ::close(fdd);
        }
        if (fd >= 0) {
#if defined(__linux__)
            ok = ok && ::fdatasync(fd) == 0;
            ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#else
            ok = ok && ::fsync(fd) == 0;
#endif
            ok = (::close(fd) == 0) && ok;
        }
        if (ok) {
            fs::rename(tmp, p, ec);
            ok = !ec;
        }
        if (!ok) {
            std::error_code ec2;
            fs::remove(tmp, ec2);
        }
        return ok;
    }

    // Reads [off, off + total of dst) of the file at path into the dst pieces in order: direct where it can.
    static bool read_into(const std::string & path, uint64_t off, const std::vector<std::pair<uint8_t *, size_t>> & dst) {
        uint64_t total = 0;
        for (const auto & d : dst) {
            total += d.second;
        }
        size_t   di = 0, dpos = 0;
        const auto take = [&](const uint8_t * b, size_t n) {  // hands n bytes on to the pieces
            while (n > 0 && di < dst.size()) {
                const size_t c = std::min(n, dst[di].second - dpos);
                std::memcpy(dst[di].first + dpos, b, c);
                b += c;
                n -= c;
                dpos += c;
                if (dpos == dst[di].second) {
                    ++di;
                    dpos = 0;
                }
            }
        };
        while (di < dst.size() && dst[di].second == 0) {
            ++di;
        }
        dio_buf buf;
        int     fd = -1;
#if defined(__linux__)
        if (buf.p) {
            fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
        }
#endif
        if (fd < 0) {  // plain reads
            fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd < 0) {
                return false;
            }
            std::vector<uint8_t> tmpb(std::min<uint64_t>(total, DIO_CHUNK));
            uint64_t at = off, left = total;
            while (left > 0) {
                const ssize_t r = ::pread(fd, tmpb.data(), (size_t) std::min<uint64_t>(left, tmpb.size()), (off_t) at);
                if (r < 0 && errno == EINTR) {
                    continue;
                }
                if (r <= 0) {
                    ::close(fd);
                    return false;
                }
                take(tmpb.data(), (size_t) r);
                at += (uint64_t) r;
                left -= (uint64_t) r;
            }
            ::close(fd);
            return true;
        }
        uint64_t at   = off & ~(uint64_t) (DIO_ALIGN - 1);
        size_t   skip = (size_t) (off - at);
        uint64_t left = total;
        while (left > 0) {
            const ssize_t r = ::pread(fd, buf.p, DIO_CHUNK, (off_t) at);
            if (r < 0 && errno == EINTR) {
                continue;
            }
            if (r <= 0 || (size_t) r <= skip) {
                ::close(fd);
                return false;
            }
            const size_t n = (size_t) std::min<uint64_t>(left, (uint64_t) r - skip);
            take(buf.p + skip, n);
            left -= n;
            at += (uint64_t) r;
            skip = 0;
        }
        ::close(fd);
        return true;
    }

    void writer_loop() {
        std::unique_lock<std::mutex> lk(wm);
        for (;;) {
            wcv.wait(lk, [&] { return wstop || !wq.empty(); });
            if (wq.empty()) {
                return;  // (stopped, nothing left)
            }
            std::shared_ptr<dir_job> j = wq.front();
            wq.pop_front();
            if (j->st == 3) {
                wcv.notify_all();
                continue;
            }
            j->st = 1;
            wbusy = true;
            lk.unlock();
            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = write_file(*j);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::vector<uint8_t>().swap(j->head);  // (its bytes leave RAM)
            std::vector<uint8_t>().swap(j->state);
            std::vector<std::vector<uint8_t>>().swap(j->pts);
            lk.lock();
            j->ok = ok;
            j->ms = ms;
            j->st = 2;
            wbusy = false;
            wcv.notify_all();
        }
    }

    // Waits until every queued file is written (QUIT, tests).
    void writer_drain() {
        std::unique_lock<std::mutex> lk(wm);
        wcv.wait(lk, [&] { return wq.empty() && !wbusy; });
    }

    // c's file write settled: true = it was not begun, its bytes are back in c (no file); false = written (c.job
    // gone). Throws if the write failed.
    bool job_settle(kept_conv & c) {
        if (!c.job) {
            return false;
        }
        std::shared_ptr<dir_job> j = c.job;
        std::unique_lock<std::mutex> lk(wm);
        if (j->st == 0) {
            j->st   = 3;
            c.state = std::move(j->state);
            for (size_t i = 0; i < c.pts.size() && i < j->pts.size(); ++i) {
                c.pts[i].bytes = std::move(j->pts[i]);
            }
            lk.unlock();
            c.file.clear();
            c.disk = 0;
            c.job.reset();
            return true;
        }
        wcv.wait(lk, [&] { return j->st >= 2; });
        const bool   ok = j->ok;
        const double ms = j->ms;
        lk.unlock();
        c.job.reset();
        if (!ok) {
            throw error("its file could not be written: " + c.file);
        }
        say(fmt("maya-nemochonk: slots: wrote a conversation of %zu tokens (%.1f MiB) to its file in %.0f ms (in the "
                "background)", c.hist.size(), mib(c.disk), ms));
        return false;
    }

    // Says how the finished writes went; a failed one's conversation is given up.
    void reap() {
        for (size_t i = 0; i < kept.size();) {
            kept_conv & c = kept[i];
            if (c.job) {
                int st;
                {
                    std::lock_guard<std::mutex> lk(wm);
                    st = c.job->st;
                }
                if (st == 2) {
                    try {
                        job_settle(c);
                    } catch (const std::exception & e) {
                        say(std::string("maya-nemochonk: slots: a kept conversation is given up: ") + e.what());
                        kept_erase(i);
                        continue;
                    }
                }
            }
            ++i;
        }
    }

    // Reads a slot file's head into c (history, pictures, the points' positions and lengths, the state's length)
    // and leaves f at the state's bytes. Throws.
    void dir_read_head(std::ifstream & f, uint64_t size, kept_conv & c) const {
        std::vector<uint8_t> buf((size_t) std::min<uint64_t>(size, (uint64_t) 64 << 20));
        f.read((char *) buf.data(), (std::streamsize) buf.size());
        if (!f) {
            throw error("its head could not be read");
        }
        reader r{buf.data(), buf.size()};
        if (std::memcmp(r.take(4), DIR_MAGIC, 4) != 0) {
            throw error("not a kept conversation's file");
        }
        if (r.u32() != DIR_VERSION) {
            throw error("another version of the layout");
        }
        const uint32_t  kl = r.u32();
        const uint8_t * kp = r.take(kl);
        if (std::string((const char *) kp, kl) != o.key) {
            throw error("another model's, engine's or settings'");
        }
        c.stamp           = r.u64();
        c.pinned          = r.u8() != 0;
        const uint64_t nh = r.u64();
        if (nh == 0 || nh > (uint64_t) r.left / 4) {
            throw error("a history of a wrong length");
        }
        c.hist.resize((size_t) nh);
        for (auto & t : c.hist) {
            t = (int32_t) r.u32();
        }
        const uint32_t npic = r.u32();
        if (npic > (uint64_t) r.left / 24) {
            throw error("too many pictures");
        }
        c.pics.resize(npic);
        for (picture_mark & m : c.pics) {
            m.start    = (int64_t) r.u64();
            m.digest   = r.u64();
            m.span_len = (int64_t) r.u64();
        }
        const uint32_t np = r.u32();
        if (np > (uint32_t) std::max(0, o.points_max) + 64u) {
            throw error("too many restore points");
        }
        uint64_t body = 0;
        c.pts.clear();
        for (uint32_t i = 0; i < np; ++i) {
            kept_point k;
            k.pos  = (int64_t) r.u64();
            k.root = r.u8() != 0;
            k.len  = r.u64();
            if (k.pos <= 0 || k.pos > (int64_t) nh) {
                throw error("a restore point past its conversation");
            }
            if (k.len > size || body > size - k.len) {
                throw error("its points are longer than the file");
            }
            body += k.len;
            c.pts.push_back(std::move(k));
        }
        c.state_len    = r.u64();
        const size_t hn = (size_t) (r.p - buf.data());
        if (r.u32() != crc32_of(buf.data(), hn)) {
            throw error("its head is damaged");
        }
        const uint64_t head = (uint64_t) hn + 4;
        if (c.state_len > size || body > size - c.state_len || head != size - c.state_len - body) {
            throw error("its length differs from its head");
        }
        f.clear();
        f.seekg((std::streamoff) head);
        c.disk = size;
    }

    // c's bytes back from its file into RAM; the file is removed (read or not). Throws.
    void unspill(kept_conv & c) {
        namespace fs = std::filesystem;
        const auto     t0 = std::chrono::steady_clock::now();
        if (job_settle(c)) {
            say(fmt("maya-nemochonk: slots: took back a conversation of %zu tokens before its file was written",
                    c.hist.size()));
            return;
        }
        const fs::path p  = fs::u8path(c.file);
        struct remove_at_end {
            const fs::path & p;
            ~remove_at_end() {
                std::error_code ec;
                fs::remove(p, ec);
            }
        } rm{ p };
        std::error_code ec;
        const uintmax_t size = fs::file_size(p, ec);
        if (ec) {
            throw error("its file is gone: " + c.file);
        }
        std::ifstream f(p, std::ios::binary);
        if (!f) {
            throw error("its file could not be opened: " + c.file);
        }
        kept_conv d;
        dir_read_head(f, (uint64_t) size, d);
        if (d.hist != c.hist) {
            throw error("its file holds another conversation");
        }
        const uint64_t body_at = (uint64_t) f.tellg();
        f.close();
        c.state.resize((size_t) d.state_len);
        c.pts = std::move(d.pts);
        std::vector<std::pair<uint8_t *, size_t>> dst{ { c.state.data(), c.state.size() } };
        for (kept_point & k : c.pts) {
            k.bytes.resize((size_t) k.len);
            dst.emplace_back(k.bytes.data(), k.bytes.size());
        }
        if (!read_into(c.file, body_at, dst)) {
            throw error("its file could not be read: " + c.file);
        }
#if defined(__linux__)
        if (const int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC); fd >= 0) {  // (out of the page cache, as written)
            ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            ::close(fd);
        }
#endif
        say(fmt("maya-nemochonk: slots: read a conversation of %zu tokens (%.1f MiB) from its file in %.0f ms",
                c.hist.size(), mib((uint64_t) size),
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()));
        c.file.clear();
        c.disk = 0;
    }

    // At the start: the directory's files become the kept conversations (their bytes stay in the files; the
    // backend checks them when one is taken back). A file of another key, damaged or cut short is removed.
    void dir_load() {
        namespace fs = std::filesystem;
        std::error_code ec;
        const fs::path  d = fs::u8path(o.dir);
        fs::create_directories(d, ec);
        std::vector<fs::path> paths;
        for (fs::directory_iterator it(d, ec), end; !ec && it != end; it.increment(ec)) {
            paths.push_back(it->path());
        }
        std::vector<kept_conv> got;
        size_t                 refused = 0;
        for (const fs::path & p : paths) {
            const std::string name = p.filename().string();
            const auto ends = [&](const char * x) {
                const size_t n = std::strlen(x);
                return name.size() >= n && name.compare(name.size() - n, n, x) == 0;
            };
            if (name.rfind("nc-", 0) != 0) {
                continue;
            }
            std::error_code ec2;
            if (ends(".tmp")) {
                fs::remove(p, ec2);  // a write cut short
                continue;
            }
            if (!ends(".slot")) {
                continue;
            }
            kept_conv c;
            try {
                const uintmax_t size = fs::file_size(p, ec2);
                if (ec2) {
                    throw error("its size is unknown");
                }
                std::ifstream f(p, std::ios::binary);
                if (!f) {
                    throw error("it could not be opened");
                }
                dir_read_head(f, (uint64_t) size, c);
                c.file = p.string();
            } catch (const std::exception & e) {
                ++refused;
                say("maya-nemochonk: slots: " + p.string() + " is not read (removed): " + e.what());
                fs::remove(p, ec2);
                continue;
            }
            got.push_back(std::move(c));
        }
        std::sort(got.begin(), got.end(), [](const kept_conv & a, const kept_conv & b) { return a.stamp < b.stamp; });
        for (kept_conv & c : got) {
            c.used   = ++tick;
            c.gd  = gd_floor + (double) c.hist.size();
            c.pinned = false;
            kept_b += c.bytes();
            kept.push_back(std::move(c));
        }
        kept_limit(SIZE_MAX, 2);  // (the live conversation save() wrote is one of them)
        live.clear();
        say(fmt("maya-nemochonk: slots: %zu kept conversation%s (%.1f MiB) in ", kept.size(),
                kept.size() == 1 ? "" : "s", mib(kept_b)) +
            o.dir + (refused ? fmt(" (%zu refused)", refused) : std::string()));
    }

    // --- conversations set aside -------------------------------------------------------------------------------
    void kept_erase(size_t i) {
        if (kept[i].job) {
            std::shared_ptr<dir_job> j = kept[i].job;
            std::unique_lock<std::mutex> lk(wm);
            if (j->st == 0) {
                j->st = 3;
                std::vector<uint8_t>().swap(j->state);
                std::vector<std::vector<uint8_t>>().swap(j->pts);
            } else {
                wcv.wait(lk, [&] { return j->st >= 2; });
            }
            lk.unlock();
            kept_b -= std::min(kept_b, kept[i].bytes());
            kept[i].job.reset();
            std::error_code ec;
            std::filesystem::remove(std::filesystem::u8path(kept[i].file), ec);
            kept.erase(kept.begin() + (ptrdiff_t) i);
            return;
        }
        if (!kept[i].file.empty()) {
            std::error_code ec;
            std::filesystem::remove(std::filesystem::u8path(kept[i].file), ec);
        }
        kept_b -= std::min(kept_b, kept[i].bytes());
        kept.erase(kept.begin() + (ptrdiff_t) i);
    }

    // the limits: keep_max unpinned ones (and one pinned beyond), keep_bytes (one is kept even when it alone is
    // over); the least recently used given up first, the pinned ones last, never `newest`
    // (extra: more allowed, as when the file is read: save() writes the live conversation and a pinned one too)
    void kept_limit(size_t newest, size_t extra = 0) {
        const size_t   cap    = (size_t) std::max(0, o.keep_max) + extra;
        const uint64_t budget = o.dir.empty() ? o.keep_bytes : o.dir_bytes;
        for (;;) {
            size_t unpinned = 0;
            for (const kept_conv & c : kept) {
                unpinned += c.pinned ? 0 : 1;
            }
            const bool too_many = unpinned > cap || kept.size() > cap + 1;
            const bool too_big  = kept_b > budget && kept.size() > 1;
            if (!too_many && !too_big) {
                return;
            }
            // the victim: the least recently used, or (MAYA_NC_SLOT_EVICT=cost) the lowest credit, the older first
            auto before = [&](size_t a, size_t b) {
                if (o.evict_cost && kept[a].gd != kept[b].gd) {
                    return kept[a].gd < kept[b].gd;
                }
                return kept[a].used < kept[b].used;
            };
            size_t lru = SIZE_MAX;
            for (int pass = 0; pass < 2 && lru == SIZE_MAX; ++pass) {
                for (size_t i = 0; i < kept.size(); ++i) {
                    if (i == newest || (pass == 0 && kept[i].pinned)) {
                        continue;
                    }
                    if (lru == SIZE_MAX || before(i, lru)) {
                        lru = i;
                    }
                }
            }
            if (lru == SIZE_MAX) {
                if (newest < kept.size() && kept.size() == 1 && too_many) {
                    kept_erase(newest);  // (keep_max 0 and not pinned)
                }
                return;
            }
            say(fmt("maya-nemochonk: slots: gave up a kept conversation of %zu tokens (%.1f MiB; %s)",
                    kept[lru].hist.size(), mib(kept[lru].bytes()),
                    o.evict_cost ? "the cheapest to read again for its age" : "the least recently used"));
            if (o.evict_cost) {
                gd_floor = std::max(gd_floor, kept[lru].gd);
            }
            kept_erase(lru);
            if (newest != SIZE_MAX && lru < newest) {
                --newest;
            }
            if (o.evict_cost && newest < kept.size()) {   // (the one coming in is credited from the raised floor)
                kept[newest].gd = std::max(kept[newest].gd, gd_floor + (double) kept[newest].hist.size());
            }
        }
    }

    // Sets the live conversation aside as bytes. move: the live sequence is emptied (its points freed); else a copy
    // is kept and the live one goes on as it is.
    void set_aside(bool move) {
        if (live.empty() || seq < 0 || steer_key != 0) {  // (a steered conversation is not set aside)
            return;
        }
        kept_conv c;
        const auto t0 = std::chrono::steady_clock::now();
        try {
            c.hist = live;
            c.pics = filter_pics_before(live_pics, (int64_t) live.size());
            be.seq_write(seq, c.state);
            for (const point & p : pts) {
                kept_point k;
                k.pos  = p.pos;
                k.root = p.root;
                be.rp_write(p.id, k.bytes);
                c.pts.push_back(std::move(k));
            }
        } catch (const std::exception & e) {
            say(std::string("maya-nemochonk: slots: could not set a conversation aside: ") + e.what());
            if (move) {
                drop();
            }
            return;
        }
        c.used   = ++tick;
        c.gd  = gd_floor + (double) c.hist.size();
        c.pinned = pinned;
        if (!o.dir.empty() && !spill(c)) {
            if (move) {
                drop();
            }
            return;
        }
        say(fmt("maya-nemochonk: slots: set aside a conversation of %zu tokens (%.1f MiB, %zu restore points%s%s) in "
                "%.0f ms", c.hist.size(), mib(c.bytes()), c.pts.size(), c.pinned ? ", kept for its next turn" : "",
                c.file.empty() ? "" : ", its file written in the background",
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()));
        kept_b += c.bytes();
        kept.push_back(std::move(c));
        kept_limit(kept.size() - 1);
        if (move) {
            free_all_points();
            be.seq_clear(seq);
            live.clear();
            live_pics.clear();
            pinned = false;
        }
    }

    // The live sequence becomes c (taken out of the list by the caller). Throws after cleaning up: the live
    // sequence is then empty.
    void take_back(kept_conv c) {
        free_all_points();
        try {
            if (!c.file.empty()) {
                unspill(c);
            }
            be.seq_read(get_seq(), c.state.data(), c.state.size());
            if (be.seq_len(seq) != (int64_t) c.hist.size()) {
                throw error(fmt("it holds %lld inputs, its history %zu", (long long) be.seq_len(seq), c.hist.size()));
            }
            live = c.hist;
            live_pics = filter_pics_before(c.pics, (int64_t) live.size());
            for (const kept_point & k : c.pts) {
                const restore_point rp = be.rp_read(k.bytes.data(), k.bytes.size());
                if (rp.pos > (int64_t) live.size()) {
                    be.rp_free(rp.id);
                    throw error("a restore point past its conversation");
                }
                add_point(rp, k.root);
            }
        } catch (...) {
            free_all_points();
            live.clear();
            live_pics.clear();
            try {
                be.seq_clear(seq);
            } catch (...) {
            }
            throw;
        }
        pinned = false;
        say(fmt("maya-nemochonk: slots: took back a conversation of %zu tokens (%zu restore points)", live.size(),
                pts.size()));
    }

    // --- the prompt path ---------------------------------------------------------------------------------------
    int64_t prepare(const std::vector<int32_t> & ids, const convo_marks & mk, std::vector<int64_t> & snap_at,
                    bool cold, const std::vector<picture_mark> & pics) {
        snap_at.clear();
        plan_roots.clear();
        plan_prot.clear();
        written_n = 0;
        reap();
        get_seq();
        for (point & p : pts) {
            p.prot = false;  // (the last prompt's; plan() marks this one's)
        }
        const int64_t n = (int64_t) ids.size();

        int64_t at_live = -1;
        int64_t r_live  = cold ? 0 : reach(live, live_positions(), ids, &at_live, picture_reuse_cap(live_pics, pics));

        // a kept conversation that goes further (never for a cold request: every prompt is read from token 0)
        size_t  best   = SIZE_MAX;
        int64_t r_best = r_live;
        if (io && !cold) {
            for (size_t i = 0; i < kept.size(); ++i) {
                int64_t       at = -1;
                const int64_t r  = reach(kept[i].hist, kept_positions(kept[i]), ids, &at,
                                         picture_reuse_cap(kept[i].pics, pics));
                if (r > r_best || (r == r_best && best != SIZE_MAX && r > 0 && kept[i].used > kept[best].used)) {
                    best   = i;
                    r_best = r;
                }
            }
        }
        const bool keep_on = io && (o.keep_max > 0 || pinned);
        if (best != SIZE_MAX) {
            kept_conv c = std::move(kept[best]);
            kept_b -= std::min(kept_b, c.bytes());
            kept.erase(kept.begin() + (ptrdiff_t) best);
            if (keep_on && ((int64_t) live.size() >= o.keep_min || pinned)) {
                set_aside(true);
            } else {
                free_all_points();
                be.seq_clear(seq);
                live.clear();
                live_pics.clear();
                pinned = false;
            }
            try {
                take_back(std::move(c));
            } catch (const std::exception & e) {
                say(std::string("maya-nemochonk: slots: a kept conversation was refused (read from 0): ") + e.what());
            }
            r_live = reach(live, live_positions(), ids, &at_live, picture_reuse_cap(live_pics, pics));
            kept_limit(SIZE_MAX);  // (the file's reading may have kept more)
        } else {
            int64_t root_at = 0;
            for (const point & p : pts) {
                root_at = p.root ? std::max(root_at, p.pos) : root_at;
            }
            if (pinned && r_live > root_at) {
                pinned = false;  // PAUSE keep's follow-up: it goes on past the root (a prompt that only shares the
                                 // root is another conversation, and the pinned one is set aside below)
            }
            // with MAYA_NC_SLOT_DIR a copy is a file written: a branch that differs only in its tail (the last turn's
            // reasoning a next turn leaves out) is not worth one; another conversation that shares a prefix (the
            // system prompt) differs in at least a quarter of it
            const int64_t diff = (int64_t) live.size() - r_live;
            const bool    tail = !o.dir.empty() && r_live > 0 && diff * 4 < (int64_t) live.size();
            if (keep_on && r_live < (int64_t) live.size() &&
                (pinned || (diff >= o.keep_min && o.keep_max > 0 && !tail))) {
                set_aside(r_live == 0);  // a copy, unless nothing of it is reused
                pinned = false;          // (the copy holds the pin)
                r_live = reach(live, live_positions(), ids, &at_live, picture_reuse_cap(live_pics, pics));
            }
        }

        // bring the live sequence there
        if (at_live >= 0) {
            for (point & p : pts) {
                if (p.pos == at_live) {
                    be.seq_restore(seq, p.id);
                    p.used = ++tick;
                    break;
                }
            }
            live.resize((size_t) at_live);
            free_above(at_live);
        } else if (r_live == 0 && !live.empty()) {
            be.seq_clear(seq);
            live.clear();
            live_pics.clear();
            free_all_points();
        } else if (live.empty()) {
            free_all_points();
        }
        const int64_t reused = (int64_t) live.size();
        live_pics            = filter_pics_before(live_pics, reused);
        pending_pics         = pics;

        // len - 1, and a picture starting exactly at the live length, when the state ends right there. The latter
        // cannot be a snap_at point (append only takes points above its starting length), so take it now.
        bool have = false;
        for (const point & p : pts) {
            have = have || p.pos == reused;
        }
        bool picture_here = false;
        for (const picture_mark & p : pics) {
            picture_here = picture_here || p.start == reused;
        }
        if (reused > 0 && (reused == n - 1 || picture_here) && !have) {
            take_here(false, reused == n - 1);
        }
        plan(ids, mk, reused, snap_at, picture_reuse_cap(live_pics, pics), pics);
        return reused;
    }

    void plan(const std::vector<int32_t> & ids, const convo_marks & mk, int64_t from, std::vector<int64_t> & at,
              int64_t picture_cap, const std::vector<picture_mark> & pics) {
        at.clear();
        if (!points_on()) {
            return;
        }
        const int64_t                         n = (int64_t) ids.size();
        std::vector<std::pair<int64_t, bool>> cand;
        auto want = [&](int64_t p, bool root) {
            if (p <= from || p > n - 1 || p <= 0) {
                return;
            }
            for (auto & c : cand) {
                if (c.first == p) {
                    c.second = c.second || root;
                    return;
                }
            }
            cand.emplace_back(p, root);
        };
        want(n - 1, false);
        int64_t second = -1, last = -1, seen = 0;
        if (o.turn_id >= 0) {
            for (int64_t i = 0; i < n; ++i) {
                if (ids[(size_t) i] == o.turn_id) {
                    if (++seen == 2) {
                        second = i;
                    }
                    last = i;
                }
            }
        }
        want(mk.shared > 0 ? mk.shared : second, true);
        want(last, false);
        for (point & p : pts) {  // the points the next turn goes on from: given up after the others (written ones too)
            p.prot = p.prot || p.pos == n - 1 || (last > 0 && p.pos == last);
        }
        for (int32_t m : mk.marks) {
            want(m, false);
        }
        if (mk.tail > 0) {
            want(mk.tail, false);  // (the server's tail=<pos>: a position of this prompt, as marks and shared are)
        }
        // Picture boundaries: the first differing picture, and every picture after it, so a later content or
        // position change can resume at that picture's start after a cold or truncated read.
        if (picture_cap > 0) {
            want(picture_cap, false);
        }
        for (const picture_mark & p : pics) {
            if (p.start != picture_cap) {
                want(p.start, false);
            }
        }
        if (o.every > 0 && n >= 2) {
            int64_t p = ((n - 2) / o.every) * o.every;
            for (int k = 0; p > from && k < o.points_max; p -= o.every, ++k) {
                want(p, false);
            }
        }
        // within the budget, in that order of priority
        uint64_t total = 0;
        for (const auto & c : cand) {
            if ((int64_t) at.size() >= o.points_max) {
                break;
            }
            const uint64_t b = cost_at(c.first);
            if (b > o.points_bytes || total > o.points_bytes - b) {
                continue;
            }
            total += b;
            at.push_back(c.first);
            if (c.second) {
                plan_roots.push_back(c.first);
            }
            if (c.first == n - 1 || c.first == last) {
                plan_prot.push_back(c.first);
            }
        }
        std::sort(at.begin(), at.end());
        if (!at.empty() && !make_room(at.size(), total)) {
            at.clear();  // (cannot happen: the plan fits an empty budget)
            plan_roots.clear();
            plan_prot.clear();
        }
    }

    void read(const std::vector<int32_t> & ids, int64_t from, int64_t n_done, const std::vector<restore_point> & rps) {
        live.insert(live.end(), ids.begin() + (ptrdiff_t) from, ids.begin() + (ptrdiff_t) (from + n_done));
        live_pics = filter_pics_before(pending_pics, (int64_t) live.size());
        for (size_t i = 0; i < rps.size(); ++i) {
            const bool root = std::find(plan_roots.begin(), plan_roots.end(), rps[i].pos) != plan_roots.end();
            const bool prot = std::find(plan_prot.begin(), plan_prot.end(), rps[i].pos) != plan_prot.end();
            try {
                add_point(rps[i], root, prot);
            } catch (...) {
                for (size_t k = i + 1; k < rps.size(); ++k) {
                    be.rp_free(rps[k].id);
                }
                throw;
            }
        }
        plan_roots.clear();
        plan_prot.clear();
    }

    void written(int32_t tok) {
        live.push_back(tok);
        ++written_n;
        if (o.written_every > 0 && written_n % o.written_every == 0) {
            take_here(false, false, 1);  // gives up only points that are neither root nor the prompt's len - 1 or
                                         // last turn: a long answer keeps where the next turn goes on from
        }
    }

    void drop() {
        live.clear();
        live_pics.clear();
        pending_pics.clear();
        pinned = false;
        free_all_points();
        if (seq >= 0) {
            try {
                be.seq_clear(seq);
            } catch (...) {
                try {
                    be.seq_free(seq);
                } catch (...) {
                }
                seq = -1;  // a new one on the next request
            }
        }
    }

    // --- the live file (MAYA_NC_LIVE_FILE) -----------------------------------------------------------------------
    // NCLV | version | key | history | points (pos, root, bytes) | the state's length | the state (seq_write's bytes)
    void live_save() {
        if (o.live_file.empty() || !io) {
            return;
        }
        if (steer_key != 0 || !live_pics.empty() || live.empty() || seq < 0) {
            say("maya-nemochonk: live file: no plain live conversation: nothing written");
            return;
        }
        const auto           t0 = std::chrono::steady_clock::now();
        std::vector<uint8_t> head;
        head.insert(head.end(), LIVE_MAGIC, LIVE_MAGIC + 4);
        put_u32(head, LIVE_VERSION);
        put_u32(head, (uint32_t) o.live_key.size());
        head.insert(head.end(), o.live_key.begin(), o.live_key.end());
        put_u64(head, (uint64_t) live.size());
        for (int32_t t : live) {
            put_u32(head, (uint32_t) t);
        }
        put_u32(head, (uint32_t) pts.size());
        for (const point & p : pts) {
            std::vector<uint8_t> b;
            be.rp_write(p.id, b);
            put_u64(head, (uint64_t) p.pos);
            put_u8(head, p.root ? 1 : 0);
            put_bytes(head, b);
        }
        const std::filesystem::path p   = std::filesystem::u8path(o.live_file);
        std::filesystem::path       tmp = p;
        tmp += ".tmp";
        std::error_code ec;
        std::FILE *     f = std::fopen(tmp.string().c_str(), "wb");
        if (!f) {
            say("maya-nemochonk: live file: could not open " + tmp.string());
            return;
        }
        bool     ok   = std::fwrite(head.data(), 1, head.size(), f) == head.size();
        uint64_t n    = 0;
        uint8_t  z[8] = {};
        ok            = ok && std::fwrite(z, 1, 8, f) == 8;
        try {
            if (ok) {
                n = be.seq_write_file(seq, f);
            }
        } catch (const std::exception & e) {
            say(std::string("maya-nemochonk: live file: the state was not written: ") + e.what());
            ok = false;
        }
        if (ok) {
            std::vector<uint8_t> nb;
            put_u64(nb, n);
            ok = std::fseek(f, (long) head.size(), SEEK_SET) == 0 && std::fwrite(nb.data(), 1, 8, f) == 8;
        }
        ok = (std::fclose(f) == 0) && ok;
        if (ok) {
            std::filesystem::rename(tmp, p, ec);
            ok = !ec;
        }
        if (!ok) {
            std::error_code ec2;
            std::filesystem::remove(tmp, ec2);
            say("maya-nemochonk: live file: could not write " + o.live_file);
            return;
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        say(fmt("maya-nemochonk: live file: wrote the live conversation (%zu tokens, %zu points, %.1f MiB) in %.1f s to ",
                live.size(), pts.size(), mib(head.size() + 8 + n), s) +
            o.live_file);
    }

    void live_load() {
        if (o.live_file.empty() || !io) {
            return;
        }
        const std::filesystem::path p = std::filesystem::u8path(o.live_file);
        std::error_code             ec;
        if (!std::filesystem::exists(p, ec)) {
            say("maya-nemochonk: live file: " + o.live_file + " does not exist yet");
            return;
        }
        const auto      t0   = std::chrono::steady_clock::now();
        const uint8_t * base = nullptr;
        size_t          size = 0;
#if NC_LIVE_MMAP
        const int fd = ::open(p.string().c_str(), O_RDONLY);
        struct stat sb {};
        if (fd < 0 || ::fstat(fd, &sb) != 0 || sb.st_size <= 0) {
            if (fd >= 0) {
                ::close(fd);
            }
            say("maya-nemochonk: live file: could not open " + o.live_file);
            return;
        }
        size        = (size_t) sb.st_size;
        void * m    = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (m == MAP_FAILED) {
            ::close(fd);
            say("maya-nemochonk: live file: could not map " + o.live_file);
            return;
        }
        ::madvise(m, size, MADV_SEQUENTIAL);
        base = (const uint8_t *) m;
        auto unmap = [&] {
            ::munmap(m, size);
#ifdef POSIX_FADV_DONTNEED
            ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);  // its pages are the state's copy now
#endif
            ::close(fd);
        };
#else
        std::vector<uint8_t> buf;
        {
            std::ifstream f(p, std::ios::binary | std::ios::ate);
            buf.resize((size_t) f.tellg());
            f.seekg(0);
            f.read((char *) buf.data(), (std::streamsize) buf.size());
        }
        base = buf.data();
        size = buf.size();
        auto unmap = [&] { std::vector<uint8_t>().swap(buf); };
#endif
        size_t np_taken = 0;
        try {
            reader r{base, size};
            if (std::memcmp(r.take(4), LIVE_MAGIC, 4) != 0) {
                throw error("not a live conversation's file");
            }
            if (r.u32() != LIVE_VERSION) {
                throw error("another version of the layout");
            }
            const uint32_t  kl = r.u32();
            const uint8_t * kp = r.take(kl);
            if (std::string((const char *) kp, kl) != o.live_key) {
                throw error("another model's, engine's or K/V type's");
            }
            const uint64_t nh = r.u64();
            if (nh == 0 || nh > (uint64_t) r.left / 4) {
                throw error("a history of a wrong length");
            }
            std::vector<int32_t> hist((size_t) nh);
            for (auto & t : hist) {
                t = (int32_t) r.u32();
            }
            struct lp {
                int64_t         pos;
                bool            root;
                const uint8_t * b;
                uint64_t        n;
            };
            std::vector<lp> lps;
            const uint32_t  np = r.u32();
            for (uint32_t k = 0; k < np; ++k) {
                lp x;
                x.pos  = (int64_t) r.u64();
                x.root = r.u8() != 0;
                x.n    = r.u64();
                x.b    = r.take(x.n);
                lps.push_back(x);
            }
            const uint64_t  sl = r.u64();
            const uint8_t * s  = r.take(sl);
            if (r.left != 0) {
                throw error("bytes past its end");
            }
            drop();
            be.seq_read(get_seq(), s, (size_t) sl);
            if (be.seq_len(seq) != (int64_t) nh) {
                be.seq_clear(seq);
                throw error("its state and its history differ in length");
            }
            live = std::move(hist);
            for (const lp & x : lps) {
                if (x.pos <= 0 || x.pos > (int64_t) nh) {
                    continue;
                }
                const restore_point rp = be.rp_read(x.b, (size_t) x.n);
                if (rp.pos != x.pos) {
                    be.rp_free(rp.id);
                    continue;
                }
                add_point(rp, x.root);
                ++np_taken;
            }
        } catch (const std::exception & e) {
            unmap();
            say("maya-nemochonk: live file: " + o.live_file + " is not read: " + e.what());
            return;
        }
        unmap();
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        say(fmt("maya-nemochonk: live file: read the live conversation (%zu tokens, %zu points, %.1f MiB) in %.1f s "
                "from ",
                live.size(), np_taken, mib(size), s) +
            o.live_file);
    }

    // --- the file ----------------------------------------------------------------------------------------------
    std::filesystem::path path() const { return std::filesystem::u8path(o.file); }

    static void put_conv(std::vector<uint8_t> & body, const kept_conv & c) {
        put_u64(body, c.used);
        put_u8(body, c.pinned ? 1 : 0);
        put_u64(body, (uint64_t) c.hist.size());
        for (int32_t t : c.hist) {
            put_u32(body, (uint32_t) t);
        }
        put_bytes(body, c.state);
        put_u32(body, (uint32_t) c.pts.size());
        for (const kept_point & k : c.pts) {
            put_u64(body, (uint64_t) k.pos);
            put_u8(body, k.root ? 1 : 0);
            put_bytes(body, k.bytes);
        }
    }

    void save() {
        if (o.file.empty() || !io) {
            return;
        }
        if (steer_key != 0) {  // (a steered conversation is not written: its setting is not recorded in the file)
            say("maya-nemochonk: slots: the conversation is steered: nothing is written to the file");
            return;
        }
        if (!o.dir.empty()) {  // the kept ones are in their files already: the live one joins them
            if (!live.empty() && seq >= 0 && (int64_t) live.size() >= o.keep_min) {
                kept_conv c;
                try {
                    c.hist = live;
                    c.pics = filter_pics_before(live_pics, (int64_t) live.size());
                    be.seq_write(seq, c.state);
                    for (const point & p : pts) {
                        kept_point k;
                        k.pos  = p.pos;
                        k.root = p.root;
                        be.rp_write(p.id, k.bytes);
                        c.pts.push_back(std::move(k));
                    }
                } catch (const std::exception & e) {
                    say(std::string("maya-nemochonk: slots: the live conversation could not be written: ") + e.what());
                    return;
                }
                c.used = ++tick;
                c.gd = gd_floor + (double) c.hist.size();
                if (spill(c)) {
                    writer_drain();
                    try {
                        job_settle(c);
                    } catch (const std::exception & e) {
                        say(std::string("maya-nemochonk: slots: the live conversation could not be written: ") +
                            e.what());
                    }
                }
            }
            writer_drain();
            reap();
            return;
        }
        std::vector<kept_conv> all;
        if (!live.empty() && seq >= 0 && live_pics.empty()) {
            kept_conv c;
            try {
                c.hist = live;
                be.seq_write(seq, c.state);
                for (const point & p : pts) {
                    kept_point k;
                    k.pos  = p.pos;
                    k.root = p.root;
                    be.rp_write(p.id, k.bytes);
                    c.pts.push_back(std::move(k));
                }
                c.used   = ++tick;
                c.gd  = gd_floor + (double) c.hist.size();
                c.pinned = pinned;  // (PAUSE keep's pin, as the record says; a reader ignores it)
                all.push_back(std::move(c));
            } catch (const std::exception & e) {
                say(std::string("maya-nemochonk: slots: the live conversation could not be written: ") + e.what());
            }
        }
        std::vector<size_t> order;
        for (size_t i = 0; i < kept.size(); ++i) {
            order.push_back(i);
        }
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return kept[a].used > kept[b].used; });

        std::vector<uint8_t> head;
        head.insert(head.end(), FILE_MAGIC, FILE_MAGIC + 4);
        put_u32(head, FILE_VERSION);
        put_u32(head, (uint32_t) o.key.size());
        head.insert(head.end(), o.key.begin(), o.key.end());

        std::vector<std::vector<uint8_t>> recs;
        uint64_t                          total = head.size() + 8;
        size_t                            n_tok = 0;
        auto                              add   = [&](const kept_conv & c) {
            std::vector<uint8_t> body;
            put_conv(body, c);
            std::vector<uint8_t> r;
            put_u64(r, (uint64_t) body.size());
            put_u32(r, crc32_of(body.data(), body.size()));
            r.insert(r.end(), body.begin(), body.end());
            if (r.size() > o.file_bytes || total > o.file_bytes - r.size()) {
                say(fmt("maya-nemochonk: slots: a conversation of %zu tokens (%.1f MiB) is not written: the file "
                                                   "would be over its %.0f MiB",
                                                   c.hist.size(), mib(r.size()), mib(o.file_bytes)));
                return;
            }
            total += r.size();
            n_tok += c.hist.size();
            recs.push_back(std::move(r));
        };
        for (const kept_conv & c : all) {
            add(c);
        }
        for (size_t i : order) {
            if (kept[i].pics.empty()) {
                add(kept[i]);
            }
        }
        put_u32(head, (uint32_t) recs.size());
        put_u32(head, crc32_of(head.data(), head.size()));

        const std::filesystem::path p   = path();
        std::filesystem::path       tmp = p;
        tmp += ".tmp";
        std::error_code ec;
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            f.write((const char *) head.data(), (std::streamsize) head.size());
            for (const auto & r : recs) {
                f.write((const char *) r.data(), (std::streamsize) r.size());
            }
            f.flush();
            if (!f) {
                f.close();
                std::filesystem::remove(tmp, ec);
                say("maya-nemochonk: slots: could not write " + o.file + " (kept conversations not saved)");
                return;
            }
        }
        std::filesystem::rename(tmp, p, ec);
        if (ec) {
            std::error_code ec2;
            std::filesystem::remove(tmp, ec2);
            say("maya-nemochonk: slots: could not rename the kept conversations' file to " + o.file + ": " +
                ec.message());
            return;
        }
        say(fmt("maya-nemochonk: slots: wrote %zu conversation%s (%zu tokens, %.1f MiB) to ", recs.size(),
                recs.size() == 1 ? "" : "s", n_tok, mib(total)) +
            o.file);
    }

    void load() {
        if (o.file.empty() || !io) {
            return;
        }
        if (!o.dir.empty()) {
            dir_load();
            return;
        }
        const std::filesystem::path p = path();
        std::error_code             ec;
        std::filesystem::path       tmp = p;
        tmp += ".tmp";
        std::filesystem::remove(tmp, ec);  // a save cut short (the engine was killed while writing)
        if (!std::filesystem::exists(p, ec)) {
            return;
        }
        const uintmax_t size = std::filesystem::file_size(p, ec);
        if (ec || size > o.file_bytes || size > (uintmax_t) SIZE_MAX / 2) {
            say("maya-nemochonk: slots: " + o.file + " is not read (its size is unknown or over the cap)");
            return;
        }
        std::vector<uint8_t> buf((size_t) size);
        {
            std::ifstream f(p, std::ios::binary);
            f.read((char *) buf.data(), (std::streamsize) buf.size());
            if (!f) {
                say("maya-nemochonk: slots: could not read " + o.file);
                return;
            }
        }
        reader   r{buf.data(), buf.size()};
        uint32_t n_rec = 0;
        try {
            const uint8_t * magic = r.take(4);
            if (std::memcmp(magic, FILE_MAGIC, 4) != 0) {
                throw error("not a kept conversations' file");
            }
            if (r.u32() != FILE_VERSION) {
                throw error("another version of the layout");
            }
            const uint32_t kl  = r.u32();
            const uint8_t * kp = r.take(kl);
            n_rec              = r.u32();
            const size_t   hn  = (size_t) (r.p - buf.data());
            if (r.u32() != crc32_of(buf.data(), hn)) {
                throw error("its header is damaged");
            }
            if (std::string((const char *) kp, kl) != o.key) {
                throw error("another model's, engine's or settings'");
            }
        } catch (const std::exception & e) {
            say("maya-nemochonk: slots: " + o.file + " is not read: " + e.what());
            return;
        }
        size_t taken = 0, refused = 0;
        for (uint32_t i = 0; i < n_rec && r.left > 0; ++i) {
            kept_conv       c;
            uint64_t        len = 0;
            uint32_t        crc = 0;
            const uint8_t * b   = nullptr;
            try {
                len = r.u64();
                crc = r.u32();
                b   = r.take(len);
            } catch (const std::exception &) {
                ++refused;
                say(fmt("maya-nemochonk: slots: ") + o.file + " is cut short: its other conversations are not read");
                break;
            }
            try {
                if (crc32_of(b, (size_t) len) != crc) {
                    throw error("damaged (CRC-32)");
                }
                reader q{b, (size_t) len};
                q.u64();
                q.u8();
                const uint64_t nh = q.u64();
                if (nh == 0 || nh > (uint64_t) q.left / 4) {
                    throw error("a history of a wrong length");
                }
                c.hist.resize((size_t) nh);
                for (auto & t : c.hist) {
                    t = (int32_t) q.u32();
                }
                const uint64_t sl = q.u64();
                const uint8_t * s = q.take(sl);
                c.state.assign(s, s + sl);
                const uint32_t np = q.u32();
                if (np > (uint32_t) std::max(0, o.points_max) + 64u) {
                    throw error("too many restore points");
                }
                for (uint32_t k = 0; k < np; ++k) {
                    kept_point kp;
                    kp.pos = (int64_t) q.u64();
                    kp.root = q.u8() != 0;
                    const uint64_t bl = q.u64();
                    const uint8_t * bb = q.take(bl);
                    kp.bytes.assign(bb, bb + bl);
                    if (kp.pos <= 0 || kp.pos > (int64_t) nh) {
                        throw error("a restore point past its conversation");
                    }
                    c.pts.push_back(std::move(kp));
                }
                if (q.left != 0) {
                    throw error("bytes past its end");
                }
                // what the backend says of the bytes (it checks the model, the geometry and every length)
                be.seq_read(get_seq(), c.state.data(), c.state.size());
                const int64_t got = be.seq_len(seq);
                be.seq_clear(seq);
                if (got != (int64_t) nh) {
                    throw error("its state and its history differ in length");
                }
                for (const kept_point & k : c.pts) {
                    const restore_point rp = be.rp_read(k.bytes.data(), k.bytes.size());
                    be.rp_free(rp.id);
                    if (rp.pos != k.pos) {
                        throw error("a restore point at another position");
                    }
                }
            } catch (const std::exception & e) {
                ++refused;
                say(fmt("maya-nemochonk: slots: conversation %u of ", i + 1) + o.file + " is not read: " + e.what());
                continue;
            }
            c.used   = (uint64_t) (n_rec - i);
            c.pinned = false;
            kept_b += c.bytes();
            kept.push_back(std::move(c));
            ++taken;
        }
        tick = std::max<uint64_t>(tick, n_rec);
        kept_limit(SIZE_MAX, 2);  // all save() wrote: the live conversation, keep_max kept ones and a pinned one
        live.clear();
        say(fmt("maya-nemochonk: slots: read %zu conversation%s from ", taken, taken == 1 ? "" : "s") + o.file +
            (refused ? fmt(" (%zu refused)", refused) : std::string()));
    }
};

convo::convo(backend & be, const convo_options & o, log_fn log) : p_(new impl(be, o, std::move(log))) {}

convo::~convo() {
    try {
        p_->free_all_points();
        if (p_->seq >= 0) {
            p_->be.seq_free(p_->seq);
        }
    } catch (...) {
    }
}

void convo::settle() {
    p_->writer_drain();
    p_->reap();
}

const std::vector<int32_t> & convo::live() const {
    return p_->live;
}

int32_t convo::seq() {
    return p_->get_seq();
}

int64_t convo::prepare(const std::vector<int32_t> & ids, const convo_marks & m, std::vector<int64_t> & snap_at,
                       bool cold, const std::vector<picture_mark> & pics) {
    return p_->prepare(ids, m, snap_at, cold, pics);
}

void convo::read(const std::vector<int32_t> & ids, int64_t from, int64_t n_done,
                 const std::vector<restore_point> & rps) {
    p_->read(ids, from, n_done, rps);
}

void convo::written(int32_t tok) {
    p_->written(tok);
}

void convo::set_steer(uint32_t key) {
    impl & P = *p_;
    if (!P.steer_seen) {
        P.steer_seen = true;
        P.steer_key  = key;
        if (key != 0 && !P.kept.empty()) {  // (the file keeps no record of a conversation's setting)
            while (!P.kept.empty()) {
                P.kept_erase(P.kept.size() - 1);
            }
            P.say("maya-nemochonk: slots: a steered request: the conversations read from the file are given up");
        }
        return;
    }
    if (key == P.steer_key) {
        return;
    }
    const size_t n = P.kept.size();
    P.steer_key    = key;
    P.drop();
    while (!P.kept.empty()) {
        P.kept_erase(P.kept.size() - 1);
    }
    if (n > 0) {
        P.say("maya-nemochonk: slots: the steering setting changed: gave up " + std::to_string(n) +
              " kept conversation(s) and the live one");
    }
}

void convo::keep() {
    p_->pinned = !p_->live.empty();
}

void convo::drop() {
    p_->drop();
}

void convo::load() {
    try {
        p_->load();
    } catch (const std::exception & e) {
        p_->say(std::string("maya-nemochonk: slots: the file was not read: ") + e.what());
    }
}

void convo::save() {
    try {
        p_->save();
    } catch (const std::exception & e) {
        p_->say(std::string("maya-nemochonk: slots: the file was not written: ") + e.what());
    }
}

void convo::live_load() {
    try {
        p_->live_load();
    } catch (const std::exception & e) {
        p_->say(std::string("maya-nemochonk: live file: not read: ") + e.what());
    }
}

void convo::live_save() {
    try {
        p_->live_save();
    } catch (const std::exception & e) {
        p_->say(std::string("maya-nemochonk: live file: not written: ") + e.what());
    }
}

size_t convo::kept() const {
    return p_->kept.size();
}

uint64_t convo::kept_bytes() const {
    return p_->kept_b;
}

std::vector<int64_t> convo::point_positions() const {
    std::vector<int64_t> v = p_->live_positions();
    std::sort(v.begin(), v.end());
    return v;
}

uint64_t convo::point_bytes() const {
    return p_->pts_bytes;
}

}  // namespace nc
