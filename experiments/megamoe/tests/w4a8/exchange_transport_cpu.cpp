// CPU backend for the actual generated LiquidSend. It cannot model device ordering.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

#define __aicore__
#define __global__
#define __gm__
#define __DAV_C310_VEC__
#define DEEPEP_LIQUID_STATIC
#define KERNEL_TASK_TYPE_DEFAULT(x)

static int ownerBlock;
static int get_block_idx() { return ownerBlock; }
static std::vector<char> operations;
static std::vector<uint8_t> remoteWindow;
struct Transfer { uint64_t offset; uint32_t bytes; };
static std::vector<Transfer> transfers;

namespace AscendC {
enum class TPosition { VECCALC };
template<class T> struct LocalTensor { T* data; };
struct TPipe {
    template<class T> void InitBuffer(T&, int) {}
};
template<TPosition> struct TBuf {
    uint64_t data[4]{};
    template<class T> LocalTensor<T> Get() { return {reinterpret_cast<T*>(data)}; }
};
static void InitSocState() {}
template<class T> T ReadGmByPassDCache(T* p) { return *p; }
template<class T> T ReadGmBypassDCache(T* p) { return *p; }
template<class T> void WriteGmByPassDCache(T* p, T v) { *p = v; }
template<class T> void WriteGmBypassDCache(T* p, T v) { *p = v; }
}

namespace MegaMoeUrma {
constexpr uint32_t kSignalSlotBytes = 128, kSignalCopyBytes = 32;
static int PeerForOwner(int rank, int owner) { return owner < rank ? owner : owner+1; }
static void Put(uint8_t*, uint64_t offset, uint8_t* src, uint32_t bytes, int) {
    assert(bytes && bytes <= 256U*1024U*1024U);
    assert(offset+bytes <= remoteWindow.size());
    operations.push_back('P');
    transfers.push_back({offset, bytes});
    std::memcpy(remoteWindow.data()+offset, src, bytes);
}
static void Quiet(int) { operations.push_back('Q'); }
static void PublishDone(uint8_t*, uint64_t, int, uint64_t, AscendC::LocalTensor<uint64_t>, int) {
    operations.push_back('H');
}
static void WaitStartAtLeast(uint8_t*, uint64_t) { operations.push_back('W'); }
static void RankBarrier(uint8_t*, int, int, uint64_t, AscendC::LocalTensor<uint64_t>, int) {}
}

// INSERT_ACTUAL_LIQUID_SEND

int main() {
    int scenarios = 0;
    for (int width : {3840, 4096}) for (int rank : {0, 7, 15}) {
        const int peer = (rank+1)%16;
        ownerBlock = peer < rank ? peer : peer-1;
        for (int count : {0, 1, 127, 128, 129, 257, 4096}) for (int returning : {0, 1}) {
            const int dest = returning ? rank : peer;
            const int first = count == 4096 || dest == 0 ? 0 : 17;
            const int slots = std::max(80, (count+first+7)/8*8);
            constexpr int local = 24;
            liquid256::Wire w{rank, slots, width, local};
            const size_t windowBytes = w.Return()+static_cast<size_t>(slots)*(width+4)+128;
            // Use uint64_t backing storage so epoch and metadata addresses are aligned.
            std::vector<uint64_t> backing((windowBytes+7)/8);
            auto* base = reinterpret_cast<uint8_t*>(backing.data());
            std::vector<int32_t> ends(w.Experts(), first);
            for (int i = dest*local; i < w.Experts(); ++i) ends[i] = first+count;
            if (returning) {
                auto* stored = reinterpret_cast<int32_t*>(base+4096)+peer*w.Experts();
                std::memcpy(stored, ends.data(), ends.size()*4);
            }
            const int src = returning ? peer*slots : first;
            const int dst = returning ? first : rank*slots;
            const int capacity = returning ? slots : 16*slots;
            const int offset = returning ? w.Return() : w.Inbox();
            std::vector<uint8_t> codes(static_cast<size_t>(src+count)*width+1, 0);
            std::vector<uint8_t> scales(static_cast<size_t>(src+count)*4+1, 0);
            for (int row = 0; row < count; ++row) {
                for (int col = 0; col < width; ++col)
                    codes[static_cast<size_t>(src+row)*width+col] = (row*17+col*31+rank)%251;
                const uint32_t scale = 0x3f800000U+row*19U;
                std::memcpy(scales.data()+(src+row)*4, &scale, 4);
            }
            std::vector<uint8_t> expected(windowBytes, 0xa5);
            if (!returning) {
                const int begin = peer*local;
                const int start = begin ? (begin-1)/8*8 : 0;
                std::memcpy(expected.data()+4096+(rank*w.Experts()+start)*4,
                            ends.data()+start, (begin+local-start)*4);
            }
            std::memcpy(expected.data()+offset+static_cast<size_t>(dst)*width,
                        codes.data()+static_cast<size_t>(src)*width, static_cast<size_t>(count)*width);
            std::memcpy(expected.data()+offset+static_cast<size_t>(capacity)*width+dst*4,
                        scales.data()+src*4, count*4);
            for (int replay = 0; replay < 3; ++replay) {
                operations.clear(); transfers.clear(); remoteWindow.assign(windowBytes, 0xa5);
                const auto* epoch = reinterpret_cast<const uint64_t*>(base+(16+peer)*128);
                const uint64_t oldEpoch = *epoch;
                liquid256::LiquidSend(base, ends.data(), codes.data(), scales.data(), w, returning);
                assert(remoteWindow == expected); // Includes all untouched sentinels.
                assert(*epoch == oldEpoch+(returning ? 1 : 2));
                const size_t chunks = (count+127)/128;
                assert(transfers.size() == chunks+(count ? 1 : 0)+(returning ? 0 : 1));
                const bool quiet = !returning || count;
                assert(std::count(operations.begin(), operations.end(), 'Q') == (quiet ? 1 : 0));
                assert(operations[operations.size()-2] == 'H' && operations.back() == 'W');
                if (quiet) assert(operations[operations.size()-3] == 'Q');
                if (count) {
                    const Transfer& scale = transfers.back();
                    assert(scale.offset == static_cast<uint64_t>(offset)+static_cast<uint64_t>(capacity)*width+dst*4);
                    assert(scale.bytes == static_cast<uint32_t>(count*4));
                }
                if (!returning) assert(operations[0] == 'H' && operations[1] == 'W');
                ++scenarios;
            }
        }
    }
    std::cout << "TRANSPORT PASS " << scenarios << " replay scenarios\n";
}
