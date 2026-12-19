#include <cstdint>
#include <memory>

// Full 75-bit key comparison. Keep the prior distinct step so duplicate
// occurrences within a batch don't create matches against that batch.
struct Entry {
    uint64_t four;
    uint16_t fifth, latest, previous;
};

extern "C" int overlap(const uint16_t* data, const int32_t* counts,
                       const int64_t* order, int width, int steps, int depth,
                       int bits, double* out) {
    const uint64_t size=1ULL<<bits;
    auto table=std::make_unique<Entry[]>(size);
    uint64_t used=0;
    for(int step=1;step<=steps;++step) {
        int total=0, near=0, half=0;
        for(int b=0;b<16;++b) {
            int row=order[(step-1)*16+b];
            const auto* x=data+int64_t(row)*width;
            uint64_t key=0;
            for(int i=0;i<4;++i) key=(key<<15)|x[i];
            for(int i=4;i<counts[row];++i) {
                uint64_t hash=key ^ (uint64_t(x[i])*0x9e3779b97f4a7c15ULL);
                hash=(hash^(hash>>30))*0xbf58476d1ce4e5b9ULL;
                hash=(hash^(hash>>27))*0x94d049bb133111ebULL;
                uint64_t slot=(hash^(hash>>31))&(size-1);
                while(table[slot].latest &&
                      (table[slot].four!=key || table[slot].fifth!=x[i]))
                    slot=(slot+1)&(size-1);
                Entry& e=table[slot];
                if(!e.latest) {
                    if(++used>size*8/10) return -1;
                    e.four=key;
                    e.fifth=x[i];
                }
                if(e.latest!=step) {
                    e.previous=e.latest;
                    e.latest=step;
                }
                if(e.previous) {
                    near+=step-e.previous<=64;
                    half+=step-e.previous<=depth;
                }
                ++total;
                key=((key<<15)|x[i])&((1ULL<<60)-1);
            }
        }
        *out++=double(near)/total;
        *out++=double(half)/total;
    }
    return 0;
}
