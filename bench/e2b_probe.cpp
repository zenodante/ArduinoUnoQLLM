// Standalone E2B projection probe for Armv8-A. No runtime or model dependency.
// Usage: e2b-probe [threads=4] [repetitions=7] [pinned E2B GGUF]
// Each output tile handles four rows and 1, 2 or 3 independent activation vectors.
#include <arm_neon.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using Clock = std::chrono::steady_clock;
using Bytes = std::vector<uint8_t>;
constexpr int MaxBatch = 3;

// Workers stay alive across trials. One dispatch per measured matrix.
class Pool {
    std::mutex mu;
    std::condition_variable go, done;
    int epoch = 0, left = 0;
    bool stop = false;
    std::function<void(int)> job;
    std::vector<std::thread> workers;
public:
    explicit Pool(int n) {
        for (int id = 0; id < n; ++id) {
            workers.emplace_back([this, id] {
                std::unique_lock<std::mutex> lk(mu);
                int seen = 0;
                for (;;) {
                    go.wait(lk, [&] { return stop || epoch != seen; });
                    if (stop) return;
                    seen = epoch;
                    lk.unlock();
                    job(id);
                    lk.lock();
                    if (--left == 0) done.notify_one();
                }
            });
        }
    }
    void run(std::function<void(int)> f) {
        std::unique_lock<std::mutex> lk(mu);
        job = std::move(f);
        left = int(workers.size());
        ++epoch;
        go.notify_all();
        done.wait(lk, [&] { return left == 0; });
    }
    ~Pool() {
        { std::lock_guard<std::mutex> lk(mu); stop = true; }
        go.notify_all();
        for (auto &w : workers) w.join();
    }
};

struct Shape {
    const char *name;
    int k, rows, sample_rows;
    int64_t offset;
    bool head;
    int stride() const { return head ? k/256*210 : k/32*18; }
};

static uint16_t bits(const uint8_t *p) { return p[0] | (uint16_t(p[1]) << 8); }
static float half_value(uint16_t b) {
    __fp16 x;
    std::memcpy(&x, &b, 2);
    return float(x);
}
static int signed_byte(uint8_t v) { return v < 128 ? v : int(v)-256; }

// Return a signed integer code before applying either scale.
static int code(const uint8_t *p, int j, bool head) {
    if (!head) return ((p[2+j%16] >> (4*(j/16))) & 15)-8;
    int h = j/128, c = j/32%4, l = j%32;
    int lo = (p[h*64+(c%2)*32+l] >> (4*(c/2))) & 15;
    int hi = (p[128+h*32+l] >> (2*c)) & 3;
    return lo+16*hi-32;
}
static Bytes samples(Shape s, std::ifstream &file) {
    Bytes a(s.sample_rows*s.stride());
    if (file.is_open()) {
        file.seekg(s.offset);
        if (!file.read(reinterpret_cast<char *>(a.data()), a.size()))
            throw std::runtime_error("GGUF read failed");
    } else {
        std::mt19937 gen(5678);
        for (auto &b : a) b = uint8_t(gen());
        for (size_t i = 0; i < a.size(); i += s.head ? 210 : 18) {
            const size_t k = i + (s.head ? 208 : 0);
            a[k+1] = uint8_t((s.head ? 0x08 : 0x20) | (gen() & 0x83));
        }
    }
    return a;
}

// Q4 panels hold signed nibbles or one signed byte per code.
// Q6 panels hold 6-bit codes, unpacked codes, or exact code*subscale int16.
template<int B> struct Q4 { uint16_t d[4]; int8_t w[4][4*B]; };
template<int B> struct Q6 {
    uint16_t d[4];
    int8_t scales[8][4][2];
    uint8_t w[8][4][4*B];
};
template<> struct Q6<16> { uint16_t d[4]; int16_t w[8][4][32]; };
static_assert(sizeof(Q4<4>)==72 && sizeof(Q4<8>)==136);
static_assert(sizeof(Q6<6>)==840 && sizeof(Q6<8>)==1096 && sizeof(Q6<16>)==2056);

template<int B> void pack(Q4<B> &t, int r, const uint8_t *p) {
    t.d[r] = bits(p);
    if constexpr (B == 4) {
        for (int j=0; j<16; ++j) t.w[r][j] = int8_t(p[j+2]^0x88);
    } else {
        for (int j=0; j<32; ++j) t.w[r][j] = int8_t(code(p,j,false));
    }
}
template<int B> void pack(Q6<B> &t, int r, const uint8_t *p) {
    t.d[r] = bits(p+208);
    for (int j=0; j<256; ++j) {
        int g=j/32, l=j%32, q=code(p,j,true), sc=signed_byte(p[192+j/16]);
        if constexpr (B!=16) t.scales[g][r][l/16]=int8_t(sc);
        if constexpr (B==6) {
            // Rearrange raw bits losslessly for contiguous group loads.
            t.w[g][r][l%16] |= uint8_t(((q+32)&15) << (4*(l/16)));
            t.w[g][r][16+l%8] |= uint8_t(((q+32)>>4) << (2*(l/8)));
        } else if constexpr (B==8) {
            t.w[g][r][l]=uint8_t(q);
        } else {
            t.w[g][r][l]=int16_t(q*sc);
        }
    }
}

struct I8Pair { int8x16_t lo,hi; };
static inline I8Pair load4(const int8_t *w) {
    int8x16_t u=vld1q_s8(w);
    return {vshrq_n_s8(vshlq_n_s8(u,4),4),vshrq_n_s8(u,4)};
}
static inline I8Pair load8(const int8_t *w) { return {vld1q_s8(w),vld1q_s8(w+16)}; }
static inline I8Pair load6(const uint8_t *w) {
    uint8x16_t a=vld1q_u8(w);
    uint8x8_t b=vld1_u8(w+16);
    uint8x16_t h=vcombine_u8(b,vshr_n_u8(b,2));
    uint8x16_t mask=vdupq_n_u8(0x30), sub=vdupq_n_u8(32);
    auto lo=vorrq_u8(vandq_u8(a,vdupq_n_u8(15)),vandq_u8(vshlq_n_u8(h,4),mask));
    auto hi=vorrq_u8(vshrq_n_u8(a,4),vandq_u8(h,mask));
    return {vreinterpretq_s8_u8(vsubq_u8(lo,sub)),vreinterpretq_s8_u8(vsubq_u8(hi,sub))};
}
static inline int16x8_t dot16(int8x16_t a, int8x16_t b) {
    return vmlal_high_s8(vmull_s8(vget_low_s8(a),vget_low_s8(b)),a,b);
}
static inline int32x4_t dot4(I8Pair w, I8Pair x) {
    return vpaddlq_s16(vaddq_s16(dot16(w.lo,x.lo),dot16(w.hi,x.hi)));
}
static inline int32x4_t dot6(I8Pair w, I8Pair x, const int8_t *s) {
    int16x8_t p=vpaddq_s16(dot16(w.lo,x.lo),dot16(w.hi,x.hi));
    return vmlal_high_n_s16(vmull_n_s16(vget_low_s16(p),s[0]),p,s[1]);
}
static inline int32x4_t dot_wide(const int16_t *w, I8Pair x) {
    int32x4_t a=vdupq_n_s32(0);
    auto add8=[&a](const int16_t *p,int8x8_t v) {
        auto y=vmovl_s8(v), z=vld1q_s16(p);
        a=vmlal_s16(a,vget_low_s16(y),vget_low_s16(z));
        a=vmlal_high_s16(a,y,z);
    };
    add8(w,vget_low_s8(x.lo)); add8(w+8,vget_high_s8(x.lo));
    add8(w+16,vget_low_s8(x.hi)); add8(w+24,vget_high_s8(x.hi));
    return a;
}

struct Input { int8_t x[32]; float scale; };
using Inputs=std::array<Input,MaxBatch>;
template<class T> struct Traits;
template<int B> struct Traits<Q4<B>> { static constexpr int groups=1, bytes=18, bits=B; };
template<int B> struct Traits<Q6<B>> { static constexpr int groups=8, bytes=210, bits=B; };

// Decompress once per group. All positions use independent int8 and float scales.
template<class T, int M> static void kernel(const T *t, int count, const std::array<Input, M> *x, float *out) {
    constexpr int G=Traits<T>::groups, B=Traits<T>::bits;
    float32x4_t a[M]{};
    for (int i=0; i<count; ++i) {
        auto d=vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].d)));
        for (int g=0; g<G; ++g) {
            int32x4_t partial[M][4];
            I8Pair v[M];
            for (int m=0; m<M; ++m) v[m]=load8(x[i*G+g][m].x);
            for (int r=0; r<4; ++r) {
                if constexpr (G==1) {
                    auto w=B==4 ? load4(t[i].w[r]) : load8(t[i].w[r]);
                    for (int m=0; m<M; ++m) partial[m][r]=dot4(w,v[m]);
                } else if constexpr (B==16) {
                    for (int m=0; m<M; ++m) partial[m][r]=dot_wide(t[i].w[g][r],v[m]);
                } else {
                    auto p=t[i].w[g][r];
                    auto w=B==6 ? load6(p) : load8(reinterpret_cast<const int8_t *>(p));
                    for (int m=0; m<M; ++m) partial[m][r]=dot6(w,v[m],t[i].scales[g][r]);
                }
            }
            for (int m=0; m<M; ++m) {
                auto p=partial[m];
                auto sum=vpaddq_s32(vpaddq_s32(p[0],p[1]),vpaddq_s32(p[2],p[3]));
                auto scale=vmulq_n_f32(d,x[i*G+g][m].scale);
                a[m]=vfmaq_f32(a[m],vcvtq_f32_s32(sum),scale);
            }
        }
    }
    for (int m=0; m<M; ++m) vst1q_f32(out+4*m,a[m]);
}

static float reference(const uint8_t *row, Shape s, const Inputs *x, int m) {
    float acc=0;
    for (int i=0; i<s.k; i+=32) {
        auto p=row+(s.head ? i/256*210 : i/32*18);
        auto &v=x[i/32][m];
        int sum=0;
        for (int j=0; j<32; ++j) {
            int index=s.head ? i%256+j : j;
            int sc=s.head ? signed_byte(p[192+index/16]) : 1;
            sum+=code(p,index,s.head)*sc*v.x[j];
        }
        float scale=half_value(bits(p+(s.head?208:0)))*v.scale;
        acc=std::fma(float(sum),scale,acc);
    }
    return acc;
}

template<class T,int M> static void trial(Shape s, const Bytes &raw, const std::vector<T> &w,
        const Inputs *x, Pool &pool, int threads, int reps) {
    constexpr int G=Traits<T>::groups;
    const int count=s.k/(32*G);
    // Keep the M=1 activation footprint at 13.5 KiB even for K=12288.
    std::vector<std::array<Input,M>> compact(s.k/32);
    for (int i=0; i<s.k/32; ++i) std::copy_n(x[i].begin(),M,compact[i].begin());
    std::vector<float> out(s.rows*M);
    auto run=[&](int worker) {
        int start=(s.rows/4)*worker/threads, end=(s.rows/4)*(worker+1)/threads;
        for (int i=start; i<end; ++i) kernel<T,M>(&w[i*count],count,compact.data(),&out[i*4*M]);
    };
    pool.run(run);
    for (int i=0; i<s.sample_rows; ++i) {
        for (int m=0; m<M; ++m) {
            float expected=reference(&raw[i*s.stride()],s,x,m);
            float got=out[(i/4)*4*M+4*m+i%4];
            if (!std::isfinite(got) || got!=expected)
                throw std::runtime_error(std::string("NEON/reference mismatch: ")+s.name);
        }
    }
    std::vector<double> ms;
    for (int rep=0; rep<reps; ++rep) {
        auto start=Clock::now();
        pool.run(run);
        ms.push_back(std::chrono::duration<double,std::milli>(Clock::now()-start).count());
    }
    std::sort(ms.begin(),ms.end());
    double med=(ms[reps/2]+ms[(reps-1)/2])*0.5;
    double p95=ms[(95*reps+99)/100-1];
    std::cout << s.name << ',' << Traits<T>::bits << ',' << threads << ',' << M << ','
              << s.k << ',' << s.rows << ',' << w.size()*sizeof(T) << ',' << med << ','
              << p95 << ',' << (double(s.k)*s.rows*M/1e6/med) << ','
              << (w.size()*sizeof(T)/1e6/med) << '\n' << std::flush;
}

template<class T> static void test(Shape s, const Bytes &raw, const Inputs *x,
                                    Pool &pool, int threads, int reps) {
    int count=s.k/(32*Traits<T>::groups);
    std::vector<T> w((s.rows/4)*count);
    for (int row=0; row<s.rows; ++row) {
        auto p=&raw[(row%s.sample_rows)*s.stride()];
        for (int i=0; i<count; ++i)
            pack(w[(row/4)*count+i],row%4,p+i*Traits<T>::bytes);
    }
    trial<T,1>(s,raw,w,x,pool,threads,reps);
    trial<T,2>(s,raw,w,x,pool,threads,reps);
    trial<T,3>(s,raw,w,x,pool,threads,reps);
}

int main(int argc,char **argv) try {
    int threads=argc>1 ? std::stoi(argv[1]) : 4;
    int reps=argc>2 ? std::stoi(argv[2]) : 7;
    if (argc>4 || threads<1 || threads>4 || reps<1 || reps>1000)
        throw std::runtime_error("usage: e2b-probe [1..4 threads] [1..1000 repetitions] [E2B.gguf]");
    std::ifstream file;
    if (argc>3) {
        file.open(argv[3],std::ios::binary|std::ios::ate);
        char magic[4]{};
        if (!file || file.tellg()!=std::streamoff(3349516256LL) ||
            !file.seekg(0).read(magic,4) || std::memcmp(magic,"GGUF",4))
            throw std::runtime_error("expected pinned E2B GGUF; verify digest before running");
    }
    std::cerr << (file.is_open() ? "GGUF row samples" : "synthetic weights")
              << ", synthetic A8, sample rows repeated in separate storage; projection timings only\n";
    Pool pool(threads);
    std::cout << "shape,storage_bits,threads,positions,k,rows,panel_bytes,median_ms,p95_ms,gmac_s,panel_gb_s\n";
    for (Shape s : {Shape{"gate",1536,12288,64,2632247648LL,false},
                    Shape{"down",12288,1536,64,2621630816LL,false},
                    Shape{"head",1536,16384,1024,1970107264LL,true}}) {
        Bytes raw=samples(s,file);
        std::mt19937 gen(1234);
        std::vector<Inputs> x(s.k/32);
        for (auto &block:x) for (auto &v:block) {
            for (auto &a:v.x) a=int(gen()%255)-127;
            v.scale=float(1+gen()%127)/4096.f;
        }
        if (!s.head) {
            test<Q4<4>>(s,raw,x.data(),pool,threads,reps);
            test<Q4<8>>(s,raw,x.data(),pool,threads,reps);
        } else {
            test<Q6<6>>(s,raw,x.data(),pool,threads,reps);
            test<Q6<8>>(s,raw,x.data(),pool,threads,reps);
            test<Q6<16>>(s,raw,x.data(),pool,threads,reps);
        }
    }
} catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
