// Each bank binds the existing gate, up and down projections read-only
// in the kernel. Metal owns the lifetime of the private file mappings.
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <mlx/array.h>
#include <mlx/primitives.h>
#include <mlx/backend/metal/device.h>
#include <mlx/ops.h>
#include <mlx/utils.h>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

namespace nb = nanobind;
namespace mx = mlx::core;
namespace {
constexpr unsigned experts = 256, weights = 131072, params = 8192;
constexpr unsigned stride = weights + 2 * params;
constexpr unsigned gather_threads = 256, direct_threads = 64;
struct Bank {
    std::vector<NS::SharedPtr<MTL::Buffer>> views;
    unsigned offsets[9];
    size_t mapped_bytes = 0;
    Bank(int fd, const std::vector<size_t>& starts) {
        struct stat info;
        if (starts.size()!=9 || fstat(fd,&info) || !S_ISREG(info.st_mode))
            throw std::invalid_argument("Invalid expert shard");
        auto device = mx::metal::device(mx::Device::gpu).mtl_device();
        size_t page = getpagesize();
        for (int i=0; i<9; ++i) {
            // The safetensors header can leave even U32 rows unaligned.
            // Include a guard word for the final two-word reconstruction.
            const size_t start = starts[i], off = start % page;
            size_t bytes = experts * (i%3 == 0 ? weights : params) * sizeof(unsigned);
            if (start > size_t(info.st_size) || bytes + 4 > size_t(info.st_size)-start)
                throw std::invalid_argument("Expert tensor outside shard");
            size_t length = ((bytes + off + 4 + page-1) / page) * page;
            void* p = mmap(nullptr,length,PROT_READ|PROT_WRITE,MAP_PRIVATE,fd,start-off);
            if (p == MAP_FAILED) throw std::runtime_error("Cannot map expert rows");
            auto buf = device->newBuffer(p,length,MTL::ResourceStorageModeShared,
                ^(void* ptr, NS::UInteger n) { munmap(ptr,n); });
            if (!buf) {
                munmap(p,length);
                throw std::runtime_error("Cannot bind expert rows to Metal");
            }
            views.push_back(NS::TransferPtr(buf));
            offsets[i] = off;
            mapped_bytes += length;
        }
    }
};

const char* source = R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void axiom_expert_rows(device const uint* ids [[buffer(0)]],
                              device uint4* out [[buffer(1)]],
                              device const uint* src0 [[buffer(2)]],
                              device const uint* src1 [[buffer(3)]],
                              device const uint* src2 [[buffer(4)]],
                              device const uint* src3 [[buffer(5)]],
                              device const uint* src4 [[buffer(6)]],
                              device const uint* src5 [[buffer(7)]],
                              device const uint* src6 [[buffer(8)]],
                              device const uint* src7 [[buffer(9)]],
                              device const uint* src8 [[buffer(10)]],
                              constant uint* offsets [[buffer(11)]],
                              constant uint& count [[buffer(12)]],
                              constant uint& parts [[buffer(13)]],
                              uint2 gid [[thread_position_in_grid]]) {
    device const uint* src[] = {src0, src1, src2, src3, src4, src5, src6, src7, src8};
    // One thread copies four packed words per projection. Quantized
    // weights use 131072 words per expert, scales and biases 8192 each.
    uint j = gid.x * 4, slot = gid.y;
    uint field = j < 131072 ? 0 : (j < 139264 ? 1 : 2);
    uint width = field == 0 ? 131072 : 8192;
    uint pos = field == 0 ? j : (j-131072)%8192;
    uint base = (j-pos)*count;
    // The pinned router produces [0, 256). Bound all source accesses.
    uint route = ids[slot];
    uint id = route & 255;
    // Bit 0 selects gate/up, bit 1 down. The legacy gather asks for both.
    for (uint kind=(parts & 1) ? 0 : 2; kind < ((parts & 2) ? 3 : 2); ++kind) {
        uint k = kind*3+field;
        uint byte = offsets[k];
        uint index = (byte>>2)+id*width+pos;
        uint shift = (byte&3)*8;
        // A masked-out row is unreachable in the sorted matrix product.
        // Zero it without fetching the corresponding file-backed weights.
        uint4 value = 0;
        if (route < 256) {
            device const uint* p = src[k] + index;
            uint4 first = uint4(p[0], p[1], p[2], p[3]);
            value = first >> shift;
            if (shift) value |= uint4(first.yzw, p[4]) << (32-shift);
        }
        // Gate and up are interleaved per slot, down follows both.
        uint dst = kind < 2 ? base*2 + (slot*2+kind)*width : (parts == 3 ? 294912*count : 0)+base+slot*width;
        out[(dst+pos)/4] = value;
    }
}

// Routed affine 4-bit matrix-vector products. Keep the same block
// and reduction order as the pinned MLX-LM projections (16 inputs/lane).
inline float bf(device const uchar* a, uint index) {
    return as_type<float>((uint(a[index * 2]) << 16) | (uint(a[index * 2 + 1]) << 24));
}

kernel void axiom_direct(device const uint* ids [[buffer(0)]],
                         device bfloat* out [[buffer(1)]],
                         device const uchar* gw [[buffer(2)]],
                         device const uchar* gs [[buffer(3)]],
                         device const uchar* gb [[buffer(4)]],
                         device const uchar* uw [[buffer(5)]],
                         device const uchar* us [[buffer(6)]],
                         device const uchar* ub [[buffer(7)]],
                         device const uchar* dw [[buffer(8)]],
                         device const uchar* ds [[buffer(9)]],
                         device const uchar* db [[buffer(10)]],
                         constant uint* offsets [[buffer(11)]],
                         constant uint& cols [[buffer(12)]],
                         device const bfloat* x [[buffer(13)]],
                         constant uint& per_route [[buffer(14)]],
                         uint2 group [[threadgroup_position_in_grid]],
                         uint simd [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    uint row = group.x * 8 + simd * 4;
    uint route = group.y;
    uint expert = ids[route] & 255;
    bool down = cols == 512;
    bool up = row >= 512;
    uint bank = down ? 6 : (up ? 3 : 0);
    device const uchar* w = (down ? dw : up ? uw : gw) + offsets[bank];
    device const uchar* s = (down ? ds : up ? us : gs) + offsets[bank + 1];
    device const uchar* b = (down ? db : up ? ub : gb) + offsets[bank + 2];
    uint base = expert * 1048576 + (down ? row : row % 512) * cols;
    float sums[4] = {};
    for (uint block = 0; block < cols; block += 512) {
        uint k = block + lane * 16;
        device const bfloat* values = x + (per_route ? route * cols : 0) + k;
        float a[16], total = 0;
        for (uint j = 0; j < 16; j += 4) {
            total += float(values[j]) + float(values[j+1]) + float(values[j+2]) + float(values[j+3]);
            for (uint t = 0; t < 4; ++t)
                a[j+t] = float(values[j+t]) / float(1u << (4*t));
        }
        for (uint r = 0; r < 4; ++r) {
            uint start = base + r * cols + k;
            device const uchar* q = w + start/2;
            float dot = 0;
            for (uint j = 0; j < 16; j += 4) {
                uint packed = uint(q[j/2]) | (uint(q[j/2+1]) << 8);
                dot += a[j] * (packed & 15) + a[j+1] * (packed & 240)
                     + a[j+2] * (packed & 3840) + a[j+3] * (packed & 61440);
            }
            sums[r] += bf(s, start/64) * dot + total * bf(b, start/64);
        }
    }
    for (uint r = 0; r < 4; ++r) {
        float v = simd_sum(sums[r]);
        if (!lane) out[route * (down ? 2048 : 1024) + row + r] = bfloat(v);
    }
}
)MSL";

// One GPU for the pinned MLX backend. Keep only the two pipelines, never a
// second set of weights, a second queue or a second copy of MLX's library.
struct ExpertPipelines {
    NS::SharedPtr<MTL::ComputePipelineState> gather, direct;
    bool supported = false;
    const char* fallback = "macos";

    explicit ExpertPipelines(MTL::Device* device) {
        if (__builtin_available(macOS 26.0, *)) {
            supported = device->supportsFamily(MTL::GPUFamilyMetal4);
        } else {
            return;
        }
        fallback = "gpu-family";
        if (!supported) return;
        const char* requested = std::getenv("AXIOM_METAL4");
        if (requested && !std::strcmp(requested, "0")) {
            fallback = "disabled";
            return;
        }

        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        auto config = NS::TransferPtr(MTL4::CompilerDescriptor::alloc()->init());
        NS::Error* error = nullptr;
        auto compiler = NS::TransferPtr(device->newCompiler(config.get(), &error));
        fallback = "compiler";
        if (!compiler) return;

        auto options = NS::TransferPtr(MTL::CompileOptions::alloc()->init());
        options->setLanguageVersion(MTL::LanguageVersion4_0);
        options->setMathMode(MTL::MathModeSafe);  // Match MLX 0.33.0.
        auto desc = NS::TransferPtr(MTL4::LibraryDescriptor::alloc()->init());
        desc->setOptions(options.get());
        desc->setSource(NS::String::string(source, NS::UTF8StringEncoding));
        auto library = NS::TransferPtr(compiler->newLibrary(desc.get(), &error));
        fallback = "library";
        if (!library) return;

        auto build = [&](const char* name, unsigned threads) {
            auto fn = NS::TransferPtr(MTL4::LibraryFunctionDescriptor::alloc()->init());
            fn->setLibrary(library.get());
            fn->setName(NS::String::string(name, NS::UTF8StringEncoding));
            auto spec = NS::TransferPtr(MTL4::ComputePipelineDescriptor::alloc()->init());
            spec->setComputeFunctionDescriptor(fn.get());
            spec->setRequiredThreadsPerThreadgroup(MTL::Size(threads, 1, 1));
            return NS::TransferPtr(compiler->newComputePipelineState(spec.get(), nullptr, &error));
        };
        // Publish both or neither. The direct kernel assumes two 32-lane groups.
        fallback = "pipeline";
        auto staged = build("axiom_expert_rows", gather_threads);
        if (!staged || staged->maxTotalThreadsPerThreadgroup() < gather_threads) return;
        auto routed = build("axiom_direct", direct_threads);
        if (!routed || routed->threadExecutionWidth() != 32 ||
            routed->maxTotalThreadsPerThreadgroup() < direct_threads) return;
        gather = std::move(staged);
        direct = std::move(routed);
        fallback = "";
    }

    MTL::ComputePipelineState* select(mx::metal::Device& dev, bool routed) const {
        if (direct) return routed ? direct.get() : gather.get();
        auto lib = dev.get_library("axiom_expert_rows", [] { return std::string(source); });
        return dev.get_kernel(routed ? "axiom_direct" : "axiom_expert_rows", lib);
    }
};

const ExpertPipelines& pipelines(mx::metal::Device& dev) {
    static const ExpertPipelines selected(dev.mtl_device());
    return selected;
}

struct Gather final: mx::UnaryPrimitive {
    std::shared_ptr<Bank> bank;
    unsigned parts;
    Gather(mx::Stream s, std::shared_ptr<Bank> b, unsigned mask = 3):
        UnaryPrimitive(s), bank(std::move(b)), parts(mask) {}
    const char* name() const override { return "AxiomExpertRows"; }
    void eval_cpu(const std::vector<mx::array>&,mx::array&) override {
        throw std::runtime_error("Metal required");
    }
    void eval_gpu(const std::vector<mx::array>& inputs,mx::array& out) override {
        auto& dev = mx::metal::device(device());
        bool direct = inputs.size() == 2;
        auto pipeline = pipelines(dev).select(dev, direct);
        auto& enc = mx::metal::get_command_encoder(stream());
        out.set_data(mx::allocator::malloc(out.nbytes()));
        enc.set_compute_pipeline_state(pipeline);
        enc.set_input_array(inputs[0],0);
        enc.set_output_array(out,1);
        for(int i=0;i<9;i++) enc.set_buffer(bank->views[i].get(),2+i);
        enc.set_bytes(bank->offsets,9,11);
        unsigned count = inputs[0].size();
        if (direct) {
            unsigned cols = inputs[1].shape(-1);
            enc.set_bytes(cols, 12);
            enc.set_input_array(inputs[1], 13);
            unsigned per_route = inputs[1].size() != 2048;
            enc.set_bytes(per_route, 14);
        } else {
            enc.set_bytes(count, 12);
            enc.set_bytes(parts, 13);
        }
        // An async decode may outlive its model after cancellation.
        auto command = enc.get_command_buffer();
        if (!command->retainedReferences()) {
            auto keep = bank;
            command->addCompletedHandler(^(MTL::CommandBuffer*) { (void)keep; });
        }
        if (direct)
            enc.dispatch_threadgroups(MTL::Size(out.shape(-1)/8, count, 1), MTL::Size(direct_threads,1,1));
        else
            enc.dispatch_threads(MTL::Size(stride/4,count,1),MTL::Size(gather_threads,1,1));
    }
};
struct Rows {
    std::shared_ptr<Bank> bank;
    Rows(int fd,const std::vector<size_t>& starts):bank(std::make_shared<Bank>(fd,starts)) {}
    mx::array direct(const mx::array& ids, const mx::array& x) {
        if (ids.dtype() != mx::uint32 || ids.size() != 8 || x.dtype() != mx::bfloat16 ||
            !x.ndim() || !((x.shape(-1) == 2048 && x.size() == 2048) ||
                           (x.shape(-1) == 512 && x.size() == 4096)))
            throw std::invalid_argument("Unexpected 35B decode projection");
        auto stream = mx::default_stream(mx::Device::gpu);
        return mx::array({1,1,8,1,x.shape(-1) == 512 ? 2048 : 1024}, mx::bfloat16,
            std::make_shared<Gather>(stream,bank),
            {mx::contiguous(ids,false,stream),mx::contiguous(x,false,stream)});
    }
    mx::array prefill(const mx::array& ids, const mx::array& x) {
        if (ids.dtype() != mx::uint32 || ids.ndim() != 1 || ids.size() < 64 ||
            ids.size() >= 1024 || ids.size() % 8 || x.dtype() != mx::bfloat16 ||
            x.ndim() != 3 || x.shape(0) != ids.size() || x.shape(1) != 1 ||
            (x.shape(2) != 2048 && x.shape(2) != 512))
            throw std::invalid_argument("Unexpected sorted 35B prefill projection");
        auto stream = mx::default_stream(mx::Device::gpu);
        return mx::array({int(ids.size()), 1, x.shape(-1) == 2048 ? 1024 : 2048}, mx::bfloat16,
            std::make_shared<Gather>(stream,bank),
            {mx::contiguous(ids,false,stream),mx::contiguous(x,false,stream)});
    }
    mx::array gather(const mx::array& ids) { return stage(ids, 3); }
    mx::array projection(const mx::array& ids, bool pair) { return stage(ids, pair ? 1 : 2); }
private:
    mx::array stage(const mx::array& ids, unsigned parts) {
        if (ids.dtype()!=mx::uint32 || ids.size()==0 || ids.size()>experts)
            throw std::invalid_argument("Expected 1-256 uint32 routes");
        auto stream=mx::default_stream(mx::Device::gpu);
        unsigned projections = (parts & 1 ? 2 : 0) + (parts & 2 ? 1 : 0);
        return mx::array({int(ids.size()*projections*stride)},mx::uint32,
            std::make_shared<Gather>(stream,bank,parts),{mx::contiguous(ids,false,stream)});
    }
};
}
int axiom_power(bool& low);
NB_MODULE(_axiom_gather,m) {
    m.def("metal_info", [] {
        const auto& p = pipelines(mx::metal::device(mx::Device::gpu));
        nb::dict info;
        info["metal4_supported"] = p.supported;
        info["compiler"] = p.direct ? "metal4" : "mlx";
        info["msl"] = p.direct ? "4.0" : "mlx-default";
        info["submission"] = "mlx";
        info["fallback"] = p.fallback;
        return info;
    });
    m.def("memory", [] {
        int level = -1;
        xsw_usage swap{};
        size_t n = sizeof(level), bytes = sizeof(swap);
        if (sysctlbyname("kern.memorystatus_level", &level, &n, nullptr, 0)
            || n != sizeof(level) || level < 0 || level > 100
            || sysctlbyname("vm.swapusage", &swap, &bytes, nullptr, 0)
            || bytes != sizeof(swap) || swap.xsu_used > swap.xsu_total)
            throw std::runtime_error("Unavailable memory reading");
        return nb::make_tuple(level, swap.xsu_used);
    });
    m.def("power", [] {
        bool low = false;
        int thermal = axiom_power(low);
        return nb::make_tuple(thermal, low);
    });
    nb::class_<Rows>(m, "Rows")
        .def(nb::init<int, const std::vector<size_t>&>())
        .def_prop_ro("mapped_bytes", [](const Rows& r) { return r.bank->mapped_bytes; })
        .def("prefill", &Rows::prefill)
        .def("direct", &Rows::direct)
        .def("projection", &Rows::projection)
        .def("gather", &Rows::gather);
}
