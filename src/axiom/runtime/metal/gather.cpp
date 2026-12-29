// Each bank binds the existing gate, up and down projections read-only
// in the kernel. Metal owns the lifetime of the private file mappings.
#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <mlx/array.h>
#include <mlx/primitives.h>
#include <mlx/backend/metal/device.h>
#include <mlx/ops.h>
#include <mlx/utils.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace nb = nanobind;
namespace mx = mlx::core;
namespace {
constexpr unsigned experts = 256, weights = 131072, params = 8192;
constexpr unsigned stride = weights + 2 * params;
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
                              device uint* out [[buffer(1)]],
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
                              uint2 gid [[thread_position_in_grid]]) {
    device const uint* src[] = {src0, src1, src2, src3, src4, src5, src6, src7, src8};
    // One thread copies a packed word from each projection. Quantized
    // weights use 131072 words per expert, scales and biases 8192 each.
    uint j = gid.x, slot = gid.y;
    uint field = j < 131072 ? 0 : (j < 139264 ? 1 : 2);
    uint width = field == 0 ? 131072 : 8192;
    uint pos = field == 0 ? j : (j-131072)%8192;
    uint base = (j-pos)*count;
    // The pinned router produces [0, 256). Bound all source accesses.
    uint id = ids[slot] & 255;
    for (uint kind=0;kind<3;kind++) {
        uint k = kind*3+field;
        uint byte = offsets[k];
        uint index = (byte>>2)+id*width+pos;
        uint shift = (byte&3)*8;
        uint value = src[k][index] >> shift;
        if (shift) value |= src[k][index+1] << (32-shift);
        // Gate and up are interleaved per slot, down follows both.
        uint dst = kind < 2 ? base*2 + (slot*2+kind)*width : 294912*count+base+slot*width;
        out[dst+pos] = value;
    }
}
)MSL";

struct Gather final: mx::UnaryPrimitive {
    std::shared_ptr<Bank> bank;
    Gather(mx::Stream s,std::shared_ptr<Bank> b): UnaryPrimitive(s), bank(std::move(b)) {}
    const char* name() const override { return "AxiomExpertRows"; }
    void eval_cpu(const std::vector<mx::array>&,mx::array&) override {
        throw std::runtime_error("Metal required");
    }
    void eval_gpu(const std::vector<mx::array>& inputs,mx::array& out) override {
        auto& dev = mx::metal::device(device());
        auto lib = dev.get_library("axiom_expert_rows", [] { return std::string(source); });
        auto& enc = mx::metal::get_command_encoder(stream());
        out.set_data(mx::allocator::malloc(out.nbytes()));
        enc.set_compute_pipeline_state(dev.get_kernel("axiom_expert_rows",lib));
        enc.set_input_array(inputs[0],0);
        enc.set_output_array(out,1);
        for(int i=0;i<9;i++) enc.set_buffer(bank->views[i].get(),2+i);
        enc.set_bytes(bank->offsets,9,11);
        unsigned count = inputs[0].size();
        enc.set_bytes(count,12);
        // An async decode may outlive its model after cancellation.
        auto command = enc.get_command_buffer();
        if (!command->retainedReferences()) {
            auto keep = bank;
            command->addCompletedHandler(^(MTL::CommandBuffer*) { (void)keep; });
        }
        enc.dispatch_threads(MTL::Size(stride,count,1),MTL::Size(256,1,1));
    }
};
struct Rows {
    std::shared_ptr<Bank> bank;
    Rows(int fd,const std::vector<size_t>& starts):bank(std::make_shared<Bank>(fd,starts)) {}
    mx::array gather(const mx::array& ids) {
        if (ids.dtype()!=mx::uint32 || ids.size()==0 || ids.size()>experts)
            throw std::invalid_argument("Expected 1-256 uint32 routes");
        auto stream=mx::default_stream(mx::Device::gpu);
        return mx::array({int(ids.size()*3*stride)},mx::uint32,
            std::make_shared<Gather>(stream,bank),{mx::contiguous(ids,false,stream)});
    }
};
}
NB_MODULE(_axiom_gather,m) {
    nb::class_<Rows>(m, "Rows")
        .def(nb::init<int, const std::vector<size_t>&>())
        .def_prop_ro("mapped_bytes", [](const Rows& r) { return r.bank->mapped_bytes; })
        .def("gather", &Rows::gather);
}
