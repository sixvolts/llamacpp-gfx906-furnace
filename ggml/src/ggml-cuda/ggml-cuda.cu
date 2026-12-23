#include "ggml-cuda.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ggml-cuda/allreduce.cuh"
#include "ggml-cuda/common.cuh"
#include "ggml-cuda/qsa-mask.cuh"
#include "ggml-cuda/graph.cuh"
#include "ggml-cuda/acc.cuh"
#include "ggml-cuda/add-id.cuh"
#include "ggml-cuda/arange.cuh"
#include "ggml-cuda/argmax.cuh"
#include "ggml-cuda/argsort.cuh"
#include "ggml-cuda/batch-copy.cuh"
#include "ggml-cuda/binbcast.cuh"
#include "ggml-cuda/clamp.cuh"
#include "ggml-cuda/col2im-1d.cuh"
#include "ggml-cuda/concat.cuh"
#include "ggml-cuda/conv-transpose-1d.cuh"
#include "ggml-cuda/conv2d.cuh"
#include "ggml-cuda/conv2d-dw.cuh"
#include "ggml-cuda/conv2d-transpose.cuh"
#include "ggml-cuda/conv3d.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/count-equal.cuh"
#include "ggml-cuda/repack-gcn.cuh"
#include "ggml-cuda/cpy.cuh"
#include "ggml-cuda/cross-entropy-loss.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/diag.cuh"
#include "ggml-cuda/fattn.cuh"
#include "ggml-cuda/fp8.cuh"
#include "ggml-cuda/fwht.cuh"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/im2col.cuh"
#include "ggml-cuda/internal-ops.cuh"
#include "ggml-cuda/mmf.cuh"
#include "ggml-cuda/mmq.cuh"
#include "ggml-cuda/mmq-few.cuh"
#include "ggml-cuda/mmvf.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/moe-weighted-reduction.cuh"
#include "ggml-cuda/norm.cuh"
#include "ggml-cuda/l2clip.cuh"
#include "ggml-cuda/situ.cuh"
#include "ggml-cuda/loopctl.cuh"
#include "ggml-cuda/mixprep.cuh"
#include "ggml-cuda/relbias.cuh"
#include "ggml-cuda/convstore.cuh"
#include "ggml-cuda/opt-step-adamw.cuh"
#include "ggml-cuda/opt-step-sgd.cuh"
#include "ggml-cuda/out-prod.cuh"
#include "ggml-cuda/pad.cuh"
#include "ggml-cuda/pool2d.cuh"
#include "ggml-cuda/pool1d.cuh"
#include "ggml-cuda/quantize.cuh"
#include "ggml-cuda/rope.cuh"
#include "ggml-cuda/roll.cuh"
#include "ggml-cuda/scale.cuh"
#include "ggml-cuda/sleep.cuh"
#include "ggml-cuda/snake.cuh"
#include "ggml-cuda/softcap.cuh"
#include "ggml-cuda/softmax.cuh"
#include "ggml-cuda/ssm-conv.cuh"
#include "ggml-cuda/ssm-scan.cuh"
#include "ggml-cuda/sum.cuh"
#include "ggml-cuda/sumrows.cuh"
#include "ggml-cuda/top-k.cuh"
#include "ggml-cuda/mean.cuh"
#include "ggml-cuda/tsembd.cuh"
#include "ggml-cuda/topk-moe.cuh"
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/upscale.cuh"
#include "ggml-cuda/wkv.cuh"
#include "ggml-cuda/gla.cuh"
#include "ggml-cuda/gated_delta_net.cuh"
#include "ggml-cuda/dsv4-hc.cuh"
#include "ggml-cuda/set.cuh"
#include "ggml-cuda/set-rows.cuh"
#include "ggml-cuda/pad_reflect_1d.cuh"
#include "ggml-cuda/solve_tri.cuh"
#include "ggml-cuda/tri.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/fill.cuh"
#include "ggml-cuda/lightning-indexer.cuh"
#include "ggml-cuda/top-k-mask.cuh"
#include "ggml-cuda/dflash2-conv.cuh"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cinttypes>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cfloat>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "ggml-backend-dl.h"
#include <nvml.h>
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static_assert(sizeof(half) == sizeof(ggml_fp16_t), "wrong fp16 size");

#define GGML_LOG_WARN_ONCE(str) \
    { static std::once_flag warn_flag; std::call_once(warn_flag, []() { GGML_LOG_WARN(str); }); }

[[noreturn]]
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    int id = -1; // in case cudaGetDevice fails
    (void)cudaGetDevice(&id);

    GGML_LOG_ERROR(GGML_CUDA_NAME " error: %s\n", msg);
    GGML_LOG_ERROR("  current device: %d, in function %s at %s:%d\n", id, func, file, line);
    GGML_LOG_ERROR("  %s\n", stmt);
    // abort with GGML_ABORT to get a stack trace
    GGML_ABORT(GGML_CUDA_NAME " error");
}

// map a (possibly virtual) device id to the physical CUDA device that backs it
static int ggml_cuda_get_physical_device(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_device;
}

// this is faster on Windows
// probably because the Windows CUDA libraries forget to make this check before invoking the drivers
void ggml_cuda_set_device(int device) {
    // translate the (possibly virtual) device id to the physical CUDA device that backs it
    const int physical_device = ggml_cuda_get_physical_device(device);

    int current_device;
    CUDA_CHECK(cudaGetDevice(&current_device));

    if (physical_device == current_device) {
        return;
    }

    CUDA_CHECK(cudaSetDevice(physical_device));
}

int ggml_cuda_get_device() {
    int id;
    CUDA_CHECK(cudaGetDevice(&id));
    return id;
}

static bool ggml_cuda_env_flag(const char * name) {
    const char * env = getenv(name);
    return env != nullptr && std::atoi(env) != 0;
}

static int ggml_cuda_env_int(const char * name, int default_value) {
    const char * env = getenv(name);
    return env != nullptr ? std::atoi(env) : default_value;
}

static bool ggml_cuda_env_set(const char * name) {
    return getenv(name) != nullptr;
}

static bool ggml_cuda_unified_memory_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_ENABLE_UNIFIED_MEMORY");
    return enabled;
}

static bool ggml_cuda_pinned_memory_disabled() {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_NO_PINNED");
    return disabled;
}

static bool ggml_cuda_register_host_enabled() {
#if defined(_WIN32) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int def = 1;
#else
    // pinning the mmap'd model hung or slowed some Linux systems (#6149), and the open kernel modules cannot pin read-only memory
    const int def = 0;
#endif
    static const bool enabled = ggml_cuda_env_int("GGML_CUDA_REGISTER_HOST", def) != 0 && !ggml_cuda_pinned_memory_disabled();
    return enabled;
}

static bool ggml_cuda_fusion_disabled() {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_DISABLE_FUSION");
    return disabled;
}

static bool ggml_cuda_p2p_enabled() {
    static const bool enabled = ggml_cuda_env_set("GGML_CUDA_P2P");
    return enabled;
}

bool ggml_cuda_pool_debug_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_POOL_DEBUG");
    return enabled;
}

static int ggml_cuda_op_offload_min_batch() {
    static const int min_batch = ggml_cuda_env_int("GGML_OP_OFFLOAD_MIN_BATCH", 32);
    return min_batch;
}

static cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device) {
    ggml_cuda_set_device(device);
    cudaError_t err;
    if (ggml_cuda_unified_memory_enabled()) {
        err = cudaMallocManaged(ptr, size);
#if defined(GGML_USE_HIP)
        if (err == hipSuccess) {
            // hipMemAdviseSetCoarseGrain is an optional performance hint;
            // ignore errors (e.g. hipErrorInvalidValue on some APU/iGPU configs).
            (void)cudaMemAdvise(*ptr, size, hipMemAdviseSetCoarseGrain, device);
            (void)hipGetLastError(); // clear any error
        }

        // fall back to cudaMalloc if not supported (e.g. on Windows)
        if (err == hipErrorNotSupported) {
            static bool warned_unsupported = false;
            if (!warned_unsupported) {
                GGML_LOG_WARN("hipMallocManaged unsupported, falling back to hipMalloc.\n");
                warned_unsupported = true;
            }

            err = cudaMalloc(ptr, size);
        }
#endif // defined(GGML_USE_HIP)
    } else {
        err = cudaMalloc(ptr, size);
    }
    return err;
}

#if defined(GGML_USE_HIP)
static int ggml_cuda_parse_id(const char * devName) {
    // A list of possible Target IDs can be found under the rocclr/clr repo in device.cpp
    // these values are not stable so this is susceptible to breakage
    // https://github.com/ROCm/clr/blob/amd-staging/rocclr/device/device.cpp
    // Extract the base architecture model ("gfx908:sramecc+:xnack-" -> "908")
    std::string archName = devName;
    archName.erase(0, 3);
    archName = archName.substr(0, archName.find(':'));

    const auto hex = [](const std::string & s) { return (int) strtoul(s.c_str(), nullptr, 16); };

    int cc = 0;

    // tease out the version information
    if (archName.size() > 8) {
        // versions labeled generic use '-' as delimiter
        if (archName.compare(archName.size() - 8, 8, "-generic") == 0) {
            archName.resize(archName.size() - 8);
            const size_t sep = archName.find('-');
            cc = 0x100 * hex(archName.substr(0, sep));
            if (sep != std::string::npos) {
                cc += 0x10 * hex(archName.substr(sep + 1));
            }
        }
    } else if (archName.size() >= 3) {
        // ordinary IDs are the version in hex
        cc = hex(archName);
    }

    return GGML_CUDA_CC_OFFSET_AMD + cc;
}
#endif // defined(GGML_USE_HIP)

static ggml_cuda_device_info ggml_cuda_init() {
    ggml_cuda_device_info info = {};

    cudaError_t err = cudaGetDeviceCount(&info.physical_device_count);
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: failed to initialize " GGML_CUDA_NAME ": %s\n", __func__, cudaGetErrorString(err));
        return info;
    }

    GGML_ASSERT(info.physical_device_count <= GGML_CUDA_MAX_DEVICES);

    // by default expose exactly the physical devices; GGML_CUDA_DEVICES can request a different
    // number of (virtual) devices to emulate multi-GPU systems on a machine with fewer GPUs
    info.device_count = info.physical_device_count;

    const char * devices_env = getenv("GGML_CUDA_DEVICES");
    if (devices_env != nullptr && info.physical_device_count > 0) {
        const int requested = atoi(devices_env);
        if (requested > 0) {
            info.device_count = requested;
        } else {
            GGML_LOG_WARN("%s: ignoring invalid GGML_CUDA_DEVICES=\"%s\"\n", __func__, devices_env);
        }
    }

    if (info.device_count > GGML_CUDA_MAX_DEVICES) {
        GGML_LOG_WARN("%s: requested %d devices, clamping to GGML_CUDA_MAX_DEVICES=%d\n",
                      __func__, info.device_count, GGML_CUDA_MAX_DEVICES);
        info.device_count = GGML_CUDA_MAX_DEVICES;
    }

    // map each (virtual) device to a backing physical device (round-robin), assign each its index
    // among the (virtual) devices sharing that physical GPU, and store the per-physical share count
    int physical_share_count[GGML_CUDA_MAX_DEVICES] = {};
    GGML_ASSERT(info.device_count == 0 || info.physical_device_count > 0);
    for (int id = 0; id < info.device_count; ++id) {
        info.devices[id].physical_device = id % info.physical_device_count;
        info.devices[id].virtual_index  = physical_share_count[info.devices[id].physical_device]++;
    }

    int64_t total_vram = 0;
    for (int id = 0; id < info.physical_device_count; ++id) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
        total_vram += prop.totalGlobalMem;
    }
    GGML_LOG_INFO("%s: found %d " GGML_CUDA_NAME " devices (Total VRAM: %zu MiB):\n",
                  __func__, info.physical_device_count, (size_t)(total_vram / (1024 * 1024)));
    if (info.device_count != info.physical_device_count) {
        GGML_LOG_INFO("%s: emulating %d virtual device(s) on %d physical device(s) (GGML_CUDA_DEVICES)\n",
                      __func__, info.device_count, info.physical_device_count);
    }
    total_vram = 0;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#if defined(_WIN32)
    // NVML is installed by the driver; its NVSMI directory is not added to PATH on Windows.
    dl_handle_ptr library(LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32));
    if (!library) {
        const DWORD size = GetEnvironmentVariableW(L"ProgramW6432", nullptr, 0);
        if (size > 0) {
            std::wstring path(size, L'\0');
            const DWORD length = GetEnvironmentVariableW(L"ProgramW6432", &path[0], size);
            if (length > 0 && length < size) {
                path.resize(length);
                path += L"\\NVIDIA Corporation\\NVSMI\\nvml.dll";
                if (fs::path(path).is_absolute()) {
                    library.reset(LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS));
                }
            }
        }
    }
#else
    dl_handle_ptr library(dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL));
#endif // defined(_WIN32)
    const auto get_symbol = [&](const char * name) {
#if defined(_WIN32)
        return library ? GetProcAddress(library.get(), name) : nullptr;
#else
        return library ? dlsym(library.get(), name) : nullptr;
#endif // defined(_WIN32)
    };
    const auto init = reinterpret_cast<decltype(&nvmlInit_v2)>(get_symbol("nvmlInit_v2"));
    const auto shutdown = reinterpret_cast<decltype(&nvmlShutdown)>(get_symbol("nvmlShutdown"));
    const auto get_device = reinterpret_cast<decltype(&nvmlDeviceGetHandleByPciBusId_v2)>(get_symbol("nvmlDeviceGetHandleByPciBusId_v2"));
    const auto get_brand = reinterpret_cast<decltype(&nvmlDeviceGetBrand)>(get_symbol("nvmlDeviceGetBrand"));
    const bool nvml_initialized = init && shutdown && get_device && get_brand && init() == NVML_SUCCESS;

    const auto should_use_fp32_acc = [&](const cudaDeviceProp & prop, const int cc) {
        if (cc == GGML_CUDA_CC_GB10) {
            return true;
        }
        if (!fast_bf16_hardware_available(cc) || !nvml_initialized) {
            return false;
        }

        // CUDA and NVML device indices can differ, e.g. with CUDA_VISIBLE_DEVICES.
        char pci_bus_id[32];
        snprintf(pci_bus_id, sizeof(pci_bus_id), "%04x:%02x:%02x.0",
                 (unsigned int) prop.pciDomainID, (unsigned int) prop.pciBusID, (unsigned int) prop.pciDeviceID);
        nvmlDevice_t device = nullptr;
        nvmlBrandType_t brand = NVML_BRAND_UNKNOWN;
        bool prefer_fp32_acc = false;
        if (get_device(pci_bus_id, &device) == NVML_SUCCESS && get_brand(device, &brand) == NVML_SUCCESS) {
            prefer_fp32_acc = brand == NVML_BRAND_QUADRO ||
                              brand == NVML_BRAND_QUADRO_RTX ||
                              brand == NVML_BRAND_NVIDIA_RTX;
        }
        return prefer_fp32_acc;
    };
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    std::vector<std::pair<int, std::string>> turing_devices_without_mma;
    for (int id = 0; id < info.device_count; ++id) {
        const int physical_id = info.devices[id].physical_device;

        int device_vmm = 0;

#if defined(GGML_USE_VMM)
        CUdevice device;
        CU_CHECK(cuDeviceGet(&device, physical_id));
        CU_CHECK(cuDeviceGetAttribute(&device_vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));

        if (device_vmm) {
            CUmemAllocationProp alloc_prop = {};
            alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            alloc_prop.location.id = physical_id;
            CU_CHECK(cuMemGetAllocationGranularity(&info.devices[id].vmm_granularity, &alloc_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        }
#endif // defined(GGML_USE_VMM)
        info.devices[id].vmm = !!device_vmm;

        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, physical_id));

        // a virtual device owns only a share of its physical GPU's memory; report that share so the
        // logged per-device VRAM sums to the physical total above.
        GGML_ASSERT(physical_share_count[physical_id] > 0);
        info.devices[id].physical_share_count = physical_share_count[physical_id];
        const size_t device_vram = prop.totalGlobalMem / info.devices[id].physical_share_count;
        const size_t device_vram_mib = device_vram / (1024 * 1024);

        info.default_tensor_split[id] = total_vram;
        total_vram += device_vram;
        info.devices[id].integrated = false; // Temporarily disabled due to issues with corrupted output (e.g. #15034)
        info.devices[id].nsm        = prop.multiProcessorCount;
        info.devices[id].smpb       = prop.sharedMemPerBlock;
        info.devices[id].warp_size  = prop.warpSize;

        int supports_coop_launch = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&supports_coop_launch, cudaDevAttrCooperativeLaunch, physical_id));
        info.devices[id].supports_cooperative_launch = !!supports_coop_launch;

#if defined(GGML_USE_HIP)
        info.devices[id].smpbo = prop.sharedMemPerBlock;

        info.devices[id].cc = ggml_cuda_parse_id(prop.gcnArchName);
        if ((info.devices[id].cc & 0xff00) == 0x0) {
            GGML_LOG_WARN("invalid architecture ID received for device %d %s: %s  cc %d.%d\n",
                            id, prop.name, prop.gcnArchName, prop.major, prop.minor);

            // Fallback to prop.major and prop.minor
            if (prop.major > 0) {
                info.devices[id].cc = GGML_CUDA_CC_OFFSET_AMD + prop.major * 0x100;
                info.devices[id].cc += prop.minor * 0x10;
            }
        }
        GGML_LOG_INFO("  Device %d: %s, %s (0x%x), VMM: %s, Wave Size: %d, VRAM: %zu MiB\n",
                      id, prop.name, prop.gcnArchName, info.devices[id].cc & 0xffff,
                      device_vmm ? "yes" : "no", prop.warpSize,
                      device_vram_mib);
#elif defined(GGML_USE_MUSA)
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_MTHREADS + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
#else
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = 100*prop.major + 10*prop.minor;
        if (info.devices[id].virtual_index == 0) {
            info.devices[id].prefer_fp32_acc = should_use_fp32_acc(prop, info.devices[id].cc);
        } else {
            info.devices[id].prefer_fp32_acc = info.devices[physical_id].prefer_fp32_acc;
        }
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
        std::string device_name(prop.name);
        if (device_name == "NVIDIA GeForce MX450") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name == "NVIDIA GeForce MX550") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name.substr(0, 21) == "NVIDIA GeForce GTX 16") {
            turing_devices_without_mma.push_back({ id, device_name });
        }

        // Temporary performance fix:
        // Setting device scheduling strategy for iGPUs with cc121 to "spinning" to avoid delays in cuda synchronize calls.
        // TODO: Check for future drivers the default scheduling strategy and
        // remove this call again when cudaDeviceScheduleSpin is default.
        if (prop.major == 12 && prop.minor == 1) {
            CUDA_CHECK(cudaSetDevice(physical_id));
            CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
        }

#endif  // defined(GGML_USE_HIP)
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (nvml_initialized) {
        (void) shutdown();
    }
    library.reset();
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    if (ggml_cuda_highest_compiled_arch(GGML_CUDA_CC_TURING) >= GGML_CUDA_CC_TURING && !turing_devices_without_mma.empty()) {
        GGML_LOG_INFO("The following devices will have suboptimal performance due to a lack of tensor cores:\n");
        for (size_t device_pos = 0; device_pos < turing_devices_without_mma.size(); device_pos++) {
            GGML_LOG_INFO(
                "  Device %d: %s\n", turing_devices_without_mma[device_pos].first, turing_devices_without_mma[device_pos].second.c_str());
        }
        GGML_LOG_INFO(
            "Consider compiling with CMAKE_CUDA_ARCHITECTURES=61-virtual;80-virtual and DGGML_CUDA_FORCE_MMQ to force the use of the Pascal code for Turing.\n");
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

    // configure logging to stdout
    // CUBLAS_CHECK(cublasLoggerConfigure(1, 1, 0, nullptr));

    if (ggml_cuda_p2p_enabled()) {
        for (int id = 0; id < info.physical_device_count; ++id) {
            CUDA_CHECK(cudaSetDevice(id));
            for (int id_other = 0; id_other < info.physical_device_count; ++id_other) {
                if (id == id_other) {
                    continue;
                }
                int can_access_peer;
                CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id, id_other));
                if (can_access_peer) {
                    CUDA_CHECK(cudaDeviceEnablePeerAccess(id_other, 0));
                }
            }
        }
    }

    return info;
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info = ggml_cuda_init();
    return info;
}

// #define DEBUG_CUDA_MALLOC

// buffer pool for cuda (legacy)
struct ggml_cuda_pool_leg : public ggml_cuda_pool {
    static const int MAX_BUFFERS = 256;

    ggml_backend_cuda_context & ctx;
    int device;
    struct ggml_cuda_buffer {
        void * ptr = nullptr;
        size_t size = 0;
    };

    ggml_cuda_buffer buffer_pool[MAX_BUFFERS] = {};
    size_t pool_size = 0;

    ggml_cuda_pool_leg(ggml_backend_cuda_context & ctx, int device) :
        ctx(ctx),
        device(device) {
    }

    ~ggml_cuda_pool_leg() {
        clear_pool();
        GGML_ASSERT(pool_size == 0);
    }

    void clear_pool() {
        ggml_cuda_set_device(device);
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                CUDA_CHECK(cudaFree(b.ptr));
                pool_size -= b.size;
                b.ptr  = nullptr;
                b.size = 0;
            }
        }
    }

    // captured CUDA graphs can still use freed buffers, so they must be captured again
    void invalidate_cuda_graphs() {
#ifdef USE_CUDA_GRAPH
        int n_captured = 0;
        for (const auto & [key, graph] : ctx.cuda_graphs) {
            n_captured += graph->instances.size();
        }
        if (n_captured > 0) {
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: memory freed, %d captured CUDA graphs must be captured again\n", device, n_captured);
        }
        ctx.cuda_graphs.clear();
#endif // USE_CUDA_GRAPH
    }

    void * alloc(size_t size, size_t * actual_size) override {
#ifdef DEBUG_CUDA_MALLOC
        int nnz = 0;
        size_t max_size = 0;
#endif
        size_t best_diff = 1ull << 36;
        int ibest = -1;
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr != nullptr) {
#ifdef DEBUG_CUDA_MALLOC
                ++nnz;
                if (b.size > max_size) max_size = b.size;
#endif
                if (b.size >= size) {
                    size_t diff = b.size - size;
                    if (diff < best_diff) {
                        best_diff = diff;
                        ibest = i;
                        if (!best_diff) {
                            void * ptr = b.ptr;
                            *actual_size = b.size;
                            b.ptr = nullptr;
                            b.size = 0;
                            return ptr;
                        }
                    }
                }
            }
        }
        if (ibest >= 0) {
            ggml_cuda_buffer& b = buffer_pool[ibest];
            void * ptr = b.ptr;
            *actual_size = b.size;
            b.ptr = nullptr;
            b.size = 0;
            return ptr;
        }
        void * ptr;
        size_t look_ahead_size = (size_t) (1.05 * size);
        look_ahead_size = 256 * ((look_ahead_size + 255)/256);
        ggml_cuda_set_device(device);
        cudaError_t err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
        if (err == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            const size_t cached_bytes = pool_size;
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: alloc of %.2f MiB failed, flushing %.2f MiB of cached buffers and retrying\n",
                           device, look_ahead_size/1024.0/1024.0, cached_bytes/1024.0/1024.0);
            CUDA_CHECK(cudaDeviceSynchronize());
            clear_pool();
            invalidate_cuda_graphs();
            err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
            if (err == cudaSuccess) {
                GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: retry succeeded\n", device);
            }
        }
        CUDA_CHECK(err);
        *actual_size = look_ahead_size;
        pool_size += look_ahead_size;
#ifdef DEBUG_CUDA_MALLOC
        GGML_LOG_INFO("%s[%d]: %d buffers, max_size = %u MB, pool_size = %u MB, requested %u MB\n", __func__, device, nnz,
                           (uint32_t)(max_size / 1024 / 1024), (uint32_t)(pool_size / 1024 / 1024), (uint32_t)(size / 1024 / 1024));
#endif
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr = ptr;
                b.size = size;
                return;
            }
        }
        GGML_LOG_DEBUG(GGML_CUDA_NAME " buffer pool full, increase MAX_CUDA_BUFFERS\n");
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
        invalidate_cuda_graphs();
    }
};

// pool with virtual memory
#if defined(GGML_USE_VMM)
struct ggml_cuda_pool_vmm : public ggml_cuda_pool {
    static const size_t CUDA_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    int device;
    int physical_device;
    CUdeviceptr pool_addr = 0;
    size_t pool_used = 0;
    size_t pool_size = 0;
    size_t max_size = CUDA_POOL_VMM_MAX_SIZE;
    size_t granularity;
#if defined(GGML_USE_HIP)
    std::vector<std::pair<CUdeviceptr, size_t>> mappings;
#endif

    explicit ggml_cuda_pool_vmm(int device) :
        device(device),
        physical_device(ggml_cuda_get_physical_device(device)),
        granularity(ggml_cuda_info().devices[device].vmm_granularity) {
    }

    ~ggml_cuda_pool_vmm() {
        if (pool_addr != 0) {
#if defined(GGML_USE_HIP)
            // Workaround for https://github.com/ROCm/ROCR-Runtime/issues/285
            for (std::pair<CUdeviceptr, size_t> & mapping : mappings) {
                CU_CHECK(cuMemUnmap(mapping.first, mapping.second));
            }
#else
            CU_CHECK(cuMemUnmap(pool_addr, pool_size));
#endif
            CU_CHECK(cuMemAddressFree(pool_addr, max_size));
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        // round up the allocation size to the alignment to ensure that all allocations are aligned for all data types
        const size_t alignment = 128;
        size = alignment * ((size + alignment - 1) / alignment);

        size_t avail = pool_size - pool_used;

        if (size > avail) {
            // round up to the next multiple of the granularity
            size_t reserve_size = size - avail;
            reserve_size = granularity * ((reserve_size + granularity - 1) / granularity);

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                CUresult err = cuMemAddressReserve(&pool_addr, max_size, 0, 0, 0);
                while (err == CUDA_ERROR_OUT_OF_MEMORY && (max_size >> 1) >= reserve_size && (max_size >> 1) >= granularity) {
                    max_size >>= 1;
                    err = cuMemAddressReserve(&pool_addr, max_size, 0, 0, 0);
                }
                CU_CHECK(err);
                if (max_size < CUDA_POOL_VMM_MAX_SIZE) {
                    GGML_LOG_WARN(GGML_CUDA_NAME " pool[%d]: reserved %.2f GiB of virtual memory instead of %.2f GiB\n",
                                  device, max_size / (1024.0 * 1024.0 * 1024.0), CUDA_POOL_VMM_MAX_SIZE / (1024.0 * 1024.0 * 1024.0));
                }
            }

            GGML_ASSERT(pool_size + reserve_size <= max_size);

            // allocate more physical memory
            CUmemAllocationProp prop = {};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = physical_device;
            CUmemGenericAllocationHandle handle;
            CU_CHECK(cuMemCreate(&handle, reserve_size, &prop, 0));

            // map at the end of the pool
            CUdeviceptr start_ptr = (CUdeviceptr)((char *)(pool_addr) + pool_size);
            CU_CHECK(cuMemMap(start_ptr, reserve_size, 0, handle, 0));
#if defined(GGML_USE_HIP)
            mappings.push_back({start_ptr, reserve_size});
#endif

            // the memory allocation handle is no longer needed after mapping
            CU_CHECK(cuMemRelease(handle));

            // VMM Bug fix for P2P access if GGML_CUDA_P2P is set, or if NCCL build
            bool use_peer_access = ggml_cuda_p2p_enabled();
#if defined(GGML_USE_NCCL)
            use_peer_access = true;
#endif // defined(GGML_USE_NCCL)

#if defined(GGML_USE_HIP)
            // ROCm hipMemSetAccess returns hipErrorInvalidValue on a sub-range starting at a non-base
            // offset whose size exceeds the preceding mapping alignment; setting access over the full
            // mapped prefix [pool_addr, pool_size + reserve_size) avoids the failure.
            const CUdeviceptr access_ptr  = pool_addr;
            const size_t      access_size = pool_size + reserve_size;
#else
            const CUdeviceptr access_ptr  = start_ptr;
            const size_t      access_size = reserve_size;
#endif

            if (use_peer_access) {
                // NCCL implicitly enables peer access (cudaDeviceEnablePeerAccess), and
                // GGML_CUDA_P2P enables it explicitly. Unlike cudaMalloc buffers, VMM
                // allocations do not become peer-accessible from that alone, so access
                // must be granted explicitly here. With virtual devices, grant access
                // on the backing *physical* devices (deduplicated, since several
                // virtual devices can map to the same physical GPU).
                std::vector<CUmemAccessDesc> access_descs;
                bool physical_seen[GGML_CUDA_MAX_DEVICES] = {};
                const int device_count = ggml_cuda_info().device_count;
                for (int id = 0; id < device_count; ++id) {
                    const int id_physical = ggml_cuda_get_physical_device(id);
                    if (id_physical != physical_device) {
                        int can_access_peer = 0;
                        CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id_physical, physical_device));
                        if (!can_access_peer) {
                            continue;
                        }
                    }
                    if (physical_seen[id_physical]) {
                        continue;
                    }
                    physical_seen[id_physical] = true;
                    CUmemAccessDesc access = {};
                    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                    access.location.id = id_physical;
                    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    access_descs.push_back(access);
                }
                CU_CHECK(cuMemSetAccess(access_ptr, access_size, access_descs.data(), access_descs.size()));
            } else {
                // set access for non P2P
                CUmemAccessDesc access = {};
                access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access.location.id = physical_device;
                access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                CU_CHECK(cuMemSetAccess(access_ptr, access_size, &access, 1));
            }

            // add to the pool
            pool_size += reserve_size;

            //printf("cuda pool[%d]: size increased to %llu MB (reserved %llu MB)\n",
            //       device, (unsigned long long) (pool_size/1024/1024),
            //       (unsigned long long) (reserve_size/1024/1024));
        }

        GGML_ASSERT(pool_addr != 0);

        void * ptr = (void *) ((CUdeviceptr)((char *)(pool_addr) + pool_used));
        *actual_size = size;
        pool_used += size;

#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: allocated %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        return ptr;
    }

    void free(void * ptr, size_t size) override {
#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: freed %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        pool_used -= size;

        // all deallocations must be in reverse order of the allocations
        GGML_ASSERT(ptr == (void *) ((char *)(pool_addr) + pool_used));
    }
};
#endif // defined(GGML_USE_VMM)

// Debug pool for NVIDIA compute-sanitizer, e.g.
// `GGML_CUDA_POOL_DEBUG=1 compute-sanitizer --tool memcheck ./build/bin/test-backend-ops -b CUDA0`
// Allocations are exact-size and freed on release,
// allowing memcheck to catch out-of-bounds and use-after-free.
struct ggml_cuda_pool_debug : public ggml_cuda_pool {
    int device;
    size_t pool_size = 0;       // leak check (error if not zero at destruction)

    explicit ggml_cuda_pool_debug(int device) :
        device(device) {
    }

    ~ggml_cuda_pool_debug() {
        GGML_ASSERT(pool_size == 0);
    }

    void * alloc(size_t size, size_t * actual_size) override {
        void * ptr;
        CUDA_CHECK(ggml_cuda_device_malloc(&ptr, size, device));
        *actual_size = size;
        pool_size += size;
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
    }
};

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(ggml_backend_cuda_context & ctx,
                                                                               int                         device,
                                                                               [[maybe_unused]] int        stream_no) {
    if (ggml_cuda_pool_debug_enabled()) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_debug(device));
    }
#if defined(GGML_USE_VMM)
    if (ggml_cuda_info().devices[device].vmm) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_vmm(device));
    }
#endif // defined(GGML_USE_VMM)
    return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_leg(ctx, device));
}

ggml_backend_cuda_context::ggml_backend_cuda_context(int device) :
    device(device),
    name(GGML_CUDA_NAME + std::to_string(device)),
    concurrent_stream_context(std::make_unique<ggml_cuda_stream_context>()),
    internal_async(std::make_unique<ggml_cuda_internal_async>()) {
}

#ifdef USE_CUDA_GRAPH
ggml_cuda_graph * ggml_backend_cuda_context::cuda_graph(const void * first_node_ptr, int64_t time_now) {
    // Give all cached graphs 10s to be reused after an idle period, without updating each graph.
    if (!cuda_graphs.empty() && time_now - last_graph_use_time >= 10'000'000) {
        next_graph_eviction_time = time_now + 10'000'000;
    }
    last_graph_use_time = time_now;

    // Sweep every 5s during active use, evicting graphs unused for at least 10s.
    if (time_now >= next_graph_eviction_time) {
        next_graph_eviction_time = time_now + 5'000'000;
        for (auto it = cuda_graphs.begin(); it != cuda_graphs.end(); ) {
            if (it->first != first_node_ptr && time_now - it->second->last_used_time >= 10'000'000) {
                it = cuda_graphs.erase(it);
            } else {
                ++it;
            }
        }
    }

    auto it = cuda_graphs.find(first_node_ptr);
    if (it == cuda_graphs.end()) {
        it = cuda_graphs.emplace(first_node_ptr, std::make_unique<ggml_cuda_graph>()).first;
    }
    it->second->last_used_time = time_now;
    return it->second.get();
}

bool ggml_backend_cuda_context::any_cuda_graph_enabled() const {
    for (const auto & [key, graph] : cuda_graphs) {
        if (graph && graph->is_enabled()) {
            return true;
        }
    }
    return false;
}

bool ggml_backend_cuda_context::any_cuda_graph_has_instance() const {
    for (const auto & [key, graph] : cuda_graphs) {
        if (graph && !graph->instances.empty()) {
            return true;
        }
    }
    return false;
}
#endif // USE_CUDA_GRAPH

#if defined(GGML_CUDA_USE_PDL)
bool ggml_cuda_kernel_can_use_pdl(const void * kernel) {
    static const bool env_pdl_enabled = []() {
        const char * env = getenv("GGML_CUDA_PDL");
        return env == nullptr || std::atoi(env) != 0;
    }();
    if (!env_pdl_enabled) {
        return false;
    }

    const int device = ggml_cuda_get_device();

    struct cache_key {
        int          device;
        const void * kernel;

        bool operator==(const cache_key & other) const { return device == other.device && kernel == other.kernel; }
    };

    struct cache_key_hash {
        // MurmurHash3 mixing function for better hash distribution (vs. just std::hash which in some implementations simply returns the identity)
        static size_t hash_mix(size_t x) {
            std::uint64_t       y = x;
            const std::uint64_t m = 0xe9846af9b1a615d;

            y ^= y >> 32;
            y *= m;
            y ^= y >> 32;
            y *= m;
            y ^= y >> 28;

            return static_cast<size_t>(y);
        }

        size_t operator()(const cache_key & key) const {
            // Use a nonzero seed to avoid mapping all-zero keys to zero
            size_t h = 42;
            h        = hash_mix(h + key.device);
            h        = hash_mix(h + reinterpret_cast<size_t>(key.kernel));
            return h;
        }
    };

    static std::mutex                                          cache_mutex;
    static std::unordered_map<cache_key, bool, cache_key_hash> cache;

    const cache_key             key = { device, kernel };
    std::lock_guard<std::mutex> lock(cache_mutex);
    const auto                  it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }

    cudaFuncAttributes attr = {};
    CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));

    // PDL device-side primitives are emitted only for PTX versions >= 90.
    // We have to guard on a loaded kernel's PTX version so a kernel forward-JIT'ed
    // from pre-Hopper PTX to a Hopper-or-newer GPU does not opt into PDL.
    const bool can_use_pdl = attr.ptxVersion >= 90;
    cache.emplace(key, can_use_pdl);
    return can_use_pdl;
}
#endif // defined(GGML_CUDA_USE_PDL)

// destroying a cuBLAS handle while a graph is being captured in a different thread can result in a CUDA error
// this lock is used to ensure that no cuBLAS handle is destroyed while a graph is being captured

static std::mutex ggml_cuda_lock;
static std::condition_variable ggml_cuda_lock_cv;
static std::atomic<int> ggml_cuda_lock_counter;

ggml_backend_cuda_context::~ggml_backend_cuda_context() {
    // Release cached q8_1 buffers while the pools that own them are still alive.
    // Members are destroyed in reverse declaration order, so `pools` would otherwise
    // be torn down before `q8_1_cache` and trip GGML_ASSERT(pool_size == 0).
    q8_1_cache.clear();

    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });

    if (copy_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(copy_event));
    }
    for (auto & st : staged) {
        if (st.h2d_done != nullptr) {
            CUDA_CHECK(cudaEventSynchronize(st.h2d_done));
            CUDA_CHECK(cudaEventDestroy(st.h2d_done));
        }
        if (st.d2h_done != nullptr) {
            CUDA_CHECK(cudaEventDestroy(st.d2h_done));
        }
        if (st.host != nullptr) {
            CUDA_CHECK(cudaFreeHost(st.host));
        }
    }
    repack_rc.retired.push_back(repack_rc.route_buf);
    repack_rc.retired.push_back(repack_rc.xq);
    for (auto & e : repack_rc.xqc) {
        repack_rc.retired.push_back(e.buf);
    }
    for (void * p : repack_rc.retired) {
        if (p != nullptr) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaFree(p));
        }
    }
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (streams[i][j] != nullptr) {
                CUDA_CHECK(cudaStreamDestroy(streams[i][j]));
            }
            if (cublas_handles[i][j] != nullptr) {
                CUBLAS_CHECK(cublasDestroy(cublas_handles[i][j]));
            }
            if (cublas_workspaces[i][j] != nullptr) {
                CUDA_CHECK(cudaFree(cublas_workspaces[i][j]));
            }
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
        if (cublaslt_handles[i] != nullptr) {
            CUBLAS_CHECK(cublasLtDestroy(cublaslt_handles[i]));
        }
#endif
    }
}


// cuda buffer

struct ggml_backend_cuda_buffer_context {
    int device;
    void * dev_ptr = nullptr;
    std::string name;

    ggml_backend_cuda_buffer_context(int device, void * dev_ptr) :
        device(device), dev_ptr(dev_ptr),
        name(GGML_CUDA_NAME + std::to_string(device)) {
    }

    ~ggml_backend_cuda_buffer_context() {
        CUDA_CHECK(cudaFree(dev_ptr));
    }
};

static void ggml_backend_cuda_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    delete ctx;
}

static bool ggml_backend_buffer_is_cuda(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_cuda_buffer_free_buffer &&
        !ggml_backend_buft_is_cuda_repack(buffer->buft);
}

static void * ggml_backend_cuda_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

static enum ggml_status ggml_backend_cuda_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return GGML_STATUS_SUCCESS;
    }

    if (ggml_is_quantized(tensor->type) && tensor->view_src == nullptr && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // initialize padding to 0 to avoid possible NaN values
        const size_t original_size = ggml_nbytes(tensor);
        const size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size) {
            ggml_cuda_set_device(ctx->device);
            CUDA_CHECK(cudaMemsetAsync((char *)tensor->data + original_size, 0, padded_size - original_size, cudaStreamPerThread));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        }
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync((char *) tensor->data + offset, value, size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

// Synchronous host<->device copies through a per-device pinned bounce buffer.
// HIP pins pageable host memory on the fly for large copies and caches the
// pinning by address; when glibc unmaps a large block and a new one lands at
// the same address (checkpoint blobs, prompt cache), the DMA engine can read
// through a stale mapping and fault (seen on gfx906 / ROCm 7.1 as an XDMA
// no-retry page fault during checkpoint restore). The runtime then only ever
// sees memory this backend pinned once. GGML_CUDA_NO_BOUNCE=1 disables it.
#if defined(GGML_USE_HIP)
struct ggml_cuda_bounce_buffer {
    static constexpr size_t CHUNK = 8u << 20;
    std::mutex   mtx;
    std::atomic<char *> host { nullptr }; // 2 x CHUNK; published after the events, read without the lock
    cudaEvent_t  ev[2] = { nullptr, nullptr };
};

static ggml_cuda_bounce_buffer * ggml_cuda_get_bounce(int device) {
    static const bool disabled = getenv("GGML_CUDA_NO_BOUNCE") != nullptr;
    if (disabled) {
        return nullptr;
    }
    static ggml_cuda_bounce_buffer bufs[GGML_CUDA_MAX_DEVICES];
    ggml_cuda_bounce_buffer & b = bufs[device];
    if (b.host.load(std::memory_order_acquire) == nullptr) {
        std::lock_guard<std::mutex> lock(b.mtx);
        if (b.host.load(std::memory_order_relaxed) == nullptr) {
            void * p = nullptr;
            if (cudaHostAlloc(&p, 2 * ggml_cuda_bounce_buffer::CHUNK, cudaHostAllocPortable) != cudaSuccess) {
                (void) cudaGetLastError();
                return nullptr;
            }
            for (auto & e : b.ev) {
                CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
            }
            b.host.store((char *) p, std::memory_order_release);
        }
    }
    return &b;
}

bool ggml_cuda_bounce_h2d(int device, void * dst, const void * src, size_t size) {
    ggml_cuda_bounce_buffer * b = ggml_cuda_get_bounce(device);
    if (b == nullptr) {
        return false;
    }
    constexpr size_t C = ggml_cuda_bounce_buffer::CHUNK;
    std::lock_guard<std::mutex> lock(b->mtx);
    for (size_t off = 0, k = 0; off < size; off += C, ++k) {
        const size_t n = std::min(C, size - off);
        char * h = b->host + (k & 1) * C;
        if (k >= 2) {
            CUDA_CHECK(cudaEventSynchronize(b->ev[k & 1])); // DMA out of this half is done
        }
        memcpy(h, (const char *) src + off, n);
        CUDA_CHECK(cudaMemcpyAsync((char *) dst + off, h, n, cudaMemcpyHostToDevice, cudaStreamPerThread));
        CUDA_CHECK(cudaEventRecord(b->ev[k & 1], cudaStreamPerThread));
    }
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    return true;
}

static bool ggml_cuda_bounce_d2h(int device, void * dst, const void * src, size_t size) {
    ggml_cuda_bounce_buffer * b = ggml_cuda_get_bounce(device);
    if (b == nullptr) {
        return false;
    }
    constexpr size_t C = ggml_cuda_bounce_buffer::CHUNK;
    std::lock_guard<std::mutex> lock(b->mtx);
    const size_t n_chunks = (size + C - 1) / C;
    // DMA chunk k while copying chunk k-1 out of the other half
    for (size_t k = 0; k <= n_chunks; ++k) {
        if (k < n_chunks) {
            const size_t off = k * C;
            CUDA_CHECK(cudaMemcpyAsync(b->host + (k & 1) * C, (const char *) src + off, std::min(C, size - off),
                cudaMemcpyDeviceToHost, cudaStreamPerThread));
            CUDA_CHECK(cudaEventRecord(b->ev[k & 1], cudaStreamPerThread));
        }
        if (k > 0) {
            const size_t j = k - 1, off = j * C;
            CUDA_CHECK(cudaEventSynchronize(b->ev[j & 1]));
            memcpy((char *) dst + off, b->host + (j & 1) * C, std::min(C, size - off));
        }
    }
    return true;
}
#endif // defined(GGML_USE_HIP)

static void ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
#if defined(GGML_USE_HIP)
    if (ggml_cuda_bounce_h2d(ctx->device, (char *) tensor->data + offset, data, size)) {
        return;
    }
#endif
    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
#if defined(GGML_USE_HIP)
    if (ggml_cuda_bounce_d2h(ctx->device, data, (const char *) tensor->data + offset, size)) {
        return;
    }
#endif
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_n(ggml_backend_buffer_t buffer, struct ggml_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);

    if (!ggml_cuda_pinned_memory_disabled() &&
            ggml_cuda_set_tensor_n(ctx->device, tensors, data, offsets, sizes, n_tensors)) {
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            (char *) tensors[i]->data + offsets[i],
            data[i],
            sizes[i],
            cudaMemcpyHostToDevice,
            cudaStreamPerThread));
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * tensors, void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);

    if (!ggml_cuda_pinned_memory_disabled() &&
            ggml_cuda_get_tensor_n(ctx->device, tensors, data, offsets, sizes, n_tensors)) {
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            data[i],
            (const char *) tensors[i]->data + offsets[i],
            sizes[i],
            cudaMemcpyDeviceToHost,
            cudaStreamPerThread));
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static bool ggml_backend_cuda_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_backend_buffer_is_cuda(src->buffer)) {
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src->buffer->context;
        ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)dst->buffer->context;
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(src), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(src), cudaStreamPerThread));
#endif
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static bool ggml_backend_cuda_buffer_cpy_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        if (!ggml_backend_buffer_is_cuda(src_buf)) {
            return false;
        }
    }

#ifdef GGML_CUDA_NO_PEER_COPY
    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src_buf->context;
        ggml_backend_cuda_buffer_context * dst_ctx_i = (ggml_backend_cuda_buffer_context *)dst_buf->context;
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx_i->device);
        if (src_physical != dst_physical) {
            return false;
        }
    }
#endif

    ggml_cuda_set_device(dst_ctx->device);

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src_buf->context;
        ggml_backend_cuda_buffer_context * dst_ctx_i = (ggml_backend_cuda_buffer_context *)dst_buf->context;
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx_i->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dsts[i]->data, srcs[i]->data, ggml_nbytes(srcs[i]), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            GGML_ABORT("peer copy not supported");
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dsts[i]->data, dst_physical, srcs[i]->data, src_physical, ggml_nbytes(srcs[i]), cudaStreamPerThread));
#endif
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    return true;
}

static void ggml_backend_cuda_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync(ctx->dev_ptr, value, buffer->size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static const ggml_backend_buffer_i ggml_backend_cuda_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_cuda_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cuda_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_cuda_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_cuda_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_cuda_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cuda_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ ggml_backend_cuda_buffer_set_tensor_n,
    /* .get_tensor_n    = */ ggml_backend_cuda_buffer_get_tensor_n,
    /* .cpy_tensor_n    = */ ggml_backend_cuda_buffer_cpy_tensor_n,
};

// cuda buffer type
struct ggml_backend_cuda_buffer_type_context {
    int device;
    std::string name;
};

static const char * ggml_backend_cuda_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_buffer_type_context * ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool ggml_backend_buft_is_cuda(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_cuda_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    ggml_cuda_set_device(buft_ctx->device);

    void * dev_ptr;
    cudaError_t err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB on device %d: cudaMalloc failed: %s\n", __func__, size / 1024.0 / 1024.0, buft_ctx->device, cudaGetErrorString(err));
        return nullptr;
    }

    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, dev_ptr);

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

static size_t ggml_backend_cuda_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_cuda_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *) buft->context;

    size_t size = tensor->op == GGML_OP_FLASH_ATTN_EXT
        ? ggml_cuda_flash_attn_ext_get_alloc_size(buft_ctx->device, tensor)
        : ggml_nbytes(tensor);
    int64_t ne0 = tensor->ne[0];

    // [TAG_ALLOC_SIZE_EXPAND]
    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            GGML_ASSERT(tensor->nb[0] == ggml_element_size(tensor));
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return size;
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_cuda_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_cuda_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_cuda_buffer_type_get_alignment,
    /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size      = */ ggml_backend_cuda_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_buffer_types[GGML_CUDA_MAX_DEVICES];

    static bool ggml_backend_cuda_buffer_type_initialized = false;

    if (!ggml_backend_cuda_buffer_type_initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_buffer_types[i] = {
                /* .iface    = */ ggml_backend_cuda_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i)},
            };
        }
        ggml_backend_cuda_buffer_type_initialized = true;
    }

    return &ggml_backend_cuda_buffer_types[device];
}

// Communication context for multi-GPU AllReduce during tensor parallelism.
//
// Created once per meta backend instance.  Resources for the selected mode
// (NCCL communicators or the internal AllReduce pipeline) are initialised
// eagerly during comm_init so any init failure surfaces at startup rather
// than mid-run.
struct ggml_backend_cuda_comm_context {
    using try_allreduce_fn = bool(*)(ggml_backend_cuda_comm_context *, struct ggml_tensor **);

    std::vector<ggml_backend_t> backends;
    std::vector<int>            dev_ids;

    // Set by the init chain (comm_init_{nccl, internal, none}) to one of
    // try_allreduce_{nccl, internal, butterfly}.  nccl needs `comms`,
    // internal needs `ar_pipeline`, butterfly needs nothing.  Per-call
    // failures return false; the meta backend's generic implementation then
    // handles that call.
    try_allreduce_fn            try_allreduce = nullptr;

    ggml_cuda_ar_pipeline *     ar_pipeline = nullptr;

    // Number of ranks in the communicator when each rank is a separate process. Zero unless
    // comm_init_rank created this context.
    int                         world_size = 0;

    // Number of ranks taking part in the reduction. For a communicator from comm_init_rank this is
    // world_size. Otherwise it is the number of backends this process holds. The NCCL reduction
    // uses it to choose the tensor size below which it reduces in F32 rather than converting to
    // BF16 first.
    size_t n_ranks() const {
        return world_size > 0 ? (size_t) world_size : backends.size();
    }

#ifdef GGML_USE_NCCL
    std::vector<ncclComm_t>     comms;
#endif // GGML_USE_NCCL

    ~ggml_backend_cuda_comm_context() {
#ifdef GGML_USE_NCCL
        for (ncclComm_t comm : comms) {
            NCCL_CHECK(ncclCommDestroy(comm));
        }
#endif // GGML_USE_NCCL
        ggml_cuda_ar_pipeline_free(ar_pipeline);
    }
};

#ifdef GGML_USE_NCCL
// AllReduce via NCCL. Reduces as FP32 for small tensors and BF16 for large
// tensors (bandwidth-bound), then converts back to FP32.
static bool ggml_backend_cuda_comm_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    const int64_t ne = ggml_nelements(tensors[0]);
    // FIXME the input of llm_graph_context::build_in_out_ids can produce a tensor with 0 elements if n_outputs == 0
    // This then causes a crash in this function
    if (ne == 0) {
        return true;
    }

    const size_t n_backends = comm_ctx->backends.size();
    const size_t n_ranks    = comm_ctx->n_ranks();

    for (size_t i = 0; i < n_backends; ++i) {
        GGML_ASSERT(tensors[i] != nullptr);
        GGML_ASSERT(ggml_nelements(tensors[i]) == ne);
        GGML_ASSERT(ggml_is_contiguously_allocated(tensors[i]));
    }

    // For small tensors, simply reduce them as FP32.
    // The following heuristic for how "small" a tensor should be is based on RTX 4090s connected via 16x PCIe 4.0.
    if ((n_ranks <= 2 && ne < 32768) || (n_ranks == 3 && ne < 131072) || (n_ranks >= 4 && ne < 262144)) {
        for (size_t i = 0; i < n_backends; ++i) {
            if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
                ggml_cuda_set_device(cuda_ctx->device);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
            }
        }
        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            NCCL_CHECK(ncclAllReduce(tensors[i]->data, tensors[i]->data, ne, ncclFloat, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());
        return true;
    }

    // For large tensors it's faster to compress them to BF16 for the reduction:
    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
    to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);

    ggml_cuda_pool_alloc<nv_bfloat16> tmp[GGML_CUDA_MAX_DEVICES];
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        tmp[i].pool = &cuda_ctx->pool();
        tmp[i].alloc(ne);

        ggml_cuda_set_device(cuda_ctx->device);
        if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
            to_bf16(tensors[i]->data, tmp[i].get(), ne, cuda_ctx->stream());
        } else {
            CUDA_CHECK(cudaMemsetAsync(tmp[i].get(), 0, ne * sizeof(nv_bfloat16), cuda_ctx->stream()));
        }
        CUDA_CHECK(cudaGetLastError());
    }

    NCCL_CHECK(ncclGroupStart());
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        NCCL_CHECK(ncclAllReduce(tmp[i].get(), tmp[i].get(), ne, ncclBfloat16, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
    }
    NCCL_CHECK(ncclGroupEnd());

    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;

        ggml_cuda_set_device(cuda_ctx->device);
        to_fp32(tmp[i].get(), (float *) tensors[i]->data, ne, cuda_ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }

    return true;
}
#endif // GGML_USE_NCCL

// Run the internal AR pipeline.  Returns false on unsupported / failed input
// -- the caller decides whether to abort (env-forced) or fall back silently.
static bool ggml_backend_cuda_comm_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    GGML_ASSERT(comm_ctx->ar_pipeline != nullptr);

    const size_t n_backends = comm_ctx->backends.size();
    GGML_ASSERT(n_backends == 2);
    GGML_ASSERT(tensors[0] != nullptr);

    const int64_t   ne   = ggml_nelements(tensors[0]);
    const ggml_type type = tensors[0]->type;

    if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) {
        GGML_LOG_DEBUG("%s: internal unsupported: type=%d\n", __func__, (int) type);
        return false;
    }

    if (ne == 0) {
        return true;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        if (tensors[i] == nullptr) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] is null\n", __func__, i);
            return false;
        }
        if (ggml_nelements(tensors[i]) != ne || tensors[i]->type != type) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] ne=%" PRId64 " type=%d expected ne=%" PRId64 " type=%d\n",
                           __func__, i, ggml_nelements(tensors[i]), (int) tensors[i]->type, ne, (int) type);
            return false;
        }
        if (!ggml_is_contiguously_allocated(tensors[i])) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] is not contiguously allocated: ne=%" PRId64 " nbytes=%zu packed=%zu type=%d\n",
                           __func__, i, ne, ggml_nbytes(tensors[i]),
                           (size_t) ne * ggml_type_size(type) / ggml_blck_size(type), (int) type);
            return false;
        }
        if (((uintptr_t) tensors[i]->data & 0xF) != 0) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] data pointer is not 16-byte aligned: %p type=%d ne=%" PRId64 "\n",
                           __func__, i, tensors[i]->data, (int) type, ne);
            return false;
        }
        GGML_ASSERT((ggml_nbytes(tensors[i]) & 0xF) == 0);
    }

    return ggml_cuda_ar_allreduce(comm_ctx->ar_pipeline, comm_ctx->backends.data(), tensors);
}

// ---------------------------------------------------------------------------
// Per-call dispatch -- three variants, one per backend.  Each is set as
// comm_ctx->try_allreduce by the matching init step.  Per-call failure
// returns false; the meta backend's generic implementation handles that call.
// ---------------------------------------------------------------------------

#ifdef GGML_USE_NCCL
static bool ggml_backend_cuda_comm_try_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_nccl(comm_ctx, tensors);
}
#endif // GGML_USE_NCCL

static bool ggml_backend_cuda_comm_try_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_internal(comm_ctx, tensors);
}

static bool ggml_backend_cuda_comm_try_allreduce_butterfly(
        ggml_backend_cuda_comm_context *, struct ggml_tensor **) {
    return false;
}

static void ggml_backend_cuda_comm_free(void * comm_ctx_v) {
    if (comm_ctx_v == nullptr) {
        return;
    }
    delete static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
}

// ---------------------------------------------------------------------------
// Init -- chained nccl -> internal -> none.  Each step tries to bring up its
// resource; on failure it warns and recurses into the next step.
// ---------------------------------------------------------------------------
static void ggml_backend_cuda_comm_init_none(ggml_backend_cuda_comm_context * ret) {
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_butterfly;
}

static void ggml_backend_cuda_comm_init_internal(ggml_backend_cuda_comm_context * ret) {
    ret->ar_pipeline = ggml_cuda_ar_pipeline_init(ret->dev_ids.data(), ret->dev_ids.size());
    if (ret->ar_pipeline) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_internal;
        return;
    }

    // Clear sticky CUDA error from the failed init.
    (void) cudaGetLastError();
    GGML_LOG_WARN("internal AllReduce init failed (n_devices != 2?); "
                  "falling back to meta-backend butterfly\n");
    ggml_backend_cuda_comm_init_none(ret);
}

static void ggml_backend_cuda_comm_init_nccl(ggml_backend_cuda_comm_context * ret) {
#ifdef GGML_USE_NCCL
    // Disabling NCCL path when CUDA virtual devices are in use since NCCL requires one distinct physical GPU per rank.
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (info.device_count > info.physical_device_count) {
        GGML_LOG_WARN("NCCL disabled: virtual devices in use; "
                      "falling back to internal AllReduce\n");
        ggml_backend_cuda_comm_init_internal(ret);
        return;
    }

    const size_t n = ret->dev_ids.size();
    ret->comms.resize(n);
    ncclResult_t rc = ncclCommInitAll(ret->comms.data(), (int) n, ret->dev_ids.data());
    if (rc == ncclSuccess) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;
        return;
    }

    ret->comms.clear();
    GGML_LOG_WARN("NCCL init failed (%s); falling back to internal AllReduce\n",
                  ncclGetErrorString(rc));
#else // GGML_USE_NCCL
#ifndef GGML_USE_HIP
    GGML_LOG_WARN("NCCL not compiled in; falling back to internal AllReduce.  "
                  "Recompile with -DGGML_CUDA_NCCL=ON for best multi-GPU performance.\n");
#endif // !GGML_USE_HIP
#endif // GGML_USE_NCCL

    ggml_backend_cuda_comm_init_internal(ret);
}

// Top-level init.  Picks one of the three init paths based on
// GGML_CUDA_ALLREDUCE (or the platform default) and lets the chain handle
// any fallback.  Unrecognised env values warn and fall through to the
// platform default.
static void * ggml_backend_cuda_comm_init(ggml_backend_t * backends, size_t n_backends) {
    for (size_t i = 0; i < n_backends; i++) {
        if (!ggml_backend_is_cuda(backends[i])) {
            return nullptr;
        }
    }

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.assign(backends, backends + n_backends);
    ret->dev_ids.reserve(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        ret->dev_ids.push_back(static_cast<ggml_backend_cuda_context *>(backends[i]->context)->device);
    }

    const char * env = getenv("GGML_CUDA_ALLREDUCE");
    if (!env) {
        // Platform default: Linux uses NCCL, otherwise (generally Windows) internal
#if defined(__linux__)
        ggml_backend_cuda_comm_init_nccl(ret);
#else
        ggml_backend_cuda_comm_init_internal(ret);
#endif // defined(__linux__)
    } else {
        std::string env_str(env);
        if (env_str == "nccl") {
            ggml_backend_cuda_comm_init_nccl(ret);
        } else if (env_str == "internal") {
            ggml_backend_cuda_comm_init_internal(ret);
        } else if (env_str == "none") {
            ggml_backend_cuda_comm_init_none(ret);
        } else {
            GGML_LOG_WARN("unknown GGML_CUDA_ALLREDUCE value: %s\n", env);
            ggml_backend_cuda_comm_init_none(ret);
        }
    }

    return ret;
}

#ifdef GGML_USE_NCCL
// Builds the communicator with ncclCommInitRank, for the case where each rank is its own
// process. Blocks until all world_size ranks have joined.
static void * ggml_backend_cuda_comm_init_rank(ggml_backend_t backend, int rank, int world_size,
                                               ggml_backend_comm_bootstrap_callback bootstrap_callback, void * bootstrap_callback_data) {
    if (world_size < 1 || rank < 0 || rank >= world_size) {
        GGML_LOG_ERROR("%s: invalid rank %d for world size %d\n", __func__, rank, world_size);
        return nullptr;
    }

    // Every rank sends whether its local checks passed, and rank 0 also sends the NCCL unique id.
    // So all ranks either join together or fail together, and no rank waits in ncclCommInitRank alone.
    struct bootstrap_msg {
        uint8_t      ok;
        ncclUniqueId id;
    };
    bootstrap_msg local;
    memset(&local, 0, sizeof(local));
    local.ok = 1;

    if (!ggml_backend_is_cuda(backend)) {
        GGML_LOG_ERROR("%s: backend is not a CUDA backend\n", __func__);
        local.ok = 0;
    } else {
        // NCCL requires one distinct physical GPU per rank, see ggml_backend_cuda_comm_init_nccl.
        const ggml_cuda_device_info & info = ggml_cuda_info();
        if (info.device_count > info.physical_device_count) {
            GGML_LOG_ERROR("%s: CUDA virtual devices are in use, which NCCL does not support\n", __func__);
            local.ok = 0;
        }
    }
    if (local.ok && rank == 0) {
        const ncclResult_t rc = ncclGetUniqueId(&local.id);
        if (rc != ncclSuccess) {
            GGML_LOG_ERROR("%s: ncclGetUniqueId failed (%s)\n", __func__, ncclGetErrorString(rc));
            local.ok = 0;
        }
    }

    std::vector<bootstrap_msg> all(world_size);
    if (!bootstrap_callback(bootstrap_callback_data, &local, all.data(), sizeof(local))) {
        GGML_LOG_ERROR("%s: bootstrap exchange failed on rank %d\n", __func__, rank);
        return nullptr;
    }
    for (int i = 0; i < world_size; i++) {
        if (!all[i].ok) {
            GGML_LOG_ERROR("%s: rank %d failed its setup checks\n", __func__, i);
            return nullptr;
        }
    }

    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.push_back(backend);
    ret->dev_ids.push_back(cuda_ctx->device);
    ret->world_size = world_size;
    ret->comms.resize(1);
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;

    // On DGX Spark, NCCL picks 64 channels by default, which is slower and uses more memory than 8.
    // NCCL_MAX_CTAS still overrides this.
    ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        config.maxCTAs = 8;
    }

    ggml_cuda_set_device(cuda_ctx->device);
    const ncclResult_t rc = ncclCommInitRankConfig(&ret->comms[0], world_size, all[0].id, rank, &config);
    if (rc != ncclSuccess) {
        GGML_LOG_ERROR("%s: ncclCommInitRankConfig failed for rank %d/%d (%s)\n",
                       __func__, rank, world_size, ncclGetErrorString(rc));
        ret->comms.clear();
        delete ret;
        return nullptr;
    }

    GGML_LOG_INFO("%s: joined NCCL communicator as rank %d/%d on device %d\n",
                  __func__, rank, world_size, cuda_ctx->device);
    return ret;
}
#endif // GGML_USE_NCCL

// Top-level dispatch -- calls the function pointer chosen by comm_init.
// Returns false to let the meta-backend's butterfly run.
static bool ggml_backend_cuda_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    return comm_ctx->try_allreduce(comm_ctx, tensors);
}

// host buffer type

static const char * ggml_backend_cuda_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_Host";

    GGML_UNUSED(buft);
}

static bool ggml_backend_buft_is_cuda_host(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
}

static void ggml_backend_cuda_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    CUDA_CHECK(cudaFreeHost(buffer->context));
}

static void * ggml_cuda_host_malloc(size_t size) {
    if (ggml_cuda_pinned_memory_disabled()) {
        return nullptr;
    }

    void * ptr = nullptr;
    cudaError_t err = cudaMallocHost((void **) &ptr, size);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_DEBUG("%s: failed to allocate %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }

    return ptr;
}

static ggml_backend_buffer_t ggml_backend_cuda_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * ptr = ggml_cuda_host_malloc(size);

    if (ptr == nullptr) {
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_buffer;

    return buffer;
}

static size_t ggml_backend_cuda_host_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    // very large pinned allocations can fail (e.g. on Windows) and fall back to pageable memory, smaller ones succeed
    return 4ull*1024*1024*1024;
}

ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_cuda_buffer_type_host = {
        /* .iface    = */ {
            /* .get_name            = */ ggml_backend_cuda_host_buffer_type_name,
            /* .alloc_buffer        = */ ggml_backend_cuda_host_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
            /* .get_max_size        = */ ggml_backend_cuda_host_buffer_type_get_max_size,
            /* .get_alloc_size      = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), 0),
        /* .context  = */ nullptr,
    };

    return &ggml_backend_cuda_buffer_type_host;
}

//static bool ggml_backend_buffer_is_cuda_host(ggml_backend_buffer_t buffer) {
//    return buffer->buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
//}

/// kernels

typedef void (*ggml_cuda_op_mul_mat_t)(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

static __global__ void k_compute_batched_ptrs(
        const void * src0_as_f16, const void * src1_as_f16, char * dst,
        const void ** ptrs_src, void ** ptrs_dst,
        int64_t ne12, int64_t ne13,
        int64_t ne23,
        size_t  nb02, size_t  nb03,
        size_t  nb12, size_t  nb13,
        size_t  nbd2, size_t  nbd3,
        int64_t r2,   int64_t r3) {
    const int64_t i13 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i12 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    ptrs_src[0*ne23 + i12 + i13*ne12] = (const char *) src0_as_f16 + i02*nb02 + i03*nb03;
    ptrs_src[1*ne23 + i12 + i13*ne12] = (const char *) src1_as_f16 + i12*nb12 + i13*nb13;
    ptrs_dst[0*ne23 + i12 + i13*ne12] = (      char *)         dst + i12*nbd2 + i13*nbd3;
}

// Type traits for mapping ggml types to CUDA/cuBLAS types
template<ggml_type T>
struct batched_mul_mat_traits;

template<>
struct batched_mul_mat_traits<GGML_TYPE_F32> {
    using cuda_type = float;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_32F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F32;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp32_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp32_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {
    using cuda_type = nv_bfloat16;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_16BF;
    static inline const ggml_type ggml_type_val = GGML_TYPE_BF16;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_bf16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {
    using cuda_type = half;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    static inline const cudaDataType_t data_type = CUDA_R_16F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F16;
    static inline const half alpha = 1.0;
    static inline const half beta = 0.0;
    static inline const void* get_alpha() { static const half val = alpha; return &val; }
    static inline const void* get_beta() { static const half val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp16_nc_cuda(src_type); }
};

#if defined(GGML_USE_HIP)
#if defined(GGML_USE_HIP)
// F32 matvec with few long rows (<= 16 rows, one token): one 1024-thread workgroup per row. The generic
// vector kernel walks each row with one small workgroup (qwen4exp hc_inject [10240 -> 4]: ~21 us per call).
static __global__ void __launch_bounds__(1024) gcn_f32_matvec_fewrows(
        const float * __restrict__ A, const float * __restrict__ x, float * __restrict__ y,
        const int K, const int64_t lda) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const float4 * a4 = reinterpret_cast<const float4 *>(A + blockIdx.x * lda);
    const float4 * x4 = reinterpret_cast<const float4 *>(x);
    float acc = 0.0f;
    for (int i = threadIdx.x; i < K / 4; i += 1024) {
        const float4 a = a4[i];
        const float4 b = x4[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    acc = warp_reduce_sum<warp_size>(acc);
    __shared__ float part[1024 / warp_size];
    if (threadIdx.x % warp_size == 0) {
        part[threadIdx.x / warp_size] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 1024 / warp_size; w++) {
            sum += part[w];
        }
        y[blockIdx.x] = sum;
    }
}

// one wave per row (MoE router 2560x512, GDN beta/alpha 2560x48): each lane keeps
// K/256 float4 loads in flight instead of mmvf's 128-thread row loop
// ITERS > 0: K/4 == ITERS*warp_size, all loads issued before the FMAs (latency-bound otherwise)
template <int ITERS>
static __global__ void __launch_bounds__(256) gcn_f32_matvec_rows(
        const float * __restrict__ A, const float * __restrict__ x, float * __restrict__ y,
        const int K, const int64_t lda, const int M) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int row = blockIdx.x * (256 / warp_size) + threadIdx.x / warp_size;
    const int lane = threadIdx.x % warp_size;
    if (row >= M) {
        return;
    }
    const float4 * a4 = reinterpret_cast<const float4 *>(A + row * lda);
    const float4 * x4 = reinterpret_cast<const float4 *>(x);
    float acc = 0.0f;
    if constexpr (ITERS > 0) {
        float4 a[ITERS];
        float4 b[ITERS];
#pragma unroll
        for (int j = 0; j < ITERS; j++) {
            a[j] = a4[lane + j * warp_size];
            b[j] = x4[lane + j * warp_size];
        }
#pragma unroll
        for (int j = 0; j < ITERS; j++) {
            acc += a[j].x * b[j].x + a[j].y * b[j].y + a[j].z * b[j].z + a[j].w * b[j].w;
        }
    } else {
#pragma unroll 4
    for (int i = lane; i < K / 4; i += warp_size) {
        const float4 a = a4[i];
        const float4 b = x4[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    }
    acc = warp_reduce_sum<warp_size>(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}

// the two kernels above for 2-8 columns (speculative verify): each weight row is read once for all columns
template <int NC>
static __global__ void __launch_bounds__(1024) gcn_f32_matvec_fewrows_nc(
        const float * __restrict__ A, const float * __restrict__ x, float * __restrict__ y,
        const int K, const int64_t lda, const int64_t sx, const int64_t sy) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const float4 * a4 = reinterpret_cast<const float4 *>(A + blockIdx.x * lda);
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        acc[c] = 0.0f;
    }
    for (int i = threadIdx.x; i < K / 4; i += 1024) {
        const float4 a = a4[i];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float4 b = reinterpret_cast<const float4 *>(x + c * sx)[i];
            acc[c] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    }
    __shared__ float part[NC][1024 / warp_size];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = warp_reduce_sum<warp_size>(acc[c]);
        if (threadIdx.x % warp_size == 0) {
            part[c][threadIdx.x / warp_size] = v;
        }
    }
    __syncthreads();
    if (threadIdx.x < NC) {
        const int c = threadIdx.x;
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 1024 / warp_size; w++) {
            sum += part[c][w];
        }
        y[c * sy + blockIdx.x] = sum;
    }
}

template <int NC>
static __global__ void __launch_bounds__(256) gcn_f32_matvec_rows_nc(
        const float * __restrict__ A, const float * __restrict__ x, float * __restrict__ y,
        const int K, const int64_t lda, const int M, const int64_t sx, const int64_t sy) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int row = blockIdx.x * (256 / warp_size) + threadIdx.x / warp_size;
    const int lane = threadIdx.x % warp_size;
    if (row >= M) {
        return;
    }
    const float4 * a4 = reinterpret_cast<const float4 *>(A + row * lda);
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        acc[c] = 0.0f;
    }
#pragma unroll 2
    for (int i = lane; i < K / 4; i += warp_size) {
        const float4 a = a4[i];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float4 b = reinterpret_cast<const float4 *>(x + c * sx)[i];
            acc[c] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = warp_reduce_sum<warp_size>(acc[c]);
        if (lane == 0) {
            y[c * sy + row] = v;
        }
    }
}

// gcn_f32_matvec_rows<0> (NC == 1) and gcn_f32_matvec_rows_nc<NC> with each lane's loads issued CH at a time
// before the FMAs: the same per-lane sums in the same order, but CH loads in flight instead of one or two (the
// Inkling loop-control downs [4608 x 64] and the router [2304 x 128] run only 16-32 waves, latency bound)
template <int NC, int CH>
static __global__ void __launch_bounds__(256) gcn_f32_matvec_rows_chunk(
        const float * __restrict__ A, const float * __restrict__ x, float * __restrict__ y,
        const int K, const int64_t lda, const int M, const int64_t sx, const int64_t sy) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int row = blockIdx.x * (blockDim.x / warp_size) + threadIdx.x / warp_size;
    const int lane = threadIdx.x % warp_size;
    if (row >= M) {
        return;
    }
    const float4 * a4 = reinterpret_cast<const float4 *>(A + row * lda);
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        acc[c] = 0.0f;
    }
    const int n4 = K / 4;
    int i = lane;
    for (; i + (CH - 1) * warp_size < n4; i += CH * warp_size) {
        float4 a[CH];
        float4 b[NC][CH];
#pragma unroll
        for (int j = 0; j < CH; ++j) {
            a[j] = a4[i + j * warp_size];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                b[c][j] = reinterpret_cast<const float4 *>(x + c * sx)[i + j * warp_size];
            }
        }
#pragma unroll
        for (int j = 0; j < CH; ++j) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                acc[c] += a[j].x * b[c][j].x + a[j].y * b[c][j].y + a[j].z * b[c][j].z + a[j].w * b[c][j].w;
            }
        }
    }
    for (; i < n4; i += warp_size) {
        const float4 a = a4[i];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float4 b = reinterpret_cast<const float4 *>(x + c * sx)[i];
            acc[c] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = warp_reduce_sum<warp_size>(acc[c]);
        if (lane == 0) {
            y[c * sy + row] = v;
        }
    }
}

// Up to three F32 single-column matvecs over the same x (K = 2560): GDN beta + alpha, MoE
// router + shared-expert gate. One wave per row as in gcn_f32_matvec_rows<10>.
struct f32_multi_args {
    const float * A[3];
    float *       y[3];
    int64_t       lda[3];
    uint32_t      rows[3];
    uint32_t      start[3];
};

static __global__ void __launch_bounds__(256) gcn_f32_matvec_rows_multi(const f32_multi_args args, const float * __restrict__ x) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int ITERS = 2560 / 4 / warp_size;
    const uint32_t gw   = blockIdx.x * (256 / warp_size) + threadIdx.x / warp_size;
    const int      lane = threadIdx.x % warp_size;
    const int t = gw >= args.start[2] ? 2 : (gw >= args.start[1] ? 1 : 0);
    const uint32_t row = gw - args.start[t];
    if (row >= args.rows[t]) {
        return;
    }
    const float4 * a4 = reinterpret_cast<const float4 *>(args.A[t] + row * args.lda[t]);
    const float4 * x4 = reinterpret_cast<const float4 *>(x);
    float4 a[ITERS];
    float4 b[ITERS];
#pragma unroll
    for (int j = 0; j < ITERS; j++) {
        a[j] = a4[lane + j * warp_size];
        b[j] = x4[lane + j * warp_size];
    }
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < ITERS; j++) {
        acc += a[j].x * b[j].x + a[j].y * b[j].y + a[j].z * b[j].z + a[j].w * b[j].w;
    }
    acc = warp_reduce_sum<warp_size>(acc);
    if (lane == 0) {
        args.y[t][row] = acc;
    }
}

// the grouped F32 matvec with several activation columns: the weights of a row are loaded once and
// dotted with every column; dst is [rows, ncols] per matrix
template <int NC>
static __global__ void __launch_bounds__(256) gcn_f32_matvec_rows_multi_nc(const f32_multi_args args, const float * __restrict__ x, const int64_t sx1) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int ITERS = 2560 / 4 / warp_size;
    const uint32_t gw   = blockIdx.x * (256 / warp_size) + threadIdx.x / warp_size;
    const int      lane = threadIdx.x % warp_size;
    const int t = gw >= args.start[2] ? 2 : (gw >= args.start[1] ? 1 : 0);
    const uint32_t row = gw - args.start[t];
    if (row >= args.rows[t]) {
        return;
    }
    const float4 * a4 = reinterpret_cast<const float4 *>(args.A[t] + row * args.lda[t]);
    float4 a[ITERS];
#pragma unroll
    for (int j = 0; j < ITERS; j++) {
        a[j] = a4[lane + j * warp_size];
    }
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; c++) {
        const float4 * x4 = reinterpret_cast<const float4 *>(x + c * sx1);
        acc[c] = 0.0f;
#pragma unroll
        for (int j = 0; j < ITERS; j++) {
            const float4 b = x4[lane + j * warp_size];
            acc[c] += a[j].x * b.x + a[j].y * b.y + a[j].z * b.z + a[j].w * b.w;
        }
    }
#pragma unroll
    for (int c = 0; c < NC; c++) {
        const float v = warp_reduce_sum<warp_size>(acc[c]);
        if (lane == 0) {
            args.y[t][(int64_t) c * args.rows[t] + row] = v;
        }
    }
}

// structural part (graph_optimize grouping; independent of the token count, see
// ggml_cuda_repack_q8_multi_group)
static bool ggml_cuda_f32_multi_group(const ggml_tensor * mm) {
    static const bool disabled = getenv("GGML_CUDA_NO_F32_MULTI") != nullptr;
    if (disabled || mm->op != GGML_OP_MUL_MAT) {
        return false;
    }
    const ggml_tensor * w = mm->src[0];
    return w->type == GGML_TYPE_F32 && w->ne[0] == 2560 && w->ne[1] <= 16384 && w->ne[2] == 1 && w->ne[3] == 1 &&
        w->nb[0] == sizeof(float) && w->nb[1] % 16 == 0 && w->buffer != nullptr &&
        ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        !ggml_backend_buft_is_host(w->buffer->buft) &&
        mm->src[1]->type == GGML_TYPE_F32 && mm->type == GGML_TYPE_F32;
}

static bool ggml_cuda_f32_multi_ok(const ggml_tensor * mm) {
    const ggml_tensor * x = mm->src[1];
    return ggml_cuda_f32_multi_group(mm) &&
        x->ne[1] >= 1 && x->ne[1] <= 16 && x->ne[2] == 1 && x->ne[3] == 1 && x->nb[0] == sizeof(float) &&
        (x->ne[1] == 1 || ggml_is_contiguous(x)) && ggml_is_contiguous(mm);
}
#endif // defined(GGML_USE_HIP)

// F32 GEMMs launched on GCN (gfx906), where rocBLAS on ROCm 7.1 ships no gfx906 Tensile for
// some shapes and the MMA-based mmf path needs matrix cores gfx906 lacks.
// Contract: C[m + n*ldc] = sum_k A[m*lda + k]*B[n*ldb + k].
// M > 16: 64x64 output tile per 256-thread block, 4x4 outputs per thread, K staged through LDS in
// 16-wide slices stored k-major so the inner loop reads float4s. qwen4exp router [2560x512] at 2048
// tokens: 3.2 TMAC/s (a plain 16x16 tile, one FMA per two LDS reads, managed 0.6).
#define GCN_F32_RB_BM 64
#define GCN_F32_RB_BN 64
#define GCN_F32_RB_BK 16

// k in [k_begin, K): the whole range for the plain GEMM, one slice for split-K
template <bool VEC>
static __device__ __forceinline__ void gcn_f32_gemm_tn_rb_body(
        const float * __restrict__ A, const float * __restrict__ B, float * __restrict__ C,
        const int M, const int N, const int K, const int lda, const int ldb, const int ldc, const int k_begin) {
    __shared__ float As[GCN_F32_RB_BK][GCN_F32_RB_BM + 4];
    __shared__ float Bs[GCN_F32_RB_BK][GCN_F32_RB_BN + 4];

    const int tid = threadIdx.x;
    const int tn  = tid % 16;
    const int tm  = tid / 16;
    const int m0  = blockIdx.y * GCN_F32_RB_BM;
    const int n0  = blockIdx.x * GCN_F32_RB_BN;

    // each thread loads 4 consecutive k of one row of A and one row of B per slice
    const int lr = tid / 4;
    const int lk = (tid % 4) * 4;

    float acc[4][4] = {{0.0f}};

    for (int k0 = k_begin; k0 < K; k0 += GCN_F32_RB_BK) {
        const int k = k0 + lk;
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int m = m0 + lr;
        const int n = n0 + lr;
        if (VEC && k + 3 < K) {
            if (m < M) { a = *(const float4 *) (A + (size_t) m * lda + k); }
            if (n < N) { b = *(const float4 *) (B + (size_t) n * ldb + k); }
        } else {
            if (m < M) {
                a.x = k + 0 < K ? A[(size_t) m * lda + k + 0] : 0.0f;
                a.y = k + 1 < K ? A[(size_t) m * lda + k + 1] : 0.0f;
                a.z = k + 2 < K ? A[(size_t) m * lda + k + 2] : 0.0f;
                a.w = k + 3 < K ? A[(size_t) m * lda + k + 3] : 0.0f;
            }
            if (n < N) {
                b.x = k + 0 < K ? B[(size_t) n * ldb + k + 0] : 0.0f;
                b.y = k + 1 < K ? B[(size_t) n * ldb + k + 1] : 0.0f;
                b.z = k + 2 < K ? B[(size_t) n * ldb + k + 2] : 0.0f;
                b.w = k + 3 < K ? B[(size_t) n * ldb + k + 3] : 0.0f;
            }
        }
        As[lk + 0][lr] = a.x; As[lk + 1][lr] = a.y; As[lk + 2][lr] = a.z; As[lk + 3][lr] = a.w;
        Bs[lk + 0][lr] = b.x; Bs[lk + 1][lr] = b.y; Bs[lk + 2][lr] = b.z; Bs[lk + 3][lr] = b.w;
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < GCN_F32_RB_BK; ++kk) {
            const float4 av = *(const float4 *) &As[kk][tm * 4];
            const float4 bv = *(const float4 *) &Bs[kk][tn * 4];
            const float ar[4] = {av.x, av.y, av.z, av.w};
            const float br[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] += ar[i] * br[j];
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int n = n0 + tn * 4 + j;
        if (n >= N) {
            continue;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int m = m0 + tm * 4 + i;
            if (m < M) {
                C[(size_t) m + (size_t) n * ldc] = acc[i][j];
            }
        }
    }
}

template <bool VEC>
static __global__ void __launch_bounds__(256) gcn_f32_gemm_tn_rb(
        const float * __restrict__ A, const float * __restrict__ B, float * __restrict__ C,
        const int M, const int N, const int K, const int lda, const int ldb, const int ldc) {
    gcn_f32_gemm_tn_rb_body<VEC>(A, B, C, M, N, K, lda, ldb, ldc, 0);
}

// Split-K (from reinstinct, crossport R8): blockIdx.z takes k in [z*k_chunk, min(K, (z+1)*k_chunk)) and
// writes its partial C to C + z*split_stride; gcn_f32_splitk_reduce sums the slices in z order
// (deterministic). For skinny GEMMs (MoE router, GDN alpha/beta) that give a few tiles on 60 CUs.
template <bool VEC>
static __global__ void __launch_bounds__(256) gcn_f32_gemm_tn_rb_splitk(
        const float * __restrict__ A, const float * __restrict__ B, float * __restrict__ C,
        const int M, const int N, const int K, const int lda, const int ldb, const int ldc,
        const int k_chunk, const int64_t split_stride) {
    const int kb = blockIdx.z * k_chunk;
    gcn_f32_gemm_tn_rb_body<VEC>(A, B, C + (size_t) blockIdx.z * split_stride, M, N, min(K, kb + k_chunk), lda, ldb, ldc, kb);
}

static __global__ void __launch_bounds__(256) gcn_f32_splitk_reduce(
        const float * __restrict__ part, float * __restrict__ y,
        const int M, const int N, const int ldc, const int splits) {
    const int64_t n = (int64_t) M * N;
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n) {
        return;
    }
    float acc = part[i];
    for (int z = 1; z < splits; z++) {
        acc += part[(size_t) z * n + i];
    }
    const int64_t col = i / M;
    const int64_t row = i - col * M;
    y[col * ldc + row] = acc;
}

// Skinny-M variant, M <= 16: one 256-thread block per output column n, K split over
// all threads (float4 loads when the strides allow it), MT partial sums per thread,
// then a wave reduction and a cross-wave LDS reduction per row. A 16x16 tile leaves most
// rows idle and walks K serially for these shapes (qwen4exp hc_*_inject [10240x4]: 0.7 ms -> 0.05 ms). One wave per column with a dependent
// load loop is latency-bound (~0.8 ms), and above M=16 the per-thread A loads make
// this slower than the tile GEMM (M=48: 0.6 ms vs 0.24 ms), so the tile keeps those.
#define GCN_F32_SKINNY_MAX_M   16
#define GCN_F32_SKINNY_THREADS 256

template <int MT, bool VEC>
static __global__ void gcn_f32_gemm_skinny(
        const float * __restrict__ A, const float * __restrict__ B, float * __restrict__ C,
        const int M, const int N, const int K, const int lda, const int ldb, const int ldc,
        const int64_t sA, const int64_t sB, const int64_t sC, const int r2) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    // blockIdx.y: matrix of a batch, A broadcast over r2 consecutive matrices
    A += (int64_t) (blockIdx.y / r2) * sA;
    B += (int64_t) blockIdx.y * sB;
    C += (int64_t) blockIdx.y * sC;
    constexpr int n_waves   = GCN_F32_SKINNY_THREADS / warp_size;
    __shared__ float red[n_waves][MT];

    const int n    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;
    const int wave = tid / warp_size;

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc[m] = 0.0f;
    }

    const float * b = B + (size_t) n * ldb;
    if constexpr (VEC) {
        const int K4 = K / 4;
        for (int k4 = tid; k4 < K4; k4 += GCN_F32_SKINNY_THREADS) {
            const float4 bv = *(const float4 *) (b + 4 * k4);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const float4 av = *(const float4 *) (A + (size_t) m * lda + 4 * k4);
                    acc[m] += av.x * bv.x + av.y * bv.y + av.z * bv.z + av.w * bv.w;
                }
            }
        }
    } else {
        for (int k = tid; k < K; k += GCN_F32_SKINNY_THREADS) {
            const float bk = b[k];
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    acc[m] += A[(size_t) m * lda + k] * bk;
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m < M) {
            const float v = warp_reduce_sum<warp_size>(acc[m]);
            if (lane == 0) {
                red[wave][m] = v;
            }
        }
    }
    __syncthreads();

    if (tid < M) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < n_waves; ++w) {
            s += red[w][tid];
        }
        C[(size_t) tid + (size_t) n * ldc] = s;
    }
}

template <int MT>
static void gcn_f32_gemm_skinny_launch_mt(
        const float * A, const float * B, float * C,
        const int M, const int N, const int K, const int lda, const int ldb, const int ldc,
        const bool vec, cudaStream_t stream, const int nb = 1, const int64_t sA = 0, const int64_t sB = 0,
        const int64_t sC = 0, const int r2 = 1) {
    const dim3 block(GCN_F32_SKINNY_THREADS);
    const dim3 grid(N, nb);
    if (vec) {
        gcn_f32_gemm_skinny<MT, true><<<grid, block, 0, stream>>>(A, B, C, M, N, K, lda, ldb, ldc, sA, sB, sC, r2);
    } else {
        gcn_f32_gemm_skinny<MT, false><<<grid, block, 0, stream>>>(A, B, C, M, N, K, lda, ldb, ldc, sA, sB, sC, r2);
    }
}

static void gcn_f32_gemm_skinny_launch(
        const float * A, const float * B, float * C,
        const int M, const int N, const int K, const int lda, const int ldb, const int ldc,
        cudaStream_t stream, const int nb = 1, const int64_t sA = 0, const int64_t sB = 0, const int64_t sC = 0,
        const int r2 = 1) {
    const bool vec = K % 4 == 0 && lda % 4 == 0 && ldb % 4 == 0 && sA % 4 == 0 && sB % 4 == 0 &&
                     ((uintptr_t) A % 16 == 0) && ((uintptr_t) B % 16 == 0);
    if (M <= 4) {
        gcn_f32_gemm_skinny_launch_mt<4>(A, B, C, M, N, K, lda, ldb, ldc, vec, stream, nb, sA, sB, sC, r2);
    } else if (M <= 8) {
        gcn_f32_gemm_skinny_launch_mt<8>(A, B, C, M, N, K, lda, ldb, ldc, vec, stream, nb, sA, sB, sC, r2);
    } else {
        gcn_f32_gemm_skinny_launch_mt<16>(A, B, C, M, N, K, lda, ldb, ldc, vec, stream, nb, sA, sB, sC, r2);
    }
}

// short reductions (K <= GCN_F32_TINYK_MAX_K): one thread per output, blockIdx.y the matrix of a batch
// (Inkling's mix attention: [S, n_embd] x [S, nq] per token, S = 2..4)
#define GCN_F32_TINYK_MAX_K 16
static __global__ void __launch_bounds__(256) gcn_f32_gemm_tinyk(
        const float * __restrict__ A, const float * __restrict__ B, float * __restrict__ C,
        const int M, const int N, const int K, const int lda, const int ldb, const int ldc,
        const int64_t sA, const int64_t sB, const int64_t sC, const int r2) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N) {
        return;
    }
    const int m = idx % M;
    const int n = idx / M;
    const float * a = A + (int64_t) (blockIdx.y / r2) * sA + (int64_t) m * lda;
    const float * b = B + (int64_t) blockIdx.y * sB + (int64_t) n * ldb;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        acc += a[k] * b[k];
    }
    C[(int64_t) blockIdx.y * sC + (int64_t) n * ldc + m] = acc;
}

// the same with more outputs per B row (N*K > 8): a block stages 256 rows of A and the whole B of its matrix in LDS
// with coalesced loads (a lane per A row reads 64-byte strided rows otherwise; the Inkling rel bias [16, 1025] x
// [16, 24] x 512: 6.0 -> 0.39 ms), then every lane does its row against all N columns
#define GCN_F32_TINYK_LDS_MAX_NK 4096
static __global__ void __launch_bounds__(256) gcn_f32_gemm_tinyk_lds(
        const float * __restrict__ A, const float * __restrict__ B, float * __restrict__ C,
        const int M, const int N, const int K, const int lda, const int ldb, const int ldc,
        const int64_t sA, const int64_t sB, const int64_t sC, const int r2, const int n_per_block) {
    extern __shared__ float lds_tinyk[];
    float * as = lds_tinyk;            // [256][GCN_F32_TINYK_MAX_K + 1]
    float * bs = lds_tinyk + 256 * (GCN_F32_TINYK_MAX_K + 1);
    constexpr int ars = GCN_F32_TINYK_MAX_K + 1;
    const int m0  = blockIdx.x * 256;
    const int tid = threadIdx.x;
    const float * Ab = A + (int64_t) (blockIdx.y / r2) * sA;
    // the columns [n0, n0 + nn) of this block (blockIdx.z splits N when there are few matrices)
    const int n0 = blockIdx.z * n_per_block;
    const int nn = min(n_per_block, N - n0);
    const float * Bb = B + (int64_t) blockIdx.y * sB + (int64_t) n0 * ldb;
    for (int i = tid; i < 256 * K; i += 256) {
        const int r = i / K;
        const int k = i % K;
        as[r * ars + k] = m0 + r < M ? Ab[(int64_t) (m0 + r) * lda + k] : 0.0f;
    }
    for (int i = tid; i < nn * K; i += 256) {
        const int n = i / K;
        const int k = i % K;
        bs[n * K + k] = Bb[(int64_t) n * ldb + k];
    }
    __syncthreads();
    const int m = m0 + tid;
    if (m >= M) {
        return;
    }
    float a[GCN_F32_TINYK_MAX_K];
#pragma unroll
    for (int k = 0; k < GCN_F32_TINYK_MAX_K; ++k) {
        a[k] = k < K ? as[tid * ars + k] : 0.0f;
    }
    float * c = C + (int64_t) blockIdx.y * sC + (int64_t) n0 * ldc + m;
    for (int n = 0; n < nn; ++n) {
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < GCN_F32_TINYK_MAX_K; ++k) {
            if (k < K) {
                acc += a[k] * bs[n * K + k];
            }
        }
        c[(int64_t) n * ldc] = acc;
    }
}

// a batch of F32 GEMMs in one launch when the shape suits the skinny or the short-K kernel; false otherwise
static bool gcn_f32_gemm_batched(const float * A, const float * B, float * C,
        const int M, const int N, const int K, const int lda, const int ldb, const int ldc,
        const int nb, const int64_t sA, const int64_t sB, const int64_t sC, const int r2, cudaStream_t stream) {
    if (nb > 65535) {
        return false;
    }
    if (M <= GCN_F32_SKINNY_MAX_M) {
        gcn_f32_gemm_skinny_launch(A, B, C, M, N, K, lda, ldb, ldc, stream, nb, sA, sB, sC, r2);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    // the LDS kernel has a block per 256 rows, matrix and group of columns: with few matrices (decode, speculative
    // verify) the columns are split over blocks until there are ~120 (each output is the same sum either way)
    static const bool no_tinyk_split = getenv("GGML_CUDA_NO_TINYK_SPLIT") != nullptr;
    const int64_t mblocks = (int64_t) ((M + 255) / 256) * nb;
    if (K <= GCN_F32_TINYK_MAX_K && N * K > 8 && N * K <= GCN_F32_TINYK_LDS_MAX_NK && (mblocks >= 120 || !no_tinyk_split)) {
        const int    nsplit = mblocks >= 120 ? 1 : (int) std::min<int64_t>(N, (120 + mblocks - 1) / mblocks);
        const int    npb    = (N + nsplit - 1) / nsplit;
        const dim3   grid((M + 255) / 256, nb, (N + npb - 1) / npb);
        const size_t nbytes = (256 * (GCN_F32_TINYK_MAX_K + 1) + (size_t) npb * K) * sizeof(float);
        gcn_f32_gemm_tinyk_lds<<<grid, 256, nbytes, stream>>>(A, B, C, M, N, K, lda, ldb, ldc, sA, sB, sC, r2, npb);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    if (K <= GCN_F32_TINYK_MAX_K) {
        const dim3 grid((M * N + 255) / 256, nb);
        gcn_f32_gemm_tinyk<<<grid, 256, 0, stream>>>(A, B, C, M, N, K, lda, ldb, ldc, sA, sB, sC, r2);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    return false;
}
#endif // defined(GGML_USE_HIP)

#if defined(GGML_USE_HIP)
// one F32 GEMM C[m + n*ldc] = sum_k A[m*lda + k]*B[n*ldb + k] with the GCN kernels (rocBLAS has no gfx906 Tensile)
static void gcn_f32_gemm_launch(ggml_cuda_pool & pool, const float * A, const float * B, float * C,
        const int M, const int N, const int K, const int lda, const int ldb, const int ldc, cudaStream_t stream) {
    if (gcn_f32_gemm_batched(A, B, C, M, N, K, lda, ldb, ldc, 1, 0, 0, 0, 1, stream)) {
        return;
    }
    if (M <= GCN_F32_SKINNY_MAX_M) {
        gcn_f32_gemm_skinny_launch(
            A, B, C,
            M, N, K,
            lda, ldb, ldc, stream);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const dim3 block(256);
    const dim3 grid((N + GCN_F32_RB_BN - 1) / GCN_F32_RB_BN, (M + GCN_F32_RB_BM - 1) / GCN_F32_RB_BM);
    const bool vec = lda % 4 == 0 && ldb % 4 == 0 &&
        (uintptr_t) A % 16 == 0 && (uintptr_t) B % 16 == 0;
    // skinny problems: split K until ~2 tiles per CU, each slice >= 128 deep
    static const bool no_splitk = getenv("GGML_CUDA_NO_F32_SPLITK") != nullptr;
    int splits = 1;
    while (!no_splitk && (int64_t) grid.x * grid.y * splits < 120 && K / (2 * splits) >= 128) {
        splits *= 2;
    }
    if (splits > 1) {
        const int k_chunk = (int) ((((K + splits - 1) / splits) + GCN_F32_RB_BK - 1) / GCN_F32_RB_BK * GCN_F32_RB_BK);
        const int64_t n_out = (int64_t) M * N;
        ggml_cuda_pool_alloc<float> part(pool, (size_t) n_out * splits);
        const dim3 gridz(grid.x, grid.y, splits);
        if (vec) {
            gcn_f32_gemm_tn_rb_splitk<true><<<gridz, block, 0, stream>>>(
                A, B, part.get(),
                M, N, K, lda, ldb, M, k_chunk, n_out);
        } else {
            gcn_f32_gemm_tn_rb_splitk<false><<<gridz, block, 0, stream>>>(
                A, B, part.get(),
                M, N, K, lda, ldb, M, k_chunk, n_out);
        }
        gcn_f32_splitk_reduce<<<(n_out + 255) / 256, 256, 0, stream>>>(part.get(), C, M, N, ldc, splits);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (vec) {
        gcn_f32_gemm_tn_rb<true><<<grid, block, 0, stream>>>(
            A, B, C,
            M, N, K, lda, ldb, ldc);
    } else {
        gcn_f32_gemm_tn_rb<false><<<grid, block, 0, stream>>>(
            A, B, C,
            M, N, K, lda, ldb, ldc);
    }
    CUDA_CHECK(cudaGetLastError());
    return;
}
#endif // defined(GGML_USE_HIP)

template<ggml_type compute_type>
static void ggml_cuda_mul_mat_cublas_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    using traits = batched_mul_mat_traits<compute_type>;
    using cuda_t = typename traits::cuda_type;

    // F32 chunks can have padding between rows to preserve the original destination stride.
    GGML_ASSERT(ggml_is_contiguous(dst) ||
        (compute_type == GGML_TYPE_F32 && ggml_is_contiguous_1(dst)));

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t ldc = nb1 / sizeof(float);
    const int64_t ne_dst = ggml_nelements(dst);
    cudaStream_t main_stream = ctx.stream();
    cublasHandle_t cublas_h = ctx.cublas_handle();

    const size_t src0_ts = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == src0_ts);
    int64_t s01 = nb01 / src0_ts;
    int64_t s02 = nb02 / src0_ts;
    int64_t s03 = nb03 / src0_ts;

    const size_t src1_ts = ggml_type_size(src1->type);
    GGML_ASSERT(nb10 == src1_ts);
    int64_t s11 = nb11 / src1_ts;
    int64_t s12 = nb12 / src1_ts;
    int64_t s13 = nb13 / src1_ts;

    float * dst_ddf = (float *) dst->data;

    const cuda_t * src0_ptr = nullptr;
    const cuda_t * src1_ptr = nullptr;

    ggml_cuda_pool_alloc<cuda_t> src0_alloc(ctx.pool());
    ggml_cuda_pool_alloc<cuda_t> src1_alloc(ctx.pool());

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    if (src0->type == compute_type) {
        src0_ptr = (const cuda_t *) src0->data;
    } else {
        src0_alloc.alloc(ggml_nelements(src0));

        if (ggml_is_contiguously_allocated(src0)) {
            const auto convert_func = traits::convert(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ggml_nelements(src0), main_stream);
            const size_t src0_bs = ggml_blck_size(src0->type);
            s01 *= src0_bs;
            s02 *= src0_bs;
            s03 *= src0_bs;
        } else {
            const auto convert_func = traits::convert_nc(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ne00, ne01, ne02, ne03, s01, s02, s03, main_stream);
            s01 = ne00;
            s02 = ne01*s01;
            s03 = ne02*s02;
            is_src0_cont_2 = true;
        }
        src0_ptr = src0_alloc.get();
    }

    if (src1->type == compute_type) {
        src1_ptr = (const cuda_t *) src1->data;
    } else {
        src1_alloc.alloc(ggml_nelements(src1));

        if (ggml_is_contiguously_allocated(src1)) {
            const auto convert_func = traits::convert(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ggml_nelements(src1), main_stream);
            const size_t src1_bs = ggml_blck_size(src1->type);
            s11 *= src1_bs;
            s12 *= src1_bs;
            s13 *= src1_bs;
        } else {
            const auto convert_func = traits::convert_nc(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ne10, ne11, ne12, ne13, s11, s12, s13, main_stream);
            s11 = ne10;
            s12 = ne11*s11;
            s13 = ne12*s12;
            is_src1_cont_2 = true;
        }
        src1_ptr = src1_alloc.get();
    }

    ggml_cuda_pool_alloc<cuda_t> dst_temp(ctx.pool());
    char * dst_ptr;
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    cublasComputeType_t cu_compute_type = traits::compute_type;
    cudaDataType_t cu_data_type = traits::data_type;
    cudaDataType_t cu_data_type_a = traits::data_type;
    cudaDataType_t cu_data_type_b = traits::data_type;
    const void * alpha = traits::get_alpha();
    const void * beta = traits::get_beta();

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    bool prefer_f32_output = false;
    if (compute_type == GGML_TYPE_F16) {
        prefer_f32_output = cc == GGML_CUDA_CC_VOLTA || GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_CDNA(cc);
    } else if (compute_type == GGML_TYPE_BF16) {
        prefer_f32_output = !GGML_CUDA_CC_IS_RDNA3(cc) && !GGML_CUDA_CC_IS_RDNA4_M(cc) && !GGML_CUDA_CC_IS_CDNA(cc);
    }

    if (prefer_f32_output) {
        dst_ptr = (char *) dst_ddf;
        cu_compute_type = batched_mul_mat_traits<GGML_TYPE_F32>::compute_type;
        cu_data_type = batched_mul_mat_traits<GGML_TYPE_F32>::data_type;
        alpha = batched_mul_mat_traits<GGML_TYPE_F32>::get_alpha();
        beta = batched_mul_mat_traits<GGML_TYPE_F32>::get_beta();
    } else {
        if constexpr (compute_type == GGML_TYPE_F32) {
            dst_ptr = (char *) dst_ddf;  // Direct F32 output
        } else {
            dst_ptr = (char *) dst_temp.alloc(ne_dst);
            nbd2 /= sizeof(float) / sizeof(cuda_t);
            nbd3 /= sizeof(float) / sizeof(cuda_t);
        }
    }

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    // Theoretically cublasGemmStridedBatchedEx would always work, even for a single matrix.
    // However, for some old NVIDIA and AMD GPUs the strided/Ex GEMM is much slower,
    //     probably because the internal kernel selection logic is suboptimal.
#if defined(GGML_USE_HIP)
    // GCN: every F32 GEMM, batched and broadcast ones included, on the GCN kernels, one launch per matrix
    if constexpr (compute_type == GGML_TYPE_F32) {
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            for (int64_t i13 = 0; i13 < ne13; ++i13) {
                const float * A3 = (const float *) src0_ptr + (i13/r3)*s03;
                const float * B3 = (const float *) src1_ptr + i13*s13;
                float       * C3 = (float *) (dst_ptr + i13*nbd3);
                if (gcn_f32_gemm_batched(A3, B3, C3, (int) ne01, (int) ne11, (int) ne10, (int) s01, (int) s11, (int) ldc, (int) ne12,
                        s02, s12, (int64_t) (nbd2 / sizeof(float)), (int) r2, main_stream)) {
                    continue;
                }
                for (int64_t i12 = 0; i12 < ne12; ++i12) {
                    const float * A = A3 + (i12/r2)*s02;
                    const float * B = B3 + i12*s12;
                    float       * C = (float *) ((char *) C3 + i12*nbd2);
                    gcn_f32_gemm_launch(ctx.pool(), A, B, C, (int) ne01, (int) ne11, (int) ne10,
                        (int) s01, (int) s11, (int) ldc, main_stream);
                }
            }
            return;
        }
    }
#endif // defined(GGML_USE_HIP)

    if (compute_type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    (const float *) alpha, (const float *) src0_ptr, s01,
                                           (const float *) src1_ptr, s11,
                    (const float *) beta,  (float       *)  dst_ptr, ldc));
    } else if (ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr, cu_data_type_a, s01,
                           src1_ptr, cu_data_type_b, s11,
                    beta,   dst_ptr, cu_data_type,   ldc,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
        // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
        const int64_t sma = ne02 == 1 ? s03 : s02;
        const int64_t smb = ne12 == 1 ? s13 : s12;

        // there is no broadcast and src0, src1 are contiguous across dims 2, 3
        // use cublasGemmStridedBatchedEx
        CUBLAS_CHECK(
        cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, src0_ptr, cu_data_type_a, s01, sma,     // strideA
                       src1_ptr, cu_data_type_b, s11, smb,     // strideB
                beta,   dst_ptr, cu_data_type,   ldc, ne1*ldc, // strideC
                ne12*ne13,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        // use cublasGemmBatchedEx
        const int64_t ne23 = ne12*ne13;

        ggml_cuda_pool_alloc<const void *> ptrs_src(ctx.pool(), 2*ne23);
        ggml_cuda_pool_alloc<      void *> ptrs_dst(ctx.pool(), 1*ne23);

        const size_t src_type_size = sizeof(cuda_t);

        const int threads_x = 16;
        const int threads_y = 16;
        const dim3 block_dims(threads_x, threads_y);

        const dim3 grid_dims(
            (ne13 + threads_x - 1) / threads_x,
            (ne12 + threads_y - 1) / threads_y
        );
        k_compute_batched_ptrs<<<grid_dims, block_dims, 0, main_stream>>>(
                src0_ptr, src1_ptr, dst_ptr,
                ptrs_src.get(), ptrs_dst.get(),
                ne12, ne13,
                ne23,
                s02*src_type_size, s03*src_type_size,
                s12*src_type_size, s13*src_type_size,
                nbd2, nbd3,
                r2, r3);

        CUDA_CHECK(cudaGetLastError());

        CUBLAS_CHECK(
        cublasGemmBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, s01,
                       (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ldc,
                ne23,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Convert output back to F32 if needed
    if (cu_data_type != CUDA_R_32F) {
        const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(traits::ggml_type_val);
        to_fp32_cuda(dst_temp.get(), dst_ddf, ne_dst, main_stream);
    }
}

static void ggml_cuda_mul_mat_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const ggml_prec prec = ggml_prec_get_acc(dst);
    ggml_type compute_type = src0->type;
    if (ggml_is_quantized(compute_type) || compute_type == GGML_TYPE_F8_E4M3) {
        compute_type = fast_fp16_hardware_available(cc) ? GGML_TYPE_F16 : GGML_TYPE_F32;
        if (ggml_cuda_info().devices[ctx.device].prefer_fp32_acc) {
            compute_type = GGML_TYPE_BF16;
        }
    } else if (compute_type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc)) {
        compute_type = GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_BF16 && !fast_bf16_hardware_available(cc)) {
        if (GGML_CUDA_CC_IS_AMD(cc) && src1->ne[1] > 32) {
            compute_type = GGML_TYPE_F32;
        }
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && src1->ne[1] > (cc >= GGML_CUDA_CC_VOLTA ? 8 : 128)) {
            compute_type = GGML_TYPE_F32;
        }
    }
    // F16 is the only compute type that can not satisfy a request for BF16
    if (prec == GGML_PREC_BF16 && compute_type == GGML_TYPE_F16) {
        compute_type = fast_bf16_hardware_available(cc) ? GGML_TYPE_BF16 : GGML_TYPE_F32;
    } else if (prec == GGML_PREC_F32) {
        compute_type = GGML_TYPE_F32;
    }

    const char * env_c = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
    if (env_c != nullptr) {
        std::string env_cpp = env_c;
        for (char & c : env_cpp) {
            c = std::tolower(c);
        }
        if (env_cpp == "f32" || env_cpp == "fp32") {
            compute_type = GGML_TYPE_F32;
        } else if (env_cpp == "f16" || env_cpp == "fp16") {
            compute_type = GGML_TYPE_F16;
        } else if (env_cpp == "bf16") {
            compute_type = GGML_TYPE_BF16;
        } else if (env_cpp != "auto") {
            GGML_LOG_WARN("%s: unknown value for GGML_CUDA_CUBLAS_COMPUTE_TYPE: %s", __func__, env_cpp.c_str());
        }
    }

#if defined(GGML_USE_HIP)
    // GCN: rocBLAS has no gfx906 kernels, so F16/BF16 and quantized GEMMs convert src0 and run the GCN F32 GEMM
    if (GGML_CUDA_CC_IS_GCN(cc)) {
        compute_type = GGML_TYPE_F32;
    }
#endif // defined(GGML_USE_HIP)

    constexpr size_t max_src0_convert_size = 512ull * 1024 * 1024;
    const size_t src0_f32_size = ggml_nelements(src0) * sizeof(float);

    if (compute_type == GGML_TYPE_F32 &&
            (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
            src0_f32_size > max_src0_convert_size) {
        const size_t f32_row_size = src0_f32_size / src0->ne[1];
        const int64_t rows_per_chunk = std::max<int64_t>(1, (int64_t) (max_src0_convert_size / f32_row_size));

        if (rows_per_chunk < src0->ne[1]) {
            ggml_tensor src0_chunk = *src0;
            ggml_tensor dst_chunk = *dst;

            for (int64_t i01 = 0; i01 < src0->ne[1]; i01 += rows_per_chunk) {
                src0_chunk.ne[1] = std::min(rows_per_chunk, src0->ne[1] - i01);
                src0_chunk.data = (char *) src0->data + i01*src0->nb[1];

                dst_chunk.ne[0] = src0_chunk.ne[1];
                dst_chunk.data = (char *) dst->data + i01*dst->nb[0];

                ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, &src0_chunk, src1, &dst_chunk);
            }
            return;
        }
    }

    switch (compute_type) {
        case GGML_TYPE_F32:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_F16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr,
                                          const ggml_tensor * ffn_up_scale = nullptr,
                                          const ggml_tensor * ffn_gate_scale = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;
    const bool has_scale = ffn_up_scale != nullptr || ffn_gate_scale != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }
    if (has_scale && (!ffn_up_scale || !ffn_gate_scale)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    // GCN-repacked weights cannot go through the fused gate/up kernels; the
    // plain gate/up/glu pattern has its own repacked kernel (ggml_cuda_try_fuse)
    if ((ffn_up->src[0]->buffer   && ggml_backend_buft_is_cuda_repack(ffn_up->src[0]->buffer->buft)) ||
        (ffn_gate->src[0]->buffer && ggml_backend_buft_is_cuda_repack(ffn_gate->src[0]->buffer->buft))) {
        return !has_bias && !has_scale && glu->op == GGML_OP_GLU &&
            glu->src[0] == ffn_gate && glu->src[1] == ffn_up && ffn_up->src[1] == ffn_gate->src[1] &&
            ffn_up->src[2] == ffn_gate->src[2] && !ggml_get_op_params_i32(glu, 1) &&
            ggml_cuda_repack_should_fuse_glu(ffn_up, ffn_gate, glu);
    }

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_bias_src   = has_scale ? ffn_up_scale   : ffn_up;
    const ggml_tensor * ffn_gate_bias_src = has_scale ? ffn_gate_scale : ffn_gate;
    const ggml_tensor * ffn_up_out        = has_bias ? ffn_up_bias     : ffn_up_bias_src;
    const ggml_tensor * ffn_gate_out      = has_bias ? ffn_gate_bias   : ffn_gate_bias_src;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_scale) {
        if (ffn_up_scale->op != GGML_OP_MUL || ffn_gate_scale->op != GGML_OP_MUL) {
            return false;
        }
        const bool up_has_mm   = ffn_up_scale->src[0] == ffn_up || ffn_up_scale->src[1] == ffn_up;
        const bool gate_has_mm = ffn_gate_scale->src[0] == ffn_gate || ffn_gate_scale->src[1] == ffn_gate;
        if (!up_has_mm || !gate_has_mm) {
            return false;
        }
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up_bias_src || ffn_up_bias->src[1] == ffn_up_bias_src;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate_bias_src || ffn_gate_bias->src[1] == ffn_gate_bias_src;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up_bias_src || ffn_gate_bias->src[0] != ffn_gate_bias_src) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor, const ggml_tensor * gate = nullptr) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    if (src0->buffer && ggml_backend_buft_is_cuda_repack(src0->buffer->buft)) {
        return false; // non-canonical layout; handled by ggml_cuda_mul_mat_repacked
    }

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 ||
         src0->type == GGML_TYPE_F8_E4M3) &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    use_mul_mat_vec_f = use_mul_mat_vec_f && ggml_cuda_should_use_mmvf(src0, cc, warp_size, is_mul_mat_id ? src1->ne[2] : src1->ne[1]);

    if (gate && !ggml_cuda_should_use_mmvf(gate->src[0], cc, warp_size, is_mul_mat_id ? src1->ne[2] : src1->ne[1])) {
        return false;
    }

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    if (src0->buffer && ggml_backend_buft_is_cuda_repack(src0->buffer->buft)) {
        return false; // non-canonical layout; handled by ggml_cuda_mul_mat_repacked
    }

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    bool use_mul_mat_vec_q = ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]) && !bad_padding_clear &&
                             src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;

    // fusion is not universally faster on Pascal
    if (cc < GGML_CUDA_CC_VOLTA) {
        return false;
    }
    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > get_mmvq_mmid_max_batch(src0->type, cc)) {
        return false;
    }

    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat_id
    if (tensor->op == GGML_OP_MUL_MAT_ID && ggml_cuda_should_use_mmq_few(src0, src1, tensor->src[2], cc)) {
        return false;
    }

    return use_mul_mat_vec_q;
}

static bool ggml_cuda_match_shared_expert(const ggml_cgraph * graph, int routed_idx, int shared_idx) {
    if (routed_idx + 2 >= graph->n_nodes || shared_idx + 2 >= graph->n_nodes || shared_idx < routed_idx + 3) {
        return false;
    }
    const int nodes[] = { routed_idx, routed_idx + 1, routed_idx + 2, shared_idx, shared_idx + 1, shared_idx + 2 };
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU,
                           GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int outputs[] = { routed_idx + 2, shared_idx + 2 };
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 6, ops, outputs, 2)) {
        return false;
    }

    const ggml_tensor * routed = graph->nodes[routed_idx + 2];
    const ggml_tensor * shared = graph->nodes[shared_idx + 2];
    const ggml_tensor * gate = routed->src[0];
    const ggml_tensor * up = routed->src[1];
    const ggml_tensor * shared_gate = shared->src[0];
    const ggml_tensor * shared_up = shared->src[1];
    const auto is_pair = [&](const ggml_tensor * a, const ggml_tensor * b, int idx) {
        return (a == graph->nodes[idx] && b == graph->nodes[idx + 1]) ||
               (b == graph->nodes[idx] && a == graph->nodes[idx + 1]);
    };
    // only batch-size independent checks here: graph_optimize must produce the same graph topology for every ubatch
    // size, otherwise ggml-alloc has to re-reserve (and the scheduler to synchronize) at runtime.
    // the MMVQ batch size check is done in ggml_cuda_try_fuse
    if (!is_pair(gate, up, routed_idx) || !is_pair(shared_gate, shared_up, shared_idx) ||
            !ggml_cuda_should_fuse_mul_mat(up, gate, routed) ||
            !ggml_cuda_should_fuse_mul_mat(shared_up, shared_gate, shared) ||
            !up->src[0]->buffer ||
            !ggml_is_quantized(up->src[0]->type)) {
        return false;
    }
    const ggml_tensor * input = up->src[1];
    const ggml_tensor * weight = up->src[0];
    const ggml_tensor * shared_weight = shared_up->src[0];
    // mmvq reads canonical ggml blocks: reject if either routed or shared weights are GCN-repacked
    // (e.g. Q4_0 / IQ4_NL / IQ4_XS / IQ3_S repack 2D shared experts while leaving 3D routed experts raw)
    if (!gate->src[0]->buffer || !shared_weight->buffer || !shared_gate->src[0]->buffer ||
            ggml_backend_buft_is_cuda_repack(weight->buffer->buft) ||
            ggml_backend_buft_is_cuda_repack(gate->src[0]->buffer->buft) ||
            ggml_backend_buft_is_cuda_repack(shared_weight->buffer->buft) ||
            ggml_backend_buft_is_cuda_repack(shared_gate->src[0]->buffer->buft)) {
        return false;
    }
    if (input->op != GGML_OP_RESHAPE || input->src[0] != shared_up->src[1] ||
            input->ne[1] != 1 || input->ne[3] != 1 || !ggml_is_contiguous(input) ||
            !ggml_is_contiguous(shared_up->src[1]) || !ggml_is_matrix(shared_up->src[1]) ||
            weight->type != shared_weight->type || weight->ne[0] != shared_weight->ne[0] ||
            weight->ne[1] != shared_weight->ne[1] || weight->nb[1] != shared_weight->nb[1] || weight->ne[3] != 1 ||
            !ggml_is_matrix(shared_weight) || !ggml_is_contiguous(shared_weight) ||
            !ggml_is_contiguous(shared_gate->src[0]) || !ggml_is_contiguous(routed) || !ggml_is_contiguous(shared)) {
        return false;
    }
    if (shared_weight->op != GGML_OP_NONE || shared_gate->src[0]->op != GGML_OP_NONE ||
            ggml_get_glu_op(routed) != ggml_get_glu_op(shared) ||
            ggml_get_op_params_f32(routed, 3) != ggml_get_op_params_f32(shared, 3)) {
        return false;
    }
    return true;
}

// The weight scale that scale_node (MUL) applies to the output of mm_node (MUL_MAT), or nullptr.
// Shared by ggml_cuda_try_fuse and graph_optimize so that both accept the same patterns.
static const ggml_tensor * ggml_cuda_get_mul_mat_scale(const ggml_tensor * scale_node, const ggml_tensor * mm_node) {
    const bool scale_lhs_mm = scale_node->src[0] == mm_node;
    const bool scale_rhs_mm = scale_node->src[1] == mm_node;
    if (!scale_lhs_mm && !scale_rhs_mm) {
        return nullptr;
    }

    const ggml_tensor * scale = scale_lhs_mm ? scale_node->src[1] : scale_node->src[0];
    if ((mm_node->src[0]->type != GGML_TYPE_NVFP4 && mm_node->src[0]->type != GGML_TYPE_F8_E4M3) || scale_node->type != GGML_TYPE_F32 ||
            scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != 1 ||
            !ggml_are_same_shape(scale_node, mm_node)) {
        return nullptr;
    }

    return scale;
}

// The same for MUL_MAT_ID with one scale per expert: RESHAPE, REPEAT and GET_ROWS (by the ids) of the scales, then the MUL.
static const ggml_tensor * ggml_cuda_get_mul_mat_id_scale(const ggml_tensor * reshape, const ggml_tensor * repeat, const ggml_tensor * getrows,
        const ggml_tensor * scale_node, const ggml_tensor * mm_node) {
    if (repeat->src[0] != reshape || getrows->src[0] != repeat || getrows->src[1] != mm_node->src[2]) {
        return nullptr;
    }
    if (!((scale_node->src[0] == mm_node && scale_node->src[1] == getrows) ||
            (scale_node->src[0] == getrows && scale_node->src[1] == mm_node))) {
        return nullptr;
    }

    const ggml_tensor * scale = reshape->src[0];
    if ((mm_node->src[0]->type != GGML_TYPE_NVFP4 && mm_node->src[0]->type != GGML_TYPE_F8_E4M3) || scale_node->type != GGML_TYPE_F32 ||
            scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != mm_node->src[0]->ne[2] ||
            !ggml_are_same_shape(scale_node, mm_node)) {
        return nullptr;
    }

    return scale;
}

// Buffer- and batch-size independent, so graph_optimize produces the same graph topology for every ubatch size (see #29986).
// up_scale/gate_scale: the MUL nodes that apply the NVFP4 weight scales (per tensor or per expert) between the MUL_MATs and the GLU.
static bool ggml_cuda_mul_mat_q_fusion_matches(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, const int device,
        const ggml_tensor * up_scale = nullptr, const ggml_tensor * gate_scale = nullptr) {
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];

    if ((up->op != GGML_OP_MUL_MAT && up->op != GGML_OP_MUL_MAT_ID) || !ggml_cuda_mmq_fusion_supported(x_up->type) || y->type != GGML_TYPE_F32) {
        return false;
    }

    if ((x_up->buffer && ggml_backend_buft_is_cuda_repack(x_up->buffer->buft)) ||
            (gate->src[0]->buffer && ggml_backend_buft_is_cuda_repack(gate->src[0]->buffer->buft))) {
        return false;
    }

    // The fused kernel is only compiled for weights whose rows fill whole tiles (no fallback).
    if (ggml_cuda_mmq_needs_fallback(x_up->ne[1])) {
        return false;
    }

    if (!ggml_cuda_should_fuse_mul_mat(up, gate, glu, nullptr, nullptr, up_scale, gate_scale)) {
        return false;
    }

    // The fused kernel runs both MUL_MATs at one src1 precision, see ggml_cuda_mul_mat_q.
    if (ggml_prec_get_src(up, 1) != ggml_prec_get_src(gate, 1)) {
        return false;
    }

    // The fused write-back applies SWIGLU_OAI with the default alpha and limit of ggml_cuda_op_swiglu_oai_single.
    if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_OAI && (ggml_get_op_params_f32(glu, 2) != 1.702f || ggml_get_op_params_f32(glu, 3) != 7.0f)) {
        return false;
    }

    // NVIDIA only: the fused write-back relies on the MMA accumulator layout.
    return turing_mma_available(ggml_cuda_info().devices[device].cc);
}

static bool ggml_cuda_should_fuse_mul_mat_q(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu,
        const ggml_tensor * up_scale = nullptr, const ggml_tensor * gate_scale = nullptr) {
    // A hinted matmul can be fused, but its unfused path may be faster (e.g. FWHT for GGML_HINT_SRC0_IS_HADAMARD).
    if (ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE) {
        return false;
    }

    // The padding of a compute-buffer weight that is a view cannot be cleared, see ggml_cuda_mul_mat.
    const auto bad_padding_clear = [](const ggml_tensor * x) {
        return ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(x) != ggml_backend_buffer_get_alloc_size(x->buffer, x) && x->view_src;
    };
    const int device = ggml_cuda_get_device();
    if (!ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, device, up_scale, gate_scale) || bad_padding_clear(up->src[0]) || bad_padding_clear(gate->src[0])) {
        return false;
    }

    // The batch size checks are done here, not in ggml_cuda_mul_mat_q_fusion_matches.
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];
    const int           cc   = ggml_cuda_info().devices[device].cc;

    // For MUL_MAT_ID: the MMVQ/MMQ choice of ggml_cuda_mul_mat_id, with the nominal tiles of all experts (the per-expert token counts are only known on the GPU).
    const bool    is_id     = up->op == GGML_OP_MUL_MAT_ID;
    const int64_t ncols     = is_id ? y->ne[2]    : y->ne[1];
    const int64_t nchannels = is_id ? x_up->ne[2] : y->ne[2]*y->ne[3];
    const bool    use_mmvq  = is_id ? ncols <= get_mmvq_mmid_max_batch(x_up->type, cc) : ggml_cuda_should_use_mmvq(x_up->type, cc, ncols);
    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat; for MUL_MAT_ID the fused MMQ keeps the expert gate and up
    if (!is_id && ggml_cuda_should_use_mmq_few(x_up, y, nullptr, cc)) {
        return false;
    }
    if (use_mmvq || !ggml_cuda_should_use_mmq(x_up->type, cc, ncols, /*n_experts =*/ is_id ? x_up->ne[2] : 0)) {
        return false;
    }

    // The fused kernel needs one block per tile (no stream-k split), so only fuse if the tiling is efficient.
    return ggml_cuda_mmq_fusion_is_efficient(x_up->type, ggml_prec_get_src(up, 1), x_up->ne[1], ncols, nchannels, device);
}

static void ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS

    if (ggml_cuda_op_mul_mat_use_fwht(dst) && ggml_cuda_op_fwht(ctx, src1, dst)) {
        return;
    }

    // GCN-repacked weights have a non-canonical layout; they take their
    // own matvec / dequant+GEMM path (see repack-gcn.cu).
    if (src0->buffer != nullptr && ggml_backend_buft_is_cuda_repack(src0->buffer->buft)) {
        ggml_cuda_mul_mat_repacked(ctx, src0, src1, dst);
        return;
    }

    // If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_vec_q or mul_mat_q.
    // But if src0 is also a view of another tensor then this cannot be done safely because it may overwrite valid tensor data.
    // Therefore, in such cases use cuBLAS.
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
    if (bad_padding_clear || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
        return;
    }

    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;

#if defined(GGML_USE_HIP)
    // batched F32 GEMMs with few rows or a short reduction (Inkling's per-token mix attention): one batched GCN launch
    // in the cuBLAS path instead of mul_mat_vec_f, whose blocks each do a handful of FMAs here
    static const bool no_gcn_batched = getenv("GGML_CUDA_NO_GCN_BATCHED_F32") != nullptr;
    if (!no_gcn_batched && GGML_CUDA_CC_IS_GCN(cc) && src0->type == GGML_TYPE_F32 && ne12 > 1 &&
            (ne01 <= GCN_F32_SKINNY_MAX_M || ne00 <= GCN_F32_TINYK_MAX_K) && ne12 % ne02 == 0 && ne13 % ne03 == 0 && ne12 <= 65535 &&
            nb00 == sizeof(float) && nb10 == sizeof(float) && ggml_is_contiguous(dst)) {
        ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
        return;
    }

    static const bool no_f32_nc = getenv("GGML_CUDA_NO_F32_NC") != nullptr;
    // 2..16 columns (and chunked up to 128 for few-row gates or 32 for routers): each weight row
    // read once per chunk, avoiding rocBLAS's 25x slowdown on skinny F32 shapes (e.g. 2048x1).
    const int64_t f32_nc_max = (ne01 <= 16 && ne00 >= 2048) ? 128 : (ne01 <= 1024 ? 32 : 16);
    if (!no_f32_nc && GGML_CUDA_CC_IS_GCN(cc) && src0->type == GGML_TYPE_F32 && ne11 >= 2 && ne11 <= f32_nc_max && ne00 >= 1024 &&
            ne00 % 4 == 0 && ne01 <= 16384 && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
            nb00 == sizeof(float) && nb10 == sizeof(float) && nb01 % 16 == 0 && nb11 % 16 == 0 && nb0 == sizeof(float) &&
            (uintptr_t) src0->data % 16 == 0 && (uintptr_t) src1->data % 16 == 0) {
        const float * A  = (const float *) src0->data;
        const float * x  = (const float *) src1->data;
        float       * y  = (float *) dst->data;
        const int64_t lda = nb01 / sizeof(float);
        const int64_t sx  = nb11 / sizeof(float);
        const int64_t sy  = nb1  / sizeof(float);
        const int rows_per_block = 256 / warp_size;
        for (int64_t c0 = 0; c0 < ne11; c0 += 16) {
            const int64_t nc_cur = std::min<int64_t>(16, ne11 - c0);
            const float * x_c = x + c0 * sx;
            float       * y_c = y + c0 * sy;
            if (nc_cur == 1) {
                if (ne01 <= 16 && ne00 >= 2048) {
                    gcn_f32_matvec_fewrows<<<ne01, 1024, 0, ctx.stream()>>>(A, x_c, y_c, (int) ne00, lda);
                } else {
                    const int nblk = (ne01 + rows_per_block - 1) / rows_per_block;
                    gcn_f32_matvec_rows_chunk<1, 9><<<nblk, 256, 0, ctx.stream()>>>(A, x_c, y_c, (int) ne00, lda, (int) ne01, 0, 0);
                }
                continue;
            }
            auto launch = [&](auto nc) {
                constexpr int NC = decltype(nc)::value;
                if (ne01 <= 16 && ne00 >= 2048) {
                    gcn_f32_matvec_fewrows_nc<NC><<<ne01, 1024, 0, ctx.stream()>>>(A, x_c, y_c, (int) ne00, lda, sx, sy);
                } else {
                    static const bool no_chunk = getenv("GGML_CUDA_NO_F32_ROWS_CHUNK") != nullptr;
                    const int nblk = (ne01 + rows_per_block - 1) / rows_per_block;
                    if (!no_chunk && warp_size == 64) {
                        constexpr int CH = NC <= 3 ? 9 : NC <= 5 ? 6 : 4;
                        gcn_f32_matvec_rows_chunk<NC, CH><<<nblk, 256, 0, ctx.stream()>>>(A, x_c, y_c, (int) ne00, lda, (int) ne01, sx, sy);
                    } else {
                        gcn_f32_matvec_rows_nc<NC><<<nblk, 256, 0, ctx.stream()>>>(A, x_c, y_c, (int) ne00, lda, (int) ne01, sx, sy);
                    }
                }
            };
            switch (nc_cur) {
                case 2:  launch(std::integral_constant<int, 2>{}); break;
                case 3:  launch(std::integral_constant<int, 3>{}); break;
                case 4:  launch(std::integral_constant<int, 4>{}); break;
                case 5:  launch(std::integral_constant<int, 5>{}); break;
                case 6:  launch(std::integral_constant<int, 6>{}); break;
                case 7:  launch(std::integral_constant<int, 7>{}); break;
                case 8:  launch(std::integral_constant<int, 8>{}); break;
                case 9:  launch(std::integral_constant<int, 9>{}); break;
                case 10: launch(std::integral_constant<int, 10>{}); break;
                case 11: launch(std::integral_constant<int, 11>{}); break;
                case 12: launch(std::integral_constant<int, 12>{}); break;
                case 13: launch(std::integral_constant<int, 13>{}); break;
                case 14: launch(std::integral_constant<int, 14>{}); break;
                case 15: launch(std::integral_constant<int, 15>{}); break;
                default: launch(std::integral_constant<int, 16>{}); break;
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) && src0->type == GGML_TYPE_F32 && ne11 == 1 && ne01 <= 16 && ne00 >= 2048 &&
            ne00 % 4 == 0 && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
            nb00 == sizeof(float) && nb10 == sizeof(float) && nb01 % 16 == 0 && nb0 == sizeof(float) &&
            (uintptr_t) src0->data % 16 == 0 && (uintptr_t) src1->data % 16 == 0) {
        gcn_f32_matvec_fewrows<<<ne01, 1024, 0, ctx.stream()>>>(
            (const float *) src0->data, (const float *) src1->data, (float *) dst->data, (int) ne00, nb01 / sizeof(float));
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    static const bool no_f32_rows       = getenv("GGML_CUDA_NO_F32_ROWS") != nullptr;
    static const bool no_f32_rows_chunk = getenv("GGML_CUDA_NO_F32_ROWS_CHUNK") != nullptr;
    if (!no_f32_rows && GGML_CUDA_CC_IS_GCN(cc) && src0->type == GGML_TYPE_F32 && ne11 == 1 && ne01 > 16 && ne01 <= 16384 &&
            ne00 >= 1024 && ne00 % 4 == 0 && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
            nb00 == sizeof(float) && nb10 == sizeof(float) && nb01 % 16 == 0 && nb0 == sizeof(float) &&
            (uintptr_t) src0->data % 16 == 0 && (uintptr_t) src1->data % 16 == 0) {
        const int rows_per_block = 256 / warp_size;
        const dim3 grid((ne01 + rows_per_block - 1) / rows_per_block);
        auto args = std::make_tuple((const float *) src0->data, (const float *) src1->data, (float *) dst->data, (int) ne00, (int64_t) (nb01 / sizeof(float)), (int) ne01);
        if (warp_size == 64 && ne00 == 2560) {
            std::apply([&](auto... a) { gcn_f32_matvec_rows<10><<<grid, 256, 0, ctx.stream()>>>(a...); }, args);
        } else if (warp_size == 64 && !no_f32_rows_chunk) {
            gcn_f32_matvec_rows_chunk<1, 9><<<grid, 256, 0, ctx.stream()>>>(
                (const float *) src0->data, (const float *) src1->data,
                (float *) dst->data, (int) ne00, (int64_t) (nb01 / sizeof(float)), (int) ne01, 0, 0);
        } else {
            std::apply([&](auto... a) { gcn_f32_matvec_rows<0><<<grid, 256, 0, ctx.stream()>>>(a...); }, args);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif // defined(GGML_USE_HIP)

    if (ggml_cuda_should_use_mmvf(src0, cc, warp_size, ne11)) {
        // The custom vector kernel can be used over batched cuBLAS GEMM.
        // But this is only faster for GPUs without tensor cores or with a thin src0 matrix (particularly KQV in attention)
        ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
        return;
    }
    // On RDNA GPUs without fast BF16 hardware (RDNA1/RDNA2), rocBLAS falls back to
    // emulated BF16 for N=9..32; chunking MMVF in <=8-column slices avoids that
    // path while preserving full FP32 accumulation.
    static const bool no_bf16_mmvf_chunk = getenv("GGML_CUDA_NO_BF16_MMVF_CHUNK") != nullptr;
    if (!no_bf16_mmvf_chunk && src0->type == GGML_TYPE_BF16 &&
            GGML_CUDA_CC_IS_RDNA(cc) && !fast_bf16_hardware_available(cc) &&
            ne11 > MMVF_MAX_BATCH_SIZE && ne11 <= 32 &&
            ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
            src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
            ggml_cuda_should_use_mmvf(src0, cc, warp_size, MMVF_MAX_BATCH_SIZE)) {
        for (int64_t c0 = 0; c0 < ne11; c0 += MMVF_MAX_BATCH_SIZE) {
            const int64_t nc = std::min<int64_t>(MMVF_MAX_BATCH_SIZE, ne11 - c0);
            ggml_tensor src1_s = *src1;
            src1_s.data  = (char *) src1->data + c0 * src1->nb[1];
            src1_s.ne[1] = nc;
            src1_s.nb[2] = src1_s.nb[1] * nc;
            src1_s.nb[3] = src1_s.nb[2];
            ggml_tensor dst_s = *dst;
            dst_s.data  = (char *) dst->data + c0 * dst->nb[1];
            dst_s.ne[1] = nc;
            dst_s.nb[2] = dst_s.nb[1] * nc;
            dst_s.nb[3] = dst_s.nb[2];
            ggml_cuda_mul_mat_vec_f(ctx, src0, &src1_s, nullptr, &dst_s);
        }
        return;
    }
    // A transposed vector can still use MMVF (i.e. ne01 == 1)
    if (ne01 == 1 && ne11 > MMVF_MAX_BATCH_SIZE && ne2 == 1 && ne3 == 1
            && src0->type == GGML_TYPE_F32
            && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
            && ggml_cuda_should_use_mmvf(src1, cc, warp_size, /*ne11 =*/ 1)) {
        ggml_tensor dst_vec = *dst;
        dst_vec.ne[0] = ne11;
        dst_vec.ne[1] = 1;
        dst_vec.nb[1] = dst_vec.nb[0]*ne11;
        dst_vec.nb[2] = dst_vec.nb[1];
        dst_vec.nb[3] = dst_vec.nb[1];
        ggml_cuda_mul_mat_vec_f(ctx, src1, src0, nullptr, &dst_vec);
        return;
    }
    if (ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) {
        ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
        return;
    }
    // from a per-type number of src1 columns up to 24, few-row MMQ is faster than MMVQ and MMQ
    const bool use_mmq_few = ggml_cuda_should_use_mmq_few(src0, src1, nullptr, cc);
    if (!use_mmq_few && ggml_cuda_should_use_mmvq(src0->type, cc, ne11)) {
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (use_mmq_few) {
        ggml_cuda_mul_mat_q_few(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0)) {
        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (src0->type == GGML_TYPE_F8_E4M3 && ggml_cuda_mul_mat_fp8(ctx, src0, src1, dst)) {
        return;
    }
    ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
}

// returns true when ggml_cuda_mul_mat_id takes the fallback path that requires stream synchronization
// [TAG_MUL_MAT_ID_CUDA_GRAPHS]
static bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return true;
    }

    if (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE) {
        if (ggml_is_quantized(src0->type)) {
            if (dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc)) {
                return false;
            }
        } else if (src0->type == GGML_TYPE_F8_E4M3 &&
                ggml_cuda_should_use_mmvf(src0, cc, warp_size, dst->ne[2])) {
            return false;
        } else if (src0->type != GGML_TYPE_F8_E4M3 && GGML_CUDA_CC_IS_AMD(cc) && src0->ne[0] % 2 == 0) {
            return false;
        }
    }

    if (ggml_cuda_should_use_mmq_few(src0, src1, dst->src[2], cc)) {
        return false;
    }

    if (ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], /*n_experts=*/src0->ne[2])) {
        return false;
    }

    if (ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
        return false;
    }

    return true;
}

static void ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    // GCN-repacked expert stacks take their own path (see repack-gcn.cu)
    if (src0->buffer != nullptr && ggml_backend_buft_is_cuda_repack(src0->buffer->buft)) {
        ggml_cuda_mul_mat_id_repacked(ctx, src0, src1, ids, dst);
        return;
    }

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
    if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
        // up to 24 tokens few-row MMQ is faster than MMQ, on DGX Spark also faster than MMVQ
        const bool use_mmq_few = ggml_cuda_should_use_mmq_few(src0, src1, ids, cc);

        static_assert(MMVQ_MAX_BATCH_SIZE == MMVF_MAX_BATCH_SIZE);
        if (!use_mmq_few && ne2 <= MMVQ_MAX_BATCH_SIZE) {
            if (ggml_is_quantized(src0->type)) {
                const int mmvq_mmid_max = get_mmvq_mmid_max_batch(src0->type, cc);
                if (ne2 <= mmvq_mmid_max) {
                    ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst);
                    return;
                }
            } else if (src0->type == GGML_TYPE_F8_E4M3 &&
                    ggml_cuda_should_use_mmvf(src0, cc, warp_size, ne2)) {
                ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                return;
            } else {
                // MMVF reads src0 in pairs of values, so it needs an even number of columns
                if (src0->type != GGML_TYPE_F8_E4M3 && GGML_CUDA_CC_IS_AMD(cc) && ne00 % 2 == 0) {
                    ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                    return;
                }
            }
        }

        if (use_mmq_few) {
            ggml_cuda_mul_mat_q_few(ctx, src0, src1, ids, dst);
            return;
        }

        if (ggml_cuda_should_use_mmq(src0->type, cc, ne12, /*n_experts=*/ne02)) {
            ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst);
            return;
        }

        if (ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
            ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst);
            return;
        }
    }

    // note: this path should not be reached when recording CUDA graphs, because it requires stream synchronization
    GGML_ASSERT(ggml_cuda_mul_mat_id_needs_sync(dst, cc));
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const ggml_type type_src1_sorted = (src0->type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc))
        || ggml_is_quantized(src0->type) || src0->type == GGML_TYPE_F8_E4M3 ? GGML_TYPE_F32 : src0->type;
    const ggml_type type_dst_sorted  = GGML_TYPE_F32;
    const size_t ts_src1_sorted = ggml_type_size(type_src1_sorted);
    const size_t ts_dst_sorted  = ggml_type_size(type_dst_sorted);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;

    std::vector<int32_t> ids_to_sorted_host;
    ids_to_sorted_host.reserve(2*ne_get_rows);
    std::vector<int32_t> ids_from_sorted_host(ne_get_rows, -1);

    ggml_cuda_pool_alloc<int32_t> ids_buf_dev(ctx.pool(), 2*ne_get_rows);

    std::vector<int32_t> tokens_per_expert(ne02);

    ggml_cuda_pool_alloc<char> src1_sorted(ctx.pool(), ne12*n_expert_used*ne10*ts_src1_sorted);
    // one more row than slots, the zero row of the skipped slots (id -1)
    ggml_cuda_pool_alloc<char>  dst_sorted(ctx.pool(), (ne2*n_expert_used + 1)*ne0*ts_dst_sorted);

    std::vector<char> ids_host(ggml_nbytes(ids));
    CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int64_t i02 = 0; i02 < ne02; ++i02) { // expert matrices
        for (int64_t i12 = 0; i12 < ne12; ++i12) { // tokens
            for (int64_t iex = 0; iex < n_expert_used; ++iex) {
                const int32_t expert_to_use = *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);
                assert(expert_to_use >= -1 && expert_to_use < ne02);
                if (expert_to_use == i02) {
                    ids_from_sorted_host[i12*n_expert_used + iex] = ids_to_sorted_host.size();
                    ids_to_sorted_host.push_back(i12*ne11 + iex % ne11);
                    tokens_per_expert[i02]++;
                    // TODO: removing the break here was done to make duplicate IDs work but this caused a ~10% performance regression, better solution needed.
                    // break;
                }
            }
        }
    }
    // the skipped slots have no sorted row, they take the zero row after the sorted rows
    const int64_t ne_sorted = ids_to_sorted_host.size();
    GGML_ASSERT(ne_sorted <= ne_get_rows);
    ids_to_sorted_host.resize(ne_get_rows);
    for (int32_t & id : ids_from_sorted_host) {
        if (id < 0) {
            id = ne_sorted;
        }
    }
    if (ne_sorted < ne_get_rows) {
        CUDA_CHECK(cudaMemsetAsync(dst_sorted.ptr + ne_sorted*ne0*ts_dst_sorted, 0, ne0*ts_dst_sorted, stream));
    }

    ids_to_sorted_host.insert(ids_to_sorted_host.end(), ids_from_sorted_host.begin(), ids_from_sorted_host.end());

    CUDA_CHECK(cudaMemcpyAsync(ids_buf_dev.ptr, ids_to_sorted_host.data(), 2*ne_get_rows*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int32_t * ids_to_sorted   = ids_buf_dev.ptr + 0*ne_get_rows;
    const int32_t * ids_from_sorted = ids_buf_dev.ptr + 1*ne_get_rows;

    // only the slots that are not skipped have a sorted row
    if (ne_sorted > 0) {
        get_rows_cuda(src1->data, src1->type, ids_to_sorted, src1_sorted.ptr, type_src1_sorted,
            ne10, nb11, nb12, nb13,
            ne_sorted, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
            ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    char * src1_data_cur = (char *) src1_sorted.ptr;
    char *  dst_data_cur = (char *)  dst_sorted.ptr;
    for (int64_t i02 = 0; i02 < ne02; ++i02) {
        if (tokens_per_expert[i02] == 0) {
            continue;
        }

        ggml_tensor src0_slice = *src0;
        src0_slice.ne[2]    = 1;
        src0_slice.nb[3]    = src0_slice.nb[2];
        src0_slice.op       = GGML_OP_VIEW;
        src0_slice.view_src = dst->src[0]; // non-const pointer to src0
        src0_slice.data     = (char *) src0->data + i02*nb02;

        ggml_tensor src1_slice;
        memset(&src1_slice, 0, sizeof(src1_slice));
        src1_slice.buffer = src1->buffer;
        src1_slice.type   = type_src1_sorted;
        src1_slice.ne[0]  = ne10;
        src1_slice.ne[1]  = tokens_per_expert[i02];
        src1_slice.ne[2]  = 1;
        src1_slice.ne[3]  = 1;
        src1_slice.nb[0]  = ts_src1_sorted;
        src1_slice.nb[1]  = src1_slice.ne[0] * src1_slice.nb[0];
        src1_slice.nb[2]  = src1_slice.ne[1] * src1_slice.nb[1];
        src1_slice.nb[3]  = src1_slice.ne[2] * src1_slice.nb[2];
        src1_slice.data   = src1_data_cur;

        ggml_tensor dst_slice;
        memset(&dst_slice, 0, sizeof(dst_slice));
        memcpy(dst_slice.op_params, dst->op_params, sizeof(dst_slice.op_params));
        dst_slice.op     = GGML_OP_MUL_MAT; // ggml_prec_get_acc/ggml_prec_get_src check the op
        dst_slice.buffer = dst->buffer;
        dst_slice.type   = type_dst_sorted;
        dst_slice.ne[0]  = ne0;
        dst_slice.ne[1]  = tokens_per_expert[i02];
        dst_slice.ne[2]  = 1;
        dst_slice.ne[3]  = 1;
        dst_slice.nb[0]  = ts_dst_sorted;
        dst_slice.nb[1]  = dst_slice.ne[0] * dst_slice.nb[0];
        dst_slice.nb[2]  = dst_slice.ne[1] * dst_slice.nb[1];
        dst_slice.nb[3]  = dst_slice.ne[2] * dst_slice.nb[2];
        dst_slice.data   = dst_data_cur;

        ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice);
        CUDA_CHECK(cudaGetLastError());

        src1_data_cur += src1_slice.nb[2];
        dst_data_cur  +=  dst_slice.nb[2];
    }

    get_rows_cuda(dst_sorted.ptr, type_dst_sorted, ids_from_sorted, dst->data, dst->type,
        ne0, ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        nb1, nb2, nb3, stream);
}

static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    switch (dst->op) {
        case GGML_OP_ARGMAX:
            ggml_cuda_argmax(ctx, dst);
            break;
        case GGML_OP_COUNT_EQUAL:
            ggml_cuda_count_equal(ctx, dst);
            break;
        case GGML_OP_REPEAT:
            ggml_cuda_op_repeat(ctx, dst);
            break;
        case GGML_OP_REPEAT_BACK:
            ggml_cuda_op_repeat_back(ctx, dst);
            break;
        case GGML_OP_GET_ROWS:
            ggml_cuda_op_get_rows(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_BACK:
            ggml_cuda_op_get_rows_back(ctx, dst);
            break;
        case GGML_OP_SET_ROWS:
            ggml_cuda_op_set_rows(ctx, dst);
            break;
        case GGML_OP_SET:
            ggml_cuda_op_set(ctx, dst);
            break;
        case GGML_OP_DUP:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_CPY:
            ggml_cuda_cpy(ctx, dst->src[0], dst->src[1]);
            break;
        case GGML_OP_CONT:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
            ggml_cuda_op_add(ctx, dst);
            break;
        case GGML_OP_ADD_ID:
            ggml_cuda_op_add_id(ctx, dst);
            break;
        case GGML_OP_SUB:
            ggml_cuda_op_sub(ctx, dst);
            break;
        case GGML_OP_ACC:
            ggml_cuda_op_acc(ctx, dst);
            break;
        case GGML_OP_MUL:
            ggml_cuda_op_mul(ctx, dst);
            break;
        case GGML_OP_DIV:
            ggml_cuda_op_div(ctx, dst);
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_ABS:
                    ggml_cuda_op_abs(ctx, dst);
                    break;
                case GGML_UNARY_OP_SGN:
                    ggml_cuda_op_sgn(ctx, dst);
                    break;
                case GGML_UNARY_OP_NEG:
                    ggml_cuda_op_neg(ctx, dst);
                    break;
                case GGML_UNARY_OP_STEP:
                    ggml_cuda_op_step(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU:
                    ggml_cuda_op_gelu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SILU:
                    ggml_cuda_op_silu(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    ggml_cuda_op_gelu_erf(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    ggml_cuda_op_gelu_quick(ctx, dst);
                    break;
                case GGML_UNARY_OP_TANH:
                    ggml_cuda_op_tanh(ctx, dst);
                    break;
                case GGML_UNARY_OP_RELU:
                    ggml_cuda_op_relu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    ggml_cuda_op_sigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    ggml_cuda_op_hardsigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    ggml_cuda_op_hardswish(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXP:
                    ggml_cuda_op_exp(ctx, dst);
                    break;
                case GGML_UNARY_OP_ELU:
                    ggml_cuda_op_elu(ctx, dst);
                    break;
                case GGML_UNARY_OP_XIELU:
                    ggml_cuda_op_xielu(ctx, dst);
                    break;
                case GGML_UNARY_OP_FLOOR:
                    ggml_cuda_op_floor(ctx, dst);
                    break;
                case GGML_UNARY_OP_CEIL:
                    ggml_cuda_op_ceil(ctx, dst);
                    break;
                case GGML_UNARY_OP_ROUND:
                    ggml_cuda_op_round(ctx, dst);
                    break;
                case GGML_UNARY_OP_TRUNC:
                    ggml_cuda_op_trunc(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXPM1:
                    ggml_cuda_op_expm1(ctx, dst);
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    ggml_cuda_op_softplus(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    ggml_cuda_op_reglu(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU:
                    ggml_cuda_op_geglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU:
                    ggml_cuda_op_swiglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    ggml_cuda_op_swiglu_oai(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_ERF:
                    ggml_cuda_op_geglu_erf(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_QUICK:
                    ggml_cuda_op_geglu_quick(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    ggml_cuda_op_swiglu_clamp(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_NORM:
            ggml_cuda_op_norm(ctx, dst);
            break;
        case GGML_OP_GROUP_NORM:
            ggml_cuda_op_group_norm(ctx, dst);
            break;
        case GGML_OP_L2_NORM:
            ggml_cuda_op_l2_norm(ctx, dst);
            break;
        case GGML_OP_CONCAT:
            ggml_cuda_op_concat(ctx, dst);
            break;
        case GGML_OP_UPSCALE:
            ggml_cuda_op_upscale(ctx, dst);
            break;
        case GGML_OP_PAD:
            ggml_cuda_op_pad(ctx, dst);
            break;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_cuda_op_pad_reflect_1d(ctx, dst);
            break;
        case GGML_OP_ARANGE:
            ggml_cuda_op_arange(ctx, dst);
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_cuda_op_timestep_embedding(ctx, dst);
            break;
        case GGML_OP_LEAKY_RELU:
            ggml_cuda_op_leaky_relu(ctx, dst);
            break;
        case GGML_OP_SILU_BACK:
            ggml_cuda_op_silu_back(ctx, dst);
            break;
        case GGML_OP_RMS_NORM:
            ggml_cuda_op_rms_norm(ctx, dst);
            break;
        case GGML_OP_RMS_NORM_BACK:
            ggml_cuda_op_rms_norm_back(ctx, dst);
            break;
        case GGML_OP_MUL_MAT:
            ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
            break;
        case GGML_OP_MUL_MAT_ID:
            ggml_cuda_mul_mat_id(ctx, dst);
            break;
        case GGML_OP_OUT_PROD:
            ggml_cuda_out_prod(ctx, dst);
            break;
        case GGML_OP_SCALE:
            ggml_cuda_op_scale(ctx, dst);
            break;
        case GGML_OP_SQR:
            ggml_cuda_op_sqr(ctx, dst);
            break;
        case GGML_OP_SQRT:
            ggml_cuda_op_sqrt(ctx, dst);
            break;
        case GGML_OP_SIN:
            ggml_cuda_op_sin(ctx, dst);
            break;
        case GGML_OP_COS:
            ggml_cuda_op_cos(ctx, dst);
            break;
        case GGML_OP_CLAMP:
            ggml_cuda_op_clamp(ctx, dst);
            break;
        case GGML_OP_LOG:
            ggml_cuda_op_log(ctx, dst);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
                break;
        case GGML_OP_DIAG:
            ggml_cuda_op_diag(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX:
            ggml_cuda_op_soft_max(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_cuda_op_soft_max_back(ctx, dst);
            break;
        case GGML_OP_ROPE:
            ggml_cuda_op_rope(ctx, dst);
            break;
        case GGML_OP_ROPE_BACK:
            ggml_cuda_op_rope_back(ctx, dst);
            break;
        case GGML_OP_ROLL:
            ggml_cuda_op_roll(ctx, dst);
            break;
        case GGML_OP_IM2COL:
            ggml_cuda_op_im2col(ctx, dst);
            break;
        case GGML_OP_IM2COL_3D:
            ggml_cuda_op_im2col_3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D:
            ggml_cuda_op_conv2d(ctx, dst);
            break;
        case GGML_OP_CONV_3D:
            ggml_cuda_op_conv3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D_DW:
            ggml_cuda_op_conv2d_dw(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_cuda_conv_2d_transpose_p0(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_cuda_op_conv_transpose_1d(ctx,dst);
            break;
        case GGML_OP_COL2IM_1D:
            ggml_cuda_op_col2im_1d(ctx, dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_cuda_op_pool2d(ctx, dst);
            break;
        case GGML_OP_POOL_1D:
            ggml_cuda_op_pool1d(ctx, dst);
            break;
        case GGML_OP_SUM:
            ggml_cuda_op_sum(ctx, dst);
            break;
        case GGML_OP_CUMSUM:
            ggml_cuda_op_cumsum(ctx, dst);
            break;
        case GGML_OP_SUM_ROWS:
            ggml_cuda_op_sum_rows(ctx, dst);
            break;
        case GGML_OP_MEAN:
            ggml_cuda_op_mean(ctx, dst);
            break;
        case GGML_OP_SSM_CONV:
            ggml_cuda_op_ssm_conv(ctx, dst);
            break;
        case GGML_OP_SSM_SCAN:
            ggml_cuda_op_ssm_scan(ctx, dst);
            break;
        case GGML_OP_TOP_K:
            ggml_cuda_op_top_k(ctx, dst);
            break;
        case GGML_OP_QSA_MASK:
            ggml_cuda_op_qsa_mask(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            ggml_cuda_op_argsort(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            ggml_cuda_flash_attn_ext(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_cuda_cross_entropy_loss(ctx, dst);
            break;
        case GGML_OP_TRI:
            ggml_cuda_op_tri(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV6:
            ggml_cuda_op_rwkv_wkv6(ctx, dst);
            break;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_cuda_op_gated_linear_attn(ctx, dst);
            break;
        case GGML_OP_GATED_DELTA_NET:
            ggml_cuda_op_gated_delta_net(ctx, dst, ctx.cur_cgraph);
            break;
        case GGML_OP_DSV4_HC_COMB:
            ggml_cuda_op_dsv4_hc_comb(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_PRE:
            ggml_cuda_op_dsv4_hc_pre(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_POST:
            ggml_cuda_op_dsv4_hc_post(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV7:
            ggml_cuda_op_rwkv_wkv7(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_cuda_cross_entropy_loss_back(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_cuda_opt_step_adamw(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_SGD:
            ggml_cuda_opt_step_sgd(ctx, dst);
            break;
        case GGML_OP_SOLVE_TRI:
            ggml_cuda_op_solve_tri(ctx, dst);
            break;
        case GGML_OP_FILL:
            ggml_cuda_op_fill(ctx, dst);
            break;
        case GGML_OP_SLEEP:
            ggml_cuda_op_sleep(ctx, dst);
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            ggml_cuda_lightning_indexer(ctx, dst);
            break;
        case GGML_OP_TOP_K_MASK:
            ggml_cuda_op_top_k_mask(ctx, dst);
            break;
        case GGML_OP_CUSTOM:
            if (!ggml_cuda_op_internal(ctx, dst)) {
                return false;
            }
            break;
        default:
            return false;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: %s failed\n", __func__, ggml_op_desc(dst));
        CUDA_CHECK(err);
    }

    return true;
}

////////////////////////////////////////////////////////////////////////////////

// backend

static const char * ggml_backend_cuda_get_name(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    return cuda_ctx->name.c_str();
}

static void ggml_backend_cuda_free(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    delete cuda_ctx;
    delete backend;
}

static void ggml_backend_cuda_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static void ggml_backend_cuda_set_tensor_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

#ifdef GGML_CUDA_NO_PEER_COPY
// Device-to-device copy without peer access, kept asynchronous: D2H into a pinned buffer on the source
// stream, then H2D on the destination stream after an event. The fallback the scheduler uses otherwise
// (ggml_backend_tensor_copy) synchronizes the host and goes through pageable memory at every split.
// The next copy through the same buffer first waits for the previous H2D to finish reading it.
static bool ggml_cuda_copy_staged(ggml_backend_cuda_context * ctx_src, ggml_backend_cuda_context * ctx_dst,
                                  const void * src_ptr, void * dst_ptr, const size_t nbytes) {
    if (nbytes == 0) {
        return true;
    }
    auto & st = ctx_src->staged[ctx_dst->device];

    if (st.size < nbytes) {
        if (st.used) {
            CUDA_CHECK(cudaEventSynchronize(st.h2d_done));
            st.used = false;
        }
        if (st.host != nullptr) {
            CUDA_CHECK(cudaFreeHost(st.host));
            st.host = nullptr;
            st.size = 0;
        }
        const size_t size = GGML_PAD(std::max(nbytes, (size_t) 4 << 20), (size_t) 1 << 20);
        if (cudaHostAlloc(&st.host, size, cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            st.host = nullptr;
            return false;
        }
        st.size = size;
    }

    ggml_cuda_set_device(ctx_src->device);
    if (st.d2h_done == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&st.d2h_done, cudaEventDisableTiming));
    }
    if (st.used) {
        CUDA_CHECK(cudaStreamWaitEvent(ctx_src->stream(), st.h2d_done, 0));
    }
    CUDA_CHECK(cudaMemcpyAsync(st.host, src_ptr, nbytes, cudaMemcpyDeviceToHost, ctx_src->stream()));
    CUDA_CHECK(cudaEventRecord(st.d2h_done, ctx_src->stream()));

    ggml_cuda_set_device(ctx_dst->device);
    if (st.h2d_done == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&st.h2d_done, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaStreamWaitEvent(ctx_dst->stream(), st.d2h_done, 0));
    CUDA_CHECK(cudaMemcpyAsync(dst_ptr, st.host, nbytes, cudaMemcpyHostToDevice, ctx_dst->stream()));
    CUDA_CHECK(cudaEventRecord(st.h2d_done, ctx_dst->stream()));
    st.used = true;
    return true;
}
#endif // GGML_CUDA_NO_PEER_COPY

static bool ggml_backend_cuda_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;

    if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }

    if (!ggml_backend_buffer_is_cuda(buf_src) || !ggml_backend_buffer_is_cuda(buf_dst)) {
        return false;
    }

    // device -> device copy
    ggml_backend_cuda_context * cuda_ctx_src = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;

    ggml_backend_cuda_buffer_context * buf_ctx_src = (ggml_backend_cuda_buffer_context *) buf_src->context;
    ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;

    if (cuda_ctx_src->device != buf_ctx_src->device || cuda_ctx_dst->device != buf_ctx_dst->device) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: backend and buffer devices do not match\n", __func__);
#endif // NDEBUG
        return false;
    }

    if (backend_src != backend_dst) {
        // copy on src stream
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(cuda_ctx_src->device);
        const int dst_physical = ggml_cuda_get_physical_device(cuda_ctx_dst->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            // the H2D is queued on the dst stream, so dst work is already ordered after it
            static const bool no_staged = getenv("GGML_CUDA_NO_STAGED_COPY") != nullptr;
            if (no_staged) {
                return false;
            }
            return ggml_cuda_copy_staged(cuda_ctx_src, cuda_ctx_dst, src->data, dst->data, ggml_nbytes(dst));
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(dst), cuda_ctx_src->stream()));
#endif // GGML_CUDA_NO_PEER_COPY
        }

        // record event on src stream after the copy
        if (!cuda_ctx_src->copy_event) {
            ggml_cuda_set_device(cuda_ctx_src->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_src->copy_event, cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventRecord(cuda_ctx_src->copy_event, cuda_ctx_src->stream()));

        // wait on dst stream for the copy to complete
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_dst->stream(), cuda_ctx_src->copy_event, 0));
    } else {
        // src and dst are on the same backend
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
    }
    return true;
}

static void ggml_backend_cuda_synchronize(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));

    GGML_UNUSED(backend);
}

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

// uses of t in the graph (0 if t is not in it)
static int32_t ggml_cuda_tensor_use_count(const ggml_cgraph * cgraph, const ggml_tensor * t) {
    const size_t pos = ggml_hash_find(&cgraph->visited_hash_set, t);
    if (!ggml_bitset_get(cgraph->visited_hash_set.used, pos)) {
        return 0;
    }
    return cgraph->use_counts[pos];
}

// a view of its source: computes nothing and writes nothing
static bool ggml_cuda_is_view_op(const ggml_op op) {
    return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

// whether the bytes [data, data + nbytes) of two tensors overlap
static bool ggml_cuda_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data; const char * a1 = a0 + ggml_nbytes(a);
    const char * b0 = (const char *) b->data; const char * b1 = b0 + ggml_nbytes(b);
    return a0 < b1 && b0 < a1;
}

bool ggml_cuda_is_view_or_noop_public(const ggml_tensor * t) {
    return ggml_cuda_is_view_or_noop(t);
}

bool ggml_cuda_fusion_off_at(const ggml_tensor * node) {
    static const bool disable_fusion = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && std::atoi(getenv("GGML_CUDA_DISABLE_FUSION"));
    if (disable_fusion) {
        return true;
    }
    // bisect: GGML_CUDA_FUSE_SKIP_OPS=",RMS_NORM,SILU," skips every fusion starting at those ops (ggml_op_desc names)
    static const char * skip_ops = getenv("GGML_CUDA_FUSE_SKIP_OPS");
    return skip_ops != nullptr && strstr(skip_ops, (std::string(",") + ggml_op_desc(node) + ",").c_str()) != nullptr;
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_debug_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_GRAPH_DEBUG");
    return enabled;
}

static bool ggml_cuda_graph_check_compability(ggml_cgraph * cgraph) {

    bool use_cuda_graph = true;
    // Loop over nodes in GGML graph to obtain info needed for CUDA graph

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }

        // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
        if (node->op == GGML_OP_MUL_MAT_ID) {
            const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
            if (ggml_cuda_mul_mat_id_needs_sync(node, cc)) {
                // the mul_mat_id fallback path synchronizes the stream, so we cannot use CUDA graphs
                // ref: https://github.com/ggml-org/llama.cpp/pull/18958
                use_cuda_graph = false;
                if (ggml_cuda_graph_debug_enabled()) {
                    GGML_LOG_DEBUG("%s: disabling CUDA graphs due to unsupported node type\n", __func__);
                }
            }
        }

        if (!use_cuda_graph) {
            break;
        }
    }

    return use_cuda_graph;
}

static const void * ggml_cuda_graph_get_key(ggml_cgraph * cgraph) {
    return cgraph->n_nodes > 0 ? cgraph->nodes[0] : nullptr;
}

static bool ggml_cuda_graph_update_required(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    bool res = false;

    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (cgraph->uid != 0 &&
        cgraph->uid == graph->uid) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("CUDA Graph id %zu reused\n", cgraph->uid);
        }
        GGML_ASSERT((int)graph->node_props.size() == cgraph->n_nodes);
        return false;
    }

    graph->uid = cgraph->uid;

    // Check if the graph size has changed
    if ((int)graph->node_props.size() != cgraph->n_nodes) {
        res = true;
        graph->node_props.resize(cgraph->n_nodes);
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_cuda_graph::node_properties prop = {};
        memcpy(&prop.node, cgraph->nodes[i], sizeof(ggml_tensor));

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (cgraph->nodes[i]->src[j]) {
                prop.node_src_data_ptrs[j] = cgraph->nodes[i]->src[j]->data;
                memcpy(prop.node_src_ne[j], cgraph->nodes[i]->src[j]->ne, sizeof(prop.node_src_ne[j]));
                memcpy(prop.node_src_nb[j], cgraph->nodes[i]->src[j]->nb, sizeof(prop.node_src_nb[j]));
            }
        }

        if (res || memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) {
            graph->node_props[i] = prop;
            res = true;
        }
    }

    return res;
}

#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
static std::vector<ggml_cuda_graph_cluster> ggml_cuda_graph_get_clusters(cudaGraph_t cuda_graph, int device) {
    std::vector<ggml_cuda_graph_cluster> clusters;
    static const bool runtime_affected = [] {
        int version = 0;
        CUDA_CHECK(cudaRuntimeGetVersion(&version));
        // TODO: upper bound once fixed in the CUDA runtime
        return version >= 11080;
    }();
    if (!runtime_affected || ggml_cuda_info().devices[device].cc < GGML_CUDA_CC_HOPPER) {
        return clusters;
    }
    size_t n_nodes = 0;
    CUDA_CHECK(cudaGraphGetNodes(cuda_graph, nullptr, &n_nodes));
    std::vector<cudaGraphNode_t> nodes(n_nodes);
    CUDA_CHECK(cudaGraphGetNodes(cuda_graph, nodes.data(), &n_nodes));
    for (size_t i = 0; i < n_nodes; ++i) {
        cudaGraphNodeType type;
        CUDA_CHECK(cudaGraphNodeGetType(nodes[i], &type));
        if (type != cudaGraphNodeTypeKernel) {
            continue;
        }
        cudaLaunchAttributeValue val = {};
        CUDA_CHECK(cudaGraphKernelNodeGetAttribute(nodes[i], cudaLaunchAttributeClusterDimension, &val));
        if (val.clusterDim.x * val.clusterDim.y * val.clusterDim.z > 1) {
            clusters.push_back({ i, val.clusterDim.x, val.clusterDim.y, val.clusterDim.z });
        }
    }
    return clusters;
}
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK

static void ggml_cuda_graph_update_executable(ggml_cuda_graph_instance & instance, cudaGraph_t cuda_graph, int device) {
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
    std::vector<ggml_cuda_graph_cluster> clusters = ggml_cuda_graph_get_clusters(cuda_graph, device);
    if (instance.clusters != clusters) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("%s: cluster dims changed, re-instantiating CUDA graph\n", __func__);
        }
        CUDA_CHECK(cudaGraphExecDestroy(instance));
        CUDA_CHECK(cudaGraphInstantiate(&instance.handle, cuda_graph, nullptr, nullptr, 0));
        instance.clusters = std::move(clusters);
        return;
    }
#else
    GGML_UNUSED(device);
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK

#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo result_info;
    cudaError_t stat = cudaGraphExecUpdate(instance, cuda_graph, &result_info);
#else
    cudaGraphNode_t errorNode;
    cudaGraphExecUpdateResult result_info;
    cudaError_t stat = cudaGraphExecUpdate(instance, cuda_graph, &errorNode, &result_info);
#endif // CUDART_VERSION >= 12000

    if (stat == cudaErrorGraphExecUpdateFailure) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("%s: CUDA graph update failed\n", __func__);
        }

        // The pre-existing graph exec cannot be updated due to violated constraints
        // so instead clear error and re-instantiate
        (void)cudaGetLastError();
        CUDA_CHECK(cudaGraphExecDestroy(instance));
        instance.handle = nullptr;
        CUDA_CHECK(cudaGraphInstantiate(&instance.handle, cuda_graph, nullptr, nullptr, 0));
    } else {
        GGML_ASSERT(stat == cudaSuccess);
    }
}

// number of ggml nodes per CUDA graph chunk, 0 captures the whole ggml graph as one CUDA graph
static int ggml_cuda_graph_chunk_size() {
    static const int chunk_size = [] {
        const char * env = getenv("GGML_CUDA_GRAPH_CHUNK_SIZE");
        return env != nullptr ? atoi(env) : 512;
    }();
    return chunk_size;
}

// end the capture of chunk `idx`, update or create its executable and launch it
static void ggml_cuda_graph_launch_chunk(ggml_backend_cuda_context * cuda_ctx, ggml_cuda_graph * graph, size_t idx) {
    cudaGraph_t cuda_graph = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &cuda_graph));

    if (idx < graph->instances.size()) {
        ggml_cuda_graph_update_executable(graph->instances[idx], cuda_graph, cuda_ctx->device);
    } else {
        GGML_ASSERT(idx == graph->instances.size());
        graph->instances.emplace_back();
        CUDA_CHECK(cudaGraphInstantiate(&graph->instances[idx].handle, cuda_graph, nullptr, nullptr, 0));
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
        graph->instances[idx].clusters = ggml_cuda_graph_get_clusters(cuda_graph, cuda_ctx->device);
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK
    }
    CUDA_CHECK(cudaGraphDestroy(cuda_graph));

    CUDA_CHECK(cudaGraphLaunch(graph->instances[idx], cuda_ctx->stream()));
}
#endif // USE_CUDA_GRAPH

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows,
                                                const bool          allow_mrope = false) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16 && set_rows->type != GGML_TYPE_BF16) {
        return false;
    }

    // BF16 rope fuses into an F16 or BF16 cache, other ropes not into a BF16 cache
    if (rope->type == GGML_TYPE_BF16 ? set_rows->type == GGML_TYPE_F32 : set_rows->type == GGML_TYPE_BF16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox/multi shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
    GGML_UNUSED(allow_mrope);
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }

    if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
        mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32) {
        return false;
    }

    if (rope->src[0] != mul) {
        return false;
    }

    // the fused kernel does not write rms_norm or mul, so they cannot be the weight or the freq factors
    if (mul->src[0] == mul->src[1]) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_SRC; ++i) {
        if (rope->src[i] == rms_norm || rope->src[i] == mul) {
            return false;
        }
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    // the fused kernel handles the norm/neox and M-RoPE / interleaved M-RoPE modes (not vision)
    const int mode = ((const int32_t *) rope->op_params)[2];
    static const bool no_mrope = getenv("GGML_CUDA_NO_NORM_MROPE_FUSION") != nullptr;
    const bool mrope_ok = !no_mrope && (mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE);
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX && !mrope_ok) {
        return false;
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    // multi-section rows mirror the vectorized norm with one float4 per thread only
    if ((mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE) && rms_norm->ne[0] % 4 == 0 && rms_norm->ne[0]/4 > 1024) {
        return false;
    }

    // ggml_rope_set_offset is not yet supported in the fused kernel
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0) {
        return false;
    }

    return true;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;

    // rs_replay: the next 4 real nodes may store the k, v, g, beta inputs into the pending rows
    if (gdn->src[6] != nullptr && gdn->src[3]->ne[0] == 1) {
        int    j = node_idx + skip + 1;
        int    skip_in = skip;
        float * in_dst[4];
        int64_t in_nb2[4];
        int64_t in_nb3[4];
        int i = 0;
        for (; i < 4 && j < cgraph->n_nodes; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (ggml_cuda_is_view_or_noop(n)) {
                continue;
            }
            const ggml_tensor * in = gdn->src[1 + i];
            const ggml_tensor * d  = n->src[1];
            // the cpy reads the whole input, directly or through a view of the same data
            const ggml_tensor * s0 = n->src[0];
            const bool whole_in = s0 == in || (s0 != nullptr && s0->data == in->data && ggml_are_same_shape(s0, in) &&
                                               ggml_are_same_stride(s0, in));
            if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT) || !whole_in ||
                d->type != GGML_TYPE_F32 || d->data == nullptr || !ggml_are_same_shape(d, in) ||
                d->nb[0] != sizeof(float) || d->nb[1] != d->ne[0]*sizeof(float) || d->nb[2] != d->ne[0]*d->ne[1]*sizeof(float)) {
                break;
            }
            in_dst[i] = (float *) d->data;
            in_nb2[i] = d->nb[2] / sizeof(float);
            in_nb3[i] = d->nb[3] / sizeof(float);
            skip_in   = j - node_idx;
            ++i;
        }
        if (i == 4) {
            for (int c = 0; c < 4; ++c) {
                fused_state_cpy.in_dst[c] = in_dst[c];
                fused_state_cpy.in_nb2[c] = in_nb2[c];
                fused_state_cpy.in_nb3[c] = in_nb3[c];
            }
            skip = skip_in;
        }
    }

    return skip;
}

// match ssm_scan + the strided cpy that scatters its state snapshots into the cache, so the kernel writes them and skips the cpy
static int ggml_cuda_try_ssm_scan_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_ssm_scan_fused_cache & fused_state_cpy) {
    const ggml_tensor * ssm = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the scan output must not be a graph output
    if (ssm->op != GGML_OP_SSM_SCAN || ssm->type != GGML_TYPE_F32 || (ssm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const int64_t K = ggml_get_op_params_i32(ssm, 0); // snapshot slot count

    const ggml_tensor * s = ssm->src[0];
    const ggml_tensor * x = ssm->src[1];
    const ggml_tensor * A = ssm->src[3];

    const int64_t d_state = s->ne[0];
    const int64_t D       = d_state * s->ne[1] * x->ne[1]; // d_state * head_dim * n_head
    const int64_t n_tok   = x->ne[2];
    const int64_t n_seqs  = x->ne[3];

    // only the mamba-2 kernels (group scan and SSD) write to the cache; mamba-1 still uses the cpy
    if (A->nb[1] != sizeof(float) || (d_state != 96 && d_state != 128 && d_state != 256)) {
        return 0;
    }

    // the scan reads its input rows from the cache (picked by ids), so with more than one seq a seq can read a row that another seq writes in the same launch
    if (n_seqs != 1) {
        return 0;
    }

    const int64_t n_written = std::min<int64_t>(n_tok, K);
    const size_t  tail_off  = ggml_row_size(GGML_TYPE_F32, ggml_nelements(x));

    // snapshot cpy is the first real node after the scan (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the scan snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this scan's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != ssm || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D, the per-seq stride the kernel takes from src0->nb[3]
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback slot 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

// expert group selection from build_moe_ffn (n_expert_groups > 1)
// src0/src1 index into this table, -1 is the (biased) probs, -2 is not checked
static const struct {
    ggml_op op;
    int     src0;
    int     src1;
} topk_moe_group_pattern[] = {
    { GGML_OP_RESHAPE,  -1, -2 }, //  0: [n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_RESHAPE,   0, -2 }, //  1: [1, n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_ARGSORT,   0, -2 }, //  2
    { GGML_OP_VIEW,      2, -2 }, //  3: top-2 per group
    { GGML_OP_GET_ROWS,  1,  3 }, //  4
    { GGML_OP_RESHAPE,   4, -2 }, //  5
    { GGML_OP_SUM_ROWS,  5, -2 }, //  6: group scores
    { GGML_OP_RESHAPE,   6, -2 }, //  7
    { GGML_OP_ARGSORT,   7, -2 }, //  8
    { GGML_OP_VIEW,      8, -2 }, //  9: top n_group_used groups
    { GGML_OP_GET_ROWS,  0,  9 }, // 10
    { GGML_OP_FILL,      0, -2 }, // 11
    { GGML_OP_SET_ROWS, 10,  9 }, // 12: unused groups -> -inf
    { GGML_OP_RESHAPE,  12, -2 }, // 13: [n_expert, n_tokens]
};

static bool ggml_cuda_topk_moe_group_fusion(const struct ggml_cgraph * cgraph, int node_idx, const ggml_tensor * selection, ggml_cuda_topk_moe_args & args) {
    const int n_ops = (int) std::size(topk_moe_group_pattern);
    if (node_idx + n_ops > cgraph->n_nodes) {
        return false;
    }

    ggml_tensor ** nodes = cgraph->nodes + node_idx;
    auto src_ok = [&](const ggml_tensor * src, int idx) {
        return idx == -2 || src == (idx == -1 ? selection : nodes[idx]);
    };

    for (int i = 0; i < n_ops; i++) {
        const auto & p = topk_moe_group_pattern[i];
        if (nodes[i]->op != p.op || !src_ok(nodes[i]->src[0], p.src0) || !src_ok(nodes[i]->src[1], p.src1)) {
            return false;
        }
    }

    const int n_groups     = nodes[0]->ne[1];
    const int n_group_used = nodes[9]->ne[0];

    if (nodes[3]->ne[0] != 2 || nodes[12]->src[2] != nodes[11] || ggml_get_op_params_f32(nodes[11], 0) != -INFINITY ||
            n_groups > WARP_SIZE) {
        return false;
    }

    args.n_groups     = n_groups;
    args.n_group_used = n_group_used;
    return true;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;
    args.norm_eps        = false;
    args.n_groups        = 0;
    args.n_group_used    = 0;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        const ggml_tensor * selection = nodes[node_idx - 2];
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == selection) {
            args.prob_bias = true;
            selection = nodes[node_idx];
            node_idx++;
        }

        if (ggml_cuda_topk_moe_group_fusion(cgraph, node_idx, selection, args)) {
            node_idx += (int) std::size(topk_moe_group_pattern);
            selection = nodes[node_idx - 1];
        }

        // RESHAPE/ADD/group mask -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT || nodes[node_idx]->src[0] != selection) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }

        // kept groups must hold all used experts
        if (args.n_groups > 0 && nodes[node_idx]->ne[0] > args.n_group_used * (probs_reshaped->ne[1] / args.n_groups)) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP->DIV->RESHAPE, or SCALE(1, eps) in place of the CLAMP
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            const ggml_tensor * t = nodes[node_idx];
            const bool eps_op = op == GGML_OP_CLAMP && t->op == GGML_OP_SCALE && ggml_get_op_params_f32(t, 0) == 1.0f;
            if ((t->op == op || eps_op) && t->src[0] == nodes[node_idx - 1]) {
                args.norm_eps = eps_op;
                node_idx++;
            } else {
                args.norm = false;
                args.norm_eps = false;
                return true;
            }
        }

        // DIV <- CLAMP, RESHAPE
        if (nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            args.norm_eps = false;
            return true;
        }
        node_idx++;

        if (nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            args.norm_eps = false;
            return true;
        }

        node_idx++;
    }

    if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
// may_alias is an input that the fused kernel reads completely before writing
static bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                                 const int           node_idx,
                                                 const int           node_count,
                                                 const int *         out_nodes,
                                                 const int           out_count,
                                                 const ggml_tensor * may_alias = nullptr) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                if (!src || src->op == GGML_OP_NONE || src == may_alias) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || first->type != GGML_TYPE_F32 || !ggml_is_contiguous(first)) {
        return false;
    }

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == GGML_TYPE_F32 && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != GGML_TYPE_F32 || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != GGML_TYPE_F32) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}


static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            // mmvq quantizes src1 into a pool buffer before the matmul writes, so the output may overlap src1
            const bool src1_quantized = !ggml_cuda_should_fuse_mul_mat_vec_f(ffn_up, ffn_gate) && ggml_cuda_should_fuse_mul_mat_vec_q(ffn_up);
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, src1_quantized ? ffn_up->src[1] : nullptr);
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows, /*allow_mrope =*/ true)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            // a block reads its row before it writes it, so the output may be the norm input itself but must not overlap it otherwise
            const ggml_tensor * x = rms_norm->src[0];
            const bool x_in_place = x->data == rope->data && ggml_are_same_stride(x, rope);
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1, x_in_place ? x : nullptr);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    // w_scale_out*sigmoid(weights*w_scale_in + w_base) + w_bias_out as the hc_pre weights (dsv4)
    std::initializer_list<enum ggml_op> hc_pre_weights_ops = { GGML_OP_MUL, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_PRE };

    if (is_equal(hc_pre_weights_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * mul       = cgraph->nodes[node_idx];
        const ggml_tensor * add       = cgraph->nodes[node_idx + 1];
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx + 2];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 3];
        const ggml_tensor * pre       = cgraph->nodes[node_idx + 4];
        const bool          gated     = ggml_get_op_params_i32(pre, 1) != 0;

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 1, 3}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            !gated && pre->type == GGML_TYPE_F32 &&
            mul->src[0]->type == GGML_TYPE_F32 && mul->src[1]->type == GGML_TYPE_F32 &&
            add->src[1]->type == GGML_TYPE_F32 && scale_out->type == GGML_TYPE_F32 &&
            ggml_is_scalar(mul->src[1]) && ggml_is_vector(add->src[1]) && ggml_is_contiguous(add->src[1]) &&
            add->src[1]->ne[0] == mul->src[0]->ne[0] && ggml_are_same_shape(mul->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    // scale_out*sigmoid(scale_in*post) as the hc_post weights (qwen4exp hc_combine)
    std::initializer_list<enum ggml_op> hc_post_gate_ops = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 })) {
        const ggml_tensor * scale_in  = cgraph->nodes[node_idx];
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 2];

        // the chain must feed hc_post->src[2]; a bias on either scale is not handled
        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_in, 1) == 0.0f && ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            scale_in->src[0]->type == GGML_TYPE_F32 && scale_out->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(scale_in->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    // scale_out*sigmoid(post) as the hc_post weights (qwen4exp hc_combine when inject was already scaled in hc_mix)
    std::initializer_list<enum ggml_op> hc_post_gate_ops_3 = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops_3, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 1];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 2, 1}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            sigmoid->src[0]->type == GGML_TYPE_F32 && scale_out->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(sigmoid->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor * norm   = cgraph->nodes[node_idx];
        const ggml_tensor * mul    = cgraph->nodes[node_idx + 1];
        const ggml_tensor * weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
        if (norm->src[0]->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            weight->type != GGML_TYPE_F32 || !ggml_is_vector(weight) || weight->ne[0] != norm->ne[0] ||
            !ggml_is_contiguous(weight)) {
            return false;
        }
        if (ops.size() == 3) {
            const ggml_tensor * add  = cgraph->nodes[node_idx + 2];
            const ggml_tensor * bias = add->src[0] == mul ? add->src[1] : add->src[0];
            if (ops.begin()[2] != GGML_OP_ADD || add->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 ||
                !ggml_is_vector(bias) || bias->ne[0] != norm->ne[0] || !ggml_is_contiguous(bias)) {
                return false;
            }
        }
        return true;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        // the mul operand is a norm weight, which model files store as F32;
        // the add operand is an F32 bias or a residual with the type of x
        const ggml_type type = rms_norm->type;
        if ((type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) || rms_norm->src[0]->type != type) {
            return false;
        }

        const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
        if (mul_src->type != GGML_TYPE_F32 || mul->type != type) {
            return false;
        }

        if (add) {
            const ggml_tensor * add_src = add->src[0] == mul ? add->src[1] : add->src[0];
            if ((add_src->type != GGML_TYPE_F32 && add_src->type != type) || add->type != type) {
                return false;
            }
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx+1];

        if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32) {
            return false;
        }

        float bias;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));

        return bias == 0.0f && scale->type == GGML_TYPE_F32;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16 && unary->type != GGML_TYPE_BF16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        // the fused softcap kernel is F32 only
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }

        // TODO: make the fused softcap kernel stride aware, it reads src and writes dst as dense
        if (!ggml_is_contiguous(scale->src[0]) || !ggml_is_contiguous(scale2)) {
            return false;
        }

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

// try and fuse nodes and return the number of nodes to skip


// Element-wise fusions: an input may be the fused output itself (in-place, same
// layout: every element is read before the same thread writes it); any other
// overlap between the output and an input disables the fusion.
static bool ggml_cuda_fusion_inputs_ok(const ggml_tensor * dst, std::initializer_list<const ggml_tensor *> same_index,
        std::initializer_list<const ggml_tensor *> strict) {
    auto range = [](const ggml_tensor * t, int64_t & a, int64_t & b) {
        a = (int64_t) t->data;
        b = a + (int64_t) ggml_nbytes(t);
    };
    int64_t d0, d1;
    range(dst, d0, d1);
    auto overlaps = [&](const ggml_tensor * t) {
        int64_t a, b;
        range(t, a, b);
        return a < d1 && d0 < b;
    };
    for (const ggml_tensor * t : same_index) {
        if (overlaps(t) && !(t->data == dst->data && ggml_are_same_shape(t, dst) && ggml_are_same_stride(t, dst))) {
            return false;
        }
    }
    for (const ggml_tensor * t : strict) {
        if (overlaps(t)) {
            return false;
        }
    }
    return true;
}

// QSA indexer key pooling (qwen4exp build_qsa_top_k):
//   GET_ROWS -> RESHAPE -> r row views summed left to right -> SCALE -> RESHAPE -> RMS_NORM -> MUL -> RESHAPE -> ROPE
// every node in the window must belong to the chain, since the fused launch skips them all
struct ggml_cuda_qsa_pool_match {
    int r         = 0;
    int n_nodes   = 0;
    ggml_tensor * scale    = nullptr;
    ggml_tensor * rms_norm = nullptr;
    ggml_tensor * mul      = nullptr;
    ggml_tensor * rope     = nullptr;
};

static bool ggml_cuda_match_qsa_pool(const ggml_cgraph * cgraph, int i, ggml_cuda_qsa_pool_match & m) {
    const ggml_tensor * gr = cgraph->nodes[i];
    if (gr->op != GGML_OP_GET_ROWS || gr->type != GGML_TYPE_F32 || gr->ne[0] != 128 || i + 1 >= cgraph->n_nodes) {
        return false;
    }
    if (!ggml_node_has_n_uses(cgraph, i, 1)) {
        return false;
    }
    const ggml_tensor * mem = cgraph->nodes[i + 1];
    if (mem->op != GGML_OP_RESHAPE || mem->src[0] != gr || mem->ne[0] != 128) {
        return false;
    }
    const int r = (int) mem->ne[1];
    // the pool kernel loads one member per lane of a 32-lane half
    if (r < 2 || r > 32 || !ggml_node_has_n_uses(cgraph, i + 1, r)) {
        return false;
    }

    // left-leaning sum: view0, view1, add, view2, add, ...
    int j = i + 2;
    const ggml_tensor * acc = nullptr;
    for (int k = 0; k < r; ++k) {
        if (j >= cgraph->n_nodes) {
            return false;
        }
        const ggml_tensor * v = cgraph->nodes[j];
        if (v->op != GGML_OP_VIEW || v->src[0] != mem || v->view_offs != (size_t) k*mem->nb[1] ||
                v->ne[0] != 128 || v->ne[1] != mem->ne[2] || v->ne[2] != mem->ne[3] || v->ne[3] != 1 ||
                v->nb[0] != mem->nb[0] || v->nb[1] != mem->nb[2] || v->nb[2] != mem->nb[3] ||
                !ggml_node_has_n_uses(cgraph, j, 1)) {
            return false;
        }
        j++;
        if (k == 0) {
            acc = v;
            continue;
        }
        if (j >= cgraph->n_nodes) {
            return false;
        }
        const ggml_tensor * add = cgraph->nodes[j];
        if (add->op != GGML_OP_ADD || add->src[0] != acc || add->src[1] != v || add->type != GGML_TYPE_F32 ||
                !(add->flags & GGML_TENSOR_FLAG_COMPUTE) ||
                !ggml_is_contiguous(add) || !ggml_are_same_shape(add, v) || !ggml_node_has_n_uses(cgraph, j, 1)) {
            return false;
        }
        acc = add;
        j++;
    }

    const ggml_op tail[] = { GGML_OP_SCALE, GGML_OP_RESHAPE, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_ROPE };
    ggml_tensor * t[6];
    for (int k = 0; k < 6; ++k, ++j) {
        if (j >= cgraph->n_nodes) {
            return false;
        }
        t[k] = cgraph->nodes[j];
        const ggml_tensor * prev = k == 0 ? acc : t[k - 1];
        if (t[k]->op != tail[k] || (t[k]->src[0] != prev && t[k]->src[1] != prev) || !(t[k]->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            return false;
        }
        if (k < 5 && !ggml_node_has_n_uses(cgraph, j, 1)) {
            return false;
        }
    }
    if (t[3]->src[0] != t[2]) {
        return false;
    }

    m.r        = r;
    m.n_nodes  = j - i;
    m.scale    = t[0];
    m.rms_norm = t[2];
    m.mul      = t[3];
    m.rope     = t[5];
    return ggml_cuda_qsa_pool_ok(gr, m.scale, m.rms_norm, m.mul, m.rope);
}

// QSA indexer scores for one query (qwen4exp build_qsa_top_k, per-block bias):
//   MUL_MAT(keys, q) -> RESHAPE -> RELU -> head views summed -> ADD bias -> PERMUTE -> CONT -> GET_ROWS(cell_blk)
//   -> PERMUTE -> CONT -> [CPY mask ->] RESHAPE mask -> ADD
struct ggml_cuda_qsa_score_match {
    int n_nodes = 0;
    int n_head  = 0;
    const ggml_tensor * keys     = nullptr;
    const ggml_tensor * q        = nullptr;
    const ggml_tensor * bias     = nullptr;
    const ggml_tensor * cell_blk = nullptr;
    const ggml_tensor * mask     = nullptr;
    ggml_tensor *       cpy      = nullptr;
    int                 cpy_idx  = -1;
    ggml_tensor *       dst      = nullptr;
};

static bool ggml_cuda_match_qsa_score(const ggml_cgraph * cgraph, int i, ggml_cuda_qsa_score_match & m) {
    const ggml_tensor * mm = cgraph->nodes[i];
    const ggml_tensor * keys = mm->src[0];
    const ggml_tensor * q    = mm->src[1];
    if (mm->op != GGML_OP_MUL_MAT || mm->type != GGML_TYPE_F32 || keys->type != GGML_TYPE_F32 || q->type != GGML_TYPE_F32 ||
            keys->ne[0] != 128 || q->ne[0] != 128 || keys->nb[0] != sizeof(float) || q->nb[0] != sizeof(float) ||
            keys->nb[1] % 8 != 0 || q->nb[1] % 8 != 0 ||
            !ggml_cuda_is_aligned(keys, 8) || !ggml_cuda_is_aligned(q, 8) ||
            keys->ne[2] != 1 || keys->ne[3] != 1 || q->ne[2] != 1 || q->ne[3] != 1 || !ggml_is_contiguous(mm)) {
        return false;
    }
    const int n_head = (int) q->ne[1];
    if (n_head != 1 && n_head != 2 && n_head != 4 && n_head != 8) {
        return false;
    }

    int j = i;
    auto next = [&](ggml_op op, const ggml_tensor * src0, int uses) -> const ggml_tensor * {
        if (++j >= cgraph->n_nodes) {
            return nullptr;
        }
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op != op || (src0 != nullptr && t->src[0] != src0) || !(t->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            return nullptr;
        }
        if (uses >= 0 && !ggml_node_has_n_uses(cgraph, j, uses)) {
            return nullptr;
        }
        return t;
    };

    if (!ggml_node_has_n_uses(cgraph, i, 1)) {
        return false;
    }
    const ggml_tensor * rs = next(GGML_OP_RESHAPE, mm, 1);
    if (!rs || rs->ne[0] != keys->ne[1] || rs->ne[1] != n_head || rs->ne[2] != 1 || rs->ne[3] != 1) {
        return false;
    }
    const ggml_tensor * relu = next(GGML_OP_UNARY, rs, n_head);
    if (!relu || ggml_get_unary_op(relu) != GGML_UNARY_OP_RELU) {
        return false;
    }
    const ggml_tensor * acc = nullptr;
    for (int h = 0; h < n_head; ++h) {
        const ggml_tensor * v = next(GGML_OP_VIEW, relu, 1);
        if (!v || v->view_offs != (size_t) h*relu->nb[1] || v->ne[0] != relu->ne[0] || ggml_nelements(v) != v->ne[0]) {
            return false;
        }
        if (h == 0) {
            acc = next(GGML_OP_CONT, v, 1);
        } else {
            const ggml_tensor * add = next(GGML_OP_ADD, acc, 1);
            acc = add && add->src[1] == v ? add : nullptr;
        }
        if (!acc) {
            return false;
        }
    }
    const ggml_tensor * badd = next(GGML_OP_ADD, acc, 1);
    if (!badd || badd->src[1]->type != GGML_TYPE_F32 || !ggml_is_contiguous(badd->src[1]) || !ggml_are_same_shape(badd, badd->src[1])) {
        return false;
    }

    // the block scores alone (the caller selects from them, GGML_OP_QSA_MASK): stop at the bias add
    if (j + 1 >= cgraph->n_nodes || cgraph->nodes[j + 1]->op != GGML_OP_PERMUTE) {
        if (!ggml_is_contiguous(badd) || badd->type != GGML_TYPE_F32 || ggml_nelements(badd) != keys->ne[1]) {
            return false;
        }
        m.n_nodes  = j - i + 1;
        m.n_head   = n_head;
        m.keys     = keys;
        m.q        = q;
        m.bias     = badd->src[1];
        m.dst      = const_cast<ggml_tensor *>(badd);
        return true;
    }
    const ggml_tensor * p1 = next(GGML_OP_PERMUTE, badd, 1);
    const ggml_tensor * c1 = p1 ? next(GGML_OP_CONT, p1, 1) : nullptr;
    const ggml_tensor * gr = c1 ? next(GGML_OP_GET_ROWS, c1, 1) : nullptr;
    const ggml_tensor * p2 = gr ? next(GGML_OP_PERMUTE, gr, 1) : nullptr;
    const ggml_tensor * c2 = p2 ? next(GGML_OP_CONT, p2, 1) : nullptr;
    if (!c2 || c1->ne[0] != 1 || gr->src[1]->type != GGML_TYPE_I32 || !ggml_is_contiguous(gr->src[1]) ||
            gr->src[1]->ne[0] != c2->ne[0] || c2->ne[1] != 1 || c2->ne[2] != 1 || c2->ne[3] != 1) {
        return false;
    }

    const ggml_tensor * mask = nullptr;
    const ggml_tensor * mrs  = nullptr;
    if (j + 1 < cgraph->n_nodes && cgraph->nodes[j + 1]->op == GGML_OP_CPY) {
        // the cast may have other users, so it still runs; the fused kernel reads the mask directly
        const ggml_tensor * cpy = next(GGML_OP_CPY, nullptr, -1);
        if (!cpy || cpy->type != GGML_TYPE_F32 || cpy->src[1] != cpy || cpy->view_src != nullptr) {
            return false;
        }
        mask      = cpy->src[0];
        m.cpy     = const_cast<ggml_tensor *>(cpy);
        m.cpy_idx = j;
        mrs       = next(GGML_OP_RESHAPE, cpy, 1);
    } else {
        mrs  = next(GGML_OP_RESHAPE, nullptr, 1);
        mask = mrs ? mrs->src[0] : nullptr;
    }
    if (!mrs || !mask || (mask->type != GGML_TYPE_F16 && mask->type != GGML_TYPE_F32) || mask->nb[0] != ggml_type_size(mask->type) ||
            mask->ne[0] != c2->ne[0]) {
        return false;
    }
    ggml_tensor * out = cgraph->nodes[j + 1 < cgraph->n_nodes ? j + 1 : j];
    if (!next(GGML_OP_ADD, c2, -1) || out->src[1] != mrs || out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out) ||
            ggml_nelements(out) != c2->ne[0]) {
        return false;
    }

    m.n_nodes  = j - i + 1;
    m.n_head   = n_head;
    m.keys     = keys;
    m.q        = q;
    m.bias     = badd->src[1];
    m.cell_blk = gr->src[1];
    m.mask     = mask;
    m.dst      = out;
    return true;
}

// SCALE -> SIGMOID -> SCALE -> DSV4_HC_POST -> RMS_NORM -> MUL at node i (qwen4exp hc combine weights, combine and the
// next hc mix norm) in one launch; sma_*: the block output is the shared-expert combine SIGMOID -> MUL -> ADD, folded
// in (the caller checks that DSV4_HC_POST reads it). Returns the number of nodes after i it covered, 0 = not fused.
// dry: only report whether it would run (nothing launched)
static int ggml_cuda_try_hc_post_norm(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i,
        const ggml_tensor * sma_g, const ggml_tensor * sma_a, const ggml_tensor * sma_b, bool dry = false) {
    static const bool no_hc_norm = getenv("GGML_CUDA_NO_HC_POST_NORM_FUSION") != nullptr;
    if (no_hc_norm || i + 5 >= cgraph->n_nodes || !ggml_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE })) {
        return 0;
    }
    ggml_tensor * sc1  = cgraph->nodes[i];
    ggml_tensor * sig  = cgraph->nodes[i + 1];
    ggml_tensor * sc2  = cgraph->nodes[i + 2];
    ggml_tensor * post = cgraph->nodes[i + 3];
    ggml_tensor * norm = cgraph->nodes[i + 4];
    ggml_tensor * mul  = cgraph->nodes[i + 5];
    float s_in, b_in, s_out, b_out;
    memcpy(&s_in,  (const float *) sc1->op_params + 0, sizeof(float));
    memcpy(&b_in,  (const float *) sc1->op_params + 1, sizeof(float));
    memcpy(&s_out, (const float *) sc2->op_params + 0, sizeof(float));
    memcpy(&b_out, (const float *) sc2->op_params + 1, sizeof(float));
    if (ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || b_in != 0.0f || b_out != 0.0f ||
            post->op != GGML_OP_DSV4_HC_POST || post->src[2] != sc2 || !ggml_node_has_n_uses(cgraph, i + 2, 1) ||
            norm->op != GGML_OP_RMS_NORM || norm->src[0] != post || !ggml_node_has_n_uses(cgraph, i + 4, 1) ||
            mul->op != GGML_OP_MUL || (mul->src[0] != norm && mul->src[1] != norm) ||
            !(post->flags & GGML_TENSOR_FLAG_COMPUTE) || !(norm->flags & GGML_TENSOR_FLAG_COMPUTE) ||
            !(mul->flags & GGML_TENSOR_FLAG_COMPUTE) || !ggml_are_same_stride(sc1->src[0], sc2)) {
        return 0;
    }
    // the launcher checks which overlaps of outputs and inputs its kernel tolerates
    if (dry) {
        return ggml_cuda_op_hc_post_rms_norm_q8(*cuda_ctx, sc1->src[0], post, s_in, s_out, norm, mul, nullptr, sma_g, sma_a, sma_b, true) ? 5 : 0;
    }
    void * yq = ggml_cuda_repack_xq_emit_target(*cuda_ctx, cgraph, mul);
    if (ggml_cuda_op_hc_post_rms_norm_q8(*cuda_ctx, sc1->src[0], post, s_in, s_out, norm, mul, yq, sma_g, sma_a, sma_b)) {
        return 5;
    }
    if (yq != nullptr) {
        ggml_cuda_repack_xq_invalidate(*cuda_ctx, mul, true);
    }
    return 0;
}


// [MUL(x, scale)] -> SQR -> SUM_ROWS -> SQRT -> SCALE -> FILL -> DIV -> CLAMP -> MUL(y, factor) [-> MUL(tau)]
// (the inkling2 row clip). Returns the number of nodes, 0 if there is no match.
static int ggml_cuda_match_l2_clip(const ggml_cgraph * cgraph, int i, ggml_cuda_l2_clip_args & a) {
    const ggml_tensor * const * nodes = cgraph->nodes;
    const int n_nodes = cgraph->n_nodes;
    auto is_f32 = [](const ggml_tensor * t) { return t->type == GGML_TYPE_F32; };
    auto single_use = [&](const ggml_tensor * t) {
        return t->view_src == nullptr && (t->flags & GGML_TENSOR_FLAG_COMPUTE) &&
               ggml_cuda_tensor_use_count(cgraph, t) == 1 && !(t->flags & GGML_TENSOR_FLAG_OUTPUT);
    };

    int k = i;
    const ggml_tensor * scale_mul = nullptr;
    if (nodes[k]->op == GGML_OP_MUL) {
        scale_mul = nodes[k++];
    }
    if (k + 7 >= n_nodes) {
        return 0;
    }
    const ggml_tensor * sqr = nodes[k];
    const ggml_tensor * sum = nodes[k + 1];
    const ggml_tensor * sqt = nodes[k + 2];
    const ggml_tensor * scl = nodes[k + 3];
    const ggml_tensor * fil = nodes[k + 4];
    const ggml_tensor * div = nodes[k + 5];
    const ggml_tensor * clp = nodes[k + 6];
    const ggml_tensor * out = nodes[k + 7];

    if (sqr->op != GGML_OP_SQR ||
        sum->op != GGML_OP_SUM_ROWS || sum->src[0] != sqr ||
        sqt->op != GGML_OP_SQRT || sqt->src[0] != sum ||
        scl->op != GGML_OP_SCALE || scl->src[0] != sqt ||
        fil->op != GGML_OP_FILL || fil->src[0] != scl ||
        div->op != GGML_OP_DIV || div->src[0] != fil || div->src[1] != scl ||
        clp->op != GGML_OP_CLAMP || clp->src[0] != div ||
        out->op != GGML_OP_MUL || out->src[1] != clp || out->src[0] != sqr->src[0]) {
        return 0;
    }
    const ggml_tensor * y = sqr->src[0];
    if (scale_mul && y != scale_mul) {
        return 0;
    }
    const ggml_tensor * x = scale_mul ? scale_mul->src[0] : y;
    const ggml_tensor * s = scale_mul ? scale_mul->src[1] : nullptr;

    for (const ggml_tensor * t : { sqr, sum, sqt, scl, fil, div, clp, out }) {
        if (!(t->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            return 0;
        }
    }
    for (const ggml_tensor * t : { x, y, sqr, sum, sqt, scl, fil, div, clp, out }) {
        if (!is_f32(t) || !ggml_is_contiguous(t)) {
            return 0;
        }
    }
    if (!ggml_are_same_shape(x, y) || !ggml_are_same_shape(x, out) || out->ne[3] != 1) {
        return 0;
    }
    // a scaled y is elided, so only SQR and the final MUL may read it
    if (scale_mul && (ggml_cuda_tensor_use_count(cgraph, y) != 2 || (y->flags & GGML_TENSOR_FLAG_OUTPUT))) {
        return 0;
    }
    for (const ggml_tensor * t : { sqr, sum, sqt, fil, div, clp }) {
        if (!single_use(t)) {
            return 0;
        }
    }
    if (ggml_cuda_tensor_use_count(cgraph, scl) != 2 || (scl->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    // the scale has the row shape and repeats over the remaining rows
    if (s) {
        if (!is_f32(s) || !ggml_is_contiguous(s) || s->ne[0] != x->ne[0] || ggml_nrows(x) % ggml_nrows(s) != 0 ||
            s->ne[1] != x->ne[1] || s->ne[2] != 1 || s->ne[3] != 1) {
            return 0;
        }
    }

    a = {};
    a.x         = x;
    a.scale     = s;
    a.n_scale   = ggml_get_op_params_f32(scl, 0);
    a.n_bias    = ggml_get_op_params_f32(scl, 1);
    a.threshold = ggml_get_op_params_f32(fil, 0);
    a.cmin      = ggml_get_op_params_f32(clp, 0);
    a.cmax      = ggml_get_op_params_f32(clp, 1);
    a.dst       = (ggml_tensor *) out;
    int n = k + 8 - i;

    // a following MUL by a per-token factor [1, 1, n_tokens] (the full-attention log scale)
    if (k + 8 < n_nodes && single_use(out)) {
        const ggml_tensor * m = nodes[k + 8];
        const ggml_tensor * tau = m->op == GGML_OP_MUL && m->src[0] == out ? m->src[1] : nullptr;
        if (tau && (m->flags & GGML_TENSOR_FLAG_COMPUTE) && is_f32(tau) && ggml_is_contiguous(tau) && is_f32(m) && ggml_is_contiguous(m) && ggml_are_same_shape(m, out) &&
            tau->ne[0] == 1 && tau->ne[1] == 1 && tau->ne[2] == out->ne[2] && tau->ne[3] == 1) {
            a.tau = tau;
            a.dst = (ggml_tensor *) m;
            n++;
        }
    }
    // the SCALE is exact only as scale*x + bias with scale 1 (contraction cannot change it)
    if (a.n_scale != 1.0f) {
        return 0;
    }
    return n;
}


// SCALE -> TANH -> SCALE, SIGMOID, MUL, SCALE -> TANH -> SCALE, MUL: the SITU activation of build_moe_ffn
// the next `count` nodes from i that compute something (views and reshapes in between are skipped);
// returns the index of the last one, or -1
static int ggml_cuda_collect_compute_nodes(const ggml_cgraph * cgraph, int i, int count, const ggml_tensor ** out) {
    int found = 0;
    for (int k = i; k < cgraph->n_nodes && found < count; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        if (ggml_is_empty(t) || t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
            t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) {
            continue;
        }
        if (!(t->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            return -1;
        }
        out[found++] = t;
        if (found == count) {
            return k;
        }
    }
    return -1;
}

// returns the index of the last fused node, or -1
static int ggml_cuda_match_situ(const ggml_cgraph * cgraph, int i, ggml_cuda_situ_args & a) {
    const ggml_tensor * n[9];
    const int last = ggml_cuda_collect_compute_nodes(cgraph, i, 9, n);
    if (last < 0) {
        return -1;
    }
    auto is_unary = [](const ggml_tensor * t, ggml_unary_op op) {
        return t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == op;
    };
    const ggml_tensor * g = n[0]->src[0];
    const ggml_tensor * u = n[5]->src[0];
    if (n[0]->op != GGML_OP_SCALE || !is_unary(n[1], GGML_UNARY_OP_TANH) || n[1]->src[0] != n[0] ||
        n[2]->op != GGML_OP_SCALE || n[2]->src[0] != n[1] ||
        !is_unary(n[3], GGML_UNARY_OP_SIGMOID) || n[3]->src[0] != g ||
        n[4]->op != GGML_OP_MUL || n[4]->src[0] != n[2] || n[4]->src[1] != n[3] ||
        n[5]->op != GGML_OP_SCALE || !is_unary(n[6], GGML_UNARY_OP_TANH) || n[6]->src[0] != n[5] ||
        n[7]->op != GGML_OP_SCALE || n[7]->src[0] != n[6] ||
        n[8]->op != GGML_OP_MUL || n[8]->src[0] != n[4] || n[8]->src[1] != n[7]) {
        return -1;
    }
    for (int j = 0; j < 9; ++j) {
        if (n[j]->type != GGML_TYPE_F32 || !ggml_are_same_shape(n[j], g)) {
            return -1;
        }
        if (j < 8 && (ggml_cuda_tensor_use_count(cgraph, n[j]) != 1 || (n[j]->flags & GGML_TENSOR_FLAG_OUTPUT))) {
            return -1;
        }
    }
    if (g->type != GGML_TYPE_F32 || u->type != GGML_TYPE_F32 || !ggml_are_same_shape(g, u) ||
        g->nb[0] != sizeof(float) || u->nb[0] != sizeof(float) || !ggml_is_contiguous(n[8]) ||
        ggml_nelements(n[8]) > INT32_MAX) {
        return -1;
    }
    a.gate = g;
    a.up   = u;
    a.dst  = (ggml_tensor *) n[8];
    const int sc[4] = { 0, 2, 5, 7 };
    for (int j = 0; j < 4; ++j) {
        a.s[2*j + 0] = ggml_get_op_params_f32(n[sc[j]], 0);
        a.s[2*j + 1] = ggml_get_op_params_f32(n[sc[j]], 1);
        if (a.s[2*j + 1] != 0.0f) {
            return -1; // see situ_f32: exact only without a bias
        }
    }
    return last;
}


// inkling2_loop controller tail: TANH(f) -> MUL(., cur) -> SUB(cur, .), MUL_MAT(gain), TANH -> MUL(., msg) -> ADD
// returns the index of the last fused node, or -1; *mm is the gain MUL_MAT, which runs on its own first
static int ggml_cuda_match_loop_ctl(const ggml_cgraph * cgraph, int i, ggml_cuda_loop_ctl_args & a, ggml_tensor ** mm) {
    const ggml_tensor * n[7];
    const int last = ggml_cuda_collect_compute_nodes(cgraph, i, 7, n);
    if (last < 0) {
        return -1;
    }
    auto is_tanh = [](const ggml_tensor * t) { return t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_TANH; };
    const ggml_tensor * cur = n[2]->src[0];
    if (!is_tanh(n[0]) || n[1]->op != GGML_OP_MUL || n[1]->src[0] != n[0] || n[1]->src[1] != cur ||
        n[2]->op != GGML_OP_SUB || n[2]->src[1] != n[1] ||
        n[3]->op != GGML_OP_MUL_MAT || !is_tanh(n[4]) || n[4]->src[0] != n[3] ||
        n[5]->op != GGML_OP_MUL || n[5]->src[0] != n[4] ||
        n[6]->op != GGML_OP_ADD || n[6]->src[0] != n[2] || n[6]->src[1] != n[5]) {
        return -1;
    }
    const ggml_tensor * f   = n[0]->src[0];
    const ggml_tensor * msg = n[5]->src[1];
    for (const ggml_tensor * t : { f, cur, msg, n[0], n[1], n[2], n[3], n[4], n[5], n[6] }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || !ggml_are_same_shape(t, n[6])) {
            return -1;
        }
    }
    for (int j = 0; j < 6; ++j) {
        if (ggml_cuda_tensor_use_count(cgraph, n[j]) != 1 || (n[j]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return -1;
        }
    }
    // the result may only alias an input exactly (the gain product goes to a scratch buffer)
    auto overlap = [](const ggml_tensor * x, const ggml_tensor * y) {
        const char * x0 = (const char *) x->data; const char * x1 = x0 + ggml_nbytes(x);
        const char * y0 = (const char *) y->data; const char * y1 = y0 + ggml_nbytes(y);
        return x0 < y1 && y0 < x1;
    };
    for (const ggml_tensor * in : { f, cur, msg }) {
        if (overlap(n[6], in) && n[6]->data != in->data) {
            return -1;
        }
    }
    a.forget = f;
    a.gain   = n[3];
    a.cur    = cur;
    a.msg    = msg;
    a.dst    = (ggml_tensor *) n[6];
    *mm      = (ggml_tensor *) n[3];
    return last;
}


// SSM_CONV -> [RESHAPE] -> ADD(res, conv) -> SCALE (the inkling2 short convolutions); returns the index of the SCALE or -1
static int ggml_cuda_match_ssm_conv_resid(const ggml_cgraph * cgraph, int i, const ggml_tensor ** res) {
    const ggml_tensor * n[3];
    const int last = ggml_cuda_collect_compute_nodes(cgraph, i, 3, n);
    if (last < 0) {
        return -1;
    }
    const ggml_tensor * conv = n[0];
    const ggml_tensor * add  = n[1];
    const ggml_tensor * scl  = n[2];
    if (conv->op != GGML_OP_SSM_CONV || add->op != GGML_OP_ADD || scl->op != GGML_OP_SCALE || scl->src[0] != add) {
        return -1;
    }
    // scale*s + bias rounds like scale_f32 whether or not it is contracted only without a bias
    if (ggml_get_op_params_f32(scl, 1) != 0.0f) {
        return -1;
    }
    // the conv output reaches the ADD directly or through one reshape
    const ggml_tensor * cv = add->src[1];
    if (cv != conv && !(cv->op == GGML_OP_RESHAPE && cv->src[0] == conv && ggml_cuda_tensor_use_count(cgraph, cv) == 1)) {
        return -1;
    }
    const ggml_tensor * r = add->src[0];
    if (conv->src[0]->ne[1] % 128 != 0 ||
        r->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || scl->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(conv) || !ggml_is_contiguous(r) || !ggml_is_contiguous(add) || !ggml_is_contiguous(scl) ||
        !ggml_are_same_shape(r, add) || ggml_nelements(conv) != ggml_nelements(add)) {
        return -1;
    }
    for (const ggml_tensor * t : { conv, add }) {
        if (ggml_cuda_tensor_use_count(cgraph, t) != 1 || (t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return -1;
        }
    }
    // each thread reads its residual value before it writes the same element, so the output may
    // alias the residual exactly; it must not touch the conv input
    auto overlap = [](const ggml_tensor * x, const ggml_tensor * y) {
        const char * x0 = (const char *) x->data; const char * x1 = x0 + ggml_nbytes(x);
        const char * y0 = (const char *) y->data; const char * y1 = y0 + ggml_nbytes(y);
        return x0 < y1 && y0 < x1;
    };
    if ((overlap(scl, r) && scl->data != r->data) || overlap(scl, conv->src[0]) || overlap(scl, conv->src[1])) {
        return -1;
    }
    *res = r;
    return last;
}


// inkling2 mix(): CONCAT(b_k, ... CONCAT(b_0, cur)) along dim 1 -> RMS_NORM -> CONT(TRANSPOSE(norm));
// returns the index of the CONT or -1
static int ggml_cuda_match_mix_prep(const ggml_cgraph * cgraph, int i, ggml_cuda_mix_prep_args & a) {
    const ggml_tensor * chain[GGML_CUDA_MIX_PREP_MAX_STATES];
    int nc   = 0;
    int last = -1;
    int k    = i;
    // the concat chain
    for (;;) {
        const ggml_tensor * n[1];
        const int idx = ggml_cuda_collect_compute_nodes(cgraph, k, 1, n);
        if (idx < 0 || n[0]->op != GGML_OP_CONCAT) {
            break;
        }
        if (ggml_get_op_params_i32(n[0], 0) != 1 || (nc > 0 && n[0]->src[1] != chain[nc - 1]) || nc + 1 >= GGML_CUDA_MIX_PREP_MAX_STATES) {
            break;
        }
        chain[nc++] = n[0];
        k = idx + 1;
    }
    if (nc == 0) {
        return -1;
    }
    const ggml_tensor * n[2];
    last = ggml_cuda_collect_compute_nodes(cgraph, k, 2, n);
    if (last < 0) {
        return -1;
    }
    const ggml_tensor * norm = n[0];
    const ggml_tensor * cont = n[1];
    const ggml_tensor * top  = chain[nc - 1];
    if (norm->op != GGML_OP_RMS_NORM || norm->src[0] != top || cont->op != GGML_OP_CONT ||
        cont->src[0]->op != GGML_OP_TRANSPOSE || cont->src[0]->src[0] != norm) {
        return -1;
    }
    const int64_t ncols = norm->ne[0];
    const int64_t ntok  = norm->ne[2];
    if (norm->ne[1] != nc + 1 || norm->ne[3] != 1 || norm->type != GGML_TYPE_F32 || cont->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(norm) || !ggml_is_contiguous(cont) || !ggml_is_contiguous(top)) {
        return -1;
    }
    for (int c = 0; c < nc; ++c) {
        if (ggml_cuda_tensor_use_count(cgraph, chain[c]) != 1 || (chain[c]->flags & GGML_TENSOR_FLAG_OUTPUT) || chain[c]->type != GGML_TYPE_F32) {
            return -1;
        }
    }
    // the states in order: the newest block first, cur last
    const ggml_tensor * src[GGML_CUDA_MIX_PREP_MAX_STATES];
    for (int c = 0; c < nc; ++c) {
        src[c] = chain[nc - 1 - c]->src[0];
    }
    src[nc] = chain[0]->src[1];
    auto overlap = [](const ggml_tensor * x, const ggml_tensor * y) {
        const char * x0 = (const char *) x->data; const char * x1 = x0 + ggml_nbytes(x);
        const char * y0 = (const char *) y->data; const char * y1 = y0 + ggml_nbytes(y);
        return x0 < y1 && y0 < x1;
    };
    if (overlap(norm, cont)) {
        return -1;
    }
    for (int s = 0; s <= nc; ++s) {
        const ggml_tensor * x = src[s];
        if (x->type != GGML_TYPE_F32 || x->ne[0] != ncols || x->ne[1] != 1 || x->ne[2] != ntok || x->ne[3] != 1 ||
            x->nb[0] != sizeof(float) || overlap(x, norm) || overlap(x, cont)) {
            return -1;
        }
        a.srcs.ptr[s]    = (const float *) x->data;
        a.srcs.stride[s] = x->nb[2] / sizeof(float);
    }
    memcpy(&a.eps, norm->op_params, sizeof(float));
    a.norm    = (float *) norm->data;
    a.trans   = (float *) cont->data;
    a.ncols   = ncols;
    a.nstates = nc + 1;
    a.ntok    = ntok;
    // the path rms_norm_f32_dispatch would take for this input and output
    a.vec = ncols % 4 == 0 && ncols/4 <= 1024 && ((uintptr_t) norm->data % 16) == 0 && ggml_cuda_is_aligned(top, 16);
    if (ncols % 4 == 0 && ncols/4 > 1024 && ((uintptr_t) norm->data % 16) == 0 && ggml_cuda_is_aligned(top, 16)) {
        return -1; // vector path with several float4 per thread, not mirrored
    }
    return last;
}

// the path rms_norm_f32_dispatch takes for a norm: true vector (one float4 per thread), false scalar, -1 another vector variant
static int ggml_cuda_rms_norm_vec_path(const ggml_tensor * norm) {
    const int64_t ncols = norm->ne[0];
    const bool aligned = ncols % 4 == 0 && ((uintptr_t) norm->data % 16) == 0 && ggml_cuda_is_aligned(norm->src[0], 16);
    if (!aligned) {
        return 0;
    }
    return ncols/4 <= 1024 ? 1 : -1;
}

// the mul_mat_vec_f block size for rows of ncols (launch_mul_mat_vec_f_cuda)
static int ggml_cuda_mmvf_block_size(int64_t ncols, int cc, int warp_size) {
    int64_t best  = warp_size;
    int64_t niter = (ncols + 2*warp_size - 1) / (2*warp_size);
    int64_t max_bs = 256;
    if (cc > GGML_CUDA_CC_OFFSET_AMD && cc < GGML_CUDA_CC_RDNA1) {
        max_bs = 128;
    }
    for (int64_t bs = 2*warp_size; bs <= max_bs; bs += warp_size) {
        const int64_t n = (ncols + 2*bs - 1) / (2*bs);
        if (n < niter) {
            niter = n;
            best  = bs;
        }
    }
    return (int) best;
}

// after a matched mix prep (CONCAT chain -> RMS_NORM -> CONT(TRANSPOSE)) at index last:
// [REPEAT(query)] -> MUL_MAT(norm, queries) -> SOFT_MAX -> MUL_MAT(trans, probs); returns the index of the
// last MUL_MAT or -1
static int ggml_cuda_match_mix_attn(const ggml_cgraph * cgraph, int last, const ggml_cuda_mix_prep_args & mp,
        const ggml_tensor * norm, const ggml_tensor * trans, int cc, ggml_cuda_mix_attn_args & a) {
    const ggml_tensor * n[4];
    int idx = ggml_cuda_collect_compute_nodes(cgraph, last + 1, 4, n);
    if (idx < 0) {
        return -1;
    }
    int k = 0;
    const ggml_tensor * rep = nullptr;
    if (n[0]->op == GGML_OP_REPEAT) {
        rep = n[k++];
    } else {
        idx = ggml_cuda_collect_compute_nodes(cgraph, last + 1, 3, n);
    }
    const ggml_tensor * m1 = n[k];
    const ggml_tensor * sm = n[k + 1];
    const ggml_tensor * m2 = n[k + 2];
    const int64_t E = mp.ncols;
    const int64_t S = mp.nstates;
    const int64_t T = mp.ntok;
    if (m1->op != GGML_OP_MUL_MAT || sm->op != GGML_OP_SOFT_MAX || m2->op != GGML_OP_MUL_MAT ||
        m1->src[0] != norm || sm->src[0] != m1 || m2->src[0] != trans || m2->src[1] != sm ||
        (rep && m1->src[1] != rep) || sm->src[1] != nullptr || sm->src[2] != nullptr) {
        return -1;
    }
    const ggml_tensor * q = rep ? rep->src[0] : m1->src[1];
    const int64_t nq = m1->ne[1];
    float sm_scale, max_bias;
    memcpy(&sm_scale, (const float *) sm->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) sm->op_params + 1, sizeof(float));
    if (max_bias != 0.0f || nq > GGML_CUDA_MIX_ATTN_MAX_Q || S > GGML_CUDA_MIX_PREP_MAX_STATES || !mp.vec ||
        S*E*(int64_t) sizeof(float) > GGML_CUDA_MIX_ATTN_MAX_SMEM ||
        q->type != GGML_TYPE_F32 || q->ne[0] != E || q->ne[1] != nq || q->ne[3] != 1 || (q->ne[2] != 1 && q->ne[2] != T) ||
        !ggml_is_contiguous(q) || (!rep && q->ne[2] != T) ||
        m1->ne[0] != S || m1->ne[2] != T || m1->ne[3] != 1 || m1->type != GGML_TYPE_F32 || !ggml_is_contiguous(m1) ||
        !ggml_are_same_shape(sm, m1) || sm->type != GGML_TYPE_F32 || !ggml_is_contiguous(sm) ||
        m2->ne[0] != E || m2->ne[1] != nq || m2->ne[2] != T || m2->ne[3] != 1 || m2->type != GGML_TYPE_F32 || !ggml_is_contiguous(m2)) {
        return -1;
    }
    if (rep && (rep->type != GGML_TYPE_F32 || !ggml_is_contiguous(rep) || !ggml_are_same_shape(rep, m1->src[1]))) {
        return -1;
    }
    // norm feeds the TRANSPOSE and m1; everything else in the chain only its successor
    if (ggml_cuda_tensor_use_count(cgraph, norm) != 2 || (norm->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        ggml_cuda_tensor_use_count(cgraph, trans->src[0]) != 1) {
        return -1;
    }
    for (const ggml_tensor * t : { (const ggml_tensor *) trans, m1, sm, rep }) {
        if (t && (ggml_cuda_tensor_use_count(cgraph, t) != 1 || (t->flags & GGML_TENSOR_FLAG_OUTPUT))) {
            return -1;
        }
    }
    // the kernels upstream would launch: mul_mat_vec_f for the scores; for the output mul_mat_vec_f with one
    // warp for even S, else the BLAS GEMM, replayed as a sequential fma (checked by the inkling2 gate)
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    int  score_block = 256;
    bool seq_fma     = false;
    if (warp_size == 64) {
        // wave64 (GCN): the unfused path has no upstream kernel order to replay here (GCN GEMMs, 64-wide and DPP
        // reductions), so the kernel runs its 32-lane logical warps with the 256-thread score blocks
        static const bool no_w64 = getenv("GGML_CUDA_NO_MIX_ATTN_W64") != nullptr;
        if (no_w64) {
            return -1;
        }
        seq_fma = S % 2 != 0;
    } else {
        if (!ggml_cuda_should_use_mmvf(norm, cc, warp_size, nq)) {
            return -1;
        }
        score_block = ggml_cuda_mmvf_block_size(E, cc, warp_size);
        if (warp_size != 32 || 1024 % score_block != 0) {
            return -1;
        }
        if (S % 2 == 0) {
            if (!ggml_cuda_should_use_mmvf(trans, cc, warp_size, nq) || ggml_cuda_mmvf_block_size(S, cc, warp_size) != 32) {
                return -1;
            }
        } else {
            // only where the replay was checked against the BLAS GEMM: hipBLAS/rocBLAS on the inkling2 state counts at one
            // token. With more tokens the output is a batched GEMM, for which rocBLAS takes another kernel and order
            // (gemvt_warp_reduce at 3 tokens on gfx1030)
            static const bool no_seq = getenv("GGML_CUDA_NO_MIX_ATTN_ODD") != nullptr;
#ifndef GGML_USE_HIP
            return -1;
#endif
            if (no_seq || (S != 3 && S != 5) || T != 1 ||
                    ggml_cuda_should_use_mmf(trans->type, cc, warp_size, trans->ne, trans->nb, nq, false)) {
                return -1;
            }
            seq_fma = true;
        }
    }
    // the output is written while every block reads its own states and the query
    auto overlap = [](const ggml_tensor * x, const ggml_tensor * y) {
        const char * x0 = (const char *) x->data; const char * x1 = x0 + ggml_nbytes(x);
        const char * y0 = (const char *) y->data; const char * y1 = y0 + ggml_nbytes(y);
        return x0 < y1 && y0 < x1;
    };
    if (overlap(m2, q)) {
        return -1;
    }
    for (int s = 0; s < S; ++s) {
        const char * p0 = (const char *) mp.srcs.ptr[s];
        const char * p1 = p0 + (T - 1)*mp.srcs.stride[s]*sizeof(float) + E*sizeof(float);
        const char * o0 = (const char *) m2->data;
        const char * o1 = o0 + ggml_nbytes(m2);
        if (o0 < p1 && p0 < o1) {
            return -1;
        }
    }
    a = {};
    a.srcs         = mp.srcs;
    a.query        = (const float *) q->data;
    a.query_stride = q->ne[2] == 1 ? 0 : E*nq;
    a.out          = (float *) m2->data;
    a.ncols        = E;
    a.nstates      = S;
    a.nq           = nq;
    a.ntok         = T;
    a.eps          = mp.eps;
    a.scale        = sm_scale;
    a.score_block  = score_block;
    a.out_seq_fma  = seq_fma;
    return idx;
}

// inkling2 loop controller gate: CONCAT(RMS_NORM([CONT] a), RMS_NORM([CONT] b)) along dim 0, where the first
// norm may also be computed earlier (then it is copied); returns the index of the CONCAT or -1
static int ggml_cuda_match_ctl_prep(const ggml_cgraph * cgraph, int i, ggml_cuda_mix_prep_args & a) {
    const ggml_tensor * n[5];
    const ggml_tensor * conts[2] = { nullptr, nullptr };
    const ggml_tensor * norms[2] = { nullptr, nullptr };
    int nu   = 0;
    int k    = i;
    int last = -1;
    // up to two units of [CONT] RMS_NORM, then the CONCAT
    for (;;) {
        const int idx = ggml_cuda_collect_compute_nodes(cgraph, k, 1, n);
        if (idx < 0) {
            return -1;
        }
        const ggml_tensor * t = n[0];
        if (t->op == GGML_OP_CONCAT) {
            last = idx;
            break;
        }
        if (nu == 2) {
            return -1;
        }
        const ggml_tensor * c = nullptr;
        if (t->op == GGML_OP_CONT) {
            c = t;
            const int idx2 = ggml_cuda_collect_compute_nodes(cgraph, idx + 1, 1, n);
            if (idx2 < 0) {
                return -1;
            }
            t = n[0];
            k = idx2 + 1;
        } else {
            k = idx + 1;
        }
        if (t->op != GGML_OP_RMS_NORM || (c && t->src[0] != c)) {
            return -1;
        }
        conts[nu] = c;
        norms[nu] = t;
        nu++;
    }
    const ggml_tensor * cat = cgraph->nodes[last];
    if (nu == 0 || ggml_get_op_params_i32(cat, 0) != 0 || cat->src[1] != norms[nu - 1] || (nu == 2 && cat->src[0] != norms[0])) {
        return -1;
    }
    const ggml_tensor * first = cat->src[0]; // copied when nu == 1
    const int64_t ncols = cat->src[1]->ne[0];
    const int64_t ntok  = cat->src[1]->ne[1];
    if (cat->type != GGML_TYPE_F32 || !ggml_is_contiguous(cat) || cat->ne[0] != 2*ncols || cat->ne[1] != ntok ||
        cat->ne[2] != 1 || cat->ne[3] != 1 || first->type != GGML_TYPE_F32 || !ggml_are_same_shape(first, cat->src[1]) ||
        !ggml_is_contiguous(first)) {
        return -1;
    }
    float eps = 0.0f;
    int   vec = -2;
    for (int u = 0; u < nu; ++u) {
        const ggml_tensor * r = norms[u];
        const ggml_tensor * x = conts[u] ? conts[u]->src[0] : r->src[0];
        if (r->type != GGML_TYPE_F32 || !ggml_is_contiguous(r) || r->ne[0] != ncols || r->ne[1] != ntok || r->ne[2] != 1 || r->ne[3] != 1 ||
            x->type != GGML_TYPE_F32 || x->ne[0] != ncols || ggml_nrows(x) != ntok || x->nb[0] != sizeof(float) ||
            (ntok > 1 && (x->ne[1] != ntok || x->nb[2] != x->nb[1]*x->ne[1] || x->nb[1] % sizeof(float) != 0))) {
            return -1;
        }
        if (conts[u] && (conts[u]->type != GGML_TYPE_F32 || !ggml_is_contiguous(conts[u]) || !ggml_are_same_shape(conts[u], r))) {
            return -1;
        }
        if (ggml_cuda_tensor_use_count(cgraph, r) != 1 || (r->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return -1;
        }
        float e;
        memcpy(&e, r->op_params, sizeof(float));
        const int v = ggml_cuda_rms_norm_vec_path(r);
        if (v < 0 || (u > 0 && (e != eps || v != vec))) {
            return -1;
        }
        eps = e;
        vec = v;
    }
    // the outputs (the CONCAT and the fused CONTs) must not overlap what any block reads
    auto overlap = [](const ggml_tensor * x, const ggml_tensor * y) {
        const char * x0 = (const char *) x->data; const char * x1 = x0 + ggml_nbytes(x);
        const char * y0 = (const char *) y->data; const char * y1 = y0 + ggml_nbytes(y);
        return x0 < y1 && y0 < x1;
    };
    const ggml_tensor * ins[2];
    int ni = 0;
    a = {};
    const int s0 = 2 - nu; // the first normalized state
    if (nu == 1) {
        a.srcs.ptr[0]    = (const float *) first->data;
        a.srcs.stride[0] = ncols;
        a.srcs.copy[0]   = true;
        ins[ni++] = first;
    }
    for (int u = 0; u < nu; ++u) {
        const ggml_tensor * x = conts[u] ? conts[u]->src[0] : norms[u]->src[0];
        a.srcs.ptr[s0 + u]    = (const float *) x->data;
        a.srcs.stride[s0 + u] = ntok > 1 ? x->nb[1] / sizeof(float) : ncols;
        a.srcs.raw[s0 + u]    = conts[u] ? (float *) conts[u]->data : nullptr;
        ins[ni++] = x;
    }
    for (int q = 0; q < ni; ++q) {
        if (overlap(cat, ins[q])) {
            return -1;
        }
        for (int u = 0; u < nu; ++u) {
            if (conts[u] && overlap(conts[u], ins[q])) {
                return -1;
            }
        }
    }
    if (nu == 2 && conts[0] && conts[1] && overlap(conts[0], conts[1])) {
        return -1;
    }
    for (int u = 0; u < nu; ++u) {
        if (conts[u] && overlap(conts[u], cat)) {
            return -1;
        }
    }
    a.norm    = (float *) cat->data;
    a.trans   = nullptr;
    a.ncols   = ncols;
    a.nstates = 2;
    a.ntok    = ntok;
    a.eps     = eps;
    a.vec     = vec == 1;
    return last;
}

// CONCAT(a, b) along dim 0 followed by the CPY of its columns [col0, col0 + n_cols) to the recurrent state
// (build_conv_state_store); returns the index of the CPY or -1
static int ggml_cuda_match_conv_store(const ggml_cgraph * cgraph, int i, ggml_cuda_conv_store_args & p) {
    const ggml_tensor * n[2];
    const int last = ggml_cuda_collect_compute_nodes(cgraph, i, 2, n);
    if (last < 0) {
        return -1;
    }
    const ggml_tensor * cat = n[0];
    const ggml_tensor * cpy = n[1];
    if (cat->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cat, 0) != 0 || cpy->op != GGML_OP_CPY) {
        return -1;
    }
    const ggml_tensor * a    = cat->src[0];
    const ggml_tensor * b    = cat->src[1];
    const ggml_tensor * last_cols = cpy->src[0];
    const ggml_tensor * st   = cpy;  // the CPY node is a view of its destination
    if (cat->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || st->type != GGML_TYPE_F32 ||
        last_cols->type != GGML_TYPE_F32 || !ggml_is_contiguous(cat) || cat->ne[3] != 1 || a->ne[3] != 1 || b->ne[3] != 1 ||
        a->ne[1] != cat->ne[1] || b->ne[1] != cat->ne[1] || a->ne[2] != cat->ne[2] || b->ne[2] != cat->ne[2] ||
        a->ne[0] + b->ne[0] != cat->ne[0] || st->ne[3] != 1) {
        return -1;
    }
    // the copied view: columns [col0, col0 + n_cols) of every (channel, seq) row of cat
    if (last_cols->view_src != cat || last_cols->ne[1] != cat->ne[1] || last_cols->ne[2] != cat->ne[2] || last_cols->ne[3] != 1 ||
        last_cols->nb[0] != cat->nb[0] || last_cols->nb[1] != cat->nb[1] || last_cols->nb[2] != cat->nb[2] ||
        last_cols->view_offs % sizeof(float) != 0) {
        return -1;
    }
    const int64_t col0   = last_cols->view_offs / sizeof(float);
    const int64_t n_cols = last_cols->ne[0];
    if (col0 + n_cols > cat->ne[0] || ggml_nelements(st) != ggml_nelements(last_cols) ||
        ggml_nelements(st) > INT32_MAX || ggml_nelements(cat) > INT32_MAX) {
        return -1;
    }
    auto overlap = [](const ggml_tensor * x, const ggml_tensor * y) {
        const char * x0 = (const char *) x->data; const char * x1 = x0 + ggml_nbytes(x);
        const char * y0 = (const char *) y->data; const char * y1 = y0 + ggml_nbytes(y);
        return x0 < y1 && y0 < x1;
    };
    for (const ggml_tensor * in : { a, b }) {
        if (overlap(cat, in) || overlap(st, in)) {
            return -1;
        }
    }
    if (overlap(cat, st)) {
        return -1;
    }
    p.a      = a;
    p.b      = b;
    p.cat    = (ggml_tensor *) cat;
    p.state  = (ggml_tensor *) st;
    p.col0   = col0;
    p.n_cols = n_cols;
    return last;
}

// CONCAT(a, b) along dim 0, then the rollback slots of build_conv_state_store (n_rs_seq > 0, see
// ggml_cuda_match_conv_slots); returns the index of the SET_ROWS or -1. The short steps go to the fused conv step
// (ggml_cuda_try_conv_step_fusion) first, which may read a from the cache instead.
static int ggml_cuda_match_conv_store_slots(const ggml_cgraph * cgraph, int i, ggml_cuda_conv_store_args & p) {
    const ggml_tensor * cat = cgraph->nodes[i];
    if (cat->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cat, 0) != 0) {
        return -1;
    }
    ggml_cuda_conv_slots sl;
    const int last = ggml_cuda_match_conv_slots(cgraph, i + 1, cat, sl);
    if (last < 0) {
        return -1;
    }
    const ggml_tensor * a = cat->src[0];
    const ggml_tensor * b = cat->src[1];
    if (cat->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || !ggml_is_contiguous(cat) ||
            cat->ne[3] != 1 || a->ne[3] != 1 || b->ne[3] != 1 || a->ne[1] != cat->ne[1] || b->ne[1] != cat->ne[1] ||
            a->ne[2] != cat->ne[2] || b->ne[2] != cat->ne[2] || a->ne[0] + b->ne[0] != cat->ne[0] ||
            cat->ne[1] > INT32_MAX || ggml_nelements(cat) > UINT32_MAX) {
        return -1;
    }
    for (const ggml_tensor * in : { a, b }) {
        if (ggml_cuda_tensors_overlap(cat, in) || ggml_cuda_tensors_overlap(sl.dst, in)) {
            return -1;
        }
    }
    if (ggml_cuda_tensors_overlap(cat, sl.dst)) {
        return -1;
    }
    p.a      = a;
    p.b      = b;
    p.cat    = (ggml_tensor *) cat;
    p.state  = nullptr;
    p.col0   = 0;
    p.n_cols = sl.n_cols;
    p.slots  = sl.dst;
    p.win0   = sl.win0;
    p.kw     = sl.kw;
    return last;
}

// an ADD(res2, scale) right after the fused convolution's SCALE at index last; returns the ADD's index or -1
static int ggml_cuda_match_conv_post_add(const ggml_cgraph * cgraph, int last, const ggml_tensor * x, const ggml_tensor * w,
        const ggml_tensor * taps, const ggml_tensor * res, const ggml_tensor ** res2) {
    const ggml_tensor * scl = cgraph->nodes[last];
    const ggml_tensor * n[1];
    const int idx = ggml_cuda_collect_compute_nodes(cgraph, last + 1, 1, n);
    if (idx < 0) {
        return -1;
    }
    const ggml_tensor * add = n[0];
    if (add->op != GGML_OP_ADD || add->src[1] != scl || add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add) ||
        !ggml_are_same_shape(add, scl) || ggml_cuda_tensor_use_count(cgraph, scl) != 1 || (scl->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return -1;
    }
    const ggml_tensor * r2 = add->src[0];
    if (r2->type != GGML_TYPE_F32 || !ggml_is_contiguous(r2) || !ggml_are_same_shape(r2, add)) {
        return -1;
    }
    auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data; const char * a1 = a0 + ggml_nbytes(a);
        const char * b0 = (const char *) b->data; const char * b1 = b0 + ggml_nbytes(b);
        return a0 < b1 && b0 < a1;
    };
    // each element's two residuals are read by the thread that writes it: exact aliases only
    if ((overlap(add, r2) && add->data != r2->data) || (overlap(add, res) && add->data != res->data) ||
        overlap(add, x) || overlap(add, w) || (taps && overlap(add, taps))) {
        return -1;
    }
    *res2 = r2;
    return idx;
}

// inkling2 dynamic short convolution: SSM_CONV, then per lag CONT(TRANSPOSE(VIEW(x))) -> MUL(., tap view) -> ADD to the sum,
// then ADD(res, .) -> SCALE. The taps MUL_MAT may sit in between (it then runs first, into scratch).
// returns the index of the SCALE or -1
struct ggml_cuda_dyn_conv_match {
    const ggml_tensor * res  = nullptr;
    ggml_tensor       * taps = nullptr; // the taps MUL_MAT
    bool                taps_inside = false;
    int                 n_heads = 0;
};

static int ggml_cuda_match_dyn_conv(const ggml_cgraph * cgraph, int i, ggml_cuda_dyn_conv_match & dm) {
    const ggml_tensor * conv = cgraph->nodes[i];
    const ggml_tensor * x    = conv->src[0];
    const int64_t d_conv = conv->src[1]->ne[0];
    const int64_t n_ch   = conv->ne[0];
    const int64_t n_t    = conv->ne[1];
    const int64_t n_s    = conv->ne[2];
    const int64_t T      = n_t*n_s;
    if (conv->op != GGML_OP_SSM_CONV || n_ch % 128 != 0 || d_conv > 8 ||
        x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->nb[1] != x->ne[0]*sizeof(float)) {
        return -1;
    }
    auto single = [&](const ggml_tensor * t) {
        return ggml_cuda_tensor_use_count(cgraph, t) == 1 && !(t->flags & GGML_TENSOR_FLAG_OUTPUT);
    };
    auto through_reshape = [&](const ggml_tensor * t, const ggml_tensor * of) {
        return t == of || (t->op == GGML_OP_RESHAPE && t->src[0] == of && single(t));
    };
    int k = i + 1;
    auto next = [&]() -> const ggml_tensor * {
        const ggml_tensor * n[1];
        const int idx = ggml_cuda_collect_compute_nodes(cgraph, k, 1, n);
        if (idx < 0) {
            return nullptr;
        }
        k = idx + 1;
        return n[0];
    };
    const ggml_tensor * sum = conv;
    ggml_tensor * mm = nullptr;
    bool mm_inside = false;
    const ggml_tensor * t = next();
    for (int64_t lag = 0; lag < d_conv; ++lag) {
        if (t && t->op == GGML_OP_MUL_MAT && !mm) {
            mm = (ggml_tensor *) t;
            mm_inside = true;
            t = next();
        }
        // window = cont(transpose(view(x, n_t, n_ch, n_s, offset (d_conv - 1 - lag))))
        if (!t || t->op != GGML_OP_CONT || t->src[0]->op != GGML_OP_TRANSPOSE || !single(t)) {
            return -1;
        }
        const ggml_tensor * v = t->src[0]->src[0];
        if (v->op != GGML_OP_VIEW || v->src[0] != x || v->view_offs != (size_t) (d_conv - 1 - lag)*sizeof(float) ||
            v->ne[0] != n_t || v->ne[1] != n_ch || v->ne[2] != n_s || v->nb[1] != x->nb[1] || v->nb[2] != x->nb[2]) {
            return -1;
        }
        const ggml_tensor * win = t;
        t = next();
        if (t && t->op == GGML_OP_MUL_MAT && !mm) {
            mm = (ggml_tensor *) t;
            mm_inside = true;
            t = next();
        }
        // term = mul(reshape(window, hd, n_heads, T), view(taps, 1, n_heads, T, offset lag))
        if (!t || t->op != GGML_OP_MUL || !single(t) || !through_reshape(t->src[0], win) || t->type != GGML_TYPE_F32) {
            return -1;
        }
        const ggml_tensor * tap = t->src[1];
        ggml_tensor * root = tap->view_src;
        if (tap->op != GGML_OP_VIEW || !root || root->op != GGML_OP_MUL_MAT || (mm && root != mm) ||
            tap->view_offs != (size_t) lag*sizeof(float) || tap->ne[0] != 1 || tap->ne[2] != T ||
            tap->nb[1] != (size_t) d_conv*sizeof(float) || tap->nb[2] != (size_t) d_conv*tap->ne[1]*sizeof(float)) {
            return -1;
        }
        if (!mm) {
            mm = root; // computed before the conv
        }
        const ggml_tensor * term = t;
        const int64_t n_heads = tap->ne[1];
        if (t->src[0]->ne[0]*n_heads != n_ch || t->src[0]->ne[1] != n_heads || t->src[0]->ne[2] != T) {
            return -1;
        }
        dm.n_heads = (int) n_heads;
        t = next();
        // sum = add(sum, reshape(term))
        if (!t || t->op != GGML_OP_ADD || !through_reshape(t->src[0], sum) || !through_reshape(t->src[1], term) ||
            t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || ggml_nelements(t) != n_ch*T || !single(sum)) {
            return -1;
        }
        sum = t;
        t = next();
    }
    // ADD(res, sum) -> SCALE without bias
    if (!t || t->op != GGML_OP_ADD || !through_reshape(t->src[1], sum) || !single(sum) || !single(t)) {
        return -1;
    }
    const ggml_tensor * add = t;
    const ggml_tensor * r   = add->src[0];
    t = next();
    if (!t || t->op != GGML_OP_SCALE || t->src[0] != add || ggml_get_op_params_f32(t, 1) != 0.0f ||
        r->type != GGML_TYPE_F32 || !ggml_is_contiguous(r) || ggml_nelements(r) != n_ch*T || !ggml_is_contiguous(t) ||
        !ggml_are_same_shape(t, add)) {
        return -1;
    }
    // the taps: [d_conv*n_heads, T] f32, only read here
    if (mm->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm) || mm->ne[0] != d_conv*dm.n_heads || mm->ne[1] != T) {
        return -1;
    }
    // run into scratch, the taps MUL_MAT may only be read through one reshape by the d_conv tap views
    if (mm_inside) {
        const ggml_tensor * rs = nullptr;
        for (int j = 0; j < cgraph->n_nodes; ++j) {
            const ggml_tensor * u = cgraph->nodes[j];
            if (u->op == GGML_OP_RESHAPE && u->src[0] == mm) {
                if (rs) {
                    return -1;
                }
                rs = u;
            }
        }
        if (ggml_cuda_tensor_use_count(cgraph, mm) != 1 || !rs || ggml_cuda_tensor_use_count(cgraph, rs) != d_conv ||
            (rs->flags & GGML_TENSOR_FLAG_OUTPUT) || (mm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return -1;
        }
    }
    auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data; const char * a1 = a0 + ggml_nbytes(a);
        const char * b0 = (const char *) b->data; const char * b1 = b0 + ggml_nbytes(b);
        return a0 < b1 && b0 < a1;
    };
    // the output may alias the residual exactly; it must not touch the conv input, the weights or (outside) the taps
    if ((overlap(t, r) && t->data != r->data) || overlap(t, x) || overlap(t, conv->src[1]) || (!mm_inside && overlap(t, mm))) {
        return -1;
    }
    dm.res  = r;
    dm.taps = mm;
    dm.taps_inside = mm_inside;
    return k - 1;
}

// inkling2 relative-position bias: SUB(table, sink) -> CONT(PERMUTE 1,0,2,3) -> GET_ROWS(., pos) ->
// CONT(PERMUTE 2,0,1,3 of [n_head, n_kv, n_tq, n_stream]) -> [CPY(mask) to f32] -> ADD(., mask) -> [CPY to f16];
// returns the index of the last fused node, or -1. table_src: the tensor read in place of the table (a folded GEMM)
static int ggml_cuda_match_rel_bias(const ggml_cgraph * cgraph, int i, ggml_cuda_rel_bias_args & a,
        const ggml_tensor * table_src = nullptr) {
    const ggml_tensor * n[7];
    int last = ggml_cuda_collect_compute_nodes(cgraph, i, 5, n);
    if (last < 0) {
        return -1;
    }
    const ggml_tensor * sub = n[0];
    const ggml_tensor * c1  = n[1];
    const ggml_tensor * gr  = n[2];
    const ggml_tensor * c2  = n[3];
    if (sub->op != GGML_OP_SUB || c1->op != GGML_OP_CONT || gr->op != GGML_OP_GET_ROWS || c2->op != GGML_OP_CONT) {
        return -1;
    }
    const ggml_tensor * tbl  = sub->src[0];
    const ggml_tensor * sink = sub->src[1];
    const ggml_tensor * pos  = gr->src[1];
    const int64_t D = tbl->ne[0];
    const int64_t H = tbl->ne[1];
    const int64_t T = tbl->ne[2];
    const size_t  f = sizeof(float);
    if (tbl->type != GGML_TYPE_F32 || sub->type != GGML_TYPE_F32 || c1->type != GGML_TYPE_F32 || gr->type != GGML_TYPE_F32 ||
        c2->type != GGML_TYPE_F32 || sink->type != GGML_TYPE_F32 || pos->type != GGML_TYPE_I32 ||
        tbl->ne[3] != 1 || !ggml_is_contiguous(tbl) || !ggml_are_same_shape(tbl, sub) || !ggml_is_contiguous(sub) ||
        sink->ne[0] != 1 || sink->ne[1] != H || sink->ne[2] != T || sink->ne[3] != 1) {
        return -1;
    }
    // c1 = cont(permute(sub, 1, 0, 2, 3)): [H, D, T]
    const ggml_tensor * p1 = c1->src[0];
    if (p1->data != sub->data || p1->ne[0] != H || p1->ne[1] != D || p1->ne[2] != T || p1->ne[3] != 1 ||
        p1->nb[0] != sub->nb[1] || p1->nb[1] != sub->nb[0] || p1->nb[2] != sub->nb[2] || !ggml_is_contiguous(c1)) {
        return -1;
    }
    // gr = get_rows(c1, pos): [H, n_kv, T]
    const int64_t n_kv = pos->ne[0];
    if (gr->src[0] != c1 || pos->ne[1] != T || pos->ne[2] != 1 || pos->ne[3] != 1 ||
        gr->ne[0] != H || gr->ne[1] != n_kv || gr->ne[2] != T || gr->ne[3] != 1 || !ggml_is_contiguous(gr)) {
        return -1;
    }
    // c2 = cont(permute(reshape(gr, H, n_kv, n_tq, n_stream), 2, 0, 1, 3)): [n_kv, n_tq, H, n_stream]
    const ggml_tensor * p2 = c2->src[0];
    const int64_t n_tq = p2->ne[1];
    const int64_t n_st = p2->ne[3];
    if (p2->data != gr->data || p2->ne[0] != n_kv || p2->ne[2] != H || n_tq*n_st != T ||
        p2->nb[0] != (size_t) H*f || p2->nb[1] != (size_t) (H*n_kv)*f || p2->nb[2] != f || p2->nb[3] != (size_t) (H*n_kv*n_tq)*f ||
        !ggml_is_contiguous(c2) || !ggml_are_same_shape(c2, p2)) {
        return -1;
    }
    // the mask, optionally cast to f32 first
    const ggml_tensor * mask = nullptr;
    const ggml_tensor * add  = nullptr;
    const ggml_tensor * cast = nullptr;
    if (n[4]->op == GGML_OP_CPY && n[4]->type == GGML_TYPE_F32 && n[4]->src[0]->type == GGML_TYPE_F16 &&
            n[4]->src[1] == n[4] && n[4]->view_src == nullptr) {
        cast = n[4];
        last = ggml_cuda_collect_compute_nodes(cgraph, i, 6, n);
        if (last < 0) {
            return -1;
        }
        add = n[5];
        if (add->op != GGML_OP_ADD || add->src[1] != cast || !ggml_are_same_shape(cast, cast->src[0]) || !ggml_is_contiguous(cast)) {
            return -1;
        }
        mask = cast->src[0];
    } else {
        add = n[4];
        if (add->op != GGML_OP_ADD || add->src[1]->type != GGML_TYPE_F32) {
            return -1;
        }
        mask = add->src[1];
    }
    if (add->src[0] != c2 || add->type != GGML_TYPE_F32 || !ggml_are_same_shape(add, c2) || !ggml_is_contiguous(add) ||
        mask->ne[0] != n_kv || mask->ne[2] != 1 || n_tq % mask->ne[1] != 0 || n_st % mask->ne[3] != 0 ||
        mask->nb[0] != ggml_type_size(mask->type)) {
        return -1;
    }
    const ggml_tensor * out = add;
    // an optional cast of the sum to f16
    {
        const ggml_tensor * m[1];
        const int idx = ggml_cuda_collect_compute_nodes(cgraph, last + 1, 1, m);
        if (idx > 0 && m[0]->op == GGML_OP_CPY && m[0]->src[0] == add && m[0]->src[1] == m[0] &&
                m[0]->view_src == nullptr && m[0]->type == GGML_TYPE_F16 &&
                ggml_are_same_shape(m[0], add) && ggml_is_contiguous(m[0]) &&
                ggml_cuda_tensor_use_count(cgraph, add) == 1 && !(add->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            out  = m[0];
            last = idx;
        }
    }
    for (const ggml_tensor * t : { sub, c1, gr, c2, cast }) {
        // a cast's CPY lists itself as src[1], which counts as one more use
        const int uses = t && t->op == GGML_OP_CPY && t->src[1] == t ? 2 : 1;
        if (t && (ggml_cuda_tensor_use_count(cgraph, t) != uses || (t->flags & GGML_TENSOR_FLAG_OUTPUT))) {
            return -1;
        }
    }
    // every thread gathers from the table: an output that overlaps an input goes through scratch (a.via_scratch)
    auto overlap = [](const ggml_tensor * x, const ggml_tensor * y) {
        const char * x0 = (const char *) x->data; const char * x1 = x0 + ggml_nbytes(x);
        const char * y0 = (const char *) y->data; const char * y1 = y0 + ggml_nbytes(y);
        return x0 < y1 && y0 < x1;
    };
    // the overlap of a view is checked over its strided extent
    auto extent_overlap = [](const ggml_tensor * x, const ggml_tensor * y) {
        size_t ex = ggml_type_size(y->type);
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            ex += (y->ne[d] - 1)*y->nb[d];
        }
        const char * x0 = (const char *) x->data; const char * x1 = x0 + ggml_nbytes(x);
        const char * y0 = (const char *) y->data; const char * y1 = y0 + ex;
        return x0 < y1 && y0 < x1;
    };
    a.via_scratch = false;
    const ggml_tensor * ins[4] = { table_src ? table_src : tbl, sink, pos, mask };
    size_t in_bytes = 0;
    for (int q = 0; q < 4; ++q) {
        a.in_scratch[q] = extent_overlap(out, ins[q]);
        in_bytes += a.in_scratch[q] ? ggml_nbytes(ins[q]) : 0;
    }
    // stage the inputs when that moves less data than staging the output
    if (in_bytes > ggml_nbytes(out)) {
        a.via_scratch = true;
        for (int q = 0; q < 4; ++q) {
            a.in_scratch[q] = false;
        }
    }
    a.table = tbl;
    a.sink  = sink;
    a.pos   = pos;
    a.mask  = mask;
    a.dst   = (ggml_tensor *) out;
    // the zero sinks of the attention that follows (a FILL of a fresh f32 tensor)
    {
        const ggml_tensor * m[1];
        const int idx = ggml_cuda_collect_compute_nodes(cgraph, last + 1, 1, m);
        const ggml_tensor * fl = idx > 0 ? m[0] : nullptr;
        if (fl && fl->op == GGML_OP_FILL && fl->type == GGML_TYPE_F32 && ggml_is_contiguous(fl) && !fl->view_src &&
                ggml_nelements(fl) <= ggml_nelements(out)) {
            bool clash = false;
            for (const ggml_tensor * in : { ins[0], sink, pos, mask, (const ggml_tensor *) out }) {
                clash = clash || overlap(fl, in);
            }
            clash = clash || a.via_scratch || a.in_scratch[0] || a.in_scratch[1] || a.in_scratch[2] || a.in_scratch[3];
            if (!clash) {
                a.fill     = (float *) fl->data;
                a.n_fill   = ggml_nelements(fl);
                a.fill_val = ggml_get_op_params_f32(fl, 0);
                last = idx;
            }
        }
    }
    return last;
}

// a model weight: never written or reused by the graph
static bool ggml_cuda_is_weight(const ggml_tensor * t) {
    return t->op == GGML_OP_NONE && t->view_src == nullptr && t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

// the table shapes the fold was checked bit for bit against rocBLAS on (gfx1030: sequential fma over k): Inkling-2's
// 1025 distances and 24 heads, up to 2048 tokens. Other shapes may get another rocBLAS kernel and summation order.
#define GGML_CUDA_REL_BIAS_GEMM_N_DIST 1025
#define GGML_CUDA_REL_BIAS_GEMM_N_HEAD 24
#define GGML_CUDA_REL_BIAS_GEMM_MAX_T  2048

// PAD(w, one zero row at the end of dim 1) -> MUL_MAT(pad, r) = the rel bias table, read only by the rel bias
// chain at i + 2 (ggml_cuda_match_rel_bias). Structural checks only, independent of the batch: the reorder of
// ggml_cuda_rel_bias_gemm_reorder uses it before allocation, the token count is checked at fusion time.
// The fold reproduces the rocBLAS F32 GEMM, so only where the MUL_MAT takes it on RDNA2.
static bool ggml_cuda_match_rel_bias_gemm(const ggml_cgraph * cgraph, const int i, const int cc, const int warp_size) {
    if (i + 2 >= cgraph->n_nodes || !GGML_CUDA_CC_IS_RDNA2(cc)) {
        return false;
    }
    const ggml_tensor * pad = cgraph->nodes[i];
    const ggml_tensor * mm  = cgraph->nodes[i + 1];
    if (pad->op != GGML_OP_PAD || mm->op != GGML_OP_MUL_MAT || mm->src[0] != pad) {
        return false;
    }
    const ggml_tensor * w = pad->src[0];
    const ggml_tensor * r = mm->src[1];
    const int32_t * pp = (const int32_t *) pad->op_params;
    const int64_t K = GGML_CUDA_REL_BIAS_GEMM_K;
    if (pp[0] != 0 || pp[1] != 0 || pp[2] != 0 || pp[3] != 1 || pp[4] != 0 || pp[5] != 0 || pp[6] != 0 || pp[7] != 0 || pp[8] != 0 ||
            w->type != GGML_TYPE_F32 || pad->type != GGML_TYPE_F32 || r->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 ||
            w->ne[0] != K || w->nb[0] != sizeof(float) || w->ne[2] != 1 || w->ne[3] != 1 || !ggml_cuda_is_weight(w) ||
            w->ne[1] + 1 != GGML_CUDA_REL_BIAS_GEMM_N_DIST || r->ne[1] != GGML_CUDA_REL_BIAS_GEMM_N_HEAD ||
            r->ne[0] != K || r->nb[0] != sizeof(float) || r->ne[3] != 1 ||
            mm->ne[0] != w->ne[1] + 1 || mm->ne[1] != r->ne[1] || mm->ne[2] != r->ne[2] || mm->ne[3] != 1 || !ggml_is_contiguous(mm)) {
        return false;
    }
    if (ggml_cuda_tensor_use_count(cgraph, pad) != 1 || ggml_cuda_tensor_use_count(cgraph, mm) != 1 ||
            (pad->flags & GGML_TENSOR_FLAG_OUTPUT) || (mm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    // cuBLAS in F32 only: GGML_CUDA_CUBLAS_COMPUTE_TYPE can force an F32 src0 to F16/BF16 compute
    static const bool cublas_f32 = [] {
        const char * env = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
        if (env == nullptr) {
            return true;
        }
        std::string v = env;
        for (char & c : v) {
            c = std::tolower(c);
        }
        return v == "f32" || v == "fp32" || v == "auto";
    }();
    if (!cublas_f32) {
        return false;
    }
    // the dispatch of ggml_cuda_mul_mat for F32 src0: MMVF, MMF or cuBLAS (the quantized paths do not apply)
    if (ggml_cuda_op_mul_mat_use_fwht(mm) || ggml_cuda_should_use_mmvf(pad, cc, warp_size, r->ne[1]) ||
            ggml_cuda_should_use_mmf(pad->type, cc, warp_size, pad->ne, pad->nb, r->ne[1], /*mul_mat_id =*/ false)) {
        return false;
    }
    const ggml_tensor * sub = cgraph->nodes[i + 2];
    return sub->op == GGML_OP_SUB && sub->src[0] == mm;
}

// Moves the PAD and MUL_MAT of a rel bias table (ggml_cuda_match_rel_bias_gemm) right before its SUB, so that the
// fold can take them with the rel bias chain. Both read only a weight and a tensor computed before the MUL_MAT,
// and each has one consumer, the next of the two. Done before allocation; the order does not depend on the batch.
static void ggml_cuda_rel_bias_gemm_reorder(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params,
        const int cc, const int warp_size) {
    constexpr int window = 64;
    if (!GGML_CUDA_CC_IS_RDNA2(cc)) {
        return;
    }
    for (int j = 2; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * sub = cgraph->nodes[j];
        if (sub->op != GGML_OP_SUB || sub->src[0]->op != GGML_OP_MUL_MAT || sub->src[0]->src[0]->op != GGML_OP_PAD) {
            continue;
        }
        const ggml_tensor * mm  = sub->src[0];
        const ggml_tensor * pad = mm->src[0];
        if (ggml_cuda_tensor_use_count(cgraph, pad) != 1 || ggml_cuda_tensor_use_count(cgraph, mm) != 1) {
            continue;
        }
        int im = -1;
        int ip = -1;
        for (int k = j - 1; k >= 0 && k >= j - window; --k) {
            if (cgraph->nodes[k] == mm) {
                im = k;
            } else if (cgraph->nodes[k] == pad) {
                ip = k;
                break;
            }
        }
        if (ip < 0 || im < 0 || ip > im) {
            continue;
        }
        // nothing the moved nodes are taken past may write into what they read: r for the MUL_MAT (moved past
        // ]im, j[), w for the PAD (moved past ]ip, j[)
        const ggml_tensor * r_base = mm->src[1]->view_src ? mm->src[1]->view_src : mm->src[1];
        const ggml_tensor * w_base = pad->src[0]->view_src ? pad->src[0]->view_src : pad->src[0];
        bool clash = false;
        for (int k = ip + 1; k < j && !clash; ++k) {
            const ggml_tensor * t = cgraph->nodes[k];
            const ggml_tensor * t_base = t->view_src ? t->view_src : t;
            const bool is_view = t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE ||
                t->op == GGML_OP_TRANSPOSE;
            clash = !is_view && ((k > im && t_base == r_base) || (t != mm && t_base == w_base));
        }
        if (clash) {
            continue;
        }
        std::rotate(cgraph->nodes + im, cgraph->nodes + im + 1, cgraph->nodes + j);     // mm at j - 1
        std::rotate(cgraph->nodes + ip, cgraph->nodes + ip + 1, cgraph->nodes + j - 1); // pad at j - 2
        // the fold reads r until its output is written
        ggml_cuda_rel_bias_args a;
        if (ggml_cuda_match_rel_bias_gemm(cgraph, j - 2, cc, warp_size) && ggml_cuda_match_rel_bias(cgraph, j, a) > 0) {
            params->add_alloc_dep(params->user_data, mm->src[1], a.dst);
        }
    }
}

// REPEAT of a per-expert scale and the GET_ROWS of it by the expert ids, read only by the MoE weighted reduction
// that follows: the reduction gathers scale[ids] itself. scale and ids are set on a match.
static bool ggml_cuda_match_moe_scale_gather(const ggml_cgraph * cgraph, const int i, ggml_cuda_moe_weighted_reduction_match & match,
        const ggml_tensor *& scale, const ggml_tensor *& ids) {
    if (i + 2 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * rep = cgraph->nodes[i];
    const ggml_tensor * gr  = cgraph->nodes[i + 1];
    if (rep->op != GGML_OP_REPEAT || gr->op != GGML_OP_GET_ROWS || gr->src[0] != rep ||
            !(rep->flags & GGML_TENSOR_FLAG_COMPUTE) || !(gr->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        return false;
    }
    const ggml_tensor * src = rep->src[0];
    const ggml_tensor * idx = gr->src[1];
    if (src->type != GGML_TYPE_F32 || rep->type != GGML_TYPE_F32 || gr->type != GGML_TYPE_F32 || idx->type != GGML_TYPE_I32 ||
            !ggml_is_contiguous(src) || !ggml_is_contiguous(gr) || idx->nb[0] != sizeof(int32_t) ||
            src->ne[0] != 1 || src->ne[2] != 1 || src->ne[3] != 1 ||
            rep->ne[0] != 1 || rep->ne[1] != src->ne[1] || rep->ne[3] != 1 ||
            idx->ne[1] != rep->ne[2] || idx->ne[2] != 1 || idx->ne[3] != 1 ||
            gr->ne[0] != 1 || gr->ne[1] != idx->ne[0] || gr->ne[2] != idx->ne[1] || gr->ne[3] != 1) {
        return false;
    }
    if (ggml_cuda_tensor_use_count(cgraph, rep) != 1 || ggml_cuda_tensor_use_count(cgraph, gr) != 1 ||
            (rep->flags & GGML_TENSOR_FLAG_OUTPUT) || (gr->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    if (!ggml_cuda_match_moe_weighted_reduction(cgraph, i + 2, match) || match.expert_scale != gr) {
        return false;
    }
    scale = src;
    ids   = idx;
    return true;
}

struct ggml_cuda_dflash2_conv_match {
    const ggml_tensor * hidden     = nullptr;
    const ggml_tensor * dynamic    = nullptr;
    const ggml_tensor * base       = nullptr;
    ggml_tensor       * dst        = nullptr;
    int64_t             block_size = 0;
    int64_t             group_size = 0;
    int                 side       = 0;
};

static bool ggml_cuda_dflash2_ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a->data);
    const uintptr_t a1 = a0 + ggml_nbytes(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b->data);
    const uintptr_t b1 = b0 + ggml_nbytes(b);
    return a0 < b1 && b0 < a1;
}

// Match the 20-node kernel_size=2 subgraph emitted by llama_model_dflash::build_dflash2_conv
// starting at coeff_all = ggml_cont(coeffs_side) and ending at result = ggml_add(term0, term1).
static bool ggml_cuda_match_dflash2_conv(const ggml_cgraph * cgraph, const int i, ggml_cuda_dflash2_conv_match & m) {
    static const bool off = getenv("GGML_CUDA_NO_DFLASH2_CONV_FUSION") != nullptr;
    if (off || ggml_cuda_fusion_disabled() || i + 19 >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor * const * n = cgraph->nodes + i;
    if (n[0]->op  != GGML_OP_CONT    || n[1]->op  != GGML_OP_RESHAPE || n[2]->op  != GGML_OP_REPEAT ||
        n[3]->op  != GGML_OP_VIEW    || n[4]->op  != GGML_OP_RESHAPE || n[5]->op  != GGML_OP_ADD    ||
        n[6]->op  != GGML_OP_VIEW    || n[7]->op  != GGML_OP_CONT    || n[8]->op  != GGML_OP_RESHAPE||
        n[9]->op  != GGML_OP_RESHAPE || n[10]->op != GGML_OP_RESHAPE || n[11]->op != GGML_OP_MUL    ||
        n[12]->op != GGML_OP_VIEW    || n[13]->op != GGML_OP_CONT    || n[14]->op != GGML_OP_RESHAPE||
        n[15]->op != GGML_OP_VIEW    || n[16]->op != GGML_OP_PAD     || n[17]->op != GGML_OP_RESHAPE||
        n[18]->op != GGML_OP_MUL     || n[19]->op != GGML_OP_ADD) {
        return false;
    }

    const ggml_tensor * coeffs_side = n[0]->src[0];
    if (!coeffs_side || coeffs_side->op != GGML_OP_VIEW || !coeffs_side->src[0]) {
        return false;
    }
    const ggml_tensor * coeffs = coeffs_side->src[0];
    if (coeffs->op != GGML_OP_RESHAPE || !coeffs->src[0]) {
        return false;
    }
    const ggml_tensor * dynamic = coeffs->src[0];
    const ggml_tensor * base    = n[3]->src[0];
    const ggml_tensor * hidden  = n[9]->src[0];
    ggml_tensor *       dst     = n[19];
    if (!dynamic || !base || !hidden) {
        return false;
    }

    // Verify F32 contiguous inputs/output and kernel_size == 2 shapes
    if (dynamic->type != GGML_TYPE_F32 || base->type != GGML_TYPE_F32 ||
        hidden->type  != GGML_TYPE_F32 || dst->type  != GGML_TYPE_F32 ||
        !ggml_is_contiguous(dynamic) || !ggml_is_contiguous(base) ||
        !ggml_is_contiguous(hidden)  || !ggml_is_contiguous(dst)) {
        return false;
    }

    const int64_t n_groups    = coeffs->ne[0];
    const int64_t n_tokens    = coeffs->ne[3];
    const int64_t group_size  = n[2]->ne[0];
    const int64_t hidden_size = n_groups * group_size;
    const int64_t block_size  = n[9]->ne[1];
    const int64_t n_blocks    = n[9]->ne[2];
    if (n_groups <= 0 || group_size <= 0 || block_size < 2 || n_blocks <= 0 ||
        block_size * n_blocks != n_tokens ||
        coeffs->ne[1] != 2 || coeffs->ne[2] != 2 ||
        dynamic->ne[0] != 4 * n_groups || dynamic->ne[1] != n_tokens || dynamic->ne[2] != 1 || dynamic->ne[3] != 1 ||
        base->ne[0] != hidden_size || base->ne[1] != 2 || base->ne[2] != 2 || base->ne[3] != 1 ||
        hidden->ne[0] != hidden_size || hidden->ne[1] != n_tokens || hidden->ne[2] != 1 || hidden->ne[3] != 1 ||
        dst->ne[0] != hidden_size || dst->ne[1] != n_tokens || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }

    // Check coeffs_side view geometry and deduce side in {0, 1} (using relative view_offs)
    if (coeffs_side->type != GGML_TYPE_F32 || coeffs_side->nb[0] != sizeof(float) ||
        coeffs_side->ne[0] != n_groups || coeffs_side->ne[1] != 2 || coeffs_side->ne[2] != n_tokens || coeffs_side->ne[3] != 1 ||
        coeffs_side->nb[1] != coeffs->nb[1] || coeffs_side->nb[2] != coeffs->nb[3] ||
        coeffs_side->view_offs < coeffs->view_offs) {
        return false;
    }
    const size_t coeffs_rel_offs = coeffs_side->view_offs - coeffs->view_offs;
    int side = -1;
    if (coeffs_rel_offs == 0) {
        side = 0;
    } else if (coeffs_rel_offs == coeffs->nb[2]) {
        side = 1;
    } else {
        return false;
    }

    // Verify internal dataflow wiring and F32 types on intermediates
    for (int k = 0; k < 19; ++k) {
        if (n[k]->type != GGML_TYPE_F32) {
            return false;
        }
    }
    if (n[1]->src[0] != n[0] || n[2]->src[0] != n[1] ||
        n[1]->ne[0] != 1 || n[1]->ne[1] != n_groups || n[1]->ne[2] != 2 || n[1]->ne[3] != n_tokens ||
        n[2]->ne[1] != n_groups || n[2]->ne[2] != 2 || n[2]->ne[3] != n_tokens) {
        return false;
    }
    if (n[3]->nb[0] != sizeof(float) || n[3]->ne[0] != hidden_size * 2 ||
        n[3]->view_offs < base->view_offs || (n[3]->view_offs - base->view_offs) != (size_t) side * base->nb[2] ||
        n[4]->src[0] != n[3] || n[4]->ne[0] != group_size || n[4]->ne[1] != n_groups || n[4]->ne[2] != 2 || n[4]->ne[3] != 1 ||
        n[5]->src[0] != n[2] || n[5]->src[1] != n[4]) {
        return false;
    }
    if (n[6]->src[0] != n[5] || n[6]->nb[0] != sizeof(float) ||
        n[6]->view_offs != n[5]->view_offs ||
        n[6]->ne[0] != group_size || n[6]->ne[1] != n_groups || n[6]->ne[2] != 1 || n[6]->ne[3] != n_tokens ||
        n[6]->nb[1] != n[5]->nb[1] || n[6]->nb[2] != n[5]->nb[2] || n[6]->nb[3] != n[5]->nb[3] ||
        n[7]->src[0] != n[6] || n[8]->src[0] != n[7] ||
        n[8]->ne[0] != hidden_size || n[8]->ne[1] != n_tokens) {
        return false;
    }
    if (n[9]->ne[0] != hidden_size || n[9]->ne[3] != 1 ||
        n[10]->src[0] != n[9] || n[10]->ne[0] != hidden_size || n[10]->ne[1] != n_tokens ||
        n[11]->src[0] != n[8] || n[11]->src[1] != n[10]) {
        return false;
    }
    if (n[12]->src[0] != n[5] || n[12]->nb[0] != sizeof(float) ||
        n[12]->view_offs < n[5]->view_offs || (n[12]->view_offs - n[5]->view_offs) != n[5]->nb[2] ||
        n[12]->ne[0] != group_size || n[12]->ne[1] != n_groups || n[12]->ne[2] != 1 || n[12]->ne[3] != n_tokens ||
        n[12]->nb[1] != n[5]->nb[1] || n[12]->nb[2] != n[5]->nb[2] || n[12]->nb[3] != n[5]->nb[3] ||
        n[13]->src[0] != n[12] || n[14]->src[0] != n[13] ||
        n[14]->ne[0] != hidden_size || n[14]->ne[1] != n_tokens) {
        return false;
    }
    if (n[15]->src[0] != n[9] || n[15]->nb[0] != sizeof(float) ||
        n[15]->view_offs != n[9]->view_offs ||
        n[15]->ne[0] != hidden_size || n[15]->ne[1] != block_size - 1 || n[15]->ne[2] != n_blocks || n[15]->ne[3] != 1 ||
        n[15]->nb[1] != n[9]->nb[1] || n[15]->nb[2] != n[9]->nb[2] ||
        n[16]->src[0] != n[15] ||
        ggml_get_op_params_i32(n[16], 0) != 0 || ggml_get_op_params_i32(n[16], 1) != 0 ||
        ggml_get_op_params_i32(n[16], 2) != 1 || ggml_get_op_params_i32(n[16], 3) != 0 ||
        ggml_get_op_params_i32(n[16], 4) != 0 || ggml_get_op_params_i32(n[16], 5) != 0 ||
        ggml_get_op_params_i32(n[16], 6) != 0 || ggml_get_op_params_i32(n[16], 7) != 0 ||
        ggml_get_op_params_i32(n[16], 8) != 0 ||
        n[17]->src[0] != n[16] || n[17]->ne[0] != hidden_size || n[17]->ne[1] != n_tokens ||
        n[18]->src[0] != n[14] || n[18]->src[1] != n[17] ||
        n[19]->src[0] != n[11] || n[19]->src[1] != n[18]) {
        return false;
    }

    // Ensure no intermediate is a graph output or read outside this subgraph
    if ((coeffs_side->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_cuda_tensor_use_count(cgraph, coeffs_side) != 1 ||
        (coeffs->flags      & GGML_TENSOR_FLAG_OUTPUT) || ggml_cuda_tensor_use_count(cgraph, coeffs)      != 1) {
        return false;
    }
    for (int k = 0; k < 19; ++k) {
        const int expected_uses = (k == 5 || k == 9) ? 2 : 1;
        if ((n[k]->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_cuda_tensor_use_count(cgraph, n[k]) != expected_uses) {
            return false;
        }
    }

    m.hidden     = hidden;
    m.dynamic    = dynamic;
    m.base       = base;
    m.dst        = dst;
    m.block_size = block_size;
    m.group_size = group_size;
    m.side       = side;
    return true;
}

// CONT(strided F32 view) -> RMS_NORM -> MUL, the CONT read only by the norm, the norm taking the same vector-path
// decision on the view as on the CONT. Structural except for the alignment, which is the same for every batch size.
static bool ggml_cuda_match_cont_rms_norm_mul(const ggml_cgraph * cgraph, const int i) {
    static const bool off = getenv("GGML_CUDA_NO_CONT_RMS_NORM_FUSION") != nullptr;
    if (off || ggml_cuda_fusion_disabled() || i + 2 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * cont = cgraph->nodes[i];
    const ggml_tensor * rms  = cgraph->nodes[i + 1];
    if (cont->op != GGML_OP_CONT || rms->op != GGML_OP_RMS_NORM || rms->src[0] != cont ||
            !ggml_cuda_can_fuse(cgraph, i + 1, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        return false;
    }
    const ggml_tensor * x = cont->src[0];
    return cont->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) &&
        ggml_are_same_shape(x, cont) && ggml_is_contiguous(cont) &&
        ggml_cuda_tensor_use_count(cgraph, cont) == 1 && !(cont->flags & GGML_TENSOR_FLAG_OUTPUT) &&
        ggml_cuda_is_aligned(x, 16) == ggml_cuda_is_aligned(cont, 16);
}

// the static short convolution at j (ggml_cuda_match_ssm_conv_resid, then the optional post ADD) that a fold
// reading the CONCAT's sources a and b can replace: the output index, or -1
static int ggml_cuda_conv_fold_match(const ggml_cgraph * cgraph, const int j, const ggml_tensor * a, const ggml_tensor * b,
        const ggml_tensor * st, const ggml_tensor ** res, const ggml_tensor ** res2, int * l_scale) {
    static const bool resid_off    = getenv("GGML_CUDA_NO_SSM_CONV_RESID_FUSION") != nullptr;
    static const bool post_add_off = getenv("GGML_CUDA_NO_CONV_POST_ADD_FUSION") != nullptr;
    const ggml_tensor * conv = cgraph->nodes[j];
    const ggml_tensor * w    = conv->src[1];
    const int64_t nch = conv->ne[0];
    const int64_t n_t = conv->ne[1];
    if (resid_off || conv->op != GGML_OP_SSM_CONV || w->ne[0] != 4 || n_t > 32 || nch % 128 != 0 || nch > INT32_MAX ||
            w->type != GGML_TYPE_F32 || w->nb[0] != sizeof(float) || w->nb[1] != 4*sizeof(float) || !ggml_cuda_is_aligned(w, 16)) {
        return -1;
    }
    // a: 3 contiguous history columns per channel; b: any strides; the state: 3 columns per channel, per sequence
    if (a->ne[0] != 3 || a->ne[1] != nch || a->nb[0] != sizeof(float) || a->nb[1] != 3*sizeof(float) || a->nb[2] % sizeof(float) != 0 ||
            b->ne[0] != n_t || b->ne[1] != nch || b->nb[0] % sizeof(float) != 0 || b->nb[1] % sizeof(float) != 0 ||
            b->nb[2] % sizeof(float) != 0 || st->type != GGML_TYPE_F32 || st->nb[0] != sizeof(float) ||
            ggml_nelements(st) != 3*nch*conv->ne[2] || st->ne[0] % (3*nch) != 0 || st->ne[2] != 1 || st->ne[3] != 1 ||
            (st->ne[1] > 1 && st->ne[0] != 3*nch) || st->nb[1] % sizeof(float) != 0) {
        return -1;
    }
    const int l = ggml_cuda_match_ssm_conv_resid(cgraph, j, res);
    if (l < 0) {
        return -1;
    }
    *l_scale = l;
    const int l2 = post_add_off ? -1 : ggml_cuda_match_conv_post_add(cgraph, l, conv->src[0], w, nullptr, *res, res2);
    if (l2 < 0) {
        *res2 = nullptr;
    }
    const ggml_tensor * out = cgraph->nodes[l2 > 0 ? l2 : l];
    // the state is written while the rest is read, the output while a and b are read
    for (const ggml_tensor * t : { a, b, w, *res, *res2, out }) {
        if (t && ggml_cuda_tensors_overlap(st, t)) {
            return -1;
        }
    }
    if (ggml_cuda_tensors_overlap(out, a) || ggml_cuda_tensors_overlap(out, b)) {
        return -1;
    }
    return l2 > 0 ? l2 : l;
}

// Defers the conv_store matched at [.., last] (args) to the static short convolution that reads its CONCAT, when it
// can take it over and nothing in between needs the CONCAT or the state; a and b stay allocated until that conv
// (graph_optimize). The conv runs the fold (ggml_cuda_try_conv_fold) or, failing that, the conv_store first.
static bool ggml_cuda_defer_conv_store(ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph, const int last,
        const ggml_cuda_conv_store_args & args) {
    static const bool off = getenv("GGML_CUDA_NO_CONV_STORE_FOLD") != nullptr;
    constexpr int window = 64;
    const ggml_tensor * cat  = args.cat;
    const ggml_tensor * last_cols = args.state->src[0]; // the copied view of cat, which then is never written
    if (off || !ctx->stream_context().concurrent_events.empty() || ggml_cuda_tensor_use_count(cgraph, cat) != 2 ||
            (cat->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_cuda_tensor_use_count(cgraph, last_cols) != 1 ||
            (last_cols->flags & GGML_TENSOR_FLAG_OUTPUT) || ctx->conv_store_pending.size() >= 8) {
        return false;
    }
    const auto base = [](const ggml_tensor * t) { return t->view_src ? t->view_src : t; };
    const ggml_tensor * st = args.state;
    for (int k = last + 1; k < cgraph->n_nodes && k <= last + window; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        if (t->op == GGML_OP_NONE) {
            continue;
        }
        if (t->op == GGML_OP_SSM_CONV && t->src[0] == cat) {
            if (!(t->flags & GGML_TENSOR_FLAG_COMPUTE)) {
                return false;
            }
            const ggml_tensor * res  = nullptr;
            const ggml_tensor * res2 = nullptr;
            int l_scale = -1;
            // the last d_conv - 1 columns of the CONCAT go to the state
            if (args.col0 != t->ne[1] || args.n_cols != 3 ||
                    ggml_cuda_conv_fold_match(cgraph, k, args.a, args.b, st, &res, &res2, &l_scale) < 0) {
                return false;
            }
            ctx->conv_store_pending.push_back({ t, args.a, args.b, args.cat, args.state, args.col0, args.n_cols });
            return true;
        }
        // nothing in between may read the state or write into a, b or the state
        for (int q = 0; q < GGML_MAX_SRC; ++q) {
            if (t->src[q] && base(t->src[q]) == base(st)) {
                return false;
            }
        }
        if (!ggml_cuda_is_view_op(t->op) && (base(t) == base(args.a) || base(t) == base(args.b) || base(t) == base(st) ||
                ggml_cuda_tensors_overlap(t, args.a) || ggml_cuda_tensors_overlap(t, args.b) || ggml_cuda_tensors_overlap(t, st))) {
            return false;
        }
    }
    return false;
}

// the fold of the conv_store deferred to the SSM_CONV at i (ggml_cuda_op_ssm_conv_fold): the index of its last node,
// or -1 (nothing deferred, or the fused conv does not apply now)
static int ggml_cuda_try_conv_fold(ggml_backend_cuda_context * ctx, const ggml_cgraph * cgraph, const int i) {
    auto & pend = ctx->conv_store_pending;
    const ggml_tensor * conv = cgraph->nodes[i];
    auto it = std::find_if(pend.begin(), pend.end(), [&](const auto & p) { return p.conv == conv; });
    if (it == pend.end()) {
        return -1;
    }
    const ggml_tensor * res  = nullptr;
    const ggml_tensor * res2 = nullptr;
    int l_scale = -1;
    const int last = ggml_cuda_conv_fold_match(cgraph, i, it->a, it->b, it->state, &res, &res2, &l_scale);
    if (last < 0) {
        return -1;
    }
    const ggml_tensor * scl = cgraph->nodes[l_scale];
    const ggml_tensor * a = it->a;
    const ggml_tensor * b = it->b;
    const ggml_tensor * st = it->state;
    ggml_cuda_ssm_conv_fold_args p;
    p.a     = (const float *) a->data;
    p.b     = (const float *) b->data;
    p.w     = (const float *) conv->src[1]->data;
    p.res   = (const float *) res->data;
    p.res2  = res2 ? (const float *) res2->data : nullptr;
    p.dst   = (float *) cgraph->nodes[last]->data;
    p.st    = (float *) st->data;
    p.a_s1  = (int) (a->nb[1] / sizeof(float));
    p.a_s2  = (int) (a->nb[2] / sizeof(float));
    p.b_s0  = (int) (b->nb[0] / sizeof(float));
    p.b_s1  = (int) (b->nb[1] / sizeof(float));
    p.b_s2  = (int) (b->nb[2] / sizeof(float));
    p.w_s1  = 4;
    p.st_s  = st->ne[1] > 1 ? (int) (st->nb[1] / sizeof(float)) : (int) (3*conv->ne[0]);
    p.nch   = (int) conv->ne[0];
    p.n_t   = (int) conv->ne[1];
    p.n_s   = (int) conv->ne[2];
    p.scale = ggml_get_op_params_f32(scl, 0);
    p.bias  = ggml_get_op_params_f32(scl, 1);
    pend.erase(it);
    ggml_cuda_op_ssm_conv_fold(*ctx, p);
    return last;
}

// runs the conv_store deferred to conv, if any (before anything reads the CONCAT)
static void ggml_cuda_flush_conv_store(ggml_backend_cuda_context * ctx, const ggml_tensor * conv) {
    auto & pend = ctx->conv_store_pending;
    auto it = std::find_if(pend.begin(), pend.end(), [&](const auto & p) { return p.conv == conv; });
    if (it == pend.end()) {
        return;
    }
    ggml_cuda_conv_store_args args;
    args.a      = it->a;
    args.b      = it->b;
    args.cat    = it->cat;
    args.state  = it->state;
    args.col0   = it->col0;
    args.n_cols = it->n_cols;
    pend.erase(it);
    ggml_cuda_op_conv_store(*ctx, args);
}

// Whether a fusion could start at matvec j: its next compute node reads it and is of a kind that the fusions
// starting at a matvec take (MUL is left out, the matvec + MUL scale fusion is NVFP4 only).
static bool ggml_cuda_mmvq_multi_fusable_consumer(const ggml_cgraph * cgraph, const int j) {
    const ggml_tensor * mm = cgraph->nodes[j];
    for (int k = j + 1; k < cgraph->n_nodes; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        if (ggml_cuda_is_view_or_noop(t) || (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        switch (t->op) {
            case GGML_OP_ADD: case GGML_OP_ADD_ID: case GGML_OP_SCALE: case GGML_OP_GLU:
            case GGML_OP_MUL_MAT: case GGML_OP_MUL_MAT_ID: case GGML_OP_CONCAT:
                break;
            default:
                return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            for (const ggml_tensor * src = t->src[s]; src != nullptr; src = src->view_src) {
                if (src == mm) {
                    return true;
                }
            }
        }
        return false;
    }
    return false;
}

// The later Q8_0 matvecs (up to 3, within a window) that read the activation of matvec i and that
// ggml_cuda_mul_mat_vec_q_multi may run with it; structural only (independent of the token count).
static int ggml_cuda_mmvq_multi_candidates(const ggml_cgraph * cgraph, const int i, int * js) {
    constexpr int window = 96;
    const ggml_tensor * a = cgraph->nodes[i];
    if (!ggml_cuda_mmvq_multi_group(a)) {
        return 0;
    }
    const ggml_tensor * x_base = a->src[1]->view_src ? a->src[1]->view_src : a->src[1];
    int n = 0;
    for (int j = i + 1; j < cgraph->n_nodes && j <= i + window && n < 3; ++j) {
        const ggml_tensor * b = cgraph->nodes[j];
        const ggml_tensor * b_base = b->view_src ? b->view_src : b;
        if (b_base == x_base && !ggml_cuda_is_view_or_noop(b)) {
            break; // writes the activation
        }
        if (b->src[1] != a->src[1] || (b->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || !ggml_cuda_mmvq_multi_group(b) ||
                b->src[0]->ne[0] != a->src[0]->ne[0] || ggml_cuda_mmvq_multi_fusable_consumer(cgraph, j)) {
            continue;
        }
        js[n++] = j;
    }
    return n;
}

static int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, bool is_concurrent_event_active) {

    ggml_tensor * node = cgraph->nodes[i];

    if (ggml_cuda_fusion_off_at(node)) {
        if (node->op == GGML_OP_SSM_CONV) {
            ggml_cuda_flush_conv_store(cuda_ctx, node);
        }
        return 0;
    }

    const bool no_concurrent = !is_concurrent_event_active;

    if (no_concurrent && node->op == GGML_OP_CONCAT) {
        const int n = ggml_cuda_try_conv_step_fusion(*cuda_ctx, cgraph, i);
        if (n >= 0) {
            return n;
        }
    }

    if (no_concurrent && node->op == GGML_OP_GET_ROWS) {
        static const bool no_qsa_pool = getenv("GGML_CUDA_NO_QSA_POOL") != nullptr;
        ggml_cuda_qsa_pool_match m;
        if (!no_qsa_pool && ggml_cuda_info().devices[cuda_ctx->device].warp_size == 64 &&
                ggml_cuda_match_qsa_pool(cgraph, i, m)) {
            const int out_idx = i + m.n_nodes - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, m.n_nodes, &out_idx, 1)) {
                ggml_cuda_op_qsa_pool_norm_rope(*cuda_ctx, node, m.r, m.scale, m.rms_norm, m.mul, m.rope);
                return m.n_nodes - 1;
            }
        }
    }

    if (no_concurrent && node->op == GGML_OP_MUL_MAT && node->src[0]->type == GGML_TYPE_F32 && node->src[0]->ne[0] == 128) {
        static const bool no_qsa_score = getenv("GGML_CUDA_NO_QSA_SCORE") != nullptr;
        ggml_cuda_qsa_score_match m;
        if (!no_qsa_score && ggml_cuda_info().devices[cuda_ctx->device].warp_size == 64 &&
                ggml_cuda_match_qsa_score(cgraph, i, m)) {
            const int out_idx = i + m.n_nodes - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, m.n_nodes, &out_idx, 1)) {
                // the cast is placed after MUL_MAT, when the keys and the query are already dead, so its
                // buffer may sit on top of them: never run it ahead of the kernel that reads them.
                // ggml_cast sets cpy->src[1] == cpy, so its own self-reference counts as 1 use plus 1 for mrs
                const bool cpy_used = m.cpy != nullptr &&
                    (ggml_node_get_use_count(cgraph, m.cpy_idx) > 2 || (m.cpy->flags & GGML_TENSOR_FLAG_OUTPUT));
                ggml_cuda_op_qsa_score(*cuda_ctx, m.keys, m.q, m.n_head, m.bias, m.cell_blk, m.mask, m.dst);
                if (cpy_used) {
                    ggml_cuda_cpy(*cuda_ctx, m.cpy->src[0], m.cpy->src[1]);
                }
                return m.n_nodes - 1;
            }
        }
    }

    // SIGMOID -> MUL -> ADD: b + a * sigmoid(g), g one value per row (shared-expert gate)
    if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID && i + 2 < cgraph->n_nodes) {
        ggml_tensor * mul = cgraph->nodes[i + 1];
        ggml_tensor * add = cgraph->nodes[i + 2];
        const ggml_tensor * g = node->src[0];
        if (mul->op == GGML_OP_MUL && add->op == GGML_OP_ADD &&
                (mul->flags & GGML_TENSOR_FLAG_COMPUTE) && (add->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                (mul->src[0] == node || mul->src[1] == node) && (add->src[0] == mul || add->src[1] == mul) &&
                ggml_node_has_n_uses(cgraph, i, 1) && ggml_node_has_n_uses(cgraph, i + 1, 1)) {
            const ggml_tensor * a = mul->src[0] == node ? mul->src[1] : mul->src[0];
            const ggml_tensor * b = add->src[0] == mul  ? add->src[1] : add->src[0];
            const bool types = g->type == GGML_TYPE_F32 && a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 &&
                add->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32;
            if (types && a != node && b != mul && g->ne[0] == 1 && ggml_is_contiguous(g) &&
                    ggml_nrows(g) == ggml_nrows(add) && ggml_are_same_shape(a, add) && ggml_are_same_shape(b, add) &&
                    ggml_are_same_shape(mul, add) && ggml_is_contiguous(a) && ggml_is_contiguous(b) &&
                    ggml_is_contiguous(add) && ggml_cuda_fusion_inputs_ok(add, { a, b }, { g })) {
                // the combine feeding a qwen4exp hc boundary (SIGMOID -> MUL -> ADD, MUL_MAT(hc inject), SCALE -> ..
                // -> DSV4_HC_POST(ADD) -> RMS_NORM -> MUL): the inject matvec runs first (it does not read the
                // combine), the combine and the boundary in one launch
                static const bool no_hc_sma = getenv("GGML_CUDA_NO_HC_SMA_FUSION") != nullptr;
                ggml_tensor * inj = i + 9 < cgraph->n_nodes ? cgraph->nodes[i + 3] : nullptr;
                if (!no_hc_sma && inj != nullptr && ggml_node_has_n_uses(cgraph, i + 2, 1) && inj->op == GGML_OP_MUL_MAT &&
                        (inj->flags & GGML_TENSOR_FLAG_COMPUTE) && inj->src[0] != add && inj->src[1] != add &&
                        cgraph->nodes[i + 4]->src[0] == inj && cgraph->nodes[i + 7]->op == GGML_OP_DSV4_HC_POST &&
                        cgraph->nodes[i + 7]->src[0] == add && cgraph->nodes[i + 7]->src[1] != add) {
                    // checked first: once the inject ran, the fused launch must follow
                    if (ggml_cuda_try_hc_post_norm(cuda_ctx, cgraph, i + 4, g, a, b, true) > 0 &&
                            ggml_cuda_compute_forward(*cuda_ctx, inj)) {
                        ggml_cuda_repack_xq_invalidate(*cuda_ctx, inj);
                        const int n_hc = ggml_cuda_try_hc_post_norm(cuda_ctx, cgraph, i + 4, g, a, b);
                        GGML_ASSERT(n_hc > 0);
                        return 4 + n_hc;
                    }
                }
                ggml_cuda_op_sigmoid_mul_add(*cuda_ctx, g, a, b, add);
                return 2;
            }
        }
    }

    // SCALE -> SILU -> MUL_MAT(hc up) -> RESHAPE -> DSV4_HC_PRE (qwen4exp hc mix, one token)
    if (node->op == GGML_OP_SCALE && i + 4 < cgraph->n_nodes) {
        ggml_tensor * silu = cgraph->nodes[i + 1];
        ggml_tensor * up   = cgraph->nodes[i + 2];
        ggml_tensor * rs   = cgraph->nodes[i + 3];
        ggml_tensor * pre  = cgraph->nodes[i + 4];
        if (silu->op == GGML_OP_UNARY && ggml_get_unary_op(silu) == GGML_UNARY_OP_SILU && silu->src[0] == node &&
                up->op == GGML_OP_MUL_MAT && rs->op == GGML_OP_RESHAPE && rs->src[0] == up &&
                pre->op == GGML_OP_DSV4_HC_PRE && pre->src[1] == rs &&
                ggml_node_has_n_uses(cgraph, i, 1) && ggml_node_has_n_uses(cgraph, i + 1, 1) &&
                ggml_node_get_use_count(cgraph, i + 2) == 1 && ggml_node_get_use_count(cgraph, i + 3) == 1 &&
                (silu->flags & GGML_TENSOR_FLAG_COMPUTE) && (up->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                (pre->flags & GGML_TENSOR_FLAG_COMPUTE) && ggml_cuda_hc_up_pre_ok(node, silu, up, pre)) {
            const int out_idx = i + 4;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 5, &out_idx, 1)) {
                ggml_cuda_hc_up_pre(*cuda_ctx, node, up, pre, ggml_cuda_repack_xq_emit_target(*cuda_ctx, cgraph, pre));
                return 4;
            }
        }
    }

    // SCALE -> SILU (qwen4exp hc mix)
    if (node->op == GGML_OP_SCALE && ggml_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY }) &&
            ggml_get_unary_op(cgraph->nodes[i + 1]) == GGML_UNARY_OP_SILU && node->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(node->src[0]) &&
            ggml_is_contiguous(cgraph->nodes[i + 1]) && ggml_cuda_fusion_inputs_ok(cgraph->nodes[i + 1], { node->src[0] }, {})) {
        ggml_cuda_op_scale_silu(*cuda_ctx, node, cgraph->nodes[i + 1],
            ggml_cuda_repack_xq_emit_target(*cuda_ctx, cgraph, cgraph->nodes[i + 1]));
        return 1;
    }

    // RMS_NORM -> SCALE (GDN l2 norm)
    // the GDN q and k l2 norms: two RMS_NORM -> SCALE pairs back to back (views between) in one launch
    if (node->op == GGML_OP_RMS_NORM && ggml_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE })) {
        static const bool no_norm_pair = getenv("GGML_CUDA_NO_NORM_PAIR_FUSION") != nullptr;
        int j = i + 2;
        while (!no_norm_pair && j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            j++;
        }
        if (!no_norm_pair && j + 1 < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_RMS_NORM &&
                ggml_can_fuse(cgraph, j, { GGML_OP_RMS_NORM, GGML_OP_SCALE }) &&
                ggml_cuda_op_rms_norm_scale2(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[j], cgraph->nodes[j + 1])) {
            return j + 1 - i;
        }
    }

    if (node->op == GGML_OP_RMS_NORM && ggml_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }) &&
            ggml_is_contiguous(cgraph->nodes[i + 1]) && ggml_cuda_fusion_inputs_ok(cgraph->nodes[i + 1], { node->src[0] }, {})) {
        ggml_cuda_op_rms_norm_scale(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    // SCALE -> SIGMOID -> SCALE -> DSV4_HC_POST -> RMS_NORM -> MUL (qwen4exp hc combine + next hc mix norm): one launch
    if (node->op == GGML_OP_SCALE) {
        const int n_hc = ggml_cuda_try_hc_post_norm(cuda_ctx, cgraph, i, nullptr, nullptr, nullptr);
        if (n_hc > 0) {
            return n_hc;
        }
    }

    // repacked MoE down projection -> router-weighted expert sum, one kernel (one token)
    if (node->op == GGML_OP_MUL_MAT_ID && node->src[0]->buffer != nullptr &&
            ggml_backend_buft_is_cuda_repack(node->src[0]->buffer->buft) && node->src[2]->ne[1] == 1 &&
            i + 1 < cgraph->n_nodes && ggml_node_has_n_uses(cgraph, i, 1)) {
        ggml_cuda_moe_weighted_reduction_match match;
        static const bool dbg = getenv("GGML_CUDA_FUSE_DEBUG") != nullptr;
        static int dbg_left = 6;
        const bool matched = ggml_cuda_match_moe_weighted_reduction(cgraph, i + 1, match);
        if (matched && match.experts == node) {
            // the reduction's own range check (its inputs vs its output); the matmul's src1 may share
            // memory with the output (it is dead after the matmul and the fused kernel reads only its
            // quantized copy), but the weights and ids are read by the fused kernel
            const int output_idx = i + match.node_count;
            auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
                const char * a0 = (const char *) a->data; const char * a1 = a0 + ggml_nbytes(a);
                const char * b0 = (const char *) b->data; const char * b1 = b0 + ggml_nbytes(b);
                return a0 < b1 && b0 < a1;
            };
            // ids may share memory with dst (the allocator reuses the dead routing buffer): the fused
            // kernel then reads a copy. The expert weights live in the repack buffer.
            const bool red_ok  = ggml_cuda_check_fusion_memory_ranges(cgraph, i + 1, match.node_count, &output_idx, 1);
            const bool ids_ovl = overlap(match.dst, node->src[2]);
            const bool mem_ok  = red_ok && !overlap(match.dst, node->src[0]);
            const bool launched = mem_ok && ggml_cuda_mul_mat_id_repacked_down_reduce(*cuda_ctx, node->src[0], node->src[1],
                node->src[2], match.weights, match.expert_scale, match.dst, ids_ovl);
            if (dbg && dbg_left > 0 && !launched) {
                dbg_left--;
                fprintf(stderr, "down_reduce: %s (%s %ldx%ldx%ld) next %s: red_ok=%d ids_ovl=%d w_ovl=%d launched=%d n_used=%ld src1 [%ld,%ld,%ld]\n",
                    node->name, ggml_type_name(node->src[0]->type), (long) node->src[0]->ne[0], (long) node->src[0]->ne[1],
                    (long) node->src[0]->ne[2], ggml_op_name(cgraph->nodes[i + 1]->op), (int) red_ok, (int) ids_ovl,
                    (int) overlap(match.dst, node->src[0]), (int) launched,
                    (long) node->src[2]->ne[0], (long) node->src[1]->ne[0], (long) node->src[1]->ne[1], (long) node->src[1]->ne[2]);
            }
            if (launched) {
                return match.node_count;
            }
        } else if (dbg && dbg_left > 0) {
            dbg_left--;
            fprintf(stderr, "down_reduce: %s next %s (%s): matched=%d experts_eq=%d uses1=%d\n", node->name,
                cgraph->nodes[i + 1]->name, ggml_op_name(cgraph->nodes[i + 1]->op), (int) matched,
                (int) (matched && match.experts == node), (int) ggml_node_has_n_uses(cgraph, i, 1));
        }
    }

    // MUL_MAT(forget) followed by the loop controller tail, whose gain MUL_MAT reads the same gate
    static const bool loop_ctl_mm_off = getenv("GGML_CUDA_NO_LOOP_CTL_MM_FUSION") != nullptr;
    if (!loop_ctl_mm_off && node->op == GGML_OP_MUL_MAT) {
        const ggml_tensor * nx[1];
        const int j = ggml_cuda_collect_compute_nodes(cgraph, i + 1, 1, nx);
        ggml_cuda_loop_ctl_args args;
        ggml_tensor * gain = nullptr;
        const int last = j > 0 && nx[0]->op == GGML_OP_UNARY && nx[0]->src[0] == node ? ggml_cuda_match_loop_ctl(cgraph, j, args, &gain) : -1;
        const ggml_tensor * wf = node->src[0];
        const ggml_tensor * x  = node->src[1];
        if (last > 0 && args.forget == node && gain->src[1] == x) {
            const ggml_tensor * wg = gain->src[0];
            const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
            const int ws = ggml_cuda_info().devices[cuda_ctx->device].warp_size;
            const int64_t K = wf->ne[0];
            const int64_t T = x->ne[1];
            if (K % 2 == 0 && wf->type == GGML_TYPE_F32 && wg->type == GGML_TYPE_F32 && ggml_are_same_shape(wf, wg) &&
                ggml_is_contiguous(wf) && ggml_is_contiguous(wg) && wf->ne[2] == 1 && wf->ne[3] == 1 &&
                ggml_cuda_is_aligned(wf, 8) && ggml_cuda_is_aligned(wg, 8) &&
                x->type == GGML_TYPE_F32 && x->ne[0] == K && x->ne[2] == 1 && x->ne[3] == 1 && x->nb[0] == sizeof(float) &&
                x->nb[1] % (2*sizeof(float)) == 0 && ggml_cuda_is_aligned(x, 8) && T >= 1 && T <= 8 &&
                // 32 wide: where upstream takes mul_mat_vec_f with one warp per row (same sums); wave64 (GCN): no upstream
                // order to match, the kernel runs 32-lane logical warps (GGML_CUDA_NO_LOOP_CTL_MM_W64=1 turns it off)
                ((ws == 64 && getenv("GGML_CUDA_NO_LOOP_CTL_MM_W64") == nullptr) ||
                 (ws == 32 && ggml_cuda_should_use_mmvf(wf, cc, ws, T) && ggml_cuda_should_use_mmvf(wg, cc, ws, T) &&
                  ggml_cuda_mmvf_block_size(K, cc, ws) == 32)) &&
                ggml_cuda_tensor_use_count(cgraph, node) == 1 && !(node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                const ggml_tensor * dst = args.dst;
                auto overlap = [](const ggml_tensor * p, const ggml_tensor * q) {
                    const char * p0 = (const char *) p->data; const char * p1 = p0 + ggml_nbytes(p);
                    const char * q0 = (const char *) q->data; const char * q1 = q0 + ggml_nbytes(q);
                    return p0 < q1 && q0 < p1;
                };
                // each output element is read (cur, msg) and written by one thread, so exact aliasing is fine
                bool ok = !overlap(dst, x) && !overlap(dst, wf) && !overlap(dst, wg);
                for (const ggml_tensor * in : { args.cur, args.msg }) {
                    ok = ok && (!overlap(dst, in) || dst->data == in->data);
                }
                if (ok && args.cur->ne[0] == wf->ne[1] && args.cur->ne[1] == T) {
                    ggml_cuda_loop_ctl_mm_args m;
                    m.wf   = (const float *) wf->data;
                    m.wg   = (const float *) wg->data;
                    m.gate = (const float *) x->data;
                    m.cur  = (const float *) args.cur->data;
                    m.msg  = (const float *) args.msg->data;
                    m.dst  = (float *) dst->data;
                    m.K    = K;
                    m.E    = wf->ne[1];
                    m.T    = T;
                    m.gate_stride = x->nb[1] / sizeof(float);
                    ggml_cuda_op_loop_ctl_mm(*cuda_ctx, m);
                    return last - i;
                }
            }
        }
    }

    static const bool l2_clip_off = getenv("GGML_CUDA_NO_L2_CLIP_FUSION") != nullptr;
    if (no_concurrent && !l2_clip_off && (node->op == GGML_OP_MUL || node->op == GGML_OP_SQR)) {
        ggml_cuda_l2_clip_args args;
        const int n = ggml_cuda_match_l2_clip(cgraph, i, args);
        if (n > 0) {
            int out_idx = i + n - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out_idx, 1)) {
                ggml_cuda_op_l2_clip(*cuda_ctx, args);
                return n - 1;
            }
        }
    }

    static const bool moe_scale_gather_off = getenv("GGML_CUDA_NO_MOE_SCALE_GATHER_FUSION") != nullptr;
    if (!moe_scale_gather_off && node->op == GGML_OP_REPEAT) {
        ggml_cuda_moe_weighted_reduction_match match;
        const ggml_tensor * scale = nullptr;
        const ggml_tensor * ids   = nullptr;
        if (ggml_cuda_match_moe_scale_gather(cgraph, i, match, scale, ids)) {
            const int n = 2 + match.node_count;
            const int output_idx = i + n - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &output_idx, 1)) {
                ggml_cuda_op_moe_weighted_reduction(*cuda_ctx, match.experts, scale, match.weights, match.dst, ids);
                return n - 1;
            }
        }
    }

    // a REPEAT that does not change the shape (the inkling2 mix() queries at one token, the expert scales) is a
    // copy: the MUL_MAT or GET_ROWS that reads it reads its source instead
    static const bool repeat_mm_off = getenv("GGML_CUDA_NO_REPEAT_MM_FUSION") != nullptr;
    if (!repeat_mm_off && node->op == GGML_OP_REPEAT && ggml_are_same_shape(node, node->src[0]) &&
            node->type == node->src[0]->type && ggml_is_contiguous(node) && ggml_is_contiguous(node->src[0]) &&
            ggml_cuda_tensor_use_count(cgraph, node) == 1 && !(node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        const ggml_tensor * n[1];
        int last = ggml_cuda_collect_compute_nodes(cgraph, i + 1, 1, n);
        if (last > 0) {
            // the consumer reads the REPEAT's source while writing its own output, which may reuse a freed source
            const char * c0 = (const char *) n[0]->data; const char * c1 = c0 + ggml_nbytes(n[0]);
            const char * s0 = (const char *) node->src[0]->data; const char * s1 = s0 + ggml_nbytes(node->src[0]);
            if (c0 < s1 && s0 < c1) {
                last = -1;
            }
        }
        if (last > 0 && n[0]->op == GGML_OP_MUL_MAT && n[0]->src[1] == node && n[0]->src[0] != node) {
            ggml_tensor mm = *n[0];
            mm.src[1] = node->src[0];
            if (ggml_cuda_compute_forward(*cuda_ctx, &mm)) {
                return last - i;
            }
        }
        // or a GET_ROWS from it (the per-expert scales of build_moe_ffn)
        if (last > 0 && n[0]->op == GGML_OP_GET_ROWS && n[0]->src[0] == node && n[0]->src[1] != node) {
            ggml_tensor gr = *n[0];
            gr.src[0] = node->src[0];
            if (ggml_cuda_compute_forward(*cuda_ctx, &gr)) {
                return last - i;
            }
        }
    }

    static const bool ctl_prep_off = getenv("GGML_CUDA_NO_CTL_PREP_FUSION") != nullptr;
    if (no_concurrent && !ctl_prep_off && (node->op == GGML_OP_CONT || node->op == GGML_OP_RMS_NORM)) {
        ggml_cuda_mix_prep_args args;
        const int last = ggml_cuda_match_ctl_prep(cgraph, i, args);
        if (last > 0) {
            ggml_cuda_op_mix_prep(*cuda_ctx, args);
            return last - i;
        }
    }

    // build_rs: FILL(view of one state row) -> GET_ROWS(states, ids)
    static const bool rs_gather_off = getenv("GGML_CUDA_NO_RS_GATHER_FUSION") != nullptr;
    if (no_concurrent && !rs_gather_off && node->op == GGML_OP_FILL && node->type == GGML_TYPE_F32 && node->view_src) {
        const ggml_tensor * n[1];
        const int last = ggml_cuda_collect_compute_nodes(cgraph, i + 1, 1, n);
        const ggml_tensor * gr = last > 0 ? n[0] : nullptr;
        const ggml_tensor * root = node->view_src;
        if (gr && gr->op == GGML_OP_GET_ROWS && gr->type == GGML_TYPE_F32 && gr->src[0]->type == GGML_TYPE_F32 &&
                (gr->src[0] == root || gr->src[0]->view_src == root) && gr->src[0]->data == root->data &&
                ggml_is_contiguous(gr->src[0]) && gr->src[0]->ne[2] == 1 && gr->src[0]->ne[3] == 1 &&
                gr->src[1]->type == GGML_TYPE_I32 && gr->src[1]->ne[1] == 1 && gr->src[1]->ne[2] == 1 && gr->src[1]->nb[0] == sizeof(int32_t) &&
                ggml_is_contiguous(gr) && gr->ne[2] == 1 && gr->ne[3] == 1 && ggml_is_contiguous(node) &&
                node->src[0]->data == node->data) {
            const int64_t ss   = gr->src[0]->ne[0];
            const size_t  offs = (const char *) node->data - (const char *) root->data;
            const int64_t row  = (int64_t) (offs / (ss*sizeof(float)));
            const char * d0 = (const char *) gr->data; const char * d1 = d0 + ggml_nbytes(gr);
            const char * r0 = (const char *) root->data; const char * r1 = r0 + ggml_nbytes(root);
            if (ggml_nelements(node) == ss && offs % (ss*sizeof(float)) == 0 && row < gr->src[0]->ne[1] && !(d0 < r1 && r0 < d1)) {
                ggml_cuda_rs_gather_args ra;
                ra.states     = (float *) root->data;
                ra.state_size = ss;
                ra.fill_row   = row;
                ra.fill_val   = ggml_get_op_params_f32(node, 0);
                ra.ids        = (const int32_t *) gr->src[1]->data;
                ra.n_out      = gr->ne[1];
                ra.dst        = (float *) gr->data;
                ggml_cuda_op_rs_gather(*cuda_ctx, ra);
                return last - i;
            }
        }
    }

    static const bool rel_bias_off      = getenv("GGML_CUDA_NO_REL_BIAS_FUSION") != nullptr;
    static const bool rel_bias_gemm_off = getenv("GGML_CUDA_NO_REL_BIAS_GEMM_FUSION") != nullptr;
    if (no_concurrent && !rel_bias_off && !rel_bias_gemm_off && node->op == GGML_OP_PAD &&
            ggml_cuda_match_rel_bias_gemm(cgraph, i, ggml_cuda_info().devices[cuda_ctx->device].cc,
                ggml_cuda_info().devices[cuda_ctx->device].warp_size)) {
        const ggml_tensor * mm = cgraph->nodes[i + 1];
        ggml_cuda_rel_bias_args args;
        const int last = ggml_cuda_match_rel_bias(cgraph, i + 2, args, mm->src[1]);
        if (last > 0 && args.table == mm && mm->ne[2] <= GGML_CUDA_REL_BIAS_GEMM_MAX_T) {
            args.gemm_w = node->src[0];
            args.gemm_r = mm->src[1];
            if (ggml_cuda_rel_bias_supported(args)) {
                ggml_cuda_op_rel_bias(*cuda_ctx, args);
                return last - i;
            }
        }
    }

    if (no_concurrent && !rel_bias_off && node->op == GGML_OP_SUB) {
        ggml_cuda_rel_bias_args args;
        const int last = ggml_cuda_match_rel_bias(cgraph, i, args);
        if (last > 0 && ggml_cuda_rel_bias_supported(args)) {
            ggml_cuda_op_rel_bias(*cuda_ctx, args);
            return last - i;
        }
    }

    static const bool conv_store_off = getenv("GGML_CUDA_NO_CONV_STORE_FUSION") != nullptr;
    if (no_concurrent && !conv_store_off && node->op == GGML_OP_CONCAT) {
        ggml_cuda_conv_store_args args;
        const int last = ggml_cuda_match_conv_store(cgraph, i, args);
        if (last > 0) {
            // the short convolution that reads the CONCAT may take it over (ggml_cuda_try_conv_fold)
            if (ggml_cuda_defer_conv_store(cuda_ctx, cgraph, last, args)) {
                return last - i;
            }
            ggml_cuda_op_conv_store(*cuda_ctx, args);
            return last - i;
        }
    }

    static const bool conv_slots_off = getenv("GGML_CUDA_NO_CONV_SLOTS_FUSION") != nullptr;
    if (no_concurrent && !conv_store_off && !conv_slots_off && node->op == GGML_OP_CONCAT) {
        ggml_cuda_conv_store_args args;
        const int last = ggml_cuda_match_conv_store_slots(cgraph, i, args);
        if (last > 0) {
            ggml_cuda_op_conv_store(*cuda_ctx, args);
            return last - i;
        }
    }

    static const bool mix_prep_off = getenv("GGML_CUDA_NO_MIX_PREP_FUSION") != nullptr;
    if (no_concurrent && !mix_prep_off && node->op == GGML_OP_CONCAT) {
        ggml_cuda_mix_prep_args args;
        const int last = ggml_cuda_match_mix_prep(cgraph, i, args);
        if (last > 0) {
            static const bool mix_attn_off = getenv("GGML_CUDA_NO_MIX_ATTN_FUSION") != nullptr;
            if (!mix_attn_off) {
                const ggml_tensor * cont = cgraph->nodes[last];
                const ggml_tensor * norm = cont->src[0]->src[0];
                ggml_cuda_mix_attn_args aa;
                const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
                const int last2 = ggml_cuda_match_mix_attn(cgraph, last, args, norm, cont, cc, aa);
                if (last2 > 0) {
                    ggml_cuda_op_mix_attn(*cuda_ctx, aa);
                    return last2 - i;
                }
            }
            ggml_cuda_op_mix_prep(*cuda_ctx, args);
            return last - i;
        }
    }

    // a conv_store deferred to this SSM_CONV: fold it into the fused conv, or run it before anything reads the CONCAT
    if (node->op == GGML_OP_SSM_CONV) {
        if (no_concurrent) {
            const int last = ggml_cuda_try_conv_fold(cuda_ctx, cgraph, i);
            if (last > 0) {
                return last - i;
            }
        }
        ggml_cuda_flush_conv_store(cuda_ctx, node);
    }

    static const bool dyn_conv_off = getenv("GGML_CUDA_NO_DYN_CONV_FUSION") != nullptr;
    if (no_concurrent && !dyn_conv_off && node->op == GGML_OP_SSM_CONV) {
        ggml_cuda_dyn_conv_match dm;
        const int last = ggml_cuda_match_dyn_conv(cgraph, i, dm);
        if (last > 0) {
            const float * taps = (const float *) dm.taps->data;
            ggml_cuda_pool_alloc<char> scratch(cuda_ctx->pool());
            bool ok = true;
            if (dm.taps_inside) {
                // its own buffer may be reused by the fused nodes' output
                scratch.alloc(ggml_nbytes(dm.taps));
                ggml_tensor mm_tmp = *dm.taps;
                mm_tmp.data = scratch.get();
                ok = ggml_cuda_compute_forward(*cuda_ctx, &mm_tmp);
                taps = (const float *) scratch.get();
            }
            if (ok) {
                static const bool post_add_off = getenv("GGML_CUDA_NO_CONV_POST_ADD_FUSION") != nullptr;
                const ggml_tensor * res2 = nullptr;
                const int last2 = post_add_off ? -1 :
                    ggml_cuda_match_conv_post_add(cgraph, last, node->src[0], node->src[1], dm.taps_inside ? nullptr : dm.taps, dm.res, &res2);
                ggml_cuda_op_ssm_conv_resid(*cuda_ctx, node, dm.res, cgraph->nodes[last], taps, dm.n_heads,
                    res2, last2 > 0 ? cgraph->nodes[last2] : nullptr);
                return (last2 > 0 ? last2 : last) - i;
            }
        }
    }

    static const bool ssm_conv_resid_off = getenv("GGML_CUDA_NO_SSM_CONV_RESID_FUSION") != nullptr;
    if (no_concurrent && !ssm_conv_resid_off && node->op == GGML_OP_SSM_CONV) {
        const ggml_tensor * res = nullptr;
        const int last = ggml_cuda_match_ssm_conv_resid(cgraph, i, &res);
        if (last > 0) {
            static const bool post_add_off = getenv("GGML_CUDA_NO_CONV_POST_ADD_FUSION") != nullptr;
            const ggml_tensor * res2 = nullptr;
            const int last2 = post_add_off ? -1 : ggml_cuda_match_conv_post_add(cgraph, last, node->src[0], node->src[1], nullptr, res, &res2);
            ggml_cuda_op_ssm_conv_resid(*cuda_ctx, node, res, cgraph->nodes[last], nullptr, 0, res2, last2 > 0 ? cgraph->nodes[last2] : nullptr);
            return (last2 > 0 ? last2 : last) - i;
        }
    }

    static const bool loop_ctl_off = getenv("GGML_CUDA_NO_LOOP_CTL_FUSION") != nullptr;
    if (no_concurrent && !loop_ctl_off && node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_TANH) {
        ggml_cuda_loop_ctl_args args;
        ggml_tensor * mm = nullptr;
        const int last = ggml_cuda_match_loop_ctl(cgraph, i, args, &mm);
        if (last > 0) {
            // run the gain MUL_MAT into scratch: its own buffer may hold f, cur or msg, which are still needed
            ggml_cuda_pool_alloc<char> scratch(cuda_ctx->pool(), ggml_nbytes(mm));
            ggml_tensor mm_tmp = *mm;
            mm_tmp.data = scratch.get();
            if (ggml_cuda_compute_forward(*cuda_ctx, &mm_tmp)) {
                args.gain = &mm_tmp;
                ggml_cuda_op_loop_ctl_mix(*cuda_ctx, args);
                return last - i;
            }
        }
    }

    static const bool situ_off = getenv("GGML_CUDA_NO_SITU_FUSION") != nullptr;
    if (no_concurrent && !situ_off && node->op == GGML_OP_SCALE) {
        ggml_cuda_situ_args args;
        int last = ggml_cuda_match_situ(cgraph, i, args);
        if (last > 0 && ggml_cuda_check_fusion_memory_ranges(cgraph, i, last - i + 1, &last, 1)) {
            ggml_cuda_op_situ(*cuda_ctx, args);
            return last - i;
        }
    }

    if (node->op == GGML_OP_MUL_MAT_ID && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_match_shared_expert(cgraph, i, i + 3) &&
            ggml_cuda_should_fuse_mul_mat_vec_q(cgraph->nodes[i + 2]->src[1])) {
        const int outputs[] = { i + 2, i + 5 };
        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, outputs, 2)) {
            ggml_tensor * routed = cgraph->nodes[i + 2];
            ggml_tensor * shared = cgraph->nodes[i + 5];
            const ggml_tensor * up = routed->src[1];
            ggml_cuda_mm_fusion_args_host fusion{};
            fusion.gate = routed->src[0]->src[0];
            fusion.glu_op = ggml_get_glu_op(routed);
            fusion.glu_limit = ggml_get_op_params_f32(routed, 3);
            fusion.shared_up = shared->src[1]->src[0];
            fusion.shared_gate = shared->src[0]->src[0];
            fusion.shared_dst = shared;
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, up->src[0], up->src[1], up->src[2], routed, &fusion);
            return 5;
        }
    }

    if (node->op == GGML_OP_MUL) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            const int output_idx = i + match.node_count - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1)) {
                ggml_cuda_op_moe_weighted_reduction(
                    *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst);
                return match.node_count - 1;
            }
        }
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy, cgraph);
            return nodes_to_skip;
        }
    }

    // ssm_scan -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_SSM_SCAN) {
        ggml_cuda_ssm_scan_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_ssm_scan_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused ssm_scan snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_ssm_scan_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_args args;
        const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
        std::vector<ggml_op>    ops;
        ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

        if (can_fuse) {
            const ggml_tensor * logits  = node->src[0];
            ggml_tensor *       weights = nullptr;
            ggml_tensor *       ids     = nullptr;
            const ggml_tensor * bias    = nullptr;
            const ggml_tensor * clamp   = nullptr;
            const ggml_tensor * scale   = nullptr;

            // one block reads all logits before it writes, so logits may alias the out nodes
            const ggml_tensor * logits_may_alias = ggml_nrows(node) <= TOPK_MOE_ROWS_PER_BLOCK ? logits : nullptr;

            if (!args.delayed_softmax) {
                int out_nodes[2];  // nodes which can't be elided

                if (args.sigmoid) {
                    ops.insert(ops.end(), { GGML_OP_UNARY });
                } else if (args.sqrt_softplus) {
                    ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                } else {
                    ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                }
                ops.push_back(GGML_OP_RESHAPE);
                if (args.prob_bias) {
                    ops.push_back(GGML_OP_ADD);
                    bias = cgraph->nodes[i + ops.size() - 1]->src[1];
                }
                if (args.n_groups > 0) {
                    for (const auto & p : topk_moe_group_pattern) {
                        ops.push_back(p.op);
                    }
                }
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                out_nodes[0] = i + ops.size() - 2;
                ids = cgraph->nodes[out_nodes[0]];

                if (args.norm) {
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, args.norm_eps ? GGML_OP_SCALE : GGML_OP_CLAMP,
                                            GGML_OP_DIV, GGML_OP_RESHAPE });
                    clamp = cgraph->nodes[i + ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[i + ops.size() - 1];
                }

                weights      = cgraph->nodes[i + ops.size() - 1];
                out_nodes[1] = i + ops.size() - 1;

                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(node, logits, weights, ids) &&
                        (!args.norm_eps || weights->ne[1] <= WARP_SIZE) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, logits_may_alias)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, clamp, scale, bias, args);
                    return ops.size() - 1;
                }
            } else if (!args.norm && !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                weights                     = cgraph->nodes[i + 5];
                ids                         = cgraph->nodes[i + 1];
                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                int out_nodes[2] = { i + 1, i + 5 };
                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, logits_may_alias)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, clamp, scale, bias, args);
                    return ops.size() - 1;
                }
            }
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                return bias_node->src[1];
            }
            if (bias_node->src[1] == mul_node) {
                return bias_node->src[0];
            }
            return nullptr;
        }
        GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
        GGML_ASSERT(bias_node->src[0] == mul_node);
        return bias_node->src[1];
    };

    // gate + glu + up, with optional scale/bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (op == GGML_OP_MUL_MAT) {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 1;
                const int gate_bias_idx  = with_bias ? i + 2 : -1;
                const int up_idx         = with_bias ? i + 3 : i + 2;
                const int up_scale_idx   = up_idx + 1;
                const int up_bias_idx    = with_bias ? up_idx + 2 : -1;
                const int glu_idx        = with_bias ? up_idx + 3 : up_idx + 2;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[7];
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                    ops[3] = op;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                    ops[6] = GGML_OP_GLU;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = op;
                    ops[3] = GGML_OP_MUL;
                    ops[4] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 7 : 5;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = ggml_cuda_get_mul_mat_scale(gate_scale_n, gate_n);
                const ggml_tensor * up_scale   = ggml_cuda_get_mul_mat_scale(up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;
                if (with_bias && (!ggml_are_same_shape(gate_out_n->src[0], gate_out_n->src[1]) ||
                        !ggml_are_same_shape(up_out_n->src[0], up_out_n->src[1]))) {
                    continue;
                }

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                    ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }

                if (!with_bias && ggml_cuda_should_fuse_mul_mat_q(up_n, gate_n, glu, up_scale_n, gate_scale_n)) {
                    fusion_data.prec_src1 = ggml_prec_get_src(up_n, 1);
                    ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        } else {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 4;
                const int gate_bias_idx  = with_bias ? i + 5 : -1;
                const int up_idx         = with_bias ? i + 6 : i + 5;
                const int up_scale_idx   = up_idx + 4;
                const int up_bias_idx    = with_bias ? up_idx + 5 : -1;
                const int glu_idx        = with_bias ? up_idx + 6 : up_idx + 5;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[13];
                if (with_bias) {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = bias_op;
                    ops[6]  = op;
                    ops[7]  = GGML_OP_RESHAPE;
                    ops[8]  = GGML_OP_REPEAT;
                    ops[9]  = GGML_OP_GET_ROWS;
                    ops[10] = GGML_OP_MUL;
                    ops[11] = bias_op;
                    ops[12] = GGML_OP_GLU;
                } else {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = op;
                    ops[6]  = GGML_OP_RESHAPE;
                    ops[7]  = GGML_OP_REPEAT;
                    ops[8]  = GGML_OP_GET_ROWS;
                    ops[9]  = GGML_OP_MUL;
                    ops[10] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 13 : 11;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = ggml_cuda_get_mul_mat_id_scale(cgraph->nodes[gate_idx + 1], cgraph->nodes[gate_idx + 2],
                        cgraph->nodes[gate_idx + 3], gate_scale_n, gate_n);
                const ggml_tensor * up_scale = ggml_cuda_get_mul_mat_id_scale(cgraph->nodes[up_idx + 1], cgraph->nodes[up_idx + 2],
                        cgraph->nodes[up_idx + 3], up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                    ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }

                if (!with_bias && ggml_cuda_should_fuse_mul_mat_q(up_n, gate_n, glu, up_scale_n, gate_scale_n)) {
                    fusion_data.prec_src1 = ggml_prec_get_src(up_n, 1);
                    ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        }

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = up_n->src[2];

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = up->src[2];

            if (ggml_cuda_repack_should_fuse_glu(up, gate, glu)) {
                ggml_cuda_mul_mat_repacked_fused_glu(*cuda_ctx, up->src[0], gate->src[0],
                    src1, ids, glu, (int) ggml_get_glu_op(glu));
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up, gate)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_q(up, gate, glu)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);
                fusion_data.prec_src1 = ggml_prec_get_src(up, 1);

                ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    fused_mul_mat_vec = false;
    fused_node_count  = 0;

    // mul_mat + scale + optional bias
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        for (const bool with_bias : { false, true }) {
            const int n_ops = op == GGML_OP_MUL_MAT ? (with_bias ? 3 : 2) : (with_bias ? 6 : 5);
            const int out_nodes[] = { i + n_ops - 1 };
            ggml_op ops[6];
            if (op == GGML_OP_MUL_MAT) {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                }
            } else {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                }
            }

            if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                    !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                continue;
            }

            ggml_tensor * mm_node    = cgraph->nodes[i];
            ggml_tensor * scale_node = op == GGML_OP_MUL_MAT ? cgraph->nodes[i + 1] : cgraph->nodes[i + 4];
            ggml_tensor * out_node   = with_bias ? cgraph->nodes[i + n_ops - 1] : scale_node;

            const ggml_tensor * scale = nullptr;
            if (op == GGML_OP_MUL_MAT) {
                scale = ggml_cuda_get_mul_mat_scale(scale_node, mm_node);
            } else {
                scale = ggml_cuda_get_mul_mat_id_scale(cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3], scale_node, mm_node);
            }
            if (!scale) {
                continue;
            }

            const ggml_tensor * bias = with_bias ? get_bias_tensor(out_node, scale_node, bias_op) : nullptr;
            if (with_bias && !bias) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD && !ggml_are_same_shape(out_node->src[0], out_node->src[1])) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD_ID && out_node->src[2] != mm_node->src[2]) {
                continue;
            }

            const ggml_tensor * src0 = mm_node->src[0];
            const ggml_tensor * src1 = mm_node->src[1];
            const ggml_tensor * ids  = mm_node->src[2];

            ggml_cuda_mm_fusion_args_host fusion_data{};
            fusion_data.x_bias  = bias;
            fusion_data.x_scale = scale;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, out_node, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = n_ops;
                break;
            }

            if (op == GGML_OP_MUL_MAT && !with_bias && src0->type == GGML_TYPE_F8_E4M3 &&
                    ggml_get_op_params_i32(mm_node, 3) != GGML_PREC_F32 &&
                    ggml_cuda_mul_mat_fp8(*cuda_ctx, src0, src1, scale_node, scale)) {
                return 1;
            }

            if (!with_bias && src0->type == GGML_TYPE_NVFP4 && src1->type == GGML_TYPE_F32 && mm_node->type == GGML_TYPE_F32) {
                const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
                const bool is_id = op == GGML_OP_MUL_MAT_ID;
                const int64_t ncols = is_id ? src1->ne[2] : src1->ne[1];
                const bool use_mmvq = is_id ? ncols <= get_mmvq_mmid_max_batch(src0->type, cc) :
                                            ggml_cuda_should_use_mmvq(src0->type, cc, ncols);
                const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                               ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                               src0->view_src;
                if (!use_mmvq && !bad_padding_clear &&
                        ggml_cuda_should_use_mmq(src0->type, cc, ncols, /*n_experts =*/ is_id ? src0->ne[2] : 0)) {
                    fusion_data.prec_src1 = ggml_prec_get_src(mm_node, 1);
                    ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, out_node, &fusion_data);
                    return n_ops - 1;
                }
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, out_node, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = n_ops;
                break;
            }
        }
        if (fused_mul_mat_vec) {
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && !ggml_are_same_shape(bias_node->src[0], bias_node->src[1])) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // residual ADD -> RMS_NORM -> MUL: the sum stays live (next residual add reads it), so the generic
    // single-use check cannot cover the ADD; the norm/mul pair still goes through it
    if (node->op == GGML_OP_ADD && i + 2 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_RMS_NORM &&
            cgraph->nodes[i + 1]->src[0] == node && ggml_cuda_can_fuse(cgraph, i + 1, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        static const bool no_add_norm = getenv("GGML_CUDA_NO_ADD_NORM_FUSION") != nullptr;
        if (!no_add_norm) {
            ggml_tensor * mul_node = cgraph->nodes[i + 2];
            void * yq = ggml_cuda_repack_xq_emit_target(*cuda_ctx, cgraph, mul_node);
            if (ggml_cuda_op_add_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1], mul_node, yq)) {
                return 2;
            }
            if (yq != nullptr) {
                ggml_cuda_repack_xq_invalidate(*cuda_ctx, mul_node, true);
            }
        }
    }

    // RMS_NORM -> MUL(w) -> [views] -> SIGMOID(z) -> MUL (GDN output gate) in one launch
    if (node->op == GGML_OP_RMS_NORM && i + 3 < cgraph->n_nodes && ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        static const bool no_gate_norm = getenv("GGML_CUDA_NO_GATE_NORM_FUSION") != nullptr;
        int j = i + 2;
        while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            j++;
        }
        ggml_tensor * mul  = cgraph->nodes[i + 1];
        ggml_tensor * sig  = j + 1 < cgraph->n_nodes ? cgraph->nodes[j] : nullptr;
        ggml_tensor * gmul = j + 1 < cgraph->n_nodes ? cgraph->nodes[j + 1] : nullptr;
        if (!no_gate_norm && sig != nullptr && ggml_node_has_n_uses(cgraph, i + 1, 1) &&
                sig->op == GGML_OP_UNARY && ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID && ggml_node_has_n_uses(cgraph, j, 1) &&
                gmul->op == GGML_OP_MUL && ((gmul->src[0] == mul && gmul->src[1] == sig) || (gmul->src[0] == sig && gmul->src[1] == mul)) &&
                (sig->flags & GGML_TENSOR_FLAG_COMPUTE) && (gmul->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            // a thread reads x and z at a column before it writes the output there: the output may sit
            // exactly on x or z (same row layout), never partly over them
            const ggml_tensor * x = node->src[0];
            const ggml_tensor * z = sig->src[0];
            auto ok_alias = [&](const ggml_tensor * in) {
                const char * a0 = (const char *) gmul->data; const char * a1 = a0 + ggml_nbytes(gmul);
                const char * b0 = (const char *) in->data;   const char * b1 = b0 + ggml_nbytes(in);
                return !(a0 < b1 && b0 < a1) || (a0 == b0 && ggml_is_contiguous(in) && ggml_nelements(in) == ggml_nelements(gmul));
            };
            const ggml_tensor * w = mul->src[0] == node ? mul->src[1] : mul->src[0];
            if (ok_alias(x) && ok_alias(z) && ok_alias(w)) {
                void * yq = ggml_cuda_repack_xq_emit_target(*cuda_ctx, cgraph, gmul);
                if (ggml_cuda_op_rms_norm_mul_sigmoid_gate(*cuda_ctx, node, mul, sig, gmul, yq)) {
                    return j + 1 - i;
                }
                if (yq != nullptr) {
                    ggml_cuda_repack_xq_invalidate(*cuda_ctx, gmul, true);
                }
            }
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    // Fused DFlash2 causal grouped depthwise conv (kernel_size=2, 20 nodes -> 1 launch)
    {
        ggml_cuda_dflash2_conv_match df2_conv;
        if (no_concurrent && ggml_cuda_match_dflash2_conv(cgraph, i, df2_conv) &&
                df2_conv.hidden->data && df2_conv.dynamic->data && df2_conv.base->data && df2_conv.dst->data &&
                !ggml_cuda_dflash2_ranges_overlap(df2_conv.hidden,  df2_conv.dst) &&
                !ggml_cuda_dflash2_ranges_overlap(df2_conv.dynamic, df2_conv.dst) &&
                !ggml_cuda_dflash2_ranges_overlap(df2_conv.base,    df2_conv.dst)) {
            ggml_cuda_op_dflash2_conv(*cuda_ctx, df2_conv.hidden, df2_conv.dynamic, df2_conv.base,
                df2_conv.dst, df2_conv.block_size, df2_conv.group_size, df2_conv.side);
            return 19;
        }
    }

    // CONT of a strided view read only by RMS_NORM+MUL: the norm reads the view (see ggml_cuda_match_cont_rms_norm_mul)
    if (ggml_cuda_match_cont_rms_norm_mul(cgraph, i)) {
        ggml_tensor * rms = cgraph->nodes[i + 1];
        ggml_tensor * mul = cgraph->nodes[i + 2];
        const ggml_tensor * x = node->src[0];
        const char * x0 = (const char *) x->data; const char * x1 = x0 + ggml_nbytes(x);
        const char * d0 = (const char *) mul->data; const char * d1 = d0 + ggml_nbytes(mul);
        if (!(x0 < d1 && d0 < x1)) {
            ggml_cuda_op_rms_norm_fused(*cuda_ctx, rms, mul, x);
            return 2;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        void * yq = ggml_cuda_repack_xq_emit_target(*cuda_ctx, cgraph, cgraph->nodes[i + 1]);
        if (!ggml_cuda_op_rms_norm_fused_q8(*cuda_ctx, node, cgraph->nodes[i + 1], yq)) {
            if (yq != nullptr) {
                ggml_cuda_repack_xq_invalidate(*cuda_ctx, cgraph->nodes[i + 1], true);
            }
            ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        }
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
        ggml_cuda_op_rms_norm_scale_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    // ADD -> UNARY -> MUL (the GDN gate softplus(alpha + dt_bias) * ssm_a), plus the beta SIGMOID when it is
    // the next non-view node: one launch for both per recurrent layer. ggml_cuda_can_fuse only knows its
    // whitelisted patterns, so the plain adjacency/single-use check applies here.
    static const bool no_add_unary = getenv("GGML_CUDA_NO_ADD_UNARY_FUSION") != nullptr;
    if (!no_add_unary && node->op == GGML_OP_ADD && i + 2 < cgraph->n_nodes) {
        const enum ggml_op aum[3] = { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL };
        if (ggml_can_fuse(cgraph, i, aum, 3)) {
            int j = i + 3;
            while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
                j++;
            }
            ggml_tensor * sig = nullptr;
            if (j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_UNARY &&
                    (cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                    ggml_get_unary_op(cgraph->nodes[j]) == GGML_UNARY_OP_SIGMOID) {
                sig = cgraph->nodes[j];
            }
            if (sig != nullptr && ggml_cuda_op_add_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], sig)) {
                return j - i;
            }
            if (ggml_cuda_op_add_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr)) {
                return 2;
            }
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_MUL, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_PRE }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_pre(*cuda_ctx, cgraph->nodes[i + 4], cgraph->nodes[i + 3]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 3], node, cgraph->nodes[i + 2]);
        return 3;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 2], nullptr, cgraph->nodes[i + 1]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    // RMS_NORM(V) and the f16 SET_ROWS of K and of the normed V into the caches (non-transposed V), one launch
    static const bool kv_rms_off = getenv("GGML_CUDA_NO_SET_ROWS_KV_RMS_FUSION") != nullptr;
    if (!kv_rms_off && node->op == GGML_OP_RMS_NORM) {
        const ggml_tensor * n[2];
        const int last = ggml_cuda_collect_compute_nodes(cgraph, i + 1, 2, n);
        if (last > 0 && n[0]->op == GGML_OP_SET_ROWS && n[1]->op == GGML_OP_SET_ROWS) {
            const ggml_tensor * x = node->src[0];
            const bool v_first = n[0]->src[0]->view_src == node || n[0]->src[0] == node;
            const ggml_tensor * sv = v_first ? n[0] : n[1];
            const ggml_tensor * sk = v_first ? n[1] : n[0];
            const ggml_tensor * vv = sv->src[0];
            const ggml_tensor * kv = sk->src[0];
            const int64_t d  = node->ne[0];
            const int64_t nh = node->ne[1];
            const int64_t nt = node->ne[2];
            float eps;
            memcpy(&eps, node->op_params, sizeof(float));
            // the vector path with a 32-thread block, as ggml_cuda_op_rms_norm would launch it
            const bool vec = d % 4 == 0 && d/4 <= 32 && ((uintptr_t) node->data % 16) == 0 && ggml_cuda_is_aligned(x, 16);
            const auto overlap = [](const ggml_tensor * p, const ggml_tensor * q) {
                const char * p0 = (const char *) p->data; const char * p1 = p0 + ggml_nbytes(p);
                const char * q0 = (const char *) q->data; const char * q1 = q0 + ggml_nbytes(q);
                return p0 < q1 && q0 < p1;
            };
            const bool ok = vec && node->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) &&
                node->ne[3] == 1 && nh <= 65535 && ggml_is_contiguous(node) &&
                (vv == node || (vv->op == GGML_OP_VIEW && vv->view_src == node && vv->data == node->data)) &&
                vv->ne[0] == d*nh && vv->ne[1] == nt && vv->ne[2] == 1 && vv->ne[3] == 1 && ggml_is_contiguous(vv) &&
                kv->type == GGML_TYPE_F32 && kv->nb[0] == sizeof(float) && kv->ne[0] == d*nh && kv->ne[1] == nt &&
                kv->ne[2] == 1 && kv->ne[3] == 1 && kv->nb[1] % 16 == 0 && ggml_cuda_is_aligned(kv, 16) &&
                kv->view_src != node && kv != node &&
                sv->type == GGML_TYPE_F16 && sk->type == GGML_TYPE_F16 && sv->ne[0] == d*nh && sk->ne[0] == d*nh &&
                sv->nb[0] == sizeof(half) && sk->nb[0] == sizeof(half) &&
                sv->src[1]->type == sk->src[1]->type && (sv->src[1]->type == GGML_TYPE_I64 || sv->src[1]->type == GGML_TYPE_I32) &&
                sv->src[1]->ne[0] == nt && sk->src[1]->ne[0] == nt && sv->src[1]->ne[1] == 1 && sk->src[1]->ne[1] == 1 &&
                ggml_cuda_tensor_use_count(cgraph, node) == 1 && !(node->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                (vv == node || (ggml_cuda_tensor_use_count(cgraph, vv) == 1 && !(vv->flags & GGML_TENSOR_FLAG_OUTPUT))) &&
                !overlap(sv, x) && !overlap(sv, kv) && !overlap(sk, x) && !overlap(sk, kv) && !overlap(sv, sk) &&
                !overlap(sv, sv->src[1]) && !overlap(sv, sk->src[1]) && !overlap(sk, sv->src[1]) && !overlap(sk, sk->src[1]);
            if (ok) {
                ggml_cuda_set_rows_kv_rms_args a;
                a.k = (const float *) kv->data;
                a.v = (const float *) x->data;
                a.k_idx = sk->src[1]->data;
                a.v_idx = sv->src[1]->data;
                a.k_dst = (char *) sk->data;
                a.v_dst = (char *) sv->data;
                a.k_s1  = kv->nb[1] / sizeof(float);
                a.v_s1  = x->nb[1] / sizeof(float);
                a.v_s2  = x->nb[2] / sizeof(float);
                a.k_idx_s = sk->src[1]->nb[0] / ggml_type_size(sk->src[1]->type);
                a.v_idx_s = sv->src[1]->nb[0] / ggml_type_size(sv->src[1]->type);
                a.k_dst_nb1 = sk->nb[1];
                a.v_dst_nb1 = sv->nb[1];
                a.d    = d;
                a.nh   = nh;
                a.ntok = nt;
                a.eps  = eps;
                a.idx_i64 = sv->src[1]->type == GGML_TYPE_I64;
                ggml_cuda_op_set_rows_kv_rms(*cuda_ctx, a);
                return last - i;
            }
        }
    }

    // (after the GLU fusions, which own gate/up pairs) dense repacked Q8_0 matvecs sharing their activation (grouped by graph_optimize)
    if (ggml_cuda_repack_q8_multi_ok(node)) {
        auto range_ovl = [](const ggml_tensor * p, const ggml_tensor * q) {
            const char * p0 = (const char *) p->data; const char * p1 = p0 + ggml_nbytes(p);
            const char * q0 = (const char *) q->data; const char * q1 = q0 + ggml_nbytes(q);
            return p0 < q1 && q0 < p1;
        };
        int n = 1;
        while (n < 3 && i + n < cgraph->n_nodes && ggml_cuda_repack_q8_multi_ok(cgraph->nodes[i + n]) &&
                cgraph->nodes[i + n]->src[1] == node->src[1] &&
                cgraph->nodes[i + n]->src[0]->ne[0] == node->src[0]->ne[0] &&
                (cgraph->nodes[i + n]->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            bool ovl = false;
            for (int k = 0; k < n; k++) {
                if (range_ovl(cgraph->nodes[i + k], cgraph->nodes[i + n])) {
                    ovl = true;
                    break;
                }
            }
            if (ovl) {
                break;
            }
            n++;
        }
        if (n >= 2) {
            ggml_cuda_mul_mat_repacked_multi(*cuda_ctx, cgraph->nodes + i, n);
            return n - 1;
        }
    }

#if defined(GGML_USE_HIP)
    // F32 single-column matvecs sharing their x (grouped by graph_optimize)
    if (ggml_cuda_f32_multi_ok(node) && ggml_cuda_info().devices[cuda_ctx->device].warp_size == 64) {
        auto range_ovl = [](const ggml_tensor * p, const ggml_tensor * q) {
            const char * p0 = (const char *) p->data; const char * p1 = p0 + ggml_nbytes(p);
            const char * q0 = (const char *) q->data; const char * q1 = q0 + ggml_nbytes(q);
            return p0 < q1 && q0 < p1;
        };
        int n = 1;
        while (n < 3 && i + n < cgraph->n_nodes && ggml_cuda_f32_multi_ok(cgraph->nodes[i + n]) &&
                cgraph->nodes[i + n]->src[1] == node->src[1] && (cgraph->nodes[i + n]->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            bool ovl = range_ovl(cgraph->nodes[i + n], node->src[1]);
            for (int k = 0; k < n && !ovl; k++) {
                ovl = range_ovl(cgraph->nodes[i + k], cgraph->nodes[i + n]);
            }
            if (ovl) {
                break;
            }
            n++;
        }
        if (range_ovl(node, node->src[1])) {
            n = 1;
        }
        bool aligned = (uintptr_t) node->src[1]->data % 16 == 0;
        for (int k = 0; k < n; k++) {
            aligned &= (uintptr_t) cgraph->nodes[i + k]->src[0]->data % 16 == 0;
        }
        if (n >= 2 && aligned) {
            f32_multi_args args = {};
            uint32_t waves = 0;
            for (int k = 0; k < 3; k++) {
                args.start[k] = waves;
                if (k < n) {
                    const ggml_tensor * mm = cgraph->nodes[i + k];
                    args.A[k]    = (const float *) mm->src[0]->data;
                    args.y[k]    = (float *) mm->data;
                    args.lda[k]  = mm->src[0]->nb[1] / sizeof(float);
                    args.rows[k] = (uint32_t) mm->src[0]->ne[1];
                    waves += args.rows[k];
                } else {
                    args.start[k] = UINT32_MAX;
                }
            }
            const int64_t ncols = node->src[1]->ne[1];
            if (ncols == 1) {
                gcn_f32_matvec_rows_multi<<<(waves + 3) / 4, 256, 0, cuda_ctx->stream()>>>(args, (const float *) node->src[1]->data);
            } else {
                const float * xd  = (const float *) node->src[1]->data;
                const int64_t sx1 = node->src[1]->nb[1] / sizeof(float);
                const dim3 grid((waves + 3) / 4);
                switch (ncols) {
                    case 2:  gcn_f32_matvec_rows_multi_nc<2><<<grid, 256, 0, cuda_ctx->stream()>>>(args, xd, sx1); break;
                    case 3:  gcn_f32_matvec_rows_multi_nc<3><<<grid, 256, 0, cuda_ctx->stream()>>>(args, xd, sx1); break;
                    case 4:  gcn_f32_matvec_rows_multi_nc<4><<<grid, 256, 0, cuda_ctx->stream()>>>(args, xd, sx1); break;
                    case 5:  gcn_f32_matvec_rows_multi_nc<5><<<grid, 256, 0, cuda_ctx->stream()>>>(args, xd, sx1); break;
                    case 6:  gcn_f32_matvec_rows_multi_nc<6><<<grid, 256, 0, cuda_ctx->stream()>>>(args, xd, sx1); break;
                    case 7:  gcn_f32_matvec_rows_multi_nc<7><<<grid, 256, 0, cuda_ctx->stream()>>>(args, xd, sx1); break;
                    case 8:  gcn_f32_matvec_rows_multi_nc<8><<<grid, 256, 0, cuda_ctx->stream()>>>(args, xd, sx1); break;
                    case 9:  gcn_f32_matvec_rows_multi_nc<9><<<grid, 256, 0, cuda_ctx->stream()>>>(args, xd, sx1); break;
                    case 10: gcn_f32_matvec_rows_multi_nc<10><<<grid, 256, 0, cuda_ctx->stream()>>>(args, xd, sx1); break;
                    case 11: gcn_f32_matvec_rows_multi_nc<11><<<grid, 256, 0, cuda_ctx->stream()>>>(args, xd, sx1); break;
                    case 12: gcn_f32_matvec_rows_multi_nc<12><<<grid, 256, 0, cuda_ctx->stream()>>>(args, xd, sx1); break;
                    case 13: gcn_f32_matvec_rows_multi_nc<13><<<grid, 256, 0, cuda_ctx->stream()>>>(args, xd, sx1); break;
                    case 14: gcn_f32_matvec_rows_multi_nc<14><<<grid, 256, 0, cuda_ctx->stream()>>>(args, xd, sx1); break;
                    case 15: gcn_f32_matvec_rows_multi_nc<15><<<grid, 256, 0, cuda_ctx->stream()>>>(args, xd, sx1); break;
                    default: gcn_f32_matvec_rows_multi_nc<16><<<grid, 256, 0, cuda_ctx->stream()>>>(args, xd, sx1); break;
                }
            }
            CUDA_CHECK(cudaGetLastError());
            return n - 1;
        }
    }
#endif // defined(GGML_USE_HIP)

    // Q8_0 MMVQ matvecs sharing their activation: the later ones (up to 3, within a window) run in this launch and
    // are skipped where they stand (mmvq_multi_pending). No node is moved, a different order changes which other
    // fusions match (with GGML_CUDA_MMVQ_MULTI_DEPS=1 graph_optimize keeps what lies in between allocated). A later
    // matvec is taken only if nothing in between touches its output memory or writes the activation. GCN only (tested
    // on gfx906).
    // Last in ggml_cuda_try_fuse, so that the fusions starting at the first matvec are tried before.
    if (cuda_ctx->mmvq_multi_pending.empty() &&
            cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_mmvq_multi_ok(node, ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
        const auto range_overlap = [](const ggml_tensor * t, const char * d0, const char * d1) {
            if (t == nullptr || t->data == nullptr || t->buffer == nullptr) {
                return false;
            }
            const char * t0 = (const char *) t->data;
            const char * t1 = t0 + ggml_backend_buft_get_alloc_size(t->buffer->buft, t);
            return t0 < d1 && d0 < t1;
        };
        int js[3];
        const int nj = ggml_cuda_mmvq_multi_candidates(cgraph, i, js);
        ggml_tensor * group[4] = { node };
        int n = 1;
        for (int c = 0; c < nj; ++c) {
            const int j = js[c];
            ggml_tensor * b = cgraph->nodes[j];
            if (!ggml_cuda_mmvq_multi_ok(b, cc) || b->buffer == nullptr || b->data == nullptr) {
                continue;
            }
            const char * d0 = (const char *) b->data;
            const char * d1 = d0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
            bool clash = range_overlap(node->src[1], d0, d1);
            for (int k = 0; k < n && !clash; ++k) {
                clash = range_overlap(group[k], d0, d1);
            }
            for (int k = i + 1; k < j && !clash; ++k) {
                const ggml_tensor * t = cgraph->nodes[k];
                clash = range_overlap(t, d0, d1);
                for (int s = 0; s < GGML_MAX_SRC && !clash; ++s) {
                    clash = range_overlap(t->src[s], d0, d1);
                }
            }
            if (!clash) {
                group[n++] = b;
            }
        }
        if (n >= 2) {
            for (int k = 1; k < n; ++k) {
                ggml_cuda_repack_xq_invalidate(*cuda_ctx, group[k]);
                cuda_ctx->mmvq_multi_pending.push_back(group[k]);
            }
            ggml_cuda_mul_mat_vec_q_multi(*cuda_ctx, group, n);
            return -1;
        }
    }

    return 0;
}

// ===== GFXPROF: env-gated per-op GPU timing (export GFXPROF=1) =====
// Serializes each op with HIP events to attribute GPU time per (op, src0
// type, shape). No-op overhead-free when GFXPROF is unset. Measurement
// aid only; not a production path.
#include <mutex>
#include <algorithm>
namespace gfxprof {
    static bool enabled() {
        static int e = -1;
        if (e < 0) { const char * s = getenv("GFXPROF"); e = (s && atoi(s)) ? 1 : 0; }
        return e == 1;
    }
    struct Acc { double ms = 0; unsigned long long calls = 0; double mac = 0; };
    static std::map<std::string, Acc> g_acc;
    static std::mutex g_mtx;
    static double node_mac(const ggml_tensor * node) {
        const ggml_tensor * s0 = node->src[0];
        const ggml_tensor * s1 = node->src[1];
        if (node->op == GGML_OP_MUL_MAT && s0 && s1) {
            return (double) s0->ne[0] * s0->ne[1] * s1->ne[1] * s1->ne[2] * s1->ne[3];
        }
        if (node->op == GGML_OP_MUL_MAT_ID && s0 && node->src[2]) {
            return (double) s0->ne[0] * s0->ne[1] * (double) ggml_nelements(node->src[2]);
        }
        return 0;
    }
    static std::string key(const ggml_tensor * node) {
        char buf[96];
        const ggml_tensor * s0 = node->src[0];
        if ((node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && s0) {
            snprintf(buf, sizeof buf, "%-11s t%-2d %lldx%lld",
                ggml_op_name(node->op), (int) s0->type,
                (long long) s0->ne[0], (long long) s0->ne[1]);
        } else {
            snprintf(buf, sizeof buf, "%s", ggml_op_name(node->op));
        }
        static const bool names = getenv("GFXPROF_NAMES") != nullptr;
        if (names) {
            // node name without the "-<layer>" suffix, e.g. "CONT [conv_input]"
            std::string nm = node->name;
            const size_t dash = nm.rfind('-');
            if (dash != std::string::npos && nm.find_first_not_of("0123456789", dash + 1) == std::string::npos) {
                nm.resize(dash);
            }
            if ((node->op == GGML_OP_CONT || node->op == GGML_OP_CPY) && node->src[0]) {
                // what is being copied: the root tensor behind the view chain
                const ggml_tensor * r = node->src[0];
                while (r->view_src) {
                    r = r->view_src;
                }
                nm += " <- ";
                nm += r->name;
                nm += " (";
                nm += ggml_op_desc(r);
                nm += ")";
            }
            return std::string(buf) + " [" + nm + "]";
        }
        return std::string(buf);
    }
    static void add(const ggml_tensor * node, float ms) {
        std::lock_guard<std::mutex> lk(g_mtx);
        Acc & a = g_acc[key(node)];
        a.ms += ms; a.calls++; a.mac += node_mac(node);
    }
    struct Reporter { ~Reporter() {
        if (!enabled() || g_acc.empty()) return;
        std::vector<std::pair<std::string, Acc>> v(g_acc.begin(), g_acc.end());
        std::sort(v.begin(), v.end(), [](const std::pair<std::string,Acc>&a, const std::pair<std::string,Acc>&b){ return a.second.ms > b.second.ms; });
        double tot = 0; for (auto & p : v) tot += p.second.ms;
        fprintf(stderr, "\n===== GFXPROF op breakdown (serialized GPU ms) =====\n");
        fprintf(stderr, "%-26s %8s %10s %9s %9s %6s\n", "op type KxN", "calls", "tot_ms", "ms/call", "TMAC/s", "pct");
        for (auto & p : v) {
            Acc & a = p.second;
            double tmac = (a.ms > 0 && a.mac > 0) ? (a.mac / (a.ms * 1e-3)) / 1e12 : 0;
            fprintf(stderr, "%-26s %8llu %10.1f %9.4f %9.2f %6.1f\n",
                p.first.c_str(), a.calls, a.ms, a.ms / (double) a.calls, tmac, 100.0 * a.ms / tot);
        }
        fprintf(stderr, "%-26s %8s %10.1f   (gfx906 int8 peak ~28 TMAC/s @1825MHz, 1 GPU)\n", "TOTAL", "", tot);
    }};
    static Reporter g_reporter;
}

static void ggml_cuda_graph_evaluate_and_capture(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const bool use_cuda_graph, const bool cuda_graph_update_required, const void * graph_key) {
    bool graph_evaluated_or_captured = false;

    // flag used to determine whether it is an integrated_gpu
    const bool integrated            = ggml_cuda_info().devices[cuda_ctx->device].integrated;

    ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();
    bool                         is_concurrent_event_active = false;
    ggml_cuda_concurrent_event * concurrent_event           = nullptr;
    bool                         should_launch_concurrent_events = false;

#ifdef USE_CUDA_GRAPH
    ggml_cuda_graph * graph      = use_cuda_graph ? cuda_ctx->cuda_graph(graph_key) : nullptr;
    const int         chunk_size = ggml_cuda_graph_chunk_size();
    int               chunk_end  = chunk_size;
    size_t            n_chunks   = 0;
#endif // USE_CUDA_GRAPH

    const auto try_launch_concurrent_event = [&](const ggml_tensor * node) {
        if (stream_ctx.concurrent_events.find(node) != stream_ctx.concurrent_events.end()) {
            concurrent_event = &stream_ctx.concurrent_events[node];

            is_concurrent_event_active = true;

            GGML_LOG_DEBUG("Launching %d streams at %s\n", concurrent_event->n_streams, node->name);

            cudaStream_t main_stream = cuda_ctx->stream();  // this should be stream 0
            GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
            CUDA_CHECK(cudaEventRecord(concurrent_event->fork_event, main_stream));

            for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                cudaStream_t stream = cuda_ctx->stream(cuda_ctx->device, i);
                CUDA_CHECK(cudaStreamWaitEvent(stream, concurrent_event->fork_event));
            }
        }
    };

    while (!graph_evaluated_or_captured) {
        // Only perform the graph execution if CUDA graphs are not enabled, or we are capturing the graph.
        // With the use of CUDA graphs, the execution will be performed by the graph launch.
        if (!use_cuda_graph || cuda_graph_update_required) {
            [[maybe_unused]] int prev_i = 0;

            if (stream_ctx.concurrent_events.size() > 0) {
                should_launch_concurrent_events = true;
                for (const auto & [tensor, event] : stream_ctx.concurrent_events) {
                    should_launch_concurrent_events = should_launch_concurrent_events && event.is_valid();
                }
            }

            if (should_launch_concurrent_events) {
                // Restore original node order within each concurrent region to enable fusion within streams

                std::unordered_map<const ggml_tensor *, int> node_to_idx;
                node_to_idx.reserve(cgraph->n_nodes);
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    node_to_idx[cgraph->nodes[i]] = i;
                }

                for (auto & [fork_node, event] : stream_ctx.concurrent_events) {
                    // Find positions of all nodes from this event in the current graph
                    std::vector<int> positions;
                    positions.reserve(event.original_order.size());

                    bool all_found = true;
                    for (const ggml_tensor * orig_node : event.original_order) {
                        auto it = node_to_idx.find(orig_node);
                        if (it != node_to_idx.end()) {
                            positions.push_back(it->second);
                        } else {
                            all_found = false;
                            break;
                        }
                    }

                    if (!all_found || positions.size() != event.original_order.size()) {
                        continue;
                    }

                    // Sort positions to get contiguous range
                    std::vector<int> sorted_positions = positions;
                    std::sort(sorted_positions.begin(), sorted_positions.end());

                    bool is_contiguous = true;
                    for (size_t i = 1; i < sorted_positions.size(); ++i) {
                        if (sorted_positions[i] != sorted_positions[i-1] + 1) {
                            is_contiguous = false;
                            break;
                        }
                    }

                    if (!is_contiguous) {
                        continue;
                    }

                    // Restore original order at the sorted positions
                    int start_pos = sorted_positions[0];
                    for (size_t i = 0; i < event.original_order.size(); ++i) {
                        cgraph->nodes[start_pos + i] = const_cast<ggml_tensor *>(event.original_order[i]);
                    }
                }
            } else {
                stream_ctx.concurrent_events.clear();
            }

            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
#ifdef USE_CUDA_GRAPH
                // fused nodes are skipped together, so a cut never splits a fusion
                // a concurrent region must join before its capture can end
                if (use_cuda_graph && chunk_size > 0 && i >= chunk_end && !is_concurrent_event_active && !ggml_cuda_internal_async_open(*cuda_ctx)) {
                    ggml_cuda_graph_launch_chunk(cuda_ctx, graph, n_chunks++);
                    CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
                    chunk_end = i + chunk_size;
                }
#endif // USE_CUDA_GRAPH
                if (is_concurrent_event_active) {
                    GGML_ASSERT(concurrent_event);

                    if (node == concurrent_event->join_node) {
                        cuda_ctx->curr_stream_no = 0;
                        for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                            // Wait on join events of forked streams in the main stream
                            CUDA_CHECK(cudaEventRecord(concurrent_event->join_events[i - 1],
                                                       cuda_ctx->stream(cuda_ctx->device, i)));
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), concurrent_event->join_events[i - 1]));
                        }

                        is_concurrent_event_active = false;
                        concurrent_event           = nullptr;
                    } else {
                        GGML_ASSERT (concurrent_event->stream_mapping.find(node) != concurrent_event->stream_mapping.end());
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                } else if (i - prev_i > 1) {
                    //the previous node was fused
                    const ggml_tensor * prev_node = cgraph->nodes[i - 1];
                    try_launch_concurrent_event(prev_node);

                    if (is_concurrent_event_active) {
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                }

                prev_i = i;

                if (ggml_cuda_is_view_or_noop(node)) {
                    continue;
                }

                if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }

                // a recurrent-state gather read in place by its gated_delta_net or its fused conv step
                if (node->op == GGML_OP_GET_ROWS && (ggml_cuda_gdn_state_gather_elidable(cgraph, node) ||
                        ggml_cuda_conv_state_gather_elidable(cgraph, node))) {
                    continue;
                }

                // already computed by an earlier ggml_cuda_mul_mat_vec_q_multi launch
                if (!cuda_ctx->mmvq_multi_pending.empty()) {
                    auto & pend = cuda_ctx->mmvq_multi_pending;
                    auto it = std::find(pend.begin(), pend.end(), node);
                    if (it != pend.end()) {
                        pend.erase(it);
                        continue;
                    }
                }

                ggml_cuda_repack_xq_invalidate(*cuda_ctx, node);
                cuda_ctx->q8_1_cache.invalidate(node);
                cuda_ctx->cur_cgraph = cgraph;
                ggml_cuda_internal_async_join(*cuda_ctx, node);

                int nodes_to_skip = ggml_cuda_try_fuse(cuda_ctx, cgraph, i, is_concurrent_event_active);
                if (nodes_to_skip < 0) {
                    continue; // node computed, no neighbours taken
                }

                // only the first node of a fused group can join
                for (int j = i + 1; j <= i + nodes_to_skip; ++j) {
                    GGML_ASSERT(!ggml_cuda_internal_async_reads(*cuda_ctx, cgraph->nodes[j]));
                }

                if (nodes_to_skip != 0) {
                    for (int j = 1; j <= nodes_to_skip; ++j) {
                        ggml_tensor * skipped = cgraph->nodes[i + j];
                        ggml_cuda_repack_xq_invalidate(*cuda_ctx, skipped, false, cgraph->nodes[i + nodes_to_skip]);
                        cuda_ctx->q8_1_cache.invalidate(skipped);
                        if (!cuda_ctx->mmvq_multi_pending.empty()) {
                            auto & pend = cuda_ctx->mmvq_multi_pending;
                            pend.erase(std::remove(pend.begin(), pend.end(), skipped), pend.end());
                        }
                    }
#ifdef GGML_CUDA_DEBUG
                    const int last_fused = i + nodes_to_skip;
                    GGML_LOG_INFO("nodes_fused: %d, first: %s (%s), last: %s (%s)\n",
                            nodes_to_skip + 1, ggml_op_name(node->op), node->name,
                            ggml_op_name(cgraph->nodes[last_fused]->op), cgraph->nodes[last_fused]->name);
#endif
                    i += nodes_to_skip;
                    continue;
                }
#ifndef NDEBUG
                // On integrated GPUs (APUs, e.g. RDNA3.5) the scheduler may place a
                // node's output on the host-visible buffer, which the compute path
                // handles. Allow that here, mirroring the src-tensor check below.
                assert(node->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                       (integrated && ggml_backend_buft_is_cuda_host(node->buffer->buft)));
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (node->src[j] != nullptr) {
                        assert(node->src[j]->buffer);
                        assert(node->src[j]->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                               ggml_backend_buft_is_cuda_repack(node->src[j]->buffer->buft) ||
                               (integrated && ggml_backend_buft_is_cuda_host(node->src[j]->buffer->buft)));
                    }
                }
#else
                GGML_UNUSED(integrated);
#endif  // NDEBUG

                bool ok;
                bool prof_node = gfxprof::enabled();
#ifdef USE_CUDA_GRAPH
                if (prof_node && use_cuda_graph) {
                    prof_node = false;
                }
#endif
                if (prof_node) {
                    ggml_cuda_set_device(cuda_ctx->device);
                    cudaStream_t s = cuda_ctx->stream();
                    cudaEvent_t e0, e1;
#ifdef GGML_USE_HIP
                    (void) hipEventCreate(&e0);
                    (void) hipEventCreate(&e1);
#else
                    (void) cudaEventCreate(&e0);
                    (void) cudaEventCreate(&e1);
#endif
                    (void) cudaEventRecord(e0, s);
                    ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                    (void) cudaEventRecord(e1, s);
                    (void) cudaEventSynchronize(e1);
                    float ms = 0;
#ifdef GGML_USE_HIP
                    (void) hipEventElapsedTime(&ms, e0, e1);
#else
                    (void) cudaEventElapsedTime(&ms, e0, e1);
#endif
                    (void) cudaEventDestroy(e0); (void) cudaEventDestroy(e1);
                    gfxprof::add(node, ms);
                } else {
                    ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                }
                if (!ok) {
                    GGML_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
                }
                GGML_ASSERT(ok);

                if (!is_concurrent_event_active) {
                    try_launch_concurrent_event(node);
               }
            }

            ggml_cuda_internal_async_join(*cuda_ctx, nullptr);
        }
        // every conv_store deferred to a later conv (ggml_cuda_defer_conv_store) ran with it
        GGML_ASSERT(cuda_ctx->conv_store_pending.empty());

#ifdef USE_CUDA_GRAPH
        if (use_cuda_graph && cuda_graph_update_required) { // End CUDA graph capture
            ggml_cuda_graph_launch_chunk(cuda_ctx, graph, n_chunks++);

            // drop the chunks left over from a longer graph
            for (size_t i = n_chunks; i < graph->instances.size(); ++i) {
                CUDA_CHECK(cudaGraphExecDestroy(graph->instances[i]));
            }
            graph->instances.resize(n_chunks);
            graph_evaluated_or_captured = true; // CUDA graph has been captured

            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                ggml_cuda_lock_cv.notify_all();
            }
        } else {
            graph_evaluated_or_captured = true; // ggml graph has been directly evaluated
        }
    }

    if (use_cuda_graph && !cuda_graph_update_required) {
        // the chunks were launched during capture, otherwise launch them here
        for (cudaGraphExec_t instance : graph->instances) {
            CUDA_CHECK(cudaGraphLaunch(instance, cuda_ctx->stream()));
        }
#else
        GGML_UNUSED(graph_key);
        graph_evaluated_or_captured = true;
#endif  // USE_CUDA_GRAPH
    }
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_set_enabled(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (graph->instances.empty()) {
        if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA) {
            if (!graph->disable_due_to_gpu_arch && ggml_cuda_graph_debug_enabled()) {
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to GPU architecture\n", __func__);
            }
            graph->disable_due_to_gpu_arch = true;
        }
    }

    return graph->is_enabled();
}
#endif // USE_CUDA_GRAPH

static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    ggml_cuda_set_device(cuda_ctx->device);
    cuda_ctx->graph_gen++; // invalidates the repack routing cache
    cuda_ctx->conv_store_pending.clear();

    // q8_1 buffers are only reusable within one graph evaluation
    cuda_ctx->q8_1_cache.clear();
    cuda_ctx->mmvq_multi_pending.clear();

    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;
    const void * graph_key = nullptr;

#ifdef USE_CUDA_GRAPH
    graph_key = ggml_cuda_graph_get_key(cgraph);

    ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);

    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
    if (graph->is_enabled()) {
        // graph->uid is set only for a compatible graph (see ggml_cuda_graph_update_required), so a reused graph needs no new check
        const bool graph_reused     = cgraph->uid != 0 && cgraph->uid == graph->uid;
        const bool graph_compatible = graph_reused || ggml_cuda_graph_check_compability(cgraph);
        if (graph_compatible) {
            const bool properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph);

            if (!graph->warmup_complete) {
                // Warmup: need at least 2 calls with no property change on the 2nd call
                if (!properties_changed) {
                    graph->warmup_complete = true;
                    if (ggml_cuda_graph_debug_enabled()) {
                        GGML_LOG_DEBUG("%s: CUDA graph warmup complete\n", __func__);
                    }
                    use_cuda_graph = true;
                    cuda_graph_update_required = true;
                }
                // else: properties changed or first call - execute directly (use_cuda_graph stays false)
            } else {
                // Post-warmup: normal CUDA graph operation
                if (properties_changed) {
                    // Properties changed - reset warmup, execute directly until stable again
                    graph->warmup_complete = false;
                    if (ggml_cuda_graph_debug_enabled()) {
                        GGML_LOG_DEBUG("%s: CUDA graph warmup reset\n", __func__);
                    }
                } else {
                    use_cuda_graph = true;
                    cuda_graph_update_required = graph->instances.empty();
                }
            }
        }
    }
#endif // USE_CUDA_GRAPH

    if (use_cuda_graph && cuda_graph_update_required) {
        // Start CUDA graph capture
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
        }

        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
    }

    ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);

    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaEventRecord((cudaEvent_t)event->context, cuda_ctx->stream()));
}

static void ggml_backend_cuda_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    if (ggml_backend_is_cuda(backend)) {
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), (cudaEvent_t)event->context, 0));
    } else {
#if 0
        // untested
        auto wait_fn = [](void * user_data) {
            ggml_backend_event_t event = (ggml_backend_event_t)user_data;
            ggml_backend_event_synchronize(event);
        };

        CUDA_CHECK(cudaLaunchHostFunc(cuda_ctx->stream(), wait_fn, event));
#endif
        GGML_ABORT("fatal error");
    }
}

static void ggml_backend_cuda_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    const bool disable_fusion = ggml_cuda_fusion_disabled();

    // move dense repacked Q8_0 / F32 matvecs that read the same activation next to each other so
    // ggml_cuda_try_fuse can run them in one launch (runs before allocation; a moved node only
    // needs its weight and that activation, both available at the earlier position)
    if (!disable_fusion) {
        auto root_base = [](const ggml_tensor * t) {
            while (t->view_src != nullptr) {
                t = t->view_src;
            }
            return t;
        };
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            ggml_tensor * a = cgraph->nodes[i];
            const int kind = ggml_cuda_repack_q8_multi_group(a) ? 1 : (ggml_cuda_f32_multi_group(a) ? 2 : 0);
            if (kind == 0) {
                continue;
            }
            const ggml_tensor * x_base = root_base(a->src[1]);
            int placed = i;
            for (int j = i + 1; j < cgraph->n_nodes && placed - i < 2; ++j) {
                ggml_tensor * b = cgraph->nodes[j];
                if (!ggml_cuda_is_view_or_noop(b) && root_base(b) == x_base) {
                    break; // an intervening compute op mutates a->src[1] in place
                }
                const bool same_kind = kind == 1 ? ggml_cuda_repack_q8_multi_group(b) : ggml_cuda_f32_multi_group(b);
                if (b->src[1] != a->src[1] || !same_kind || b->src[0]->ne[0] != a->src[0]->ne[0]) {
                    continue;
                }
                for (int k = j; k > placed + 1; --k) {
                    cgraph->nodes[k] = cgraph->nodes[k - 1];
                }
                cgraph->nodes[++placed] = b;
            }
            i = placed;
        }
    }

    // GGML_CUDA_MMVQ_MULTI_DEPS=1: what the nodes between a matvec and the later ones it runs with read or write stays
    // allocated until those, so that their outputs, written early by ggml_cuda_mul_mat_vec_q_multi, cannot share memory
    // with it. Groups then form in every Inkling pass (tg +2.8% on the MI50) at the cost of a larger compute buffer
    // (+132 MiB at ub512), and the moved layout changes which memory-range-gated fusions apply (logits not
    // byte-identical, KLD unchanged). Off, a group forms only where the allocator left the memory free.
    static const bool mmvq_multi_deps = getenv("GGML_CUDA_MMVQ_MULTI_DEPS") != nullptr;
    if (!disable_fusion && mmvq_multi_deps && GGML_CUDA_CC_IS_GCN(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            int js[3];
            const int nj = ggml_cuda_mmvq_multi_candidates(cgraph, i, js);
            for (int c = 0; c < nj; ++c) {
                ggml_tensor * b = cgraph->nodes[js[c]];
                for (int k = i + 1; k < js[c]; ++k) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[k], b);
                    for (int s = 0; s < GGML_MAX_SRC; ++s) {
                        if (cgraph->nodes[k]->src[s]) {
                            params->add_alloc_dep(params->user_data, cgraph->nodes[k]->src[s], b);
                        }
                    }
                }
            }
            if (nj > 0) {
                i = js[nj - 1];
            }
        }
    }

    auto add_alloc_deps = [&](size_t start, size_t last_node) {

        for (size_t i = start; i < last_node; ++i) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[i], cgraph->nodes[last_node]);

            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (cgraph->nodes[i]->src[j]) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[j], cgraph->nodes[last_node]);
                }
            }
        }
    };

    if (!disable_fusion) {
        ggml_cuda_conv_step_graph_optimize(cgraph);

        // add alloc deps for performance positive fusions. This may increase the overall compute buffer size.
        // TODO: consolidate fusion paths in graph_optimize and graph_compute
        ggml_cuda_set_device(cuda_ctx->device);
        static const bool rel_bias_gemm_off = getenv("GGML_CUDA_NO_REL_BIAS_FUSION") != nullptr ||
            getenv("GGML_CUDA_NO_REL_BIAS_GEMM_FUSION") != nullptr;
        if (!rel_bias_gemm_off) {
            ggml_cuda_rel_bias_gemm_reorder(cgraph, params, ggml_cuda_info().devices[cuda_ctx->device].cc,
                ggml_cuda_info().devices[cuda_ctx->device].warp_size);
        }
        for (int i = 0; i + 5 < cgraph->n_nodes; ++i) {
            if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID) {
                continue;
            }
            for (int j = i + 3; j + 2 < cgraph->n_nodes; ++j) {
                if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[j + 1]->op == GGML_OP_MUL_MAT_ID) {
                    break;
                }
                if (cgraph->nodes[j]->op != GGML_OP_MUL_MAT || !ggml_cuda_match_shared_expert(cgraph, i, j)) {
                    continue;
                }
                // Group both outputs before allocation so the shared result cannot alias intervening nodes.
                std::rotate(cgraph->nodes + i + 3, cgraph->nodes + j, cgraph->nodes + j + 3);
                ggml_tensor * up = cgraph->nodes[i + 2]->src[1];
                params->add_alloc_dep(params->user_data, up->src[1], cgraph->nodes[i + 5]);
                params->add_alloc_dep(params->user_data, up->src[2], cgraph->nodes[i + 5]);
                i += 5;
                break;
            }
        }
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            // Keep the inputs of the fused gate/up/GLU MMQ kernel alive until the GLU so that they cannot alias its output (under op offload the weights are buffer copies).
            if (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
                ggml_tensor * glu  = cgraph->nodes[i + 2];
                ggml_tensor * gate = glu->src[0];
                ggml_tensor * up   = glu->src[1];
                const bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) || (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);
                if (ok && ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, cuda_ctx->device)) {
                    add_alloc_deps(i, i + 2);
                    i += 2;
                    continue;
                }
            }
            // Same with the NVFP4 scales: MUL_MAT(gate), MUL(gate scale), MUL_MAT(up), MUL(up scale), GLU.
            if (i + 4 < cgraph->n_nodes && cgraph->nodes[i + 4]->op == GGML_OP_GLU) {
                ggml_tensor * glu        = cgraph->nodes[i + 4];
                ggml_tensor * gate_scale = cgraph->nodes[i + 1];
                ggml_tensor * up_scale   = cgraph->nodes[i + 3];
                if (glu->src[0] == gate_scale && glu->src[1] == up_scale &&
                        ggml_cuda_mul_mat_q_fusion_matches(cgraph->nodes[i + 2], cgraph->nodes[i], glu, cuda_ctx->device, up_scale, gate_scale) &&
                        ggml_cuda_get_mul_mat_scale(gate_scale, cgraph->nodes[i]) && ggml_cuda_get_mul_mat_scale(up_scale, cgraph->nodes[i + 2])) {
                    add_alloc_deps(i, i + 4);
                    i += 4;
                    continue;
                }
            }
            // Same with per-expert NVFP4 scales: MUL_MAT_ID, RESHAPE, REPEAT, GET_ROWS, MUL for gate and for up, GLU.
            if (i + 10 < cgraph->n_nodes && cgraph->nodes[i + 10]->op == GGML_OP_GLU) {
                ggml_tensor * glu        = cgraph->nodes[i + 10];
                ggml_tensor * gate_scale = cgraph->nodes[i + 4];
                ggml_tensor * up_scale   = cgraph->nodes[i + 9];
                if (glu->src[0] == gate_scale && glu->src[1] == up_scale &&
                        ggml_cuda_mul_mat_q_fusion_matches(cgraph->nodes[i + 5], cgraph->nodes[i], glu, cuda_ctx->device, up_scale, gate_scale) &&
                        ggml_cuda_get_mul_mat_id_scale(cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3], gate_scale, cgraph->nodes[i]) &&
                        ggml_cuda_get_mul_mat_id_scale(cgraph->nodes[i + 6], cgraph->nodes[i + 7], cgraph->nodes[i + 8], up_scale, cgraph->nodes[i + 5])) {
                    add_alloc_deps(i, i + 10);
                    i += 10;
                    continue;
                }
            }

            // a conv_store deferred to its short convolution (ggml_cuda_defer_conv_store): the fold reads the CONCAT's
            // sources, so they stay allocated until the conv. Not until its output: b is a view of the residual, which
            // the output then could not replace, and the output would land on the CONCAT the resid fusion reads
            if (cgraph->nodes[i]->op == GGML_OP_SSM_CONV && cgraph->nodes[i]->src[0]->op == GGML_OP_CONCAT &&
                    cgraph->nodes[i]->src[1]->ne[0] == 4) {
                ggml_tensor * cat = cgraph->nodes[i]->src[0];
                params->add_alloc_dep(params->user_data, cat->src[0], cgraph->nodes[i]);
                params->add_alloc_dep(params->user_data, cat->src[1], cgraph->nodes[i]);
            }

            // keep DFlash2 conv inputs alive until the fused conv output is written
            {
                ggml_cuda_dflash2_conv_match df2_conv;
                if (ggml_cuda_match_dflash2_conv(cgraph, i, df2_conv)) {
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(df2_conv.hidden),  df2_conv.dst);
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(df2_conv.dynamic), df2_conv.dst);
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(df2_conv.base),    df2_conv.dst);
                    i += 19;
                    continue;
                }
            }

            // keep the view an elided CONT reads alive until the RMS_NORM+MUL output is written
            if (ggml_cuda_match_cont_rms_norm_mul(cgraph, i)) {
                params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[0], cgraph->nodes[i + 2]);
                i += 2;
                continue;
            }

            ggml_cuda_moe_weighted_reduction_match match;
            if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), match.dst);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), match.dst);
                if (match.expert_scale != nullptr) {
                    params->add_alloc_dep(
                        params->user_data, const_cast<ggml_tensor *>(match.expert_scale), match.dst);
                    // the reduction may read the ids of an elided GET_ROWS of the scales (ggml_cuda_match_moe_scale_gather)
                    if (match.expert_scale->op == GGML_OP_GET_ROWS) {
                        params->add_alloc_dep(params->user_data, match.expert_scale->src[1], match.dst);
                        // and the scales under its REPEAT, when they are computed (weights are never reused)
                        const ggml_tensor * rep = match.expert_scale->src[0];
                        if (rep->op == GGML_OP_REPEAT && !ggml_cuda_is_weight(rep->src[0])) {
                            params->add_alloc_dep(params->user_data, rep->src[0], match.dst);
                        }
                    }
                }
                i += match.node_count - 1;
            }

            if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
                    cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
                ggml_cuda_topk_moe_args args;
                const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
                std::vector<ggml_op>    ops;
                ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

                const ggml_tensor * node = cgraph->nodes[i];

                if (can_fuse) {
                    const ggml_tensor * logits  = node->src[0];
                    ggml_tensor *       weights = nullptr;
                    ggml_tensor *       ids     = nullptr;

                    if (!args.delayed_softmax) {
                        int out_nodes[2];  // nodes which can't be elided

                        if (args.sigmoid) {
                            ops.insert(ops.end(), { GGML_OP_UNARY });
                        } else if (args.sqrt_softplus) {
                            ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                        } else {
                            ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                        }
                        const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                        if (args.prob_bias) {
                            ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                                    GGML_OP_GET_ROWS });
                            out_nodes[0] = i_probs + 4;
                        } else {
                            ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                            out_nodes[0] = i_probs + 3;
                        }
                        ids = cgraph->nodes[out_nodes[0]];

                        if (args.norm) {
                            ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS,
                                                    args.norm_eps ? GGML_OP_SCALE : GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE });
                        }
                        if (args.scale) {
                            ops.insert(ops.end(), { GGML_OP_SCALE });
                        }

                        weights      = cgraph->nodes[i + ops.size() - 1];
                        out_nodes[1] = i + ops.size() - 1;

                        if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                                ggml_cuda_should_use_topk_moe(node, logits, weights, ids) &&
                                (!args.norm_eps || weights->ne[1] <= WARP_SIZE)) {

                            add_alloc_deps(i, i + ops.size());
                            i += ops.size() - 1;
                        }
                    }
                }
            }
        }
    }

#ifdef USE_CUDA_GRAPH
    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    const bool use_cuda_graph = ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);
#else
    const bool use_cuda_graph = false;
    GGML_UNUSED(cuda_ctx);
    GGML_UNUSED(cgraph);
#endif

    static bool enable_graph_optimization = [] {
        const char * env     = getenv("GGML_CUDA_GRAPH_OPT");
        return env != nullptr && atoi(env) == 1;
    }();

    if (!enable_graph_optimization) {
        return;
    }

    ggml_cuda_stream_context & stream_context = cuda_ctx->stream_context();
    stream_context.reset();

    if (!use_cuda_graph) {
        return;
    }

    ggml_cuda_set_device(cuda_ctx->device);

    // number of out-degrees for a particular node
    std::unordered_map<const ggml_tensor *, int> fan_out;
    // reverse mapping of node to index in the cgraph
    std::unordered_map<const ggml_tensor *, int> node_indices;

    const auto & is_noop = [](const ggml_tensor * node) -> bool {
        return ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
               node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE;
    };

    const auto & depends_on = [](const ggml_tensor * dst, const ggml_tensor * src) -> bool {
        for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
            if (dst->src[s] == src) {
                return true;
            }
        }
        // implicit dependency if they view the same tensor
        const ggml_tensor * dst2 = dst->view_src ? dst->view_src : dst;
        const ggml_tensor * src2 = src->view_src ? src->view_src : src;
        if (dst2 == src2) {
            return true;
        }
        return false;
    };

    for (int node_idx = 0; node_idx < cgraph->n_nodes; node_idx++) {
        const ggml_tensor * node = cgraph->nodes[node_idx];
        node_indices[node]       = node_idx;

        if (is_noop(node)) {
            continue;
        }
        for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
            const ggml_tensor * src = cgraph->nodes[node_idx]->src[src_idx];
            //TODO: check why nrows > 1 fails
            if (node && !is_noop(node) && ggml_nrows(node) <= 1) {
                fan_out[src] += 1;
            }
        }
    }

    // Target Q, K, V for concurrency
    // this is a more general way to find nodes which can be candidates for concurrency (although it has not been tested for anything else):
    // 1. find fan-out (fork) nodes where the same input is used at least N times (in QKV, it would be "attn-norm")
    // 2. find the join node, where 2 or more of the outputs are required (in QKV, this would "KQ" or "flash-attn")
    // 3. account for all branches from the fork to the join
    // 4. To extend lifetimes of the tensors, we interleave the branches (see below for more details)
    // 5. save the original cgraph and restore it in graph_compute, to enable fusion within streams
    // See discussion: https://github.com/ggml-org/llama.cpp/pull/16991#issuecomment-3522620030

    const int min_fan_out = 3;
    const int max_fan_out = 3;

    // store {fork_idx, join_idx}
    std::vector<std::pair<int, int>> concurrent_node_ranges;

    for (const auto & [root_node, count] : fan_out) {
        if (count >= min_fan_out && count <= max_fan_out) {
            const int root_node_idx = node_indices[root_node];

            // only optimize for attn_norm
            // TODO: make this more generic
            if (!strstr(root_node->name, "attn_norm")) {
                continue;
            }

            bool is_part_of_event = false;
            for (const auto & [start, end] : concurrent_node_ranges) {
                if (root_node_idx >= start && root_node_idx <= end) {
                    is_part_of_event = true;
                }
            }

            if (is_part_of_event) {
                continue;
            }

            std::vector<std::vector<const ggml_tensor *>> nodes_per_branch;
            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * node = cgraph->nodes[i];
                if (!is_noop(node) && depends_on(node, root_node)) {
                    nodes_per_branch.push_back({ node });
                }
            }

            GGML_ASSERT(nodes_per_branch.size() == (size_t) count);

            //find the join point
            const ggml_tensor * join_node = nullptr;

            const auto & belongs_to_branch = [&](const ggml_tensor *                      node,
                                                 const std::vector<const ggml_tensor *> & branch) -> bool {
                for (const ggml_tensor * n : branch) {
                    if (depends_on(node, n)) {
                        return true;
                    }
                }
                return false;
            };

            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * curr_node = cgraph->nodes[i];

                int num_joins = 0;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    if (belongs_to_branch(curr_node, nodes_per_branch[branch_idx])) {
                        num_joins++;
                    }
                }

                if (num_joins >= 2) {
                    join_node = curr_node;
                    break;
                }

                bool found_branch = false;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    std::vector<const ggml_tensor *> & branch_vec = nodes_per_branch[branch_idx];
                    if (belongs_to_branch(curr_node, branch_vec)) {
                        //continue accumulating
                        if (std::find(branch_vec.begin(), branch_vec.end(), curr_node) == branch_vec.end()) {
                            branch_vec.push_back(curr_node);
                        }
                        found_branch = true;
                    }
                }

                if (!found_branch && is_noop(curr_node)) {
                    // we can put it in any branch because it will be ignored
                    nodes_per_branch[0].push_back({ curr_node });
                }
            }

            if (join_node) {
                //Create ggml_cuda_concurrent_event
                ggml_cuda_concurrent_event concurrent_event(nodes_per_branch.size());
                concurrent_event.join_node = join_node;

                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    for (const ggml_tensor * n : nodes_per_branch[branch_idx]) {
                        concurrent_event.stream_mapping[n] = branch_idx + 1;
                    }
                }

                int fork_node_idx = node_indices[root_node];
                int join_node_idx = node_indices[join_node];

                int       current_branch_idx = 0;
                int       current_node_idx   = fork_node_idx + 1;
                const int n_branches         = nodes_per_branch.size();

                int total_branch_nodes = 0;
                for (std::vector<const ggml_tensor *> branch_nodes : nodes_per_branch) {
                    total_branch_nodes += branch_nodes.size();
                }

                // there are other nodes in the middle which are unaccounted for
                // usually (cpy) nodes, then ignore this fork
                if (join_node_idx - fork_node_idx - 1 != total_branch_nodes) {
                    GGML_LOG_DEBUG(
                        "Skipping %s because the number of nodes in the middle is not equal to the total number of "
                        "branch nodes %d != %d\n",
                        root_node->name, join_node_idx - fork_node_idx - 1, total_branch_nodes);
                    continue;
                }

                // Save the original order of nodes in this region before interleaving
                // This is used later to restore grouping for fusion within streams
                concurrent_event.original_order.reserve(total_branch_nodes);
                for (int i = fork_node_idx + 1; i < join_node_idx; ++i) {
                    concurrent_event.original_order.push_back(cgraph->nodes[i]);
                }

                std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> & concurrent_events = cuda_ctx->stream_context().concurrent_events;
                GGML_ASSERT(concurrent_events.find(root_node) == concurrent_events.end());
                concurrent_events.emplace(root_node, std::move(concurrent_event));
                GGML_LOG_DEBUG("Adding stream at node %s %p\n", root_node->name, root_node);
                concurrent_node_ranges.emplace_back(fork_node_idx, join_node_idx);

                // interleave tensors to extend lifetimes so that ggml graph doesn't recycle them
                // example transformation:
                // [attn-norm, QMul, QNorm, QRope, KMul, KNorm, KRope, VMul, attn] ->
                // [attn-norm, QMul, KMul, VMul, QNorm, VNorm, QRope, KRope, attn]
                while (current_node_idx < join_node_idx) {
                    std::vector<const ggml_tensor *> & branch_nodes = nodes_per_branch[current_branch_idx];

                    bool has_node = false;
                    for (std::vector<const ggml_tensor *> branch_node : nodes_per_branch) {
                        has_node |= branch_node.size() > 0;
                    }

                    GGML_ASSERT(has_node);

                    if (branch_nodes.empty()) {
                        current_branch_idx = (current_branch_idx + 1) % n_branches;
                        continue;
                    }

                    cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                    current_node_idx++;
                    branch_nodes.erase(branch_nodes.begin());

                    // append all empty nodes
                    while (!branch_nodes.empty() && is_noop(branch_nodes.front())) {
                        cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                        current_node_idx++;
                        branch_nodes.erase(branch_nodes.begin());
                    }

                    current_branch_idx = (current_branch_idx + 1) % n_branches;
                }
            }
        }
    }
}

static const ggml_backend_i ggml_backend_cuda_interface = {
    /* .get_name                = */ ggml_backend_cuda_get_name,
    /* .free                    = */ ggml_backend_cuda_free,
    /* .set_tensor_async        = */ ggml_backend_cuda_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_cuda_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_cuda_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_cuda_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ ggml_backend_cuda_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_cuda_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_cuda_graph_compute,
    /* .event_record            = */ ggml_backend_cuda_event_record,
    /* .event_wait              = */ ggml_backend_cuda_event_wait,
    /* .graph_optimize          = */ ggml_backend_cuda_graph_optimize,
};

static ggml_guid_t ggml_backend_cuda_guid() {
    static ggml_guid guid = { 0x2c, 0xdd, 0xe8, 0x1c, 0x65, 0xb3, 0x65, 0x73, 0x6a, 0x12, 0x88, 0x61, 0x1c, 0xc9, 0xdc, 0x25 };
    return &guid;
}

bool ggml_backend_is_cuda(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cuda_guid());
}

int ggml_backend_cuda_get_device_count() {
    return ggml_cuda_info().device_count;
}

static std::string ggml_cuda_device_description(int device) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(device)));

    const ggml_cuda_device_info & info = ggml_cuda_info();
    std::string description = prop.name;
    if (info.device_count > info.physical_device_count) {
        description += " (dev p" + std::to_string(info.devices[device].physical_device) +
                       "/v" + std::to_string(info.devices[device].virtual_index) + ")";
    }
    return description;
}

void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size) {
    snprintf(description, description_size, "%s", ggml_cuda_device_description(device).c_str());
}

static int ggml_cuda_physical_device_share_count(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_share_count;
}

void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total) {
    ggml_cuda_set_device(device);

    CUDA_CHECK(cudaMemGetInfo(free, total));

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(device);
    *free  /= share_count;
    *total /= share_count;
}

bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size) {
    if (!ggml_cuda_register_host_enabled()) {
        return false;
    }

#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP)
    cudaError_t err = cudaHostRegister(buffer, size, cudaHostRegisterPortable | cudaHostRegisterReadOnly);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();

        GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    GGML_UNUSED(buffer);
    GGML_UNUSED(size);
    return false;
#endif // CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA)
}

void ggml_backend_cuda_unregister_host_buffer(void * buffer) {
    if (!ggml_cuda_register_host_enabled()) {
        return;
    }

    cudaError_t err = cudaHostUnregister(buffer);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
    }
}


// backend device

struct ggml_backend_cuda_device_context {
    int device;
    std::string name;
    std::string description;
    std::string pci_bus_id;
    int op_offload_min_batch_size;
};

static const char * ggml_backend_cuda_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_cuda_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->description.c_str();
}

#if defined(__linux__)
// Helper function to get available memory from /proc/meminfo for UMA systems
static bool ggml_backend_cuda_get_available_uma_memory(long * available_memory_kb, long * free_swap_kb) {
    FILE * meminfo_file = nullptr;
    // 2KB buffer for reading /proc/meminfo since it does not report size info, should be enough
    const size_t BUFFER_SIZE = 2048;
    auto file_buffer = std::make_unique<char[]>(BUFFER_SIZE);
    size_t bytes_read = 0;
    long huge_tlb_total_pages = -1;
    long huge_tlb_free_pages = -1;
    long huge_tlb_page_size = -1;

    if (available_memory_kb == nullptr || free_swap_kb == nullptr) {
        return false;
    }

    meminfo_file = fopen("/proc/meminfo", "r");
    if (meminfo_file == nullptr) {
        GGML_LOG_ERROR("%s: failed to open /proc/meminfo\n", __func__);
        return false;
    }

    // Read file into buffer
    bytes_read = fread(file_buffer.get(), 1, BUFFER_SIZE - 1, meminfo_file);
    fclose(meminfo_file);

    if (bytes_read == 0) {
        GGML_LOG_ERROR("%s: failed to read from /proc/meminfo\n", __func__);
        return false;
    }
    file_buffer[bytes_read] = '\0';

    *available_memory_kb = -1;
    *free_swap_kb = -1;

    // Parse the file buffer line by line
    char * line = file_buffer.get();
    char * line_next;
    while (line < file_buffer.get() + bytes_read) {
        // Find the end of the current line
        line_next = strchr(line, '\n');
        if (line_next != nullptr) {
            *line_next = '\0';
            line_next++;
        } else {
            line_next = file_buffer.get() + bytes_read;
        }

        long value;
        if (sscanf(line, "MemAvailable: %ld kB", &value) == 1) {
            *available_memory_kb = value;
        } else if (sscanf(line, "SwapFree: %ld kB", &value) == 1) {
            *free_swap_kb = value;
        } else if (sscanf(line, "HugePages_Total: %ld", &value) == 1) {
            huge_tlb_total_pages = value;
        } else if (sscanf(line, "HugePages_Free: %ld", &value) == 1) {
            huge_tlb_free_pages = value;
        } else if (sscanf(line, "Hugepagesize: %ld kB", &value) == 1) {
            huge_tlb_page_size = value;
        }

        line = line_next;
    }

    if (huge_tlb_total_pages != 0 && huge_tlb_total_pages != -1) {
        *available_memory_kb = huge_tlb_free_pages * huge_tlb_page_size;

        // Hugetlbfs pages are not swappable.
        *free_swap_kb = 0;
    }

    GGML_LOG_DEBUG("%s: final available_memory_kb: %ld\n", __func__, *available_memory_kb);
    return true;
}
#endif // defined(__linux__)

static void ggml_backend_cuda_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    ggml_cuda_set_device(ctx->device);
    cudaError_t err = cudaMemGetInfo(free, total);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_WARN("%s: cudaMemGetInfo failed (%s), returning 0/0\n", __func__, cudaGetErrorString(err));
        *free = 0;
        *total = 0;
        return;
    }

// ref: https://github.com/ggml-org/llama.cpp/pull/17368
#if defined(__linux__) && !defined(GGML_USE_HIP)
    // Check if this is a UMA (Unified Memory Architecture) system
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(ctx->device)));

    // Check if UMA is explicitly enabled via environment variable
    bool is_uma = prop.integrated > 0 || ggml_cuda_unified_memory_enabled();

    if (is_uma) {
        // For UMA systems (like DGX Spark), use system memory info
        long available_memory_kb = 0;
        long free_swap_kb = 0;

        if (ggml_backend_cuda_get_available_uma_memory(&available_memory_kb, &free_swap_kb) && available_memory_kb > 0) {
            *free = (size_t)available_memory_kb * 1024;
        } else {
            GGML_LOG_ERROR("%s: /proc/meminfo reading failed, using cudaMemGetInfo\n", __func__);
        }
    }
#endif // defined(__linux__) && !defined(GGML_USE_HIP)

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(ctx->device);
    *free  /= share_count;
    *total /= share_count;
}

static enum ggml_backend_dev_type ggml_backend_cuda_device_get_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(ctx->device)));

    return prop.integrated
        ? GGML_BACKEND_DEVICE_TYPE_IGPU
        : GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void ggml_backend_cuda_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;

    props->name        = ggml_backend_cuda_device_get_name(dev);
    props->description = ggml_backend_cuda_device_get_description(dev);
    props->type        = ggml_backend_cuda_device_get_type(dev);
    props->device_id   = ctx->pci_bus_id.empty() ? nullptr : ctx->pci_bus_id.c_str();
    ggml_backend_cuda_device_get_memory(dev, &props->memory_free, &props->memory_total);

    const bool host_buffer = !ggml_cuda_pinned_memory_disabled();
    // hipEvents do not require peer access; pipeline parallelism (and
    // TurboPrefill) needs them. Decoupled from NO_PEER_COPY here so the
    // no-P2P MI50s can pipeline -- cross-GPU copies still fall back to host
    // staging under NO_PEER_COPY, the events only synchronize the stages.
    bool events = true;
#ifdef GGML_CUDA_NO_PEER_COPY
    events = getenv("GGML_CUDA_NO_EVENTS") == nullptr;
#endif

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ host_buffer,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ events,
        /* .mmap_support          = */ props->type != GGML_BACKEND_DEVICE_TYPE_IGPU,
    };
}

static ggml_backend_t ggml_backend_cuda_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_init(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_buffer_type(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return ggml_backend_cuda_host_buffer_type();
}

// TODO: move these functions here
static bool ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    // GCN-repacked weights support exactly one op shape: MUL_MAT as
    // src0, 2D quantized weight, f32 src1/dst (3D/4D src1 broadcasts the
    // weight per slice). Anything else must be refused so the model
    // loader never places a weight here that the graph would touch some
    // other way. NOTE: a rejection here after placement is fatal at
    // schedule time (the weight cannot be copied out), so this gate and
    // the dispatch in repack-gcn.cu must accept the same set.
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && op->src[i]->buffer && ggml_backend_buft_is_cuda_repack(op->src[i]->buffer->buft)) {
            if (op->src[i]->buffer->buft->device != dev) {
                return false;
            }
            const bool ok_mtp  = op->op == GGML_OP_CUSTOM && i == 0 &&
                                 ggml_n_dims(op->src[0]) == 2 &&
                                 op->src[0]->view_src == nullptr &&
                                 ggml_cuda_repack_tensor_supported(op->src[0]) &&
                                 ggml_cuda_internal_op_supports_repack_src0(op);
            if (ok_mtp) {
                continue;
            }
            const bool ok_mm   = op->op == GGML_OP_MUL_MAT    && i == 0 &&
                                 ggml_n_dims(op->src[0]) == 2;
            const bool ok_mmid = op->op == GGML_OP_MUL_MAT_ID && i == 0 &&
                                 ggml_n_dims(op->src[0]) == 3 &&
                                 op->src[2] != nullptr && op->src[2]->type == GGML_TYPE_I32;
            if (!(ok_mm || ok_mmid) ||
                !ggml_cuda_repack_tensor_supported(op->src[0]) ||
                op->src[1]->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
                return false;
            }
        }
    }

    // check if all the sources are allocated on this device
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && op->src[i]->buffer && ggml_backend_buft_is_cuda(op->src[i]->buffer->buft)) {
            ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)op->src[i]->buffer->buft->context;
            if (buft_ctx->device != dev_ctx->device) {
                return false;
            }
        }
    }

    switch (op->op) {
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_XIELU:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    if (op->src[0]->type == GGML_TYPE_BF16 && ggml_get_unary_op(op) == GGML_UNARY_OP_XIELU) {
                        return false;
                    }
                    return op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16;
                default:
                    return false;
            }
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    if (op->src[0]->type == GGML_TYPE_BF16 &&
                            (ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI || ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_CLAMP)) {
                        return false;
                    }
                    if (op->src[0]->type == GGML_TYPE_F16 && ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI) {
                        return false;
                    }
                    return ggml_is_contiguous_1(op->src[0]);
                default:
                    return false;
            }
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            {
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];
                if (a->nb[0] != ggml_element_size(a) || b->nb[0] != ggml_element_size(b)) {
                    return false; // TODO this could in principle be implemented though currently there is no use case.
                }
                if (b->type == GGML_TYPE_F16 && a->type != GGML_TYPE_F16 && !ggml_cuda_op_mul_mat_use_fwht(op)) {
                    return false;
                }
                const int cc_dev = ggml_cuda_info().devices[dev_ctx->device].cc;
                const bool f32_src1_ok = GGML_CUDA_CC_IS_NVIDIA(cc_dev) && cc_dev < GGML_CUDA_CC_AMPERE;
                const enum ggml_prec prec_src1 = ggml_prec_get_src(op, 1);
                const bool fp8_id_mmvf = op->op == GGML_OP_MUL_MAT_ID &&
                    a->type == GGML_TYPE_F8_E4M3 && b->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                    ggml_cuda_should_use_mmvf(a, cc_dev, ggml_cuda_info().devices[dev_ctx->device].warp_size, b->ne[2]);
                if (prec_src1 == GGML_PREC_F32 && !fp8_id_mmvf && (op->op == GGML_OP_MUL_MAT_ID || !f32_src1_ok || a->type != GGML_TYPE_F32)) {
                    return false;
                }
                if (prec_src1 == GGML_PREC_BF16 && (op->op == GGML_OP_MUL_MAT_ID || a->type != GGML_TYPE_F32)) {
                    return false;
                }
#ifdef GGML_USE_MUSA
                const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                if (b->ne[2]*b->ne[3] > 1 && !ggml_is_transposed(a) && !ggml_is_transposed(b)) {
                    if (GGML_CUDA_CC_IS_QY1(cc) && op->op == GGML_OP_MUL_MAT &&
                            a->type == GGML_TYPE_F16 && b->type == GGML_TYPE_F16) {
                        return false;
                    }
                    if (GGML_CUDA_CC_IS_QY2(cc) && op->op == GGML_OP_MUL_MAT_ID &&
                            a->type == GGML_TYPE_Q2_K && b->type == GGML_TYPE_F32) {
                        return false;
                    }
                }
#endif // GGML_USE_MUSA
                switch (a->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_NVFP4:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_K:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_BF16:
                        return true;
                    default:
                        return false;
                }
            }
        case GGML_OP_OUT_PROD:
            // cuBLAS only; rocBLAS has no gfx906 kernels
            if (GGML_CUDA_CC_IS_GCN(ggml_cuda_info().devices[dev_ctx->device].cc)) {
                return false;
            }
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_GET_ROWS:
            {
                switch (op->src[0]->type) {
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_I32:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ4_XS:
                        return true;
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_MXFP4:
                        // 32-value sub-blocks, the row size does not guarantee
                        // the QK_K super-blocks the get_rows kernel iterates on
                        return op->src[0]->ne[0] % QK_K == 0;
                    default:
                        return false;
                }
            }
        case GGML_OP_GET_ROWS_BACK:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->ne[2] == 1 && op->ne[3] == 1;
        case GGML_OP_SET_ROWS:
            {
                return (
                           (
                               (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_F8_E4M3 ||
                               op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 ||
                               op->type == GGML_TYPE_Q5_1 || op->type == GGML_TYPE_Q8_0 || op->type == GGML_TYPE_IQ4_NL) &&
                               (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16)
                           ) || (
                               op->type == GGML_TYPE_F16 && op->src[0]->type == GGML_TYPE_F16
                           )
                       ) &&
                       (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
            }
        case GGML_OP_SET:
            {
                const ggml_type t = op->type;
                return (t == GGML_TYPE_F32 || t == GGML_TYPE_I32) &&
                    t == op->src[0]->type &&
                    t == op->src[1]->type;
            }
        case GGML_OP_CPY:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F8_E4M3 && src1_type == GGML_TYPE_F8_E4M3) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    src1_type == GGML_TYPE_F8_E4M3) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F8_E4M3 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_BF16 || src0_type == GGML_TYPE_F16) &&
                    (src1_type == GGML_TYPE_F32 || src1_type == GGML_TYPE_BF16 || src1_type == GGML_TYPE_F16)
                ) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q8_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q8_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_IQ4_NL) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == src1_type && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) {
                    return true;
                }
                return false;
            }
        case GGML_OP_DUP:
                return true;
        case GGML_OP_ARGMAX:
        case GGML_OP_COUNT_EQUAL:
            return true;
        case GGML_OP_REPEAT:
            {
                // the CUDA REPEAT path only implements F32/F16; other types assert at runtime
                ggml_type src0_type = op->src[0]->type;
                return src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16;
            }
        case GGML_OP_REPEAT_BACK:
                return op->type == GGML_TYPE_F32 && (op->src[0]->ne[2]*op->src[0]->ne[3]) <= (1 << 15);
        case GGML_OP_CONCAT:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                const int32_t dim = op->op_params[0];
                return src0_type == src1_type &&
                       src0_type == op->type &&
                       (
                           (
                               ggml_is_quantized(src0_type) &&
                               (
                                   (
                                       dim == 3 &&
                                       ggml_is_contiguous(op->src[0]) &&
                                       ggml_is_contiguous(op->src[1])
                                   ) || (
                                       dim != 3 &&
                                       ggml_is_contiguous_to_3(op->src[0]) &&
                                       ggml_is_contiguous_to_3(op->src[1])
                                   )
                               ) &&
                               op->src[0]->ne[0] % ggml_blck_size(src0_type) == 0 &&
                               op->src[1]->ne[0] % ggml_blck_size(src0_type) == 0
                           ) || (
                               !ggml_is_quantized(src0_type) &&
                               ggml_blck_size(src0_type) == 1 &&
                               (
                                   ggml_type_size(src0_type) == 1 ||
                                   ggml_type_size(src0_type) == 2 ||
                                   ggml_type_size(src0_type) == 4 ||
                                   ggml_type_size(src0_type) == 8
                               )
                           )
                       );
            }
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                return false;
            }
        case GGML_OP_COL2IM_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                return (src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    op->type == src0_type &&
                    ggml_is_contiguous(op->src[0]) &&
                    ggml_is_contiguous(op);
            }
        case GGML_OP_SILU_BACK:
            return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_NORM:
        case GGML_OP_L2_NORM:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                   ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM_BACK:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_ADD_ID:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
            return true;
        case GGML_OP_SCALE:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                   ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_CLAMP:
            return ggml_is_contiguous_rows(op->src[0]) && (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16);
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            if (op->src[0]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_BF16) {
                return op->src[0]->type == GGML_TYPE_BF16 && op->type == GGML_TYPE_BF16 &&
                    (op->src[1]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_F32);
            }
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16) &&
                   (op->type         == GGML_TYPE_F32 || op->type         == GGML_TYPE_F16);
        case GGML_OP_SSM_SCAN: {
            const int32_t K = ggml_get_op_params_i32(op, 0);

            if (op->src[3]->ne[0] == 1) {
                // Mamba2
                // (kernel only supports (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && d_head % 16 == 0)
                const int64_t d_state = op->src[0]->ne[0];
                return (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && op->src[0]->ne[1] % 16 == 0;
            } else {
                if (K > 1) {
                    return false;
                }

                // Mamba
                // (kernel only supports d_state == 16, d_head == 1, n_head % 128 == 0, n_group == 1)
                return op->src[0]->ne[0] == 16 && op->src[0]->ne[1] == 1 && op->src[0]->ne[2] % 128 == 0 && op->src[4]->ne[1] == 1;
            }
        }
        case GGML_OP_SSM_CONV: {
            // assumes d_inner % threads == 0
            return op->src[0]->ne[1] % 128 == 0;
        }
        case GGML_OP_CONT:
            return true;
        case GGML_OP_SOFT_MAX:
            return true;
        case GGML_OP_SOFT_MAX_BACK: {
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return max_bias == 0.0f;
        }
        case GGML_OP_ROLL:
            if(op->src[0]->type == GGML_TYPE_F32) {
                return true;
            }
            return false;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16) &&
                   op->type == op->src[0]->type &&
                   op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && ggml_is_contiguous_2(op->src[0]);
        }
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_3D:
        case GGML_OP_CONV_2D:
            return (ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]));
        case GGML_OP_CONV_3D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op);
        case GGML_OP_CONV_2D_DW:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_CONV_TRANSPOSE_2D:
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
            return true;
        case GGML_OP_ACC:
            // TODO: extend support like so:
            //return ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[1]);
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_SUM:
            return ggml_is_contiguously_allocated(op->src[0]);
        case GGML_OP_QSA_MASK:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_I32 &&
                (op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32) && op->ne[1]*op->ne[3] <= 65535 &&
                op->src[0]->ne[0] <= INT32_MAX && op->ne[0] <= INT32_MAX;
        case GGML_OP_TOP_K:
            return op->src[0]->ne[0] <= INT_MAX;
        case GGML_OP_ARGSORT:
#ifndef GGML_CUDA_USE_CUB
            {
                // bitonic path: the padded row must fit in shared memory
                int64_t ncols_pad = 1;
                while (ncols_pad < op->src[0]->ne[0]) {
                    ncols_pad *= 2;
                }
                return ncols_pad * sizeof(int) <= ggml_cuda_info().devices[dev_ctx->device].smpb;
            }
#else
            return op->src[0]->ne[0] <= INT_MAX;
#endif
        case GGML_OP_SUM_ROWS:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_MEAN:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_GROUP_NORM:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_PAD:
            return true;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ARANGE:
        case GGML_OP_TIMESTEP_EMBEDDING:
            return true;
        case GGML_OP_LEAKY_RELU:
            return op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16;
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
            return true;
        case GGML_OP_GATED_DELTA_NET:
            return ggml_are_same_stride(op->src[0], op->src[1]);
        case GGML_OP_DSV4_HC_COMB:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_PRE:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_POST:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && (op->src[3] == nullptr || op->src[3]->type == GGML_TYPE_F32) &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_FLASH_ATTN_EXT:
            return ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
        case GGML_OP_FILL:
        case GGML_OP_CUMSUM:
        case GGML_OP_TRI:
            return true;
        case GGML_OP_DIAG:
            return op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16;
        case GGML_OP_SOLVE_TRI:
#if defined(GGML_USE_HIP)
            // the GCN solve_tri kernel is capped at 64x64
            if (GGML_CUDA_CC_IS_GCN(ggml_cuda_info().devices[dev_ctx->device].cc)) {
                return op->src[0]->ne[0] <= 64 && op->src[1]->ne[0] <= 64;
            }
#endif
            return true;
        case GGML_OP_LIGHTNING_INDEXER:
            return ggml_cuda_lightning_indexer_supported(dev_ctx->device, op);
        case GGML_OP_TOP_K_MASK:
            return op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32;
        case GGML_OP_CUSTOM:
            return ggml_cuda_internal_op_supported(op);
        case GGML_OP_SLEEP:
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
            return false;
#else
            return true;
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

        default:
            return false;
    }
}

static bool ggml_backend_cuda_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    const bool integrated = ggml_cuda_info().devices[dev_ctx->device].integrated;
    return ((ggml_backend_buft_is_cuda(buft) || ggml_backend_buft_is_cuda_repack(buft)) && buft->device == dev) ||
           (integrated && ggml_backend_buft_is_cuda_host(buft));
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
            return 0;
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool ggml_backend_cuda_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    return get_op_batch_size(op) >= dev_ctx->op_offload_min_batch_size;
}

static ggml_backend_event_t ggml_backend_cuda_device_event_new(ggml_backend_dev_t dev) {
    // events need no peer access; without them the scheduler synchronizes a whole
    // device before every split input copy, so layer-split ubatches never overlap.
    // NO_PEER_COPY builds keep the old behaviour with GGML_CUDA_NO_EVENTS=1.
#ifdef GGML_CUDA_NO_PEER_COPY
    static const bool no_events = getenv("GGML_CUDA_NO_EVENTS") != nullptr;
    if (no_events) {
        return nullptr;
    }
#endif
    {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *)dev->context;

    ggml_cuda_set_device(dev_ctx->device);

    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));

    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ event,
    };
    }
}

static void ggml_backend_cuda_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);

    CUDA_CHECK(cudaEventDestroy((cudaEvent_t)event->context));
    delete event;
}

static void ggml_backend_cuda_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)event->context));
}

static const ggml_backend_device_i ggml_backend_cuda_device_interface = {
    /* .get_name                = */ ggml_backend_cuda_device_get_name,
    /* .get_description         = */ ggml_backend_cuda_device_get_description,
    /* .get_memory              = */ ggml_backend_cuda_device_get_memory,
    /* .get_type                = */ ggml_backend_cuda_device_get_type,
    /* .get_props               = */ ggml_backend_cuda_device_get_props,
    /* .init_backend            = */ ggml_backend_cuda_device_init_backend,
    /* .get_buffer_type         = */ ggml_backend_cuda_device_get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_cuda_device_get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ NULL,
    /* .supports_op             = */ ggml_backend_cuda_device_supports_op,
    /* .supports_buft           = */ ggml_backend_cuda_device_supports_buft,
    /* .offload_op              = */ ggml_backend_cuda_device_offload_op,
    /* .event_new               = */ ggml_backend_cuda_device_event_new,
    /* .event_free              = */ ggml_backend_cuda_device_event_free,
    /* .event_synchronize       = */ ggml_backend_cuda_device_event_synchronize,
};

// backend reg

struct ggml_backend_cuda_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_cuda_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_CUDA_NAME;
}

static size_t ggml_backend_cuda_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_cuda_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

static ggml_backend_feature * ggml_backend_cuda_get_features(ggml_backend_reg_t reg) {
    static std::vector<ggml_backend_feature> features = []() {
        std::vector<ggml_backend_feature> features;
    #define _STRINGIFY(...) #__VA_ARGS__
    #define STRINGIFY(...) _STRINGIFY(__VA_ARGS__)

    #ifdef __CUDA_ARCH_LIST__
        features.push_back({ "ARCHS", STRINGIFY(__CUDA_ARCH_LIST__) });
#endif

    #ifdef GGML_CUDA_FORCE_MMQ
        features.push_back({ "FORCE_MMQ", "1" });
#endif

    #ifdef GGML_CUDA_FORCE_CUBLAS
        features.push_back({ "FORCE_CUBLAS", "1" });
#endif

    #ifndef GGML_USE_VMM
        features.push_back({ "NO_VMM", "1" });
#endif

    #ifdef GGML_CUDA_NO_PEER_COPY
        features.push_back({ "NO_PEER_COPY", "1" });
#endif

    #ifdef GGML_CUDA_USE_GRAPHS
        features.push_back({ "USE_GRAPHS", "1" });
#endif

    #ifdef GGML_CUDA_FA_QUANTS
        features.push_back({ "FA_QUANTS", GGML_CUDA_FA_QUANTS });
#endif

    {
        const auto & info = ggml_cuda_info();
        bool has_fp8 = false;
        bool has_fp4 = false;
        for (int id = 0; id < info.device_count; ++id) {
            has_fp8 |= fp8_mma_hardware_available(info.devices[id].cc);
            has_fp4 |= blackwell_mma_available(info.devices[id].cc);
            if (has_fp8 && has_fp4) {
                break;
            }
        }
        if (has_fp8) {
            features.push_back({ "NATIVE_FP8", "1"});
        }
        if (has_fp4) {
            features.push_back({ "BLACKWELL_NATIVE_FP4", "1"});
        }
    }

    #undef _STRINGIFY
    #undef STRINGIFY

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    GGML_UNUSED(reg);
}

static ggml_backend_buffer_type_t * ggml_backend_cuda_device_get_extra_bufts(ggml_backend_dev_t device) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) device->context;

    // one lazily-built, null-terminated list per device (the env gate
    // and device arch cannot change mid-process)
    static std::vector<ggml_backend_buffer_type_t> bufts[GGML_CUDA_MAX_DEVICES];
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    const int dev_id = dev_ctx->device;
    std::call_once(once[dev_id], [&]() {
        ggml_backend_buffer_type_t repack = ggml_backend_cuda_repack_buffer_type(dev_id);
        if (repack != nullptr) {
            bufts[dev_id].push_back(repack);
        }
        bufts[dev_id].push_back(nullptr);
    });
    return bufts[dev_id].data();
}

static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_dev_get_extra_bufts") == 0) {
        ggml_backend_dev_get_extra_bufts_t fct = ggml_backend_cuda_device_get_extra_bufts;
        return (void *)fct;
    }
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_cuda_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_cuda_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_tensor;
    }
#ifdef GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_comm_init_rank") == 0) {
        return (void *)ggml_backend_cuda_comm_init_rank;
    }
#endif // GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_register_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_register_host_buffer;
    }
    if (strcmp(name, "ggml_backend_unregister_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_unregister_host_buffer;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cuda_get_features;
    }
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_cuda_reg_interface = {
    /* .get_name          = */ ggml_backend_cuda_reg_get_name,
    /* .get_device_count  = */ ggml_backend_cuda_reg_get_device_count,
    /* .get_device        = */ ggml_backend_cuda_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_cuda_reg_get_proc_address,
};

// backend registry
ggml_backend_reg_t ggml_backend_cuda_reg() {
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_backend_cuda_reg_context * ctx = new ggml_backend_cuda_reg_context;
            const int min_batch_size = ggml_cuda_op_offload_min_batch();

            const ggml_cuda_device_info & info = ggml_cuda_info();
            const bool virtual_devices = info.device_count > info.physical_device_count;

            for (int i = 0; i < info.device_count; i++) {
                const int physical_id = info.devices[i].physical_device;

                ggml_backend_cuda_device_context * dev_ctx = new ggml_backend_cuda_device_context;
                dev_ctx->device = i;
                dev_ctx->name = GGML_CUDA_NAME + std::to_string(i);
                dev_ctx->description = ggml_cuda_device_description(i);

                char pci_bus_id[32] = {};
                CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), physical_id));
                dev_ctx->pci_bus_id = pci_bus_id;
                if (virtual_devices) {
                    // make the pci bus id unique for virtual devices
                    dev_ctx->pci_bus_id += "-v" + std::to_string(i);
                }
                for (char & c : dev_ctx->pci_bus_id) {
                    c = std::tolower(c);
                }
                dev_ctx->op_offload_min_batch_size = min_batch_size;

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface   = */ ggml_backend_cuda_device_interface,
                    /* .reg     = */ &reg,
                    /* .context = */ dev_ctx
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_cuda_reg_interface,
                /* .context     = */ ctx
            };
        }

        initialized = true;
    }

    return &reg;
}

ggml_backend_t ggml_backend_cuda_init(int device) {
    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        GGML_LOG_ERROR("%s: invalid device %d\n", __func__, device);
        return nullptr;
    }

    ggml_backend_cuda_context * ctx = new ggml_backend_cuda_context(device);
    if (ctx == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate context\n", __func__);
        return nullptr;
    }

    ggml_backend_t cuda_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_cuda_guid(),
        /* .iface   = */ ggml_backend_cuda_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context = */ ctx,
    };

    return cuda_backend;
}

GGML_BACKEND_DL_IMPL(ggml_backend_cuda_reg)
