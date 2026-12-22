#include "bench/lfm3_vk/runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <sstream>

namespace lfm3_vk {

namespace {

static const char *dev_type_str(VkPhysicalDeviceType t) {
    switch (t) {
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "INTEGRATED_GPU";
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:   return "DISCRETE_GPU";
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:    return "VIRTUAL_GPU";
        case VK_PHYSICAL_DEVICE_TYPE_CPU:            return "CPU";
        default:                                     return "OTHER";
    }
}

static std::string json_escape(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else out += c;
    }
    return out;
}

static std::string api_ver_str(uint32_t v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%u.%u.%u",
                  VK_VERSION_MAJOR(v), VK_VERSION_MINOR(v), VK_VERSION_PATCH(v));
    return buf;
}

static VkDeviceSize align_down(VkDeviceSize v, VkDeviceSize a) {
    return (a <= 1) ? v : (v / a) * a;
}
static VkDeviceSize align_up(VkDeviceSize v, VkDeviceSize a) {
    return (a <= 1) ? v : ((v + a - 1) / a) * a;
}

}  // namespace

Runtime::~Runtime() {
    shutdown();
}

bool Runtime::load_vulkan_library(const char *override_lib) {
    if (override_lib && override_lib[0]) {
        dl_handle_ = dlopen(override_lib, RTLD_NOW | RTLD_LOCAL);
    } else {
        const char *candidates[3] = {
            "libvulkan.so.1",
            "libvulkan.so",
            "libvulkan.1.dylib"
        };
        for (const char *name : candidates) {
            dl_handle_ = dlopen(name, RTLD_NOW | RTLD_LOCAL);
            if (dl_handle_) break;
        }
    }
    if (!dl_handle_) {
        const char *err = dlerror();
        caps_.fail_reason = std::string("dlopen(libvulkan) failed: ") + (err ? err : "unknown");
        return false;
    }
    vkGetInstanceProcAddr_ = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
        dlsym(dl_handle_, "vkGetInstanceProcAddr"));
    if (!vkGetInstanceProcAddr_) {
        caps_.fail_reason = "dlsym(vkGetInstanceProcAddr) failed";
        return false;
    }
    caps_.loader_available = true;
    vkEnumerateInstanceVersion_ = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
        vkGetInstanceProcAddr_(VK_NULL_HANDLE, "vkEnumerateInstanceVersion"));
    vkCreateInstance_ = reinterpret_cast<PFN_vkCreateInstance>(
        vkGetInstanceProcAddr_(VK_NULL_HANDLE, "vkCreateInstance"));
    if (!vkCreateInstance_) {
        caps_.fail_reason = "vkCreateInstance missing from Vulkan loader";
        return false;
    }
    if (vkEnumerateInstanceVersion_) {
        vkEnumerateInstanceVersion_(&caps_.instance_api_version);
    } else {
        caps_.instance_api_version = VK_API_VERSION_1_0;
    }
    return true;
}

bool Runtime::init(bool allow_software, const char *override_lib) {
    shutdown();
    caps_ = DeviceCaps{};

    if (!load_vulkan_library(override_lib)) return false;

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "lfm3_vk_probe";
    app.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    app.pEngineName = "ArduinoUnoQLLM";
    app.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    app.apiVersion = VK_API_VERSION_1_0;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;

    VkResult r = vkCreateInstance_(&ici, nullptr, &instance_);
    if (r != VK_SUCCESS) {
        caps_.fail_reason = "vkCreateInstance failed (VkResult=" + std::to_string(int(r)) + ")";
        return false;
    }

#define LOAD_INST(fn) \
    fn##_ = reinterpret_cast<PFN_##fn>(vkGetInstanceProcAddr_(instance_, #fn)); \
    if (!fn##_) { caps_.fail_reason = "missing instance fn " #fn; shutdown(); return false; }

    LOAD_INST(vkDestroyInstance);
    LOAD_INST(vkEnumeratePhysicalDevices);
    LOAD_INST(vkGetPhysicalDeviceProperties);
    LOAD_INST(vkGetPhysicalDeviceQueueFamilyProperties);
    LOAD_INST(vkGetPhysicalDeviceMemoryProperties);
    LOAD_INST(vkEnumerateDeviceExtensionProperties);
    LOAD_INST(vkCreateDevice);
    LOAD_INST(vkGetDeviceProcAddr);
#undef LOAD_INST

    uint32_t dev_count = 0;
    r = vkEnumeratePhysicalDevices_(instance_, &dev_count, nullptr);
    if (r != VK_SUCCESS || dev_count == 0) {
        caps_.fail_reason = "No Vulkan physical devices found";
        return false;
    }
    std::vector<VkPhysicalDevice> devs(dev_count);
    vkEnumeratePhysicalDevices_(instance_, &dev_count, devs.data());

    // Select hardware GPU (prefer INTEGRATED_GPU/DISCRETE_GPU, specifically Adreno/Turnip).
    int chosen_idx = -1;
    int chosen_score = -1;
    for (uint32_t i = 0; i < dev_count; ++i) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties_(devs[i], &p);
        char line[256];
        std::snprintf(line, sizeof(line), "GPU%u: %s [%s, vendor=0x%04x, dev=0x%08x, api=%s]",
                      i, p.deviceName, dev_type_str(p.deviceType),
                      p.vendorID, p.deviceID, api_ver_str(p.apiVersion).c_str());
        caps_.all_devices.push_back(line);

        bool is_hw = (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
                      p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU);
        int score = 0;
        if (is_hw) {
            score = 100;
            if (p.vendorID == 0x5143) score += 50; // Qualcomm Adreno
        } else if (allow_software && p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
            score = 10;
        }
        if (score > chosen_score) {
            chosen_score = score;
            chosen_idx = int(i);
        }
    }

    if (chosen_idx < 0 || chosen_score <= 0) {
        caps_.hardware_gpu_found = false;
        caps_.fail_reason = "Only software/non-hardware Vulkan device(s) detected; stopping GPU perf test per G0 policy";
        return false;
    }

    phys_ = devs[size_t(chosen_idx)];
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties_(phys_, &props);

    caps_.hardware_gpu_found = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
                                props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU);
    caps_.device_api_version = props.apiVersion;
    caps_.driver_version = props.driverVersion;
    caps_.vendor_id = props.vendorID;
    caps_.device_id = props.deviceID;
    caps_.device_type = props.deviceType;
    caps_.device_name = props.deviceName;

    caps_.max_storage_buffer_range = props.limits.maxStorageBufferRange;
    caps_.max_shared_memory_size = props.limits.maxComputeSharedMemorySize;
    caps_.max_workgroup_invocations = props.limits.maxComputeWorkGroupInvocations;
    for (int k = 0; k < 3; ++k) {
        caps_.max_workgroup_size[k] = props.limits.maxComputeWorkGroupSize[k];
        caps_.max_workgroup_count[k] = props.limits.maxComputeWorkGroupCount[k];
    }
    caps_.max_push_constants_size = props.limits.maxPushConstantsSize;
    caps_.max_per_stage_storage_buffers = props.limits.maxPerStageDescriptorStorageBuffers;
    caps_.min_storage_buffer_offset_alignment = props.limits.minStorageBufferOffsetAlignment;
    caps_.non_coherent_atom_size = std::max<uint64_t>(1, props.limits.nonCoherentAtomSize);
    caps_.timestamp_period_ns = props.limits.timestampPeriod;

    // Extensions
    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties_(phys_, nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> exts(ext_count);
    if (ext_count > 0) {
        vkEnumerateDeviceExtensionProperties_(phys_, nullptr, &ext_count, exts.data());
        for (const auto &e : exts) {
            std::string name(e.extensionName);
            caps_.extensions.push_back(name);
            if (name == "VK_KHR_16bit_storage") caps_.has_16bit_storage = true;
            if (name == "VK_KHR_shader_float16_int8") caps_.has_fp16_int8 = true;
            if (name == "VK_KHR_shader_integer_dot_product") caps_.has_integer_dot = true;
        }
    }

    // Queue families
    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties_(phys_, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties_(phys_, &qf_count, qfs.data());
    uint32_t chosen_qf = UINT32_MAX;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qfs[i].queueCount > 0) {
            // Prefer dedicated compute queue if present, otherwise first compute-capable queue
            if (chosen_qf == UINT32_MAX ||
                !(qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
                chosen_qf = i;
            }
        }
    }
    if (chosen_qf == UINT32_MAX) {
        caps_.fail_reason = "Selected device has no compute queue family";
        return false;
    }
    caps_.compute_queue_family = chosen_qf;
    caps_.timestamp_valid_bits = qfs[chosen_qf].timestampValidBits;
    caps_.timestamp_supported = (caps_.timestamp_valid_bits > 0 && caps_.timestamp_period_ns > 0.0f);

    // Memory properties
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties_(phys_, &mp);
    for (uint32_t i = 0; i < mp.memoryHeapCount; ++i) {
        caps_.heaps.push_back({i, mp.memoryHeaps[i].size, mp.memoryHeaps[i].flags});
    }
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        caps_.mem_types.push_back({i, mp.memoryTypes[i].heapIndex, mp.memoryTypes[i].propertyFlags});
    }

    // Create logical device: Vulkan 1.0 core + optional VK_KHR_shader_float16_int8 when device supports it.
    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = chosen_qf;
    qci.queueCount = 1;
    qci.pQueuePriorities = &qprio;

    std::vector<const char *> enabled_exts;
    VkPhysicalDeviceShaderFloat16Int8FeaturesKHR f16_feat{};
    f16_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES_KHR;
    f16_feat.shaderFloat16 = VK_TRUE;
    f16_feat.shaderInt8 = VK_TRUE;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    if (caps_.has_fp16_int8) {
        enabled_exts.push_back("VK_KHR_shader_float16_int8");
        dci.pNext = &f16_feat;
        dci.enabledExtensionCount = uint32_t(enabled_exts.size());
        dci.ppEnabledExtensionNames = enabled_exts.data();
    }

    r = vkCreateDevice_(phys_, &dci, nullptr, &device_);
    if (r != VK_SUCCESS && caps_.has_fp16_int8) {
        // Fallback to pure Vulkan 1.0 core if extension creation fails
        caps_.has_fp16_int8 = false;
        dci.pNext = nullptr;
        dci.enabledExtensionCount = 0;
        dci.ppEnabledExtensionNames = nullptr;
        r = vkCreateDevice_(phys_, &dci, nullptr, &device_);
    }
    if (r != VK_SUCCESS) {
        caps_.fail_reason = "vkCreateDevice failed (VkResult=" + std::to_string(int(r)) + ")";
        return false;
    }

#define LOAD_DEV(fn) \
    fn##_ = reinterpret_cast<PFN_##fn>(vkGetDeviceProcAddr_(device_, #fn)); \
    if (!fn##_) { caps_.fail_reason = "missing device fn " #fn; shutdown(); return false; }

    LOAD_DEV(vkDestroyDevice);
    LOAD_DEV(vkGetDeviceQueue);
    LOAD_DEV(vkCreateBuffer);
    LOAD_DEV(vkDestroyBuffer);
    LOAD_DEV(vkGetBufferMemoryRequirements);
    LOAD_DEV(vkAllocateMemory);
    LOAD_DEV(vkFreeMemory);
    LOAD_DEV(vkBindBufferMemory);
    LOAD_DEV(vkMapMemory);
    LOAD_DEV(vkUnmapMemory);
    LOAD_DEV(vkFlushMappedMemoryRanges);
    LOAD_DEV(vkInvalidateMappedMemoryRanges);
    LOAD_DEV(vkCreateShaderModule);
    LOAD_DEV(vkDestroyShaderModule);
    LOAD_DEV(vkCreateDescriptorSetLayout);
    LOAD_DEV(vkDestroyDescriptorSetLayout);
    LOAD_DEV(vkCreatePipelineLayout);
    LOAD_DEV(vkDestroyPipelineLayout);
    LOAD_DEV(vkCreateComputePipelines);
    LOAD_DEV(vkDestroyPipeline);
    LOAD_DEV(vkCreateDescriptorPool);
    LOAD_DEV(vkDestroyDescriptorPool);
    LOAD_DEV(vkAllocateDescriptorSets);
    LOAD_DEV(vkUpdateDescriptorSets);
    LOAD_DEV(vkCreateCommandPool);
    LOAD_DEV(vkDestroyCommandPool);
    LOAD_DEV(vkAllocateCommandBuffers);
    LOAD_DEV(vkFreeCommandBuffers);
    LOAD_DEV(vkResetCommandBuffer);
    LOAD_DEV(vkBeginCommandBuffer);
    LOAD_DEV(vkEndCommandBuffer);
    LOAD_DEV(vkCmdBindPipeline);
    LOAD_DEV(vkCmdBindDescriptorSets);
    LOAD_DEV(vkCmdPushConstants);
    LOAD_DEV(vkCmdDispatch);
    LOAD_DEV(vkCmdPipelineBarrier);
    LOAD_DEV(vkCreateFence);
    LOAD_DEV(vkDestroyFence);
    LOAD_DEV(vkResetFences);
    LOAD_DEV(vkWaitForFences);
    LOAD_DEV(vkQueueSubmit);
    LOAD_DEV(vkQueueWaitIdle);
    LOAD_DEV(vkCreateQueryPool);
    LOAD_DEV(vkDestroyQueryPool);
    LOAD_DEV(vkCmdResetQueryPool);
    LOAD_DEV(vkCmdWriteTimestamp);
    LOAD_DEV(vkGetQueryPoolResults);
#undef LOAD_DEV

    vkGetDeviceQueue_(device_, chosen_qf, 0, &queue_);

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = chosen_qf;
    if (vkCreateCommandPool_(device_, &cpci, nullptr, &cmd_pool_) != VK_SUCCESS) {
        caps_.fail_reason = "vkCreateCommandPool failed";
        shutdown();
        return false;
    }

    VkDescriptorPoolSize dps{};
    dps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    dps.descriptorCount = 1024;
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 256;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &dps;
    if (vkCreateDescriptorPool_(device_, &dpci, nullptr, &desc_pool_) != VK_SUCCESS) {
        caps_.fail_reason = "vkCreateDescriptorPool failed";
        shutdown();
        return false;
    }

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence_(device_, &fci, nullptr, &fence_) != VK_SUCCESS) {
        caps_.fail_reason = "vkCreateFence failed";
        shutdown();
        return false;
    }

    if (caps_.timestamp_supported) {
        VkQueryPoolCreateInfo qpci{};
        qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = query_count_;
        if (vkCreateQueryPool_(device_, &qpci, nullptr, &query_pool_) != VK_SUCCESS) {
            caps_.timestamp_supported = false;
            query_pool_ = VK_NULL_HANDLE;
        }
    }

    ready_ = true;
    return true;
}

void Runtime::shutdown() {
    ready_ = false;
    if (device_ != VK_NULL_HANDLE) {
        if (vkQueueWaitIdle_ && queue_ != VK_NULL_HANDLE) vkQueueWaitIdle_(queue_);
        if (query_pool_ != VK_NULL_HANDLE) { vkDestroyQueryPool_(device_, query_pool_, nullptr); query_pool_ = VK_NULL_HANDLE; }
        if (fence_ != VK_NULL_HANDLE)      { vkDestroyFence_(device_, fence_, nullptr); fence_ = VK_NULL_HANDLE; }
        if (desc_pool_ != VK_NULL_HANDLE)  { vkDestroyDescriptorPool_(device_, desc_pool_, nullptr); desc_pool_ = VK_NULL_HANDLE; }
        if (cmd_pool_ != VK_NULL_HANDLE)   { vkDestroyCommandPool_(device_, cmd_pool_, nullptr); cmd_pool_ = VK_NULL_HANDLE; }
        vkDestroyDevice_(device_, nullptr);
        device_ = VK_NULL_HANDLE;
        queue_ = VK_NULL_HANDLE;
    }
    if (instance_ != VK_NULL_HANDLE) {
        vkDestroyInstance_(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
    phys_ = VK_NULL_HANDLE;
    if (dl_handle_) {
        dlclose(dl_handle_);
        dl_handle_ = nullptr;
    }
}

uint32_t Runtime::find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags required,
                                   VkMemoryPropertyFlags preferred, VkMemoryPropertyFlags avoid) const {
    uint32_t best = UINT32_MAX;
    int best_score = -1000000;
    for (const auto &mt : caps_.mem_types) {
        if (!(type_bits & (1u << mt.index))) continue;
        if ((mt.flags & required) != required) continue;
        int score = 0;
        if (mt.flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) score += 100;
        if ((mt.flags & preferred) == preferred) score += 50;
        if (mt.flags & avoid) score -= 20;
        if (score > best_score) {
            best_score = score;
            best = mt.index;
        }
    }
    return best;
}

bool Runtime::create_buffer(VkDeviceSize size, VkBufferUsageFlags usage, bool prefer_cached, VkBuf &out) {
    out = VkBuf{};
    if (!ready_ || size == 0) return false;

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer_(device_, &bci, nullptr, &out.buffer) != VK_SUCCESS) return false;

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements_(device_, out.buffer, &req);

    VkMemoryPropertyFlags req_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    VkMemoryPropertyFlags pref_flags = prefer_cached
        ? (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT)
        : (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkMemoryPropertyFlags avoid_flags = prefer_cached ? 0 : VK_MEMORY_PROPERTY_HOST_CACHED_BIT;

    uint32_t mti = find_memory_type(req.memoryTypeBits, req_flags, pref_flags, avoid_flags);
    if (mti == UINT32_MAX) {
        vkDestroyBuffer_(device_, out.buffer, nullptr);
        out = VkBuf{};
        return false;
    }

    VkDeviceSize alloc_sz = align_up(req.size, caps_.non_coherent_atom_size);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = alloc_sz;
    mai.memoryTypeIndex = mti;
    if (vkAllocateMemory_(device_, &mai, nullptr, &out.memory) != VK_SUCCESS) {
        vkDestroyBuffer_(device_, out.buffer, nullptr);
        out = VkBuf{};
        return false;
    }

    if (vkBindBufferMemory_(device_, out.buffer, out.memory, 0) != VK_SUCCESS) {
        vkFreeMemory_(device_, out.memory, nullptr);
        vkDestroyBuffer_(device_, out.buffer, nullptr);
        out = VkBuf{};
        return false;
    }

    if (vkMapMemory_(device_, out.memory, 0, VK_WHOLE_SIZE, 0, &out.mapped) != VK_SUCCESS) {
        vkFreeMemory_(device_, out.memory, nullptr);
        vkDestroyBuffer_(device_, out.buffer, nullptr);
        out = VkBuf{};
        return false;
    }

    out.size = size;
    out.alloc_size = alloc_sz;
    out.mem_type_index = mti;
    uint32_t flags = caps_.mem_types[mti].flags;
    out.host_coherent = (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    out.host_cached = (flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;
    return true;
}

void Runtime::destroy_buffer(VkBuf &buf) {
    if (!ready_) { buf = VkBuf{}; return; }
    if (buf.memory != VK_NULL_HANDLE) {
        if (buf.mapped) vkUnmapMemory_(device_, buf.memory);
        vkFreeMemory_(device_, buf.memory, nullptr);
    }
    if (buf.buffer != VK_NULL_HANDLE) {
        vkDestroyBuffer_(device_, buf.buffer, nullptr);
    }
    buf = VkBuf{};
}

void Runtime::flush(const VkBuf &buf, VkDeviceSize offset, VkDeviceSize size) {
    if (!ready_ || buf.host_coherent || buf.memory == VK_NULL_HANDLE) return;
    VkMappedMemoryRange rng{};
    rng.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    rng.memory = buf.memory;
    if (size == VK_WHOLE_SIZE) {
        rng.offset = align_down(offset, caps_.non_coherent_atom_size);
        rng.size = VK_WHOLE_SIZE;
    } else {
        VkDeviceSize start = align_down(offset, caps_.non_coherent_atom_size);
        VkDeviceSize end = align_up(offset + size, caps_.non_coherent_atom_size);
        if (end > buf.alloc_size) end = buf.alloc_size;
        rng.offset = start;
        rng.size = end - start;
    }
    vkFlushMappedMemoryRanges_(device_, 1, &rng);
}

void Runtime::invalidate(const VkBuf &buf, VkDeviceSize offset, VkDeviceSize size) {
    if (!ready_ || buf.host_coherent || buf.memory == VK_NULL_HANDLE) return;
    VkMappedMemoryRange rng{};
    rng.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    rng.memory = buf.memory;
    if (size == VK_WHOLE_SIZE) {
        rng.offset = align_down(offset, caps_.non_coherent_atom_size);
        rng.size = VK_WHOLE_SIZE;
    } else {
        VkDeviceSize start = align_down(offset, caps_.non_coherent_atom_size);
        VkDeviceSize end = align_up(offset + size, caps_.non_coherent_atom_size);
        if (end > buf.alloc_size) end = buf.alloc_size;
        rng.offset = start;
        rng.size = end - start;
    }
    vkInvalidateMappedMemoryRanges_(device_, 1, &rng);
}

bool Runtime::create_pipeline(const uint32_t *spv_words, size_t word_count,
                              uint32_t num_storage_bindings, uint32_t push_const_bytes,
                              ComputePipeline &out) {
    out = ComputePipeline{};
    if (!ready_ || !spv_words || word_count < 5) return false;
    if (spv_words[0] != 0x07230203u) return false; // SPIR-V magic guard before driver compiler
    if (push_const_bytes > caps_.max_push_constants_size) return false;

    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = word_count * sizeof(uint32_t);
    smci.pCode = spv_words;
    if (vkCreateShaderModule_(device_, &smci, nullptr, &out.module) != VK_SUCCESS) return false;

    std::vector<VkDescriptorSetLayoutBinding> binds(num_storage_bindings);
    for (uint32_t i = 0; i < num_storage_bindings; ++i) {
        binds[i].binding = i;
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = num_storage_bindings;
    dslci.pBindings = binds.data();
    if (vkCreateDescriptorSetLayout_(device_, &dslci, nullptr, &out.ds_layout) != VK_SUCCESS) {
        destroy_pipeline(out);
        return false;
    }

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = push_const_bytes;

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &out.ds_layout;
    plci.pushConstantRangeCount = (push_const_bytes > 0) ? 1 : 0;
    plci.pPushConstantRanges = (push_const_bytes > 0) ? &pcr : nullptr;
    if (vkCreatePipelineLayout_(device_, &plci, nullptr, &out.layout) != VK_SUCCESS) {
        destroy_pipeline(out);
        return false;
    }

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = out.module;
    cpci.stage.pName = "main";
    cpci.layout = out.layout;
    if (vkCreateComputePipelines_(device_, VK_NULL_HANDLE, 1, &cpci, nullptr, &out.pipeline) != VK_SUCCESS) {
        destroy_pipeline(out);
        return false;
    }

    out.num_bindings = num_storage_bindings;
    out.push_size = push_const_bytes;
    return true;
}

void Runtime::destroy_pipeline(ComputePipeline &p) {
    if (!ready_) { p = ComputePipeline{}; return; }
    if (p.pipeline != VK_NULL_HANDLE)  vkDestroyPipeline_(device_, p.pipeline, nullptr);
    if (p.layout != VK_NULL_HANDLE)    vkDestroyPipelineLayout_(device_, p.layout, nullptr);
    if (p.ds_layout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout_(device_, p.ds_layout, nullptr);
    if (p.module != VK_NULL_HANDLE)    vkDestroyShaderModule_(device_, p.module, nullptr);
    p = ComputePipeline{};
}

bool Runtime::alloc_descriptor_set(const ComputePipeline &p, VkDescriptorSet &out_set) {
    out_set = VK_NULL_HANDLE;
    if (!ready_ || p.ds_layout == VK_NULL_HANDLE) return false;
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = desc_pool_;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &p.ds_layout;
    return vkAllocateDescriptorSets_(device_, &dsai, &out_set) == VK_SUCCESS;
}

bool Runtime::update_descriptor_set(VkDescriptorSet set, const std::vector<VkDescriptorBufferInfo> &infos) {
    if (!ready_ || set == VK_NULL_HANDLE) return false;
    // Enforce maxStorageBufferRange & offset alignment on EVERY binding (G0.2)
    for (size_t i = 0; i < infos.size(); ++i) {
        if (infos[i].buffer == VK_NULL_HANDLE) return false;
        if (infos[i].range == 0 || infos[i].range == VK_WHOLE_SIZE) continue;
        if (infos[i].range > caps_.max_storage_buffer_range) {
            std::fprintf(stderr, "[vk] ERROR: binding %zu range %llu > maxStorageBufferRange %llu\n",
                         i, (unsigned long long)infos[i].range,
                         (unsigned long long)caps_.max_storage_buffer_range);
            return false;
        }
        if (caps_.min_storage_buffer_offset_alignment > 1 &&
            (infos[i].offset % caps_.min_storage_buffer_offset_alignment) != 0) {
            std::fprintf(stderr, "[vk] ERROR: binding %zu offset %llu not aligned to %llu\n",
                         i, (unsigned long long)infos[i].offset,
                         (unsigned long long)caps_.min_storage_buffer_offset_alignment);
            return false;
        }
    }

    std::vector<VkWriteDescriptorSet> writes(infos.size());
    for (size_t i = 0; i < infos.size(); ++i) {
        writes[i] = VkWriteDescriptorSet{};
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = uint32_t(i);
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets_(device_, uint32_t(writes.size()), writes.data(), 0, nullptr);
    return true;
}

bool Runtime::inject_invalid_binding_test(VkDeviceSize oversize_bytes) {
    if (!ready_) return false;
    VkDescriptorBufferInfo fake{};
    fake.buffer = reinterpret_cast<VkBuffer>(1); // dummy non-null sentinel checked before vkUpdateDescriptorSets
    fake.offset = 0;
    fake.range = oversize_bytes;
    // Must reject when oversize_bytes > max_storage_buffer_range
    return !update_descriptor_set(reinterpret_cast<VkDescriptorSet>(1), {fake});
}

VkCommandBuffer Runtime::alloc_cmd_buffer() {
    if (!ready_) return VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cmd_pool_;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers_(device_, &cbai, &cmd) != VK_SUCCESS) return VK_NULL_HANDLE;
    return cmd;
}

void Runtime::free_cmd_buffer(VkCommandBuffer cmd) {
    if (ready_ && cmd != VK_NULL_HANDLE) {
        vkFreeCommandBuffers_(device_, cmd_pool_, 1, &cmd);
    }
}

bool Runtime::begin_cmd(VkCommandBuffer cmd, bool reset_timestamps) {
    if (!ready_ || cmd == VK_NULL_HANDLE) return false;
    vkResetCommandBuffer_(cmd, 0);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (vkBeginCommandBuffer_(cmd, &bi) != VK_SUCCESS) return false;
    if (reset_timestamps && caps_.timestamp_supported && query_pool_ != VK_NULL_HANDLE) {
        vkCmdResetQueryPool_(cmd, query_pool_, 0, query_count_);
    }
    return true;
}

void Runtime::cmd_write_timestamp(VkCommandBuffer cmd, VkPipelineStageFlagBits stage, uint32_t query_idx) {
    if (!caps_.timestamp_supported || query_pool_ == VK_NULL_HANDLE || query_idx >= query_count_) return;
    vkCmdWriteTimestamp_(cmd, stage, query_pool_, query_idx);
}

void Runtime::cmd_bind_and_dispatch(VkCommandBuffer cmd, const ComputePipeline &p, VkDescriptorSet ds,
                                    const void *push_data, uint32_t push_bytes,
                                    uint32_t gx, uint32_t gy, uint32_t gz) {
    vkCmdBindPipeline_(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
    vkCmdBindDescriptorSets_(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &ds, 0, nullptr);
    if (push_data && push_bytes > 0) {
        vkCmdPushConstants_(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push_data);
    }
    vkCmdDispatch_(cmd, gx, gy, gz);
}

void Runtime::cmd_compute_barrier(VkCommandBuffer cmd) {
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier_(cmd,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          0, 1, &mb, 0, nullptr, 0, nullptr);
}

bool Runtime::end_cmd(VkCommandBuffer cmd) {
    return vkEndCommandBuffer_(cmd) == VK_SUCCESS;
}

SubmitTiming Runtime::submit_and_wait(VkCommandBuffer cmd, bool read_timestamps,
                                      uint32_t ts_start, uint32_t ts_end) {
    SubmitTiming out{};
    if (!ready_ || cmd == VK_NULL_HANDLE) {
        out.result = VK_ERROR_INITIALIZATION_FAILED;
        return out;
    }

    vkResetFences_(device_, 1, &fence_);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;

    auto t0 = std::chrono::steady_clock::now();
    VkResult r = vkQueueSubmit_(queue_, 1, &si, fence_);
    if (r == VK_SUCCESS) {
        r = vkWaitForFences_(device_, 1, &fence_, VK_TRUE, 30000000000ULL); // 30s timeout
    }
    auto t1 = std::chrono::steady_clock::now();

    out.result = r;
    out.host_total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out.ok = (r == VK_SUCCESS);

    if (out.ok && read_timestamps && caps_.timestamp_supported && query_pool_ != VK_NULL_HANDLE &&
        ts_end > ts_start && ts_end < query_count_) {
        uint64_t ts[64] = {};
        uint32_t n = ts_end - ts_start + 1;
        VkResult qr = vkGetQueryPoolResults_(device_, query_pool_, ts_start, n,
                                             n * sizeof(uint64_t), ts, sizeof(uint64_t),
                                             VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        if (qr == VK_SUCCESS) {
            uint64_t mask = (caps_.timestamp_valid_bits >= 64)
                ? ~0ULL
                : ((1ULL << caps_.timestamp_valid_bits) - 1ULL);
            uint64_t delta = (ts[n - 1] - ts[0]) & mask;
            out.gpu_ms = (double(delta) * double(caps_.timestamp_period_ns)) * 1e-6;
        }
    }
    return out;
}

std::string Runtime::format_caps_text() const {
    std::ostringstream os;
    os << "=== Vulkan Device Capabilities ===\n";
    os << "loader_available : " << (caps_.loader_available ? "true" : "false") << "\n";
    os << "hardware_gpu     : " << (caps_.hardware_gpu_found ? "true" : "false") << "\n";
    if (!caps_.fail_reason.empty()) os << "fail_reason      : " << caps_.fail_reason << "\n";
    for (const auto &d : caps_.all_devices) os << "  " << d << "\n";
    if (!ready_) return os.str();

    os << "selected_device  : " << caps_.device_name << " (" << dev_type_str(caps_.device_type) << ")\n";
    os << "vendor/device    : 0x" << std::hex << caps_.vendor_id << " / 0x" << caps_.device_id << std::dec << "\n";
    os << "api_version      : instance=" << api_ver_str(caps_.instance_api_version)
       << " device=" << api_ver_str(caps_.device_api_version) << "\n";
    os << "driver_version   : " << caps_.driver_version << "\n";
    os << "compute_queue    : family=" << caps_.compute_queue_family
       << " timestamp_bits=" << caps_.timestamp_valid_bits
       << " period_ns=" << caps_.timestamp_period_ns << "\n";
    os << "limits           : maxStorageBufferRange=" << caps_.max_storage_buffer_range
       << " (" << (double(caps_.max_storage_buffer_range) / (1024.0 * 1024.0)) << " MiB)"
       << " maxSharedMem=" << caps_.max_shared_memory_size
       << " maxWGInv=" << caps_.max_workgroup_invocations
       << " maxWGSize=(" << caps_.max_workgroup_size[0] << "," << caps_.max_workgroup_size[1] << "," << caps_.max_workgroup_size[2] << ")"
       << " maxPush=" << caps_.max_push_constants_size
       << " nonCoherentAtom=" << caps_.non_coherent_atom_size << "\n";
    os << "optional_exts    : 16bit_storage=" << caps_.has_16bit_storage
       << " fp16_int8=" << caps_.has_fp16_int8
       << " int_dot=" << caps_.has_integer_dot << "\n";
    for (const auto &h : caps_.heaps) {
        os << "  heap[" << h.index << "]: " << (double(h.size) / (1024.0 * 1024.0))
           << " MiB flags=0x" << std::hex << h.flags << std::dec << "\n";
    }
    for (const auto &m : caps_.mem_types) {
        os << "  memType[" << m.index << "]: heap=" << m.heap_index
           << " flags=0x" << std::hex << m.flags << std::dec << "\n";
    }
    return os.str();
}

std::string Runtime::format_caps_json() const {
    std::ostringstream os;
    os << "{\n";
    os << "  \"loader_available\": " << (caps_.loader_available ? "true" : "false") << ",\n";
    os << "  \"hardware_gpu_found\": " << (caps_.hardware_gpu_found ? "true" : "false") << ",\n";
    os << "  \"fail_reason\": \"" << json_escape(caps_.fail_reason) << "\",\n";
    os << "  \"device_name\": \"" << json_escape(caps_.device_name) << "\",\n";
    os << "  \"device_type\": \"" << dev_type_str(caps_.device_type) << "\",\n";
    os << "  \"vendor_id\": " << caps_.vendor_id << ",\n";
    os << "  \"device_id\": " << caps_.device_id << ",\n";
    os << "  \"instance_api_version\": \"" << api_ver_str(caps_.instance_api_version) << "\",\n";
    os << "  \"device_api_version\": \"" << api_ver_str(caps_.device_api_version) << "\",\n";
    os << "  \"driver_version\": " << caps_.driver_version << ",\n";
    os << "  \"compute_queue_family\": " << caps_.compute_queue_family << ",\n";
    os << "  \"timestamp_supported\": " << (caps_.timestamp_supported ? "true" : "false") << ",\n";
    os << "  \"timestamp_valid_bits\": " << caps_.timestamp_valid_bits << ",\n";
    os << "  \"timestamp_period_ns\": " << caps_.timestamp_period_ns << ",\n";
    os << "  \"max_storage_buffer_range\": " << caps_.max_storage_buffer_range << ",\n";
    os << "  \"max_shared_memory_size\": " << caps_.max_shared_memory_size << ",\n";
    os << "  \"max_workgroup_invocations\": " << caps_.max_workgroup_invocations << ",\n";
    os << "  \"max_push_constants_size\": " << caps_.max_push_constants_size << ",\n";
    os << "  \"non_coherent_atom_size\": " << caps_.non_coherent_atom_size << ",\n";
    os << "  \"has_16bit_storage\": " << (caps_.has_16bit_storage ? "true" : "false") << ",\n";
    os << "  \"has_fp16_int8\": " << (caps_.has_fp16_int8 ? "true" : "false") << ",\n";
    os << "  \"has_integer_dot\": " << (caps_.has_integer_dot ? "true" : "false") << "\n";
    os << "}";
    return os.str();
}

}  // namespace lfm3_vk
