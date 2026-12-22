#pragma once

// Minimal Vulkan 1.0 headless compute runtime for Arduino UNO Q (Turnip Adreno 702).
// Dynamically loads libvulkan.so.1 via dlopen() so cross-compilation requires zero sysroot
// and pure-CPU fallback works cleanly when no Vulkan loader or hardware GPU is present.

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace lfm3_vk {

struct DeviceCaps {
    bool loader_available = false;
    bool hardware_gpu_found = false;
    std::string fail_reason;

    uint32_t instance_api_version = 0;
    uint32_t device_api_version = 0;
    uint32_t driver_version = 0;
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    VkPhysicalDeviceType device_type = VK_PHYSICAL_DEVICE_TYPE_OTHER;
    std::string device_name;

    uint32_t compute_queue_family = UINT32_MAX;
    uint32_t timestamp_valid_bits = 0;
    float timestamp_period_ns = 0.0f;
    bool timestamp_supported = false;

    uint64_t max_storage_buffer_range = 0;
    uint32_t max_shared_memory_size = 0;
    uint32_t max_workgroup_invocations = 0;
    uint32_t max_workgroup_size[3] = {0, 0, 0};
    uint32_t max_workgroup_count[3] = {0, 0, 0};
    uint32_t max_push_constants_size = 0;
    uint32_t max_per_stage_storage_buffers = 0;
    uint64_t min_storage_buffer_offset_alignment = 1;
    uint64_t non_coherent_atom_size = 64;

    bool has_16bit_storage = false;
    bool has_fp16_int8 = false;
    bool has_integer_dot = false;
    std::vector<std::string> extensions;

    struct HeapInfo {
        uint32_t index = 0;
        uint64_t size = 0;
        uint32_t flags = 0;
    };
    struct MemTypeInfo {
        uint32_t index = 0;
        uint32_t heap_index = 0;
        uint32_t flags = 0;
    };
    std::vector<HeapInfo> heaps;
    std::vector<MemTypeInfo> mem_types;
    std::vector<std::string> all_devices;
};

struct VkBuf {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void *mapped = nullptr;
    VkDeviceSize size = 0;
    VkDeviceSize alloc_size = 0;
    uint32_t mem_type_index = 0;
    bool host_coherent = false;
    bool host_cached = false;
};

struct ComputePipeline {
    VkShaderModule module = VK_NULL_HANDLE;
    VkDescriptorSetLayout ds_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    uint32_t num_bindings = 0;
    uint32_t push_size = 0;
};

struct SubmitTiming {
    double host_total_ms = 0.0;   // caller-side submit + fence wait
    double gpu_ms = -1.0;         // device timestamp delta (-1 if unsupported)
    bool ok = false;
    VkResult result = VK_SUCCESS;
};

class Runtime {
public:
    Runtime() = default;
    ~Runtime();

    Runtime(const Runtime &) = delete;
    Runtime &operator=(const Runtime &) = delete;

    // Initialize loader, instance, select hardware GPU (unless allow_software=true), create device & compute queue.
    bool init(bool allow_software = false, const char *override_lib = nullptr);
    void shutdown();

    bool ok() const { return ready_; }
    const DeviceCaps &caps() const { return caps_; }

    // Memory allocation: prefer_cached=true selects HOST_VISIBLE|HOST_CACHED (fast CPU readback);
    // prefer_cached=false selects DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT (zero-copy weights/inputs).
    bool create_buffer(VkDeviceSize size, VkBufferUsageFlags usage, bool prefer_cached, VkBuf &out);
    void destroy_buffer(VkBuf &buf);

    // Explicit cache maintenance (no-op if buffer is host_coherent).
    void flush(const VkBuf &buf, VkDeviceSize offset = 0, VkDeviceSize size = VK_WHOLE_SIZE);
    void invalidate(const VkBuf &buf, VkDeviceSize offset = 0, VkDeviceSize size = VK_WHOLE_SIZE);

    // Create compute pipeline from validated Vulkan 1.0 SPIR-V words.
    bool create_pipeline(const uint32_t *spv_words, size_t word_count,
                         uint32_t num_storage_bindings, uint32_t push_const_bytes,
                         ComputePipeline &out);
    void destroy_pipeline(ComputePipeline &p);

    // Allocate descriptor pool & set, and bind storage buffers (validating maxStorageBufferRange!).
    bool alloc_descriptor_set(const ComputePipeline &p, VkDescriptorSet &out_set);
    bool update_descriptor_set(VkDescriptorSet set, const std::vector<VkDescriptorBufferInfo> &infos);

    // Command buffer recording & synchronous submission with optional GPU timestamps.
    bool begin_cmd(VkCommandBuffer cmd, bool reset_timestamps = true);
    void cmd_write_timestamp(VkCommandBuffer cmd, VkPipelineStageFlagBits stage, uint32_t query_idx);
    void cmd_bind_and_dispatch(VkCommandBuffer cmd, const ComputePipeline &p, VkDescriptorSet ds,
                               const void *push_data, uint32_t push_bytes,
                               uint32_t gx, uint32_t gy, uint32_t gz);
    void cmd_compute_barrier(VkCommandBuffer cmd);
    bool end_cmd(VkCommandBuffer cmd);

    SubmitTiming submit_and_wait(VkCommandBuffer cmd, bool read_timestamps = true,
                                 uint32_t ts_start = 0, uint32_t ts_end = 1);

    VkCommandBuffer alloc_cmd_buffer();
    void free_cmd_buffer(VkCommandBuffer cmd);

    // Error injection helper for tests.
    bool inject_invalid_binding_test(VkDeviceSize oversize_bytes);

    std::string format_caps_text() const;
    std::string format_caps_json() const;

    // Raw Vulkan function pointers exposed for advanced tests if needed.
    VkDevice device() const { return device_; }
    VkQueue queue() const { return queue_; }

private:
    bool load_vulkan_library(const char *override_lib);
    uint32_t find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags required,
                              VkMemoryPropertyFlags preferred, VkMemoryPropertyFlags avoid) const;

    void *dl_handle_ = nullptr;
    bool ready_ = false;
    DeviceCaps caps_;

    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    VkQueryPool query_pool_ = VK_NULL_HANDLE;
    uint32_t query_count_ = 64;

    // Dynamically loaded Vulkan 1.0 entry points
    PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr_ = nullptr;
    PFN_vkEnumerateInstanceVersion vkEnumerateInstanceVersion_ = nullptr;
    PFN_vkCreateInstance vkCreateInstance_ = nullptr;
    PFN_vkDestroyInstance vkDestroyInstance_ = nullptr;
    PFN_vkEnumeratePhysicalDevices vkEnumeratePhysicalDevices_ = nullptr;
    PFN_vkGetPhysicalDeviceProperties vkGetPhysicalDeviceProperties_ = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties vkGetPhysicalDeviceQueueFamilyProperties_ = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties vkGetPhysicalDeviceMemoryProperties_ = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties vkEnumerateDeviceExtensionProperties_ = nullptr;
    PFN_vkCreateDevice vkCreateDevice_ = nullptr;
    PFN_vkGetDeviceProcAddr vkGetDeviceProcAddr_ = nullptr;

    PFN_vkDestroyDevice vkDestroyDevice_ = nullptr;
    PFN_vkGetDeviceQueue vkGetDeviceQueue_ = nullptr;
    PFN_vkCreateBuffer vkCreateBuffer_ = nullptr;
    PFN_vkDestroyBuffer vkDestroyBuffer_ = nullptr;
    PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements_ = nullptr;
    PFN_vkAllocateMemory vkAllocateMemory_ = nullptr;
    PFN_vkFreeMemory vkFreeMemory_ = nullptr;
    PFN_vkBindBufferMemory vkBindBufferMemory_ = nullptr;
    PFN_vkMapMemory vkMapMemory_ = nullptr;
    PFN_vkUnmapMemory vkUnmapMemory_ = nullptr;
    PFN_vkFlushMappedMemoryRanges vkFlushMappedMemoryRanges_ = nullptr;
    PFN_vkInvalidateMappedMemoryRanges vkInvalidateMappedMemoryRanges_ = nullptr;
    PFN_vkCreateShaderModule vkCreateShaderModule_ = nullptr;
    PFN_vkDestroyShaderModule vkDestroyShaderModule_ = nullptr;
    PFN_vkCreateDescriptorSetLayout vkCreateDescriptorSetLayout_ = nullptr;
    PFN_vkDestroyDescriptorSetLayout vkDestroyDescriptorSetLayout_ = nullptr;
    PFN_vkCreatePipelineLayout vkCreatePipelineLayout_ = nullptr;
    PFN_vkDestroyPipelineLayout vkDestroyPipelineLayout_ = nullptr;
    PFN_vkCreateComputePipelines vkCreateComputePipelines_ = nullptr;
    PFN_vkDestroyPipeline vkDestroyPipeline_ = nullptr;
    PFN_vkCreateDescriptorPool vkCreateDescriptorPool_ = nullptr;
    PFN_vkDestroyDescriptorPool vkDestroyDescriptorPool_ = nullptr;
    PFN_vkAllocateDescriptorSets vkAllocateDescriptorSets_ = nullptr;
    PFN_vkUpdateDescriptorSets vkUpdateDescriptorSets_ = nullptr;
    PFN_vkCreateCommandPool vkCreateCommandPool_ = nullptr;
    PFN_vkDestroyCommandPool vkDestroyCommandPool_ = nullptr;
    PFN_vkAllocateCommandBuffers vkAllocateCommandBuffers_ = nullptr;
    PFN_vkFreeCommandBuffers vkFreeCommandBuffers_ = nullptr;
    PFN_vkResetCommandBuffer vkResetCommandBuffer_ = nullptr;
    PFN_vkBeginCommandBuffer vkBeginCommandBuffer_ = nullptr;
    PFN_vkEndCommandBuffer vkEndCommandBuffer_ = nullptr;
    PFN_vkCmdBindPipeline vkCmdBindPipeline_ = nullptr;
    PFN_vkCmdBindDescriptorSets vkCmdBindDescriptorSets_ = nullptr;
    PFN_vkCmdPushConstants vkCmdPushConstants_ = nullptr;
    PFN_vkCmdDispatch vkCmdDispatch_ = nullptr;
    PFN_vkCmdPipelineBarrier vkCmdPipelineBarrier_ = nullptr;
    PFN_vkCreateFence vkCreateFence_ = nullptr;
    PFN_vkDestroyFence vkDestroyFence_ = nullptr;
    PFN_vkResetFences vkResetFences_ = nullptr;
    PFN_vkWaitForFences vkWaitForFences_ = nullptr;
    PFN_vkQueueSubmit vkQueueSubmit_ = nullptr;
    PFN_vkQueueWaitIdle vkQueueWaitIdle_ = nullptr;
    PFN_vkCreateQueryPool vkCreateQueryPool_ = nullptr;
    PFN_vkDestroyQueryPool vkDestroyQueryPool_ = nullptr;
    PFN_vkCmdResetQueryPool vkCmdResetQueryPool_ = nullptr;
    PFN_vkCmdWriteTimestamp vkCmdWriteTimestamp_ = nullptr;
    PFN_vkGetQueryPoolResults vkGetQueryPoolResults_ = nullptr;
};

}  // namespace lfm3_vk
