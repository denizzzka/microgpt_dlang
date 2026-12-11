/*
GPU kernels for the all-resident version of microgpt. pukan is used as-is:
the GEMM shader comes from pukan's compiled_shaders, the elementwise kernel
is built into this project's compiled_shaders.
*/

module gpu_kernels;

import pukan.graphics.common.shaders: shaderStage;
import pukan.vulkan.bindings;
import pukan.vulkan.commands: CommandPool;
import pukan.vulkan.computation: Compute, Params;
import pukan.vulkan.logical_device: LogicalDevice;
import pukan.vulkan.memory: MemoryBufferMappedToCPU;
import pukan.vulkan.pipelines: PipelineFactory;
import pukan.vulkan.requirements: Requirement;
import std.meta: AliasSeq;

/// Push constants of the elementwise shader. Must match the GLSL block layout.
struct EwParams
{
    uint op, n, d1, d2;
    float f1, f2, f3, f4, f5, f6;
    uint i1, i2, i3, i4;
}

enum EwOp : uint
{
    zero,
    copy,
    add,
    relu,
    reluBwd,
    embedSum,
    extract,
    scatter,
    rmsFwd,
    rmsBwd,
    softmaxCausal,
    softmaxCe,
    dlogits,
    softmaxBwd,
    embedWte,
    embedWpe,
    adam,
    transpose,
}

/// A float tensor that lives in host-visible Vulkan memory and is read/written
/// directly by compute shaders. No staging transfers are needed.
final class GBuf
{
    MemoryBufferMappedToCPU buf;
    size_t len;

    this(LogicalDevice dev, size_t n)
    in(n > 0)
    {
        len = n;
        buf = dev.create!MemoryBufferMappedToCPU(
            n * float.sizeof,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        );
        auto mapped = cast(float[]) buf.cpuBuf;
        mapped[] = 0; // GEMM shader reads C even when beta is 0
    }

    ~this()
    {
        if(buf)
            destroy(buf);
    }

    float[] host()
    {
        return cast(float[]) buf.cpuBuf;
    }

    VkBuffer vk() => buf.buf;

    VkDeviceSize bytes() const => cast(VkDeviceSize) len * float.sizeof;
}

/// Generic elementwise/reduction kernel: four bound buffers + push constants.
final class EwKernel : Compute
{
    private VkDescriptorBufferInfo[4] infos;

    this(LogicalDevice dev, PipelineFactory pipelines)
    {
        VkDescriptorSetLayoutBinding[] layoutBindings;
        foreach(binding; 0 .. 4)
            layoutBindings ~= VkDescriptorSetLayoutBinding(
                binding: cast(uint) binding,
                descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptorCount: 1,
                stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
            );

        VkPushConstantRange pushConstant = {
            stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
            offset: 0,
            size: EwParams.sizeof,
        };

        super(dev, pipelines, shaderStage!"microgpt_ew.spv"(
            VK_SHADER_STAGE_COMPUTE_BIT,
            layoutBindings,
            pushConstant,
        ));
    }

    void bind(uint slot, GBuf b, size_t offsetFloats = 0)
    in(slot < 4)
    in(offsetFloats <= b.len)
    {
        const bytes = cast(VkDeviceSize) (b.len - offsetFloats) * float.sizeof;
        infos[slot] = VkDescriptorBufferInfo(b.vk, cast(VkDeviceSize) offsetFloats * float.sizeof, bytes);
        bindBuffer(slot, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, infos[slot]);
        commitDescriptorWrites();
    }

    void record(VkCommandBuffer cmd, EwParams p)
    {
        dispatch(cmd, &p, (p.n + 63) / 64, 1, 1);
    }
}

/// GEMM kernel that reads A and B and writes C from arbitrary GPU buffers,
/// so GEMMs can be chained without downloading intermediate results.
final class GpuGemm : Compute
{
    private alias requirements = AliasSeq!(
        Requirement!(VkPhysicalDeviceVulkan13Features.maintenance4),
        Requirement!(VkPhysicalDeviceLimits.maxComputeWorkGroupInvocations, 256),
        Requirement!(VkQueueFamilyProperties.queueFlags, VK_QUEUE_COMPUTE_BIT),
    );

    enum workgroupSize = 16;

    private VkDescriptorBufferInfo[3] infos;

    this(LogicalDevice dev, PipelineFactory pipelines)
    {
        VkDescriptorSetLayoutBinding[] layoutBindings;
        foreach(binding; 0 .. 3)
            layoutBindings ~= VkDescriptorSetLayoutBinding(
                binding: cast(uint) binding,
                descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptorCount: 1,
                stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
            );

        VkPushConstantRange pushConstant = {
            stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
            offset: 0,
            size: Params.sizeof,
        };

        uint[2] workgroupSizes = [workgroupSize, workgroupSize];
        VkSpecializationMapEntry[2] mapEntries = [
            VkSpecializationMapEntry(constantID: 0, offset: 0, size: uint.sizeof),
            VkSpecializationMapEntry(constantID: 1, offset: uint.sizeof, size: uint.sizeof),
        ];
        VkSpecializationInfo specialization = {
            mapEntryCount: cast(uint) mapEntries.length,
            pMapEntries: mapEntries.ptr,
            dataSize: workgroupSizes.sizeof,
            pData: cast(const void*) workgroupSizes.ptr,
        };

        super(dev, pipelines, shaderStage!"gemm.spv"(
            VK_SHADER_STAGE_COMPUTE_BIT,
            layoutBindings,
            pushConstant,
        ), &specialization);
    }

    void bind(uint slot, GBuf b, size_t offsetFloats = 0)
    in(slot < 3)
    in(offsetFloats <= b.len)
    {
        const bytes = cast(VkDeviceSize) (b.len - offsetFloats) * float.sizeof;
        infos[slot] = VkDescriptorBufferInfo(b.vk, cast(VkDeviceSize) offsetFloats * float.sizeof, bytes);
        bindBuffer(slot, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, infos[slot]);
        commitDescriptorWrites();
    }

    void record(VkCommandBuffer cmd, uint M, uint N, uint K, float alpha = 1.0f, float beta = 0.0f)
    {
        auto params = Params(M, N, K, alpha, beta);
        dispatch(
            cmd,
            &params,
            (N + workgroupSize - 1) / workgroupSize,
            (M + workgroupSize - 1) / workgroupSize,
            1,
        );
    }
}
