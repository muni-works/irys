# NVIDIA Vulkan: a dynamically indexed `const` array loses the device

`vkCreateComputePipelines` for the look kernel's `trace` entry returned
`VK_ERROR_UNKNOWN` and lost the device on an RTX 3090, driver 580.196.07
(Linux), with wgpu's Vulkan backend. The same modules compile on Metal.

- `trace_const.wgsl`: the look module (`look::scene_gpu::module_source`), reduced
  by stubbing helper functions while the crash held. `SOBOL_T` is a 3072-word
  module `const`, indexed at run time in `sobol`. **Loses the device.**
- `trace_buffer.wgsl`: the same text, except that `SOBOL_T` is a
  `var<storage, read>`. **Compiles.**
- `*.spv`: both modules translated by the naga 30.0.1 CLI. Entry point: `trace`.

## The construct

naga lowers each run-time index into a `const` array to a Function-storage
copy:

```
%3106 = OpVariable %_ptr_Function__arr_uint_uint_3072 Function
        OpStore %3106 %2592        ; the 3072-word OpConstantComposite
```

`sobol` indexes the table four times, so each call stores 4 × 12 KiB of local
memory. `trace` inlines `sobol` along the path loop. A small kernel with the same
table, with or without ray queries, compiles, so it takes the size of the
whole kernel to cross the line.

## The fix

irys passes the table and the scramble keys in a storage buffer (look:
binding 56 `sobq`, `gpu::sobol_words`; wavefront: `qtab`). The words are the
same, so the sample stream is bit-identical on CPU and Metal.

## Reproduce

Disable the shader cache (`__GL_SHADER_DISK_CACHE=0`), then create a compute
pipeline for `trace` from each module with an auto layout. The `.spv` passes
`spirv-val`, except for VUID-10684 (`ArrayStride` on Workgroup arrays), which
the buffer variant shares.
