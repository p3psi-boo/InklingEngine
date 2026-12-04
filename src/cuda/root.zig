const std = @import("std");

pub const driver = @import("driver.zig");
pub const nvml = @import("nvml.zig");
pub const abi = @import("abi.zig");

pub const DeviceInfo = struct {
    ordinal: usize,
    name: [256:0]u8 = @splat(0),
    compute_capability: struct { major: c_int, minor: c_int },
    total_mem: usize,
    sm_count: c_int,
    l2_bytes: c_int,
    pci_bus_id: ?[32:0]u8,

    pub fn deviceName(self: *const DeviceInfo) [:0]const u8 {
        return std.mem.sliceTo(&self.name, 0);
    }
};

pub const Arg = union(enum) {
    Ptr: u64,
    I32: i32,
    U32: u32,
    F32: f32,
    Ptrs: abi.Ptrs8,
    Planes: [2]u64,
    ExpertPlanes: [3]u64,
    MvSeg: abi.MvSeg,
    Mv: abi.Mv4,
    MvSegB: abi.MvSegB,
    LoraSeg: abi.LoraSeg,
    Lora: abi.LoraArgs,
    MvB: abi.MvB4,
    Exp: abi.ExpW,
    MvSegQB: abi.MvSegQB,
    MvQB: abi.MvQB4,
    Conv: abi.ConvCommit,
    Ctrl: abi.Ctrl4,
    Mix: abi.MixArgs,
    MvSegQ: abi.MvSegQ,
    MvQ: abi.MvQ4,
    MixQ: abi.MixArgsQ,
    NormQ: abi.NormQ4,
    GemmSeg: abi.GemmSeg,
    Gemm: abi.GemmArgs,
    MvSegG: abi.MvSegG,
    MvG: abi.MvGen,
    GemmSegG: abi.GemmSegG,
    GemmG: abi.GemmGen,
};

fn packArgs(args: []const Arg, params: []*anyopaque) void {
    for (args, params) |*arg, *param| {
        param.* = switch (arg.*) {
            inline else => |*value| @ptrCast(@constCast(value)),
        };
    }
}

pub const Kernel = enum {
    ink_mv_q4_3090,
    ink_gemm_q4_3090,
    ink_gemm_q4_3090_short,
    ink_moe_gate_up_q3_3090,
    ink_moe_down_q3_3090,
    ink_moe8_q3_3090,
    ink_moe_gate_up_g_q3_3090,
    ink_moe_down_g_q3_3090,
    ink_moe_gate_up_tree_q3_3090,
    ink_moe_down_tree_q3_3090,
    ink_dequant_q4_3090,
    ink_dequant_q3_3090,
    ink_embed_split,

    ink_advance_prompt,
    ink_apply_mask,
    ink_apply_mask_rows,
    ink_sample_rows,
    ink_conv_commit,
    ink_conv_state_m,
    ink_spec_steps,
    ink_moe_export,
    ink_argmax,
    ink_attn_chain,
    ink_attn_tree,
    ink_attn_tree_reduce,
    ink_attn_mma,
    ink_attn_prefill,
    ink_attn_prefill_gqa,
    ink_attn_prep2,
    ink_attn_prep_b,
    ink_attn_prep_tree,
    ink_attn_split,
    ink_conv_res,
    ink_conv_res_b,
    ink_conv_res_tree,
    ink_conv_res_tree_b,
    ink_conv_state_b,
    ink_copy,
    ink_ctrl_combine,
    ink_ctrl_down,
    ink_ctrl_down2,
    ink_ctrl_up,
    ink_ctrl_up_h,
    ink_dequant_rows,
    ink_df_anchor,
    ink_df_conv,
    ink_df_feat_q8,
    ink_df_gate,
    ink_df_gather,
    ink_df_select,
    ink_df_select_tree,
    ink_df_topk16,
    ink_ds_attn,
    ink_ds_qk_rope,
    ink_ds_swiglu_q8,
    ink_embed,
    ink_embed_b,
    ink_embed_gen,
    ink_gemm_gen,
    ink_gemm_q8,
    ink_gemm_q8_m16,
    ink_gemm_q8_m16n32,
    ink_mix6_1,
    ink_mix6_3,
    ink_mix6_4,
    ink_moe8,
    ink_moe8_ad,
    ink_moe8b4,
    ink_moe8b8,
    ink_moe_combine,
    ink_moe_combine_conv_tree,
    ink_moe_down7,
    ink_moe_down_g,
    ink_moe_down_g_ad,
    ink_moe_down_tree,
    ink_moe_down_tree_ad,
    ink_moe_down_tree_ad_s,
    ink_moe_down_tree_ad_l,
    ink_moe_down_tree_ad_m16,
    ink_moe_down_tree_ad_u,
    ink_moe_down_gen,
    ink_moe_down_genb,
    ink_moe_down_genb_nv,
    ink_moe_down_genb_sp20,
    ink_moe_down_genb_sp39,
    ink_moe_down_genb_sp42,
    ink_moe_down_genb_sp6,
    ink_moe_down_genb_sp7,
    ink_moe_down_nv,
    ink_moe_down_sp20,
    ink_moe_down_sp39,
    ink_moe_down_sp42,
    ink_moe_down_sp6,
    ink_moe_down_sp7,
    ink_moe_gate_up7,
    ink_moe_gate_up_g,
    ink_moe_gate_up_g_ad,
    ink_moe_gate_up_tree,
    ink_moe_gate_up_tree_ad,
    ink_moe_gate_up_tree_ad_s,
    ink_moe_gate_up_tree_ad_l,
    ink_moe_gate_up_tree_ad_m16,
    ink_moe_gate_up_tree_ad_u,
    ink_moe_gate_up_gen,
    ink_moe_gate_up_genb,
    ink_moe_gate_up_genb_sp16,
    ink_moe_gate_up_genb_sp17,
    ink_moe_gate_up_genb_sp18,
    ink_moe_gate_up_genb_sp19,
    ink_moe_gate_up_genb_sp21,
    ink_moe_gate_up_genb_sp22,
    ink_moe_gate_up_genb_sp23,
    ink_moe_gate_up_genb_sp29,
    ink_moe_gate_up_sp16,
    ink_moe_gate_up_sp17,
    ink_moe_gate_up_sp18,
    ink_moe_gate_up_sp19,
    ink_moe_gate_up_sp21,
    ink_moe_gate_up_sp22,
    ink_moe_gate_up_sp23,
    ink_moe_gate_up_sp29,
    ink_moe_route,
    ink_moe_route_tree,
    ink_moe_sum_genb,
    ink_moe_union_genb,
    ink_mv_bf16,
    ink_mv_bf16b,
    ink_mv_gen,
    ink_mv_q8q,
    ink_mv_q8q_b,
    ink_mv_q8q_b9,
    ink_mv_q8q_b17,
    ink_rmsnorm_q2,
    ink_router4,
    ink_router_b,
    ink_router_tree,
    ink_rowrms,
    ink_sample,
    ink_sgemm,
    ink_sgemm_reduce,
    ink_softcap,
    ink_topk_b,
    ink_topk_route_tree,
    ink_tree_conv_commit,
    ink_tree_kv_commit,
    ink_tree_verify_commit,
};

pub const Gpu = struct {
    const gqa_shared_bytes = 96 * 1024;

    allocator: std.mem.Allocator,
    io: std.Io,
    cuda: driver.Driver,
    device: driver.CUdevice,
    context: driver.CUcontext,
    module: driver.CUmodule,
    stream: Stream,
    copy_stream: ?Stream,
    info: DeviceInfo,
    memory_pools: bool,
    prefill_gqa: bool,
    funcs: [@typeInfo(Kernel).@"enum".field_names.len]driver.CUfunction = undefined,

    pub fn init(allocator: std.mem.Allocator, io: std.Io, ordinal: usize, fatbin: []const u8, with_copy_stream: bool) !*Gpu {
        const index = std.math.cast(c_int, ordinal) orelse return error.CudaInvalidDevice;
        if (fatbin.len == 0) return error.EmptyFatbin;

        var cuda = try driver.Driver.open();
        errdefer cuda.deinit();
        try cuda.call(.cuInit, .{0});

        var device: driver.CUdevice = undefined;
        try cuda.call(.cuDeviceGet, .{ &device, index });

        const major = try attribute(&cuda, device, .CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR);
        const minor = try attribute(&cuda, device, .CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR);
        if (major < 7 or (major == 7 and minor < 5)) return error.UnsupportedComputeCapability;

        var info: DeviceInfo = .{
            .ordinal = ordinal,
            .compute_capability = .{ .major = major, .minor = minor },
            .total_mem = undefined,
            .sm_count = try attribute(&cuda, device, .CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT),
            .l2_bytes = try attribute(&cuda, device, .CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE),
            .pci_bus_id = null,
        };
        try cuda.call(.cuDeviceGetName, .{ &info.name, info.name.len, device });
        try cuda.call(.cuDeviceTotalMem_v2, .{ &info.total_mem, device });
        var pci_id: [32:0]u8 = @splat(0);
        if (cuda.call(.cuDeviceGetPCIBusId, .{ &pci_id, pci_id.len, device })) |_| {
            info.pci_bus_id = pci_id;
        } else |_| {}

        const memory_pools = try attribute(&cuda, device, .CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED) != 0;

        var previous: ?driver.CUcontext = null;
        try cuda.call(.cuCtxGetCurrent, .{&previous});
        var context: driver.CUcontext = undefined;
        try cuda.call(.cuDevicePrimaryCtxRetain, .{ &context, device });
        errdefer cuda.call(.cuDevicePrimaryCtxRelease_v2, .{device}) catch {};
        if (previous != context) try cuda.call(.cuCtxSetCurrent, .{context});
        errdefer if (previous != context) cuda.call(.cuCtxSetCurrent, .{previous}) catch {};

        var module: driver.CUmodule = undefined;
        try cuda.call(.cuModuleLoadData, .{ &module, fatbin.ptr });
        errdefer cuda.call(.cuModuleUnload, .{module}) catch {};

        const gpu = try allocator.create(Gpu);
        errdefer allocator.destroy(gpu);
        gpu.* = .{
            .allocator = allocator,
            .io = io,
            .cuda = cuda,
            .device = device,
            .context = context,
            .module = module,
            .stream = undefined,
            .copy_stream = null,
            .info = info,
            .memory_pools = memory_pools,
            .prefill_gqa = major >= 8 and try attribute(&cuda, device, .CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN) >= gqa_shared_bytes,
        };
        for (std.enums.values(Kernel)) |kernel| {
            var handle: driver.CUfunction = undefined;
            try cuda.call(.cuModuleGetFunction, .{ &handle, module, @tagName(kernel).ptr });
            gpu.funcs[@backingInt(kernel)] = handle;
        }
        if (gpu.prefill_gqa) try cuda.call(.cuFuncSetAttribute, .{ gpu.funcs[@backingInt(Kernel.ink_attn_prefill_gqa)], .CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, gqa_shared_bytes });
        gpu.stream = try gpu.createStream();
        errdefer gpu.stream.deinit();
        if (with_copy_stream) gpu.copy_stream = try gpu.createStream();
        return gpu;
    }

    pub fn deinit(self: *Gpu) void {
        var previous: ?driver.CUcontext = null;
        self.cuda.call(.cuCtxGetCurrent, .{&previous}) catch {};
        if (self.bind()) |_| {
            self.stream.sync() catch {};
            if (self.copy_stream) |*stream| stream.sync() catch {};
            self.cuda.call(.cuModuleUnload, .{self.module}) catch {};
            if (self.copy_stream) |*stream| stream.deinit();
            self.stream.deinit();
            if (previous != self.context) self.cuda.call(.cuCtxSetCurrent, .{previous}) catch {};
        } else |_| {}
        self.cuda.call(.cuDevicePrimaryCtxRelease_v2, .{self.device}) catch {};
        self.cuda.deinit();
        self.allocator.destroy(self);
    }

    fn attribute(cuda: *const driver.Driver, device: driver.CUdevice, attr: driver.CUdevice_attribute) !c_int {
        var value: c_int = undefined;
        try cuda.call(.cuDeviceGetAttribute, .{ &value, attr, device });
        return value;
    }

    pub fn bind(self: *const Gpu) !void {
        var current: ?driver.CUcontext = null;
        try self.cuda.call(.cuCtxGetCurrent, .{&current});
        if (current != self.context) try self.cuda.call(.cuCtxSetCurrent, .{self.context});
    }

    pub fn vram(self: *const Gpu) !struct { free: usize, total: usize } {
        try self.bind();
        var free: usize = undefined;
        var total: usize = undefined;
        try self.cuda.call(.cuMemGetInfo_v2, .{ &free, &total });
        return .{ .free = free, .total = total };
    }

    pub fn freeVram(self: *const Gpu) !usize {
        const free = (try self.vram()).free;
        if (self.info.pci_bus_id) |*pci_id| {
            if (nvml.freeBytes(pci_id)) |nvml_free| return @min(free, nvml_free);
        }
        return free;
    }

    pub fn totalVram(self: *const Gpu) !usize {
        return (try self.vram()).total;
    }

    pub fn createStream(self: *const Gpu) !Stream {
        try self.bind();
        var handle: driver.CUstream = undefined;
        try self.cuda.call(.cuStreamCreate, .{ &handle, driver.CU_STREAM_NON_BLOCKING });
        return .{ .gpu = self, .handle = handle };
    }

    pub fn createEvent(self: *const Gpu) !Event {
        return self.event(driver.CU_EVENT_DISABLE_TIMING);
    }

    pub fn createTimingEvent(self: *const Gpu) !Event {
        return self.event(0);
    }

    fn event(self: *const Gpu, flags: c_uint) !Event {
        try self.bind();
        var handle: driver.CUevent = undefined;
        try self.cuda.call(.cuEventCreate, .{ &handle, flags });
        return .{ .gpu = self, .handle = handle };
    }

    pub fn sync(self: *const Gpu) !void {
        return self.stream.sync();
    }

    pub fn allocUninit(self: *const Gpu, bytes: usize) !DevBuf {
        return self.stream.allocUninit(bytes);
    }

    pub fn allocSlab(self: *const Gpu, bytes: usize) !DevBuf {
        try self.bind();
        var address: u64 = undefined;
        try self.cuda.call(.cuMemAlloc_v2, .{ &address, bytes });
        return .{ .gpu = self, .address = address, .bytes = bytes, .pool = false };
    }

    pub fn allocZeroed(self: *const Gpu, bytes: usize) !DevBuf {
        var buf = try self.allocUninit(bytes);
        errdefer buf.deinit();
        try self.memsetZero(buf.ptr(), @max(bytes, 1));
        return buf;
    }

    pub fn allocHostMapped(self: *const Gpu, bytes: usize) !HostMapped {
        const mapped = try self.allocHostMappedUninit(bytes);
        @memset(mapped.host[0..@max(bytes, @sizeOf(i32))], 0);
        return mapped;
    }

    pub fn allocHostMappedUninit(self: *const Gpu, bytes: usize) !HostMapped {
        try self.bind();
        const retry_delays_ms = [_]i64{ 0, 200, 400, 800 };
        for (retry_delays_ms, 1..) |delay, attempt| {
            if (delay != 0) try self.io.sleep(.fromMilliseconds(delay), .awake);
            return HostMapped.init(self, bytes) catch |err| {
                if (attempt == retry_delays_ms.len) return err;
                continue;
            };
        }
        unreachable;
    }

    pub fn upload(self: *const Gpu, data: []const u8) !DevBuf {
        var buf = try self.allocUninit(data.len);
        errdefer buf.deinit();
        if (data.len != 0) {
            try self.stream.copyH2D(buf.ptr(), data);
            try self.sync();
        }
        return buf;
    }

    pub fn readF32(self: *const Gpu, src: u64, count: usize) ![]f32 {
        return self.read(f32, src, count);
    }

    pub fn readI32(self: *const Gpu, src: u64, count: usize) ![]i32 {
        return self.read(i32, src, count);
    }

    fn read(self: *const Gpu, comptime T: type, src: u64, count: usize) ![]T {
        const out = try self.allocator.alloc(T, count);
        errdefer self.allocator.free(out);
        if (count != 0) {
            try self.bind();
            const bytes = std.mem.sliceAsBytes(out);
            try self.cuda.call(.cuMemcpyDtoHAsync_v2, .{ bytes.ptr, src, bytes.len, self.stream.handle });
            try self.sync();
        }
        return out;
    }

    pub fn copyD2D(self: *const Gpu, dst: u64, src: u64, bytes: usize) !void {
        return self.stream.copyD2D(dst, src, bytes);
    }

    pub fn memsetZero(self: *const Gpu, dst: u64, bytes: usize) !void {
        if (bytes == 0) return;
        try self.bind();
        try self.cuda.call(.cuMemsetD8Async, .{ dst, 0, bytes, self.stream.handle });
    }

    pub fn occupancyMaxBlocks(self: *Gpu, kernel: Kernel, block: u32) !u32 {
        const block_size = std.math.cast(c_int, block) orelse return error.CudaInvalidValue;
        const handle = self.funcs[@backingInt(kernel)];
        var active: c_int = undefined;
        try self.cuda.call(.cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags, .{ &active, handle, block_size, 0, driver.CU_OCCUPANCY_DEFAULT });
        return @intCast(active);
    }

    pub fn launch(self: *Gpu, kernel: Kernel, grid: u32, block: u32, args: []const Arg) !void {
        return self.launch3D(kernel, .{ grid, 1, 1 }, block, args);
    }

    pub fn launch2D(self: *Gpu, kernel: Kernel, grid: [2]u32, block: u32, args: []const Arg) !void {
        return self.launch3D(kernel, .{ grid[0], grid[1], 1 }, block, args);
    }

    pub fn launch3D(self: *Gpu, kernel: Kernel, grid: [3]u32, block: u32, args: []const Arg) !void {
        const handle = self.funcs[@backingInt(kernel)];
        var stack: [32]*anyopaque = undefined;
        const params = if (args.len <= stack.len) stack[0..args.len] else try self.allocator.alloc(*anyopaque, args.len);
        defer if (args.len > stack.len) self.allocator.free(params);
        packArgs(args, params);
        if (kernel == .ink_moe8_q3_3090) {
            return self.cuda.call(.cuLaunchCooperativeKernel, .{ handle, grid[0], grid[1], grid[2], block, 1, 1, 0, self.stream.handle, params.ptr });
        }
        try self.cuda.call(.cuLaunchKernel, .{ handle, grid[0], grid[1], grid[2], block, 1, 1, @as(u32, if (kernel == .ink_attn_prefill_gqa) gqa_shared_bytes else 0), self.stream.handle, if (params.len == 0) null else params.ptr, null });
    }

    pub fn launchHostFunc(self: *const Gpu, callback: driver.CUhostFn, data: ?*anyopaque) !void {
        try self.bind();
        try self.cuda.call(.cuLaunchHostFunc, .{ self.stream.handle, callback, data });
    }
};

pub const Stream = struct {
    gpu: *const Gpu,
    handle: driver.CUstream,

    pub fn allocUninit(self: Stream, bytes: usize) !DevBuf {
        try self.gpu.bind();
        var address: u64 = undefined;
        if (self.gpu.memory_pools) {
            try self.gpu.cuda.call(.cuMemAllocAsync, .{ &address, @max(bytes, 1), self.handle });
        } else {
            try self.gpu.cuda.call(.cuMemAlloc_v2, .{ &address, @max(bytes, 1) });
        }
        return .{ .gpu = self.gpu, .address = address, .bytes = bytes, .pool = self.gpu.memory_pools };
    }

    pub fn sync(self: Stream) !void {
        try self.gpu.bind();
        try self.gpu.cuda.call(.cuStreamSynchronize, .{self.handle});
    }

    pub fn copyH2D(self: Stream, dst: u64, data: []const u8) !void {
        if (data.len == 0) return;
        try self.gpu.bind();
        try self.gpu.cuda.call(.cuMemcpyHtoDAsync_v2, .{ dst, data.ptr, data.len, self.handle });
    }

    pub fn copyD2H(self: Stream, dst: []u8, src: u64) !void {
        if (dst.len == 0) return;
        try self.gpu.bind();
        try self.gpu.cuda.call(.cuMemcpyDtoHAsync_v2, .{ dst.ptr, src, dst.len, self.handle });
    }

    pub fn copyD2D(self: Stream, dst: u64, src: u64, bytes: usize) !void {
        if (bytes == 0) return;
        try self.gpu.bind();
        try self.gpu.cuda.call(.cuMemcpyDtoDAsync_v2, .{ dst, src, bytes, self.handle });
    }

    pub fn deinit(self: *Stream) void {
        self.gpu.bind() catch return;
        self.gpu.cuda.call(.cuStreamDestroy_v2, .{self.handle}) catch {};
        self.* = undefined;
    }
};

pub const DevBuf = struct {
    pool: bool,
    gpu: *const Gpu,
    address: u64,
    bytes: usize,

    pub fn ptr(self: DevBuf) u64 {
        return self.address;
    }

    pub fn sliceOffset(self: DevBuf, off: usize) u64 {
        std.debug.assert(off <= self.bytes);
        return self.address + off;
    }

    pub fn deinit(self: *DevBuf) void {
        self.gpu.bind() catch return;
        if (self.pool) {
            self.gpu.cuda.call(.cuMemFreeAsync, .{ self.address, self.gpu.stream.handle }) catch {};
        } else {
            self.gpu.sync() catch {};
            self.gpu.cuda.call(.cuMemFree_v2, .{self.address}) catch {};
        }
        self.* = undefined;
    }
};

pub const HostMapped = struct {
    gpu: *const Gpu,
    host: [*]align(@alignOf(i32)) u8,
    device_ptr: u64,
    bytes: usize,

    fn init(gpu: *const Gpu, bytes: usize) !HostMapped {
        var host: *anyopaque = undefined;
        try gpu.cuda.call(.cuMemHostAlloc, .{
            &host,
            @max(bytes, @sizeOf(i32)),
            driver.CU_MEMHOSTALLOC_PORTABLE | driver.CU_MEMHOSTALLOC_DEVICEMAP,
        });
        errdefer gpu.cuda.call(.cuMemFreeHost, .{host}) catch {};

        var mapped: u64 = undefined;
        try gpu.cuda.call(.cuMemHostGetDevicePointer_v2, .{ &mapped, host, 0 });
        return .{ .gpu = gpu, .host = @ptrCast(@alignCast(host)), .device_ptr = mapped, .bytes = bytes };
    }

    pub fn readVolatileI32(self: HostMapped, idx: usize) i32 {
        std.debug.assert(idx < self.bytes / @sizeOf(i32));
        const words: [*]const volatile i32 = @ptrCast(self.host);
        return words[idx];
    }

    pub fn asMutSlice(self: *HostMapped) []u8 {
        return self.host[0..self.bytes];
    }

    pub fn asSlice(self: HostMapped) []const u8 {
        return self.host[0..self.bytes];
    }

    pub fn devPtr(self: HostMapped) u64 {
        return self.device_ptr;
    }

    pub fn deinit(self: *HostMapped) void {
        self.gpu.bind() catch return;
        self.gpu.cuda.call(.cuMemFreeHost, .{self.host}) catch {};
        self.* = undefined;
    }
};

pub const Event = struct {
    gpu: *const Gpu,
    handle: driver.CUevent,

    pub fn record(self: Event, stream: Stream) !void {
        try stream.gpu.bind();
        try stream.gpu.cuda.call(.cuEventRecord, .{ self.handle, stream.handle });
    }

    pub fn recordInGraph(self: Event, stream: Stream) !void {
        try self.gpu.cuda.call(.cuEventRecordWithFlags, .{ self.handle, stream.handle, driver.CU_EVENT_RECORD_EXTERNAL });
    }

    pub fn elapsedMs(self: Event, end: Event) !f32 {
        var ms: f32 = undefined;
        try self.gpu.cuda.call(.cuEventElapsedTime, .{ &ms, self.handle, end.handle });
        return ms;
    }

    pub fn sync(self: Event) !void {
        try self.gpu.bind();
        try self.gpu.cuda.call(.cuEventSynchronize, .{self.handle});
    }

    pub fn waitOn(self: Event, stream: Stream) !void {
        try stream.gpu.bind();
        try stream.gpu.cuda.call(.cuStreamWaitEvent, .{ stream.handle, self.handle, driver.CU_EVENT_WAIT_DEFAULT });
    }

    pub fn deinit(self: *Event) void {
        self.gpu.bind() catch return;
        self.gpu.cuda.call(.cuEventDestroy_v2, .{self.handle}) catch {};
        self.* = undefined;
    }
};

pub const Graph = struct {
    gpu: *const Gpu,
    handle: driver.CUgraph,
    exec: driver.CUgraphExec,

    pub fn beginCapture(stream: Stream) !void {
        try stream.gpu.bind();
        try stream.gpu.cuda.call(.cuStreamBeginCapture_v2, .{ stream.handle, driver.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_THREAD_LOCAL });
    }

    pub fn endCaptureInstantiate(stream: Stream) !Graph {
        try stream.gpu.bind();
        const cuda = &stream.gpu.cuda;
        var captured: ?driver.CUgraph = null;
        errdefer if (captured) |handle| cuda.call(.cuGraphDestroy, .{handle}) catch {};
        try cuda.call(.cuStreamEndCapture, .{ stream.handle, &captured });
        const handle = captured orelse return error.CudaCaptureReturnedNoGraph;
        var exec: driver.CUgraphExec = undefined;
        try cuda.call(.cuGraphInstantiateWithFlags, .{ &exec, handle, 0 });
        return .{ .gpu = stream.gpu, .handle = handle, .exec = exec };
    }

    pub fn launch(self: Graph, stream: Stream) !void {
        try stream.gpu.cuda.call(.cuGraphLaunch, .{ self.exec, stream.handle });
    }

    pub fn deinit(self: *Graph) void {
        self.gpu.bind() catch return;
        self.gpu.cuda.call(.cuGraphExecDestroy, .{self.exec}) catch {};
        self.gpu.cuda.call(.cuGraphDestroy, .{self.handle}) catch {};
        self.* = undefined;
    }
};

test "CUDA exports and kernel parameter ABI" {
    inline for (.{ Gpu, Stream, DevBuf, HostMapped, Event, Graph, DeviceInfo, driver.Driver, nvml, abi }) |T| {
        std.testing.refAllDecls(T);
    }

    comptime {
        const info = @typeInfo(Arg).@"union";
        var args: [info.field_names.len]Arg = undefined;
        var params: [args.len]*anyopaque = undefined;
        for (info.field_names, info.field_types, &args) |name, T, *arg| arg.* = @unionInit(Arg, name, std.mem.zeroes(T));
        packArgs(&args, &params);
        for (info.field_names, &args, params) |name, *arg, param| {
            if (param != @as(*anyopaque, @ptrCast(&@field(arg.*, name)))) {
                @compileError("CUDA parameter does not address its payload: " ++ name);
            }
        }
    }
}
