const std = @import("std");
const builtin = @import("builtin");

pub const CUdevice = c_int;
pub const CUdeviceptr = u64;
pub const CUcontext = *opaque {};
pub const CUstream = *opaque {};
pub const CUmodule = *opaque {};
pub const CUfunction = *opaque {};
pub const CUevent = *opaque {};
pub const CUgraph = *opaque {};
pub const CUgraphExec = *opaque {};

const cuda_call: std.builtin.CallingConvention = if (builtin.os.tag == .windows) .winapi else .c;
pub const CUhostFn = *const fn (?*anyopaque) callconv(cuda_call) void;

pub const CUresult = enum(c_int) {
    success = 0,
    invalid_value = 1,
    out_of_memory = 2,
    no_device = 100,
    invalid_device = 101,
    not_supported = 801,
    _,
};

pub const CUdevice_attribute = enum(c_int) {
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16,
    CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE = 38,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 97,
    CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED = 115,
    _,
};

pub const CUfunction_attribute = enum(c_int) {
    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8,
};

pub const CUstreamCaptureMode = enum(c_int) {
    CU_STREAM_CAPTURE_MODE_GLOBAL = 0,
    CU_STREAM_CAPTURE_MODE_THREAD_LOCAL = 1,
    CU_STREAM_CAPTURE_MODE_RELAXED = 2,
};

pub const CU_STREAM_NON_BLOCKING: c_uint = 0x1;
pub const CU_MEMHOSTALLOC_PORTABLE: c_uint = 0x01;
pub const CU_MEMHOSTALLOC_DEVICEMAP: c_uint = 0x02;
pub const CU_EVENT_DISABLE_TIMING: c_uint = 0x2;
pub const CU_EVENT_RECORD_EXTERNAL: c_uint = 0x1;
pub const CU_EVENT_WAIT_DEFAULT: c_uint = 0x0;
pub const CU_OCCUPANCY_DEFAULT: c_uint = 0x0;

pub const Api = struct {
    cuInit: *const fn (c_uint) callconv(cuda_call) CUresult,
    cuDeviceGet: *const fn (*CUdevice, c_int) callconv(cuda_call) CUresult,
    cuDeviceGetName: *const fn ([*]u8, c_int, CUdevice) callconv(cuda_call) CUresult,
    cuDeviceGetAttribute: *const fn (*c_int, CUdevice_attribute, CUdevice) callconv(cuda_call) CUresult,
    cuDeviceTotalMem_v2: *const fn (*usize, CUdevice) callconv(cuda_call) CUresult,
    cuDevicePrimaryCtxRetain: *const fn (*CUcontext, CUdevice) callconv(cuda_call) CUresult,
    cuDevicePrimaryCtxRelease_v2: *const fn (CUdevice) callconv(cuda_call) CUresult,
    cuCtxGetCurrent: *const fn (*?CUcontext) callconv(cuda_call) CUresult,
    cuCtxSetCurrent: *const fn (?CUcontext) callconv(cuda_call) CUresult,
    cuGetErrorString: *const fn (CUresult, *?[*:0]const u8) callconv(cuda_call) CUresult,
    cuGetErrorName: *const fn (CUresult, *?[*:0]const u8) callconv(cuda_call) CUresult,
    cuDeviceGetPCIBusId: *const fn ([*]u8, c_int, CUdevice) callconv(cuda_call) CUresult,

    cuStreamCreate: *const fn (*CUstream, c_uint) callconv(cuda_call) CUresult,
    cuStreamDestroy_v2: *const fn (CUstream) callconv(cuda_call) CUresult,
    cuStreamSynchronize: *const fn (?CUstream) callconv(cuda_call) CUresult,
    cuModuleLoadData: *const fn (*CUmodule, *const anyopaque) callconv(cuda_call) CUresult,
    cuModuleGetFunction: *const fn (*CUfunction, CUmodule, [*:0]const u8) callconv(cuda_call) CUresult,
    cuFuncSetAttribute: *const fn (CUfunction, CUfunction_attribute, c_int) callconv(cuda_call) CUresult,
    cuModuleUnload: *const fn (CUmodule) callconv(cuda_call) CUresult,
    cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags: *const fn (*c_int, CUfunction, c_int, usize, c_uint) callconv(cuda_call) CUresult,
    cuLaunchKernel: *const fn (CUfunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, ?CUstream, ?[*]*anyopaque, ?[*]?*anyopaque) callconv(cuda_call) CUresult,
    cuLaunchCooperativeKernel: *const fn (CUfunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, ?CUstream, [*]*anyopaque) callconv(cuda_call) CUresult,
    cuLaunchHostFunc: *const fn (?CUstream, CUhostFn, ?*anyopaque) callconv(cuda_call) CUresult,

    cuMemAllocAsync: *const fn (*CUdeviceptr, usize, ?CUstream) callconv(cuda_call) CUresult,
    cuMemAlloc_v2: *const fn (*CUdeviceptr, usize) callconv(cuda_call) CUresult,
    cuMemFreeAsync: *const fn (CUdeviceptr, ?CUstream) callconv(cuda_call) CUresult,
    cuMemFree_v2: *const fn (CUdeviceptr) callconv(cuda_call) CUresult,
    cuMemsetD8Async: *const fn (CUdeviceptr, u8, usize, ?CUstream) callconv(cuda_call) CUresult,
    cuMemHostAlloc: *const fn (**anyopaque, usize, c_uint) callconv(cuda_call) CUresult,
    cuMemFreeHost: *const fn (*anyopaque) callconv(cuda_call) CUresult,
    cuMemHostGetDevicePointer_v2: *const fn (*CUdeviceptr, *anyopaque, c_uint) callconv(cuda_call) CUresult,
    cuMemcpyHtoDAsync_v2: *const fn (CUdeviceptr, *const anyopaque, usize, ?CUstream) callconv(cuda_call) CUresult,
    cuMemcpyDtoHAsync_v2: *const fn (*anyopaque, CUdeviceptr, usize, ?CUstream) callconv(cuda_call) CUresult,
    cuMemcpyDtoDAsync_v2: *const fn (CUdeviceptr, CUdeviceptr, usize, ?CUstream) callconv(cuda_call) CUresult,
    cuMemGetInfo_v2: *const fn (*usize, *usize) callconv(cuda_call) CUresult,

    cuEventCreate: *const fn (*CUevent, c_uint) callconv(cuda_call) CUresult,
    cuEventRecord: *const fn (CUevent, ?CUstream) callconv(cuda_call) CUresult,
    cuEventRecordWithFlags: *const fn (CUevent, ?CUstream, c_uint) callconv(cuda_call) CUresult,
    cuEventElapsedTime: *const fn (*f32, CUevent, CUevent) callconv(cuda_call) CUresult,
    cuEventSynchronize: *const fn (CUevent) callconv(cuda_call) CUresult,
    cuEventDestroy_v2: *const fn (CUevent) callconv(cuda_call) CUresult,
    cuStreamWaitEvent: *const fn (?CUstream, CUevent, c_uint) callconv(cuda_call) CUresult,

    cuStreamBeginCapture_v2: *const fn (CUstream, CUstreamCaptureMode) callconv(cuda_call) CUresult,
    cuStreamEndCapture: *const fn (CUstream, *?CUgraph) callconv(cuda_call) CUresult,
    cuGraphInstantiateWithFlags: *const fn (*CUgraphExec, CUgraph, c_ulonglong) callconv(cuda_call) CUresult,
    cuGraphLaunch: *const fn (CUgraphExec, ?CUstream) callconv(cuda_call) CUresult,
    cuGraphExecDestroy: *const fn (CUgraphExec) callconv(cuda_call) CUresult,
    cuGraphDestroy: *const fn (CUgraph) callconv(cuda_call) CUresult,
};

pub const Driver = struct {
    lib: Library,
    api: Api,

    pub fn open() !Driver {
        var lib = if (builtin.os.tag == .windows)
            try Library.open("nvcuda.dll")
        else
            Library.open("libcuda.so.1") catch |err| switch (err) {
                error.FileNotFound => try Library.open("libcuda.so"),
                else => return err,
            };
        errdefer lib.close();
        return .{ .lib = lib, .api = try lib.load(Api) };
    }

    pub fn deinit(self: *Driver) void {
        self.lib.close();
        self.* = undefined;
    }

    pub fn call(self: *const Driver, comptime symbol: std.meta.FieldEnum(Api), args: anytype) !void {
        const name = @tagName(symbol);
        const result = @call(.auto, @field(self.api, name), args);
        if (result == .success) return;
        std.log.scoped(.cuda).debug("{s}: {s} ({d}): {s}", .{
            name, self.errorName(result) orelse "unknown", @backingInt(result), self.errorString(result) orelse "no description",
        });
        return switch (result) {
            .invalid_value => error.CudaInvalidValue,
            .out_of_memory => error.CudaOutOfMemory,
            .no_device => error.CudaNoDevice,
            .invalid_device => error.CudaInvalidDevice,
            .not_supported => error.CudaNotSupported,
            else => error.CudaCallFailed,
        };
    }

    pub fn errorName(self: *const Driver, result: CUresult) ?[:0]const u8 {
        var name: ?[*:0]const u8 = null;
        if (self.api.cuGetErrorName(result, &name) != .success) return null;
        return if (name) |s| std.mem.span(s) else null;
    }

    pub fn errorString(self: *const Driver, result: CUresult) ?[:0]const u8 {
        var message: ?[*:0]const u8 = null;
        if (self.api.cuGetErrorString(result, &message) != .success) return null;
        return if (message) |s| std.mem.span(s) else null;
    }
};

pub const Library = struct {
    const win = std.os.windows;
    const load_library_search_dll_load_dir = 0x00000100;
    const load_library_search_system32 = 0x00000800;

    extern "kernel32" fn LoadLibraryExW([*:0]const u16, ?win.HANDLE, win.DWORD) callconv(.winapi) ?win.HMODULE;
    extern "kernel32" fn GetProcAddress(win.HMODULE, [*:0]const u8) callconv(.winapi) ?win.FARPROC;
    extern "kernel32" fn FreeLibrary(win.HMODULE) callconv(.winapi) win.BOOL;

    handle: if (builtin.os.tag == .windows) win.HMODULE else std.DynLib,

    pub fn open(comptime path: [:0]const u8) (std.DynLib.Error || error{ CudaRequiresLibC, UnsupportedPlatform })!Library {
        switch (builtin.os.tag) {
            .windows => {
                const flags = load_library_search_system32 |
                    (if (comptime std.mem.findScalar(u8, path, '\\') != null) load_library_search_dll_load_dir else 0);
                const handle = LoadLibraryExW(std.unicode.utf8ToUtf16LeStringLiteral(path), null, flags) orelse return error.FileNotFound;
                return .{ .handle = handle };
            },
            .linux => {
                if (comptime !builtin.link_libc or (builtin.abi == .musl and builtin.link_mode == .static)) return error.CudaRequiresLibC;
                return .{ .handle = try std.DynLib.openZ(path) };
            },
            else => return error.UnsupportedPlatform,
        }
    }

    pub fn close(self: *Library) void {
        switch (builtin.os.tag) {
            .windows => _ = FreeLibrary(self.handle),
            .linux => if (comptime builtin.link_libc and !(builtin.abi == .musl and builtin.link_mode == .static)) self.handle.close(),
            else => unreachable,
        }
    }

    pub fn load(self: *Library, comptime T: type) error{CudaSymbolNotFound}!T {
        var api: T = undefined;
        const info = @typeInfo(T).@"struct";
        inline for (info.field_names, info.field_types) |name, Symbol| {
            const symbol: ?Symbol = switch (builtin.os.tag) {
                .windows => if (GetProcAddress(self.handle, name)) |proc| @ptrCast(@alignCast(proc)) else null,
                .linux => if (comptime builtin.link_libc and !(builtin.abi == .musl and builtin.link_mode == .static))
                    self.handle.lookup(Symbol, name)
                else
                    null,
                else => null,
            };
            @field(api, name) = symbol orelse {
                std.log.scoped(.cuda).debug("missing symbol {s}", .{name});
                return error.CudaSymbolNotFound;
            };
        }
        return api;
    }
};
