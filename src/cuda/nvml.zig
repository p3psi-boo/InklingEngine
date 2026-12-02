const builtin = @import("builtin");
const Library = @import("driver.zig").Library;

pub const NvmlMemory = extern struct {
    total: u64,
    free: u64,
    used: u64,
};

const Device = *opaque {};
const NVML_SUCCESS = 0;
const Api = struct {
    nvmlInit_v2: *const fn () callconv(.c) c_int,
    nvmlDeviceGetHandleByPciBusId_v2: *const fn ([*:0]const u8, *Device) callconv(.c) c_int,
    nvmlDeviceGetMemoryInfo: *const fn (Device, *NvmlMemory) callconv(.c) c_int,
    nvmlShutdown: *const fn () callconv(.c) c_int,
};

pub fn freeBytes(pci_bus_id: [*:0]const u8) ?u64 {
    var lib = if (builtin.os.tag == .windows)
        Library.open("nvml.dll") catch
            Library.open("C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvml.dll") catch return null
    else
        Library.open("libnvidia-ml.so.1") catch
            Library.open("libnvidia-ml.so") catch return null;
    defer lib.close();

    const api = lib.load(Api) catch return null;
    if (api.nvmlInit_v2() != NVML_SUCCESS) return null;
    defer _ = api.nvmlShutdown();

    var device: Device = undefined;
    if (api.nvmlDeviceGetHandleByPciBusId_v2(pci_bus_id, &device) != NVML_SUCCESS) return null;
    var mem: NvmlMemory = undefined;
    if (api.nvmlDeviceGetMemoryInfo(device, &mem) != NVML_SUCCESS) return null;
    return mem.free;
}
