const std = @import("std");
const builtin = @import("builtin");
const core = @import("core");
const weights = @import("weights.zig");
const Allocator = std.mem.Allocator;
const Env = std.process.Environ.Map;
const gib = 1 << 30;
const ram_margin = 2 * gib;

pub const STREAM_GROUP = 16;

pub const OffloadMode = union(enum) {
    auto,
    off,
    all,
    layers: usize,

    pub fn parse(raw: []const u8) error{InvalidOffloadMode}!OffloadMode {
        const value = std.mem.trim(u8, raw, &std.ascii.whitespace);
        if (value.len == 0 or std.ascii.eqlIgnoreCase(value, "auto")) return .auto;
        if (std.ascii.eqlIgnoreCase(value, "off") or std.ascii.eqlIgnoreCase(value, "none")) return .off;
        if (std.ascii.eqlIgnoreCase(value, "all")) return .all;
        const digits = if (value[0] == '+') value[1..] else value;
        if (digits.len == 0 or std.mem.findNone(u8, digits, "0123456789") != null) return error.InvalidOffloadMode;
        const count = std.fmt.parseInt(usize, digits, 10) catch return error.InvalidOffloadMode;
        return if (count == 0) .off else .{ .layers = count };
    }
};

pub const Plan = struct {
    on_cpu: []const bool,
    host_bytes: usize,
    vram_need: usize,
    vram_free: usize,
    group_bytes: usize,

    pub fn nCpu(self: Plan) usize {
        return std.mem.countScalar(bool, self.on_cpu, true);
    }

    pub fn deinit(self: Plan, allocator: Allocator) void {
        allocator.free(self.on_cpu);
    }
};

pub fn expertBytes(g: *const core.Gguf, layer: usize) usize {
    var bytes: usize = 0;
    inline for (.{ "ffn_gate_up_exps.weight", "ffn_down_exps.weight" }) |suffix| {
        var name: [64]u8 = undefined;
        const key = std.fmt.bufPrint(&name, "blk.{d}." ++ suffix, .{layer}) catch unreachable;
        if (g.tensor(key)) |tensor| bytes += tensor.n_bytes;
    }
    return bytes;
}

pub fn hotnessOrder(allocator: Allocator, g: *const core.Gguf, cfg: *const core.Config) ![]usize {
    const order = try allocator.alloc(usize, cfg.n_phys);
    for (order, 0..) |*layer, i| layer.* = i;
    std.mem.sort(usize, order, .{ g, cfg }, struct {
        fn lessThan(ctx: struct { *const core.Gguf, *const core.Config }, a: usize, b: usize) bool {
            const gguf, const config = ctx;
            const a_core = a >= config.core_start and a < config.core_end;
            const b_core = b >= config.core_start and b < config.core_end;
            if (a_core != b_core) return !a_core;
            const a_bytes = expertBytes(gguf, a);
            const b_bytes = expertBytes(gguf, b);
            return if (a_bytes != b_bytes) a_bytes > b_bytes else a > b;
        }
    }.lessThan);
    return order;
}

const MemoryStatus = extern struct {
    length: u32 = @sizeOf(MemoryStatus),
    load: u32 = 0,
    total_phys: u64 = 0,
    avail_phys: u64 = 0,
    page_file: [2]u64 = @splat(0),
    virtual: [3]u64 = @splat(0),
};

const ProcessMemory = extern struct {
    size: u32 = @sizeOf(ProcessMemory),
    page_faults: u32 = 0,
    peak: usize = 0,
    current: usize = 0,
    quota_and_pagefile: [6]usize = @splat(0),
};

extern "kernel32" fn GlobalMemoryStatusEx(*MemoryStatus) callconv(.winapi) c_int;
extern "kernel32" fn K32GetProcessMemoryInfo(std.os.windows.HANDLE, *ProcessMemory, u32) callconv(.winapi) c_int;

fn procKiB(raw: []const u8, key: []const u8) ?usize {
    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, key)) continue;
        var fields = std.mem.tokenizeAny(u8, line[key.len..], &std.ascii.whitespace);
        const kib = std.fmt.parseInt(usize, fields.next() orelse return null, 10) catch return null;
        if (!std.mem.eql(u8, fields.next() orelse return null, "kB")) return null;
        return std.math.mul(usize, kib, 1024) catch null;
    }
    return null;
}

pub fn freeRam(io: std.Io) ?usize {
    switch (builtin.os.tag) {
        .linux => {
            var buffer: [4096]u8 = undefined;
            const data = std.Io.Dir.cwd().readFile(io, "/proc/meminfo", &buffer) catch return null;
            return procKiB(data, "MemAvailable:");
        },
        .windows => {
            var status: MemoryStatus = .{};
            if (GlobalMemoryStatusEx(&status) == 0) return null;
            return std.math.cast(usize, status.avail_phys);
        },
        else => return null,
    }
}

pub fn workingSet(io: std.Io) ?struct { peak: usize, current: usize } {
    switch (builtin.os.tag) {
        .linux => {
            var buffer: [4096]u8 = undefined;
            const data = std.Io.Dir.cwd().readFile(io, "/proc/self/status", &buffer) catch return null;
            return .{ .peak = procKiB(data, "VmHWM:") orelse return null, .current = procKiB(data, "VmRSS:") orelse return null };
        },
        .windows => {
            var counters: ProcessMemory = .{};
            if (K32GetProcessMemoryInfo(std.os.windows.GetCurrentProcess(), &counters, counters.size) == 0) return null;
            return .{ .peak = counters.peak, .current = counters.current };
        },
        else => return null,
    }
}

fn parseGiB(raw: []const u8) !usize {
    const value = try std.fmt.parseFloat(f64, std.mem.trim(u8, raw, &std.ascii.whitespace));
    if (!std.math.isFinite(value) or value < 0) return error.InvalidMemoryLimit;
    return std.math.lossyCast(usize, value * gib);
}

pub fn effectiveFreeVram(env: *const Env, free: usize, total: usize) error{InvalidVramLimit}!usize {
    const value = env.get("INKLING_VRAM_LIMIT") orelse return free;
    if (value.len == 0) return free;
    return free -| (total -| (parseGiB(value) catch return error.InvalidVramLimit));
}

pub fn plan(
    allocator: Allocator,
    io: std.Io,
    env: *const Env,
    g: *const core.Gguf,
    cfg: *const core.Config,
    base_need: usize,
    vram_free: usize,
    margin: usize,
    mode: OffloadMode,
) !Plan {
    const skip_vram_check = env.contains("INKLING_SKIP_VRAM_CHECK");
    const count = switch (mode) {
        .auto => if (skip_vram_check or vram_free >= base_need +| margin) 0 else cfg.n_phys,
        .off => 0,
        .all => cfg.n_phys,
        .layers => |n| n,
    };
    if (count > cfg.n_phys) return error.TooManyOffloadLayers;
    if (count > 0 and cfg.n_expert == 0) return error.InvalidExpertCount;

    const on_cpu = try allocator.alloc(bool, cfg.n_phys);
    errdefer allocator.free(on_cpu);
    @memset(on_cpu, false);
    var result: Plan = .{ .on_cpu = on_cpu, .host_bytes = 0, .vram_need = base_need, .vram_free = vram_free, .group_bytes = 0 };

    if (count > 0) {
        const order = try hotnessOrder(allocator, g, cfg);
        defer allocator.free(order);
        for (order[0..count]) |layer| {
            const bytes = expertBytes(g, layer);
            on_cpu[layer] = true;
            result.host_bytes = try std.math.add(usize, result.host_bytes, bytes);
            const group = try std.math.mul(usize, bytes / cfg.n_expert, STREAM_GROUP);
            result.group_bytes = @max(result.group_bytes, try std.math.add(usize, group, weights.NATIVE_PAD));
            const resident = std.math.sub(usize, base_need, result.host_bytes) catch return error.InvalidVramBudget;
            result.vram_need = try std.math.add(usize, resident, try std.math.mul(usize, 2, result.group_bytes));
            if (mode == .auto and vram_free >= result.vram_need +| margin) break;
        }
    }
    if (env.contains("INKLING_VRAM_DEBUG")) {
        std.debug.print("offload: {d} layers, host {d} MiB, VRAM {d} + {d} margin / {d} free MiB, group {d} MiB\n", .{
            result.nCpu(), result.host_bytes >> 20, result.vram_need >> 20, margin >> 20, vram_free >> 20, result.group_bytes >> 20,
        });
    }
    if (mode == .auto and !skip_vram_check and vram_free < result.vram_need +| margin)
        return error.InsufficientVramWithOffload;
    if (count > 0) {
        const cap = parseGiB(env.get("INKLING_RAM_LIMIT") orelse "") catch std.math.maxInt(usize);
        if (freeRam(io)) |available| {
            if (@min(available, cap) < result.host_bytes +| ram_margin) return error.InsufficientSystemRam;
        } else {
            std.log.warn("could not read free system RAM; offloading {d} MiB unchecked", .{result.host_bytes >> 20});
        }
    }
    return result;
}

test "planner selects a fitting cold-layer prefix and honors memory controls" {
    const t = std.testing;
    if (freeRam(t.io)) |available| {
        if (available < ram_margin + (384 << 10)) return error.SkipZigTest;
    }
    const a = t.allocator;
    var env = Env.init(a);
    defer env.deinit();
    var g: core.Gguf = undefined;
    g.index = .empty;
    defer g.index.deinit(a);
    var tensors: [6]core.TensorInfo = undefined;
    var names: [6][64]u8 = undefined;
    for (&tensors, &names, [_]usize{ 128, 480, 512, 256, 128, 64 }, 0..) |*tensor, *name, kib, i| {
        tensor.* = .{
            .name = try std.fmt.bufPrint(name, "blk.{d}.ffn_gate_up_exps.weight", .{i}),
            .dims = &.{},
            .ty = .q8_0,
            .offset = 0,
            .n_bytes = kib * 1024,
        };
        try g.index.put(a, tensor.name, i);
    }
    g.tensors = &tensors;

    var cfg: core.Config = undefined;
    cfg.n_phys = tensors.len;
    cfg.core_start = 1;
    cfg.core_end = 3;
    cfg.n_expert = 128;
    const order = try hotnessOrder(a, &g, &cfg);
    defer a.free(order);
    try t.expectEqualSlices(usize, &.{ 3, 4, 0, 5, 2, 1 }, order);

    try env.put("INKLING_VRAM_LIMIT", "1.5");
    try t.expectEqual(@as(usize, gib / 2), try effectiveFreeVram(&env, 3 * gib, 4 * gib));
    const mode = try OffloadMode.parse(" AuTo ");
    const p = try plan(a, t.io, &env, &g, &cfg, 2 << 20, 1800 << 10, 8 << 10, mode);
    defer p.deinit(a);
    try t.expectEqualSlices(bool, &.{ false, false, false, true, true, false }, p.on_cpu);
    try t.expectEqual(@as(usize, 2), p.nCpu());
    try t.expectEqual(@as(usize, 384 << 10), p.host_bytes);
    try t.expectEqual(@as(usize, (32 << 10) + weights.NATIVE_PAD), p.group_bytes);
    try t.expectEqual((2 << 20) - p.host_bytes + 2 * p.group_bytes, p.vram_need);
    try t.expectError(error.InsufficientVramWithOffload, plan(a, t.io, &env, &g, &cfg, 2 << 20, 0, 0, mode));

    try env.put("INKLING_SKIP_VRAM_CHECK", "");
    const skipped = try plan(a, t.io, &env, &g, &cfg, 2 << 20, 0, 0, mode);
    defer skipped.deinit(a);
    try t.expectEqual(@as(usize, 0), skipped.nCpu());
    if (builtin.os.tag == .linux) {
        try t.expect(freeRam(t.io).? > 0);
        const rss = workingSet(t.io).?;
        try t.expect(rss.peak >= rss.current and rss.current > 0);
        try env.put("INKLING_RAM_LIMIT", "0");
        try t.expectError(error.InsufficientSystemRam, plan(a, t.io, &env, &g, &cfg, 2 << 20, 0, 0, try OffloadMode.parse("2")));
    }
    std.debug.print(" order {any}, selected {d}, host {d}, group {d}, VRAM {d} ", .{ order, p.nCpu(), p.host_bytes, p.group_bytes, p.vram_need });
}
