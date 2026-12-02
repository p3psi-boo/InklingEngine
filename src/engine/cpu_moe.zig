const std = @import("std");
const builtin = @import("builtin");
const codecs = @import("codecs.zig");
const Allocator = std.mem.Allocator;
const ExpertFmt = @import("weights.zig").ExpertFmt;
const Atomic = std.atomic.Value;
const pool_io = std.Io.Threaded.global_single_threaded.io();

extern "kernel32" fn SetThreadAffinityMask(std.os.windows.HANDLE, usize) callconv(.winapi) usize;

pub const CpuExp = struct {
    qs: []const u8,
    sc: []const u8,
    fmt: ExpertFmt,
    rows: usize,
    k: usize,
    experts: usize,
    row_sizes: struct { usize, usize },

    pub fn init(qs: []const u8, sc: []const u8, fmt: ExpertFmt, rows: usize, k: usize) !CpuExp {
        if (k == 0 or rows == 0) return error.InvalidExpertShape;
        const q, const s = switch (fmt) {
            .q8_0 => sizes: {
                if (k % 32 != 0) return error.InvalidExpertShape;
                break :sizes .{ k, k / 16 };
            },
            .nvfp4 => sizes: {
                if (k % 64 != 0) return error.InvalidExpertShape;
                break :sizes .{ k / 2, k / 16 };
            },
            .native => |id| sizes: {
                const block = codecs.blockLayout(id) orelse return error.UnsupportedExpertFormat;
                if (!block.decodable) return error.UnsupportedExpertFormat;
                if (k % block.cols != 0) return error.InvalidExpertShape;
                break :sizes .{ try codecs.rowBytes(id, k), @as(usize, 0) };
            },
            .q3_3090, .split => return error.UnsupportedExpertFormat,
        };
        const per_expert = try std.math.mul(usize, q, rows);
        const experts = qs.len / per_expert;
        if (experts == 0 or qs.len % per_expert != 0 or sc.len != try std.math.mul(usize, s, qs.len / q))
            return error.InvalidExpertPlanes;
        return .{ .qs = qs, .sc = sc, .fmt = fmt, .rows = rows, .k = k, .experts = experts, .row_sizes = .{ q, s } };
    }

    pub fn rowBytes(self: CpuExp) struct { usize, usize } {
        return .{ self.row_sizes[0], self.row_sizes[1] };
    }
};

pub const CpuLayer = struct {
    gate_up: CpuExp,
    down: CpuExp,
    gu_scale: ?[]const f32 = null,
    down_scale: ?[]const f32 = null,
};

pub const Pool = struct {
    allocator: Allocator,
    workers: []std.Thread,
    dispatch: std.Io.Mutex = .init,
    mutex: std.Io.Mutex = .init,
    wake: std.Io.Condition = .init,
    epoch: Atomic(usize) = .init(0),
    pending: Atomic(usize) = .init(0),
    job: Job = undefined,
    stopping: bool = false,

    const Job = struct {
        context: *const anyopaque,
        execute: *const fn (*const anyopaque, usize) void,
    };

    pub fn init(allocator: Allocator, n: usize, pin_workers: bool) !*Pool {
        if (n > std.math.maxInt(u16)) return error.TooManyWorkers;
        const self = try allocator.create(Pool);
        errdefer allocator.destroy(self);
        const workers = try allocator.alloc(std.Thread, @max(n, 1) - 1);
        errdefer allocator.free(workers);
        self.* = .{ .allocator = allocator, .workers = workers };
        var started: usize = 0;
        errdefer self.stop(workers[0..started]);
        const pin = builtin.os.tag == .windows and pin_workers and self.threads() <= (std.Thread.getCpuCount() catch 1) / 2;
        for (workers, 1..) |*thread, i| {
            thread.* = try std.Thread.spawn(.{}, worker, .{ self, i, pin });
            started += 1;
        }
        return self;
    }

    pub fn deinit(self: *Pool) void {
        self.stop(self.workers);
        self.allocator.free(self.workers);
        self.allocator.destroy(self);
    }

    fn stop(self: *Pool, workers: []const std.Thread) void {
        self.mutex.lockUncancelable(pool_io);
        self.stopping = true;
        _ = self.epoch.fetchAdd(1, .release);
        self.wake.broadcast(pool_io);
        self.mutex.unlock(pool_io);
        for (workers) |thread| thread.join();
    }

    pub fn threads(self: *const Pool) usize {
        return self.workers.len + 1;
    }

    pub fn run(self: *Pool, context: anytype, comptime execute: fn (@TypeOf(context), usize) void) void {
        self.dispatch.lockUncancelable(pool_io);
        defer self.dispatch.unlock(pool_io);
        if (self.workers.len == 0) {
            execute(context, 0);
            return;
        }

        self.mutex.lockUncancelable(pool_io);
        self.job = .{ .context = @ptrCast(&context), .execute = struct {
            fn call(raw: *const anyopaque, worker_id: usize) void {
                const ctx: *const @TypeOf(context) = @ptrCast(@alignCast(raw));
                execute(ctx.*, worker_id);
            }
        }.call };
        self.pending.store(self.workers.len, .monotonic);
        _ = self.epoch.fetchAdd(1, .release);
        self.wake.broadcast(pool_io);
        self.mutex.unlock(pool_io);

        execute(context, 0);
        while (self.pending.load(.acquire) != 0) std.atomic.spinLoopHint();
    }

    fn worker(self: *Pool, id: usize, pin: bool) void {
        if (builtin.os.tag == .windows and pin and 2 * id < @bitSizeOf(usize))
            _ = SetThreadAffinityMask(std.os.windows.GetCurrentThread(), @as(usize, 1) << @intCast(2 * id));
        var seen: usize = 0;
        while (true) {
            const start = std.Io.Timestamp.now(pool_io, .awake);
            var generation = self.epoch.load(.acquire);
            while (generation == seen and start.nanoseconds != 0) {
                for (0..32) |_| std.atomic.spinLoopHint();
                generation = self.epoch.load(.acquire);
                const now = std.Io.Timestamp.now(pool_io, .awake);
                if (now.nanoseconds == 0 or now.nanoseconds - start.nanoseconds >= 400 * std.time.ns_per_us) break;
            }
            if (generation == seen) {
                self.mutex.lockUncancelable(pool_io);
                generation = self.epoch.load(.acquire);
                while (generation == seen) {
                    self.wake.waitUncancelable(pool_io, &self.mutex);
                    generation = self.epoch.load(.acquire);
                }
                self.mutex.unlock(pool_io);
            }
            if (self.stopping) return;
            seen = generation;
            const job = self.job;
            job.execute(job.context, id);
            _ = self.pending.fetchSub(1, .acq_rel);
        }
    }
};

pub fn defaultThreads() usize {
    return std.math.clamp((std.Thread.getCpuCount() catch 4) / 2, 1, 16);
}

pub const MoeIo = extern struct {
    pub const width = 2304;
    pub const slots = 8;

    xq: [width]i8,
    xd: [width / 32]f32,
    sel: [slots]i32,
    wts: [slots]f32,
    y: [width]f32,
};

comptime {
    if (@sizeOf(MoeIo) != 11872 or @alignOf(MoeIo) != 4 or
        @offsetOf(MoeIo, "xq") != 0 or @offsetOf(MoeIo, "xd") != 2304 or
        @offsetOf(MoeIo, "sel") != 2592 or @offsetOf(MoeIo, "wts") != 2624 or
        @offsetOf(MoeIo, "y") != 2656)
        @compileError("MoeIo must match ink_moe_export");
}

const V32i8 = @Vector(32, i8);
const V32u8 = @Vector(32, u8);
const V8f32 = @Vector(8, f32);
const hardware_fma = switch (builtin.cpu.arch) {
    .x86, .x86_64 => std.Target.x86.featureSetHas(builtin.cpu.features, .fma),
    .aarch64, .aarch64_be => true,
    else => false,
};
const e2m1 = [16]i8{ 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };

const Acts = struct {
    q: []const i8,
    d: []const f32,
    sum: []const i32,
};

inline fn sum16(x: *const [16]i8) i32 {
    return @reduce(.Add, @as(@Vector(16, i32), @intCast(@as(@Vector(16, i8), x.*))));
}

inline fn pack16(dst: []i8, group: usize, q: *const [16]i8) void {
    const offset = group / 4 * 64 + group % 4 * 8;
    dst[offset..][0..8].* = q[0..8].*;
    dst[offset + 32 ..][0..8].* = q[8..16].*;
}

inline fn ue4m3(b: u8) f32 {
    const e = (b >> 3) & 15;
    const m = b & 7;
    if (b == 0x7f) return 0;
    if (e == 0) return @as(f32, @floatFromInt(m)) / 1024;
    return @bitCast(((@as(u32, e) + 119) << 23) | (@as(u32, m) << 20));
}

inline fn fp4(comptime vectorized: bool, bytes: [32]u8, comptime high: bool) [32]i8 {
    if (vectorized) {
        const q = @as(V32u8, bytes) >> @splat(if (high) 4 else 0);
        const mag = q & @as(V32u8, @splat(7));
        const odd = mag & @as(V32u8, @splat(1));
        const abs = @select(u8, mag < @as(V32u8, @splat(4)), mag, @select(u8, mag < @as(V32u8, @splat(6)), odd * @as(V32u8, @splat(2)) + @as(V32u8, @splat(4)), odd * @as(V32u8, @splat(4)) + @as(V32u8, @splat(8))));
        return @select(i8, (q & @as(V32u8, @splat(8))) != @as(V32u8, @splat(0)), @as(V32i8, @bitCast(@as(V32u8, @splat(0)) -% abs)), @as(V32i8, @bitCast(abs)));
    }
    var out: [32]i8 = undefined;
    for (bytes, &out) |v, *q| q.* = e2m1[if (high) v >> 4 else v & 15];
    return out;
}

inline fn laneDot(comptime vectorized: bool, w: [32]i8, x: [32]i8) [8]i32 {
    if (vectorized) {
        const product = @as(@Vector(32, i16), @intCast(@as(V32i8, w))) * @as(@Vector(32, i16), @intCast(@as(V32i8, x)));
        const even = @shuffle(i16, product, undefined, [16]i32{ 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30 });
        const odd = @shuffle(i16, product, undefined, [16]i32{ 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31 });
        const pair = @as(@Vector(16, i32), @intCast(even)) + @as(@Vector(16, i32), @intCast(odd));
        return @shuffle(i32, pair, undefined, [8]i32{ 0, 2, 4, 6, 8, 10, 12, 14 }) +
            @shuffle(i32, pair, undefined, [8]i32{ 1, 3, 5, 7, 9, 11, 13, 15 });
    }
    var out: [8]i32 = @splat(0);
    for (w, x, 0..) |a, b, i| out[i / 4] += @as(i32, a) * b;
    return out;
}

inline fn multiplyAdd(comptime T: type, a: T, b: T, c: T) T {
    return if (hardware_fma) @mulAdd(T, a, b, c) else a * b + c;
}

inline fn accumulate(comptime vectorized: bool, acc: *[8]f32, q: [8]i32, d: [8]f32) void {
    if (vectorized) {
        acc.* = multiplyAdd(V8f32, @floatFromInt(@as(@Vector(8, i32), q)), d, acc.*);
    } else {
        for (acc, q, d) |*v, p, s| v.* = multiplyAdd(f32, @floatFromInt(p), s, v.*);
    }
}

fn dot(comptime vectorized: bool, w: CpuExp, index: usize, x: Acts) f32 {
    const qb, const sb = w.rowBytes();
    const qs = w.qs[index * qb ..][0..qb];
    const sc = w.sc[index * sb ..][0..sb];
    var acc: [8]f32 = @splat(0);
    switch (w.fmt) {
        .native => |id| {
            var native: f32 = 0;
            for (0..w.k / 32) |b| {
                const g = codecs.g32(id, qs, b);
                const p = laneDot(vectorized, g.q, x.q[32 * b ..][0..32].*);
                const l = p[0] + p[1] + p[2] + p[3];
                const r = p[4] + p[5] + p[6] + p[7];
                const a = multiplyAdd(f32, g.s0, @floatFromInt(l), -g.m * @as(f32, @floatFromInt(x.sum[2 * b])));
                const c = multiplyAdd(f32, g.s1, @floatFromInt(r), -g.m * @as(f32, @floatFromInt(x.sum[2 * b + 1])));
                native += x.d[2 * b] * a + x.d[2 * b + 1] * c;
            }
            return native;
        },
        .q8_0 => for (0..w.k / 32) |b| {
            const d = codecs.f16ToF32(std.mem.readInt(u16, sc[2 * b ..][0..2], .little));
            const lo = d * x.d[2 * b];
            const hi = d * x.d[2 * b + 1];
            accumulate(vectorized, &acc, laneDot(vectorized, @bitCast(qs[32 * b ..][0..32].*), x.q[32 * b ..][0..32].*), .{ lo, lo, lo, lo, hi, hi, hi, hi });
        },
        .nvfp4 => for (0..w.k / 64) |b| {
            const q = qs[32 * b ..][0..32].*;
            const lo: @Vector(8, i32) = laneDot(vectorized, fp4(vectorized, q, false), x.q[64 * b ..][0..32].*);
            const hi: @Vector(8, i32) = laneDot(vectorized, fp4(vectorized, q, true), x.q[64 * b + 32 ..][0..32].*);
            var d: [8]f32 = undefined;
            inline for (0..4) |s| {
                d[2 * s] = ue4m3(sc[4 * b + s]) * x.d[4 * b + s];
                d[2 * s + 1] = d[2 * s];
            }
            accumulate(vectorized, &acc, lo + hi, d);
        },
        .split, .q3_3090 => unreachable,
    }
    return @reduce(.Add, @as(V8f32, acc));
}

pub const CpuMoe = struct {
    allocator: Allocator,
    layers: []const ?CpuLayer,
    pool: *Pool,
    options: Options,
    mutex: std.Io.Mutex = .init,
    hq: []i8,
    hd: []f32,
    hsum: []i32,
    failed: Atomic(bool) = .init(false),
    calls: Atomic(u64) = .init(0),
    nanos: Atomic(u64) = .init(0),

    pub const Options = struct {
        features: usize,
        beta: f32,
        linear_beta: f32,
        top_k: usize = MoeIo.slots,
        threads: ?usize = null,
        vectorized: bool = true,
        pin_workers: bool = false,
        bench_phases: bool = false,
    };

    pub const RunError = error{ LayerNotOffloaded, InvalidExpertSelection, NonFiniteMoe };

    pub fn init(allocator: Allocator, layers: []const ?CpuLayer, options: Options) !*CpuMoe {
        const f = options.features;
        if (options.top_k == 0 or options.top_k > MoeIo.slots or f == 0 or f % 16 != 0 or
            !std.math.isFinite(options.beta) or options.beta <= 0 or
            !std.math.isFinite(options.linear_beta) or options.linear_beta <= 0)
            return error.InvalidMoeOptions;

        const gate_rows = try std.math.mul(usize, 2, f);
        for (layers) |maybe_layer| {
            const layer = maybe_layer orelse continue;
            if (layer.gate_up.k != MoeIo.width or layer.gate_up.rows != gate_rows or
                layer.down.k != f or layer.down.rows != MoeIo.width or
                layer.gate_up.experts != layer.down.experts)
                return error.InvalidExpertShape;
            if (layer.gu_scale) |sc| if (sc.len != layer.gate_up.experts) return error.InvalidExpertScales;
            if (layer.down_scale) |sc| if (sc.len != layer.down.experts) return error.InvalidExpertScales;
        }

        const n = try std.math.mul(usize, options.top_k, f);
        const self = try allocator.create(CpuMoe);
        errdefer allocator.destroy(self);
        const hq = try allocator.alloc(i8, n);
        errdefer allocator.free(hq);
        const hd = try allocator.alloc(f32, n / 16);
        errdefer allocator.free(hd);
        const hsum = try allocator.alloc(i32, n / 16);
        errdefer allocator.free(hsum);
        self.* = .{
            .allocator = allocator,
            .layers = layers,
            .pool = try Pool.init(allocator, options.threads orelse defaultThreads(), options.pin_workers),
            .options = options,
            .hq = hq,
            .hd = hd,
            .hsum = hsum,
        };
        return self;
    }

    pub fn deinit(self: *CpuMoe) void {
        self.pool.deinit();
        self.allocator.free(self.hsum);
        self.allocator.free(self.hd);
        self.allocator.free(self.hq);
        self.allocator.destroy(self);
    }

    pub fn threads(self: *const CpuMoe) usize {
        return self.pool.threads();
    }

    pub fn simd(self: *const CpuMoe) []const u8 {
        return if (self.options.vectorized) "vector" else "scalar";
    }

    pub fn run(self: *CpuMoe, layer_index: usize, exchange: *MoeIo) RunError!void {
        return self.runLayer(layer_index, exchange, false);
    }

    fn runLayer(self: *CpuMoe, layer_index: usize, exchange: *MoeIo, trace: bool) RunError!void {
        if (layer_index >= self.layers.len) return error.LayerNotOffloaded;
        const layer = &(self.layers[layer_index] orelse return error.LayerNotOffloaded);
        const top_k = self.options.top_k;
        var selected: [MoeIo.slots]usize = undefined;
        for (exchange.sel[0..top_k], exchange.wts[0..top_k], selected[0..top_k]) |raw, w, *expert| {
            if (raw < 0 or @as(usize, @intCast(raw)) >= layer.gate_up.experts) return error.InvalidExpertSelection;
            if (!std.math.isFinite(w)) return error.NonFiniteMoe;
            expert.* = @intCast(raw);
        }

        var packed_x: [MoeIo.width]i8 = undefined;
        var xd: [MoeIo.width / 16]f32 = undefined;
        var xsum: [MoeIo.width / 16]i32 = undefined;
        for (&xd, 0..) |*d, g| {
            d.* = exchange.xd[g / 2];
            if (!std.math.isFinite(d.*)) return error.NonFiniteMoe;
            const q = exchange.xq[16 * g ..][0..16];
            switch (layer.gate_up.fmt) {
                .nvfp4 => pack16(&packed_x, g, q),
                .native => xsum[g] = sum16(q),
                else => {},
            }
        }

        self.mutex.lockUncancelable(pool_io);
        defer self.mutex.unlock(pool_io);
        var gate: GateJob = .{
            .moe = self,
            .layer = layer,
            .selected = selected[0..top_k],
            .x = .{ .q = if (layer.gate_up.fmt == .nvfp4) &packed_x else &exchange.xq, .d = &xd, .sum = &xsum },
        };
        const start: std.Io.Timestamp = if (trace) .now(pool_io, .awake) else .zero;
        self.pool.run(&gate, GateJob.run);
        if (gate.invalid.load(.monotonic)) return error.NonFiniteMoe;
        const gate_us = if (trace) elapsed(start) / std.time.ns_per_us else 0;

        self.pool.run(&DownJob{
            .moe = self,
            .layer = layer,
            .selected = selected[0..top_k],
            .weights = exchange.wts[0..top_k],
            .y = &exchange.y,
        }, DownJob.run);
        for (exchange.y) |y| if (!std.math.isFinite(y)) return error.NonFiniteMoe;
        if (trace) std.debug.print("CPU MoE layer {d}: gate/up {d:.0} us, total {d:.0} us\n", .{ layer_index, gate_us, elapsed(start) / std.time.ns_per_us });
    }

    pub fn bench(self: *CpuMoe, layer_index: usize, iters: usize) !struct { us: f64, gbs: f64, raw_gbs: f64 } {
        if (iters == 0) return error.InvalidIterationCount;
        if (layer_index >= self.layers.len) return error.LayerNotOffloaded;
        const layer = self.layers[layer_index] orelse return error.LayerNotOffloaded;
        var exchange: MoeIo = std.mem.zeroes(MoeIo);
        for (&exchange.xq, 0..) |*v, i| v.* = @bitCast(@as(u8, @intCast(i * 37 % 255)));
        @memset(&exchange.xd, 0.01);
        @memset(&exchange.wts, 0.1);

        var seed: u64 = 12345;
        const t0 = std.Io.Timestamp.now(pool_io, .awake);
        for (0..iters) |_| {
            const experts = @min(layer.gate_up.experts, std.math.maxInt(i32) + 1);
            for (exchange.sel[0..self.options.top_k]) |*id| {
                seed = seed *% 6364136223846793005 +% 1442695040888963407;
                id.* = @intCast((seed >> 33) % experts);
            }
            try self.run(layer_index, &exchange);
        }
        const us = elapsed(t0) / (@as(f64, @floatFromInt(iters)) * std.time.ns_per_us);
        if (self.options.bench_phases) {
            for (0..5) |_| try self.runLayer(layer_index, &exchange, true);
        }
        const per_e = @as(f64, @floatFromInt(layer.gate_up.qs.len + layer.gate_up.sc.len + layer.down.qs.len + layer.down.sc.len)) /
            @as(f64, @floatFromInt(layer.gate_up.experts));
        const gbs = @as(f64, @floatFromInt(self.options.top_k)) * per_e / (us * 1000);

        const window = self.options.top_k * (layer.gate_up.qs.len / layer.gate_up.experts);
        const bytes = @min(window, layer.gate_up.qs.len);
        const t1 = std.Io.Timestamp.now(pool_io, .awake);
        for (0..iters) |i| {
            const start = i % (layer.gate_up.qs.len / bytes) * bytes;
            const ctx = .{ .data = layer.gate_up.qs[start..][0..bytes], .n = self.threads() };
            self.pool.run(ctx, struct {
                fn read(c: @TypeOf(ctx), worker: usize) void {
                    const lines = std.math.divCeil(usize, c.data.len, 64) catch unreachable;
                    var sum: u64 = 0;
                    for (worker * lines / c.n..(worker + 1) * lines / c.n) |line| {
                        const byte: *const volatile u8 = &c.data[line * 64];
                        sum +%= byte.*;
                    }
                    std.mem.doNotOptimizeAway(sum);
                }
            }.read);
        }
        return .{ .us = us, .gbs = gbs, .raw_gbs = @as(f64, @floatFromInt(bytes)) * @as(f64, @floatFromInt(iters)) / elapsed(t1) };
    }
};

fn elapsed(start: std.Io.Timestamp) f64 {
    return @floatFromInt(@max(0, start.durationTo(.now(pool_io, .awake)).nanoseconds));
}

fn scaled(scale: ?[]const f32, expert: usize) f32 {
    return if (scale) |table| table[expert] else 1;
}

const GateJob = struct {
    moe: *CpuMoe,
    layer: *const CpuLayer,
    selected: []const usize,
    x: Acts,
    invalid: Atomic(bool) = .init(false),

    fn run(self: *GateJob, worker: usize) void {
        if (self.moe.options.vectorized) self.compute(worker, true) else self.compute(worker, false);
    }

    fn compute(self: *GateJob, worker: usize, comptime vectorized: bool) void {
        const moe = self.moe;
        const f = moe.options.features;
        const beta = moe.options.beta;
        const lb = moe.options.linear_beta;
        const groups = f / 16;
        const n = self.selected.len * groups;
        const nt = moe.threads();
        const w = self.layer.gate_up;
        for (worker * n / nt..(worker + 1) * n / nt) |u| {
            const t = u / groups;
            const group = u % groups;
            const expert = self.selected[t];
            const scale = scaled(self.layer.gu_scale, expert);
            const row = expert * w.rows + group * 16;
            var h: [16]f32 = undefined;
            var max: f32 = 0;
            for (&h, 0..) |*v, i| {
                const g = dot(vectorized, w, row + i, self.x) * scale;
                const up = dot(vectorized, w, row + f + i, self.x) * scale;
                v.* = beta * std.math.tanh(g / beta) / (1 + @exp(-g)) * (lb * std.math.tanh(up / lb));
                if (!std.math.isFinite(v.*)) {
                    self.invalid.store(true, .monotonic);
                    return;
                }
                max = @max(max, @abs(v.*));
            }

            var q: [16]i8 = @splat(0);
            if (max > 0) {
                const inverse = 127 / max;
                for (&q, h) |*out, v| {
                    const z = std.math.clamp(if (std.math.isFinite(inverse)) v * inverse else (v / max) * 127, -127, 127);
                    const lo = @floor(z);
                    const i: i8 = @intFromFloat(lo);
                    const diff = z - lo;
                    out.* = i + @as(i8, @intFromBool(diff > 0.5 or (diff == 0.5 and i & 1 != 0)));
                }
            }
            moe.hd[u] = max / 127;
            switch (self.layer.down.fmt) {
                .nvfp4 => pack16(moe.hq[t * f ..][0..f], group, &q),
                .native => {
                    moe.hq[u * 16 ..][0..16].* = q;
                    moe.hsum[u] = sum16(&q);
                },
                else => moe.hq[u * 16 ..][0..16].* = q,
            }
        }
    }
};

const DownJob = struct {
    moe: *const CpuMoe,
    layer: *const CpuLayer,
    selected: []const usize,
    weights: []const f32,
    y: *[MoeIo.width]f32,

    fn run(self: *const DownJob, worker: usize) void {
        if (self.moe.options.vectorized) self.compute(worker, true) else self.compute(worker, false);
    }

    fn compute(self: *const DownJob, worker: usize, comptime vectorized: bool) void {
        const f = self.moe.options.features;
        const nt = self.moe.threads();
        const w = self.layer.down;
        const first = worker * w.rows / nt;
        const y = self.y[first .. (worker + 1) * w.rows / nt];
        @memset(y, 0);
        for (self.selected, self.weights, 0..) |expert, weight, t| {
            const scale = weight * scaled(self.layer.down_scale, expert);
            const h: Acts = .{
                .q = self.moe.hq[t * f ..][0..f],
                .d = self.moe.hd[t * (f / 16) ..][0 .. f / 16],
                .sum = self.moe.hsum[t * (f / 16) ..][0 .. f / 16],
            };
            for (y, expert * w.rows + first..) |*out, row| out.* += scale * dot(vectorized, w, row, h);
        }
    }
};

pub const HostCb = struct {
    moe: *CpuMoe,
    io: *MoeIo,
    layer: usize,
};

pub export fn hostCb(user_data: ?*anyopaque) callconv(.c) void {
    const userdata = user_data orelse return;
    if (@intFromPtr(userdata) % @alignOf(HostCb) != 0) return;
    const cb: *const HostCb = @ptrCast(@alignCast(userdata));
    const start = std.Io.Timestamp.now(pool_io, .awake);
    cb.moe.run(cb.layer, cb.io) catch {
        @memset(&cb.io.y, 0);
        cb.moe.failed.store(true, .release);
    };
    _ = cb.moe.nanos.fetchAdd(std.math.lossyCast(u64, elapsed(start)), .monotonic);
    _ = cb.moe.calls.fetchAdd(1, .monotonic);
}

test "worker pool serves bursts and idle dispatches on the same threads" {
    const t = std.testing;
    const pool = try Pool.init(t.allocator, 5, false);
    defer pool.deinit();
    var previous: [5]std.Thread.Id = undefined;
    for (0..1000) |i| {
        var result: [5]std.Thread.Id = @splat(0);
        if (i % 100 == 0) try t.io.sleep(.fromMilliseconds(2), .awake);
        pool.run(&result, struct {
            fn put(out: *[5]std.Thread.Id, worker: usize) void {
                out[worker] = std.Thread.getCurrentId();
            }
        }.put);
        try t.expectEqual(std.Thread.getCurrentId(), result[0]);
        if (i == 0) {
            previous = result;
            for (result, 0..) |id, j| try t.expect(std.mem.findScalar(std.Thread.Id, result[0..j], id) == null);
        } else try t.expectEqual(previous, result);
    }
}

test "GPU exchange computes MoE through the callback across scalar and vector formats" {
    const t = std.testing;
    const a = t.allocator;
    const CudaHostFn = @typeInfo(@TypeOf(@import("cuda").Gpu.launchHostFunc)).@"fn".param_types[1].?;
    const callback: CudaHostFn = &hostCb;
    const features = 256;
    const d = MoeIo.width;
    var prng = std.Random.DefaultPrng.init(0x696e6b);
    const random = prng.random();
    var max_relative: f32 = 0;
    var tested: usize = 0;
    for (0..codecs.TypeId.Q2_0 + 1) |i| {
        const id: u32 = @intCast(i);
        const block = codecs.blockLayout(id) orelse continue;
        const fmt: ExpertFmt = switch (id) {
            codecs.TypeId.Q8_0 => .q8_0,
            codecs.TypeId.NVFP4 => .nvfp4,
            else => if (block.decodable) .{ .native = id } else continue,
        };
        const rows = .{ features * 2, d };
        const cols = .{ d, features };
        var exps: [2]CpuExp = undefined;
        var allocations: [4][]u8 = @splat(&.{});
        defer for (allocations) |buf| a.free(buf);
        inline for (rows, cols, 0..) |row_count, width, ix| {
            const values = 2 * row_count * width;
            const qs = try a.alloc(u8, switch (fmt) {
                .q8_0 => values,
                .nvfp4 => values / 2,
                else => values / block.cols * block.bytes,
            });
            allocations[ix * 2] = qs;
            const sc = try a.alloc(u8, if (fmt.tuned()) values / 16 else 0);
            allocations[ix * 2 + 1] = sc;
            random.bytes(qs);
            if (fmt == .q8_0) {
                for (0..sc.len / 2) |b| std.mem.writeInt(u16, sc[2 * b ..][0..2], 0x1800 +% @as(u16, @intCast(b % 32)), .little);
            } else if (fmt == .nvfp4) {
                for (sc, 0..) |*s, b| s.* = ([_]u8{ 0, 1, 24, 39, 51, 58, 68, 0x7f })[b % 8];
            } else {
                for (qs) |*v| v.* &= 63;
                if (id == codecs.TypeId.MXFP4) {
                    for (0..qs.len / block.bytes) |b| qs[b * block.bytes] = @intCast(119 + b % 4);
                }
            }
            exps[ix] = try CpuExp.init(qs, sc, fmt, row_count, width);
        }

        const layers = [_]?CpuLayer{
            null,
            .{ .gate_up = exps[0], .down = exps[1], .gu_scale = &.{ 0.75, 1.125 }, .down_scale = &.{ 1.5, 0.5 } },
        };
        const scalar = try CpuMoe.init(a, &layers, .{ .features = features, .beta = 1.5, .linear_beta = 3, .threads = 1, .top_k = 2, .vectorized = false });
        defer scalar.deinit();
        const vector = try CpuMoe.init(a, &layers, .{ .features = features, .beta = 1.5, .linear_beta = 3, .threads = 4, .top_k = 2, .bench_phases = fmt == .q8_0 });
        defer vector.deinit();
        var reference: MoeIo = std.mem.zeroes(MoeIo);
        random.bytes(@ptrCast(&reference.xq));
        for (&reference.xd, 0..) |*v, j| v.* = 0.002 * @as(f32, @floatFromInt(1 + j % 5));
        reference.sel = .{ 1, 0, -1, -1, -1, -1, -1, -1 };
        reference.wts = .{ 0.75, 0.25, 0, 0, 0, 0, 0, 0 };
        var actual = reference;
        var cb: HostCb = .{ .moe = vector, .layer = 1, .io = &actual };
        try scalar.run(1, &reference);
        callback(&cb);
        try t.expect(!vector.failed.load(.acquire));
        try t.expectEqual(@as(u64, 1), vector.calls.load(.monotonic));
        try t.expect(std.mem.findNone(f32, &reference.y, &.{0}) != null);
        for (reference.y, actual.y) |expected, got| {
            const relative = @abs(expected - got) / @max(@abs(expected), std.math.floatMin(f32));
            max_relative = @max(max_relative, relative);
            try t.expect(relative < 0.00001);
        }
        actual.sel[0] = -1;
        callback(&cb);
        try t.expect(vector.failed.load(.acquire));
        try t.expectEqualSlices(f32, &@as([d]f32, @splat(0)), &actual.y);
        if (fmt == .q8_0) {
            const bench = try vector.bench(1, 2);
            try t.expect(bench.us > 0 and bench.gbs > 0 and bench.raw_gbs > 0);
        }
        tested += 1;
    }
    try t.expectEqual(@as(usize, 19), tested);
    std.debug.print(" {d} formats, max relative error {e}, ABI {d} bytes / y+{d} ", .{ tested, max_relative, @sizeOf(MoeIo), @offsetOf(MoeIo, "y") });
}
