const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const codecs = @import("codecs.zig");
const engine = @import("engine.zig");
const prefill = @import("prefill.zig");
const repack = @import("repack.zig");
const Q8M = @import("weights.zig").Q8M;
const Allocator = std.mem.Allocator;

pub const Target = enum {
    q,
    k,
    v,
    o,

    pub fn tensorName(self: Target) []const u8 {
        return switch (self) {
            .q => "attn_q.weight",
            .k => "attn_k.weight",
            .v => "attn_v.weight",
            .o => "attn_output.weight",
        };
    }
};

const targets = std.enums.values(Target);
const F32 = @sizeOf(f32);
const q8 = codecs.blockLayout(codecs.TypeId.Q8_0).?;

pub const LoraSeg = cuda.abi.LoraSeg;
pub const LoraArgs = cuda.abi.LoraArgs;

pub const Segment = struct {
    target: Target,
    x: engine.Q8Ptr,
    y: u64,
    ldy: usize,
};

pub const LoraMat = struct {
    a: u64 = 0,
    aq: Q8M = .{},
    b: u64 = 0,
    n: usize = 0,

    fn segment(self: LoraMat, s: Segment) LoraSeg {
        return .{ .a = self.a, .b = self.b, .xq = s.x[0], .xd = s.x[1], .y = s.y, .n = @intCast(self.n), .ldy = @intCast(s.ldy) };
    }
};

pub const LoraLayer = struct {
    m: [targets.len]LoraMat = @splat(.{}),
};

pub const MatData = struct {
    a: []f16,
    aq: repack.Soa,
    b: []f16,
    n: usize,

    pub fn deinit(self: MatData, allocator: Allocator) void {
        allocator.free(self.a);
        self.aq.deinit(allocator);
        allocator.free(self.b);
    }
};

pub const OpenConfig = struct {
    base: *const core.Gguf,
    n_phys: usize,
};

pub const Lora = struct {
    gguf: core.Gguf,
    allocator: Allocator,
    io: std.Io,
    n_phys: usize,
    name: []const u8,
    rank: usize,
    scale: f32,
    n_mats: usize,
    matrix_bytes: usize,

    pub fn open(allocator: Allocator, io: std.Io, path: []const u8, cfg: OpenConfig) !Lora {
        var gguf = try core.Gguf.open(allocator, io, path);
        errdefer gguf.deinit(io);
        const rank, const n_mats, const matrix_bytes, const scale = try validateAdapter(&gguf, cfg);
        const name = try gguf.arena.allocator().dupe(u8, std.fs.path.stem(path));
        return .{
            .gguf = gguf,
            .allocator = allocator,
            .io = io,
            .n_phys = cfg.n_phys,
            .name = name,
            .rank = rank,
            .scale = scale,
            .n_mats = n_mats,
            .matrix_bytes = matrix_bytes,
        };
    }

    pub fn deinit(self: *Lora) void {
        self.gguf.deinit(self.io);
        self.* = undefined;
    }

    pub fn bytes(self: *const Lora) usize {
        return self.matrix_bytes;
    }

    pub fn scratchBytes(self: *const Lora) usize {
        return prefill.PREFILL_CHUNK * targets.len * self.rank * F32;
    }

    pub fn mats(self: *const Lora, layer: usize, target: Target) !?MatData {
        const allocator = self.allocator;
        var a_key: [64]u8 = undefined;
        var b_key: [64]u8 = undefined;
        const a_info = self.gguf.tensor(matName(&a_key, layer, target, 'a')) orelse return null;
        const b_info = self.gguf.tensor(matName(&b_key, layer, target, 'b')).?;
        const k: usize = @intCast(a_info.dims[0]);
        const n: usize = @intCast(b_info.dims[1]);
        const a = try decode(allocator, &self.gguf, a_info);
        defer allocator.free(a);
        const b = try decode(allocator, &self.gguf, b_info);
        defer allocator.free(b);
        const ah = try allocator.alloc(f16, a.len);
        errdefer allocator.free(ah);
        for (ah, a) |*out, v| out.* = @floatCast(v);
        const bt = try allocator.alloc(f16, b.len);
        errdefer allocator.free(bt);
        transpose(bt, b, self.rank, n);
        return .{ .a = ah, .aq = try quantizeSoa(allocator, a, self.rank, k), .b = bt, .n = n };
    }

    pub fn uploadToGpu(self: *const Lora, gpu: *cuda.Gpu, allocator: Allocator) !Uploaded {
        try gpu.bind();
        var out: Uploaded = .{
            .allocator = allocator,
            .layers = try allocator.alloc(LoraLayer, self.n_phys),
            .rank = self.rank,
            .scale = self.scale,
            .kernels = undefined,
        };
        errdefer out.deinit();
        out.kernels = .{
            .a = try DynamicKernel.resolve(gpu, "ink_lora_a"),
            .b1 = try DynamicKernel.resolve(gpu, "ink_lora_b1"),
            .b32 = try DynamicKernel.resolve(gpu, "ink_lora_b32"),
            .b64 = try DynamicKernel.resolve(gpu, "ink_lora_b64"),
        };
        @memset(out.layers, .{});
        try out.bufs.ensureTotalCapacity(allocator, 4 * self.n_mats + 1);
        for (out.layers, 0..) |*layer, idx| {
            for (targets, &layer.m) |target, *mat| {
                const data = (try self.mats(idx, target)) orelse continue;
                defer data.deinit(self.allocator);
                mat.* = .{
                    .a = out.keep(try gpu.upload(std.mem.sliceAsBytes(data.a))),
                    .aq = .{
                        .qs = out.keep(try gpu.upload(data.aq.qs)),
                        .d = out.keep(try gpu.upload(data.aq.sc)),
                    },
                    .b = out.keep(try gpu.upload(std.mem.sliceAsBytes(data.b))),
                    .n = data.n,
                };
            }
        }
        out.scratch = out.keep(try gpu.allocUninit(self.scratchBytes()));
        return out;
    }
};

pub const Uploaded = struct {
    allocator: Allocator,
    bufs: std.ArrayList(cuda.DevBuf) = .empty,
    layers: []LoraLayer,
    rank: usize,
    scale: f32,
    scratch: u64 = 0,
    kernels: struct { a: DynamicKernel, b1: DynamicKernel, b32: DynamicKernel, b64: DynamicKernel },

    pub fn deinit(self: *Uploaded) void {
        for (self.bufs.items) |*buf| buf.deinit();
        self.bufs.deinit(self.allocator);
        self.allocator.free(self.layers);
    }

    fn keep(self: *Uploaded, buf: cuda.DevBuf) u64 {
        self.bufs.appendAssumeCapacity(buf);
        return buf.ptr();
    }

    pub fn enqueueLora(self: *const Uploaded, e: *const engine.Engine, phys: usize, segs: []const Segment, k: usize, t: usize) !void {
        if (t == 0) return;
        if (t > prefill.PREFILL_CHUNK or segs.len > targets.len) return error.InvalidLoraLaunch;
        var args: LoraArgs = .{ .u = self.scratch, .k = @intCast(k), .r = @intCast(self.rank), .scale = self.scale };
        const use_gemm = t > 8 and k % 128 == 0;
        var gemm: [targets.len]engine.Projection = undefined;
        var count: usize = 0;
        var max_n: usize = 0;
        for (segs) |s| {
            const mat = self.layers[phys].m[@backingInt(s.target)];
            if (mat.a == 0) continue;
            args.s[count] = mat.segment(s);
            if (use_gemm) gemm[count] = .{
                .w = mat.aq,
                .x = s.x,
                .y = self.scratch + count * self.rank * F32,
                .n = self.rank,
                .ldy = targets.len * self.rank,
            };
            count += 1;
            max_n = @max(max_n, mat.n);
        }
        if (count == 0) return;
        args.nseg = @intCast(count);
        const nseg = engine.u(count);
        const blocks = engine.ceil(max_n, 256);
        if (use_gemm) {
            try prefill.gemm(e, gemm[0..count], k, t);
        } else {
            try self.kernels.a.launch(e.gpu, .{ nseg, engine.u(self.rank), engine.u(t) }, 128, &.{.{ .Lora = args }});
        }
        if (t <= 8) {
            return self.kernels.b1.launch(e.gpu, .{ blocks, nseg, engine.u(t) }, 256, &.{.{ .Lora = args }});
        }
        const kernel = if (self.rank <= 32) self.kernels.b32 else self.kernels.b64;
        try kernel.launch(e.gpu, .{ blocks, nseg, engine.ceil(t, 16) }, 256, &.{ .{ .Lora = args }, engine.i(t) });
    }
};

pub const DynamicKernel = struct {
    handle: cuda.driver.CUfunction,

    pub fn resolve(gpu: *const cuda.Gpu, name: [:0]const u8) !DynamicKernel {
        var handle: cuda.driver.CUfunction = undefined;
        try gpu.cuda.call(.cuModuleGetFunction, .{ &handle, gpu.module, name.ptr });
        return .{ .handle = handle };
    }

    pub fn launch(self: DynamicKernel, gpu: *const cuda.Gpu, grid: [3]u32, block: u32, args: []const cuda.Arg) !void {
        var params: [32]*anyopaque = undefined;
        for (args, params[0..args.len]) |*arg, *param| {
            param.* = switch (arg.*) {
                inline else => |*value| @ptrCast(@constCast(value)),
            };
        }
        try gpu.cuda.call(.cuLaunchKernel, .{ self.handle, grid[0], grid[1], grid[2], block, 1, 1, 0, gpu.stream.handle, params[0..args.len].ptr, null });
    }
};

fn matName(buf: *[64]u8, layer: usize, target: Target, ab: u8) []const u8 {
    return std.fmt.bufPrint(buf, "blk.{d}.{s}.lora_{c}", .{ layer, target.tensorName(), ab }) catch unreachable;
}

fn targetName(name: []const u8, n_phys: usize) ![]const u8 {
    if (!std.mem.startsWith(u8, name, "blk.") or name.len < ".lora_a".len + 4) return error.InvalidLoraTensorName;
    const base = name[0 .. name.len - ".lora_a".len];
    const dot = std.mem.findScalarPos(u8, base, 4, '.') orelse return error.InvalidLoraTensorName;
    const layer = std.fmt.parseInt(usize, base[4..dot], 10) catch return error.InvalidLoraTensorName;
    if (layer >= n_phys) return error.InvalidLoraLayer;
    for (targets) |target| {
        var key: [64]u8 = undefined;
        if (std.mem.eql(u8, name, matName(&key, layer, target, name[name.len - 1]))) return base;
    }
    return error.InvalidLoraTensorName;
}

fn validateAdapter(g: *const core.Gguf, cfg: OpenConfig) !struct { usize, usize, usize, f32 } {
    if (!std.mem.eql(u8, g.getStr("general.type") catch "", "adapter") or
        !std.mem.eql(u8, g.getStr("adapter.type") catch "", "lora")) return error.NotLoraAdapter;
    if (!std.mem.eql(u8, try g.getStr("general.architecture"), try cfg.base.getStr("general.architecture")))
        return error.LoraArchitectureMismatch;

    var rank: usize = 0;
    var n_mats: usize = 0;
    var matrix_bytes: usize = 0;
    for (g.tensors) |*t| {
        if (g.tensor(t.name).? != t) return error.DuplicateLoraTensor;
        const is_a = std.mem.endsWith(u8, t.name, ".lora_a");
        if (!is_a and !std.mem.endsWith(u8, t.name, ".lora_b")) return error.InvalidLoraTensorName;
        const name = try targetName(t.name, cfg.n_phys);
        var pair_key: [64]u8 = undefined;
        const pair = g.tensor(try std.fmt.bufPrint(&pair_key, "{s}.lora_{c}", .{ name, @as(u8, if (is_a) 'b' else 'a') })) orelse
            return error.MissingLoraPair;
        if (!is_a) continue;

        const r = try validatePair(t.dims, pair.dims, (try cfg.base.require(name)).dims, rank);
        try validateEncoding(t);
        try validateEncoding(pair);
        const a_n: usize = @intCast(try t.nElements());
        const b_n: usize = @intCast(try pair.nElements());
        const halves = try std.math.mul(usize, try std.math.add(usize, a_n, b_n), @sizeOf(f16));
        const q8_bytes = try std.math.mul(usize, a_n / q8.cols, q8.bytes);
        matrix_bytes = try std.math.add(usize, matrix_bytes, try std.math.add(usize, halves, q8_bytes));
        rank = r;
        n_mats += 1;
    }
    if (n_mats == 0) return error.EmptyLoraAdapter;
    return .{ rank, n_mats, matrix_bytes, loraScale(@floatCast(g.getF64("adapter.lora.alpha") catch 0), rank) };
}

fn validatePair(a: []const u64, b: []const u64, w: []const u64, rank: usize) !usize {
    if (a.len != 2 or b.len != 2 or w.len != 2) return error.InvalidLoraShape;
    const k = a[0];
    const r = a[1];
    const n = b[1];
    if (k == 0 or k % q8.cols != 0 or k > std.math.maxInt(i32) or n == 0 or n > std.math.maxInt(i32) or
        k != w[0] or n != w[1] or b[0] != r) return error.InvalidLoraShape;
    if (r == 0 or r > 64 or r % 2 != 0) return error.UnsupportedLoraRank;
    if (rank != 0 and rank != r) return error.MixedLoraRanks;
    return @intCast(r);
}

fn loraScale(alpha: f32, rank: usize) f32 {
    return if (alpha > 0) alpha / @as(f32, @floatFromInt(rank)) else 1;
}

fn validateEncoding(t: *const core.TensorInfo) !void {
    switch (t.ty) {
        .f32, .f16, .bf16, .q8_0 => {},
        else => {
            if (!codecs.supported(t.ty.id())) return error.UnsupportedLoraType;
            if (t.dims[0] % codecs.blockLayout(t.ty.id()).?.cols != 0) return error.InvalidLoraShape;
        },
    }
}

fn decode(allocator: Allocator, gguf: *const core.Gguf, t: *const core.TensorInfo) ![]f32 {
    const raw = gguf.data(t);
    const out = try allocator.alloc(f32, @intCast(try t.nElements()));
    errdefer allocator.free(out);
    switch (t.ty) {
        .f32 => for (out, 0..) |*dst, j| {
            dst.* = @bitCast(std.mem.readInt(u32, raw[j * 4 ..][0..4], .little));
        },
        .f16, .bf16 => for (out, 0..) |*dst, j| {
            const bits = std.mem.readInt(u16, raw[j * 2 ..][0..2], .little);
            dst.* = if (t.ty == .f16) codecs.f16ToF32(bits) else codecs.bf16ToF32(bits);
        },
        .q8_0 => for (0..raw.len / q8.bytes) |j| {
            const block = raw[j * q8.bytes ..][0..q8.bytes];
            const d = codecs.f16ToF32(std.mem.readInt(u16, block[0..2], .little));
            for (out[j * q8.cols ..][0..q8.cols], block[2..]) |*dst, q| dst.* = d * @as(f32, @floatFromInt(@as(i8, @bitCast(q))));
        },
        else => {
            const cols: usize = @intCast(t.dims[0]);
            const row_bytes = try codecs.rowBytes(t.ty.id(), cols);
            for (0..out.len / cols) |j| try codecs.dequantRow(t.ty.id(), raw[j * row_bytes ..][0..row_bytes], out[j * cols ..][0..cols]);
        },
    }
    return out;
}

fn transpose(out: []f16, in: []const f32, rank: usize, n: usize) void {
    for (out, 0..) |*v, j| v.* = @floatCast(in[(j % n) * rank + j / n]);
}

fn quantizeSoa(allocator: Allocator, data: []const f32, rank: usize, k: usize) !repack.Soa {
    const blocks = try allocator.alloc(u8, data.len / q8.cols * q8.bytes);
    defer allocator.free(blocks);
    for (0..data.len / q8.cols) |j| {
        const block = data[j * q8.cols ..][0..q8.cols];
        var amax: f32 = 0;
        for (block) |v| amax = @max(amax, @abs(v));
        const d = amax / 127;
        const inv = if (d == 0) 0 else 1 / d;
        const dst = blocks[j * q8.bytes ..][0..q8.bytes];
        std.mem.writeInt(u16, dst[0..2], @bitCast(@as(f16, @floatCast(d))), .little);
        for (dst[2..], block) |*q, v| {
            const x = @round(v * inv);
            q.* = @bitCast(@as(i8, if (std.math.isNan(x)) 0 else @intFromFloat(std.math.clamp(x, -128, 127))));
        }
    }
    return repack.q8Soa(null, allocator, blocks, rank, k);
}

test "LoRA tensor names, dimensions, rank and alpha" {
    try std.testing.expectEqualStrings("blk.3.attn_output.weight", try targetName("blk.3.attn_output.weight.lora_b", 4));
    try std.testing.expectError(error.InvalidLoraTensorName, targetName("blk.03.attn_q.weight.lora_a", 4));
    try std.testing.expectError(error.InvalidLoraLayer, targetName("blk.4.attn_q.weight.lora_a", 4));
    try std.testing.expectEqual(@as(usize, 64), try validatePair(&.{ 32, 64 }, &.{ 64, 3 }, &.{ 32, 3 }, 0));
    try std.testing.expectError(error.InvalidLoraShape, validatePair(&.{ 32, 2 }, &.{ 2, 3 }, &.{ 32, 4 }, 0));
    try std.testing.expectError(error.InvalidLoraShape, validatePair(&.{32}, &.{ 2, 3 }, &.{ 32, 3 }, 0));
    try std.testing.expectError(error.MixedLoraRanks, validatePair(&.{ 32, 2 }, &.{ 2, 3 }, &.{ 32, 3 }, 4));
    for ([_]u64{ 0, 3, 66 }) |r| try std.testing.expectError(error.UnsupportedLoraRank, validatePair(&.{ 32, r }, &.{ r, 3 }, &.{ 32, 3 }, 0));
    try std.testing.expectEqual(@as(f32, 0.375), loraScale(3, 8));
    try std.testing.expectEqual(@as(f32, 1), loraScale(0, 8));
    try std.testing.expectEqual(@as(f32, 1), loraScale(-1, 8));
}

test "LoRA B is transposed and Q8 A uses F16 scales with signed row-major quants" {
    var b: [6]f16 = undefined;
    transpose(&b, &.{ 1, 2, 3, 4, 5, 6 }, 2, 3);
    try std.testing.expectEqualSlices(f16, &.{ 1, 3, 5, 2, 4, 6 }, &b);
    var a: [64]f32 = @splat(0);
    a[0..4].* = .{ 127, -127, 0.5, -0.5 };
    const soa = try quantizeSoa(std.testing.allocator, &a, 2, 32);
    defer soa.deinit(std.testing.allocator);
    try std.testing.expectEqualSlices(u8, &.{ 127, 129, 1, 255 }, soa.qs[0..4]);
    try std.testing.expectEqualSlices(u8, &(@as([60]u8, @splat(0))), soa.qs[4..]);
    try std.testing.expectEqualSlices(u8, &.{ 0, 0x3c, 0, 0 }, soa.sc);
}

test "LoRA GGUF validation counts VRAM and rejects missing pairs and mismatched architecture" {
    const allocator = std.testing.allocator;
    var g: core.Gguf = undefined;
    g.kv = .empty;
    defer g.kv.deinit(allocator);
    g.index = .empty;
    defer g.index.deinit(allocator);
    var base: core.Gguf = undefined;
    base.kv = .empty;
    defer base.kv.deinit(allocator);
    base.index = .empty;
    defer base.index.deinit(allocator);
    const w = core.TensorInfo{ .name = "blk.0.attn_q.weight", .dims = &.{ 32, 3 }, .ty = .q8_0, .offset = 0, .n_bytes = 102 };
    base.tensors = &.{w};
    try base.index.put(allocator, w.name, 0);
    try base.kv.put(allocator, "general.architecture", .{ .str = "inkling2" });
    try g.kv.put(allocator, "general.architecture", .{ .str = "inkling2" });
    try g.kv.put(allocator, "general.type", .{ .str = "adapter" });
    try g.kv.put(allocator, "adapter.type", .{ .str = "lora" });
    try g.kv.put(allocator, "adapter.lora.alpha", .{ .f32 = 4 });
    const a = core.TensorInfo{ .name = "blk.0.attn_q.weight.lora_a", .dims = &.{ 32, 2 }, .ty = .f16, .offset = 0, .n_bytes = 128 };
    const b = core.TensorInfo{ .name = "blk.0.attn_q.weight.lora_b", .dims = &.{ 2, 3 }, .ty = .f16, .offset = 128, .n_bytes = 12 };
    g.tensors = &.{a};
    try g.index.put(allocator, a.name, 0);
    const cfg: OpenConfig = .{ .base = &base, .n_phys = 1 };
    try std.testing.expectError(error.MissingLoraPair, validateAdapter(&g, cfg));
    g.tensors = &.{ a, b };
    try g.index.put(allocator, b.name, 1);
    const rank, const n_mats, const bytes, const scale = try validateAdapter(&g, cfg);
    try std.testing.expectEqual(@as(usize, 2), rank);
    try std.testing.expectEqual(@as(usize, 1), n_mats);
    try std.testing.expectEqual(@as(usize, 208), bytes);
    try std.testing.expectEqual(@as(f32, 2), scale);
    base.kv.getPtr("general.architecture").?.* = .{ .str = "inkling2_loop" };
    try std.testing.expectError(error.LoraArchitectureMismatch, validateAdapter(&g, cfg));
}

test {
    std.testing.refAllDecls(Lora);
    std.testing.refAllDecls(Uploaded);
}
