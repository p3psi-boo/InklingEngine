const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const engine = @import("engine.zig");
const ram_cache = @import("ram_cache.zig");
const prefill = @import("prefill.zig");
const repack = @import("repack.zig");
const DynamicKernel = @import("lora.zig").DynamicKernel;
const Q8M = @import("weights.zig").Q8M;
const Q8 = engine.Q8;
const p = engine.p;
const i = engine.i;
const f = engine.f;
const u = engine.u;
const ceil = engine.ceil;

const D = 2304;
const HD = 128;
const NQ = 24;
const NKV = 8;
const QD = NQ * HD;
const KV = NKV * HD;
const FF = 9216;
const RANK = 256;
const JOINT = 2 * RANK + 2 * D;
const F32 = @sizeOf(f32);
const BLOCK = MAX_DRAFT + 1;
pub const MAX_DRAFT = 7;
pub const FEAT_ROWS = prefill.PREFILL_CHUNK;

const Layer = struct {
    swa: bool,
    cap: usize,
    attn_norm: u64,
    wq: Q8M,
    wkv: Q8M,
    wo: Q8M,
    q_norm: u64,
    k_norm: u64,
    ffn_norm: u64,
    wgu: Q8M,
    wdown: Q8M,
    ctx_mix: [4]f32,
    ctx_norm: u64,
    wkv_ctx: Q8M,
    k_ctx_norm: u64,
    kc: cuda.DevBuf,
    vc: cuda.DevBuf,
};

const Metadata = struct {
    taps: [4]usize,
    pattern: []const core.gguf.Value,
    n_swa: usize,
    eps: f32,
    rope_base: f32,
    softcap: f32,

    fn read(g: *const core.Gguf, target_visits: usize) !Metadata {
        if (!std.mem.eql(u8, try g.getStr("general.architecture"), "dflash")) return error.NotDSpark;
        if (try g.getU64("dflash.embedding_length") != D or try g.getU64("dflash.feed_forward_length") != FF or
            try g.getU64("dflash.block_size") != BLOCK) return error.UnsupportedDSparkDimensions;

        const target_layers = (g.get("dflash.target_layers") orelse return error.MissingMetadata).asArr() orelse return error.InvalidDSparkTaps;
        if (target_layers.len != 4) return error.InvalidDSparkTaps;
        var taps: [4]usize = undefined;
        for (&taps, target_layers, 0..) |*tap, raw, idx| {
            const visit = raw.asU64() orelse return error.InvalidDSparkTaps;
            if (if (idx < 3) visit >= target_visits else visit != target_visits) return error.InvalidDSparkTaps;
            tap.* = @intCast(visit);
        }

        const pattern = (g.get("dflash.attention.sliding_window_pattern") orelse return error.MissingMetadata).asArr() orelse
            return error.InvalidDSparkWindowPattern;
        if (pattern.len != try g.getU64("dflash.block_count")) return error.InvalidDSparkWindowPattern;
        var full: usize = 0;
        for (pattern) |raw| switch (raw.asU64() orelse return error.InvalidDSparkWindowPattern) {
            0 => full += 1,
            1 => {},
            else => return error.InvalidDSparkWindowPattern,
        };
        if (full != 1) return error.InvalidDSparkWindowPattern;

        const n_swa = try g.getU64("dflash.attention.sliding_window");
        if (n_swa < 2 or n_swa > std.math.maxInt(i32)) return error.InvalidDSparkWindow;
        const eps: f32 = @floatCast(try g.getF64("dflash.attention.layer_norm_rms_epsilon"));
        const rope_base: f32 = @floatCast(try g.getF64("dflash.rope.freq_base"));
        const softcap: f32 = @floatCast(try g.getF64("dflash.final_logit_softcapping"));
        if (!std.math.isFinite(eps) or eps <= 0 or !std.math.isFinite(rope_base) or rope_base <= 0 or !std.math.isFinite(softcap))
            return error.InvalidDSparkParameters;
        return .{ .taps = taps, .pattern = pattern, .n_swa = @intCast(n_swa), .eps = eps, .rope_base = rope_base, .softcap = softcap };
    }
};

const Loader = struct {
    g: *const core.Gguf,
    bufs: *engine.Buffers,
    layer: ?usize = null,

    fn put(self: Loader, data: []const u8) !u64 {
        const gpu = self.bufs.gpu;
        try self.bufs.bufs.ensureUnusedCapacity(gpu.allocator, 1);
        const buf = try gpu.upload(data);
        self.bufs.bufs.appendAssumeCapacity(buf);
        return buf.ptr();
    }

    fn tensor(self: Loader, name: []const u8) !*const core.TensorInfo {
        var key: [96]u8 = undefined;
        return self.g.require(if (self.layer) |idx| try std.fmt.bufPrint(&key, "blk.{d}.{s}", .{ idx, name }) else name);
    }

    fn f32Vector(self: Loader, name: []const u8, n: usize) !*const core.TensorInfo {
        const t = try self.tensor(name);
        if (t.ty != .f32 or try t.nElements() != n) return error.InvalidDSparkTensor;
        return t;
    }

    fn vector(self: Loader, name: []const u8, n: usize) !u64 {
        return self.put(self.g.data(try self.f32Vector(name, n)));
    }

    fn mix(self: Loader, name: []const u8) ![4]f32 {
        const raw = self.g.data(try self.f32Vector(name, 4));
        var out: [4]f32 = undefined;
        for (&out, 0..) |*w, j| w.* = @bitCast(std.mem.readInt(u32, raw[j * F32 ..][0..F32], .little));
        return out;
    }

    fn matrix(self: Loader, name: []const u8, ty: core.GgmlType, k: usize, n: usize) !*const core.TensorInfo {
        const t = try self.tensor(name);
        if (t.ty != ty or !std.mem.eql(u64, t.dims, &.{ k, n })) return error.InvalidDSparkTensor;
        return t;
    }

    fn q8(self: Loader, names: []const []const u8, k: usize, n: usize) !Q8M {
        const allocator = self.bufs.gpu.allocator;
        const quant_stride = k * n;
        const scale_stride = quant_stride / 32 * @sizeOf(f16);
        const qs = try allocator.alloc(u8, names.len * quant_stride);
        defer allocator.free(qs);
        const sc = try allocator.alloc(u8, names.len * scale_stride);
        defer allocator.free(sc);
        for (names, 0..) |name, j| {
            const t = try self.matrix(name, .q8_0, k, n);
            try repack.q8SoaInto(null, self.g.data(t), n, k, qs[j * quant_stride ..][0..quant_stride], sc[j * scale_stride ..][0..scale_stride]);
        }
        return .{ .qs = try self.put(qs), .d = try self.put(sc) };
    }
};

pub const DSpark = struct {
    bufs: engine.Buffers,
    layers: []Layer,
    taps: [4]usize,
    n_ctx: usize,
    n_swa: usize,
    eps: f32,
    rope_base: f32,
    softcap: f32,
    output_norm: u64,
    mask_embd: u64,
    joint_w: u64,
    joint_b: u64,
    markov_mix: [4]f32,
    markov_norm: u64,
    w1: u64,
    w2: u64,
    b2: u64,
    kernels: struct { mix4: DynamicKernel, add: DynamicKernel, joint: DynamicKernel, rnn: DynamicKernel, bias: DynamicKernel },
    tokens: cuda.DevBuf,
    x: u64,
    xn: u64,
    xq: Q8,
    q: u64,
    kv: u64,
    attq: Q8,
    proj: u64,
    gu: u64,
    hq: Q8,
    hid: cuda.DevBuf,
    hidq: Q8,
    logits: cuda.DevBuf,
    joint: u64,
    state: cuda.DevBuf,
    markov: u64,
    col: u64,
    mix: u64,
    mixq: Q8,
    kvc: u64,
    frnn: cuda.DevBuf,
    frnn_snap: cuda.DevBuf,
    feat: cuda.DevBuf,

    pub fn load(e: *const engine.Engine, path: []const u8) !DSpark {
        const gpu = e.gpu;
        const allocator = gpu.allocator;
        const nv = e.cfg.n_vocab;
        const nvu = e.cfg.n_vocab_unpadded;
        if (e.cfg.n_embd != D or nvu == 0 or nvu > nv or nv > std.math.maxInt(i32)) return error.InvalidDSparkTarget;
        if (e.n_ctx == 0 or e.n_ctx > std.math.maxInt(i32)) return error.InvalidContextLength;

        var gguf = try core.Gguf.open(allocator, gpu.io, path);
        defer gguf.deinit(gpu.io);
        const meta = try Metadata.read(&gguf, e.cfg.nSlots());
        if (gguf.tensor("markov_w1.weight") == null or gguf.tensor("joint_proj.weight") == null) return error.MissingDSparkMarkovHead;
        if (gguf.tensor("markov_ctx_mix.weight") == null) return error.MissingDSparkMarkovContext;

        var b: engine.Buffers = .{ .gpu = gpu };
        errdefer b.deinit();
        var loader: Loader = .{ .g = &gguf, .bufs = &b };
        const w1 = try loader.matrix("markov_w1.weight", .bf16, RANK, nvu);
        const w2 = try loader.matrix("markov_w2.weight", .bf16, RANK, nvu);
        const jw = try loader.matrix("joint_proj.weight", .bf16, JOINT, 3 * RANK);
        const mask = try loader.tensor("mask_embd.weight");
        if (mask.ty != .f32 or try mask.nElements() < MAX_DRAFT * D) return error.InvalidDSparkTensor;
        try gpu.bind();
        const kernels: @FieldType(DSpark, "kernels") = .{
            .mix4 = try DynamicKernel.resolve(gpu, "ink_ds_mix4"),
            .add = try DynamicKernel.resolve(gpu, "ink_ds_add"),
            .joint = try DynamicKernel.resolve(gpu, "ink_ds_joint"),
            .rnn = try DynamicKernel.resolve(gpu, "ink_ds_rnn"),
            .bias = try DynamicKernel.resolve(gpu, "ink_ds_bias"),
        };
        const layers = try allocator.alloc(Layer, meta.pattern.len);
        errdefer allocator.free(layers);
        for (layers, meta.pattern, 0..) |*ly, value, idx| {
            loader.layer = idx;
            const swa = value.asU64().? == 1;
            const cap = if (swa) @min(meta.n_swa + FEAT_ROWS + BLOCK, e.n_ctx) else e.n_ctx;
            ly.* = .{
                .swa = swa,
                .cap = cap,
                .attn_norm = try loader.vector("attn_norm.weight", D),
                .wq = try loader.q8(&.{"attn_q.weight"}, D, QD),
                .wkv = try loader.q8(&.{ "attn_k.weight", "attn_v.weight" }, D, KV),
                .wo = try loader.q8(&.{"attn_output.weight"}, QD, D),
                .q_norm = try loader.vector("attn_q_norm.weight", HD),
                .k_norm = try loader.vector("attn_k_norm.weight", HD),
                .ffn_norm = try loader.vector("ffn_norm.weight", D),
                .wgu = try loader.q8(&.{ "ffn_gate.weight", "ffn_up.weight" }, D, FF),
                .wdown = try loader.q8(&.{"ffn_down.weight"}, FF, D),
                .ctx_mix = try loader.mix("ctx_mix.weight"),
                .ctx_norm = try loader.vector("ctx_norm.weight", D),
                .wkv_ctx = try loader.q8(&.{ "attn_k_ctx.weight", "attn_v_ctx.weight" }, D, KV),
                .k_ctx_norm = try loader.vector("attn_k_ctx_norm.weight", HD),
                .kc = try b.alloc(cap * KV * @sizeOf(f16)),
                .vc = try b.alloc(cap * KV * @sizeOf(f16)),
            };
        }
        loader.layer = null;
        var ds: DSpark = .{
            .bufs = undefined,
            .layers = layers,
            .taps = meta.taps,
            .n_ctx = e.n_ctx,
            .n_swa = meta.n_swa,
            .eps = meta.eps,
            .rope_base = meta.rope_base,
            .softcap = meta.softcap,
            .output_norm = try loader.vector("output_norm.weight", D),
            .mask_embd = try loader.put(gguf.data(mask)),
            .joint_w = try loader.put(gguf.data(jw)),
            .joint_b = try loader.vector("joint_proj.bias", 3 * RANK),
            .markov_mix = try loader.mix("markov_ctx_mix.weight"),
            .markov_norm = try loader.vector("markov_ctx_norm.weight", D),
            .w1 = try loader.put(gguf.data(w1)),
            .w2 = try loader.put(gguf.data(w2)),
            .b2 = try loader.vector("markov_w2.bias", nvu),
            .kernels = kernels,
            .tokens = try b.alloc(16 * @sizeOf(i32)),
            .x = (try b.floats(BLOCK * D)).ptr(),
            .xn = (try b.floats(BLOCK * D)).ptr(),
            .xq = try Q8.init(&b, BLOCK * D, 32),
            .q = (try b.floats(BLOCK * QD)).ptr(),
            .kv = (try b.floats(BLOCK * 2 * KV)).ptr(),
            .attq = try Q8.init(&b, BLOCK * QD, 32),
            .proj = (try b.floats(BLOCK * D)).ptr(),
            .gu = (try b.floats(BLOCK * 2 * FF)).ptr(),
            .hq = try Q8.init(&b, BLOCK * FF, 32),
            .hid = try b.floats(BLOCK * D),
            .hidq = try Q8.init(&b, BLOCK * D, 32),
            .logits = try b.floats(BLOCK * nv),
            .joint = (try b.floats(3 * RANK)).ptr(),
            .state = try b.floats(RANK),
            .markov = (try b.floats(RANK)).ptr(),
            .col = (try b.floats(nv)).ptr(),
            .mix = (try b.floats(FEAT_ROWS * D)).ptr(),
            .mixq = try Q8.init(&b, FEAT_ROWS * D, 32),
            .kvc = (try b.floats(FEAT_ROWS * 2 * KV)).ptr(),
            .frnn = try b.floats(D),
            .frnn_snap = try b.floats(D),
            .feat = try b.floats(4 * FEAT_ROWS * D),
        };
        ds.bufs = b;
        return ds;
    }

    pub fn kvBytesPerToken() usize {
        return 2 * KV * @sizeOf(f16);
    }

    pub fn deinit(self: *DSpark) void {
        self.bufs.gpu.allocator.free(self.layers);
        self.bufs.deinit();
        self.* = undefined;
    }

    pub fn reset(self: *const DSpark) !void {
        const gpu = self.bufs.gpu;
        for (self.layers) |ly| {
            try gpu.memsetZero(ly.kc.ptr(), ly.kc.bytes);
            try gpu.memsetZero(ly.vc.ptr(), ly.vc.bytes);
        }
        for ([_]cuda.DevBuf{ self.frnn, self.frnn_snap, self.state }) |buf| try gpu.memsetZero(buf.ptr(), buf.bytes);
    }

    fn mix4(self: *const DSpark, rows: usize, feat: u64, stride: usize, a: [4]f32, norm: u64, y: u64, q: engine.Q8Ptr) !void {
        try self.kernels.mix4.launch(self.bufs.gpu, .{ u(rows), 1, 1 }, 768, &.{
            p(feat), i(stride), f(a[0]), f(a[1]), f(a[2]), f(a[3]), p(norm), f(self.eps), p(y), p(q[0]), p(q[1]),
        });
    }

    fn project(e: *const engine.Engine, w: Q8M, x: engine.Q8Ptr, y: u64, n: usize, k: usize, t: usize) !void {
        try prefill.gemm(e, &.{.{ .w = w, .x = x, .y = y, .n = n, .ldy = n }}, k, t);
    }

    pub fn dspInject(self: *const DSpark, e: *const engine.Engine, rows: usize, stride: usize) !void {
        if (rows == 0 or rows > stride or stride > FEAT_ROWS) return error.InvalidDSparkRows;
        const step = e.pre.step.ptr();
        const mq = self.mixq.at(0);
        for (self.layers) |ly| {
            try self.mix4(rows, self.feat.ptr(), stride, ly.ctx_mix, ly.ctx_norm, self.mix, mq);
            try project(e, ly.wkv_ctx, mq, self.kvc, 2 * KV, D, rows);
            try e.gpu.launch2D(.ink_ds_qk_rope, .{ 2 * NKV, u(rows) }, HD, &.{
                p(0),        i(0),              p(self.kvc),    i(2 * KV),      i(0),      p(0), p(ly.k_ctx_norm), p(step),
                f(self.eps), f(self.rope_base), p(ly.kc.ptr()), p(ly.vc.ptr()), i(ly.cap), p(0),
            });
        }
        try self.mix4(1, self.feat.sliceOffset((rows - 1) * D * F32), stride, self.markov_mix, self.markov_norm, self.frnn.ptr(), .{ 0, 0 });
    }

    pub fn dspSnapshot(self: *const DSpark, save: bool) !void {
        const live = self.frnn.ptr();
        const snap = self.frnn_snap.ptr();
        try self.bufs.gpu.copyD2D(if (save) snap else live, if (save) live else snap, self.frnn.bytes);
    }

    pub fn cacheLayer(self: *const DSpark, index: usize) ram_cache.DraftLayer {
        const layer = self.layers[index];
        return .{
            .k = layer.kc.ptr(),
            .v = layer.vc.ptr(),
            .cap = layer.cap,
            .window = if (layer.swa) self.n_swa - 1 else null,
            .row_bytes = KV * @sizeOf(f16),
        };
    }

    pub fn cacheRecurrent(self: *const DSpark, snapshot: bool) cuda.DevBuf {
        return if (snapshot) self.frnn_snap else self.frnn;
    }

    pub fn dspSnapMargin(self: *const DSpark) usize {
        var margin: usize = std.math.maxInt(usize);
        for (self.layers) |ly| {
            if (ly.swa and ly.cap < self.n_ctx) margin = @min(margin, ly.cap - self.n_swa - MAX_DRAFT);
        }
        return margin;
    }

    pub fn dspDraft(self: *const DSpark, e: *const engine.Engine, k: usize) !void {
        if (k == 0 or k > MAX_DRAFT) return error.InvalidDraftWidth;
        const t = k + 1;
        const g = e.gpu;
        const step = e.pre.step.ptr();
        const nv = e.cfg.n_vocab;
        const nvu = e.cfg.n_vocab_unpadded;

        try e.embed(self.tokens.ptr(), self.x, 1, true);
        try g.copyD2D(self.x + D * F32, self.mask_embd, k * D * F32);
        const xq = self.xq.at(0);
        const aq = self.attq.at(0);
        const hq = self.hq.at(0);
        const add_grid = [3]u32{ ceil(t * D, 256), 1, 1 };
        const add_args = [3]cuda.Arg{ p(self.x), p(self.proj), i(t * D) };
        for (self.layers) |ly| {
            try e.norm(&.{.{ self.x, ly.attn_norm, self.xn, xq }}, t, self.eps);
            try prefill.gemm(e, &.{
                .{ .w = ly.wq, .x = xq, .y = self.q, .n = QD, .ldy = QD },
                .{ .w = ly.wkv, .x = xq, .y = self.kv, .n = 2 * KV, .ldy = 2 * KV },
            }, D, t);
            try g.launch2D(.ink_ds_qk_rope, .{ NQ + 2 * NKV, u(t) }, HD, &.{
                p(self.q),   i(QD),             p(self.kv),     i(2 * KV),      i(NQ),     p(ly.q_norm), p(ly.k_norm), p(step),
                f(self.eps), f(self.rope_base), p(ly.kc.ptr()), p(ly.vc.ptr()), i(ly.cap), p(0),
            });
            try g.launch2D(.ink_ds_attn, .{ NQ, u(t) }, HD, &.{
                p(self.q), i(QD), i(NQ), p(ly.kc.ptr()), p(ly.vc.ptr()), i(ly.cap), p(step), i(t), i(if (ly.swa) self.n_swa - 1 else 0), p(aq[0]), p(aq[1]),
            });
            try project(e, ly.wo, aq, self.proj, D, QD, t);
            try self.kernels.add.launch(g, add_grid, 256, &add_args);
            try e.norm(&.{.{ self.x, ly.ffn_norm, self.xn, xq }}, t, self.eps);
            try project(e, ly.wgu, xq, self.gu, 2 * FF, D, t);
            try g.launch2D(.ink_ds_swiglu_q8, .{ FF / 256, u(t) }, 256, &.{ p(self.gu), i(FF), p(hq[0]), p(hq[1]) });
            try project(e, ly.wdown, hq, self.proj, D, FF, t);
            try self.kernels.add.launch(g, add_grid, 256, &add_args);
        }
        const hidq = self.hidq.at(0);
        try e.norm(&.{.{ self.x, self.output_norm, self.hid.ptr(), hidq }}, t, self.eps);
        try project(e, e.w.output, hidq, self.logits.ptr(), nv, D, t);
        for (1..t) |slot| {
            const first = i(slot == 1);
            try self.kernels.joint.launch(g, .{ 3 * RANK / 8, 1, 1 }, 256, &.{
                p(self.state.ptr()),                     first,              p(self.w1),      p(self.tokens.sliceOffset((slot - 1) * @sizeOf(i32))),
                p(self.hid.sliceOffset(slot * D * F32)), p(self.frnn.ptr()), p(self.joint_w), p(self.joint_b),
                p(self.joint),
            });
            try self.kernels.rnn.launch(g, .{ 1, 1, 1 }, RANK, &.{ p(self.state.ptr()), first, p(self.joint), p(self.markov) });
            try self.kernels.bias.launch(g, .{ ceil(nvu, 8), 1, 1 }, 256, &.{
                p(self.w2), p(self.b2), p(self.markov), p(self.logits.sliceOffset(slot * nv * F32)), f(self.softcap), i(nvu), p(self.col),
            });
            try g.launch(.ink_argmax, 1, 1024, &.{ p(self.col), i(nvu), p(self.tokens.sliceOffset(slot * @sizeOf(i32))) });
        }
        try g.copyD2D(e.pre.tokens.ptr(), self.tokens.ptr(), t * @sizeOf(i32));
    }
};

test "DSpark KV bytes and sliding ring snapshot margin" {
    try std.testing.expectEqual(@as(usize, 4096), DSpark.kvBytesPerToken());
    var layers: [2]Layer = undefined;
    layers[0].swa = true;
    layers[0].cap = 1024 + FEAT_ROWS + BLOCK;
    layers[1].swa = false;
    layers[1].cap = 8192;
    var ds: DSpark = undefined;
    ds.n_swa = 1024;
    ds.n_ctx = 8192;
    ds.layers = &layers;
    try std.testing.expectEqual(@as(usize, FEAT_ROWS + 1), ds.dspSnapMargin());
    ds.n_ctx = layers[0].cap;
    try std.testing.expectEqual(std.math.maxInt(usize), ds.dspSnapMargin());
}

test "DSpark metadata matches target visits and CUDA dimensions" {
    const Entry = struct { []const u8, core.gguf.Value };
    const layers = [_]core.gguf.Value{ .{ .u32 = 5 }, .{ .u32 = 23 }, .{ .u32 = 41 }, .{ .u32 = 48 } };
    const pattern = [_]core.gguf.Value{ .{ .bool = true }, .{ .bool = false }, .{ .bool = true } };
    const entries = [_]Entry{
        .{ "general.architecture", .{ .str = "dflash" } },
        .{ "dflash.embedding_length", .{ .u32 = D } },
        .{ "dflash.feed_forward_length", .{ .u32 = FF } },
        .{ "dflash.block_size", .{ .u32 = BLOCK } },
        .{ "dflash.target_layers", .{ .arr = &layers } },
        .{ "dflash.attention.sliding_window_pattern", .{ .arr = &pattern } },
        .{ "dflash.block_count", .{ .u32 = pattern.len } },
        .{ "dflash.attention.sliding_window", .{ .u32 = 1024 } },
        .{ "dflash.attention.layer_norm_rms_epsilon", .{ .f32 = 0.00001 } },
        .{ "dflash.rope.freq_base", .{ .f32 = 10000 } },
        .{ "dflash.final_logit_softcapping", .{ .f32 = 0 } },
    };
    var g: core.Gguf = undefined;
    g.kv = .empty;
    defer g.kv.deinit(std.testing.allocator);
    for (entries) |entry| try g.kv.put(std.testing.allocator, entry[0], entry[1]);
    const meta = try Metadata.read(&g, 48);
    try std.testing.expectEqual([4]usize{ 5, 23, 41, 48 }, meta.taps);
    try std.testing.expectEqual(@as(usize, 1024), meta.n_swa);
    try std.testing.expectError(error.InvalidDSparkTaps, Metadata.read(&g, 49));
    g.kv.getPtr("dflash.attention.sliding_window").?.* = .{ .u32 = 1 };
    try std.testing.expectError(error.InvalidDSparkWindow, Metadata.read(&g, 48));
    g.kv.getPtr("dflash.block_count").?.* = .{ .u32 = 2 };
    try std.testing.expectError(error.InvalidDSparkWindowPattern, Metadata.read(&g, 48));
    g.kv.getPtr("dflash.block_size").?.* = .{ .u32 = BLOCK + 1 };
    try std.testing.expectError(error.UnsupportedDSparkDimensions, Metadata.read(&g, 48));
}

test {
    std.testing.refAllDecls(DSpark);
}
