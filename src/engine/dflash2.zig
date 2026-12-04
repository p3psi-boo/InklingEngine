const std = @import("std");
const cuda = @import("cuda");
const engine = @import("engine.zig");
const ram_cache = @import("ram_cache.zig");
const prefill = @import("prefill.zig");
const profile = @import("profile.zig");
const Q8M = @import("weights.zig").Q8M;
const Q8 = engine.Q8;
const p = engine.p;
const i = engine.i;
const f = engine.f;
const u = engine.u;
const ceil = engine.ceil;

const D = 2304;
const FF = 6912;
const QD = 32 * 128;
const KV = 8 * 128;
const WINDOW = 2048;
const BLOCK = 8;
const RANK = 256;
const TOP = 16;
const CONV = 4 * (D / 16);
const F32 = @sizeOf(f32);
pub const stages = 32;
pub const taps = [3]usize{ 5, 23, 41 };

pub const Options = struct {
    chain: usize = 3,
    tree: usize = 8,
    profile_tree: bool = false,
    probe: bool = false,

    pub fn validate(self: Options) !void {
        if (self.chain == 0 or self.chain >= BLOCK or self.tree > stages / 2) return error.InvalidDraftWidth;
    }

    pub fn rows(self: Options) usize {
        return 1 + if (self.tree != 0) self.tree else self.chain;
    }
};

const Config = struct {
    architectures: [1][]const u8,
    hidden_size: usize,
    head_dim: usize,
    intermediate_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    num_hidden_layers: usize,
    num_target_layers: usize,
    sliding_window: usize,
    layer_types: [5][]const u8,
    is_causal: bool,
    use_sliding_window: bool,
    rms_norm_eps: f32,
    vocab_size: usize,
    rope_parameters: struct { rope_theta: f32, rope_type: []const u8 },
    dflash_config: struct {
        block_size: usize,
        conv_group_size: usize,
        conv_kernel_size: usize,
        final_logit_softcapping: f32,
        mask_token_id: u32,
        selector_rank: usize,
        selector_softcap_mode: []const u8,
        selector_top_k: usize,
        target_layer_ids: [4]usize,
    },
};

const Tensor = struct {
    dtype: []const u8,
    shape: []const usize,
    data_offsets: [2]usize,
};

const Tensors = struct {
    gpu: *const cuda.Gpu,
    bufs: *engine.Buffers,
    data: []const u8,
    meta: std.json.ArrayHashMap(Tensor),

    fn get(self: Tensors, name: []const u8, shape: []const usize) ![]const u8 {
        const t = self.meta.map.get(name) orelse return error.MissingDraftTensor;
        if (!std.mem.eql(u8, t.dtype, "BF16") or !std.mem.eql(usize, shape, t.shape)) return error.InvalidDraftTensor;
        const start, const end = t.data_offsets;
        var bytes: usize = 2;
        for (shape) |dim| bytes = try std.math.mul(usize, bytes, dim);
        if (end < start or end > self.data.len or end - start != bytes) return error.InvalidDraftTensorOffsets;
        return self.data[start..end];
    }

    fn put(self: Tensors, data: []const u8) !u64 {
        try self.bufs.bufs.ensureUnusedCapacity(self.gpu.allocator, 1);
        const buf = try self.gpu.upload(data);
        self.bufs.bufs.appendAssumeCapacity(buf);
        return buf.ptr();
    }

    fn asFloat(raw: []const u8, j: usize) f32 {
        return @bitCast(@as(u32, std.mem.readInt(u16, raw[j * 2 ..][0..2], .little)) << 16);
    }

    fn floats(self: Tensors, name: []const u8, shape: []const usize) !u64 {
        const raw = try self.get(name, shape);
        const result = try self.gpu.allocator.alloc(f32, raw.len / 2);
        defer self.gpu.allocator.free(result);
        for (result, 0..) |*v, j| v.* = asFloat(raw, j);
        return self.put(std.mem.sliceAsBytes(result));
    }

    fn matrix(self: Tensors, names: []const []const u8, widths: []const usize, k: usize) !Q8M {
        const a = self.gpu.allocator;
        var n: usize = 0;
        for (widths) |w| n += w * k;
        const qs = try a.alloc(i8, n);
        defer a.free(qs);
        const ds = try a.alloc(f16, n / 32);
        defer a.free(ds);
        var offset: usize = 0;
        for (names, widths) |name, width| {
            const raw = try self.get(name, &.{ width, k });
            for (0..width * k / 32) |group| {
                const base = group * 32;
                var values: @Vector(32, f32) = undefined;
                inline for (0..32) |lane| values[lane] = asFloat(raw, base + lane);
                const d = @reduce(.Max, @abs(values)) / 127.0;
                const inv: @Vector(32, f32) = @splat(if (d > 0) 1.0 / d else 0);
                const hi: @Vector(32, f32) = @splat(127);
                const lo: @Vector(32, f32) = @splat(-127);
                const q: [32]i8 = @as(@Vector(32, i8), @intFromFloat(@max(lo, @min(hi, @round(values * inv)))));
                @memcpy(qs[offset + base ..][0..32], &q);
                ds[(offset + base) / 32] = @floatCast(d);
            }
            offset += width * k;
        }
        return .{ .qs = try self.put(std.mem.sliceAsBytes(qs)), .d = try self.put(std.mem.sliceAsBytes(ds)) };
    }
};

const Layer = struct {
    in_norm: u64,
    post_norm: u64,
    wq: Q8M,
    wkv: Q8M,
    wo: Q8M,
    q_norm: u64,
    k_norm: u64,
    wgu: Q8M,
    down: Q8M,
    conv_a: Q8M,
    base_a: u64,
    conv_f: Q8M,
    base_f: u64,
    kc: u64,
    vc: u64,
};

pub const Stage = struct {
    k: u64,
    v: u64,
    kn: u64,
    vn: u64,
    an: u64,
    fnorm: u64,
};

pub const Draft = struct {
    bufs: engine.Buffers,
    report: cuda.HostMapped,
    graph: ?cuda.Graph = null,
    timeline: ?profile.Timeline = null,
    options: Options,
    layers: [5]Layer,
    staged: [48]Stage,
    cap: usize,
    eps: f32,
    rope: f32,
    softcap: f32,
    fc: Q8M,
    hidden_norm: u64,
    norm: u64,
    hidden_selector: u64,
    pred: u64,
    succ: u64,
    tokens: u64,
    etok: u64,
    parent: u64,
    depth: u64,
    masks: u64,
    path: u64,
    state: u64,
    x: u64,
    xn: u64,
    xq: Q8,
    dyn: u64,
    cv: u64,
    q: u64,
    kv: u64,
    attq: Q8,
    proj: u64,
    gu: u64,
    hq: Q8,
    hid: u64,
    hidq: Q8,
    logits: u64,
    cand: u64,
    val: u64,
    gate: u64,
    fq: Q8,
    ginp: u64,
    gq: Q8,
    kvc: u64,
    feat: u64,
    tree_feat: u64,
    target_logits: u64,
    probe_logits: u64,
    probe_ids: u64,

    pub fn load(self: *const engine.Engine, dir: []const u8, options: Options) !Draft {
        const g = self.gpu;
        const a = g.allocator;
        const io = g.io;
        const source = try std.Io.Dir.cwd().openDir(io, dir, .{});
        defer source.close(io);
        const raw = try source.readFileAlloc(io, "config.json", a, .limited(64 * 1024));
        defer a.free(raw);
        const config = try std.json.parseFromSlice(Config, a, raw, .{ .ignore_unknown_fields = true });
        defer config.deinit();
        const c = config.value;
        const dc = c.dflash_config;
        if (!std.mem.eql(u8, c.architectures[0], "DFlash2DraftModel") or c.hidden_size != D or c.head_dim != 128 or
            c.intermediate_size != FF or c.num_attention_heads != 32 or c.num_key_value_heads != 8 or c.num_hidden_layers != 5 or
            c.num_target_layers != self.schedule.len or self.schedule.len != 48 or self.cfg.n_swa != 1024 or
            c.sliding_window != WINDOW or !c.use_sliding_window or c.is_causal or c.vocab_size < self.cfg.n_vocab_unpadded or
            !std.math.isFinite(c.rms_norm_eps) or c.rms_norm_eps <= 0 or
            !std.math.isFinite(c.rope_parameters.rope_theta) or c.rope_parameters.rope_theta <= 0 or
            !std.mem.eql(u8, c.rope_parameters.rope_type, "default") or
            !std.math.isFinite(dc.final_logit_softcapping) or dc.final_logit_softcapping <= 0 or
            dc.block_size != BLOCK or dc.conv_kernel_size != 2 or dc.conv_group_size != 16 or
            dc.selector_rank != RANK or dc.selector_top_k != TOP or dc.mask_token_id >= self.cfg.n_vocab_unpadded or
            !std.mem.eql(u8, dc.selector_softcap_mode, "after_correction") or
            !std.mem.eql(usize, &dc.target_layer_ids, &(taps ++ [1]usize{48}))) return error.UnsupportedDraftConfig;
        for (c.layer_types) |layer| if (!std.mem.eql(u8, layer, "sliding_attention")) return error.UnsupportedDraftConfig;

        const file = try source.openFile(io, "model.safetensors", .{});
        defer file.close(io);
        const size = std.math.cast(usize, (try file.stat(io)).size) orelse return error.InvalidSafetensors;
        if (size < 8) return error.InvalidSafetensors;
        var map = try std.Io.File.MemoryMap.create(io, file, .{ .len = size, .protection = .{ .read = true } });
        defer map.destroy(io);
        const h = std.mem.readInt(u64, map.memory[0..8], .little);
        if (h > @min(size - 8, 100 * 1024 * 1024)) return error.InvalidSafetensors;
        const header = try std.json.parseFromSlice(std.json.ArrayHashMap(Tensor), a, map.memory[8..][0..@intCast(h)], .{});
        defer header.deinit();

        var b: engine.Buffers = .{ .gpu = g };
        errdefer b.deinit();
        const up: Tensors = .{ .gpu = g, .bufs = &b, .data = map.memory[@intCast(8 + h)..], .meta = header.value };
        const cap: usize = @min(WINDOW + prefill.PREFILL_CHUNK + BLOCK, self.n_ctx + BLOCK);
        var layers: [5]Layer = undefined;
        inline for (0..5) |j| {
            const prefix = std.fmt.comptimePrint("layers.{d}.", .{j});
            layers[j] = .{
                .in_norm = try up.floats(prefix ++ "input_layernorm.weight", &.{D}),
                .post_norm = try up.floats(prefix ++ "post_attention_layernorm.weight", &.{D}),
                .wq = try up.matrix(&.{prefix ++ "self_attn.q_proj.weight"}, &.{QD}, D),
                .wkv = try up.matrix(&.{ prefix ++ "self_attn.k_proj.weight", prefix ++ "self_attn.v_proj.weight" }, &.{ KV, KV }, D),
                .wo = try up.matrix(&.{prefix ++ "self_attn.o_proj.weight"}, &.{D}, QD),
                .q_norm = try up.floats(prefix ++ "self_attn.q_norm.weight", &.{128}),
                .k_norm = try up.floats(prefix ++ "self_attn.k_norm.weight", &.{128}),
                .wgu = try up.matrix(&.{ prefix ++ "mlp.gate_proj.weight", prefix ++ "mlp.up_proj.weight" }, &.{ FF, FF }, D),
                .down = try up.matrix(&.{prefix ++ "mlp.down_proj.weight"}, &.{D}, FF),
                .conv_a = try up.matrix(&.{prefix ++ "attention_conv.kernel_projection.weight"}, &.{CONV}, D),
                .base_a = try up.floats(prefix ++ "attention_conv.base_kernel", &.{ 2, 2, D }),
                .conv_f = try up.matrix(&.{prefix ++ "mlp_conv.kernel_projection.weight"}, &.{CONV}, D),
                .base_f = try up.floats(prefix ++ "mlp_conv.base_kernel", &.{ 2, 2, D }),
                .kc = (try b.alloc(cap * KV * 2)).ptr(),
                .vc = (try b.alloc(cap * KV * 2)).ptr(),
            };
        }
        var staged: [48]Stage = undefined;
        const max_rows = stages / 2 + 1;
        for (self.slots, &staged) |slot, *s| {
            const fk: engine.KvType = @fromBackingInt(@intCast(slot.kv_fmt & 15));
            const fv: engine.KvType = @fromBackingInt(@intCast(slot.kv_fmt >> 4));
            s.* = .{
                .k = (try b.alloc(stages * 8 * fk.headBytes())).ptr(),
                .v = (try b.alloc(stages * 8 * fv.headBytes())).ptr(),
                .kn = (try b.floats(max_rows * KV)).ptr(),
                .vn = (try b.floats(max_rows * KV)).ptr(),
                .an = (try b.floats(max_rows * D)).ptr(),
                .fnorm = (try b.floats(max_rows * D)).ptr(),
            };
        }
        var report = try g.allocHostMapped(5 * F32);
        errdefer report.deinit();
        const nv = self.cfg.n_vocab;
        const chunk = prefill.PREFILL_CHUNK;
        var df: Draft = .{
            .bufs = undefined,
            .report = report,
            .options = options,
            .layers = layers,
            .staged = staged,
            .cap = cap,
            .eps = c.rms_norm_eps,
            .rope = c.rope_parameters.rope_theta,
            .softcap = dc.final_logit_softcapping,
            .fc = try up.matrix(&.{"fc.weight"}, &.{D}, 4 * D),
            .hidden_norm = try up.floats("hidden_norm.weight", &.{D}),
            .norm = try up.floats("norm.weight", &.{D}),
            .hidden_selector = try up.put(try up.get("candidate_selector.hidden_projection.weight", &.{ RANK, D })),
            .pred = try up.put(try up.get("candidate_selector.predecessor_codebook", &.{ c.vocab_size, RANK })),
            .succ = try up.put(try up.get("candidate_selector.successor_codebook", &.{ c.vocab_size, RANK })),
            .tokens = (try b.floats(max_rows)).ptr(),
            .etok = try up.put(std.mem.asBytes(&@as([BLOCK]u32, @splat(dc.mask_token_id)))),
            .parent = (try b.floats(max_rows)).ptr(),
            .depth = (try b.floats(max_rows)).ptr(),
            .masks = (try b.floats(max_rows)).ptr(),
            .path = (try b.floats(max_rows + 1)).ptr(),
            .state = (try b.floats(4)).ptr(),
            .x = (try b.floats(BLOCK * D)).ptr(),
            .xn = (try b.floats(BLOCK * D)).ptr(),
            .xq = try Q8.init(&b, BLOCK * D, 32),
            .dyn = (try b.floats(BLOCK * CONV)).ptr(),
            .cv = (try b.floats(BLOCK * D)).ptr(),
            .q = (try b.floats(BLOCK * QD)).ptr(),
            .kv = (try b.floats(BLOCK * 2 * KV)).ptr(),
            .attq = try Q8.init(&b, BLOCK * QD, 32),
            .proj = (try b.floats(BLOCK * D)).ptr(),
            .gu = (try b.floats(BLOCK * 2 * FF)).ptr(),
            .hq = try Q8.init(&b, BLOCK * FF, 32),
            .hid = (try b.floats(BLOCK * D)).ptr(),
            .hidq = try Q8.init(&b, BLOCK * D, 32),
            .logits = (try b.floats(BLOCK * nv)).ptr(),
            .cand = (try b.floats(BLOCK * TOP)).ptr(),
            .val = (try b.floats(BLOCK * TOP)).ptr(),
            .gate = (try b.floats(BLOCK * RANK)).ptr(),
            .fq = try Q8.init(&b, chunk * 4 * D, 32),
            .ginp = (try b.floats(chunk * D)).ptr(),
            .gq = try Q8.init(&b, chunk * D, 32),
            .kvc = (try b.floats(chunk * 2 * KV)).ptr(),
            .feat = (try b.floats(4 * chunk * D)).ptr(),
            .tree_feat = (try b.floats(4 * max_rows * D)).ptr(),
            .target_logits = (try b.floats(max_rows * nv)).ptr(),
            .probe_logits = (try b.floats(max_rows * nv)).ptr(),
            .probe_ids = (try b.floats(max_rows * TOP)).ptr(),
        };
        df.bufs = b;
        return df;
    }

    pub fn snapMargin(self: *const Draft, n_ctx: usize) usize {
        return if (self.cap >= n_ctx + BLOCK) std.math.maxInt(usize) else self.cap - WINDOW - BLOCK;
    }

    pub fn cacheLayer(self: *const Draft, index: usize) ram_cache.DraftLayer {
        const layer = self.layers[index];
        return .{ .k = layer.kc, .v = layer.vc, .cap = self.cap, .window = WINDOW, .row_bytes = KV * @sizeOf(f16) };
    }

    pub fn deinit(self: *Draft) void {
        if (self.graph) |*graph| graph.deinit();
        if (self.timeline) |*timeline| timeline.deinit();
        self.report.deinit();
        self.bufs.deinit();
    }

    fn project(self: *const engine.Engine, w: Q8M, x: engine.Q8Ptr, y: u64, n: usize, k: usize, t: usize) !void {
        try prefill.gemm(self, &.{.{ .w = w, .x = x, .y = y, .n = n, .ldy = n }}, k, t);
    }

    pub fn inject(self: *const Draft, e: *const engine.Engine, rows: usize, stride: usize, count: u64) !void {
        const g = e.gpu;
        const step = e.pre.step.ptr();
        const fq = self.fq.at(0);
        const gq = self.gq.at(0);
        try g.launch2D(.ink_df_feat_q8, .{ 4, u(rows) }, 768, &.{ p(self.feat), i(stride), p(fq[0]), p(fq[1]) });
        try project(e, self.fc, fq, self.ginp, D, 4 * D, rows);
        try e.norm(&.{.{ self.ginp, self.hidden_norm, 0, gq }}, rows, self.eps);
        for (self.layers) |ly| {
            try project(e, ly.wkv, gq, self.kvc, 2 * KV, D, rows);
            try g.launch2D(.ink_ds_qk_rope, .{ 16, u(rows) }, 128, &.{
                p(0),        i(0),         p(self.kvc), i(2 * KV), i(0),        p(0),     p(ly.k_norm), p(step),
                f(self.eps), f(self.rope), p(ly.kc),    p(ly.vc),  i(self.cap), p(count),
            });
        }
    }

    fn convolve(self: *const Draft, g: *cuda.Gpu, x: u64, base: u64, side: usize, out: u64, q: engine.Q8Ptr, t: usize) !void {
        try g.launch(.ink_df_conv, u(t), 768, &.{ p(x), p(self.dyn), p(base), i(side), p(out), i(side), p(q[0]), p(q[1]) });
    }

    pub fn forward(self: *const Draft, e: *const engine.Engine, prof: anytype) !void {
        const g = e.gpu;
        const tree = self.options.tree;
        const t = if (tree == 0) self.options.chain + 1 else BLOCK;
        const rows = self.options.rows();
        const step = e.pre.step.ptr();
        try g.launch(.ink_df_anchor, 1, 32, &.{ p(step), p(self.tokens), p(self.etok), p(self.parent), p(self.depth), p(self.masks), i(rows) });
        try e.embed(self.etok, self.x, t, true);
        const xq = self.xq.at(0);
        const aq = self.attq.at(0);
        const hq = self.hq.at(0);
        for (self.layers) |ly| {
            try e.norm(&.{.{ self.x, ly.in_norm, self.xn, xq }}, t, self.eps);
            try project(e, ly.conv_a, xq, self.dyn, CONV, D, t);
            try self.convolve(g, self.xn, ly.base_a, 0, self.cv, xq, t);
            try prefill.gemm(e, &.{
                .{ .w = ly.wq, .x = xq, .y = self.q, .n = QD, .ldy = QD },
                .{ .w = ly.wkv, .x = xq, .y = self.kv, .n = 2 * KV, .ldy = 2 * KV },
            }, D, t);
            try g.launch2D(.ink_ds_qk_rope, .{ 48, u(t) }, 128, &.{
                p(self.q),   i(QD),        p(self.kv), i(2 * KV), i(32),       p(ly.q_norm), p(ly.k_norm), p(step),
                f(self.eps), f(self.rope), p(ly.kc),   p(ly.vc),  i(self.cap), p(0),
            });
            try g.launch2D(.ink_ds_attn, .{ 32, u(t) }, 128, &.{
                p(self.q), i(QD), i(32), p(ly.kc), p(ly.vc), i(self.cap), p(step), i(t), i(WINDOW), p(aq[0]), p(aq[1]),
            });
            try project(e, ly.wo, aq, self.proj, D, QD, t);
            try self.convolve(g, self.proj, ly.base_a, 1, self.x, .{ 0, 0 }, t);

            try e.norm(&.{.{ self.x, ly.post_norm, self.xn, xq }}, t, self.eps);
            try project(e, ly.conv_f, xq, self.dyn, CONV, D, t);
            try self.convolve(g, self.xn, ly.base_f, 0, self.cv, xq, t);
            try project(e, ly.wgu, xq, self.gu, 2 * FF, D, t);
            try g.launch2D(.ink_ds_swiglu_q8, .{ FF / 256, u(t) }, 256, &.{ p(self.gu), i(FF), p(hq[0]), p(hq[1]) });
            try project(e, ly.down, hq, self.proj, D, FF, t);
            try self.convolve(g, self.proj, ly.base_f, 1, self.x, .{ 0, 0 }, t);
        }
        const oq = self.hidq.at(0);
        const nv = e.cfg.n_vocab;
        try e.norm(&.{.{ self.x, self.norm, self.hid, oq }}, t, self.eps);
        try project(e, e.w.output, oq, self.logits, nv, D, t);
        try g.launch(.ink_df_topk16, u(t), 1024, &.{ p(self.logits), i(nv), i(e.cfg.n_vocab_unpadded), f(if (tree == 0) self.softcap else 0), p(self.cand), p(self.val) });
        try g.launch2D(.ink_df_gate, .{ RANK / 8, u(t) }, 256, &.{ p(self.hidden_selector), p(self.hid), p(self.gate) });
        try profile.mark(prof, .draft);
        const args = [_]cuda.Arg{ p(self.cand), p(self.val), p(self.gate), p(self.pred), p(self.succ), p(self.tokens) };
        if (tree == 0) {
            try g.launch(.ink_df_select, 1, 512, &(args ++ [1]cuda.Arg{i(t - 1)}));
        } else {
            try g.launch(.ink_df_select_tree, 1, 512, &(args ++ [5]cuda.Arg{ p(self.parent), p(self.depth), p(self.masks), i(tree), f(self.softcap) }));
        }
        try profile.mark(prof, .draft_select);
    }

    pub fn probe(self: *const Draft, e: *const engine.Engine, rows: usize) !void {
        const b = &e.pre;
        const nv = e.cfg.n_vocab;
        try e.norm(&.{.{ b.x.ptr(), e.w.output_norm, b.fnorm.ptr(), b.fq.at(0) }}, rows, e.cfg.rms_eps);
        try project(e, e.w.output, b.fq.at(0), self.probe_logits, nv, D, rows);
        try e.gpu.launch(.ink_df_topk16, u(rows), 1024, &.{ p(self.probe_logits), i(nv), i(e.cfg.n_vocab_unpadded), f(0), p(self.probe_ids), p(self.target_logits) });
    }

    pub fn finish(self: *const Draft, e: *const engine.Engine, sparams: u64, ring: u64, prof: anytype) !void {
        const g = e.gpu;
        const rows = self.options.rows();
        const nv = e.cfg.n_vocab;
        try project(e, e.w.output, e.pre.fq.at(0), self.target_logits, nv, D, rows);
        if (e.cfg.final_softcap > 0) try g.launch(.ink_softcap, ceil(rows * nv, 256), 256, &.{ p(self.target_logits), i(rows * nv), f(e.cfg.final_softcap) });
        try profile.mark(prof, .tree_lm_head);
        try g.launch(.ink_tree_verify_commit, 1, 1024, &.{
            p(self.target_logits),                            i(nv),          i(e.cfg.n_vocab_unpadded), p(sparams), p(self.state), p(e.hist.devPtr()),
            p(ring),                                          p(self.tokens), p(self.parent),            i(rows),    p(self.path),  p(self.report.devPtr()),
            p(if (self.options.probe) self.probe_ids else 0),
        });
        for (e.slots, self.staged) |slot, s| {
            try g.launch2D(.ink_tree_kv_commit, .{ 16, u(rows) }, 64, &.{
                p(s.k), p(s.v), p(slot.k.ptr()), p(slot.v.ptr()), i(slot.kv_cap), i(stages), i(slot.kv_fmt), p(e.pre.step.ptr()), p(self.path),
            });
            try g.launch2D(.ink_tree_conv_commit, .{ ceil(D, 256), 4 }, 256, &.{
                p(s.kn), p(s.vn), p(s.an), p(s.fnorm), p(slot.conv.ptr()), p(self.path),
            });
        }
        try g.launch3D(.ink_df_gather, .{ ceil(D, 256), u(rows), 4 }, 256, &.{ p(self.tree_feat), p(self.feat), p(self.path), i(rows), i(rows) });
        try self.inject(e, rows, rows, self.path);
        try profile.mark(prof, .tree_commit);
    }
};
