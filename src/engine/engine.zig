const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const abi = cuda.abi;
const weights = @import("weights.zig");
const prefill = @import("prefill.zig");
const dflash2 = @import("dflash2.zig");
const profile = @import("profile.zig");

const Allocator = std.mem.Allocator;
const Env = std.process.Environ.Map;
const F32 = @sizeOf(f32);
const PEN_RING = 1024;
const LOOKAHEAD = 3;
const ATTN_SPLITS_MAX = 64;
const SHALLOW_SPLITS = 4;
const VRAM_FIXED = 1408 << 20;
const VRAM_MARGIN = 256 << 20;

pub fn p(address: u64) cuda.Arg {
    return .{ .Ptr = address };
}

pub fn i(value: anytype) cuda.Arg {
    return .{ .I32 = switch (@typeInfo(@TypeOf(value))) {
        .bool => @intFromBool(value),
        else => @intCast(value),
    } };
}

pub fn f(value: f32) cuda.Arg {
    return .{ .F32 = value };
}

pub fn u(value: usize) u32 {
    return @intCast(value);
}

pub fn ceil(n: usize, divisor: usize) u32 {
    return u(n / divisor + @intFromBool(n % divisor != 0));
}

pub const KvType = enum(i32) {
    f16 = 0,
    q6 = 1,
    q4 = 2,
    q8 = 3,
    q5 = 4,

    pub fn headBytes(self: KvType) usize {
        return switch (self) {
            .f16 => 256,
            .q6 => 104,
            .q4 => 72,
            .q8 => 136,
            .q5 => 88,
        };
    }

    pub fn parse(name: []const u8) !KvType {
        for ([_][]const u8{ "f16", "fp16", "16", "q8", "q8_0", "8", "q6", "6", "q5", "5", "q4", "q4_0", "4" }, [_]KvType{ .f16, .f16, .f16, .q8, .q8, .q8, .q6, .q6, .q5, .q5, .q4, .q4, .q4 }) |label, ty| {
            if (std.ascii.eqlIgnoreCase(label, name)) return ty;
        }
        return error.InvalidKvType;
    }
};

pub const KvPair = struct {
    k: KvType = .q6,
    v: KvType = .q6,

    pub fn parse(name: []const u8) !KvPair {
        if (std.mem.findScalar(u8, name, ':')) |colon| {
            return .{ .k = try KvType.parse(name[0..colon]), .v = try KvType.parse(name[colon + 1 ..]) };
        }
        const ty = try KvType.parse(name);
        return .{ .k = ty, .v = ty };
    }
};

pub fn kvBytesPerToken(cfg: *const core.Config, k: KvType, v: KvType) usize {
    var n_full: usize = 0;
    for (cfg.is_swa, 0..) |swa, phys| {
        if (!swa) n_full += if (phys >= cfg.core_start and phys < cfg.core_end) cfg.n_passes else 1;
    }
    return n_full * cfg.n_head_kv * (k.headBytes() + v.headBytes());
}

pub const Sampling = extern struct {
    temperature: f32 = 0,
    top_p: f32 = 1,
    min_p: f32 = 0,
    top_k: i32 = 0,
    seed: u64 = 0,
    repeat_penalty: f32 = 1,
    presence_penalty: f32 = 0,
    frequency_penalty: f32 = 0,
    last_n: i32 = 0,

    pub fn greedy() Sampling {
        return .{};
    }
};

comptime {
    if (@sizeOf(Sampling) != 40 or @offsetOf(Sampling, "seed") != 16 or @offsetOf(Sampling, "last_n") != 36)
        @compileError("Sampling does not match SampleParams");
}

pub const TokenCallback = struct {
    context: *anyopaque,
    call: *const fn (*anyopaque, u32) anyerror!bool,
};

pub const Capture = struct {
    context: *anyopaque,
    call: *const fn (*anyopaque, usize, *const Engine) anyerror!void,
};

pub const Buffers = struct {
    gpu: *cuda.Gpu,
    bufs: std.ArrayList(cuda.DevBuf) = .empty,

    pub fn deinit(self: *Buffers) void {
        for (self.bufs.items) |*buf| buf.deinit();
        self.bufs.deinit(self.gpu.allocator);
    }

    pub fn alloc(self: *Buffers, bytes: usize) !cuda.DevBuf {
        try self.bufs.ensureUnusedCapacity(self.gpu.allocator, 1);
        const buf = try self.gpu.allocZeroed(bytes);
        self.bufs.appendAssumeCapacity(buf);
        return buf;
    }

    pub fn floats(self: *Buffers, n: usize) !cuda.DevBuf {
        return self.alloc(n * F32);
    }
};

pub const Q8 = struct {
    q: cuda.DevBuf,
    d: cuda.DevBuf,

    pub fn init(b: *Buffers, n: usize, group: usize) !Q8 {
        return .{ .q = try b.alloc(n), .d = try b.floats(n / group) };
    }

    pub fn at(self: Q8, offset: usize) Q8Ptr {
        return .{ self.q.sliceOffset(offset), self.d.sliceOffset(offset / 32 * F32) };
    }
};

pub const Q8Ptr = struct { u64, u64 };
pub const Norm = struct { u64, u64, u64, Q8Ptr };
pub const Control = struct { usize, u64, u64, u64 };

const States = struct {
    values: [6]u64 = undefined,
    len: usize = 0,

    pub fn slice(self: *const States) []const u64 {
        return self.values[0..self.len];
    }

    pub fn append(self: *States, value: u64) !void {
        if (self.len == self.values.len) return error.TooManyMixStates;
        self.values[self.len] = value;
        self.len += 1;
    }
};

pub const BlockStates = struct {
    blocks: States = .{},
    bank: States = .{},
    prelude: usize = 0,
    pushed: usize = 0,

    pub fn enter(self: *BlockStates, gpu: *cuda.Gpu, pass: usize, x: u64, xp: u64, xprev: u64, bytes: usize, decode: bool) !void {
        if (pass == 0) {
            try copyResidual(gpu, xp, x, bytes, decode);
            self.prelude = self.blocks.len;
        } else {
            const bank = self.blocks.slice()[self.prelude + 1 ..];
            @memcpy(self.bank.values[0..bank.len], bank);
            self.bank.len = bank.len;
            try copyResidual(gpu, xprev, x, bytes, decode);
            try copyResidual(gpu, x, xp, bytes, decode);
            self.blocks.len = self.prelude;
        }
    }
};

fn copyResidual(gpu: *cuda.Gpu, dst: u64, src: u64, bytes: usize, decode: bool) !void {
    if (decode) {
        const d = bytes / F32;
        return gpu.launch(.ink_copy, ceil(d, 256), 256, &.{ p(src), p(dst), i(d) });
    }
    return gpu.copyD2D(dst, src, bytes);
}

pub const Projection = struct {
    w: weights.Q8M,
    x: Q8Ptr,
    y: u64,
    n: usize,
    ldy: usize,
};

const Slot = struct {
    k: cuda.DevBuf,
    v: cuda.DevBuf,
    conv: cuda.DevBuf,
    kv_cap: usize,
    kv_fmt: i32,
};

const Act = struct {
    x: cuda.DevBuf,
    a: cuda.DevBuf,
    c: cuda.DevBuf,
    nrm: cuda.DevBuf,
    nq: Q8,
    msg: cuda.DevBuf,
    g: cuda.DevBuf,
    qrg: cuda.DevBuf,
    sink: cuda.DevBuf,
    kraw: cuda.DevBuf,
    vraw: cuda.DevBuf,
    att: cuda.DevBuf,
    attq: Q8,
    proj: cuda.DevBuf,
    attn_out: cuda.DevBuf,
    f: cuda.DevBuf,
    f2: cuda.DevBuf,
    fnorm: cuda.DevBuf,
    fq: Q8,
    hq: Q8,
    sel: cuda.DevBuf,
    wts: cuda.DevBuf,
    rlog: cuda.DevBuf,
    counter: cuda.DevBuf,
    bar: cuda.DevBuf,
    attn_part: cuda.DevBuf,
    attn_cnt: cuda.DevBuf,
    part: cuda.DevBuf,
    ffn_out: cuda.DevBuf,
    xp: cuda.DevBuf,
    xprev: cuda.DevBuf,
    blocks: cuda.DevBuf,
    logits: cuda.DevBuf,
    step: cuda.DevBuf,
    prompt: cuda.DevBuf,
    sparams: cuda.DevBuf,
    pen_ring: cuda.DevBuf,
    mask_on: cuda.DevBuf,
    mask: cuda.DevBuf,
    snap: cuda.DevBuf,

    fn init(b: *Buffers, cfg: *const core.Config, n_ctx: usize, conv_floats: usize) !Act {
        const d = cfg.n_embd;
        const qd = cfg.n_head * cfg.head_dim;
        const kvw = cfg.n_head_kv * cfg.head_dim;
        const k = cfg.n_expert_used;
        return .{
            .x = try b.floats(d),
            .a = try b.floats(3 * d),
            .c = try b.floats(3 * d),
            .nrm = try b.floats(3 * d),
            .nq = try Q8.init(b, 3 * d, 32),
            .msg = try b.floats(4 * d),
            .g = try b.floats(4 * cfg.gate_rank),
            .qrg = try b.floats(2 * qd + cfg.n_head * cfg.n_rel),
            .sink = try b.floats(cfg.n_head + 2 * cfg.n_head_kv * cfg.n_conv),
            .kraw = try b.floats(kvw),
            .vraw = try b.floats(kvw),
            .att = try b.floats(qd),
            .attq = try Q8.init(b, qd, 32),
            .proj = try b.floats(d),
            .attn_out = try b.floats(d),
            .f = try b.floats(d),
            .f2 = try b.floats(d),
            .fnorm = try b.floats(d),
            .fq = try Q8.init(b, d, 32),
            .hq = try Q8.init(b, k * cfg.n_ff_exp, 16),
            .sel = try b.floats(k),
            .wts = try b.floats(k),
            .rlog = try b.floats(cfg.n_expert),
            .counter = try b.floats(1),
            .bar = try b.floats(2),
            .attn_part = try b.floats(cfg.n_head_kv * ATTN_SPLITS_MAX * 3 * (2 + cfg.head_dim)),
            .attn_cnt = try b.floats(cfg.n_head_kv),
            .part = try b.floats(k * d),
            .ffn_out = try b.floats(d),
            .xp = try b.floats(d),
            .xprev = try b.floats(d),
            .blocks = try b.floats(16 * d),
            .logits = try b.floats(cfg.n_vocab),
            .step = try b.floats(4),
            .prompt = try b.floats(n_ctx),
            .sparams = try b.alloc(@sizeOf(Sampling)),
            .pen_ring = try b.floats(PEN_RING),
            .mask_on = try b.floats(1),
            .mask = try b.floats(ceil(cfg.n_vocab, 32)),
            .snap = try b.floats(cfg.nSlots() * conv_floats),
        };
    }
};

const Tail = enum {
    none,
    prefill,
    sample,
    sample_shallow,

    fn sampling(npos: usize) Tail {
        return if (npos <= SHALLOW_SPLITS * 64) .sample_shallow else .sample;
    }
};

pub const DraftStats = struct {
    passes: usize,
    accepted: usize,
    top: [3]usize,
    seconds: f64,
};

pub const Engine = struct {
    gpu: *cuda.Gpu,
    cfg: core.Config,
    w: weights.Weights,
    env: *const Env,
    schedule: []core.Pass,
    slots: []Slot,
    n_ctx: usize,
    bufs: Buffers,
    act: Act,
    hist: cuda.HostMapped,
    draft: ?dflash2.Draft = null,
    draft_stats: ?DraftStats = null,
    pre: prefill.PrefillBufs,
    use_graph: bool,
    graphs: [std.enums.values(Tail).len]?cuda.Graph = @splat(null),
    moe_blocks: u32,
    moe_ad_blocks: u32,
    moe_3090_blocks: u32,
    top_k: u4,
    attn_splits: u32,
    moe_tl: ?cuda.DevBuf,
    moe_b_tl: ?cuda.DevBuf,
    tokens: std.ArrayList(u32) = .empty,
    snap_tokens: std.ArrayList(u32) = .empty,

    pub fn load(allocator: Allocator, io: std.Io, model: []const u8, n_ctx: usize, kv: KvPair, env: *const Env, top_k: u4) !Engine {
        var source = try weights.Model.open(allocator, io, model);
        defer source.deinit(io);
        const gguf = &source.gguf;
        var cfg = try core.Config.fromGguf(allocator, gguf);
        errdefer cfg.deinit(allocator);
        if (cfg.n_embd != 2304 or cfg.n_ff_exp != 1152 or cfg.n_expert_used != 8 or cfg.n_expert > 128 or cfg.head_dim != 128 or
            cfg.n_head != 24 or cfg.n_head_kv != 8 or cfg.n_rel != 16 or cfg.n_conv != 4) return error.UnsupportedModelDimensions;
        if (cfg.n_expert < cfg.n_expert_used or cfg.n_vocab_unpadded == 0 or cfg.n_vocab_unpadded > cfg.n_vocab or
            cfg.n_vocab > std.math.maxInt(i32) or cfg.gate_rank == 0 or cfg.n_swa == 0) return error.InvalidModelDimensions;
        if (n_ctx < 1024 or n_ctx > cfg.context_length or n_ctx > std.math.maxInt(i32)) return error.InvalidContextLength;

        const schedule = try cfg.schedule(allocator);
        errdefer allocator.free(schedule);
        const gpu = try cuda.Gpu.init(allocator, io, 0, core.fatbin, true);
        errdefer gpu.deinit();
        var bufs: Buffers = .{ .gpu = gpu };
        errdefer bufs.deinit();

        const slots = try allocator.alloc(Slot, schedule.len);
        errdefer allocator.free(slots);
        const swa_cap = @min(cfg.n_swa + prefill.PREFILL_CHUNK, n_ctx);
        const swa_stride = cfg.n_head_kv * KvType.f16.headBytes();
        const conv_floats = 3 * (2 * cfg.n_head_kv * cfg.head_dim + 2 * cfg.n_embd);
        var need = kvBytesPerToken(&cfg, kv.k, kv.v) * n_ctx + VRAM_FIXED;
        for (schedule) |pass| {
            if (cfg.is_swa[pass.phys]) need += 2 * swa_cap * swa_stride;
        }
        if (source.ink_file) |file| {
            need += file.slab.len;
        } else for (gguf.tensors) |t| {
            if (!(weights.embedOnHost(env) and std.mem.eql(u8, t.name, "token_embd.weight"))) need += t.n_bytes;
            if (t.ty == .q4_k and t.dims.len == 3 and !env.contains("INKLING_NO_SPLIT")) need += t.n_bytes / 144 * 4;
        }
        if (!env.contains("INKLING_SKIP_VRAM_CHECK") and (try gpu.freeVram()) < need + VRAM_MARGIN)
            return error.InsufficientVram;
        var w = try weights.Weights.load(gpu, &source, &cfg, env);
        errdefer w.deinit();

        for (schedule) |pass| {
            const swa = cfg.is_swa[pass.phys];
            const cap = if (swa) swa_cap else n_ctx;
            const fk: KvType = if (swa) .f16 else kv.k;
            const fv: KvType = if (swa) .f16 else kv.v;
            slots[pass.slot] = .{
                .k = try bufs.alloc(cap * cfg.n_head_kv * fk.headBytes()),
                .v = try bufs.alloc(cap * cfg.n_head_kv * fv.headBytes()),
                .conv = try bufs.floats(conv_floats),
                .kv_cap = cap,
                .kv_fmt = @backingInt(fk) | (@as(i32, @backingInt(fv)) << 4),
            };
        }
        const act = try Act.init(&bufs, &cfg, n_ctx, conv_floats);
        var hist = try gpu.allocHostMapped(n_ctx * @sizeOf(i32));
        errdefer hist.deinit();
        const moe_mode = env.get("INKLING_MOE") orelse "";
        const moe_blocks: u32 = blocks: {
            if (std.mem.eql(u8, moe_mode, "7")) break :blocks 0;
            const fit = try gpu.occupancyMaxBlocks(.ink_moe8, 256) * u(@intCast(gpu.info.sm_count));
            if (fit == 0) return error.UnsupportedMoeOccupancy;
            if (env.get("INKLING_MOE_BLOCKS")) |raw| {
                if (std.fmt.parseInt(u32, raw, 10)) |b| {
                    if (b == 0 or b > fit) return error.InvalidMoeBlocks;
                    break :blocks b;
                } else |_| {}
            }
            var b = fit;
            while (b >= @max(1, fit / 2)) : (b -= 1) {
                if ((cfg.n_ff_exp * 4) % (8 * b) == 0 and cfg.n_embd % (8 * b) == 0) break :blocks b;
            }
            break :blocks fit;
        };
        const moe_ad_blocks = blocks: {
            if (moe_blocks == 0 or (!std.mem.eql(u8, moe_mode, "8") and
                std.mem.eql(u8, gpu.info.deviceName(), "NVIDIA GeForce RTX 3090"))) break :blocks 0;
            break :blocks @min(2, try gpu.occupancyMaxBlocks(.ink_moe8_ad, 256)) * u(@intCast(gpu.info.sm_count));
        };
        const moe_3090_blocks = if (std.mem.eql(u8, moe_mode, "7")) 0 else @min(2, try gpu.occupancyMaxBlocks(.ink_moe8_q3_3090, 256)) * u(@intCast(gpu.info.sm_count));
        const attn_slots = try gpu.occupancyMaxBlocks(.ink_attn_mma, 128) * u(@intCast(gpu.info.sm_count));
        const attn_splits = std.math.clamp(envInt(u32, env, "INKLING_SPLITS", attn_slots / u(cfg.n_head_kv)), 4, ATTN_SPLITS_MAX);
        const pre = try prefill.PrefillBufs.init(&bufs, &cfg);
        const moe_tl = if (env.contains("INKLING_MOE_TL")) try bufs.alloc(slots.len * moe_blocks * 64) else null;
        const moe_b_tl = if (env.contains("INKLING_MOE_TL")) try bufs.alloc(moe_blocks * 64 + 32) else null;
        try gpu.sync();
        return .{
            .gpu = gpu,
            .env = env,
            .cfg = cfg,
            .w = w,
            .schedule = schedule,
            .slots = slots,
            .n_ctx = n_ctx,
            .bufs = bufs,
            .act = act,
            .hist = hist,
            .pre = pre,
            .use_graph = !env.contains("INKLING_NO_GRAPH"),
            .moe_blocks = moe_blocks,
            .moe_ad_blocks = moe_ad_blocks,
            .moe_3090_blocks = moe_3090_blocks,
            .top_k = top_k,
            .attn_splits = attn_splits,
            .moe_tl = moe_tl,
            .moe_b_tl = moe_b_tl,
        };
    }

    pub fn deinit(self: *Engine) void {
        const allocator = self.gpu.allocator;
        self.gpu.sync() catch {};
        for (&self.graphs) |*slot| {
            if (slot.*) |*graph| graph.deinit();
        }
        if (self.draft) |*draft| draft.deinit();
        self.hist.deinit();
        self.bufs.deinit();
        self.w.deinit();
        self.tokens.deinit(allocator);
        self.snap_tokens.deinit(allocator);
        allocator.free(self.schedule);
        allocator.free(self.slots);
        self.cfg.deinit(allocator);
        self.gpu.deinit();
    }

    fn envInt(comptime T: type, env: *const Env, name: []const u8, fallback: T) T {
        return std.fmt.parseInt(T, env.get(name) orelse return fallback, 10) catch fallback;
    }

    pub fn kvBits(self: *const Engine, swa: bool) struct { i32, i32 } {
        if (swa and !self.env.contains("INKLING_KV_ALL")) return .{ 0, 0 };
        return .{ envInt(i32, self.env, "INKLING_KQ", 0), envInt(i32, self.env, "INKLING_VQ", 0) };
    }

    pub fn reset(self: *Engine) !void {
        self.tokens.clearRetainingCapacity();
        self.snap_tokens.clearRetainingCapacity();
        for (self.slots) |slot| {
            try self.gpu.memsetZero(slot.conv.ptr(), slot.conv.bytes);
        }
    }

    pub fn debugBuf(self: *const Engine, name: []const u8) ![]f32 {
        const a = &self.act;
        const c = &self.cfg;
        if (std.mem.eql(u8, name, "q")) return self.gpu.readF32(a.qrg.ptr(), c.n_head * c.head_dim);
        if (std.mem.eql(u8, name, "r")) return self.gpu.readF32(a.qrg.sliceOffset(c.n_head * c.head_dim * F32), c.n_head * c.n_rel);
        inline for (.{ "x", "nrm", "att", "attn_out", "fnorm", "rlog", "wts", "ffn_out", "msg" }) |key| {
            if (std.mem.eql(u8, name, key)) {
                const b = @field(a, key);
                return self.gpu.readF32(b.ptr(), b.bytes / F32);
            }
        }
        if (std.mem.eql(u8, name, "k")) return self.gpu.readF32(a.kraw.ptr(), a.kraw.bytes / F32);
        if (std.mem.eql(u8, name, "v")) return self.gpu.readF32(a.vraw.ptr(), a.vraw.bytes / F32);
        return error.UnknownDebugBuffer;
    }

    pub fn write(self: *const Engine, dst: u64, bytes: []const u8) !void {
        return self.gpu.stream.copyH2D(dst, bytes);
    }

    pub fn mix(self: *const Engine, states: []const u64, query: u64, nq: usize, out: u64, outn: u64, nw: [4]u64, xq: Q8Ptr, t: usize) !void {
        if (states.len > 6) return error.TooManyMixStates;
        var m: abi.MixArgs = .{ .q = query, .out = out, .outn = outn, .nw = nw, .n = @intCast(states.len), .nq = @intCast(nq), .d = @intCast(self.cfg.n_embd), .eps = self.cfg.rms_eps };
        @memcpy(m.st[0..states.len], states);
        const name: cuda.Kernel = switch (nq) {
            1 => .ink_mix6_1,
            3 => .ink_mix6_3,
            4 => .ink_mix6_4,
            else => unreachable,
        };
        try self.gpu.launch2D(name, .{ 1, u(t) }, 768, &.{.{ .MixQ = .{ .m = m, .xq = xq[0], .xd = xq[1] } }});
    }

    pub fn norm(self: *const Engine, items: []const Norm, t: usize, eps: f32) !void {
        var a: abi.NormQ4 = .{};
        for (items, 0..) |item, j| {
            a.x[j], a.w[j], a.y[j], const q = item;
            a.xq[j], a.xd[j] = q;
        }
        try self.gpu.launch2D(.ink_rmsnorm_q2, .{ u(items.len), u(t) }, 768, &.{ .{ .NormQ = a }, i(self.cfg.n_embd), f(eps) });
    }

    pub fn qkvSegs(self: *const Engine, lw: weights.LayerW, q: Q8Ptr, k: Q8Ptr, v: Q8Ptr, y: u64, kraw: u64, vraw: u64, segs: *[5]Projection) []const Projection {
        const qd = self.cfg.n_head * self.cfg.head_dim;
        const nr = self.cfg.n_head * self.cfg.n_rel;
        const qs = 2 * qd + nr;
        const kvw = self.cfg.n_head_kv * self.cfg.head_dim;
        segs[0] = .{ .w = lw.wqrg[0], .x = q, .y = y, .n = if (lw.nqrg == 1) qs else qd, .ldy = qs };
        if (lw.nqrg == 3) {
            segs[1] = .{ .w = lw.wqrg[1], .x = q, .y = y + qd * F32, .n = nr, .ldy = qs };
            segs[2] = .{ .w = lw.wqrg[2], .x = q, .y = y + (qd + nr) * F32, .n = qd, .ldy = qs };
        }
        segs[lw.nqrg] = .{ .w = lw.wk, .x = k, .y = kraw, .n = kvw, .ldy = kvw };
        segs[lw.nqrg + 1] = .{ .w = lw.wv, .x = v, .y = vraw, .n = kvw, .ldy = kvw };
        return segs[0 .. lw.nqrg + 2];
    }

    pub fn sinkSegs(self: *const Engine, lw: weights.LayerW, n: [3]u64, sink: u64) abi.MvB4 {
        const cfg = &self.cfg;
        const nkc = cfg.n_head_kv * cfg.n_conv;
        var out: abi.MvB4 = .{ .k = @intCast(cfg.n_embd), .nseg = if (lw.is_swa) 1 else 3 };
        for (0..3, [3]weights.Q8M{ lw.wsink, lw.kconv_proj, lw.vconv_proj }, [3]usize{ 0, cfg.n_head, cfg.n_head + nkc }, [3]usize{ cfg.n_head, nkc, nkc }, n) |j, w, offset, rows, x| {
            out.s[j] = .{ .w = w.qs, .x = x, .y = sink + offset * F32, .n = @intCast(rows), .f32w = w.fmt, .sc = w.d };
        }
        return out;
    }

    pub fn genericDense(self: *const Engine, segs: []const Projection) bool {
        if (segs.len > 4 or self.env.contains("INKLING_GEN_DENSE")) return true;
        for (segs) |s| {
            if (s.w.fmt != 0) return true;
        }
        return false;
    }

    fn mv(self: *const Engine, projections: []const Projection, k: usize) !void {
        var remaining: [5]Projection = undefined;
        var count: usize = 0;
        for (projections) |s| {
            if (s.w.fmt == weights.Q8M.q4_3090) {
                const threads: u32 = if (s.n < 8192) 64 else 128;
                try self.gpu.launch(.ink_mv_q4_3090, ceil(s.n, threads / 16), threads, &.{ s.w.planes(), .{ .Planes = s.x }, p(s.y), i(k), i(s.n) });
            } else {
                remaining[count] = s;
                count += 1;
            }
        }
        if (count == 0) return;
        const segs = remaining[0..count];
        var rows: usize = 0;
        if (self.genericDense(segs)) {
            var args: abi.MvGen = .{ .nseg = @intCast(segs.len), .k = @intCast(k) };
            for (segs, 0..) |s, j| {
                args.s[j] = .{ .w = s.w.qs, .wd = s.w.d, .xq = s.x[0], .xd = s.x[1], .y = s.y, .n = @intCast(s.n), .fmt = s.w.fmt };
                rows += s.n;
            }
            return self.gpu.launch(.ink_mv_gen, ceil(rows, 8), 256, &.{.{ .MvG = args }});
        }
        var args: abi.MvQ4 = .{ .nseg = @intCast(segs.len), .k = @intCast(k) };
        for (segs, 0..) |s, j| {
            args.s[j] = .{ .qs = s.w.qs, .d = s.w.d, .xq = s.x[0], .xd = s.x[1], .y = s.y, .n = @intCast(s.n) };
            rows += s.n;
        }
        try self.gpu.launch(.ink_mv_q8q, ceil(rows, 16), 256, &.{.{ .MvQ = args }});
    }

    pub fn ctrlArgs(self: *const Engine, lp: weights.LoopW, ctrls: []const Control, g: u64, t: usize) abi.Ctrl4 {
        var a: abi.Ctrl4 = .{ .n = @intCast(ctrls.len) };
        for (ctrls, 0..) |item, j| {
            const idx, a.c[j], a.m[j], a.out[j] = item;
            a.wd[j], a.sd[j] = .{ lp.down[idx].qs, lp.down[idx].d };
            a.wg[j], a.sg[j] = .{ lp.gain[idx].qs, lp.gain[idx].d };
            a.wf[j], a.sf[j] = .{ lp.forget[idx].qs, lp.forget[idx].d };
            a.g[j] = g + j * t * self.cfg.gate_rank * F32;
        }
        return a;
    }

    fn controls(self: *const Engine, lp: weights.LoopW, ctrls: []const Control) !void {
        const d = self.cfg.n_embd;
        const r = self.cfg.gate_rank;
        const n = u(ctrls.len);
        const args = [_]cuda.Arg{ .{ .Ctrl = self.ctrlArgs(lp, ctrls, self.act.g.ptr(), 1) }, i(d), i(r) };
        try self.gpu.launch2D(if (lp.half) .ink_ctrl_down2 else .ink_ctrl_down, .{ u(if (lp.half) r else r / 8), n }, if (lp.half) 192 else 256, &args);
        try self.gpu.launch2D(if (lp.half) .ink_ctrl_up_h else .ink_ctrl_up, .{ u(d / 8), n }, 256, &args);
    }

    fn convRes(self: *const Engine, xin: u64, w: u64, state: u64, x: u64, dbg: u64, accumulate: bool) !void {
        const d = self.cfg.n_embd;
        try self.gpu.launch(.ink_conv_res, ceil(d, 256), 256, &.{ p(xin), i(1), i(d), p(w), p(state), p(x), p(dbg), i(accumulate), i(d) });
    }

    pub fn embed(self: *const Engine, ids: u64, dest: u64, t: usize, batched: bool) !void {
        const w = &self.w;
        const cfg = &self.cfg;
        if (w.token_embd_scales != 0) {
            return self.gpu.launch(.ink_embed_split, u(t), 256, &.{ p(w.token_embd), p(w.token_embd_scales), p(ids), p(w.token_embd_norm), p(dest), i(cfg.n_embd), f(cfg.rms_eps) });
        }
        if (w.token_embd_fmt == 8) {
            return self.gpu.launch(if (batched) .ink_embed_b else .ink_embed, u(t), 256, &.{ p(w.token_embd), p(ids), p(w.token_embd_norm), p(dest), i(cfg.n_embd), f(cfg.rms_eps) });
        }
        return self.gpu.launch(.ink_embed_gen, u(t), 256, &.{ p(w.token_embd), i(w.token_embd_fmt), p(ids), p(w.token_embd_norm), p(dest), i(cfg.n_embd), f(cfg.rms_eps) });
    }

    fn enqueueStep(self: *const Engine, capture: ?Capture, splits: u32, prof: anytype) !void {
        const cfg = &self.cfg;
        const a = &self.act;
        const d = cfg.n_embd;
        const kvw = cfg.n_head_kv * cfg.head_dim;
        const qd = cfg.n_head * cfg.head_dim;
        const nr = cfg.n_head * cfg.n_rel;
        const nkc = cfg.n_head_kv * cfg.n_conv;
        const q = a.qrg.ptr();
        const rel = a.qrg.sliceOffset(qd * F32);
        const gate = a.qrg.sliceOffset((qd + nr) * F32);
        const sink = a.sink.ptr();
        const dynk = a.sink.sliceOffset(cfg.n_head * F32);
        const dynv = a.sink.sliceOffset((cfg.n_head + nkc) * F32);
        const n = [3]u64{ a.nrm.ptr(), a.nrm.sliceOffset(d * F32), a.nrm.sliceOffset(2 * d * F32) };
        const x = a.x.ptr();
        const fq = a.fq.at(0);
        const oq, const od = a.attq.at(0);
        try profile.mark(prof, .start);
        try self.embed(a.step.ptr(), x, 1, false);
        try profile.mark(prof, .embed);

        var history: BlockStates = .{};
        for (self.schedule) |pass| {
            const lw = self.w.layers[pass.phys];
            const slot = self.slots[pass.slot];
            if (pass.phys == cfg.core_start) try history.enter(self.gpu, pass.pass, x, a.xp.ptr(), a.xprev.ptr(), d * F32, true);
            const conv_k = slot.conv.ptr();
            const conv_v = slot.conv.sliceOffset(3 * kvw * F32);
            const conv_attn = slot.conv.sliceOffset(6 * kvw * F32);
            const conv_ffn = slot.conv.sliceOffset((6 * kvw + 3 * d) * F32);
            const looped = pass.pass > 0;
            if (looped) {
                var st = history.bank;
                try st.append(a.xprev.ptr());
                try self.mix(st.slice(), lw.lp.?.msg_query, 4, a.msg.ptr(), 0, @splat(0), .{ 0, 0 }, 1);
            }
            const boundary = pass.phys % cfg.attn_res_block == 0;
            const inp_copy = if (boundary) a.blocks.sliceOffset(history.pushed * d * F32) else 0;
            if (boundary) {
                history.pushed += 1;
                try copyResidual(self.gpu, inp_copy, x, d * F32, true);
            }

            const norms = if (lw.is_swa) [3]u64{ lw.attn_norm, lw.attn_norm, lw.attn_norm } else [3]u64{ lw.q_norm, lw.k_norm, lw.v_norm };
            const nqry: usize = if (lw.is_swa) 1 else 3;
            const shared = lw.is_swa and !looped;
            var states = history.blocks;
            try states.append(x);
            var items: [3]Norm = undefined;
            if (!looped and lw.attn_res_query != 0) {
                const nw = [4]u64{ norms[0], if (lw.is_swa) 0 else norms[1], if (lw.is_swa) 0 else norms[2], 0 };
                try self.mix(states.slice(), lw.attn_res_query, nqry, a.a.ptr(), a.nrm.ptr(), nw, a.nq.at(0), 1);
            } else {
                if (looped) {
                    try self.mix(states.slice(), lw.attn_res_query, nqry, a.a.ptr(), 0, @splat(0), .{ 0, 0 }, 1);
                    var ctl: [3]Control = undefined;
                    for (&ctl, 0..) |*item, j| item.* = .{ j, a.a.sliceOffset(if (lw.is_swa) 0 else j * d * F32), a.msg.sliceOffset(j * d * F32), a.c.sliceOffset(j * d * F32) };
                    try self.controls(lw.lp.?, &ctl);
                }
                const count = if (looped) 3 else nqry;
                for (items[0..count], 0..) |*item, j| item.* = .{ if (looped) a.c.sliceOffset(j * d * F32) else x, norms[j], n[j], a.nq.at(j * d) };
                try self.norm(items[0..count], 1, cfg.rms_eps);
            }

            const ik: usize = if (shared) 0 else 1;
            const iv: usize = if (shared) 0 else 2;
            var segs: [5]Projection = undefined;
            try self.mv(self.qkvSegs(lw, a.nq.at(0), a.nq.at(ik * d), a.nq.at(iv * d), q, a.kraw.ptr(), a.vraw.ptr(), &segs), d);
            const sink_rows = cfg.n_head + if (lw.is_swa) @as(usize, 0) else 2 * nkc;
            try self.gpu.launch(.ink_mv_bf16, u(sink_rows), 288, &.{.{ .MvB = self.sinkSegs(lw, .{ n[0], n[ik], n[iv] }, sink) }});

            try profile.mark(prof, .mix_norm_qkv);
            const kb, const vb = self.kvBits(lw.is_swa);
            try self.gpu.launch(.ink_attn_prep2, 64, 128, &.{
                p(q),            p(a.kraw.ptr()),        p(a.vraw.ptr()),        p(rel),         p(lw.q_clip),                  p(lw.rel_clip),
                p(lw.k_conv),    p(lw.v_conv),           p(conv_k),              p(conv_v),      p(if (lw.is_swa) 0 else dynk), p(if (lw.is_swa) 0 else dynv),
                p(a.step.ptr()), p(slot.k.ptr()),        p(slot.v.ptr()),        i(slot.kv_cap), i(!lw.is_swa),                 f(cfg.qk_clip),
                f(cfg.rel_clip), f(cfg.log_scale_floor), f(cfg.log_scale_alpha), f(cfg.rms_eps), i(kb),                         i(vb),
                i(slot.kv_fmt),
            });
            try profile.mark(prof, .kv_write);
            const attn_kernel: cuda.Kernel = if (std.mem.eql(u8, self.env.get("INKLING_ATTN") orelse "", "split")) .ink_attn_split else .ink_attn_mma;
            try self.gpu.launch2D(attn_kernel, .{ u(cfg.n_head_kv), if (lw.is_swa) @min(splits, ceil(cfg.n_swa, 64)) else splits }, 128, &.{
                p(q),            p(rel),         p(sink),                            p(slot.k.ptr()),   p(slot.v.ptr()),      p(lw.rel_bias),      p(gate),        p(a.att.ptr()), p(oq),          p(od),
                p(a.step.ptr()), i(slot.kv_cap), i(if (lw.is_swa) cfg.n_swa else 0), i(cfg.rel_extent), p(a.attn_part.ptr()), p(a.attn_cnt.ptr()), i(2 * qd + nr), i(0),           i(slot.kv_fmt), p(0),
                p(0),            p(0),
            });
            try profile.mark(prof, if (lw.is_swa) .attn_sliding else .attn_full);
            try self.mv(&.{.{ .w = lw.wo, .x = .{ oq, od }, .y = a.proj.ptr(), .n = d, .ldy = d }}, qd);
            try profile.mark(prof, .o_proj);
            if (boundary) try history.blocks.append(inp_copy);
            try self.convRes(a.proj.ptr(), lw.attn_post_conv, conv_attn, x, if (capture != null) a.attn_out.ptr() else 0, !boundary);

            try profile.mark(prof, .conv_res);
            states = history.blocks;
            try states.append(x);
            if (looped) {
                try self.mix(states.slice(), lw.ffn_res_query, 1, a.f.ptr(), 0, @splat(0), .{ 0, 0 }, 1);
                try self.controls(lw.lp.?, &.{.{ 3, a.f.ptr(), a.msg.sliceOffset(3 * d * F32), a.f2.ptr() }});
                try self.norm(&.{.{ a.f2.ptr(), lw.ffn_norm, a.fnorm.ptr(), fq }}, 1, cfg.rms_eps);
            } else {
                try self.mix(states.slice(), lw.ffn_res_query, 1, a.f.ptr(), a.fnorm.ptr(), .{ lw.ffn_norm, 0, 0, 0 }, fq, 1);
            }
            try profile.mark(prof, .mix_norm_qkv);
            const k = self.top_k;
            try self.gpu.launch(.ink_router4, u(cfg.n_expert), 192, &.{
                p(a.fnorm.ptr()),   p(lw.router), p(lw.probs_bias), p(a.rlog.ptr()), p(a.sel.ptr()),              p(a.wts.ptr()),
                p(a.counter.ptr()), i(d),         i(cfg.n_expert),  i(k),            f(cfg.expert_weights_scale),
            });
            try profile.mark(prof, .router);
            if (lw.gate_up.fmt == .q3_3090) {
                const hq = a.hq.at(0);
                if (self.moe_3090_blocks != 0) {
                    try self.gpu.launch(.ink_moe8_q3_3090, self.moe_3090_blocks, 256, &.{
                        lw.gate_up.planes(), lw.down.planes(), .{ .Planes = fq }, p(a.sel.ptr()),   p(a.wts.ptr()),          .{ .Planes = hq }, p(a.proj.ptr()),
                        i(d),                i(cfg.n_ff_exp),  i(d),              f(cfg.situ_beta), f(cfg.situ_linear_beta), i(k),
                    });
                    try profile.markKernel(prof, .moe_compute, .ink_moe8_q3_3090);
                } else {
                    try self.gpu.launch2D(.ink_moe_gate_up_q3_3090, .{ ceil(cfg.n_ff_exp, 64), u(k) }, 256, &.{
                        lw.gate_up.planes(), .{ .Planes = fq }, p(a.sel.ptr()), .{ .Planes = hq }, i(d), i(cfg.n_ff_exp), f(cfg.situ_beta), f(cfg.situ_linear_beta),
                    });
                    try profile.markKernel(prof, .moe_compute, .ink_moe_gate_up_q3_3090);
                    try self.gpu.launch(.ink_moe_down_q3_3090, ceil(d, 8), 256, &.{
                        lw.down.planes(), .{ .Planes = hq }, p(a.sel.ptr()), p(a.wts.ptr()), p(a.proj.ptr()), i(cfg.n_ff_exp), i(d), i(k),
                    });
                    try profile.markKernel(prof, .moe_compute, .ink_moe_down_q3_3090);
                }
                try self.convRes(a.proj.ptr(), lw.ffn_post_conv, conv_ffn, x, if (capture != null) a.ffn_out.ptr() else 0, true);
                try profile.mark(prof, .conv_res);
            } else if (k == 8 and self.moe_ad_blocks != 0 and weights.ExpertFmt.adPair(lw.gate_up.fmt, lw.down.fmt)) {
                try self.gpu.launch(.ink_moe8_ad, self.moe_ad_blocks, 256, &.{
                    lw.gate_up.kernel(), lw.down.kernel(), p(fq[0]),                p(fq[1]),    p(a.sel.ptr()), p(a.wts.ptr()),
                    p(a.hq.q.ptr()),     p(a.hq.d.ptr()),  p(lw.ffn_post_conv),     p(conv_ffn), p(x),           p(if (capture != null) a.ffn_out.ptr() else 0),
                    p(a.bar.ptr()),      f(cfg.situ_beta), f(cfg.situ_linear_beta),
                });
                try profile.markKernel(prof, .moe_compute, .ink_moe8_ad);
            } else if (k == 8 and self.moe_blocks > 0 and lw.gate_up.fmt.tuned() and lw.down.fmt.tuned()) {
                try self.gpu.launch(.ink_moe8, self.moe_blocks, 256, &.{
                    lw.gate_up.kernel(), lw.down.kernel(),        p(fq[0]),                                                                       p(fq[1]), p(a.sel.ptr()),                                 p(a.wts.ptr()),
                    p(a.part.ptr()),     p(lw.ffn_post_conv),     p(conv_ffn),                                                                    p(x),     p(if (capture != null) a.ffn_out.ptr() else 0), p(a.bar.ptr()),
                    f(cfg.situ_beta),    f(cfg.situ_linear_beta), p(if (self.moe_tl) |b| b.sliceOffset(pass.slot * self.moe_blocks * 64) else 0),
                });
                try profile.markKernel(prof, .moe_compute, .ink_moe8);
            } else {
                const gu_name, const gu_threads = lw.gate_up.fmt.gateUpKernel();
                try self.gpu.launch2D(gu_name, .{ u(cfg.n_ff_exp / 16), u(k) }, gu_threads, &.{
                    lw.gate_up.kernel(), p(fq[0]),                p(fq[1]), p(a.sel.ptr()), p(a.hq.q.ptr()), p(a.hq.d.ptr()),
                    f(cfg.situ_beta),    f(cfg.situ_linear_beta),
                });
                try profile.markKernel(prof, .moe_compute, gu_name);
                const down_name = lw.down.fmt.downKernel();
                try self.gpu.launch(down_name, u(d / 8), 256, &.{
                    lw.down.kernel(),    p(a.hq.q.ptr()), p(a.hq.d.ptr()), p(a.sel.ptr()),                                 p(a.wts.ptr()),
                    p(lw.ffn_post_conv), p(conv_ffn),     p(x),            p(if (capture != null) a.ffn_out.ptr() else 0), i(k),
                });
                try profile.markKernel(prof, .moe_compute, down_name);
            }
            if (capture) |cb| try cb.call(cb.context, pass.slot, self);
        }
        try history.blocks.append(x);
        try self.mix(history.blocks.slice(), self.w.output_res_query, 1, a.f.ptr(), a.fnorm.ptr(), .{ self.w.output_norm, 0, 0, 0 }, fq, 1);
        try self.mv(&.{.{ .w = self.w.output, .x = fq, .y = a.logits.ptr(), .n = cfg.n_vocab, .ldy = cfg.n_vocab }}, d);
        const nv = cfg.n_vocab_unpadded;
        try self.gpu.launch(.ink_softcap, ceil(nv, 256), 256, &.{ p(a.logits.ptr()), i(nv), f(cfg.final_softcap) });
        try profile.mark(prof, .lm_head);
    }

    fn enqueueTail(self: *const Engine, tail: Tail) !void {
        const a = &self.act;
        switch (tail) {
            .none => {},
            .prefill => try self.gpu.launch(.ink_advance_prompt, 1, 32, &.{ p(a.step.ptr()), p(a.prompt.ptr()) }),
            .sample, .sample_shallow => {
                const nv = self.cfg.n_vocab_unpadded;
                try self.gpu.launch(.ink_apply_mask, ceil(nv, 1024), 1024, &.{ p(a.logits.ptr()), i(nv), p(a.mask_on.ptr()), p(a.mask.ptr()) });
                try self.gpu.launch(.ink_sample, 1, 1024, &.{ p(a.logits.ptr()), i(nv), p(a.sparams.ptr()), p(a.step.ptr()), p(self.hist.devPtr()), p(a.pen_ring.ptr()) });
            },
        }
    }

    fn captureGraph(self: *const Engine, tail: Tail, prof: anytype) !cuda.Graph {
        try self.gpu.sync();
        const stream = self.gpu.stream;
        try cuda.Graph.beginCapture(stream);
        const result = result: {
            self.enqueueStep(null, if (tail == .sample_shallow) SHALLOW_SPLITS else self.attn_splits, prof) catch |err| break :result err;
            self.enqueueTail(tail) catch |err| break :result err;
            if (tail == .sample or tail == .sample_shallow) profile.mark(prof, .sample) catch |err| break :result err;
            break :result {};
        };
        var graph = cuda.Graph.endCaptureInstantiate(stream) catch |err| {
            try result;
            return err;
        };
        errdefer graph.deinit();
        try result;
        return graph;
    }

    fn launchGraph(self: *Engine, tail: Tail) !void {
        const cache = &self.graphs[@backingInt(tail)];
        if (cache.* == null) cache.* = try self.captureGraph(tail, null);
        try cache.*.?.launch(self.gpu.stream);
    }

    pub fn profileDecode(self: *Engine, token: u32, depth: usize, steps: usize, prof: *profile.Timeline) !f64 {
        const stream = self.gpu.stream;
        try self.write(self.act.sparams.ptr(), std.mem.asBytes(&Sampling.greedy()));
        const cursor = [4]u32{ token, u(depth), 0, 0 };
        const tail = Tail.sampling(depth + steps);
        try self.snapshot(true);
        try self.write(self.act.step.ptr(), std.mem.asBytes(&cursor));
        for (0..@min(steps, 4)) |_| try self.launchGraph(tail);
        try self.snapshot(false);

        var start = try self.gpu.createTimingEvent();
        defer start.deinit();
        var end = try self.gpu.createTimingEvent();
        defer end.deinit();
        try self.write(self.act.step.ptr(), std.mem.asBytes(&cursor));
        try start.record(stream);
        for (0..steps) |_| try self.launchGraph(tail);
        try end.record(stream);
        try end.sync();
        const ms = try start.elapsedMs(end);

        try self.snapshot(false);
        try self.write(self.act.step.ptr(), std.mem.asBytes(&cursor));
        var graph = try self.captureGraph(tail, prof);
        defer graph.deinit();
        for (0..steps) |_| {
            try graph.launch(stream);
            try prof.collect();
        }
        try self.snapshot(false);
        return @as(f64, ms) / @as(f64, @floatFromInt(steps));
    }

    pub fn snapshot(self: *const Engine, save: bool) !void {
        const bytes = self.slots[0].conv.bytes;
        for (self.slots, 0..) |slot, j| {
            const snap = self.act.snap.sliceOffset(j * bytes);
            const conv = slot.conv.ptr();
            try self.gpu.copyD2D(if (save) snap else conv, if (save) conv else snap, bytes);
        }
    }

    fn snapMargin(self: *const Engine) usize {
        var margin: usize = std.math.maxInt(usize);
        for (self.slots) |slot| {
            if (slot.kv_cap < self.n_ctx and slot.kv_cap > self.cfg.n_swa) margin = @min(margin, slot.kv_cap - self.cfg.n_swa);
        }
        return margin;
    }

    pub fn preparePrompt(self: *Engine, prompt: []const u32) !usize {
        try self.checkInput(prompt, 0);
        return self.preparePromptChecked(prompt);
    }

    fn preparePromptChecked(self: *Engine, prompt: []const u32) !usize {
        const head = prompt[0 .. prompt.len - 1];
        const start: usize = reuse: {
            if (self.tokens.items.len > 0 and std.mem.startsWith(u32, head, self.tokens.items)) break :reuse self.tokens.items.len;
            const saved = self.snap_tokens.items;
            if (saved.len > 0 and std.mem.startsWith(u32, head, saved) and self.tokens.items.len - saved.len <= self.snapMargin()) {
                try self.snapshot(false);
                break :reuse saved.len;
            }
            try self.reset();
            break :reuse 0;
        };
        const allocator = self.gpu.allocator;
        try self.tokens.ensureTotalCapacity(allocator, head.len);
        try self.snap_tokens.ensureTotalCapacity(allocator, head.len);
        try prefill.run(self, head[start..], start, null, null);
        try self.snapshot(true);
        self.tokens.clearRetainingCapacity();
        self.tokens.appendSliceAssumeCapacity(head);
        self.snap_tokens.clearRetainingCapacity();
        self.snap_tokens.appendSliceAssumeCapacity(head);
        return start;
    }

    pub fn setDraft(self: *Engine, dir: []const u8, options: dflash2.Options) !void {
        try options.validate();
        if (self.env.contains("INKLING_NO_PREFILL")) return error.DraftNeedsPrefill;
        if (self.draft) |*draft| {
            if (std.meta.eql(draft.options, options)) return;
            if (draft.graph) |*graph| graph.deinit();
            draft.graph = null;
            if (draft.timeline) |*timeline| timeline.deinit();
            draft.timeline = null;
            draft.options = options;
        } else {
            self.draft = try dflash2.Draft.load(self, dir, options);
            try self.reset();
        }
    }

    fn enqueueDraft(self: *const Engine, draft: *const dflash2.Draft, prof: anytype) !void {
        try profile.mark(prof, .start);
        try self.gpu.copyD2D(self.pre.step.ptr(), draft.state, 4 * F32);
        try draft.forward(self, prof);
        try prefill.enqueueChunk(self, draft.options.rows(), prof, true);
        try draft.finish(self, self.act.sparams.ptr(), self.act.pen_ring.ptr(), prof);
    }

    fn generateDraft(self: *Engine, prompt: []const u32, out: []u32, callback: ?TokenCallback) !usize {
        const draft = &self.draft.?;
        try self.write(draft.state, std.mem.asBytes(&[4]u32{ prompt[prompt.len - 1], u(prompt.len - 1), 0, u(out.len) }));
        @memset(draft.report.asMutSlice(), 0);
        const stream = self.gpu.stream;
        try self.gpu.sync();
        if (draft.graph == null) {
            if (draft.options.profile_tree) draft.timeline = .{ .gpu = self.gpu, .capture = true };
            try cuda.Graph.beginCapture(stream);
            const result = if (draft.timeline) |*timeline| self.enqueueDraft(draft, timeline) else self.enqueueDraft(draft, null);
            var graph = cuda.Graph.endCaptureInstantiate(stream) catch |err| {
                try result;
                return err;
            };
            errdefer graph.deinit();
            try result;
            draft.graph = graph;
        }
        var event = try self.gpu.createEvent();
        defer event.deinit();
        var read: usize = 0;
        const start: std.Io.Timestamp = .now(self.gpu.io, .awake);
        while (read < out.len) {
            try draft.graph.?.launch(stream);
            try event.record(stream);
            try event.sync();
            const ready: usize = @intCast(draft.report.readVolatileI32(0));
            while (read < ready) {
                const token: u32 = @intCast(self.hist.readVolatileI32(read));
                out[read] = token;
                read += 1;
                if (callback) |cb| {
                    if (!try cb.call(cb.context, token)) break;
                }
            } else if (read < out.len) continue;
            break;
        }
        const passes: usize = @intCast(draft.report.readVolatileI32(1));
        const produced: usize = @intCast(draft.report.readVolatileI32(0));
        self.draft_stats = .{
            .passes = passes,
            .accepted = produced - passes,
            .top = .{ @intCast(draft.report.readVolatileI32(2)), @intCast(draft.report.readVolatileI32(3)), @intCast(draft.report.readVolatileI32(4)) },
            .seconds = @as(f64, @floatFromInt(start.durationTo(.now(self.gpu.io, .awake)).nanoseconds)) / std.time.ns_per_s,
        };
        if (draft.timeline) |*timeline| {
            timeline.ms = .initFill(0);
            try timeline.collect();
        }
        self.tokens.clearRetainingCapacity();
        self.tokens.appendSliceAssumeCapacity(prompt);
        for (0..produced - 1) |j| self.tokens.appendAssumeCapacity(@intCast(self.hist.readVolatileI32(j)));
        return read;
    }

    pub fn generate(self: *Engine, prompt: []const u32, max_new: usize, sampling: *const Sampling, callback: ?TokenCallback) ![]u32 {
        return (try self.generateEx(prompt, max_new, sampling, callback))[0];
    }

    pub fn generateEx(self: *Engine, prompt: []const u32, max_new: usize, sampling: *const Sampling, callback: ?TokenCallback) !struct { []u32, usize } {
        try self.checkInput(prompt, 0);
        if (max_new == 0 or max_new > self.n_ctx - prompt.len) return error.InvalidGenerationLength;
        if (!self.use_graph) return error.GenerationNeedsCudaGraph;
        const allocator = self.gpu.allocator;
        const out = try allocator.alloc(u32, max_new);
        errdefer allocator.free(out);
        errdefer {
            self.gpu.sync() catch {};
            self.tokens.clearRetainingCapacity();
            self.snap_tokens.clearRetainingCapacity();
        }

        const a = &self.act;
        try self.write(a.sparams.ptr(), std.mem.asBytes(sampling));
        if (sampling.last_n > 0) {
            var ring: [PEN_RING]i32 = @splat(-1);
            for (prompt.len -| PEN_RING..prompt.len) |j| ring[j % PEN_RING] = @intCast(prompt[j]);
            try self.write(a.pen_ring.ptr(), std.mem.asBytes(&ring));
        }
        const n = prompt.len;
        const reused = if (self.env.contains("INKLING_NO_PREFILL")) reuse: {
            try self.reset();
            try self.write(a.prompt.ptr(), std.mem.sliceAsBytes(prompt));
            try self.write(a.step.ptr(), std.mem.asBytes(&[4]u32{ prompt[0], 0, 0, 0 }));
            for (1..n) |_| try self.launchGraph(.prefill);
            break :reuse 0;
        } else try self.preparePromptChecked(prompt);

        try self.tokens.ensureTotalCapacity(allocator, n + max_new - 1);
        if (self.draft != null) {
            const read = try self.generateDraft(prompt, out, callback);
            return .{ if (read == max_new) out else try allocator.realloc(out, read), reused };
        }
        try self.write(a.step.ptr(), std.mem.asBytes(&[4]u32{ prompt[n - 1], u(n - 1), 0, 0 }));
        var events: [LOOKAHEAD]cuda.Event = undefined;
        var count: usize = 0;
        defer for (events[0..count]) |*event| event.deinit();
        for (events[0..@min(LOOKAHEAD, max_new)]) |*event| {
            event.* = try self.gpu.createEvent();
            count += 1;
        }
        const tail = Tail.sampling(n + max_new - 1);
        var launched: usize = 0;
        var read: usize = 0;
        while (read < max_new) {
            while (launched < max_new and launched - read < LOOKAHEAD) : (launched += 1) {
                try self.launchGraph(tail);
                try events[launched % LOOKAHEAD].record(self.gpu.stream);
            }
            try events[read % LOOKAHEAD].sync();
            const token: u32 = @intCast(self.hist.readVolatileI32(read));
            out[read] = token;
            read += 1;
            if (callback) |cb| {
                if (!try cb.call(cb.context, token)) break;
            }
        }
        try self.gpu.sync();
        self.tokens.clearRetainingCapacity();
        self.tokens.appendSliceAssumeCapacity(prompt);
        for (0..launched - 1) |j| self.tokens.appendAssumeCapacity(@intCast(self.hist.readVolatileI32(j)));
        return .{ if (read == max_new) out else try allocator.realloc(out, read), reused };
    }

    pub fn checkInput(self: *const Engine, tokens: []const u32, pos: usize) !void {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (pos >= self.n_ctx or tokens.len > self.n_ctx - pos) return error.ContextExceeded;
        for (tokens) |id| {
            if (id >= self.cfg.n_vocab) return error.InvalidToken;
        }
    }

    fn run(self: *Engine, token: u32, pos: usize, capture: ?Capture) !void {
        try self.checkInput(&.{token}, pos);
        self.tokens.clearRetainingCapacity();
        self.snap_tokens.clearRetainingCapacity();
        try self.write(self.act.step.ptr(), std.mem.asBytes(&[4]u32{ token, u(pos), 0, 0 }));
        if (capture != null or !self.use_graph) try self.enqueueStep(capture, self.attn_splits, null) else try self.launchGraph(.none);
    }

    pub fn step(self: *Engine, token: u32, pos: usize, capture: ?Capture) ![]f32 {
        try self.run(token, pos, capture);
        return self.gpu.readF32(self.act.logits.ptr(), self.cfg.n_vocab_unpadded);
    }

    pub fn stepGreedy(self: *Engine, token: u32, pos: usize) !u32 {
        try self.run(token, pos, null);
        try self.gpu.launch(.ink_argmax, 1, 1024, &.{ p(self.act.logits.ptr()), i(self.cfg.n_vocab_unpadded), p(self.act.sel.ptr()) });
        const result = try self.gpu.readI32(self.act.sel.ptr(), 1);
        defer self.gpu.allocator.free(result);
        return @intCast(result[0]);
    }

    pub const prefillFresh = prefill.fresh;
    pub const prefillLogits = prefill.logits;
    pub const prefillEach = prefill.each;
};
