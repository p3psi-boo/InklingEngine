const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const abi = cuda.abi;
const weights = @import("weights.zig");
const prefill = @import("prefill.zig");
const dflash2 = @import("dflash2.zig");
const profile = @import("profile.zig");
const lora = @import("lora.zig");
const vision_mod = @import("vision.zig");
const dspark = @import("dspark.zig");
const offload = @import("offload.zig");
const cpu_moe = @import("cpu_moe.zig");
const parallel = @import("parallel.zig");
const ram_cache = @import("ram_cache.zig");

const Allocator = std.mem.Allocator;
const Env = std.process.Environ.Map;
const F32 = @sizeOf(f32);
pub const PEN_RING = 1024;
const LOOKAHEAD: usize = 3;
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

pub const Steer = struct {
    ctx: ?*anyopaque = null,
    mask: ?*const fn (?*anyopaque, []u32) anyerror!bool = null,
    exact: ?*const fn (?*anyopaque) bool = null,
    continuing: bool = false,
};

pub const TokenFn = *const fn (?*anyopaque, u32) anyerror!bool;

const SteeredCallback = struct {
    ctx: ?*anyopaque,
    cb: TokenFn,

    fn call(context: *anyopaque, token: u32) anyerror!bool {
        const self: *const SteeredCallback = @ptrCast(@alignCast(context));
        return self.cb(self.ctx, token);
    }
};
pub const EMBED_TOKEN_BASE: u32 = 0x8000_0000;
pub const ImagePlacement = struct { pos: usize, embed: vision_mod.ImageEmbed };

pub const LoadOptions = struct {
    n_streams: usize = 1,
    lora_path: ?[]const u8 = null,
    offload: offload.OffloadMode = .off,
};

pub const Generation = struct { []u32, usize };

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

pub const Slot = struct {
    k: cuda.DevBuf,
    v: cuda.DevBuf,
    conv: cuda.DevBuf,
    kv_cap: usize,
    kv_fmt: i32,

    pub fn stream(self: Slot, index: usize, n: usize) Slot {
        var view = self;
        inline for (.{ "k", "v", "conv" }) |name| {
            const full = @field(self, name);
            const part = &@field(view, name);
            part.bytes = full.bytes / n;
            part.address = full.sliceOffset(index * part.bytes);
        }
        return view;
    }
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

    fn init(b: *Buffers, cfg: *const core.Config, n_ctx: usize, conv_floats: usize, n_streams: usize) !Act {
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
            .mask = try b.floats(ceil(cfg.n_vocab_unpadded, 32)),
            .snap = try b.floats(n_streams * cfg.nSlots() * conv_floats),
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

pub const StreamState = struct {
    tokens: std.ArrayList(u64) = .empty,
    snap_tokens: std.ArrayList(u64) = .empty,
    graphs: [std.enums.values(Tail).len]?cuda.Graph = @splat(null),
    scope: u64 = 0,
    requested_scope: u64 = 0,
    has_images: bool = false,
    prompt_draft: ram_cache.DraftKind = .none,
    turn_draft: ram_cache.DraftKind = .none,
    last_used: u64 = 0,
    eager_prompt_saved_id: ?u64 = null,

    pub fn invalidate(self: *StreamState) void {
        self.tokens.clearRetainingCapacity();
        self.snap_tokens.clearRetainingCapacity();
        self.has_images = false;
        self.prompt_draft = .none;
        self.turn_draft = .none;
        self.eager_prompt_saved_id = null;
    }

    fn deinit(self: *StreamState, allocator: Allocator) void {
        for (&self.graphs) |*entry| if (entry.*) |*graph| graph.deinit();
        self.tokens.deinit(allocator);
        self.snap_tokens.deinit(allocator);
    }
};

pub const CpuOffload = struct {
    moe: *cpu_moe.CpuMoe,
    exchange: cuda.HostMapped,
    callbacks: []cpu_moe.HostCb,
    groups: [2]cuda.DevBuf,
    ready: [2]cuda.Event,
    consumed: [2]cuda.Event,
    host_bytes: usize,
    n_layers: usize,

    fn init(b: *Buffers, cfg: *const core.Config, w: *const weights.Weights, plan: offload.Plan, env: *const Env, top_k: u4) !CpuOffload {
        const gpu = b.gpu;
        const allocator = gpu.allocator;
        const moe = try cpu_moe.CpuMoe.init(allocator, w.cpu_layers.?, .{
            .features = cfg.n_ff_exp,
            .beta = cfg.situ_beta,
            .linear_beta = cfg.situ_linear_beta,
            .top_k = top_k,
            .threads = envInt(usize, env, "INKLING_CPU_THREADS", cpu_moe.defaultThreads()),
        });
        errdefer moe.deinit();
        var exchange = try gpu.allocHostMapped(@sizeOf(cpu_moe.MoeIo));
        errdefer exchange.deinit();
        const callbacks = try allocator.alloc(cpu_moe.HostCb, cfg.n_phys);
        errdefer allocator.free(callbacks);
        for (callbacks, 0..) |*cb, phys| cb.* = .{ .moe = moe, .io = @ptrCast(exchange.host), .layer = phys };

        const groups = [2]cuda.DevBuf{ try b.alloc(plan.group_bytes), try b.alloc(plan.group_bytes) };
        var events: [4]cuda.Event = undefined;
        var created: usize = 0;
        errdefer for (events[0..created]) |*event| event.deinit();
        for (&events) |*event| {
            event.* = try gpu.createEvent();
            created += 1;
        }
        return .{
            .moe = moe,
            .exchange = exchange,
            .callbacks = callbacks,
            .groups = groups,
            .ready = events[0..2].*,
            .consumed = events[2..4].*,
            .host_bytes = plan.host_bytes,
            .n_layers = plan.nCpu(),
        };
    }

    fn deinit(self: *CpuOffload, allocator: Allocator) void {
        for (&self.ready) |*event| event.deinit();
        for (&self.consumed) |*event| event.deinit();
        allocator.free(self.callbacks);
        self.moe.deinit();
        self.exchange.deinit();
    }
};

const DSparkRuntime = struct {
    model: dspark.DSpark,
    history: cuda.DevBuf,
    steps: cuda.DevBuf,
    ring: cuda.DevBuf,
    picks: cuda.HostMapped,
    width: usize = 3,
    graphs: [dspark.MAX_DRAFT + 1]?cuda.Graph = @splat(null),

    fn init(e: *const Engine, path: []const u8) !DSparkRuntime {
        const gpu = e.gpu;
        var model = try dspark.DSpark.load(e, path);
        errdefer model.deinit();
        var history = try gpu.allocUninit(e.slots.len * (dspark.MAX_DRAFT + 1) * (2 * e.cfg.n_head_kv * e.cfg.head_dim + 2 * e.cfg.n_embd) * F32);
        errdefer history.deinit();
        var steps = try gpu.allocUninit((dspark.MAX_DRAFT + 1) * 4 * F32);
        errdefer steps.deinit();
        var ring = try gpu.allocUninit(PEN_RING * F32);
        errdefer ring.deinit();
        return .{ .model = model, .history = history, .steps = steps, .ring = ring, .picks = try gpu.allocHostMapped(dspark.MAX_DRAFT * F32) };
    }

    fn deinit(self: *DSparkRuntime) void {
        for (&self.graphs) |*entry| if (entry.*) |*graph| graph.deinit();
        self.picks.deinit();
        self.ring.deinit();
        self.steps.deinit();
        self.history.deinit();
        self.model.deinit();
    }
};

fn envInt(comptime T: type, env: *const Env, name: []const u8, fallback: T) T {
    return std.fmt.parseInt(T, env.get(name) orelse return fallback, 10) catch fallback;
}

pub const Engine = struct {
    gpu: *cuda.Gpu,
    cfg: core.Config,
    w: weights.Weights,
    env: *const Env,
    schedule: []core.Pass,
    slots: []Slot,
    slot_bufs: []Slot,
    streams: []StreamState,
    stream: usize = 0,
    par: parallel.Buffers,
    cpu: ?CpuOffload,
    vision_model: ?vision_mod.Vision = null,
    ds: ?DSparkRuntime = null,
    draft_ready: bool = false,
    ram_cache: ?ram_cache.Pool = null,
    cache_generation: u64 = 1,
    last_cache_telemetry: ram_cache.Telemetry = .{},
    stream_clock: u64 = 0,
    n_ctx: usize,
    bufs: Buffers,
    act: Act,
    hist: cuda.HostMapped,
    draft: ?dflash2.Draft = null,
    draft_stats: ?DraftStats = null,
    pre: prefill.PrefillBufs,
    use_graph: bool,
    moe_blocks: u32,
    moe_ad_blocks: u32,
    moe_3090_blocks: u32,
    top_k: u4,
    attn_splits: u32,
    moe_tl: ?cuda.DevBuf,
    moe_b_tl: ?cuda.DevBuf,

    pub fn load(allocator: Allocator, io: std.Io, model: []const u8, context: usize, kv: KvPair, env: *const Env, top_k: u4, options: LoadOptions) !Engine {
        const n_streams = options.n_streams;
        if (n_streams == 0 or n_streams > parallel.MAX_STREAMS) return error.InvalidStreamCount;
        if (top_k == 0 or top_k > 8) return error.InvalidExpertCount;
        const n_ctx = context / n_streams;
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

        var adapter = if (options.lora_path) |path| try lora.Lora.open(allocator, io, path, .{ .base = gguf, .n_phys = cfg.n_phys }) else null;
        defer if (adapter) |*a| a.deinit();

        const schedule = try cfg.schedule(allocator);
        errdefer allocator.free(schedule);
        const gpu = try cuda.Gpu.init(allocator, io, 0, core.fatbin, true);
        errdefer gpu.deinit();
        var bufs: Buffers = .{ .gpu = gpu };
        errdefer bufs.deinit();

        const slots = try allocator.alloc(Slot, schedule.len);
        errdefer allocator.free(slots);
        const slot_bufs = try allocator.alloc(Slot, schedule.len);
        errdefer allocator.free(slot_bufs);
        const streams = try allocator.alloc(StreamState, n_streams);
        errdefer allocator.free(streams);
        @memset(streams, .{});
        const swa_cap = @min(cfg.n_swa + prefill.PREFILL_CHUNK, n_ctx);
        const swa_stride = cfg.n_head_kv * KvType.f16.headBytes();
        const conv_floats = 3 * (2 * cfg.n_head_kv * cfg.head_dim + 2 * cfg.n_embd);
        var need = kvBytesPerToken(&cfg, kv.k, kv.v) * n_ctx * n_streams + VRAM_FIXED;
        need += (n_streams - 1) * 2 * slots.len * conv_floats * F32;
        if (adapter) |*a| need += a.bytes() + a.scratchBytes();
        for (schedule) |pass| {
            if (cfg.is_swa[pass.phys]) need += 2 * n_streams * swa_cap * swa_stride;
        }
        if (source.ink_file) |file| {
            need += file.slab.len;
        } else for (gguf.tensors) |t| {
            if (!(weights.embedOnHost(env) and std.mem.eql(u8, t.name, "token_embd.weight"))) need += t.n_bytes;
            if (t.ty == .q4_k and t.dims.len == 3 and !env.contains("INKLING_NO_SPLIT")) need += t.n_bytes / 144 * 4;
        }
        const vram = try gpu.vram();
        const free = try offload.effectiveFreeVram(env, vram.free, vram.total);
        const plan = try offload.plan(allocator, io, env, gguf, &cfg, need, free, VRAM_MARGIN, options.offload);
        defer plan.deinit(allocator);
        if (n_streams > 1 and plan.nCpu() != 0) return error.ParallelNeedsGpuExperts;
        if (!env.contains("INKLING_SKIP_VRAM_CHECK") and free < plan.vram_need + VRAM_MARGIN)
            return error.InsufficientVram;

        var w = try weights.Weights.load(gpu, &source, &cfg, env, plan.on_cpu, if (adapter) |*a| a else null);
        errdefer w.deinit();
        var cpu = if (w.cpu_layers != null) try CpuOffload.init(&bufs, &cfg, &w, plan, env, top_k) else null;
        errdefer if (cpu) |*c| c.deinit(allocator);

        for (schedule) |pass| {
            const swa = cfg.is_swa[pass.phys];
            const cap = if (swa) swa_cap else n_ctx;
            const fk: KvType = if (swa) .f16 else kv.k;
            const fv: KvType = if (swa) .f16 else kv.v;
            slot_bufs[pass.slot] = .{
                .k = try bufs.alloc(n_streams * cap * cfg.n_head_kv * fk.headBytes()),
                .v = try bufs.alloc(n_streams * cap * cfg.n_head_kv * fv.headBytes()),
                .conv = try bufs.floats(n_streams * conv_floats),
                .kv_cap = cap,
                .kv_fmt = @backingInt(fk) | (@as(i32, @backingInt(fv)) << 4),
            };
            slots[pass.slot] = slot_bufs[pass.slot].stream(0, n_streams);
        }
        const act = try Act.init(&bufs, &cfg, n_ctx, conv_floats, n_streams);
        const par = try parallel.Buffers.init(&bufs, &cfg, n_streams);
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
            .slot_bufs = slot_bufs,
            .streams = streams,
            .par = par,
            .cpu = cpu,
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
        self.gpu.copy_stream.?.sync() catch {};
        if (self.ram_cache) |*pool| pool.deinit();
        self.par.deinit();
        for (self.streams) |*stream| stream.deinit(allocator);
        if (self.draft) |*draft| draft.deinit();
        if (self.ds) |*ds| ds.deinit();
        if (self.cpu) |*cpu| cpu.deinit(allocator);
        if (self.vision_model) |*vision_model| vision_model.deinit();
        self.hist.deinit();
        self.bufs.deinit();
        self.w.deinit();
        allocator.free(self.streams);
        allocator.free(self.schedule);
        allocator.free(self.slots);
        allocator.free(self.slot_bufs);
        self.cfg.deinit(allocator);
        self.gpu.deinit();
    }

    pub const nStreams = parallel.nStreams;
    pub const selectStream = parallel.selectStream;
    pub const parBegin = parallel.begin;
    pub const parMask = parallel.mask;
    pub const parReusable = parallel.reusable;
    pub const parRoom = parallel.room;
    pub const parStep = parallel.step;

    pub fn offloadSummary(self: *const Engine) !?[]u8 {
        const cpu = if (self.cpu) |*c| c else return null;
        var line: std.Io.Writer.Allocating = .init(self.gpu.allocator);
        errdefer line.deinit();
        try line.writer.print("CPU offload: {d} of {d} MoE layers, {d:.1} GiB, {d} threads, {s}; layers", .{
            cpu.n_layers, self.cfg.n_phys, @as(f64, @floatFromInt(cpu.host_bytes)) / (1 << 30), cpu.moe.threads(), cpu.moe.simd(),
        });
        for (cpu.moe.layers, 0..) |layer, index| if (layer != null) try line.writer.print(" {d}", .{index});
        return try line.toOwnedSlice();
    }

    pub fn cpuMoeStats(self: *const Engine) ?struct { calls: u64, mean_us: f64 } {
        const cpu = if (self.cpu) |*c| c else return null;
        const calls = cpu.moe.calls.load(.monotonic);
        const nanos: f64 = @floatFromInt(cpu.moe.nanos.load(.monotonic));
        return .{ .calls = calls, .mean_us = nanos / @as(f64, @floatFromInt(@max(1, calls))) / 1000 };
    }

    fn checkCpu(self: *const Engine) !void {
        if (self.cpu) |*cpu| if (cpu.moe.failed.swap(false, .acq_rel)) return error.CpuMoeExecutionFailed;
    }

    pub fn benchCpuMoe(self: *const Engine, layer: usize, iters: usize) !struct { us: f64, gbs: f64, raw_gbs: f64 } {
        const cpu = if (self.cpu) |*c| c else return error.NoCpuOffload;
        const result = try cpu.moe.bench(layer, iters);
        return .{ .us = result.us, .gbs = result.gbs, .raw_gbs = result.raw_gbs };
    }

    pub const CpuMoeComparison = struct { layer: usize, relative_rms: f32, max_abs: f32 };

    pub fn testCpuMoe(self: *const Engine, trials: usize) ![]CpuMoeComparison {
        const cpu = if (self.cpu) |*c| c else return error.NoCpuOffload;
        if (trials == 0) return error.InvalidTrialCount;
        const gpu = self.gpu;
        const cfg = &self.cfg;
        const allocator = gpu.allocator;
        const out = try allocator.alloc(CpuMoeComparison, cpu.n_layers);
        errdefer allocator.free(out);
        var b: Buffers = .{ .gpu = gpu };
        defer b.deinit();
        const d = cfg.n_embd;
        const k = self.top_k;
        const features = cfg.n_ff_exp;
        const hq = try Q8.init(&b, @as(usize, k) * features, 16);
        const conv = (try b.floats(4 * d)).ptr();
        const state = (try b.floats(3 * d)).ptr();
        const result = (try b.floats(d)).ptr();
        const input = (try b.alloc(@offsetOf(cpu_moe.MoeIo, "y"))).ptr();
        var prng = std.Random.DefaultPrng.init(0x9e3779b97f4a7c15);
        const rng = prng.random();
        var index: usize = 0;
        for (cpu.moe.layers, 0..) |layer, j| {
            if (layer == null) continue;
            const lw = self.w.layers[j];
            const gate, const threads = lw.gate_up.fmt.gateUpKernel();
            var diff: f64 = 0;
            var magnitude_sq: f64 = 0;
            var mag: f32 = 0;
            for (0..trials) |_| {
                var io: cpu_moe.MoeIo = std.mem.zeroes(cpu_moe.MoeIo);
                rng.bytes(std.mem.asBytes(&io.xq));
                for (&io.xd) |*scale| scale.* = 0.0001 + rng.float(f32) * 0.01;
                for (io.sel[0..k], io.wts[0..k], 0..) |*choice, *wt, n| {
                    while (true) {
                        choice.* = i(rng.uintLessThan(usize, cfg.n_expert)).I32;
                        if (std.mem.indexOfScalar(i32, io.sel[0..n], choice.*) == null) break;
                    }
                    wt.* = 0.05 + rng.float(f32) * 0.3;
                }
                try self.write(input, std.mem.asBytes(&io)[0..@offsetOf(cpu_moe.MoeIo, "y")]);
                try gpu.memsetZero(result, d * F32);
                try gpu.launch2D(gate, .{ u(features / 16), k }, threads, &.{
                    lw.gate_up.kernel(), p(input),      p(input + @offsetOf(cpu_moe.MoeIo, "xd")), p(input + @offsetOf(cpu_moe.MoeIo, "sel")),
                    p(hq.q.ptr()),       p(hq.d.ptr()), f(cfg.situ_beta),                          f(cfg.situ_linear_beta),
                });
                try gpu.launch(lw.down.fmt.downKernel(), u(d / 8), 256, &.{
                    lw.down.kernel(),                           p(hq.q.ptr()), p(hq.d.ptr()), p(input + @offsetOf(cpu_moe.MoeIo, "sel")),
                    p(input + @offsetOf(cpu_moe.MoeIo, "wts")), p(conv),       p(state),      p(result),
                    p(0),                                       i(k),
                });
                const reference = try gpu.readF32(result, d);
                defer allocator.free(reference);
                try cpu.moe.run(j, &io);
                for (&io.y, reference) |actual, gpu_out| {
                    const expected = gpu_out * @sqrt(@as(f32, 5));
                    const delta: f64 = actual - expected;
                    diff += delta * delta;
                    magnitude_sq += @as(f64, expected) * expected;
                    mag = @max(mag, @abs(expected));
                }
            }
            out[index] = .{ .layer = j, .relative_rms = @floatCast(@sqrt(diff / @max(magnitude_sq, 1e-30))), .max_abs = mag };
            index += 1;
        }
        return out;
    }

    pub fn testGemm(self: *const Engine, layer: usize, rows: usize, reps: usize) !struct { max_error: f32, max_abs: f32, ms: f64 } {
        if (layer >= self.w.layers.len) return error.InvalidLayerIndex;
        if (rows == 0 or rows > prefill.PREFILL_CHUNK or reps == 0) return error.InvalidGemmSize;
        const gpu = self.gpu;
        const cfg = &self.cfg;
        const allocator = gpu.allocator;
        var b: Buffers = .{ .gpu = gpu };
        defer b.deinit();
        const d = cfg.n_embd;
        const kvw = cfg.n_head_kv * cfg.head_dim;
        const qs = 2 * cfg.n_head * cfg.head_dim + cfg.n_head * cfg.n_rel;
        const n = qs + 2 * kvw;
        const input = try Q8.init(&b, rows * d, 32);
        const actual = try b.floats(rows * n);
        const reference = try b.floats(rows * n);
        const q = try allocator.alloc(u8, rows * d);
        defer allocator.free(q);
        const scales = try allocator.alloc(f32, rows * d / 32);
        defer allocator.free(scales);
        var prng = std.Random.DefaultPrng.init(0x2545f4914f6cdd1d);
        const rng = prng.random();
        rng.bytes(q);
        for (scales) |*s| s.* = 0.0001 + rng.float(f32) * 0.01;
        try self.write(input.q.ptr(), q);
        try self.write(input.d.ptr(), std.mem.sliceAsBytes(scales));
        const layer_w = self.w.layers[layer];
        var segs: [5]Projection = undefined;
        const x = input.at(0);
        const projections = self.qkvSegs(layer_w, x, x, x, actual.ptr(), actual.sliceOffset(rows * qs * F32), actual.sliceOffset(rows * (qs + kvw) * F32), &segs);
        for (0..rows) |r| {
            const row = input.at(r * d);
            var mv_segs: [5]Projection = undefined;
            try self.mv(self.qkvSegs(layer_w, row, row, row, reference.sliceOffset(r * qs * F32), reference.sliceOffset((rows * qs + r * kvw) * F32), reference.sliceOffset((rows * (qs + kvw) + r * kvw) * F32), &mv_segs), d);
        }
        var start = try gpu.createTimingEvent();
        defer start.deinit();
        var end = try gpu.createTimingEvent();
        defer end.deinit();
        try start.record(gpu.stream);
        for (0..reps) |_| try prefill.gemm(self, projections, d, rows);
        try end.record(gpu.stream);
        try end.sync();
        const a = try gpu.readF32(actual.ptr(), rows * n);
        defer allocator.free(a);
        const r = try gpu.readF32(reference.ptr(), rows * n);
        defer allocator.free(r);
        var max_error: f32 = 0;
        var max_abs: f32 = 0;
        for (a, r) |val, expected| {
            max_error = @max(max_error, @abs(val - expected));
            max_abs = @max(max_abs, @abs(expected));
        }
        return .{ .max_error = max_error, .max_abs = max_abs, .ms = @as(f64, try start.elapsedMs(end)) / @as(f64, @floatFromInt(reps)) };
    }

    pub fn loadVision(self: *Engine, path: []const u8) !void {
        try self.gpu.sync();
        var model = try vision_mod.Vision.load(self.gpu.allocator, self.gpu.io, self.gpu, path);
        errdefer model.deinit();
        if (model.config.n_out != self.cfg.n_embd) return error.VisionEmbeddingWidthMismatch;
        if (self.vision_model) |*old| old.deinit();
        self.vision_model = model;
        self.bumpCacheGeneration();
    }

    pub fn vision(self: *const Engine) ?*const vision_mod.Vision {
        return if (self.vision_model) |*model| model else null;
    }

    pub fn encodeImage(self: *const Engine, image: *const vision_mod.Image) !vision_mod.ImageEmbed {
        return (self.vision() orelse return error.VisionNotLoaded).encodeImage(image);
    }

    pub fn encodePixels(self: *const Engine, w: usize, h: usize, wp: usize, hp: usize, pixels: []const f32, pad: [3]f32) !vision_mod.ImageEmbed {
        var embed_rows = try (self.vision() orelse return error.VisionNotLoaded).encodePixels(w, h, wp, hp, pixels, pad);
        embed_rows.hash = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(embed_rows.data));
        return embed_rows;
    }

    pub fn kvBits(self: *const Engine, swa: bool) struct { i32, i32 } {
        if (swa and !self.env.contains("INKLING_KV_ALL")) return .{ 0, 0 };
        return .{ envInt(i32, self.env, "INKLING_KQ", 0), envInt(i32, self.env, "INKLING_VQ", 0) };
    }

    pub fn reset(self: *Engine) !void {
        self.last_cache_telemetry = .{};
        defer if (self.ram_cache) |pool| {
            self.last_cache_telemetry.pool_bytes = pool.bytes;
        };
        try self.evictStreamToRam();
        try self.resetStream();
    }

    fn resetStream(self: *Engine) !void {
        self.invalidateStream();
        if (self.ds) |*ds| try ds.model.reset();
        for (self.slots) |slot| {
            try self.gpu.memsetZero(slot.conv.ptr(), slot.conv.bytes);
        }
    }

    pub fn invalidateStream(self: *Engine) void {
        self.streams[self.stream].invalidate();
        self.par.seqs[self.stream] = null;
        self.draft_ready = false;
    }

    pub fn maskWords(self: *const Engine) usize {
        return ceil(self.cfg.n_vocab_unpadded, 32);
    }

    pub fn validateMask(self: *const Engine, mask: []const u32) !void {
        if (mask.len != self.maskWords()) return error.InvalidMaskLength;
        for (mask, 0..) |word, idx| {
            const bits = self.cfg.n_vocab_unpadded - idx * 32;
            if ((word & (@as(u32, std.math.maxInt(u32)) >> @as(u5, @intCast(32 - @min(bits, 32))))) != 0) return;
        }
        return error.EmptyTokenMask;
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
        if (self.w.lora_adapter) |*adapter| return self.enqueueStepImpl(capture, splits, prof, adapter);
        return self.enqueueStepImpl(capture, splits, prof, null);
    }

    fn enqueueStepImpl(self: *const Engine, capture: ?Capture, splits: u32, prof: anytype, adapter: anytype) !void {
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

        const cpu = if (self.cpu) |*c| c else null;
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
            if (@TypeOf(adapter) != @TypeOf(null)) try adapter.enqueueLora(self, pass.phys, &.{
                .{ .target = .q, .x = a.nq.at(0), .y = q, .ldy = 2 * qd + nr },
                .{ .target = .k, .x = a.nq.at(ik * d), .y = a.kraw.ptr(), .ldy = kvw },
                .{ .target = .v, .x = a.nq.at(iv * d), .y = a.vraw.ptr(), .ldy = kvw },
            }, d, 1);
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
            if (@TypeOf(adapter) != @TypeOf(null)) try adapter.enqueueLora(self, pass.phys, &.{.{ .target = .o, .x = .{ oq, od }, .y = a.proj.ptr(), .ldy = d }}, qd, 1);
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
            if (cpu != null and cpu.?.moe.layers[pass.phys] != null) {
                const c = cpu.?;
                const io = c.exchange.devPtr();
                try self.gpu.launch(.ink_moe_export, 1, 256, &.{ p(fq[0]), p(fq[1]), p(a.sel.ptr()), p(a.wts.ptr()), p(io), i(d) });
                try self.gpu.launchHostFunc(cpu_moe.hostCb, &c.callbacks[pass.phys]);
                try profile.markKernel(prof, .moe_compute, .ink_moe_export);
                try self.convRes(io + @offsetOf(cpu_moe.MoeIo, "y"), lw.ffn_post_conv, conv_ffn, x, if (capture != null) a.ffn_out.ptr() else 0, true);
            } else if (lw.gate_up.fmt == .q3_3090) {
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
        if (cfg.final_softcap > 0) try self.gpu.launch(.ink_softcap, ceil(nv, 256), 256, &.{ p(a.logits.ptr()), i(nv), f(cfg.final_softcap) });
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
        const cache = &self.streams[self.stream].graphs[@backingInt(tail)];
        if (cache.* == null) cache.* = try self.captureGraph(tail, null);
        try cache.*.?.launch(self.gpu.stream);
    }

    pub fn profileDecode(self: *Engine, token: u32, depth: usize, steps: usize, prof: *profile.Timeline) !f64 {
        const stream = self.gpu.stream;
        try self.write(self.act.sparams.ptr(), std.mem.asBytes(&Sampling.greedy()));
        try self.write(self.act.mask_on.ptr(), std.mem.asBytes(&@as(u32, 0)));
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

    pub fn benchVerify(self: *Engine, pos: usize, rows: []const usize, times: []f64, reps: usize) !f64 {
        if (self.cpu != null) return error.VerifyBenchmarkNeedsGpuMoe;
        if (rows.len != times.len or reps == 0) return error.InvalidVerifySize;
        const lg = try prefill.logitRows(self);
        const capacity = self.pre.logits.?.bytes / (@sizeOf(f32) * self.cfg.n_vocab);
        for (rows) |n| {
            if (n == 0 or n > capacity or pos >= self.n_ctx or n > self.n_ctx - pos) return error.InvalidVerifySize;
        }
        const gpu = self.gpu;
        for (0..3) |_| try self.run(1000, pos, null);
        try gpu.sync();
        const start: std.Io.Timestamp = .now(gpu.io, .awake);
        for (0..reps) |_| try self.run(1000, pos, null);
        try gpu.sync();
        const dec = verifyMs(gpu.io, start, reps);
        const tokens = try gpu.allocator.alloc(u32, capacity);
        defer gpu.allocator.free(tokens);
        for (rows, times) |n, *ms| {
            for (tokens[0..n], 0..) |*id, j| id.* = 1000 + u(j);
            try self.write(self.pre.tokens.ptr(), std.mem.sliceAsBytes(tokens[0..n]));
            try self.write(self.pre.step.ptr(), std.mem.asBytes(&[4]u32{ 0, u(pos), 0, 0 }));
            try gpu.sync();
            try cuda.Graph.beginCapture(gpu.stream);
            const capture = capture: {
                prefill.enqueueChunk(self, n, null, .{ .pos = pos }) catch |err| break :capture err;
                break :capture prefill.enqueueHead(self, lg, 0, n);
            };
            var graph = cuda.Graph.endCaptureInstantiate(gpu.stream) catch |err| {
                try capture;
                return err;
            };
            defer graph.deinit();
            try capture;
            for (0..3) |_| try graph.launch(gpu.stream);
            try gpu.sync();
            const begin: std.Io.Timestamp = .now(gpu.io, .awake);
            for (0..reps) |_| try graph.launch(gpu.stream);
            try gpu.sync();
            ms.* = verifyMs(gpu.io, begin, reps);
        }
        return dec;
    }

    fn verifyMs(io: std.Io, start: std.Io.Timestamp, reps: usize) f64 {
        return @as(f64, @floatFromInt(start.durationTo(.now(io, .awake)).nanoseconds)) / std.time.ns_per_ms / @as(f64, @floatFromInt(reps));
    }

    pub fn snapshot(self: *const Engine, save: bool) !void {
        for (self.slots, 0..) |slot, j| {
            const snap = self.snapConv(j);
            const conv = slot.conv.ptr();
            try self.gpu.copyD2D(if (save) snap else conv, if (save) conv else snap, slot.conv.bytes);
        }
    }

    pub fn snapConv(self: *const Engine, slot: usize) u64 {
        return self.act.snap.sliceOffset((self.stream * self.slots.len + slot) * self.slots[slot].conv.bytes);
    }

    pub fn snapMargin(self: *const Engine) usize {
        var margin: usize = std.math.maxInt(usize);
        for (self.schedule) |pass| {
            const cap = self.slots[pass.slot].kv_cap;
            if (self.cfg.is_swa[pass.phys] and cap < self.n_ctx)
                margin = @min(margin, cap -| self.cfg.n_swa -| @as(usize, if (self.ds != null) dspark.MAX_DRAFT else 0));
        }
        return margin;
    }

    pub fn effectiveSnapMargin(self: *const Engine, draft: ram_cache.DraftKind) usize {
        return @min(self.snapMargin(), switch (draft) {
            .none => std.math.maxInt(usize),
            .dflash2 => self.draft.?.snapMargin(self.n_ctx),
            .dspark => self.ds.?.model.dspSnapMargin(),
        });
    }

    pub fn validatePrompt(self: *const Engine, tokens: []const u32, images: []const ImagePlacement) !void {
        if (images.len == 0) return self.checkInput(tokens, 0);
        if (tokens.len == 0) return error.EmptyPrompt;
        if (tokens.len > self.n_ctx) return error.ContextExceeded;
        var end: usize = 0;
        for (images) |item| {
            const image = item.embed;
            if (item.pos < end or item.pos >= tokens.len or image.n == 0 or image.n > vision_mod.max_image_tokens or image.n >= tokens.len - item.pos or
                image.data.len != image.n * self.cfg.n_embd) return error.InvalidImagePlacement;
            try self.checkText(tokens[end..item.pos]);
            end = item.pos + image.n;
            for (tokens[item.pos..end]) |id| if (id < EMBED_TOKEN_BASE) return error.InvalidImagePlaceholder;
        }
        try self.checkText(tokens[end..]);
    }

    fn checkText(self: *const Engine, tokens: []const u32) !void {
        for (tokens) |id| if (id >= self.cfg.n_vocab) return error.InvalidToken;
    }

    fn imageKey(image: vision_mod.ImageEmbed, row: usize) u64 {
        return (1 << 63) | (std.hash.Wyhash.hash(image.hash, std.mem.asBytes(&[2]usize{ row, image.n })) >> 1);
    }

    fn prefixMatches(cached: []const u64, tokens: []const u32, images: []const ImagePlacement) bool {
        if (cached.len == 0 or cached.len > tokens.len) return false;
        var end: usize = 0;
        for (images) |item| {
            for (cached[end..@min(cached.len, item.pos)], tokens[end..@min(cached.len, item.pos)]) |a, b| if (a != b) return false;
            if (item.pos >= cached.len) return true;
            end = @min(cached.len, item.pos + item.embed.n);
            for (item.pos..end) |j| if (cached[j] != imageKey(item.embed, j - item.pos)) return false;
            if (end == cached.len) return true;
        }
        for (cached[end..], tokens[end..cached.len]) |a, b| if (a != b) return false;
        return true;
    }

    pub fn enableRamCache(self: *Engine, budget_mib: usize) !void {
        if (self.ram_cache != null) {
            try self.gpu.sync();
            if (self.gpu.copy_stream) |stream| try stream.sync();
        }
        const pool = try ram_cache.Pool.init(self.gpu, try std.math.mul(usize, budget_mib, 1 << 20), self.cache_generation);
        if (self.ram_cache) |*old| old.deinit();
        self.ram_cache = pool;
        for (self.streams) |*state| state.eager_prompt_saved_id = null;
    }

    pub fn bumpCacheGeneration(self: *Engine) void {
        self.cache_generation += 1;
        if (self.ram_cache) |*pool| pool.clear(self.cache_generation);
        for (self.streams, 0..) |*state, slot| {
            state.invalidate();
            self.par.seqs[slot] = null;
        }
        self.draft_ready = false;
    }

    pub fn setStreamScope(self: *Engine, slot_idx: usize, scope: u64) void {
        self.streams[slot_idx].requested_scope = scope;
    }

    pub fn touchStream(self: *Engine, slot_idx: usize) void {
        self.stream_clock += 1;
        self.streams[slot_idx].last_used = self.stream_clock;
    }

    const GpuHit = struct { anchor: ram_cache.Anchor, len: usize };
    const Reuse = struct {
        slot: usize,
        hit: union(enum) { none, gpu: GpuHit, ram: ram_cache.Hit } = .none,
    };

    fn gpuHit(self: *const Engine, slot_idx: usize, query: ram_cache.Query) ?GpuHit {
        const state = &self.streams[slot_idx];
        if (state.scope != query.scope) return null;
        if (ram_cache.compatible(state.turn_draft, query.draft) and prefixMatches(state.tokens.items, query.head, query.images)) {
            return .{ .anchor = if (state.tokens.items.len == state.snap_tokens.items.len) .prompt else .turn, .len = state.tokens.items.len };
        }
        if (ram_cache.compatible(state.prompt_draft, query.draft) and
            prefixMatches(state.snap_tokens.items, query.head, query.images) and
            state.tokens.items.len -| state.snap_tokens.items.len <= self.effectiveSnapMargin(state.prompt_draft))
            return .{ .anchor = .prompt, .len = state.snap_tokens.items.len };
        return null;
    }

    pub fn planReuse(self: *const Engine, idle_slots: []const usize, query: ram_cache.Query) Reuse {
        var victim = idle_slots[0];
        var best: Reuse = .{ .slot = victim };
        var longest: usize = 0;
        for (idle_slots) |slot| {
            const state = &self.streams[slot];
            const old = &self.streams[victim];
            if ((state.tokens.items.len == 0 and old.tokens.items.len != 0) or
                ((state.tokens.items.len == 0) == (old.tokens.items.len == 0) and state.last_used < old.last_used))
                victim = slot;
            if (self.gpuHit(slot, query)) |hit| {
                if (hit.len > longest or (hit.len == longest and state.last_used > self.streams[best.slot].last_used)) {
                    best = .{ .slot = slot, .hit = .{ .gpu = hit } };
                    longest = hit.len;
                }
            }
        }
        if (self.ram_cache) |*pool| {
            if (pool.find(query)) |hit| {
                if (hit.len > longest) return .{ .slot = victim, .hit = .{ .ram = hit } };
            }
        }
        return if (longest != 0) best else .{ .slot = victim };
    }

    pub fn reusablePrompt(self: *const Engine, slot_idx: usize, head: []const u32, images: []const ImagePlacement) usize {
        return if (self.gpuHit(slot_idx, .{ .head = head, .images = images, .draft = .none, .scope = self.streams[slot_idx].requested_scope })) |hit| hit.len else 0;
    }

    fn evictStreamToRam(self: *Engine) !void {
        const pool = if (self.ram_cache) |*pool| pool else return;
        const state = &self.streams[self.stream];
        const prompt = state.snap_tokens.items;
        const turn = state.tokens.items;
        if (state.has_images or turn.len < prompt.len) return;
        const telemetry = &self.last_cache_telemetry;
        const id = state.eager_prompt_saved_id orelse pool.promptId(state.scope, prompt, state.prompt_draft) orelse
            if (prompt.len >= ram_cache.MIN_PROMPT_TOKENS and turn.len - prompt.len <= self.effectiveSnapMargin(state.prompt_draft))
                (try pool.savePrompt(self, state.scope, prompt, state.prompt_draft, telemetry)) orelse return
            else
                return;
        if (try pool.saveTurn(self, id, turn, state.turn_draft, telemetry) == .unavailable)
            _ = try pool.saveFresh(self, state.scope, turn, state.turn_draft, .turn, telemetry);
    }

    fn restoreRam(self: *Engine, hit: ram_cache.Hit, query: ram_cache.Query) !void {
        const pool = &self.ram_cache.?;
        const state = &self.streams[self.stream];
        pool.pin(hit.entry_id);
        defer pool.unpin(hit.entry_id);
        const tokens = pool.tokens(hit);
        if (state.scope != query.scope or !std.mem.eql(u64, state.tokens.items, tokens)) try self.evictStreamToRam();
        try state.tokens.ensureTotalCapacity(self.gpu.allocator, hit.len);
        try pool.restore(self, hit, query.draft, &self.last_cache_telemetry);
        self.invalidateStream();
        state.tokens.appendSliceAssumeCapacity(tokens);
        state.scope = query.scope;
        state.turn_draft = query.draft;
        self.draft_ready = query.draft != .none;
    }

    pub fn preparePrompt(self: *Engine, prompt: []const u32) !usize {
        try self.checkInput(prompt, 0);
        return self.preparePromptMm(prompt, &.{}, .none, 0, false);
    }

    pub fn preparePromptMm(self: *Engine, prompt: []const u32, images: []const ImagePlacement, draft: ram_cache.DraftKind, max_new: usize, continuing: bool) !usize {
        const head = prompt[0 .. prompt.len - 1];
        const state = &self.streams[self.stream];
        const query: ram_cache.Query = .{ .scope = state.requested_scope, .head = head, .images = images, .draft = draft };
        self.last_cache_telemetry = .{};
        self.par.seqs[self.stream] = null;
        defer if (self.ram_cache) |pool| {
            self.last_cache_telemetry.pool_bytes = pool.bytes;
        };
        errdefer {
            self.gpu.sync() catch {};
            self.invalidateStream();
        }

        const resident = if (continuing) self.gpuHit(self.stream, query) else null;
        const keep_snapshot = resident != null;
        const reuse: Reuse = if (resident) |hit| .{ .slot = self.stream, .hit = .{ .gpu = hit } } else self.planReuse(&.{self.stream}, query);
        const start: usize = switch (reuse.hit) {
            .none => start: {
                try self.evictStreamToRam();
                try self.resetStream();
                break :start 0;
            },
            .gpu => |hit| start: {
                self.last_cache_telemetry.source = .gpu;
                self.last_cache_telemetry.anchor = hit.anchor;
                if (hit.len != state.tokens.items.len) {
                    if (!keep_snapshot) try self.evictStreamToRam();
                    try self.snapshot(false);
                    if (draft == .dspark) try self.ds.?.model.dspSnapshot(false);
                } else if (!keep_snapshot and (head.len != state.snap_tokens.items.len or draft != state.prompt_draft)) {
                    try self.evictStreamToRam();
                }
                break :start hit.len;
            },
            .ram => |hit| start: {
                try self.restoreRam(hit, query);
                self.last_cache_telemetry.source = .ram;
                self.last_cache_telemetry.anchor = hit.anchor;
                break :start hit.len;
            },
        };
        self.last_cache_telemetry.cached_tokens = start;

        try state.tokens.ensureTotalCapacity(self.gpu.allocator, head.len);
        if (!keep_snapshot) try state.snap_tokens.ensureTotalCapacity(self.gpu.allocator, head.len);
        try prefill.runPrompt(self, head[start..], start, images, draft != .none, null, null);
        self.draft_ready = draft != .none;
        state.scope = query.scope;
        state.has_images = images.len != 0;
        state.turn_draft = draft;
        state.tokens.clearRetainingCapacity();
        for (head) |id| state.tokens.appendAssumeCapacity(id);
        for (images) |item| for (0..item.embed.n) |j| {
            state.tokens.items[item.pos + j] = imageKey(item.embed, j);
        };

        if (!keep_snapshot) {
            try self.snapshot(true);
            if (draft == .dspark) try self.ds.?.model.dspSnapshot(true);
            state.snap_tokens.clearRetainingCapacity();
            state.snap_tokens.appendSliceAssumeCapacity(state.tokens.items);
            state.prompt_draft = draft;
            state.eager_prompt_saved_id = null;
            if (self.ram_cache) |*pool| {
                if (!state.has_images and head.len >= ram_cache.MIN_PROMPT_TOKENS and max_new +| 4 > self.effectiveSnapMargin(draft))
                    state.eager_prompt_saved_id = try pool.savePrompt(self, state.scope, state.snap_tokens.items, draft, &self.last_cache_telemetry);
            }
        }
        self.touchStream(self.stream);
        return start;
    }

    fn checkDraft(self: *const Engine) !void {
        if (self.env.contains("INKLING_NO_PREFILL")) return error.DraftNeedsPrefill;
        if (self.nStreams() != 1) return error.DraftDoesNotSupportParallel;
        if (self.cpu != null) return error.DraftDoesNotSupportCpuOffload;
    }

    pub fn hasDraft(self: *const Engine) bool {
        return self.draftKind() != .none;
    }

    pub fn draftKind(self: *const Engine) ram_cache.DraftKind {
        return if (self.ds != null) .dspark else if (self.draft != null) .dflash2 else .none;
    }

    pub fn attachDraft(self: *Engine, path: []const u8) !void {
        try self.checkDraft();
        try self.gpu.sync();
        const ext = std.fs.path.extension(path);
        if (std.ascii.eqlIgnoreCase(ext, ".gguf")) {
            const draft = try DSparkRuntime.init(self, path);
            if (self.ds) |*old| old.deinit();
            if (self.draft) |*old| old.deinit();
            self.draft = null;
            self.ds = draft;
        } else {
            const draft = try dflash2.Draft.load(self, path, .{});
            if (self.draft) |*old| old.deinit();
            if (self.ds) |*old| old.deinit();
            self.ds = null;
            self.draft = draft;
        }
        self.bumpCacheGeneration();
        try self.resetStream();
    }

    pub fn setDraft(self: *Engine, dir: []const u8, options: dflash2.Options) !void {
        try options.validate();
        try self.checkDraft();
        try self.gpu.sync();
        if (self.draft) |*draft| {
            if (std.meta.eql(draft.options, options)) return;
            if (draft.graph) |*graph| graph.deinit();
            draft.graph = null;
            if (draft.timeline) |*timeline| timeline.deinit();
            draft.timeline = null;
            draft.options = options;
        } else {
            const draft = try dflash2.Draft.load(self, dir, options);
            if (self.ds) |*old| old.deinit();
            self.ds = null;
            self.draft = draft;
        }
        self.bumpCacheGeneration();
        try self.resetStream();
    }

    pub fn setDraftWidth(self: *Engine, width: usize) !void {
        if (width == 0 or width > dspark.MAX_DRAFT) return error.InvalidDraftWidth;
        const ds = if (self.ds) |*ds| ds else return error.NoDSparkDraft;
        ds.width = width;
    }

    fn enqueueDraft(self: *const Engine, draft: *const dflash2.Draft, prof: anytype) !void {
        try profile.mark(prof, .start);
        try self.gpu.copyD2D(self.pre.step.ptr(), draft.state, 4 * F32);
        try draft.forward(self, prof);
        try prefill.enqueueChunk(self, draft.options.rows(), prof, .{ .tree = draft });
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
        const cache = &self.streams[self.stream].tokens;
        cache.appendAssumeCapacity(prompt[prompt.len - 1]);
        for (0..produced - 1) |j| cache.appendAssumeCapacity(@intCast(self.hist.readVolatileI32(j)));
        return read;
    }

    fn verifyDSpark(self: *const Engine, ds: *const DSparkRuntime, width: usize, logits: u64) !void {
        const g = self.gpu;
        const rows = width + 1;
        const nv = self.cfg.n_vocab;
        if (width != 0) {
            try ds.model.dspDraft(self, width);
            try g.cuda.call(.cuMemcpyDtoHAsync_v2, .{ ds.picks.host, ds.model.tokens.sliceOffset(F32), width * F32, g.stream.handle });
        }
        try prefill.enqueueChunk(self, rows, null, .{
            .feat = ds.model.feat.ptr(),
            .taps = ds.model.taps[0..3].*,
            .hist = ds.history.ptr(),
        });
        try prefill.enqueueHead(self, logits, 0, rows);
        if (self.cfg.final_softcap > 0) try g.launch(.ink_softcap, ceil(rows * nv, 256), 256, &.{ p(logits), i(rows * nv), f(self.cfg.final_softcap) });
        try g.copyD2D(ds.ring.ptr(), self.act.pen_ring.ptr(), ds.ring.bytes);
        try g.launch(.ink_spec_steps, 1, 32, &.{ p(self.pre.step.ptr()), p(ds.steps.ptr()), i(rows) });
        for (0..rows) |r| {
            try g.launch(.ink_sample, 1, 1024, &.{
                p(logits + r * nv * F32),             i(self.cfg.n_vocab_unpadded), p(self.act.sparams.ptr()),
                p(ds.steps.sliceOffset(4 * r * F32)), p(self.hist.devPtr()),        p(ds.ring.ptr()),
            });
        }
    }

    fn commitDSpark(self: *const Engine, ds: *const DSparkRuntime, count: usize) !void {
        const d = self.cfg.n_embd;
        const kvw = self.cfg.n_head_kv * self.cfg.head_dim;
        const channels = [4]usize{ kvw, kvw, d, d };
        const conv_offsets = [4]usize{ 0, 3 * kvw, 6 * kvw, 6 * kvw + 3 * d };
        var slot_base: usize = 0;
        while (slot_base < self.slots.len) : (slot_base += 16) {
            var args: abi.ConvCommit = .{};
            const end = @min(slot_base + 16, self.slots.len);
            for (self.slots[slot_base..end], slot_base..) |slot, j| {
                for (channels, conv_offsets, 0..) |ch, offset, site| {
                    const entry = 4 * (j - slot_base) + site;
                    args.state[entry] = slot.conv.sliceOffset(offset * F32);
                    args.x[entry] = ds.history.sliceOffset(prefill.historyOffset(j, site, d, kvw));
                    args.ch[entry] = i(ch).I32;
                }
            }
            try self.gpu.launch2D(.ink_conv_commit, .{ ceil(@max(d, kvw), 256), u((end - slot_base) * 4) }, 256, &.{ .{ .Conv = args }, i(count) });
        }
        try ds.model.dspInject(self, count, prefill.PREFILL_CHUNK);
    }

    fn generateDSpark(self: *Engine, prompt: []const u32, out: []u32, sampling: *const Sampling, callback: ?TokenCallback) !usize {
        const ds = &self.ds.?;
        const gpu = self.gpu;
        const logits = try prefill.logitRows(self);
        const cache = &self.streams[self.stream].tokens;
        const started: std.Io.Timestamp = .now(gpu.io, .awake);
        var passes: usize = 0;
        var accepted: usize = 0;
        var read: usize = 0;
        var last = prompt[prompt.len - 1];
        while (read < out.len) {
            const pos = cache.items.len;
            const width = @min(ds.width, out.len - read - 1);
            try self.write(self.pre.step.ptr(), std.mem.asBytes(&[4]u32{ 0, u(pos), 0, 0 }));
            try self.write(if (width == 0) self.pre.tokens.ptr() else ds.model.tokens.ptr(), std.mem.asBytes(&last));
            if (ds.graphs[width] == null) {
                try gpu.sync();
                try cuda.Graph.beginCapture(gpu.stream);
                const result = self.verifyDSpark(ds, width, logits);
                var captured = cuda.Graph.endCaptureInstantiate(gpu.stream) catch |err| {
                    try result;
                    return err;
                };
                errdefer captured.deinit();
                try result;
                ds.graphs[width] = captured;
            }
            try ds.graphs[width].?.launch(gpu.stream);
            try gpu.sync();
            var agreed: usize = 0;
            while (agreed < width and ds.picks.readVolatileI32(agreed) == self.hist.readVolatileI32(agreed)) : (agreed += 1) {}
            const count = agreed + 1;
            for (out[read..][0..count], 0..) |*token, r| {
                token.* = @intCast(self.hist.readVolatileI32(r));
                if (token.* >= self.cfg.n_vocab_unpadded) return error.InvalidSampledToken;
            }
            try self.commitDSpark(ds, count);
            if (sampling.last_n > 0) {
                const ring_pos = (pos + 1) % PEN_RING;
                const first = @min(count, PEN_RING - ring_pos);
                const bytes = std.mem.sliceAsBytes(out[read..][0..count]);
                try self.write(self.act.pen_ring.sliceOffset(ring_pos * F32), bytes[0 .. first * F32]);
                if (first < count) try self.write(self.act.pen_ring.ptr(), bytes[first * F32 ..]);
            }
            cache.appendAssumeCapacity(last);
            for (out[read..][0..agreed]) |token| cache.appendAssumeCapacity(token);
            last = out[read + agreed];
            passes += 1;
            accepted += agreed;
            const end = read + count;
            while (read < end) {
                const token = out[read];
                read += 1;
                if (callback) |cb| if (!try cb.call(cb.context, token)) break;
            } else continue;
            break;
        }
        try gpu.sync();
        self.draft_stats = .{
            .passes = passes,
            .accepted = accepted,
            .top = @splat(0),
            .seconds = @as(f64, @floatFromInt(started.durationTo(.now(gpu.io, .awake)).nanoseconds)) / std.time.ns_per_s,
        };
        return read;
    }

    pub fn seedRing(self: *const Engine, dst: u64, tokens: []const u32, sampling: *const Sampling) !void {
        if (sampling.last_n <= 0) return;
        var ring: [PEN_RING]i32 = @splat(-1);
        for (tokens.len -| PEN_RING..tokens.len) |j| {
            if (tokens[j] < self.cfg.n_vocab_unpadded) ring[j % PEN_RING] = @intCast(tokens[j]);
        }
        try self.write(dst, std.mem.asBytes(&ring));
    }

    pub fn generate(self: *Engine, prompt: []const u32, max_new: usize, sampling: *const Sampling, callback: ?TokenCallback) ![]u32 {
        return (try self.generateEx(prompt, max_new, sampling, callback))[0];
    }

    pub fn generateEx(self: *Engine, prompt: []const u32, max_new: usize, sampling: *const Sampling, callback: ?TokenCallback) !Generation {
        return self.generateImpl(prompt, &.{}, sampling, max_new, .{}, callback);
    }

    pub fn generateMmSteered(self: *Engine, tokens: []const u32, images: []const ImagePlacement, sampling: *const Sampling, max_new: usize, steer: Steer, cb_ctx: ?*anyopaque, cb: ?TokenFn) !Generation {
        if (cb) |func| {
            var callback: SteeredCallback = .{ .ctx = cb_ctx, .cb = func };
            return self.generateImpl(tokens, images, sampling, max_new, steer, .{ .context = &callback, .call = SteeredCallback.call });
        }
        return self.generateImpl(tokens, images, sampling, max_new, steer, null);
    }

    fn generateImpl(self: *Engine, prompt: []const u32, images: []const ImagePlacement, sampling: *const Sampling, max_new: usize, steer: Steer, callback: ?TokenCallback) !Generation {
        try self.validatePrompt(prompt, images);
        if (max_new == 0 or max_new > self.n_ctx - prompt.len) return error.InvalidGenerationLength;
        if (!self.use_graph) return error.GenerationNeedsCudaGraph;
        const allocator = self.gpu.allocator;
        const out = try allocator.alloc(u32, max_new);
        errdefer allocator.free(out);
        errdefer {
            self.gpu.sync() catch {};
            self.invalidateStream();
        }

        self.draft_stats = null;
        const a = &self.act;
        const draft = if (images.len == 0 and steer.mask == null and steer.exact == null and prompt.len >= 2)
            self.draftKind()
        else
            .none;
        try self.write(a.mask_on.ptr(), std.mem.asBytes(&@as(u32, 0)));
        try self.write(a.sparams.ptr(), std.mem.asBytes(sampling));
        try self.seedRing(a.pen_ring.ptr(), prompt, sampling);
        const n = prompt.len;
        const no_prefill = self.env.contains("INKLING_NO_PREFILL");
        const reused = if (no_prefill) cached: {
            if (images.len != 0) return error.ImagesNeedPrefill;
            try self.reset();
            try self.write(a.prompt.ptr(), std.mem.sliceAsBytes(prompt));
            try self.write(a.step.ptr(), std.mem.asBytes(&[4]u32{ prompt[0], 0, 0, 0 }));
            for (1..n) |_| try self.launchGraph(.prefill);
            self.streams[self.stream].scope = self.streams[self.stream].requested_scope;
            break :cached 0;
        } else try self.preparePromptMm(prompt, images, draft, max_new, steer.continuing);

        const cache = &self.streams[self.stream].tokens;
        try cache.ensureTotalCapacity(allocator, n + max_new - 1);
        const read = if (draft != .none)
            if (self.ds != null) try self.generateDSpark(prompt, out, sampling, callback) else try self.generateDraft(prompt, out, callback)
        else single: {
            if (no_prefill) for (prompt[0 .. n - 1]) |id| {
                cache.appendAssumeCapacity(id);
            };
            break :single try self.generateSingle(prompt, out, steer, callback);
        };
        try self.checkCpu();
        self.touchStream(self.stream);
        return .{ if (read == max_new) out else try allocator.realloc(out, read), reused };
    }

    fn generateSingle(self: *Engine, prompt: []const u32, out: []u32, steer: Steer, callback: ?TokenCallback) !usize {
        const a = &self.act;
        const n = prompt.len;
        try self.write(a.step.ptr(), std.mem.asBytes(&[4]u32{ prompt[n - 1], u(n - 1), 0, 0 }));
        const bits = if (steer.mask != null) try self.gpu.allocator.alloc(u32, self.maskWords()) else null;
        defer if (bits) |mask| self.gpu.allocator.free(mask);
        var events: [LOOKAHEAD]cuda.Event = undefined;
        var count: usize = 0;
        defer for (events[0..count]) |*event| event.deinit();
        for (events[0..@min(if (bits != null) 1 else LOOKAHEAD, out.len)]) |*event| {
            event.* = try self.gpu.createEvent();
            count += 1;
        }
        const tail = Tail.sampling(n + out.len - 1);
        var launched: usize = 0;
        var read: usize = 0;
        while (read < out.len) {
            const ahead: usize = if (bits != null or (if (steer.exact) |exact| exact(steer.ctx) else false)) 1 else LOOKAHEAD;
            while (launched < out.len and launched - read < ahead) : (launched += 1) {
                if (steer.mask) |mask| {
                    @memset(bits.?, 0);
                    const on = try mask(steer.ctx, bits.?);
                    if (on) {
                        try self.validateMask(bits.?);
                        try self.write(a.mask.ptr(), std.mem.sliceAsBytes(bits.?));
                    }
                    try self.write(a.mask_on.ptr(), std.mem.asBytes(&@as(u32, @intFromBool(on))));
                }
                try self.launchGraph(tail);
                try events[launched % count].record(self.gpu.stream);
            }
            try events[read % count].sync();
            try self.checkCpu();
            const token: u32 = @intCast(self.hist.readVolatileI32(read));
            if (token >= self.cfg.n_vocab_unpadded) return error.InvalidSampledToken;
            out[read] = token;
            read += 1;
            if (callback) |cb| if (!try cb.call(cb.context, token)) break;
        }
        try self.gpu.sync();
        const cache = &self.streams[self.stream].tokens;
        cache.appendAssumeCapacity(prompt[n - 1]);
        for (0..launched - 1) |j| cache.appendAssumeCapacity(@intCast(self.hist.readVolatileI32(j)));
        return read;
    }

    pub fn checkInput(self: *const Engine, tokens: []const u32, pos: usize) !void {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (pos >= self.n_ctx or tokens.len > self.n_ctx - pos) return error.ContextExceeded;
        try self.checkText(tokens);
    }

    fn run(self: *Engine, token: u32, pos: usize, capture: ?Capture) !void {
        try self.checkInput(&.{token}, pos);
        self.invalidateStream();
        try self.write(self.act.step.ptr(), std.mem.asBytes(&[4]u32{ token, u(pos), 0, 0 }));
        if (capture != null or !self.use_graph) try self.enqueueStep(capture, self.attn_splits, null) else try self.launchGraph(.none);
    }

    pub fn step(self: *Engine, token: u32, pos: usize, capture: ?Capture) ![]f32 {
        try self.run(token, pos, capture);
        const logits = try self.gpu.readF32(self.act.logits.ptr(), self.cfg.n_vocab_unpadded);
        errdefer self.gpu.allocator.free(logits);
        try self.checkCpu();
        return logits;
    }

    pub fn stepGreedy(self: *Engine, token: u32, pos: usize) !u32 {
        try self.run(token, pos, null);
        try self.gpu.launch(.ink_argmax, 1, 1024, &.{ p(self.act.logits.ptr()), i(self.cfg.n_vocab_unpadded), p(self.act.sel.ptr()) });
        const result = try self.gpu.readI32(self.act.sel.ptr(), 1);
        defer self.gpu.allocator.free(result);
        try self.checkCpu();
        return @intCast(result[0]);
    }

    pub const prefillFresh = prefill.fresh;
    pub const prefillLogits = prefill.logits;
    pub const prefillEach = prefill.each;
};

test "GPU reuse planning respects idle LRU, scope and draft readiness" {
    var long = [_]u64{ 1, 2, 3 };
    var short = [_]u64{ 1, 2 };
    var streams = [_]StreamState{
        .{ .tokens = std.ArrayList(u64).fromOwnedSlice(&long), .scope = 3, .last_used = 2 },
        .{ .tokens = std.ArrayList(u64).fromOwnedSlice(&short), .scope = 3, .turn_draft = .dflash2, .last_used = 1 },
        .{ .last_used = 3 },
    };
    var e: Engine = undefined;
    e.streams = &streams;
    e.ram_cache = null;
    var query: ram_cache.Query = .{ .scope = 3, .head = &.{ 1, 2, 3, 4 }, .images = &.{}, .draft = .none };
    try std.testing.expectEqual(@as(usize, 0), e.planReuse(&.{ 0, 1, 2 }, query).slot);
    query.draft = .dflash2;
    try std.testing.expectEqual(@as(usize, 1), e.planReuse(&.{ 0, 1, 2 }, query).slot);
    query.scope = 4;
    try std.testing.expectEqual(@as(usize, 2), e.planReuse(&.{ 0, 1, 2 }, query).slot);
    const lru = e.planReuse(&.{ 0, 1 }, query);
    try std.testing.expectEqual(@as(usize, 1), lru.slot);
    try std.testing.expect(lru.hit == .none);
}
