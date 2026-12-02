const lora = @import("lora.zig");
const cpu_moe = @import("cpu_moe.zig");
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const codecs = @import("codecs.zig");
const repack = @import("repack.zig");
const pack3090 = @import("pack3090.zig");

pub const NATIVE_PAD = 64;

pub const ExpertFmt = union(enum) {
    q8_0,
    nvfp4,
    q3_3090,
    native: u32,
    split: u32,

    pub fn code(self: ExpertFmt) i32 {
        return switch (self) {
            .q8_0 => 0,
            .nvfp4 => 1,
            .q3_3090 => -1,
            .native => |id| @intCast(id),
            .split => |id| @intCast(id + 64),
        };
    }

    pub fn tuned(self: ExpertFmt) bool {
        return self == .q8_0 or self == .nvfp4;
    }

    pub fn adPair(gate: ExpertFmt, down: ExpertFmt) bool {
        return gate == .split and gate.split == codecs.TypeId.Q4_K and down == .split and down.split == codecs.TypeId.Q5_0;
    }

    fn splitKernel(self: ExpertFmt, comptime prefix: []const u8, comptime ids: []const u32, fallback: cuda.Kernel) cuda.Kernel {
        if (self == .split) {
            inline for (ids) |id| {
                if (self.split == id) return @field(cuda.Kernel, prefix ++ std.fmt.comptimePrint("{d}", .{id}));
            }
        }
        return fallback;
    }

    const gate_ids: []const u32 = &.{ 16, 17, 18, 21, 23, 29, 19, 22 };
    const down_ids: []const u32 = &.{ 6, 7, 20, 39, 42 };

    pub fn gateUpKernel(self: ExpertFmt) struct { cuda.Kernel, u32 } {
        if (self.tuned()) return .{ .ink_moe_gate_up7, 256 };
        const name = self.splitKernel("ink_moe_gate_up_sp", gate_ids, .ink_moe_gate_up_gen);
        return .{ name, if (name == .ink_moe_gate_up_gen) 256 else 128 };
    }

    pub fn genbKernels(gate_up: ExpertFmt, down: ExpertFmt) struct { cuda.Kernel, cuda.Kernel } {
        return .{
            gate_up.splitKernel("ink_moe_gate_up_genb_sp", gate_ids, .ink_moe_gate_up_genb),
            if (down == .nvfp4) .ink_moe_down_genb_nv else down.splitKernel("ink_moe_down_genb_sp", down_ids, .ink_moe_down_genb),
        };
    }

    pub fn downKernel(self: ExpertFmt) cuda.Kernel {
        return switch (self) {
            .q8_0 => .ink_moe_down7,
            .nvfp4 => .ink_moe_down_nv,
            else => self.splitKernel("ink_moe_down_sp", down_ids, .ink_moe_down_gen),
        };
    }
};

pub const Q8M = struct {
    qs: u64 = 0,
    d: u64 = 0,
    fmt: i32 = 0,

    pub const q4_3090 = -1;

    pub fn planes(self: Q8M) cuda.Arg {
        return .{ .Planes = .{ self.qs, self.d } };
    }
};
pub const ExpM = struct {
    qs: u64,
    sc: u64,
    scale: u64,
    fmt: ExpertFmt,

    pub fn planes(self: ExpM) cuda.Arg {
        return .{ .ExpertPlanes = .{ self.qs, self.sc, self.scale } };
    }

    pub fn kernel(self: ExpM) cuda.Arg {
        return .{ .Exp = .{ .qs = self.qs, .sc = self.sc, .scale = self.scale, .fmt = self.fmt.code() } };
    }
};
pub const LoopW = struct { half: bool, down: [4]Q8M, gain: [4]Q8M, forget: [4]Q8M, msg_query: u64 };
pub const LayerW = struct {
    is_swa: bool,
    attn_norm: u64,
    q_norm: u64,
    k_norm: u64,
    v_norm: u64,
    wqrg: [3]Q8M,
    nqrg: usize,
    wk: Q8M,
    wv: Q8M,
    wo: Q8M,
    wsink: Q8M,
    kconv_proj: Q8M,
    vconv_proj: Q8M,
    q_clip: u64,
    rel_clip: u64,
    rel_bias: u64,
    k_conv: u64,
    v_conv: u64,
    attn_post_conv: u64,
    ffn_post_conv: u64,
    attn_res_query: u64,
    ffn_res_query: u64,
    ffn_norm: u64,
    router: u64,
    probs_bias: u64,
    gate_up: ExpM,
    down: ExpM,
    lp: ?LoopW,
};

pub fn embedOnHost(env: *const std.process.Environ.Map) bool {
    return !env.contains("INKLING_EMBED_GPU");
}

pub const Model = struct {
    gguf: core.Gguf,
    ink_file: ?pack3090.Ink3090File = null,

    pub fn open(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !Model {
        var signature: [pack3090.magic.len]u8 = undefined;
        {
            const file = try std.Io.Dir.cwd().openFile(io, path, .{});
            defer file.close(io);
            if (try file.readPositionalAll(io, &signature, 0) != signature.len) return error.TruncatedModel;
        }
        if (!std.mem.eql(u8, &signature, pack3090.magic)) return .{ .gguf = try core.Gguf.open(allocator, io, path) };
        var ink_file = try pack3090.Ink3090File.open(io, path);
        errdefer ink_file.close(io);
        return .{ .gguf = try core.Gguf.fromPrefix(allocator, ink_file.gguf_prefix, @intCast(ink_file.source_file_bytes)), .ink_file = ink_file };
    }

    pub fn deinit(self: *Model, io: std.Io) void {
        self.gguf.deinit(io);
        if (self.ink_file) |*ink_file| ink_file.close(io);
    }
};

pub const Weights = struct {
    allocator: std.mem.Allocator,
    bufs: std.ArrayList(cuda.DevBuf) = .empty,
    pinned_embd: ?cuda.HostMapped = null,
    lora_adapter: ?lora.Uploaded = null,
    cpu_layers: ?[]?cpu_moe.CpuLayer = null,
    host_experts: std.ArrayList(cuda.HostMapped) = .empty,
    host_scales: std.ArrayList([]const f32) = .empty,
    bytes: usize = 0,
    layers: []LayerW,
    token_embd: u64 = 0,
    token_embd_fmt: i32 = 0,
    token_embd_scales: u64 = 0,
    token_embd_norm: u64 = 0,
    output: Q8M = .{},
    output_norm: u64 = 0,
    output_res_query: u64 = 0,

    pub fn deinit(self: *Weights) void {
        if (self.lora_adapter) |*adapter| adapter.deinit();
        if (self.cpu_layers) |layers| self.allocator.free(layers);
        for (self.host_experts.items) |*buf| buf.deinit();
        self.host_experts.deinit(self.allocator);
        for (self.host_scales.items) |scales| self.allocator.free(scales);
        self.host_scales.deinit(self.allocator);
        if (self.pinned_embd) |*b| b.deinit();
        for (self.bufs.items) |*b| b.deinit();
        self.bufs.deinit(self.allocator);
        self.allocator.free(self.layers);
    }

    pub fn load(gpu: *cuda.Gpu, model: *const Model, cfg: *const core.Config, env: *const std.process.Environ.Map, on_cpu: []const bool, adapter: ?*const lora.Lora) !Weights {
        const allocator = gpu.allocator;
        const g = &model.gguf;
        const ink_file = if (model.ink_file) |*file| file else null;
        var w: Weights = .{ .allocator = allocator, .layers = try allocator.alloc(LayerW, cfg.n_phys) };
        errdefer w.deinit();
        if (std.mem.countScalar(bool, on_cpu, true) != 0) {
            if (ink_file != null) return error.PackedModelDoesNotSupportCpuOffload;
            w.cpu_layers = try allocator.alloc(?cpu_moe.CpuLayer, cfg.n_phys);
            @memset(w.cpu_layers.?, null);
        }
        const copy = gpu.copy_stream.?;
        var staging: [2]cuda.HostMapped = undefined;
        var events: [2]cuda.Event = undefined;
        var pinned: usize = 0;
        defer for (staging[0..pinned]) |*buf| buf.deinit();
        var created: usize = 0;
        defer for (events[0..created]) |*event| event.deinit();
        for (&staging, &events) |*buf, *event| {
            buf.* = try gpu.allocHostMappedUninit(64 * 1024 * 1024);
            pinned += 1;
            event.* = try gpu.createEvent();
            created += 1;
        }
        errdefer copy.sync() catch {};
        var pool: repack.Pool = .{ .io = gpu.io };
        pool.start();
        defer pool.deinit();
        var loader: Loader = .{
            .g = g,
            .w = &w,
            .split = !env.contains("INKLING_NO_SPLIT"),
            .copy = copy,
            .staging = &staging,
            .events = &events,
            .pool = &pool,
            .ink_file = ink_file,
        };
        if (ink_file) |file| {
            if (file.count() != g.tensors.len) return error.BadInk3090Directory;
            for (g.tensors) |t| {
                const entry = file.tensor(t.name) orelse return error.BadInk3090Directory;
                if (entry.ggml_type != t.ty.id() or entry.rank != t.dims.len) return error.BadInk3090Directory;
                for (entry.dims[0..entry.rank], t.dims) |dim, expected| if (dim != expected) return error.BadInk3090Directory;
            }
            try w.bufs.ensureUnusedCapacity(allocator, 1);
            const slab = try gpu.allocSlab(file.slab.len);
            w.bufs.appendAssumeCapacity(slab);
            w.bytes = slab.bytes;
            loader.slab = slab.ptr();
            try loader.upload(slab.ptr(), file.slab);
        } else g.adviseSequential() catch {};
        var key: [128]u8 = undefined;
        const merged = g.tensor(try std.fmt.bufPrint(&key, "blk.{d}.loop_msg_query.weight", .{cfg.core_start})) != null;
        if (!merged and ink_file != null) return error.PackedNeedsMergedLoopQueries;
        const res = if (merged) &.{} else try f32Rows(allocator, g, "loop_res_query.weight");
        defer if (!merged) allocator.free(res);
        const kv = if (merged) &.{} else try f32Rows(allocator, g, "loop_kv_res_query.weight");
        defer if (!merged) allocator.free(kv);
        const d = cfg.n_embd;
        if (!merged and (res.len < 2 * cfg.nCore() * d or kv.len < 2 * cfg.nCore() * d)) return error.BadLoopQueries;

        for (w.layers, 0..) |*layer, idx| {
            loader.layer = idx;
            const lp: ?LoopW = if (idx >= cfg.core_start and idx < cfg.core_end) lp: {
                var lw: LoopW = .{ .half = ink_file != null or !env.contains("INKLING_LOOP_F32"), .down = undefined, .gain = undefined, .forget = undefined, .msg_query = undefined };
                const names = if (merged) [_][]const u8{ "q_ctrl", "k_ctrl", "v_ctrl", "ffn_ctrl" } else [_][]const u8{ "attn", "k", "v", "mlp" };
                for (names, 0..) |name, c| {
                    inline for (.{ "down", "gain", "forget" }) |kind| {
                        @field(lw, kind)[c] = try loader.small(try std.fmt.bufPrint(&key, "blk.{d}.loop_{s}_" ++ kind ++ ".weight", .{ idx, name }), lw.half);
                    }
                }
                if (ink_file != null) {
                    const t = try g.require(loader.name("loop_msg_query.weight"));
                    if (t.ty != .f32 or t.n_bytes != 4 * d * @sizeOf(f32)) return error.BadLoopQueries;
                    lw.msg_query = try loader.raw(t.name);
                    break :lp lw;
                }
                const q = if (merged)
                    try f32Rows(allocator, g, loader.name("loop_msg_query.weight"))
                else q: {
                    const q = try allocator.alloc(f32, 4 * d);
                    const off = 2 * (idx - cfg.core_start) * d;
                    @memcpy(q[0..d], res[off..][0..d]);
                    @memcpy(q[d .. 3 * d], kv[off..][0 .. 2 * d]);
                    @memcpy(q[3 * d ..], res[off + d ..][0..d]);
                    break :q q;
                };
                defer allocator.free(q);
                if (q.len != 4 * d) return error.BadLoopQueries;
                lw.msg_query = try loader.put(std.mem.sliceAsBytes(q));
                break :lp lw;
            } else null;

            if (ink_file == null and idx + 1 < cfg.n_phys) {
                inline for (.{ "ffn_gate_up_exps.weight", "ffn_down_exps.weight" }) |suffix| {
                    if (g.tensor(try std.fmt.bufPrint(&key, "blk.{d}." ++ suffix, .{idx + 1}))) |t| g.adviseWillNeed(t) catch {};
                }
            }
            const gate_up, const down = if (on_cpu[idx]) experts: {
                const gu, const gu_cpu, const gu_scale = try loader.hostExpert("ffn_gate_up_exps.weight", "ffn_gate_up_exps.scale");
                const dn, const dn_cpu, const dn_scale = try loader.hostExpert("ffn_down_exps.weight", "ffn_down_exps.scale");
                if (gu_cpu.experts != cfg.n_expert or dn_cpu.experts != cfg.n_expert) return error.BadExpertTensor;
                w.cpu_layers.?[idx] = .{ .gate_up = gu_cpu, .down = dn_cpu, .gu_scale = gu_scale, .down_scale = dn_scale };
                break :experts .{ gu, dn };
            } else .{
                try loader.experts("ffn_gate_up_exps.weight", "ffn_gate_up_exps.scale"),
                try loader.experts("ffn_down_exps.weight", "ffn_down_exps.scale"),
            };
            if ((gate_up.fmt == .q3_3090) != (down.fmt == .q3_3090)) return error.MixedPackedExpertFormats;
            const sp = [_][]const u8{ "attn_sink_proj.weight", "attn_k_conv_proj.weight", "attn_v_conv_proj.weight" };
            _ = try g.require(loader.name(sp[0]));
            var small_f32 = false;
            for (sp) |s| {
                if (g.tensor(loader.name(s))) |t| small_f32 = small_f32 or t.ty != .bf16;
            }
            var small: [3]Q8M = @splat(.{});
            for (sp, &small) |s, *dest| {
                const nm = loader.name(s);
                if (g.tensor(nm) != null) dest.* = if (small_f32) try loader.small(nm, false) else .{ .qs = try loader.raw(nm) };
            }
            const wqrg, const nqrg = try loader.mats3(.{ "attn_q.weight", "attn_rel.weight", "attn_gate.weight" });
            layer.* = .{
                .is_swa = cfg.is_swa[idx],
                .attn_norm = try loader.rawOpt(loader.name("attn_norm.weight")),
                .q_norm = try loader.rawOpt(loader.name("attn_q_inp_norm.weight")),
                .k_norm = try loader.rawOpt(loader.name("attn_k_inp_norm.weight")),
                .v_norm = try loader.rawOpt(loader.name("attn_v_inp_norm.weight")),
                .wqrg = wqrg,
                .nqrg = nqrg,
                .wk = try loader.mat(loader.name("attn_k.weight")),
                .wv = try loader.mat(loader.name("attn_v.weight")),
                .wo = try loader.mat(loader.name("attn_output.weight")),
                .wsink = small[0],
                .kconv_proj = small[1],
                .vconv_proj = small[2],
                .q_clip = try loader.raw(loader.name("attn_q_clip.weight")),
                .rel_clip = try loader.raw(loader.name("attn_rel_clip.weight")),
                .rel_bias = try loader.raw(loader.name("attn_rel_bias.weight")),
                .k_conv = try loader.raw(loader.name("attn_k_conv.weight")),
                .v_conv = try loader.raw(loader.name("attn_v_conv.weight")),
                .attn_post_conv = try loader.raw(loader.name("attn_post_conv.weight")),
                .ffn_post_conv = try loader.raw(loader.name("ffn_post_conv.weight")),
                .attn_res_query = try loader.rawOpt(loader.name("attn_res_query.weight")),
                .ffn_res_query = try loader.raw(loader.name("ffn_res_query.weight")),
                .ffn_norm = try loader.raw(loader.name("ffn_norm.weight")),
                .router = try loader.raw(loader.name("ffn_gate_inp.weight")),
                .probs_bias = try loader.rawOpt(loader.name("exp_probs_b.bias")),
                .gate_up = gate_up,
                .down = down,
                .lp = lp,
            };
            if (ink_file == null) {
                const prefix = try std.fmt.bufPrint(&key, "blk.{d}.", .{idx});
                for (g.tensors) |*t| {
                    if (std.mem.startsWith(u8, t.name, prefix)) g.adviseDontNeed(t) catch {};
                }
            }
        }
        const te = try g.require("token_embd.weight");
        if (te.ty != .q8_0 and !codecs.supported(te.ty.id())) return error.UnsupportedEmbeddingType;
        w.token_embd_fmt = @intCast(te.ty.id());
        if (ink_file) |file| {
            const entry = file.tensor(te.name).?;
            if (entry.layout != .gguf and !(entry.layout == .split3090 and te.ty == .q8_0)) return error.UnsupportedEmbeddingType;
            w.token_embd = loader.slab + entry.quant_offset;
            if (entry.scale_offset != 0) w.token_embd_scales = loader.slab + entry.scale_offset;
        } else {
            if (embedOnHost(env)) w.pinned_embd = gpu.allocHostMappedUninit(te.n_bytes + NATIVE_PAD) catch null;
            if (w.pinned_embd) |*mapped| {
                @memcpy(mapped.asMutSlice()[0..te.n_bytes], g.data(te));
                @memset(mapped.asMutSlice()[te.n_bytes..], 0);
                w.token_embd = mapped.devPtr();
            } else w.token_embd = try loader.putPadded(g.data(te));
        }
        w.token_embd_norm = try loader.raw("token_embd_norm.weight");
        w.output = try loader.mat("output.weight");
        w.output_norm = try loader.raw("output_norm.weight");
        w.output_res_query = try loader.raw("output_res_query.weight");
        if (ink_file == null) for (g.tensors) |*t| g.adviseDontNeed(t) catch {};
        try copy.sync();
        if (adapter) |a| w.lora_adapter = try a.uploadToGpu(gpu, allocator);
        return w;
    }
};

const Loader = struct {
    copy: cuda.Stream,
    staging: *[2]cuda.HostMapped,
    events: *[2]cuda.Event,
    pool: *repack.Pool,
    pending: [2]bool = @splat(false),
    page: u1 = 0,
    used: usize = 0,
    g: *const core.Gguf,
    w: *Weights,
    split: bool,
    ink_file: ?*const pack3090.Ink3090File,
    slab: u64 = 0,
    layer: usize = 0,
    key: [128]u8 = undefined,

    fn name(self: *Loader, suffix: []const u8) []const u8 {
        return std.fmt.bufPrint(&self.key, "blk.{d}.{s}", .{ self.layer, suffix }) catch unreachable;
    }

    fn alloc(self: *Loader, bytes: usize) !u64 {
        try self.w.bufs.ensureUnusedCapacity(self.w.allocator, 1);
        const buf = try self.copy.allocUninit(bytes);
        self.w.bufs.appendAssumeCapacity(buf);
        self.w.bytes += buf.bytes;
        return buf.ptr();
    }

    fn nextPage(self: *Loader) !void {
        try self.events[self.page].record(self.copy);
        self.pending[self.page] = true;
        self.page ^= 1;
        if (self.pending[self.page]) try self.events[self.page].sync();
        self.used = 0;
    }

    fn put(self: *Loader, data: []const u8) !u64 {
        const dst = try self.alloc(data.len);
        try self.upload(dst, data);
        return dst;
    }

    fn upload(self: *Loader, dst: u64, data: []const u8) !void {
        var at: usize = 0;
        while (at < data.len) {
            if (self.used == self.staging[self.page].bytes) try self.nextPage();
            const target = self.staging[self.page].asMutSlice()[self.used..];
            const n = @min(target.len, data.len - at);
            if (self.ink_file != null) self.pool.copyBytes(target[0..n], data[at..][0..n]) else @memcpy(target[0..n], data[at..][0..n]);
            try self.copy.copyH2D(dst + at, target[0..n]);
            self.used += n;
            at += n;
        }
    }

    fn putSplit(self: *Loader, data: []const u8, rows: usize, cols: usize, id: u32) !struct { u64, u64 } {
        const layout = try repack.splitLayout(id);
        const blocks = try layout.blocksPerRow(data, rows, cols);
        const q_stride = blocks * layout.quantBytes();
        const sc_stride = blocks * layout.scale_bytes;
        const src_stride = blocks * layout.block.bytes;
        const qs = try self.alloc(rows * q_stride);
        const sc = try self.alloc(rows * sc_stride);
        const stride = q_stride + sc_stride;
        if (stride == 0 or stride > self.staging[0].bytes) return error.BadExpertRowSize;
        var row: usize = 0;
        while (row < rows) {
            if (self.staging[self.page].bytes - self.used < stride) try self.nextPage();
            const n = @min(rows - row, (self.staging[self.page].bytes - self.used) / stride);
            const stage = self.staging[self.page].asMutSlice()[self.used..][0 .. n * stride];
            const q_page = stage[0 .. n * q_stride];
            const sc_page = stage[n * q_stride ..];
            layout.copyRows(self.pool, data[row * src_stride ..][0 .. n * src_stride], q_page, sc_page, n, blocks);
            try self.copy.copyH2D(qs + row * q_stride, q_page);
            try self.copy.copyH2D(sc + row * sc_stride, sc_page);
            self.used += stage.len;
            row += n;
        }
        return .{ qs, sc };
    }

    fn putPadded(self: *Loader, data: []const u8) !u64 {
        const padded = try self.w.allocator.alloc(u8, data.len + NATIVE_PAD);
        defer self.w.allocator.free(padded);
        @memcpy(padded[0..data.len], data);
        @memset(padded[data.len..], 0);
        return self.put(padded);
    }

    fn raw(self: *Loader, key: []const u8) !u64 {
        const t = try self.g.require(key);
        if (t.ty != .f32 and t.ty != .bf16) return error.UnsupportedRawTensorType;
        if (self.ink_file) |file| return self.slab + file.tensor(key).?.quant_offset;
        return self.put(self.g.data(t));
    }

    fn rawOpt(self: *Loader, key: []const u8) !u64 {
        return if (self.g.tensor(key) != null) self.raw(key) else 0;
    }

    fn small(self: *Loader, key: []const u8, half: bool) !Q8M {
        const allocator = self.w.allocator;
        const t = try self.g.require(key);
        if (self.ink_file) |file| {
            if (t.ty == .q8_0) return self.mat(key);
            if (half and t.ty != .f16 or !half and t.ty != .f32 and t.ty != .bf16) return error.UnsupportedPackedSmallType;
            return .{ .qs = self.slab + file.tensor(key).?.quant_offset, .fmt = @intFromBool(t.ty == .f32) };
        }
        if (!half and t.ty == .f32) return .{ .qs = try self.put(self.g.data(t)), .fmt = 1 };
        const values = try tensorF32(allocator, self.g, t);
        defer allocator.free(values);
        if (!half) return .{ .qs = try self.put(std.mem.sliceAsBytes(values)), .fmt = 1 };
        const h = try allocator.alloc(f16, values.len);
        defer allocator.free(h);
        for (h, values) |*dst, value| dst.* = @floatCast(value);
        return .{ .qs = try self.put(std.mem.sliceAsBytes(h)) };
    }

    fn q8(self: *Loader, ts: []const *const core.TensorInfo) !Q8M {
        const k = ts[0].dims[0];
        var count: usize = 0;
        for (ts) |t| {
            if (t.dims.len != 2 or t.dims[0] != k or t.ty != .q8_0) return error.BadQ8Matrix;
            count += t.n_bytes / 34;
        }
        const allocator = self.w.allocator;
        const qs = try allocator.alloc(u8, count * 32);
        defer allocator.free(qs);
        const ds = try allocator.alloc(u8, count * 2);
        defer allocator.free(ds);
        var at: usize = 0;
        for (ts) |t| {
            const blocks = t.n_bytes / 34;
            try repack.q8SoaInto(self.pool, self.g.data(t), @intCast(t.dims[1]), @intCast(k), qs[at * 32 ..][0 .. blocks * 32], ds[at * 2 ..][0 .. blocks * 2]);
            at += blocks;
        }
        return .{ .qs = try self.put(qs), .d = try self.put(ds) };
    }

    fn mat(self: *Loader, key: []const u8) !Q8M {
        const t = try self.g.require(key);
        if (t.dims.len != 2) return error.BadMatrix;
        if (self.ink_file) |file| {
            const entry = file.tensor(key).?;
            const qs = self.slab + entry.quant_offset;
            return switch (entry.layout) {
                .q4_3090 => .{ .qs = qs, .d = self.slab + entry.scale_offset, .fmt = Q8M.q4_3090 },
                .split3090 => if (t.ty == .q8_0) .{ .qs = qs, .d = self.slab + entry.scale_offset } else error.UnsupportedMatrixType,
                .gguf => if (codecs.supported(t.ty.id())) .{ .qs = qs, .fmt = @intCast(t.ty.id()) } else error.UnsupportedMatrixType,
                .q3_3090 => error.UnsupportedMatrixType,
            };
        }
        if (t.ty == .q8_0) return self.q8(&.{t});
        if (!codecs.supported(t.ty.id())) return error.UnsupportedMatrixType;
        return .{ .qs = try self.putPadded(self.g.data(t)), .fmt = @intCast(t.ty.id()) };
    }

    fn mats3(self: *Loader, keys: [3][]const u8) !struct { [3]Q8M, usize } {
        var ts: [3]*const core.TensorInfo = undefined;
        var fused = self.ink_file == null;
        for (keys, &ts) |key, *t| {
            t.* = try self.g.require(self.name(key));
            fused = fused and t.*.ty == .q8_0;
        }
        if (fused) return .{ .{ try self.q8(&ts), .{}, .{} }, 1 };
        return .{ .{ try self.mat(ts[0].name), try self.mat(ts[1].name), try self.mat(ts[2].name) }, 3 };
    }

    fn hostExpert(self: *Loader, key: []const u8, scale_key: []const u8) !struct { ExpM, cpu_moe.CpuExp, ?[]const f32 } {
        const t = try self.g.require(self.name(key));
        if (t.dims.len != 3) return error.BadExpertTensor;
        const k: usize = @intCast(t.dims[0]);
        const rows: usize = @intCast(t.dims[1]);
        const ne: usize = @intCast(t.dims[2]);
        const data = self.g.data(t);
        const allocator = self.w.allocator;
        const fmt: ExpertFmt = switch (t.ty) {
            .q8_0 => .q8_0,
            .nvfp4 => .nvfp4,
            else => .{ .native = t.ty.id() },
        };
        const qs_len = switch (fmt) {
            .q8_0 => rows * ne * k,
            .nvfp4 => rows * ne * (k / 2),
            else => data.len,
        };
        if (qs_len > data.len) return error.BadExpertTensor;
        try self.w.host_experts.ensureUnusedCapacity(allocator, 1);
        const buf = try self.copy.gpu.allocHostMappedUninit(data.len + NATIVE_PAD);
        self.w.host_experts.appendAssumeCapacity(buf);
        const bytes = buf.host[0..buf.bytes];
        const quant = bytes[0..qs_len];
        const scales = bytes[qs_len..data.len];
        @memset(bytes[data.len..], 0);
        switch (fmt) {
            .q8_0 => try repack.q8SoaInto(self.pool, data, rows * ne, k, quant, scales),
            .nvfp4 => try repack.nvfp4SoaInto(self.pool, data, rows * ne, k, quant, scales),
            else => self.pool.copyBytes(quant, data),
        }
        const cpu = try cpu_moe.CpuExp.init(quant, scales, fmt, rows, k);
        var device: ExpM = .{
            .qs = buf.devPtr(),
            .sc = if (scales.len == 0) 0 else buf.devPtr() + quant.len,
            .scale = 0,
            .fmt = fmt,
        };
        const scale_name = self.name(scale_key);
        const expert_scales = if (self.g.tensor(scale_name) != null) blk: {
            try self.w.host_scales.ensureUnusedCapacity(allocator, 1);
            const values = try f32Rows(allocator, self.g, scale_name);
            self.w.host_scales.appendAssumeCapacity(values);
            device.scale = try self.put(std.mem.sliceAsBytes(values));
            break :blk values;
        } else null;
        return .{ device, cpu, expert_scales };
    }

    fn experts(self: *Loader, key: []const u8, scale_key: []const u8) !ExpM {
        const t = try self.g.require(self.name(key));
        if (t.dims.len != 3) return error.BadExpertTensor;
        const k: usize = @intCast(t.dims[0]);
        const rows: usize = @intCast(t.dims[1] * t.dims[2]);
        const id = t.ty.id();
        if (self.ink_file) |file| {
            const entry = file.tensor(t.name).?;
            const fmt: ExpertFmt = switch (entry.layout) {
                .q3_3090 => .q3_3090,
                .split3090 => if (t.ty == .q8_0) .q8_0 else if (t.ty == .nvfp4) .nvfp4 else .{ .split = id },
                .gguf => if (codecs.supported(id)) .{ .native = id } else return error.UnsupportedExpertType,
                .q4_3090 => return error.UnsupportedExpertType,
            };
            return .{
                .qs = self.slab + entry.quant_offset,
                .sc = if (entry.scale_offset != 0) self.slab + entry.scale_offset else 0,
                .scale = try self.rawOpt(self.name(scale_key)),
                .fmt = fmt,
            };
        }
        const data = self.g.data(t);
        if (self.split and (t.ty == .q4_k or t.ty == .q5_0)) {
            const qs, const sc = try self.putSplit(data, rows, k, id);
            return .{ .qs = qs, .sc = sc, .scale = try self.rawOpt(self.name(scale_key)), .fmt = .{ .split = id } };
        }
        const allocator = self.w.allocator;
        const planes, const fmt: ExpertFmt = switch (t.ty) {
            .nvfp4 => .{ try repack.nvfp4Soa(self.pool, allocator, data, rows, k), .nvfp4 },
            .q8_0 => .{ try repack.q8Soa(self.pool, allocator, data, rows, k), .q8_0 },
            else => if (self.split and repack.splits(id))
                .{ try repack.splitD(self.pool, allocator, data, rows, k, id), .{ .split = id } }
            else if (codecs.supported(id))
                return .{ .qs = try self.putPadded(data), .sc = 0, .scale = try self.rawOpt(self.name(scale_key)), .fmt = .{ .native = id } }
            else
                return error.UnsupportedExpertType,
        };
        defer planes.deinit(allocator);
        return .{ .qs = try self.put(planes.qs), .sc = try self.put(planes.sc), .scale = try self.rawOpt(self.name(scale_key)), .fmt = fmt };
    }
};

fn f32Rows(allocator: std.mem.Allocator, g: *const core.Gguf, key: []const u8) ![]f32 {
    const t = try g.require(key);
    if (t.ty != .f32) return error.ExpectedF32Tensor;
    return tensorF32(allocator, g, t);
}

fn tensorF32(allocator: std.mem.Allocator, g: *const core.Gguf, t: *const core.TensorInfo) ![]f32 {
    const data = g.data(t);
    const values = try allocator.alloc(f32, @intCast(try t.nElements()));
    errdefer allocator.free(values);
    switch (t.ty) {
        .f32 => for (values, 0..) |*dst, j| {
            dst.* = @bitCast(std.mem.readInt(u32, data[j * 4 ..][0..4], .little));
        },
        .f16, .bf16 => for (values, 0..) |*dst, j| {
            const bits = std.mem.readInt(u16, data[j * 2 ..][0..2], .little);
            dst.* = if (t.ty == .f16) codecs.f16ToF32(bits) else codecs.bf16ToF32(bits);
        },
        .q8_0 => for (0..data.len / 34) |j| {
            const block = data[j * 34 ..][0..34];
            const d = codecs.f16ToF32(std.mem.readInt(u16, block[0..2], .little));
            for (values[j * 32 ..][0..32], block[2..]) |*dst, q| dst.* = d * @as(f32, @floatFromInt(@as(i8, @bitCast(q))));
        },
        else => {
            const k: usize = @intCast(t.dims[0]);
            const rb = try codecs.rowBytes(t.ty.id(), k);
            if (rb == 0 or k == 0 or values.len / k != data.len / rb) return error.BadMatrix;
            for (0..data.len / rb) |j| try codecs.dequantRow(t.ty.id(), data[j * rb ..][0..rb], values[j * k ..][0..k]);
        },
    }
    return values;
}
