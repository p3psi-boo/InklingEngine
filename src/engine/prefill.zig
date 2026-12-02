const std = @import("std");
const builtin = @import("builtin");
const core = @import("core");
const cuda = @import("cuda");
const abi = cuda.abi;
const engine = @import("engine.zig");
const weights = @import("weights.zig");
const dflash2 = @import("dflash2.zig");
const profile = @import("profile.zig");

const Engine = engine.Engine;
const Buffers = engine.Buffers;
const Q8 = engine.Q8;
const p = engine.p;
const i = engine.i;
const f = engine.f;
const u = engine.u;
const ceil = engine.ceil;
const F32 = @sizeOf(f32);

pub const PREFILL_CHUNK = 2048;
const PRE_SPLITS = 4;
const MOE_B_MAX = 8;
const LOGIT_ROWS = 64;
const SGEMM_PART = 8 << 20;

extern "m" fn tanhf(f32) f32;

pub const PrefillBufs = struct {
    tokens: cuda.DevBuf,
    step: cuda.DevBuf,
    x: cuda.DevBuf,
    xp: cuda.DevBuf,
    xprev: cuda.DevBuf,
    blocks: cuda.DevBuf,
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
    f: cuda.DevBuf,
    f2: cuda.DevBuf,
    fnorm: cuda.DevBuf,
    fq: Q8,
    rlog: cuda.DevBuf,
    sel: cuda.DevBuf,
    wts: cuda.DevBuf,
    alist: cuda.DevBuf,
    inv: cuda.DevBuf,
    tiles: cuda.DevBuf,
    ntiles: cuda.DevBuf,
    hq: Q8,
    ya: cuda.DevBuf,
    ysum: cuda.DevBuf,
    part: cuda.DevBuf,
    cnt: cuda.DevBuf,
    logits: ?cuda.DevBuf = null,
    spart: cuda.DevBuf,
    ga: cuda.DevBuf,
    fa: cuda.DevBuf,
    ic: cuda.DevBuf,
    im: cuda.DevBuf,
    bh: cuda.DevBuf,
    bhq: cuda.DevBuf,
    bhd: cuda.DevBuf,

    pub fn init(b: *Buffers, cfg: *const core.Config) !PrefillBufs {
        const tp = PREFILL_CHUNK;
        const d = cfg.n_embd;
        const kvw = cfg.n_head_kv * cfg.head_dim;
        const qd = cfg.n_head * cfg.head_dim;
        const a = tp * cfg.n_expert_used;
        return .{
            .tokens = try b.floats(tp),
            .step = try b.floats(4),
            .x = try b.floats(tp * d),
            .xp = try b.floats(tp * d),
            .xprev = try b.floats(tp * d),
            .blocks = try b.floats(8 * tp * d),
            .a = try b.floats(3 * tp * d),
            .c = try b.floats(3 * tp * d),
            .nrm = try b.floats(3 * tp * d),
            .nq = try Q8.init(b, 3 * tp * d, 32),
            .msg = try b.floats(4 * tp * d),
            .g = try b.floats(4 * tp * cfg.gate_rank),
            .qrg = try b.floats(tp * (2 * qd + cfg.n_head * cfg.n_rel)),
            .sink = try b.floats(tp * (cfg.n_head + 2 * cfg.n_head_kv * cfg.n_conv)),
            .kraw = try b.floats(tp * kvw),
            .vraw = try b.floats(tp * kvw),
            .att = try b.floats(tp * qd),
            .attq = try Q8.init(b, tp * qd, 32),
            .proj = try b.floats(tp * d),
            .f = try b.floats(tp * d),
            .f2 = try b.floats(tp * d),
            .fnorm = try b.floats(tp * d),
            .fq = try Q8.init(b, tp * d, 32),
            .rlog = try b.floats(tp * cfg.n_expert),
            .sel = try b.floats(a),
            .wts = try b.floats(a),
            .alist = try b.floats(a),
            .inv = try b.floats(a),
            .tiles = try b.alloc((a / 64 + cfg.n_expert) * 16),
            .ntiles = try b.floats(4),
            .hq = try Q8.init(b, a * cfg.n_ff_exp, 16),
            .ya = try b.floats(a * d),
            .ysum = try b.floats(tp * d),
            .part = try b.floats(tp * cfg.n_head_kv * PRE_SPLITS * 3 * (2 + cfg.head_dim)),
            .cnt = try b.floats(tp * cfg.n_head_kv),
            .spart = try b.floats(SGEMM_PART),
            .ga = try b.floats(tp * d),
            .fa = try b.floats(tp * d),
            .ic = try b.floats(tp),
            .im = try b.floats(tp),
            .bh = try b.floats(8 * MOE_B_MAX * cfg.n_ff_exp),
            .bhq = try b.alloc(8 * MOE_B_MAX * cfg.n_ff_exp),
            .bhd = try b.floats(8 * MOE_B_MAX * cfg.n_ff_exp / 16),
        };
    }
};

pub const LogitsCallback = struct {
    context: *anyopaque,
    call: *const fn (*anyopaque, usize, []const f32) anyerror!void,
};

pub fn run(self: *Engine, tokens: []const u32, pos: usize, out: ?LogitsCallback, prof: anytype) !void {
    var start: usize = 0;
    while (start < tokens.len) {
        const end = @min(start + PREFILL_CHUNK, tokens.len);
        try self.write(self.pre.tokens.ptr(), std.mem.sliceAsBytes(tokens[start..end]));
        try self.write(self.pre.step.ptr(), std.mem.asBytes(&[4]u32{ 0, u(pos + start), 0, 0 }));
        try enqueueChunk(self, end - start, prof, false);
        if (self.draft) |*df| try df.inject(self, end - start, PREFILL_CHUNK, 0);
        if (out) |cb| try chunkLogits(self, end - start, pos + start, cb);
        start = end;
    }
}

pub fn fresh(self: *Engine, tokens: []const u32) !void {
    if (tokens.len != 0) try self.checkInput(tokens, 0);
    try self.reset();
    try run(self, tokens, 0, null, null);
}

pub fn each(self: *Engine, tokens: []const u32, cb: LogitsCallback) !void {
    if (tokens.len != 0) try self.checkInput(tokens, 0);
    try self.reset();
    try run(self, tokens, 0, cb, null);
}

pub fn logits(self: *Engine, tokens: []const u32) ![]f32 {
    const allocator = self.gpu.allocator;
    const out = try allocator.alloc(f32, try std.math.mul(usize, tokens.len, self.cfg.n_vocab_unpadded));
    errdefer allocator.free(out);
    const Target = struct {
        values: []f32,

        fn collect(context: *anyopaque, pos: usize, row: []const f32) !void {
            const dest: *@This() = @ptrCast(@alignCast(context));
            @memcpy(dest.values[pos * row.len ..][0..row.len], row);
        }
    };
    var target: Target = .{ .values = out };
    try each(self, tokens, .{ .context = &target, .call = Target.collect });
    return out;
}

pub fn gemm(self: *const Engine, projections: []const engine.Projection, k: usize, t: usize) !void {
    return gemmImpl(self, projections, k, t, true);
}

fn gemmImpl(self: *const Engine, projections: []const engine.Projection, k: usize, t: usize, fast_short: bool) !void {
    var remaining: [5]engine.Projection = undefined;
    var count: usize = 0;
    var lowbit: abi.GemmArgs = .{ .t = @intCast(t), .k = @intCast(k) };
    var lowbit_tiles: u32 = 0;
    for (projections) |s| {
        if (s.w.fmt == weights.Q8M.q4_3090) {
            lowbit.s[@intCast(lowbit.nseg)] = .{ .w = s.w.qs, .wd = s.w.d, .x = s.x[0], .xd = s.x[1], .y = s.y, .n = @intCast(s.n), .ldy = @intCast(s.ldy) };
            lowbit.nseg += 1;
            lowbit_tiles += ceil(s.n, 64);
        } else {
            remaining[count] = s;
            count += 1;
        }
    }
    if (lowbit.nseg != 0) try self.gpu.launch2D(if (t <= 32) .ink_gemm_q4_3090_short else .ink_gemm_q4_3090, .{ lowbit_tiles, ceil(t, if (t <= 32) 32 else 64) }, 128, &.{.{ .Gemm = lowbit }});
    if (count == 0) return;
    const segs = remaining[0..count];
    var all_q8 = segs.len <= 4;
    var total_rows: usize = 0;
    for (segs) |s| {
        all_q8 = all_q8 and s.w.fmt == 0;
        total_rows += s.n;
    }
    const short_gemm = self.env.get("INKLING_SHORT_GEMM") orelse "hybrid";
    if (fast_short and all_q8 and t <= 17 and !std.mem.eql(u8, short_gemm, "old")) {
        const use_b9_small = std.mem.eql(u8, short_gemm, "hybrid") and t <= 9 and total_rows <= 2560 and k % 256 == 0 and !self.env.contains("INKLING_NO_MV_B");
        if (use_b9_small) {
            var args: abi.MvQB4 = .{ .nseg = @intCast(segs.len), .k = @intCast(k), .t = @intCast(t) };
            var blocks: u32 = 0;
            for (segs, 0..) |s, j| {
                args.s[j] = .{ .qs = s.w.qs, .d = s.w.d, .xq = s.x[0], .xd = s.x[1], .y = s.y, .n = @intCast(s.n), .ldy = @intCast(s.ldy) };
                blocks += ceil(s.n, 8);
            }
            return self.gpu.launch(.ink_mv_q8q_b9, blocks, 128, &.{.{ .MvQB = args }});
        }
        const use_m16n32 = t <= 16 and (std.mem.eql(u8, short_gemm, "m16n32") or std.mem.eql(u8, short_gemm, "hybrid"));
        if (use_m16n32) {
            var m16_tiles: u32 = 0;
            var args: abi.GemmArgs = .{ .nseg = @intCast(segs.len), .t = @intCast(t), .k = @intCast(k) };
            for (segs, 0..) |s, j| {
                args.s[j] = .{ .w = s.w.qs, .wd = s.w.d, .x = s.x[0], .xd = s.x[1], .y = s.y, .n = @intCast(s.n), .ldy = @intCast(s.ldy) };
                m16_tiles += ceil(s.n, 32);
            }
            return self.gpu.launch2D(.ink_gemm_q8_m16n32, .{ m16_tiles, 1 }, 128, &.{.{ .Gemm = args }});
        }
        const use_m16 = t <= 16 and std.mem.eql(u8, short_gemm, "m16");
        if (use_m16) {
            var m16_tiles: u32 = 0;
            var args: abi.GemmArgs = .{ .nseg = @intCast(segs.len), .t = @intCast(t), .k = @intCast(k) };
            for (segs, 0..) |s, j| {
                args.s[j] = .{ .w = s.w.qs, .wd = s.w.d, .x = s.x[0], .xd = s.x[1], .y = s.y, .n = @intCast(s.n), .ldy = @intCast(s.ldy) };
                m16_tiles += ceil(s.n, 64);
            }
            return self.gpu.launch2D(.ink_gemm_q8_m16, .{ m16_tiles, 1 }, 128, &.{.{ .Gemm = args }});
        }
        if (k % 256 == 0 and !self.env.contains("INKLING_NO_MV_B")) {
            var args: abi.MvQB4 = .{ .nseg = @intCast(segs.len), .k = @intCast(k), .t = @intCast(t) };
            var blocks: u32 = 0;
            for (segs, 0..) |s, j| {
                args.s[j] = .{ .qs = s.w.qs, .d = s.w.d, .xq = s.x[0], .xd = s.x[1], .y = s.y, .n = @intCast(s.n), .ldy = @intCast(s.ldy) };
                blocks += ceil(s.n, 8);
            }
            return self.gpu.launch(if (t <= 9) .ink_mv_q8q_b9 else .ink_mv_q8q_b17, blocks, 128, &.{.{ .MvQB = args }});
        }
    }
    if (t <= 6 and all_q8 and !self.env.contains("INKLING_NO_MV_B")) {
        var args: abi.MvQB4 = .{ .nseg = @intCast(segs.len), .k = @intCast(k), .t = @intCast(t) };
        var rows: usize = 0;
        for (segs, 0..) |s, j| {
            args.s[j] = .{ .qs = s.w.qs, .d = s.w.d, .xq = s.x[0], .xd = s.x[1], .y = s.y, .n = @intCast(s.n), .ldy = @intCast(s.ldy) };
            rows += s.n;
        }
        return self.gpu.launch(.ink_mv_q8q_b, ceil(rows, 8), 256, &.{.{ .MvQB = args }});
    }
    var tiles: u32 = 0;
    if (self.genericDense(segs)) {
        var args: abi.GemmGen = .{ .nseg = @intCast(segs.len), .t = @intCast(t), .k = @intCast(k) };
        for (segs, 0..) |s, j| {
            args.s[j] = .{ .w = s.w.qs, .wd = s.w.d, .x = s.x[0], .xd = s.x[1], .y = s.y, .n = @intCast(s.n), .ldy = @intCast(s.ldy), .fmt = s.w.fmt };
            tiles += ceil(s.n, 64);
        }
        return self.gpu.launch2D(.ink_gemm_gen, .{ tiles, ceil(t, 64) }, 128, &.{.{ .GemmG = args }});
    }
    var args: abi.GemmArgs = .{ .nseg = @intCast(segs.len), .t = @intCast(t), .k = @intCast(k) };
    for (segs, 0..) |s, j| {
        args.s[j] = .{ .w = s.w.qs, .wd = s.w.d, .x = s.x[0], .xd = s.x[1], .y = s.y, .n = @intCast(s.n), .ldy = @intCast(s.ldy) };
        tiles += ceil(s.n, 64);
    }
    try self.gpu.launch2D(.ink_gemm_q8, .{ tiles, ceil(t, 64) }, 128, &.{.{ .Gemm = args }});
}

fn sgemm(self: *const Engine, x: u64, ldx: usize, w: u64, ws: u64, ldw: usize, half: bool, y: u64, ldy: usize, rs: u64, acc: bool, t: usize, n: usize, k: usize) !void {
    const nx = ceil(n, 64);
    const ny = ceil(t, 64);
    const target = @max(1, ceil(@as(usize, @intCast(self.gpu.info.sm_count)) * 2, nx * ny));
    const ks = k / 16;
    var split = @max(1, @min(ks, target, @max(1, SGEMM_PART / (t * n))));
    while (ks % split != 0) split -= 1;
    const part = self.pre.spart.ptr();
    try self.gpu.launch3D(.ink_sgemm, .{ nx, ny, u(split) }, 256, &.{
        p(x), i(ldx), p(w), i(ldw), i(half), p(y), i(ldy), p(rs), i(acc), i(t), i(n), i(k), p(part), p(ws),
    });
    if (split > 1) try self.gpu.launch(.ink_sgemm_reduce, ceil(t * n, 256), 256, &.{ p(part), i(split), p(y), i(ldy), p(rs), i(acc), i(t), i(n) });
}

fn controls(self: *const Engine, lp: weights.LoopW, ctrls: []const engine.Control, t: usize) !void {
    if (!lp.half) return error.PrefillRequiresF16LoopWeights;
    const b = &self.pre;
    const d = self.cfg.n_embd;
    const r = self.cfg.gate_rank;
    if (t <= 16 and !self.env.contains("INKLING_NO_CTRL_B")) {
        const args = [_]cuda.Arg{ .{ .Ctrl = self.ctrlArgs(lp, ctrls, b.g.ptr(), t) }, i(d), i(r) };
        const n = u(ctrls.len);
        try self.gpu.launch3D(.ink_ctrl_down2, .{ u(r), n, u(t) }, 192, &args);
        return self.gpu.launch3D(.ink_ctrl_up_h, .{ u(d / 8), n, u(t) }, 256, &args);
    }
    const g = b.g.ptr();
    for (ctrls) |item| {
        const idx, const c, const m, const out = item;
        try self.gpu.launch(.ink_rowrms, u(t), 256, &.{ p(c), i(d), i(d), p(b.ic.ptr()), f(1e-6) });
        try self.gpu.launch(.ink_rowrms, u(t), 256, &.{ p(m), i(d), i(d), p(b.im.ptr()), f(1e-6) });
        const wd = lp.down[idx];
        try sgemm(self, c, d, wd.qs, wd.d, 2 * d, true, g, r, b.ic.ptr(), false, t, r, d);
        try sgemm(self, m, d, wd.qs + d * (if (wd.d == 0) @as(usize, 2) else 1), if (wd.d == 0) 0 else wd.d + d / 16, 2 * d, true, g, r, b.im.ptr(), true, t, r, d);
        try sgemm(self, g, r, lp.gain[idx].qs, lp.gain[idx].d, r, true, b.ga.ptr(), d, 0, false, t, d, r);
        try sgemm(self, g, r, lp.forget[idx].qs, lp.forget[idx].d, r, true, b.fa.ptr(), d, 0, false, t, d, r);
        try self.gpu.launch(.ink_ctrl_combine, ceil(t * d, 256), 256, &.{ p(b.ga.ptr()), p(b.fa.ptr()), p(c), p(m), p(out), i(t * d) });
    }
}

fn convState(self: *const Engine, x: u64, state: u64, ch: usize, t: usize) !void {
    try self.gpu.launch(.ink_conv_state_b, ceil(ch, 256), 256, &.{ p(x), i(t), p(state), i(ch) });
}

fn convRes(self: *const Engine, xin: u64, w: u64, state: u64, x: u64, accumulate: bool, t: usize, parent: u64, staged: u64) !void {
    const d = self.cfg.n_embd;
    const grid = .{ ceil(d, 256), u(t) };
    const args = [_]cuda.Arg{ p(xin), p(w), p(state), p(x), i(accumulate), i(d) };
    if (parent != 0) {
        try self.gpu.launch2D(.ink_conv_res_tree, .{ ceil(d, 128), u(t) }, 128, &(args ++ [1]cuda.Arg{p(parent)}));
        if (staged != 0 and staged != xin) try self.gpu.copyD2D(staged, xin, t * d * F32);
    } else {
        try self.gpu.launch2D(.ink_conv_res_b, grid, 256, &(args ++ [2]cuda.Arg{ p(0), i(0) }));
        try convState(self, xin, state, d, t);
    }
}

pub fn enqueueChunk(self: *const Engine, t: usize, prof: anytype, verify: bool) !void {
    const b = &self.pre;
    const cfg = &self.cfg;
    const df = if (self.draft) |*draft| draft else null;
    const parent = if (verify) df.?.parent else 0;
    const taps = if (df) |draft| if (verify) draft.tree_feat else draft.feat else 0;
    const tap_stride = if (verify) t else PREFILL_CHUNK;
    const d = cfg.n_embd;
    const kvw = cfg.n_head_kv * cfg.head_dim;
    const qd = cfg.n_head * cfg.head_dim;
    const nr = cfg.n_head * cfg.n_rel;
    const qs = 2 * qd + nr;
    const nkc = cfg.n_head_kv * cfg.n_conv;
    const ss = cfg.n_head + 2 * nkc;
    const td = t * d;
    const slab_bytes = td * F32;
    const x = b.x.ptr();
    const n = [3]u64{ b.nrm.ptr(), b.nrm.sliceOffset(slab_bytes), b.nrm.sliceOffset(2 * slab_bytes) };
    const kraw = b.kraw.ptr();
    const vraw = b.vraw.ptr();
    const proj = b.proj.ptr();
    const fq = b.fq.at(0);
    const oq, const od = b.attq.at(0);
    const pre_attn = self.env.get("INKLING_PRE_ATTN");
    const mode = pre_attn orelse "";
    if (!verify) try profile.mark(prof, .start);
    try self.embed(if (verify) df.?.tokens else b.tokens.ptr(), x, t, true);
    try profile.mark(prof, .embed);

    var history: engine.BlockStates = .{};
    for (self.schedule, 0..) |pass, visit| {
        if (taps != 0) {
            for (dflash2.taps, 0..) |tap, j| {
                if (visit == tap) try self.gpu.copyD2D(taps + j * tap_stride * d * F32, x, slab_bytes);
            }
        }
        const stage = if (verify) df.?.staged[pass.slot] else null;
        const lw = self.w.layers[pass.phys];
        const slot = self.slots[pass.slot];
        if (pass.phys == cfg.core_start) try history.enter(self.gpu, pass.pass, x, b.xp.ptr(), b.xprev.ptr(), slab_bytes, false);
        const conv_k = slot.conv.ptr();
        const conv_v = slot.conv.sliceOffset(3 * kvw * F32);
        const conv_attn = slot.conv.sliceOffset(6 * kvw * F32);
        const conv_ffn = slot.conv.sliceOffset((6 * kvw + 3 * d) * F32);
        const looped = pass.pass > 0;
        if (looped) {
            var st = history.bank;
            try st.append(b.xprev.ptr());
            try self.mix(st.slice(), lw.lp.?.msg_query, 4, b.msg.ptr(), 0, @splat(0), .{ 0, 0 }, t);
        }
        const boundary = pass.phys % cfg.attn_res_block == 0;
        const inp_copy = if (boundary) dst: {
            if (history.pushed >= 8) return error.TooManyPrefillBlocks;
            const dst = b.blocks.sliceOffset(history.pushed * PREFILL_CHUNK * d * F32);
            history.pushed += 1;
            try self.gpu.copyD2D(dst, x, slab_bytes);
            break :dst dst;
        } else 0;

        const norms = if (lw.is_swa) [3]u64{ lw.attn_norm, lw.attn_norm, lw.attn_norm } else [3]u64{ lw.q_norm, lw.k_norm, lw.v_norm };
        const nqry: usize = if (lw.is_swa) 1 else 3;
        const shared = lw.is_swa and !looped;
        var states = history.blocks;
        try states.append(x);
        var items: [3]engine.Norm = undefined;
        if (!looped and lw.attn_res_query != 0) {
            const nw = [4]u64{ norms[0], if (lw.is_swa) 0 else norms[1], if (lw.is_swa) 0 else norms[2], 0 };
            try self.mix(states.slice(), lw.attn_res_query, nqry, b.a.ptr(), b.nrm.ptr(), nw, b.nq.at(0), t);
        } else {
            if (looped) {
                try self.mix(states.slice(), lw.attn_res_query, nqry, b.a.ptr(), 0, @splat(0), .{ 0, 0 }, t);
                var ctl: [3]engine.Control = undefined;
                for (&ctl, 0..) |*item, j| item.* = .{ j, b.a.sliceOffset(if (lw.is_swa) 0 else j * slab_bytes), b.msg.sliceOffset(j * slab_bytes), b.c.sliceOffset(j * slab_bytes) };
                try profile.mark(prof, .mix_norm_qkv_gemm);
                try controls(self, lw.lp.?, &ctl, t);
                try profile.mark(prof, .controls);
            }
            const count = if (looped) 3 else nqry;
            for (items[0..count], 0..) |*item, j| item.* = .{ if (looped) b.c.sliceOffset(j * slab_bytes) else x, norms[j], n[j], b.nq.at(j * td) };
            try self.norm(items[0..count], t, cfg.rms_eps);
        }
        const ik: usize = if (shared) 0 else 1;
        const iv: usize = if (shared) 0 else 2;
        const lkraw = if (stage) |s| s.kn else kraw;
        const lvraw = if (stage) |s| s.vn else vraw;
        var segs: [5]engine.Projection = undefined;
        try gemmImpl(self, self.qkvSegs(lw, b.nq.at(0), b.nq.at(ik * td), b.nq.at(iv * td), b.qrg.ptr(), lkraw, lvraw, &segs), d, t, verify);
        const sink_rows = cfg.n_head + if (lw.is_swa) @as(usize, 0) else 2 * nkc;
        try self.gpu.launch2D(.ink_mv_bf16b, .{ ceil(sink_rows, 8), u(t) }, 256, &.{
            .{ .MvB = self.sinkSegs(lw, .{ n[0], n[ik], n[iv] }, b.sink.ptr()) }, i(ss),
        });
        try profile.mark(prof, .mix_norm_qkv_gemm);
        const kb, const vb = self.kvBits(lw.is_swa);
        const prep_args = [_]cuda.Arg{
            p(b.qrg.ptr()),                          i(qs),                                   i(qd),                                          p(lkraw),       p(lvraw),
            p(lw.q_clip),                            p(lw.rel_clip),                          p(lw.k_conv),                                   p(lw.v_conv),   p(conv_k),
            p(conv_v),                               p(b.sink.sliceOffset(cfg.n_head * F32)), i(ss),                                          i(!lw.is_swa),  p(b.step.ptr()),
            p(if (stage) |s| s.k else slot.k.ptr()), p(if (stage) |s| s.v else slot.v.ptr()), i(if (verify) dflash2.stages else slot.kv_cap), i(!lw.is_swa),  f(cfg.qk_clip),
            f(cfg.rel_clip),                         f(cfg.log_scale_floor),                  f(cfg.log_scale_alpha),                         f(cfg.rms_eps), i(kb),
            i(vb),                                   i(slot.kv_fmt),                          p(0),                                           p(0),           p(0),
            i(0),
        };
        if (stage != null) {
            try self.gpu.launch2D(.ink_attn_prep_tree, .{ 64, u(t) }, 128, &(prep_args ++ [2]cuda.Arg{ p(parent), p(df.?.depth) }));
        } else {
            try self.gpu.launch2D(.ink_attn_prep_b, .{ 64, u(t) }, 128, &prep_args);
            try convState(self, kraw, conv_k, kvw, t);
            try convState(self, vraw, conv_v, kvw, t);
        }
        try profile.mark(prof, .kv_write);
        const window = if (lw.is_swa) cfg.n_swa else 0;
        const short = t <= 16 and !std.mem.eql(u8, mode, "prefill");
        const split = std.mem.eql(u8, mode, "split");
        if (stage) |s| {
            const splits = if (lw.is_swa) @min(self.attn_splits, ceil(cfg.n_swa, 64)) else self.attn_splits;
            try self.gpu.launch2D(.ink_attn_tree, .{ u(cfg.n_head_kv), splits }, 128, &.{
                p(b.qrg.ptr()),    p(b.qrg.sliceOffset(qd * F32)), p(slot.k.ptr()),   p(slot.v.ptr()),
                p(lw.rel_bias),    p(b.step.ptr()),                i(slot.kv_cap),    i(window),
                i(cfg.rel_extent), p(b.part.ptr()),                i(qs),             i(slot.kv_fmt),
                p(s.k),            p(s.v),                         i(dflash2.stages), p(df.?.depth),
                p(df.?.masks),     i(t),
            });
            try self.gpu.launch3D(.ink_attn_tree_reduce, .{ u(cfg.n_head_kv), u(t), 3 }, 128, &.{
                p(b.part.ptr()), p(b.sink.ptr()), p(b.qrg.sliceOffset((qd + nr) * F32)), p(b.att.ptr()), p(oq), p(od),
                p(b.step.ptr()), i(window),       i(t),                                  i(splits),      i(qs), i(ss),
            });
        } else if (short or split or std.mem.eql(u8, mode, "mma")) {
            const splits = if (short) self.attn_splits else PRE_SPLITS;
            const head = [_]cuda.Arg{
                p(b.qrg.ptr()),  p(b.qrg.sliceOffset(qd * F32)),        p(b.sink.ptr()), p(slot.k.ptr()),   p(slot.v.ptr()),
                p(lw.rel_bias),  p(b.qrg.sliceOffset((qd + nr) * F32)), p(b.att.ptr()),  p(oq),             p(od),
                p(b.step.ptr()), i(slot.kv_cap),                        i(window),       i(cfg.rel_extent), p(b.part.ptr()),
                p(b.cnt.ptr()),  i(qs),                                 i(ss),           i(slot.kv_fmt),
            };
            if (short and t > 1 and pre_attn == null) {
                try self.gpu.launch3D(.ink_attn_chain, .{ u(cfg.n_head_kv), splits, ceil(t, 5) }, 128, &(head ++ [_]cuda.Arg{i(t)}));
            } else {
                try self.gpu.launch3D(if (split) .ink_attn_split else .ink_attn_mma, .{ u(cfg.n_head_kv), splits, u(t) }, 128, &(head ++ [_]cuda.Arg{ p(0), p(0), p(0) }));
            }
        } else {
            const gqa = self.gpu.prefill_gqa;
            try self.gpu.launch2D(if (gqa) .ink_attn_prefill_gqa else .ink_attn_prefill, .{ ceil(t, 64), u(if (gqa) cfg.n_head_kv else cfg.n_head) }, if (gqa) 384 else 128, &.{
                p(b.qrg.ptr()),  i(qs),          i(qd),             i(qd + nr),
                p(b.sink.ptr()), i(ss),          p(slot.k.ptr()),   p(slot.v.ptr()),
                i(slot.kv_cap),  i(window),      i(cfg.rel_extent), p(lw.rel_bias),
                p(b.step.ptr()), i(t),           p(b.att.ptr()),    p(oq),
                p(od),           i(slot.kv_fmt),
            });
        }
        try profile.mark(prof, .attn_prefill);
        const lproj = if (stage) |s| s.an else proj;
        try gemmImpl(self, &.{.{ .w = lw.wo, .x = .{ oq, od }, .y = lproj, .n = d, .ldy = d }}, qd, t, verify);
        try profile.mark(prof, .o_proj_gemm);
        if (boundary) try history.blocks.append(inp_copy);
        try convRes(self, lproj, lw.attn_post_conv, conv_attn, x, !boundary, t, parent, if (stage) |s| s.an else 0);

        try profile.mark(prof, .moe_combine_conv);
        states = history.blocks;
        try states.append(x);
        if (looped) {
            try self.mix(states.slice(), lw.ffn_res_query, 1, b.f.ptr(), 0, @splat(0), .{ 0, 0 }, t);
            try profile.mark(prof, .mix_norm_qkv_gemm);
            try controls(self, lw.lp.?, &.{.{ 3, b.f.ptr(), b.msg.sliceOffset(3 * slab_bytes), b.f2.ptr() }}, t);
            try profile.mark(prof, .controls);
            try self.norm(&.{.{ b.f2.ptr(), lw.ffn_norm, b.fnorm.ptr(), fq }}, t, cfg.rms_eps);
        } else {
            try self.mix(states.slice(), lw.ffn_res_query, 1, b.f.ptr(), b.fnorm.ptr(), .{ lw.ffn_norm, 0, 0, 0 }, fq, t);
        }

        try profile.mark(prof, .mix_norm_qkv_gemm);
        const k = self.top_k;
        const na = t * k;
        const ad = weights.ExpertFmt.adPair(lw.gate_up.fmt, lw.down.fmt);
        const fast_tree_ad = verify and ad and t <= 17 and !self.env.contains("INKLING_NO_TREE_MOE_FAST");
        const split_small: usize = blk: {
            if (self.env.get("INKLING_TREE_MOE_SPLIT")) |raw| {
                if (std.fmt.parseInt(usize, raw, 10)) |v| break :blk @min(v, 17) else |_| {}
            }
            break :blk 8;
        };
        if (verify and t <= 17 and !self.env.contains("INKLING_NO_ROUTER_B")) {
            try self.gpu.launch(.ink_router_tree, u(cfg.n_expert), 192, &.{ p(b.fnorm.ptr()), p(lw.router), p(b.rlog.ptr()), i(cfg.n_expert), i(t) });
        } else if (t <= (if (verify) @as(usize, 17) else 16) and !self.env.contains("INKLING_NO_ROUTER_B")) {
            try self.gpu.launch2D(.ink_router_b, .{ u(cfg.n_expert), u(t) }, 192, &.{ p(b.fnorm.ptr()), p(lw.router), p(b.rlog.ptr()), i(cfg.n_expert) });
        } else {
            try sgemm(self, b.fnorm.ptr(), d, lw.router, 0, d, false, b.rlog.ptr(), cfg.n_expert, 0, false, t, cfg.n_expert, d);
        }

        const hq, const hd = b.hq.at(0);
        if (k == 8 and lw.gate_up.fmt != .q3_3090 and !verify and t <= MOE_B_MAX and !self.env.contains("INKLING_NO_MOE_B")) {
            try self.gpu.launch(.ink_topk_b, u(t), 32, &.{
                p(b.rlog.ptr()), p(lw.probs_bias), p(b.sel.ptr()), p(b.wts.ptr()), i(cfg.n_expert), i(k), f(cfg.expert_weights_scale),
            });
            try profile.mark(prof, .router_sort);
            if (self.moe_blocks > 0 and lw.gate_up.fmt.tuned() and lw.down.fmt.tuned()) {
                try self.gpu.launch(if (t <= 4) .ink_moe8b4 else .ink_moe8b8, self.moe_blocks, 256, &.{
                    lw.gate_up.kernel(),                        lw.down.kernel(), p(fq[0]),       p(fq[1]),              p(b.sel.ptr()),   p(b.wts.ptr()),
                    i(t),                                       p(b.bh.ptr()),    p(b.bhq.ptr()), p(b.bhd.ptr()),        p(b.ya.ptr()),    p(lw.ffn_post_conv),
                    p(conv_ffn),                                p(x),             p(0),           p(self.act.bar.ptr()), f(cfg.situ_beta), f(cfg.situ_linear_beta),
                    p(if (self.moe_b_tl) |tl| tl.ptr() else 0), p(0),             i(0),
                });
            } else {
                const un = b.alist.ptr();
                try self.gpu.launch(.ink_moe_union_genb, 1, 64, &.{ p(b.sel.ptr()), i(t), p(un) });
                const gu, const dn = weights.ExpertFmt.genbKernels(lw.gate_up.fmt, lw.down.fmt);
                try self.gpu.launch2D(gu, .{ u(cfg.n_ff_exp / 16), u(8 * t) }, 256, &.{
                    lw.gate_up.kernel(), p(fq[0]), p(fq[1]), p(un), p(hq), p(hd), f(cfg.situ_beta), f(cfg.situ_linear_beta),
                });
                try self.gpu.launch2D(dn, .{ u(d / 64), u(8 * t) }, 256, &.{ lw.down.kernel(), p(hq), p(hd), p(un), p(b.ya.ptr()) });
                try self.gpu.launch(.ink_moe_sum_genb, u(d / 8), 256, &.{
                    lw.down.kernel(),    p(b.ya.ptr()), p(b.sel.ptr()), p(b.wts.ptr()), i(t),
                    p(lw.ffn_post_conv), p(conv_ffn),   p(x),           p(0),           p(0),
                    i(0),
                });
            }
            try profile.mark(prof, .moe_prefill_gemm);
            continue;
        }
        if (fast_tree_ad) {
            try self.gpu.launch(.ink_topk_route_tree, 1, 576, &.{
                p(b.rlog.ptr()),  p(lw.probs_bias),  p(b.sel.ptr()),  p(b.wts.ptr()), p(b.alist.ptr()), p(b.inv.ptr()),
                p(b.tiles.ptr()), p(b.ntiles.ptr()), i(cfg.n_expert), i(k),           i(t),             f(cfg.expert_weights_scale),
                i(split_small),
            });
        } else {
            try self.gpu.launch(.ink_topk_b, u(t), 32, &.{
                p(b.rlog.ptr()), p(lw.probs_bias), p(b.sel.ptr()), p(b.wts.ptr()), i(cfg.n_expert), i(k), f(cfg.expert_weights_scale),
            });
            try self.gpu.launch(.ink_moe_route, 1, 1024, &.{ p(b.sel.ptr()), i(na), i(k), p(b.alist.ptr()), p(b.inv.ptr()), p(b.tiles.ptr()), p(b.ntiles.ptr()) });
        }
        try profile.mark(prof, .router_sort);
        const max_tiles = u(@min(na, na / 64 + cfg.n_expert));
        const q3 = lw.gate_up.fmt == .q3_3090;
        if (q3) {
            const short_moe = t <= 32;
            const groups = if (short_moe) @min(max_tiles, 16) else max_tiles;
            try self.gpu.launch2D(if (short_moe) .ink_moe_gate_up_tree_q3_3090 else .ink_moe_gate_up_g_q3_3090, .{ ceil(cfg.n_ff_exp, 32), groups }, 128, &.{
                lw.gate_up.kernel(),        .{ .Planes = fq }, p(b.alist.ptr()),        p(b.tiles.ptr()), p(b.ntiles.ptr()),
                .{ .Planes = .{ hq, hd } }, f(cfg.situ_beta),  f(cfg.situ_linear_beta),
            });
            try self.gpu.launch2D(if (short_moe) .ink_moe_down_tree_q3_3090 else .ink_moe_down_g_q3_3090, .{ ceil(d, 64), groups }, 128, &.{
                lw.down.kernel(), .{ .Planes = .{ hq, hd } }, p(b.tiles.ptr()), p(b.ntiles.ptr()), p(b.ya.ptr()),
            });
        } else if (fast_tree_ad and split_small == 8) {
            const max_u = u(@min(na, cfg.n_expert + na / 9));
            try self.gpu.launch2D(.ink_moe_gate_up_tree_ad_u, .{ u(cfg.n_ff_exp / 16), max_u }, 256, &.{
                lw.gate_up.kernel(), p(fq[0]), p(fq[1]),         p(b.alist.ptr()),        p(b.tiles.ptr()), p(b.ntiles.ptr()),
                p(hq),               p(hd),    f(cfg.situ_beta), f(cfg.situ_linear_beta),
            });
            try self.gpu.launch2D(.ink_moe_down_tree_ad_u, .{ u(d / 64), max_u }, 256, &.{
                lw.down.kernel(), p(hq), p(hd), p(b.tiles.ptr()), p(b.ntiles.ptr()), p(b.ya.ptr()),
            });
        } else if (fast_tree_ad) {
            const max_small = if (split_small == 0) @as(u32, 0) else u(@min(na, cfg.n_expert));
            const max_large = u(@min(na / (split_small + 1), cfg.n_expert));
            const large_mma = t <= 16 and !self.env.contains("INKLING_TREE_MOE_LARGE_DP4A");
            if (max_small > 0) {
                try self.gpu.launch2D(.ink_moe_gate_up_tree_ad_s, .{ u(cfg.n_ff_exp / 32), max_small }, 512, &.{
                    lw.gate_up.kernel(), p(fq[0]), p(fq[1]),         p(b.alist.ptr()),        p(b.tiles.ptr()), p(b.ntiles.ptr()),
                    p(hq),               p(hd),    f(cfg.situ_beta), f(cfg.situ_linear_beta),
                });
            }
            if (max_large > 0) {
                try self.gpu.launch2D(if (large_mma) .ink_moe_gate_up_tree_ad_m16 else .ink_moe_gate_up_tree_ad_l, .{ u(cfg.n_ff_exp / 32), max_large }, if (large_mma) 128 else 256, &.{
                    lw.gate_up.kernel(), p(fq[0]), p(fq[1]),         p(b.alist.ptr()),        p(b.tiles.ptr()), p(b.ntiles.ptr()),
                    p(hq),               p(hd),    f(cfg.situ_beta), f(cfg.situ_linear_beta),
                });
            }
            if (max_small > 0) {
                try self.gpu.launch2D(.ink_moe_down_tree_ad_s, .{ u(d / 64), max_small }, 256, &.{
                    lw.down.kernel(), p(hq), p(hd), p(b.tiles.ptr()), p(b.ntiles.ptr()), p(b.ya.ptr()),
                });
            }
            if (max_large > 0) {
                try self.gpu.launch2D(if (large_mma) .ink_moe_down_tree_ad_m16 else .ink_moe_down_tree_ad_l, .{ u(d / 64), max_large }, if (large_mma) 128 else 256, &.{
                    lw.down.kernel(), p(hq), p(hd), p(b.tiles.ptr()), p(b.ntiles.ptr()), p(b.ya.ptr()),
                });
            }
        } else {
            const gu: cuda.Kernel = if (verify) (if (ad) .ink_moe_gate_up_tree_ad else .ink_moe_gate_up_tree) else if (ad) .ink_moe_gate_up_g_ad else .ink_moe_gate_up_g;
            const dn: cuda.Kernel = if (verify) (if (ad) .ink_moe_down_tree_ad else .ink_moe_down_tree) else if (ad) .ink_moe_down_g_ad else .ink_moe_down_g;
            try self.gpu.launch2D(gu, .{ u(cfg.n_ff_exp / 32), max_tiles }, 128, &.{
                lw.gate_up.kernel(), p(fq[0]), p(fq[1]),         p(b.alist.ptr()),        p(b.tiles.ptr()), p(b.ntiles.ptr()),
                p(hq),               p(hd),    f(cfg.situ_beta), f(cfg.situ_linear_beta),
            });
            try self.gpu.launch2D(dn, .{ u(d / 64), max_tiles }, 128, &.{ lw.down.kernel(), p(hq), p(hd), p(b.tiles.ptr()), p(b.ntiles.ptr()), p(b.ya.ptr()) });
        }
        try profile.mark(prof, .moe_prefill_gemm);
        const lys = if (stage) |s| s.fnorm else b.ysum.ptr();
        try self.gpu.launch2D(.ink_moe_combine, .{ ceil(d, 256), u(t) }, 256, &.{
            p(b.ya.ptr()), p(b.inv.ptr()), p(b.sel.ptr()), p(b.wts.ptr()), p(lw.down.scale), p(lys), i(d), i(k),
        });
        try convRes(self, lys, lw.ffn_post_conv, conv_ffn, x, true, t, parent, if (stage) |s| s.fnorm else 0);
        if (verify and df.?.options.probe and visit + 1 == 17) try df.?.probe(self, t);
        try profile.mark(prof, .moe_combine_conv);
    }
    try history.blocks.append(x);
    try self.mix(history.blocks.slice(), self.w.output_res_query, 1, b.f.ptr(), b.fnorm.ptr(), .{ self.w.output_norm, 0, 0, 0 }, fq, t);
    if (taps != 0) try self.gpu.copyD2D(taps + 3 * tap_stride * d * F32, b.fnorm.ptr(), slab_bytes);
    try profile.mark(prof, .lm_head);
}

fn chunkLogits(self: *Engine, t: usize, pos: usize, out: LogitsCallback) !void {
    const b = &self.pre;
    const nv = self.cfg.n_vocab;
    const nvu = self.cfg.n_vocab_unpadded;
    const cap = self.cfg.final_softcap;
    if (b.logits == null) b.logits = try self.bufs.floats(LOGIT_ROWS * nv);
    const lg = b.logits.?.ptr();
    const allocator = self.gpu.allocator;
    var r0: usize = 0;
    while (r0 < t) : (r0 += LOGIT_ROWS) {
        const rows = @min(LOGIT_ROWS, t - r0);
        try gemmImpl(self, &.{.{ .w = self.w.output, .x = b.fq.at(r0 * self.cfg.n_embd), .y = lg, .n = nv, .ldy = nv }}, self.cfg.n_embd, rows, false);
        const values = try self.gpu.readF32(lg, rows * nv);
        defer allocator.free(values);
        for (0..rows) |r| {
            const row = values[r * nv ..][0..nvu];
            for (row) |*z| z.* = cap * (if (builtin.os.tag == .linux) tanhf(z.* / cap) else std.math.tanh(z.* / cap));
            try out.call(out.context, pos + r0 + r, row);
        }
    }
}
