const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const engine = @import("engine.zig");
const prefill = @import("prefill.zig");

const Engine = engine.Engine;
const p = engine.p;
const i = engine.i;
const u = engine.u;
const f = engine.f;
const ceil = engine.ceil;
const F32 = @sizeOf(f32);

pub const MAX_STREAMS = 8;

const Seq = struct { token: u32, pos: usize };

pub const Buffers = struct {
    rt: cuda.DevBuf,
    steps: cuda.DevBuf,
    sampling: cuda.DevBuf,
    rings: cuda.DevBuf,
    mask_on: cuda.DevBuf,
    masks: cuda.DevBuf,
    seqs: [MAX_STREAMS]?Seq = @splat(null),
    graphs: [MAX_STREAMS]?cuda.Graph = @splat(null),

    pub fn init(b: *engine.Buffers, cfg: *const core.Config, n: usize) !Buffers {
        return .{
            .rt = try b.alloc(MAX_STREAMS * 2 * F32),
            .steps = try b.alloc(MAX_STREAMS * 4 * F32),
            .sampling = try b.alloc(n * @sizeOf(engine.Sampling)),
            .rings = try b.alloc(n * engine.PEN_RING * F32),
            .mask_on = try b.alloc(n * F32),
            .masks = try b.alloc(n * ceil(cfg.n_vocab_unpadded, 32) * F32),
        };
    }

    pub fn deinit(self: *Buffers) void {
        for (&self.graphs) |*entry| if (entry.*) |*graph| graph.deinit();
    }
};

pub fn nStreams(self: *const Engine) usize {
    return self.streams.len;
}

pub fn selectStream(self: *Engine, slot_idx: usize) !void {
    if (slot_idx >= self.nStreams()) return error.InvalidStreamIndex;
    if (slot_idx == self.stream) return;
    try self.gpu.sync();
    for (self.slots, self.slot_bufs) |*slot, full| slot.* = full.stream(slot_idx, self.nStreams());
    self.stream = slot_idx;
}

pub fn begin(self: *Engine, slot_idx: usize, tokens: []const u32, images: []const engine.ImagePlacement, sampling: *const engine.Sampling) !usize {
    if (!self.use_graph) return error.GenerationNeedsCudaGraph;
    try self.validatePrompt(tokens, images);
    if (tokens.len >= self.n_ctx) return error.ContextExceeded;
    if (self.env.contains("INKLING_NO_PREFILL")) return error.ParallelNeedsPrefill;
    try self.selectStream(slot_idx);
    self.par.seqs[slot_idx] = null;
    try self.write(self.par.sampling.sliceOffset(slot_idx * @sizeOf(engine.Sampling)), std.mem.asBytes(sampling));
    try self.seedRing(self.par.rings.sliceOffset(slot_idx * engine.PEN_RING * F32), tokens, sampling);
    try self.parMask(slot_idx, null);
    const reused = try self.preparePromptMm(tokens, images, false);
    errdefer self.invalidateStream();
    try self.gpu.sync();
    self.par.seqs[slot_idx] = .{ .token = tokens[tokens.len - 1], .pos = tokens.len - 1 };
    return reused;
}

pub fn mask(self: *Engine, slot_idx: usize, bits: ?[]const u32) !void {
    if (slot_idx >= self.nStreams()) return error.InvalidStreamIndex;
    if (bits) |words| {
        try self.validateMask(words);
        try self.write(self.par.masks.sliceOffset(slot_idx * words.len * F32), std.mem.sliceAsBytes(words));
    }
    try self.write(self.par.mask_on.sliceOffset(slot_idx * F32), std.mem.asBytes(&@as(u32, @intFromBool(bits != null))));
}

pub fn reusable(self: *const Engine, slot_idx: usize, tokens: []const u32) usize {
    if (slot_idx >= self.nStreams()) return 0;
    return self.reusablePrompt(slot_idx, tokens[0..tokens.len -| 1], &.{});
}

pub fn room(self: *const Engine, slot_idx: usize) usize {
    if (slot_idx >= self.nStreams()) return 0;
    return if (self.par.seqs[slot_idx]) |seq| self.n_ctx - seq.pos else 0;
}

fn enqueue(self: *const Engine, rows: usize, logits: u64) !void {
    const par = &self.par;
    const nv = self.cfg.n_vocab;
    const vocab = self.cfg.n_vocab_unpadded;
    try prefill.enqueueChunk(self, rows, null, .{ .rt = par.rt.ptr() });
    try prefill.enqueueHead(self, logits, 0, rows);
    if (self.cfg.final_softcap > 0) try self.gpu.launch(.ink_softcap, ceil(rows * nv, 256), 256, &.{ p(logits), i(rows * nv), f(self.cfg.final_softcap) });
    try self.gpu.launch2D(.ink_apply_mask_rows, .{ ceil(vocab, 1024), u(rows) }, 1024, &.{
        p(logits), i(nv), i(vocab), p(par.mask_on.ptr()), p(par.masks.ptr()), i(self.maskWords()), p(par.rt.ptr()),
    });
    try self.gpu.launch(.ink_sample_rows, u(rows), 1024, &.{
        p(logits), i(nv), i(vocab), p(par.sampling.ptr()), p(par.steps.ptr()), p(self.hist.devPtr()), p(par.rings.ptr()), p(par.rt.ptr()),
    });
}

pub fn step(self: *Engine, active_slots: []const usize, out_tokens: []u32) !void {
    const rows = active_slots.len;
    if (rows == 0 or rows > self.nStreams() or out_tokens.len != rows) return error.InvalidParallelBatch;
    var ids: [MAX_STREAMS]u32 = undefined;
    var routes: [MAX_STREAMS][2]u32 = undefined;
    var steps: [MAX_STREAMS][4]u32 = undefined;
    for (active_slots, 0..) |slot_idx, row| {
        if (slot_idx >= self.nStreams()) return error.InvalidStreamIndex;
        if (std.mem.indexOfScalar(usize, active_slots[0..row], slot_idx) != null) return error.DuplicateStream;
        const seq = self.par.seqs[slot_idx] orelse return error.StreamNotStarted;
        if (seq.pos >= self.n_ctx) return error.ContextExceeded;
        ids[row] = seq.token;
        routes[row] = .{ u(slot_idx), u(seq.pos) };
        steps[row] = .{ seq.token, u(seq.pos), u(row), 0 };
        try self.streams[slot_idx].tokens.ensureUnusedCapacity(self.gpu.allocator, 1);
    }
    const logits = try prefill.logitRows(self);
    const g = self.gpu;
    const par = &self.par;
    try self.write(self.pre.tokens.ptr(), std.mem.sliceAsBytes(ids[0..rows]));
    try self.write(par.rt.ptr(), std.mem.sliceAsBytes(routes[0..rows]));
    try self.write(par.steps.ptr(), std.mem.sliceAsBytes(steps[0..rows]));
    const graph = &par.graphs[rows - 1];
    if (graph.* == null) {
        try g.sync();
        try cuda.Graph.beginCapture(g.stream);
        const result = enqueue(self, rows, logits);
        var captured = cuda.Graph.endCaptureInstantiate(g.stream) catch |err| {
            try result;
            return err;
        };
        errdefer captured.deinit();
        try result;
        graph.* = captured;
    }
    errdefer {
        g.sync() catch {};
        for (active_slots) |slot_idx| {
            self.streams[slot_idx].tokens.clearRetainingCapacity();
            self.streams[slot_idx].snap_tokens.clearRetainingCapacity();
            par.seqs[slot_idx] = null;
        }
    }
    try graph.*.?.launch(g.stream);
    try g.sync();
    self.draft_ready = false;
    for (active_slots, out_tokens, 0..) |slot_idx, *token, row| {
        const id: u32 = @intCast(self.hist.readVolatileI32(row));
        if (id >= self.cfg.n_vocab_unpadded) return error.InvalidSampledToken;
        const seq = &par.seqs[slot_idx].?;
        self.streams[slot_idx].tokens.appendAssumeCapacity(seq.token);
        seq.* = .{ .token = id, .pos = seq.pos + 1 };
        token.* = id;
    }
}
