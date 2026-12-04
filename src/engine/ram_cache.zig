const std = @import("std");
const cuda = @import("cuda");
const engine = @import("engine.zig");

pub const STAGING_BYTES: usize = 32 << 20;
pub const MIN_PROMPT_TOKENS: usize = 1024;

pub const Anchor = enum { prompt, turn };
pub const DraftKind = enum { none, dflash2, dspark };
pub const Source = enum { none, gpu, ram };

pub const Query = struct {
    scope: u64 = 0,
    head: []const u32,
    images: []const engine.ImagePlacement,
    draft: DraftKind,
};

pub const Hit = struct { entry_id: u64, anchor: Anchor, len: usize };

pub const Telemetry = struct {
    source: Source = .none,
    anchor: ?Anchor = null,
    cached_tokens: usize = 0,
    restore_bytes: usize = 0,
    restore_ns: u64 = 0,
    save_bytes: usize = 0,
    save_ns: u64 = 0,
    pool_bytes: usize = 0,
    evicted: usize = 0,
};

pub const DraftLayer = struct {
    k: u64,
    v: u64,
    cap: usize,
    window: ?usize,
    row_bytes: usize,
};

pub const Segment = struct { gpu_addr: u64, host_offset: usize, len: usize };

pub const CopyPlan = struct {
    bytes: usize = 0,
    sink: ?struct { ctx: *anyopaque, emit: *const fn (*anyopaque, Segment) anyerror!void } = null,

    fn segment(self: *CopyPlan, address: u64, len: usize) !void {
        if (len == 0) return;
        if (self.sink) |sink| try sink.emit(sink.ctx, .{ .gpu_addr = address, .host_offset = self.bytes, .len = len });
        self.bytes += len;
    }

    fn ring(self: *CopyPlan, address: u64, cap: usize, row_bytes: usize, start: usize, end: usize) !void {
        for (ringSegments(address, cap, row_bytes, start, end, self.bytes)) |part| try self.segment(part.gpu_addr, part.len);
    }

    fn kv(self: *CopyPlan, address: u64, cap: usize, heads: usize, format: engine.KvType, start: usize, end: usize) !void {
        const planes = kvPlanes(format);
        for (0..heads) |head| {
            var base = address + head * cap * format.headBytes();
            for (planes) |row_bytes| {
                try self.ring(base, cap, row_bytes, start, end);
                base += cap * row_bytes;
            }
        }
    }

    fn targetKv(self: *CopyPlan, slot: engine.Slot, heads: usize, start: usize, end: usize) !void {
        try self.kv(slot.k.ptr(), slot.kv_cap, heads, @fromBackingInt(@intCast(slot.kv_fmt & 15)), start, end);
        try self.kv(slot.v.ptr(), slot.kv_cap, heads, @fromBackingInt(@intCast(slot.kv_fmt >> 4)), start, end);
    }

    fn draftKv(self: *CopyPlan, layer: DraftLayer, start: usize, end: usize) !void {
        try self.ring(layer.k, layer.cap, layer.row_bytes, start, end);
        try self.ring(layer.v, layer.cap, layer.row_bytes, start, end);
    }
};

fn kvPlanes(format: engine.KvType) []const usize {
    return switch (format) {
        .f16 => &.{256},
        .q8 => &.{ 128, 8 },
        .q6 => &.{ 64, 32, 8 },
        .q5 => &.{ 64, 16, 8 },
        .q4 => &.{ 64, 8 },
    };
}

fn ringSegments(address: u64, cap: usize, row_bytes: usize, start: usize, end: usize, host_offset: usize) [2]Segment {
    const row = start % cap;
    const first = @min(end - start, cap - row);
    return .{
        .{ .gpu_addr = address + row * row_bytes, .host_offset = host_offset, .len = first * row_bytes },
        .{ .gpu_addr = address, .host_offset = host_offset + first * row_bytes, .len = (end - start - first) * row_bytes },
    };
}

const Layout = struct {
    region: union(enum) { full: usize, tail: bool },
    end: usize,
    draft: DraftKind,

    fn plan(self: Layout, e: *const engine.Engine, copy: *CopyPlan) !void {
        for (e.schedule) |pass| {
            const slot = e.slots[pass.slot];
            const swa = e.cfg.is_swa[pass.phys];
            switch (self.region) {
                .full => |start| if (!swa) try copy.targetKv(slot, e.cfg.n_head_kv, start, self.end),
                .tail => |snap| {
                    if (swa) try copy.targetKv(slot, e.cfg.n_head_kv, self.end -| e.cfg.n_swa, self.end);
                    try copy.segment(if (snap) e.snapConv(pass.slot) else slot.conv.ptr(), slot.conv.bytes);
                },
            }
        }
        switch (self.draft) {
            .none => {},
            .dflash2 => if (self.region == .tail) {
                const draft = &e.draft.?;
                for (0..draft.layers.len) |index| {
                    const layer = draft.cacheLayer(index);
                    try copy.draftKv(layer, self.end -| layer.window.?, self.end);
                }
            },
            .dspark => {
                const draft = &e.ds.?.model;
                for (0..draft.layers.len) |index| {
                    const layer = draft.cacheLayer(index);
                    switch (self.region) {
                        .full => |start| if (layer.window == null) try copy.draftKv(layer, start, self.end),
                        .tail => if (layer.window) |window| try copy.draftKv(layer, self.end -| window, self.end),
                    }
                }
                if (self.region == .tail) {
                    const recurrent = draft.cacheRecurrent(self.region.tail);
                    try copy.segment(recurrent.ptr(), recurrent.bytes);
                }
            },
        }
    }

    fn size(self: Layout, e: *const engine.Engine) usize {
        var copy: CopyPlan = .{};
        self.plan(e, &copy) catch unreachable;
        return copy.bytes;
    }
};

const Transfer = struct {
    stream: cuda.Stream,
    staging: []u8,
    payload: union(enum) { save: []u8, restore: []const u8, verify: []const u8 },
    start: usize = 0,
    filled: usize = 0,

    fn copy(ctx: *anyopaque, part: Segment) !void {
        const self: *Transfer = @ptrCast(@alignCast(ctx));
        var offset: usize = 0;
        while (offset < part.len) {
            const len = @min(part.len - offset, self.staging.len - self.filled);
            const chunk = self.staging[self.filled..][0..len];
            const address = part.gpu_addr + offset;
            std.debug.assert(part.host_offset + offset == self.start + self.filled);
            switch (self.payload) {
                .save, .verify => try self.stream.copyD2H(chunk, address),
                .restore => |src| {
                    @memcpy(chunk, src[part.host_offset + offset ..][0..len]);
                    try self.stream.copyH2D(address, chunk);
                },
            }
            offset += len;
            self.filled += len;
            if (self.filled == self.staging.len) try self.flushBatch();
        }
    }

    fn flushBatch(self: *Transfer) !void {
        if (self.filled == 0) return;
        try self.stream.sync();
        switch (self.payload) {
            .save => |dst| @memcpy(dst[self.start..][0..self.filled], self.staging[0..self.filled]),
            .restore => {},
            .verify => |expected| if (!std.mem.eql(u8, expected[self.start..][0..self.filled], self.staging[0..self.filled]))
                return error.RamCacheBytesMismatch,
        }
        self.start += self.filled;
        self.filled = 0;
    }
};

const TailData = struct {
    bytes: []u8,
    draft_kind: DraftKind,
};

const Entry = struct {
    next: ?*Entry = null,
    id: u64,
    scope: u64,
    generation: u64,
    last_used: u64,
    pinned: bool = false,
    tokens: []u64,
    base_len: usize,
    base_anchor: Anchor = .prompt,
    turn_len: usize,
    full_prefix: []u8,
    full_delta: ?[]u8 = null,
    base_tail: TailData,
    turn_tail: ?TailData = null,

    fn bytes(self: *const Entry) usize {
        return @sizeOf(Entry) + self.tokens.len * @sizeOf(u64) + self.full_prefix.len + self.base_tail.bytes.len +
            if (self.turn_tail) |tail| self.full_delta.?.len + tail.bytes.len else 0;
    }
};

pub const Pool = struct {
    allocator: std.mem.Allocator,
    staging: cuda.HostMapped,
    ready: cuda.Event,
    budget_bytes: usize,
    generation: u64,
    bytes: usize = STAGING_BYTES,
    entries: ?*Entry = null,
    clock: u64 = 0,
    next_id: u64 = 1,

    pub fn init(gpu: *const cuda.Gpu, budget_bytes: usize, generation: u64) !?Pool {
        if (budget_bytes == 0) return null;
        if (budget_bytes < STAGING_BYTES + (64 << 20)) return error.RamCacheBudgetTooSmall;
        var staging = try gpu.allocHostMappedUninit(STAGING_BYTES);
        errdefer staging.deinit();
        return .{
            .allocator = gpu.allocator,
            .staging = staging,
            .ready = try gpu.createEvent(),
            .budget_bytes = budget_bytes,
            .generation = generation,
        };
    }

    pub fn deinit(self: *Pool) void {
        self.clear(self.generation);
        self.ready.deinit();
        self.staging.deinit();
    }

    pub fn clear(self: *Pool, generation: u64) void {
        while (self.entries != null) self.remove(&self.entries);
        self.generation = generation;
    }

    fn remove(self: *Pool, link: *?*Entry) void {
        const entry = link.*.?;
        link.* = entry.next;
        self.bytes -= entry.bytes();
        self.allocator.free(entry.tokens);
        self.allocator.free(entry.full_prefix);
        self.allocator.free(entry.base_tail.bytes);
        if (entry.turn_tail) |tail| {
            self.allocator.free(tail.bytes);
            self.allocator.free(entry.full_delta.?);
        }
        self.allocator.destroy(entry);
    }

    fn lookup(self: *const Pool, id: u64) ?*Entry {
        var link = self.entries;
        while (link) |entry| : (link = entry.next) if (entry.id == id) return entry;
        return null;
    }

    fn tick(self: *Pool) u64 {
        self.clock += 1;
        return self.clock;
    }

    fn canFit(self: *const Pool, extra: usize) bool {
        if (extra <= self.budget_bytes - self.bytes) return true;
        var protected = STAGING_BYTES;
        var link = self.entries;
        while (link) |entry| : (link = entry.next) {
            if (entry.pinned) protected += entry.bytes();
        }
        return extra <= self.budget_bytes - protected;
    }

    fn evictFor(self: *Pool, extra: usize, telemetry: *Telemetry) void {
        while (extra > self.budget_bytes - self.bytes) {
            var oldest: ?*?*Entry = null;
            var cursor = &self.entries;
            while (cursor.*) |entry| : (cursor = &entry.next) {
                if (entry.pinned) continue;
                if (oldest == null or entry.last_used < oldest.?.*.?.last_used) oldest = cursor;
            }
            self.remove(oldest.?);
            telemetry.evicted += 1;
        }
    }

    pub fn find(self: *const Pool, query: Query) ?Hit {
        if (query.images.len != 0) return null;
        var best: ?Hit = null;
        var latest: u64 = 0;
        var link = self.entries;
        while (link) |entry| : (link = entry.next) {
            if (entry.scope != query.scope or entry.generation != self.generation) continue;
            for ([_]Anchor{ .turn, .prompt }) |anchor| {
                const tail, const len = if (anchor == entry.base_anchor)
                    .{ entry.base_tail, entry.base_len }
                else if (anchor == .turn)
                    .{ entry.turn_tail orelse continue, entry.turn_len }
                else
                    continue;
                if (!compatible(tail.draft_kind, query.draft)) continue;
                if (best) |old| {
                    if (old.len > len) continue;
                    if (old.len == len and (old.anchor == anchor and latest >= entry.last_used or old.anchor == .turn and anchor == .prompt)) continue;
                }
                if (len > query.head.len) continue;
                for (entry.tokens[0..len], query.head[0..len]) |a, b| {
                    if (a != b) break;
                } else {
                    best = .{ .entry_id = entry.id, .anchor = anchor, .len = len };
                    latest = entry.last_used;
                }
            }
        }
        return best;
    }

    pub fn pin(self: *Pool, id: u64) void {
        self.lookup(id).?.pinned = true;
    }

    pub fn unpin(self: *Pool, id: u64) void {
        const entry = self.lookup(id).?;
        entry.pinned = false;
        entry.last_used = self.tick();
    }

    pub fn tokens(self: *const Pool, hit: Hit) []const u64 {
        return self.lookup(hit.entry_id).?.tokens[0..hit.len];
    }

    pub fn contains(self: *const Pool, id: u64) bool {
        return self.lookup(id) != null;
    }

    pub fn promptId(self: *const Pool, scope: u64, ids: []const u64, draft: DraftKind) ?u64 {
        var link = self.entries;
        while (link) |entry| : (link = entry.next) {
            if (entry.scope == scope and entry.generation == self.generation and entry.base_anchor == .prompt and entry.base_len == ids.len and
                compatible(entry.base_tail.draft_kind, draft) and std.mem.eql(u64, entry.tokens[0..entry.base_len], ids))
                return entry.id;
        }
        return null;
    }

    pub fn savePrompt(self: *Pool, e: *const engine.Engine, scope: u64, ids: []const u64, draft: DraftKind, telemetry: *Telemetry) !?u64 {
        if (self.promptId(scope, ids, draft)) |id| {
            const entry = self.lookup(id).?;
            if (!entry.pinned) entry.last_used = self.tick();
            return id;
        }
        return self.saveFresh(e, scope, ids, draft, .prompt, telemetry);
    }

    pub fn saveFresh(self: *Pool, e: *const engine.Engine, scope: u64, ids: []const u64, draft: DraftKind, anchor: Anchor, telemetry: *Telemetry) !?u64 {
        if (ids.len < MIN_PROMPT_TOKENS) return null;
        const full: Layout = .{ .region = .{ .full = 0 }, .end = ids.len, .draft = draft };
        const tail: Layout = .{ .region = .{ .tail = anchor == .prompt }, .end = ids.len, .draft = draft };
        const full_bytes = full.size(e);
        const tail_bytes = tail.size(e);
        const extra = @sizeOf(Entry) + ids.len * @sizeOf(u64) + full_bytes + tail_bytes;
        if (!self.canFit(extra)) return null;

        const entry = self.allocator.create(Entry) catch return null;
        var committed = false;
        defer if (!committed) self.allocator.destroy(entry);
        const saved = self.allocator.dupe(u64, ids) catch return null;
        defer if (!committed) self.allocator.free(saved);
        const prefix = self.allocator.alloc(u8, full_bytes) catch return null;
        defer if (!committed) self.allocator.free(prefix);
        const tail_data = self.allocator.alloc(u8, tail_bytes) catch return null;
        defer if (!committed) self.allocator.free(tail_data);

        const started: std.Io.Timestamp = .now(e.gpu.io, .awake);
        try self.waitForCompute(e.gpu);
        _ = try self.transfer(e, full, .{ .save = prefix });
        _ = try self.transfer(e, tail, .{ .save = tail_data });
        self.evictFor(extra, telemetry);
        entry.* = .{
            .next = self.entries,
            .id = self.next_id,
            .scope = scope,
            .generation = self.generation,
            .last_used = self.tick(),
            .tokens = saved,
            .base_len = saved.len,
            .base_anchor = anchor,
            .turn_len = saved.len,
            .full_prefix = prefix,
            .base_tail = .{ .bytes = tail_data, .draft_kind = draft },
        };
        self.next_id += 1;
        self.entries = entry;
        committed = true;
        self.bytes += entry.bytes();
        telemetry.save_bytes += full_bytes + tail_bytes;
        telemetry.save_ns += elapsed(e, started);
        return entry.id;
    }

    pub fn saveTurn(self: *Pool, e: *const engine.Engine, id: u64, ids: []const u64, draft: DraftKind, telemetry: *Telemetry) !enum { handled, unavailable } {
        const entry = self.lookup(id) orelse return .unavailable;
        if (entry.pinned) return .unavailable;
        if (entry.base_anchor != .prompt or ids.len <= entry.base_len or !compatible(entry.base_tail.draft_kind, draft) or
            !std.mem.eql(u64, entry.tokens[0..entry.base_len], ids[0..entry.base_len])) return .handled;
        if (entry.turn_tail) |tail| {
            if (compatible(tail.draft_kind, draft) and std.mem.eql(u64, entry.tokens, ids)) {
                entry.last_used = self.tick();
                return .handled;
            }
        }
        const full: Layout = .{ .region = .{ .full = entry.base_len }, .end = ids.len, .draft = draft };
        const tail: Layout = .{ .region = .{ .tail = false }, .end = ids.len, .draft = draft };
        const full_bytes = full.size(e);
        const tail_bytes = tail.size(e);
        entry.pinned = true;
        defer entry.pinned = false;
        const previous_bytes = entry.tokens.len * @sizeOf(u64) +
            if (entry.turn_tail) |previous| previous.bytes.len + entry.full_delta.?.len else 0;
        const extra = (ids.len * @sizeOf(u64) + full_bytes + tail_bytes) -| previous_bytes;
        if (!self.canFit(extra)) return .handled;

        var committed = false;
        const saved = self.allocator.dupe(u64, ids) catch return .handled;
        defer if (!committed) self.allocator.free(saved);
        const delta = self.allocator.alloc(u8, full_bytes) catch return .handled;
        defer if (!committed) self.allocator.free(delta);
        const tail_data = self.allocator.alloc(u8, tail_bytes) catch return .handled;
        defer if (!committed) self.allocator.free(tail_data);

        const started: std.Io.Timestamp = .now(e.gpu.io, .awake);
        try self.waitForCompute(e.gpu);
        _ = try self.transfer(e, full, .{ .save = delta });
        _ = try self.transfer(e, tail, .{ .save = tail_data });
        self.evictFor(extra, telemetry);
        self.bytes -= entry.bytes();
        self.allocator.free(entry.tokens);
        if (entry.turn_tail) |previous| {
            self.allocator.free(previous.bytes);
            self.allocator.free(entry.full_delta.?);
        }
        entry.tokens = saved;
        entry.turn_len = saved.len;
        entry.full_delta = delta;
        entry.turn_tail = .{ .bytes = tail_data, .draft_kind = draft };
        committed = true;
        entry.last_used = self.tick();
        self.bytes += entry.bytes();
        telemetry.save_bytes += full_bytes + tail_bytes;
        telemetry.save_ns += elapsed(e, started);
        return .handled;
    }

    fn waitForCompute(self: *Pool, gpu: *const cuda.Gpu) !void {
        try self.ready.record(gpu.stream);
        try self.ready.waitOn(gpu.copy_stream.?);
    }

    fn transfer(self: *Pool, e: *const engine.Engine, layout: Layout, payload: @FieldType(Transfer, "payload")) !usize {
        var staging: Transfer = .{ .stream = e.gpu.copy_stream.?, .staging = self.staging.asMutSlice(), .payload = payload };
        errdefer staging.stream.sync() catch {};
        var copy: CopyPlan = .{ .sink = .{ .ctx = &staging, .emit = Transfer.copy } };
        try layout.plan(e, &copy);
        try staging.flushBatch();
        return copy.bytes;
    }

    fn apply(self: *Pool, e: *const engine.Engine, hit: Hit, draft: DraftKind, verify: bool) !usize {
        const entry = self.lookup(hit.entry_id).?;
        try self.waitForCompute(e.gpu);
        const prefix = entry.full_prefix;
        var bytes = try self.transfer(e, .{ .region = .{ .full = 0 }, .end = entry.base_len, .draft = draft }, if (verify) .{ .verify = prefix } else .{ .restore = prefix });
        if (hit.anchor != entry.base_anchor) {
            const delta = entry.full_delta.?;
            bytes += try self.transfer(e, .{ .region = .{ .full = entry.base_len }, .end = hit.len, .draft = draft }, if (verify) .{ .verify = delta } else .{ .restore = delta });
        }
        const tail = if (hit.anchor == entry.base_anchor) entry.base_tail.bytes else entry.turn_tail.?.bytes;
        bytes += try self.transfer(e, .{ .region = .{ .tail = false }, .end = hit.len, .draft = draft }, if (verify) .{ .verify = tail } else .{ .restore = tail });
        return bytes;
    }

    pub fn restore(self: *Pool, e: *const engine.Engine, hit: Hit, draft: DraftKind, telemetry: *Telemetry) !void {
        const started: std.Io.Timestamp = .now(e.gpu.io, .awake);
        telemetry.restore_bytes = try self.apply(e, hit, draft, false);
        telemetry.restore_ns = elapsed(e, started);
    }

    pub fn verifyLive(self: *Pool, e: *const engine.Engine, hit: Hit, draft: DraftKind) !void {
        _ = try self.apply(e, hit, draft, true);
    }
};

pub fn compatible(saved: DraftKind, requested: DraftKind) bool {
    return requested == .none or saved == requested;
}

fn elapsed(e: *const engine.Engine, started: std.Io.Timestamp) u64 {
    return @intCast(started.durationTo(.now(e.gpu.io, .awake)).nanoseconds);
}

test "KV copy plan covers all K/V formats, ring positions and stream slices" {
    const Recorder = struct {
        segments: [96]Segment = undefined,
        len: usize = 0,

        fn emit(ctx: *anyopaque, part: Segment) !void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.segments[self.len] = part;
            self.len += 1;
        }
    };
    const formats = [_]engine.KvType{ .f16, .q8, .q6, .q5, .q4 };
    const widths = [_][]const usize{ &.{256}, &.{ 128, 8 }, &.{ 64, 32, 8 }, &.{ 64, 16, 8 }, &.{ 64, 8 } };
    const cap = 96;
    const window = 64;
    const heads = 8;
    const streams = 3;
    for (formats, widths) |kf, kp| for (formats, widths) |vf, vp| {
        const full: engine.Slot = .{
            .k = .{ .address = 100_000, .bytes = streams * heads * cap * kf.headBytes(), .gpu = undefined, .pool = false },
            .v = .{ .address = 1_000_000, .bytes = streams * heads * cap * vf.headBytes(), .gpu = undefined, .pool = false },
            .conv = .{ .address = 2_000_000, .bytes = streams * 79872, .gpu = undefined, .pool = false },
            .kv_cap = cap,
            .kv_fmt = @backingInt(kf) | (@backingInt(vf) << 4),
        };
        for (0..streams) |stream| for ([_]usize{ window - 1, window, window + 1, cap + 28 }) |end| {
            var recorded: Recorder = .{};
            var plan: CopyPlan = .{ .sink = .{ .ctx = &recorded, .emit = Recorder.emit } };
            try plan.targetKv(full.stream(stream, streams), heads, end -| window, end);
            var offset: usize = 0;
            var segment: usize = 0;
            for ([_]cuda.DevBuf{ full.k, full.v }, [_][]const usize{ kp, vp }) |buf, planes| {
                var head_bytes: usize = 0;
                for (planes) |stride| head_bytes += stride;
                for (0..heads) |h| {
                    var base = buf.address + (stream * heads + h) * cap * head_bytes;
                    for (planes) |stride| {
                        for (end -| window..end) |pos| {
                            const part = recorded.segments[segment];
                            try std.testing.expectEqual(base + (pos % cap) * stride, part.gpu_addr + offset - part.host_offset);
                            try std.testing.expect(offset - part.host_offset < part.len);
                            offset += stride;
                            if (offset == part.host_offset + part.len) segment += 1;
                        }
                        base += cap * stride;
                    }
                }
            }
            try std.testing.expectEqual(offset, plan.bytes);
            try std.testing.expectEqual(segment, recorded.len);
        };
    };
}

test "draft row-major rings and recurrent payload boundaries" {
    const cap = 4096;
    const stride = 2048;
    const address = 100;
    for ([_]usize{ 2048, 1023 }) |window| {
        for ([_]usize{ window - 1, window, window + 1, cap + 28 }) |end| {
            const start = end -| window;
            const prefix_bytes = 9216;
            const segments = ringSegments(address, cap, stride, start, end, prefix_bytes);
            var offset: usize = prefix_bytes;
            for (segments) |segment| {
                try std.testing.expectEqual(offset, segment.host_offset);
                for (0..segment.len / stride) |row| {
                    const pos = start + (offset - prefix_bytes) / stride;
                    try std.testing.expectEqual(address + (pos % cap) * stride, segment.gpu_addr + row * stride);
                    offset += stride;
                }
            }
            try std.testing.expectEqual(prefix_bytes + (end - start) * stride, offset);
        }
    }
}

test "RAM lookup selects complete anchors and isolates scope, images, draft and generation" {
    var ids = [_]u64{ 10, 20, 30 };
    var payload: [0]u8 = .{};
    const tail: TailData = .{ .bytes = &payload, .draft_kind = .dflash2 };
    var entry: Entry = .{
        .id = 4,
        .scope = 5,
        .generation = 6,
        .last_used = 1,
        .tokens = &ids,
        .base_len = 2,
        .turn_len = 3,
        .full_prefix = &payload,
        .full_delta = &payload,
        .base_tail = tail,
        .turn_tail = .{ .bytes = &payload, .draft_kind = .none },
    };
    var pool: Pool = .{ .allocator = std.testing.allocator, .staging = undefined, .ready = undefined, .budget_bytes = STAGING_BYTES, .generation = 6, .entries = &entry };
    var query: Query = .{ .scope = 5, .head = &.{ 10, 20, 30, 40 }, .images = &.{}, .draft = .none };
    try std.testing.expectEqual(Anchor.turn, pool.find(query).?.anchor);
    query.draft = .dflash2;
    try std.testing.expectEqual(Anchor.prompt, pool.find(query).?.anchor);
    query.draft = .dspark;
    try std.testing.expectEqual(null, pool.find(query));
    query.draft = .none;
    query.head = &.{ 10, 20, 40 };
    try std.testing.expectEqual(Anchor.prompt, pool.find(query).?.anchor);
    query.head = &.{10};
    try std.testing.expectEqual(null, pool.find(query));
    query.head = &.{ 10, 20 };
    query.scope = 0;
    try std.testing.expectEqual(null, pool.find(query));
    query.scope = 5;
    query.images = &.{.{ .pos = 0, .embed = undefined }};
    try std.testing.expectEqual(null, pool.find(query));
    query.images = &.{};
    pool.generation += 1;
    try std.testing.expectEqual(null, pool.find(query));
}

test "RAM reservation protects pinned entries and does not evict on impossible saves" {
    var pool: Pool = .{ .allocator = std.testing.allocator, .staging = undefined, .ready = undefined, .budget_bytes = STAGING_BYTES + 3 * @sizeOf(Entry), .generation = 1 };
    defer pool.clear(1);
    for ([_]u64{ 2, 3, 1 }) |id| {
        const entry = try pool.allocator.create(Entry);
        entry.* = .{
            .next = pool.entries,
            .id = id,
            .scope = 0,
            .generation = 1,
            .last_used = id,
            .pinned = id == 1,
            .tokens = &.{},
            .base_len = 0,
            .turn_len = 0,
            .full_prefix = &.{},
            .base_tail = .{ .bytes = &.{}, .draft_kind = .none },
        };
        pool.entries = entry;
        pool.bytes += entry.bytes();
    }
    var telemetry: Telemetry = .{};
    try std.testing.expect(!pool.canFit(2 * @sizeOf(Entry) + 1));
    try std.testing.expectEqual(@as(usize, 0), telemetry.evicted);
    try std.testing.expectEqual(pool.budget_bytes, pool.bytes);
    try std.testing.expect(pool.canFit(@sizeOf(Entry)));
    pool.evictFor(@sizeOf(Entry), &telemetry);
    try std.testing.expectEqual(@as(usize, 1), telemetry.evicted);
    try std.testing.expect(!pool.contains(2));
    try std.testing.expect(pool.contains(1) and pool.contains(3));
    try std.testing.expect(pool.canFit(2 * @sizeOf(Entry)));
    pool.evictFor(2 * @sizeOf(Entry), &telemetry);
    try std.testing.expectEqual(@as(usize, 2), telemetry.evicted);
    try std.testing.expect(pool.contains(1) and !pool.contains(3));
}

test "RAM branch saves preserve pinned buffers and commit evictions only after copying" {
    const Driver = cuda.driver;
    const TestCuda = struct {
        const call: std.builtin.CallingConvention = if (@import("builtin").os.tag == .windows) .winapi else .c;

        fn current(ctx: *?Driver.CUcontext) callconv(call) Driver.CUresult {
            ctx.* = @ptrFromInt(1);
            return .success;
        }

        fn record(_: Driver.CUevent, _: ?Driver.CUstream) callconv(call) Driver.CUresult {
            return .success;
        }

        fn wait(_: ?Driver.CUstream, _: Driver.CUevent, _: c_uint) callconv(call) Driver.CUresult {
            return .success;
        }

        fn sync(_: ?Driver.CUstream) callconv(call) Driver.CUresult {
            return .success;
        }

        fn copy(dst: *anyopaque, src: u64, len: usize, _: ?Driver.CUstream) callconv(call) Driver.CUresult {
            if (src == 0) return .invalid_value;
            @memcpy(@as([*]u8, @ptrCast(dst))[0..len], @as([*]const u8, @ptrFromInt(src))[0..len]);
            return .success;
        }

        fn errorText(_: Driver.CUresult, _: *?[*:0]const u8) callconv(call) Driver.CUresult {
            return .invalid_value;
        }
    };
    var gpu: cuda.Gpu = undefined;
    gpu.io = std.testing.io;
    gpu.context = @ptrFromInt(1);
    gpu.stream = .{ .gpu = &gpu, .handle = @ptrFromInt(1) };
    gpu.copy_stream = gpu.stream;
    gpu.cuda.api.cuCtxGetCurrent = TestCuda.current;
    gpu.cuda.api.cuEventRecord = TestCuda.record;
    gpu.cuda.api.cuStreamWaitEvent = TestCuda.wait;
    gpu.cuda.api.cuStreamSynchronize = TestCuda.sync;
    gpu.cuda.api.cuMemcpyDtoHAsync_v2 = TestCuda.copy;
    gpu.cuda.api.cuGetErrorName = TestCuda.errorText;
    gpu.cuda.api.cuGetErrorString = TestCuda.errorText;

    const conv = [4]u8{ 11, 22, 33, 44 };
    const capacity = MIN_PROMPT_TOKENS + 2;
    const kv: [capacity * engine.KvType.f16.headBytes()]u8 = @splat(7);
    var slots = [_]engine.Slot{.{
        .k = .{ .address = @intFromPtr(&kv), .bytes = kv.len, .gpu = &gpu, .pool = false },
        .v = .{ .address = @intFromPtr(&kv), .bytes = kv.len, .gpu = &gpu, .pool = false },
        .conv = .{ .address = @intFromPtr(&conv), .bytes = conv.len, .gpu = &gpu, .pool = false },
        .kv_cap = capacity,
        .kv_fmt = 0,
    }};
    var swa = [_]bool{false};
    var e: engine.Engine = undefined;
    e.gpu = &gpu;
    e.cfg.is_swa = &swa;
    e.cfg.n_head_kv = 1;
    var visits = [_]std.meta.Elem(@FieldType(engine.Engine, "schedule")){.{ .slot = 0, .phys = 0, .pass = 0 }};
    e.schedule = &visits;
    e.slots = &slots;
    e.stream = 0;
    e.act.snap = slots[0].conv;

    var staging: [4096]u8 align(@alignOf(i32)) = undefined;
    var pool: Pool = .{
        .allocator = std.testing.allocator,
        .staging = .{ .gpu = &gpu, .host = &staging, .device_ptr = 0, .bytes = staging.len },
        .ready = .{ .gpu = &gpu, .handle = @ptrFromInt(1) },
        .budget_bytes = STAGING_BYTES + (2 << 20),
        .generation = 1,
    };
    defer pool.clear(1);
    var telemetry: Telemetry = .{};
    const prompt: [MIN_PROMPT_TOKENS]u64 = @splat(1);
    const old = prompt ++ [_]u64{2};
    const branch = prompt ++ [_]u64{3};
    const id = (try pool.savePrompt(&e, 1, &prompt, .none, &telemetry)).?;
    try std.testing.expect((try pool.saveTurn(&e, id, &old, .none, &telemetry)) == .handled);
    const source = pool.lookup(id).?;
    const old_tokens = source.tokens;
    const old_delta = source.full_delta.?;
    const old_tail = source.turn_tail.?.bytes;
    pool.pin(id);
    try std.testing.expect((try pool.saveTurn(&e, id, &branch, .none, &telemetry)) == .unavailable);
    pool.budget_bytes = pool.bytes;
    try std.testing.expectEqual(null, try pool.saveFresh(&e, 1, &branch, .none, .turn, &telemetry));
    pool.budget_bytes = STAGING_BYTES + (2 << 20);
    const branch_id = (try pool.saveFresh(&e, 1, &branch, .none, .turn, &telemetry)).?;
    const query = @as([MIN_PROMPT_TOKENS]u32, @splat(1)) ++ [_]u32{3};
    const hit = pool.find(.{ .scope = 1, .head = &query, .images = &.{}, .draft = .none }).?;
    try std.testing.expectEqual(Hit{ .entry_id = branch_id, .anchor = .turn, .len = branch.len }, hit);
    try pool.verifyLive(&e, hit, .none);
    try std.testing.expect(source.tokens.ptr == old_tokens.ptr and source.full_delta.?.ptr == old_delta.ptr and source.turn_tail.?.bytes.ptr == old_tail.ptr);
    try std.testing.expectEqualSlices(u64, &old, source.tokens);
    try std.testing.expectEqualSlices(u8, kv[0 .. 2 * engine.KvType.f16.headBytes()], source.full_delta.?);
    try std.testing.expectEqualSlices(u8, &conv, source.turn_tail.?.bytes);
    pool.unpin(id);

    pool.budget_bytes = pool.bytes;
    const replacement = prompt ++ [_]u64{4};
    try std.testing.expect((try pool.saveTurn(&e, id, &replacement, .none, &telemetry)) == .handled);
    try std.testing.expectEqualSlices(u64, &replacement, source.tokens);
    try std.testing.expectEqual(pool.budget_bytes, pool.bytes);
    try std.testing.expect(pool.contains(branch_id));
    try std.testing.expectEqual(0, telemetry.evicted);

    const growth = replacement ++ [_]u64{5};
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 1 });
    pool.allocator = failing.allocator();
    try std.testing.expect((try pool.saveTurn(&e, id, &growth, .none, &telemetry)) == .handled);
    try std.testing.expect(failing.has_induced_failure);
    pool.allocator = std.testing.allocator;
    slots[0].conv.address = 0;
    e.act.snap.address = 0;
    try std.testing.expectError(error.CudaInvalidValue, pool.saveTurn(&e, id, &growth, .none, &telemetry));
    try std.testing.expectError(error.CudaInvalidValue, pool.savePrompt(&e, 2, &prompt, .none, &telemetry));
    try std.testing.expectEqualSlices(u64, &replacement, source.tokens);
    try std.testing.expect(pool.contains(branch_id));
    try std.testing.expectEqual(pool.budget_bytes, pool.bytes);
    try std.testing.expectEqual(0, telemetry.evicted);
}
