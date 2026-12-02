const std = @import("std");
const codecs = @import("codecs.zig");
const TypeId = codecs.TypeId;

pub const Soa = struct {
    qs: []u8,
    sc: []u8,

    pub fn deinit(self: Soa, allocator: std.mem.Allocator) void {
        allocator.free(self.qs);
        allocator.free(self.sc);
    }
};

pub const Pool = struct {
    const Rows = struct {
        layout: Layout,
        src: []const u8,
        qs: []u8,
        sc: []u8,
        rows: usize,
        blocks: usize,

        fn copy(self: Rows, index: usize, count: usize) void {
            const first = self.rows * index / count;
            const end = self.rows * (index + 1) / count;
            const src_stride = self.blocks * self.layout.block.bytes;
            const q_stride = self.blocks * self.layout.quantBytes();
            const s_stride = self.blocks * self.layout.scale_bytes;
            self.layout.copyChunk(self.src[first * src_stride .. end * src_stride], self.qs[first * q_stride .. end * q_stride], self.sc[first * s_stride .. end * s_stride]);
        }
    };

    const Job = union(enum) {
        rows: Rows,
        bytes: struct { dst: []u8, src: []const u8 },

        fn copy(self: Job, index: usize, count: usize) void {
            switch (self) {
                .rows => |rows| rows.copy(index, count),
                .bytes => |b| {
                    const first = b.src.len * index / count;
                    const end = b.src.len * (index + 1) / count;
                    @memcpy(b.dst[first..end], b.src[first..end]);
                },
            }
        }
    };

    pub fn copyBytes(self: *Pool, dst: []u8, src: []const u8) void {
        self.run(.{ .bytes = .{ .dst = dst, .src = src } });
    }

    io: std.Io,
    mutex: std.Io.Mutex = .init,
    ready: std.Io.Condition = .init,
    done: std.Io.Condition = .init,
    threads: [15]std.Thread = undefined,
    count: usize = 1,
    generation: usize = 0,
    outstanding: usize = 0,
    stopping: bool = false,
    job: Job = undefined,

    pub fn start(self: *Pool) void {
        const count = @min(self.threads.len + 1, std.Thread.getCpuCount() catch 8);
        while (self.count < count) : (self.count += 1) {
            self.threads[self.count - 1] = std.Thread.spawn(.{}, worker, .{ self, self.count }) catch break;
        }
    }

    pub fn deinit(self: *Pool) void {
        self.mutex.lockUncancelable(self.io);
        self.stopping = true;
        self.ready.broadcast(self.io);
        self.mutex.unlock(self.io);
        for (self.threads[0 .. self.count - 1]) |thread| thread.join();
    }

    fn worker(self: *Pool, index: usize) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        var generation: usize = 0;
        while (true) {
            while (!self.stopping and generation == self.generation) self.ready.waitUncancelable(self.io, &self.mutex);
            if (self.stopping) return;
            generation = self.generation;
            const job = self.job;
            self.mutex.unlock(self.io);
            job.copy(index, self.count);
            self.mutex.lockUncancelable(self.io);
            self.outstanding -= 1;
            if (self.outstanding == 0) self.done.signal(self.io);
        }
    }

    fn run(self: *Pool, job: Job) void {
        self.mutex.lockUncancelable(self.io);
        self.job = job;
        self.outstanding = self.count - 1;
        self.generation +%= 1;
        self.ready.broadcast(self.io);
        self.mutex.unlock(self.io);

        job.copy(0, self.count);

        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        while (self.outstanding != 0) self.done.waitUncancelable(self.io, &self.mutex);
    }
};

const Range = struct { usize, usize };
pub const Layout = struct {
    block: codecs.Block,
    header: []const Range,
    scale_bytes: usize,
    group_q5: bool = false,
    expand_q4k: bool = false,

    pub fn quantBytes(self: Layout) usize {
        var bytes = self.block.bytes;
        for (self.header) |range| bytes -= range[1];
        return bytes;
    }

    pub fn blocksPerRow(self: Layout, src: []const u8, rows: usize, cols: usize) !usize {
        const blocks = cols / self.block.cols;
        if (cols % self.block.cols != 0 or src.len % self.block.bytes != 0 or
            try std.math.mul(usize, rows, blocks) != src.len / self.block.bytes)
            return error.BadShape;
        if (self.group_q5 and blocks % 4 != 0) return error.BadQ5BlockCount;
        return blocks;
    }

    fn allocPlanes(self: Layout, pool: ?*Pool, allocator: std.mem.Allocator, src: []const u8, rows: usize, cols: usize) !Soa {
        const blocks = try self.blocksPerRow(src, rows, cols);
        const total = src.len / self.block.bytes;
        const qs = try allocator.alloc(u8, total * self.quantBytes());
        errdefer allocator.free(qs);
        const sc = try allocator.alloc(u8, total * self.scale_bytes);
        errdefer allocator.free(sc);
        self.copyRows(pool, src, qs, sc, rows, blocks);
        return .{ .qs = qs, .sc = sc };
    }

    fn copyInto(self: Layout, pool: ?*Pool, src: []const u8, rows: usize, cols: usize, qs: []u8, sc: []u8) !void {
        const blocks = try self.blocksPerRow(src, rows, cols);
        const total = src.len / self.block.bytes;
        if (qs.len != total * self.quantBytes() or sc.len != total * self.scale_bytes)
            return error.BadOutputSize;
        self.copyRows(pool, src, qs, sc, rows, blocks);
    }

    pub fn copyRows(self: Layout, pool: ?*Pool, src: []const u8, qs: []u8, sc: []u8, rows: usize, blocks: usize) void {
        if (pool != null and src.len >= 256 * 1024) {
            pool.?.run(.{ .rows = .{ .layout = self, .src = src, .qs = qs, .sc = sc, .rows = rows, .blocks = blocks } });
        } else {
            self.copyChunk(src, qs, sc);
        }
    }

    fn copyChunk(self: Layout, src: []const u8, qs: []u8, sc: []u8) void {
        if (self.expand_q4k) {
            for (0..src.len / 144) |i| {
                const block = src[i * 144 ..][0..144];
                const scales = sc[i * 20 ..][0..20];
                @memcpy(qs[i * 128 ..][0..128], block[16..]);
                @memcpy(scales[0..4], block[0..4]);
                inline for (0..4) |j| {
                    scales[4 + 2 * j] = block[4 + j] & 63;
                    scales[5 + 2 * j] = block[8 + j] & 63;
                    scales[12 + 2 * j] = (block[12 + j] & 15) | ((block[4 + j] >> 6) << 4);
                    scales[13 + 2 * j] = (block[12 + j] >> 4) | ((block[8 + j] >> 6) << 4);
                }
            }
            return;
        }
        if (self.group_q5 and self.block.bytes == 22) {
            for (0..src.len / 88) |i| {
                const block = src[i * 88 ..][0..88];
                const quant = qs[i * 80 ..][0..80];
                const scales = sc[i * 8 ..][0..8];
                inline for (0..4) |j| {
                    @memcpy(scales[j * 2 ..][0..2], block[j * 22 ..][0..2]);
                    @memcpy(quant[64 + j * 4 ..][0..4], block[j * 22 + 2 ..][0..4]);
                    @memcpy(quant[j * 16 ..][0..16], block[j * 22 + 6 ..][0..16]);
                }
            }
            return;
        }
        const qb = self.quantBytes();
        for (0..src.len / self.block.bytes) |i| {
            const block = src[i * self.block.bytes ..][0..self.block.bytes];
            const scales = sc[i * self.scale_bytes ..][0..self.scale_bytes];
            const quant = qs[i * qb ..][0..qb];
            var read: usize = 0;
            var scale: usize = 0;
            var kept: usize = 0;
            for (self.header) |range| {
                const offset, const len = range;
                @memcpy(scales[scale..][0..len], block[offset..][0..len]);
                const gap = offset - read;
                @memcpy(quant[kept..][0..gap], block[read..offset]);
                kept += gap;
                scale += len;
                read = offset + len;
            }
            @memset(scales[scale..], 0);
            if (self.group_q5) {
                const base = qs[i / 4 * 4 * qb ..];
                @memcpy(base[16 * (i % 4) ..][0..16], block[read + 4 ..]);
                @memcpy(base[64 + 4 * (i % 4) ..][0..4], block[read..][0..4]);
            } else {
                @memcpy(quant[kept..], block[read..]);
            }
        }
    }
};

const q8: Layout = .{ .block = codecs.blockLayout(TypeId.Q8_0).?, .header = &.{.{ 0, 2 }}, .scale_bytes = 2 };
const nvfp4: Layout = .{ .block = codecs.blockLayout(TypeId.NVFP4).?, .header = &.{.{ 0, 4 }}, .scale_bytes = 4 };

pub fn q8Soa(pool: ?*Pool, allocator: std.mem.Allocator, src: []const u8, rows: usize, cols: usize) !Soa {
    return q8.allocPlanes(pool, allocator, src, rows, cols);
}

pub fn q8SoaInto(pool: ?*Pool, src: []const u8, rows: usize, cols: usize, qs: []u8, sc: []u8) !void {
    return q8.copyInto(pool, src, rows, cols, qs, sc);
}

fn checkNvfp4Scales(sc: []const u8) !void {
    for (sc) |scale| {
        if (scale & 0x78 == 0 or scale & 0x80 != 0) return error.UnsupportedNvfp4Scale;
    }
}

pub fn nvfp4Soa(pool: ?*Pool, allocator: std.mem.Allocator, src: []const u8, rows: usize, cols: usize) !Soa {
    const planes = try nvfp4.allocPlanes(pool, allocator, src, rows, cols);
    errdefer planes.deinit(allocator);
    try checkNvfp4Scales(planes.sc);
    return planes;
}

pub fn nvfp4SoaInto(pool: ?*Pool, src: []const u8, rows: usize, cols: usize, qs: []u8, sc: []u8) !void {
    try nvfp4.copyInto(pool, src, rows, cols, qs, sc);
    try checkNvfp4Scales(sc);
}

pub fn splits(type_id: u32) bool {
    return switch (type_id) {
        TypeId.IQ2_XXS,
        TypeId.IQ2_XS,
        TypeId.IQ2_S,
        TypeId.IQ1_S,
        TypeId.IQ1_M,
        TypeId.IQ3_XXS,
        TypeId.IQ3_S,
        TypeId.IQ4_NL,
        TypeId.IQ4_XS,
        TypeId.MXFP4,
        TypeId.Q4_K,
        TypeId.Q5_0,
        TypeId.Q5_1,
        TypeId.Q2_0,
        => true,
        else => false,
    };
}

pub fn splitLayout(type_id: u32) !Layout {
    const block = codecs.blockLayout(type_id) orelse return error.UnsupportedType;
    const header: []const Range, const scale_bytes: usize = switch (type_id) {
        TypeId.Q4_K => .{ &[_]Range{.{ 0, 16 }}, 20 },
        TypeId.Q5_1 => .{ &[_]Range{.{ 0, 4 }}, 4 },
        TypeId.IQ4_XS => .{ &[_]Range{.{ 0, 8 }}, 8 },
        TypeId.MXFP4 => .{ &[_]Range{.{ 0, 1 }}, 1 },
        TypeId.IQ3_S => .{ &[_]Range{ .{ 0, 2 }, .{ 66, 8 }, .{ 106, 4 } }, 16 },
        TypeId.IQ1_M => .{ &[_]Range{.{ 48, 8 }}, 8 },
        else => .{ &[_]Range{.{ 0, 2 }}, 2 },
    };
    return .{
        .block = block,
        .header = header,
        .scale_bytes = scale_bytes,
        .expand_q4k = type_id == TypeId.Q4_K,
        .group_q5 = type_id == TypeId.Q5_0 or type_id == TypeId.Q5_1,
    };
}

pub fn splitD(pool: ?*Pool, allocator: std.mem.Allocator, src: []const u8, rows: usize, cols: usize, type_id: u32) !Soa {
    return (try splitLayout(type_id)).allocPlanes(pool, allocator, src, rows, cols);
}

test "repack planes match Rust across multiple rows and block groups" {
    const rust_fingerprints = [_]struct { u32, u64, u64 }{
        .{ TypeId.Q8_0, 0xa1f6269fc851e740, 0x77dc6fcf1b6db50d },
        .{ TypeId.NVFP4, 0x87b9ab1198ec795b, 0xabb9b03b58158a7e },
        .{ TypeId.Q5_0, 0x8233a0163eb56e7d, 0xee7fa10a3f3bf0ff },
        .{ TypeId.Q5_1, 0xfd7a0d9bcf5eec19, 0x6de04a31cce0055e },
        .{ TypeId.IQ2_XXS, 0x5abd8474e93e2fe2, 0x7d4c88a577ede3c1 },
        .{ TypeId.IQ2_XS, 0x38ed41027046f3a4, 0x43c8e1ac338f4045 },
        .{ TypeId.IQ3_XXS, 0xecc2c2971041a68b, 0x3be73f8e0e08b376 },
        .{ TypeId.IQ1_S, 0x28a4afee04d29069, 0xba7affd63f29f013 },
        .{ TypeId.IQ4_NL, 0xe300befab08f0638, 0x827f121c2394c749 },
        .{ TypeId.IQ3_S, 0x3e8eb10b117d9b5a, 0xb1763ad6e9ce4607 },
        .{ TypeId.IQ2_S, 0x3497f570c3cacb76, 0xfe5213142933ade5 },
        .{ TypeId.IQ4_XS, 0xa9132ad6fd38d6e4, 0x707cc779d6f6a058 },
        .{ TypeId.IQ1_M, 0xe1f35cc4bdcca77f, 0x9425cc39cc2945de },
        .{ TypeId.MXFP4, 0x719efd77e045242e, 0xee74208383b442f7 },
        .{ TypeId.Q2_0, 0x48c9760dd633178f, 0xdf52545c60e97f53 },
    };
    const rows = 37;
    const blocks = 8;
    const allocator = std.testing.allocator;
    var raw_buf: [rows * blocks * 136]u8 = undefined;
    var rng = std.Random.DefaultPrng.init(0x5566_7788_1122_3344);
    for (rust_fingerprints) |fixture| {
        const id, const quant_hash, const scale_hash = fixture;
        errdefer std.debug.print("GGML type {d}\n", .{id});
        const block = codecs.blockLayout(id).?;
        const cols = blocks * block.cols;
        const raw = raw_buf[0 .. rows * blocks * block.bytes];
        rng.fill(raw);
        if (id == TypeId.NVFP4) {
            for (0..rows * blocks) |i| {
                for (raw[i * block.bytes ..][0..4]) |*scale| scale.* = (scale.* & 0x7f) | 8;
            }
            raw[0] = 0x08;
            raw[1] = 0x7f;
        }

        const got = switch (id) {
            TypeId.Q8_0 => try q8Soa(null, allocator, raw, rows, cols),
            TypeId.NVFP4 => try nvfp4Soa(null, allocator, raw, rows, cols),
            else => try splitD(null, allocator, raw, rows, cols, id),
        };
        defer got.deinit(allocator);
        try std.testing.expectEqual(quant_hash, std.hash.Fnv1a_64.hash(got.qs));
        try std.testing.expectEqual(scale_hash, std.hash.Fnv1a_64.hash(got.sc));
        if (id == TypeId.Q8_0 or id == TypeId.NVFP4) {
            @memset(got.qs, 0xa5);
            @memset(got.sc, 0xa5);
            if (id == TypeId.Q8_0) {
                try q8SoaInto(null, raw, rows, cols, got.qs, got.sc);
            } else {
                try nvfp4SoaInto(null, raw, rows, cols, got.qs, got.sc);
            }
            try std.testing.expectEqual(quant_hash, std.hash.Fnv1a_64.hash(got.qs));
            try std.testing.expectEqual(scale_hash, std.hash.Fnv1a_64.hash(got.sc));
        }
    }
    try std.testing.expect(!splits(64));
}

test "repack rejects invalid shapes and NVFP4 scales" {
    const allocator = std.testing.allocator;
    const q8_raw: [34]u8 = @splat(0);
    var q8_qs: [32]u8 = undefined;
    var q8_sc: [2]u8 = undefined;
    try std.testing.expectError(error.BadShape, q8Soa(null, allocator, &q8_raw, 1, 31));
    try std.testing.expectError(error.BadOutputSize, q8SoaInto(null, &q8_raw, 1, 32, q8_qs[0..31], &q8_sc));
    try std.testing.expectError(error.BadQ5BlockCount, splitD(null, allocator, &(@as([22]u8, @splat(0))), 1, 32, TypeId.Q5_0));

    var nv_raw: [36]u8 = @splat(8);
    var nv_qs: [32]u8 = undefined;
    var nv_sc: [4]u8 = undefined;
    for ([_]u8{ 0, 7, 0x88 }) |scale| {
        nv_raw[3] = scale;
        try std.testing.expectError(error.UnsupportedNvfp4Scale, nvfp4Soa(null, allocator, &nv_raw, 1, 64));
        try std.testing.expectError(error.UnsupportedNvfp4Scale, nvfp4SoaInto(null, &nv_raw, 1, 64, &nv_qs, &nv_sc));
    }

    const empty = try q8Soa(null, allocator, &.{}, 1, 0);
    defer empty.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 0), empty.qs.len + empty.sc.len);
}
