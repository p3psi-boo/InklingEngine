const std = @import("std");
const tables = @import("codec_tables.zig");

pub const TypeId = struct {
    pub const Q5_0: u32 = 6;
    pub const Q5_1: u32 = 7;
    pub const Q8_0: u32 = 8;
    pub const Q2_K: u32 = 10;
    pub const Q3_K: u32 = 11;
    pub const Q4_K: u32 = 12;
    pub const Q5_K: u32 = 13;
    pub const Q6_K: u32 = 14;
    pub const IQ2_XXS: u32 = 16;
    pub const IQ2_XS: u32 = 17;
    pub const IQ3_XXS: u32 = 18;
    pub const IQ1_S: u32 = 19;
    pub const IQ4_NL: u32 = 20;
    pub const IQ3_S: u32 = 21;
    pub const IQ2_S: u32 = 22;
    pub const IQ4_XS: u32 = 23;
    pub const IQ1_M: u32 = 29;
    pub const MXFP4: u32 = 39;
    pub const NVFP4: u32 = 40;
    pub const Q2_0: u32 = 42;
};

pub const G32 = struct {
    q: [32]i8 = @splat(0),
    s0: f32 = 0,
    s1: f32 = 0,
    m: f32 = 0,
};

pub const Block = struct {
    cols: usize,
    bytes: usize,
    decodable: bool = true,
};

pub fn blockLayout(type_id: u32) ?Block {
    return switch (type_id) {
        TypeId.Q5_0 => .{ .cols = 32, .bytes = 22 },
        TypeId.Q5_1 => .{ .cols = 32, .bytes = 24 },
        TypeId.Q8_0 => .{ .cols = 32, .bytes = 34, .decodable = false },
        TypeId.Q2_K => .{ .cols = 256, .bytes = 84, .decodable = false },
        TypeId.Q3_K, TypeId.IQ3_S => .{ .cols = 256, .bytes = 110 },
        TypeId.Q4_K => .{ .cols = 256, .bytes = 144 },
        TypeId.Q5_K => .{ .cols = 256, .bytes = 176 },
        TypeId.Q6_K => .{ .cols = 256, .bytes = 210 },
        TypeId.IQ2_XXS => .{ .cols = 256, .bytes = 66 },
        TypeId.IQ2_XS => .{ .cols = 256, .bytes = 74 },
        TypeId.IQ3_XXS => .{ .cols = 256, .bytes = 98 },
        TypeId.IQ1_S => .{ .cols = 256, .bytes = 50 },
        TypeId.IQ4_NL => .{ .cols = 32, .bytes = 18 },
        TypeId.IQ2_S => .{ .cols = 256, .bytes = 82 },
        TypeId.IQ4_XS => .{ .cols = 256, .bytes = 136 },
        TypeId.IQ1_M => .{ .cols = 256, .bytes = 56 },
        TypeId.MXFP4 => .{ .cols = 32, .bytes = 17 },
        TypeId.NVFP4 => .{ .cols = 64, .bytes = 36, .decodable = false },
        TypeId.Q2_0 => .{ .cols = 64, .bytes = 18 },
        else => null,
    };
}

pub fn supported(type_id: u32) bool {
    return if (blockLayout(type_id)) |block| block.decodable else false;
}

pub fn rowBytes(type_id: u32, cols: usize) !usize {
    const block = blockLayout(type_id) orelse return error.UnsupportedType;
    return std.math.mul(usize, cols / block.cols, block.bytes);
}

pub fn f16ToF32(bits: u16) f32 {
    const sign = @as(u32, bits & 0x8000) << 16;
    const exponent = @as(u32, (bits >> 10) & 31);
    const mantissa = bits & 1023;
    if (exponent == 31) {
        const quiet: u32 = if (mantissa == 0) 0 else 0x0040_0000;
        return @bitCast(sign | 0x7f80_0000 | quiet | (@as(u32, mantissa) << 13));
    }
    if (exponent == 0) {
        if (mantissa == 0) return @bitCast(sign);
        const shift: u5 = @intCast(@clz(mantissa) - 5);
        return @bitCast(sign | ((113 - @as(u32, shift)) << 23) |
            (((@as(u32, mantissa) << shift) & 1023) << 13));
    }
    return @bitCast(sign | ((exponent + 112) << 23) | (@as(u32, mantissa) << 13));
}

pub fn bf16ToF32(bits: u16) f32 {
    const quiet: u32 = if ((bits & 0x7fff) > 0x7f80) 0x0040_0000 else 0;
    return @bitCast((@as(u32, bits) << 16) | quiet);
}

fn f16le(raw: []const u8) f32 {
    return f16ToF32(std.mem.readInt(u16, raw[0..2], .little));
}

fn u32le(raw: []const u8) u32 {
    return std.mem.readInt(u32, raw[0..4], .little);
}

fn signed8(grid: u64, signs: u8, out: *[8]i8) void {
    for (out, 0..) |*q, j| {
        const v: i8 = @bitCast(@as(u8, @truncate(grid >> @intCast(8 * j))));
        q.* = if (signs & (@as(u8, 1) << @intCast(j)) != 0) -v else v;
    }
}

fn e8m0Half(e: u8) f32 {
    return @bitCast(if (e < 2) @as(u32, 0x0020_0000) << @intCast(e) else (@as(u32, e) - 1) << 23);
}

fn scaleMinK4(j: usize, q: []const u8) struct { u8, u8 } {
    return if (j < 4)
        .{ q[j] & 63, q[j + 4] & 63 }
    else
        .{ (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4) };
}

fn unpackNibbles(qs: []const u8, lut: *const [16]i8, out: *[32]i8) void {
    for (qs[0..16], 0..) |q, l| {
        out[l] = lut[q & 15];
        out[l + 16] = lut[q >> 4];
    }
}

inline fn blockAt(comptime type_id: u32, row: []const u8, g: usize) []const u8 {
    const block = comptime blockLayout(type_id).?;
    return row[g / (block.cols / 32) * block.bytes ..][0..block.bytes];
}

pub fn g32(type_id: u32, row: []const u8, g: usize) G32 {
    var r: G32 = .{};
    const j = g % 8;
    switch (type_id) {
        inline TypeId.Q4_K, TypeId.Q5_K => |id| {
            const b = blockAt(id, row, g);
            const sh: u3 = @intCast(4 * (j & 1));
            const sc, const mn = scaleMinK4(j, b[4..16]);
            const qs = b[(if (id == TypeId.Q4_K) @as(usize, 16) else 48) + 32 * (j / 2) ..];
            for (&r.q, 0..) |*q, l| {
                var v = (qs[l] >> sh) & 15;
                if (id == TypeId.Q5_K) v |= ((b[16 + l] >> @intCast(j)) & 1) << 4;
                q.* = @intCast(v);
            }
            r.s0 = f16le(b) * @as(f32, @floatFromInt(sc));
            r.s1 = r.s0;
            r.m = f16le(b[2..]) * @as(f32, @floatFromInt(mn));
        },
        TypeId.Q6_K => {
            const b = blockAt(TypeId.Q6_K, row, g);
            const h = j / 4;
            const jj = j % 4;
            const ql = b[64 * h + 32 * (jj & 1) ..];
            const qh = b[128 + 32 * h ..];
            for (&r.q, 0..) |*q, l| {
                const v = ((ql[l] >> @intCast(4 * (jj >> 1))) & 15) |
                    (((qh[l] >> @intCast(2 * jj)) & 3) << 4);
                q.* = @as(i8, @intCast(v)) - 32;
            }
            const d = f16le(b[208..]);
            r.s0 = d * @as(f32, @floatFromInt(@as(i8, @bitCast(b[192 + 8 * h + 2 * jj]))));
            r.s1 = d * @as(f32, @floatFromInt(@as(i8, @bitCast(b[192 + 8 * h + 2 * jj + 1]))));
        },
        TypeId.Q3_K => {
            const b = blockAt(TypeId.Q3_K, row, g);
            const n = j / 4;
            const jj = j % 4;
            const k1 = 0x0303_0303;
            const k2 = 0x0f0f_0f0f;
            const a0 = u32le(b[96..]);
            const a1 = u32le(b[100..]);
            const tmp = u32le(b[104..]);
            const aux = [4]u32{
                (a0 & k2) | ((tmp & k1) << 4),
                (a1 & k2) | (((tmp >> 2) & k1) << 4),
                ((a0 >> 4) & k2) | (((tmp >> 4) & k1) << 4),
                ((a1 >> 4) & k2) | (((tmp >> 6) & k1) << 4),
            };
            for (&r.q, 0..) |*q, l| {
                const v = (b[32 + 32 * n + l] >> @intCast(2 * jj)) & 3;
                const delta: i8 = if (b[l] & (@as(u8, 1) << @intCast(j)) != 0) 0 else 4;
                q.* = @as(i8, @intCast(v)) - delta;
            }
            const d = f16le(b[108..]);
            const sc = aux[j / 2] >> @intCast(16 * (j % 2));
            r.s0 = d * @as(f32, @floatFromInt(@as(i8, @intCast(sc & 63)) - 32));
            r.s1 = d * @as(f32, @floatFromInt(@as(i8, @intCast((sc >> 8) & 63)) - 32));
        },
        inline TypeId.IQ2_XXS, TypeId.IQ3_XXS => |id| {
            const b = blockAt(id, row, g);
            const aux = u32le(b[if (id == TypeId.IQ2_XXS) 6 + 8 * j else 66 + 4 * j..]);
            for (0..4) |l| {
                const signs = tables.KSIGNS_IQ2XS[(aux >> @intCast(7 * l)) & 127];
                const grid = if (id == TypeId.IQ2_XXS)
                    tables.IQ2XXS_GRID[b[2 + 8 * j + l]]
                else
                    @as(u64, tables.IQ3XXS_GRID[b[2 + 8 * j + 2 * l]]) |
                        (@as(u64, tables.IQ3XXS_GRID[b[3 + 8 * j + 2 * l]]) << 32);
                signed8(grid, signs, r.q[8 * l ..][0..8]);
            }
            r.s0 = f16le(b) * (0.5 + @as(f32, @floatFromInt(aux >> 28))) *
                (if (id == TypeId.IQ2_XXS) @as(f32, 0.25) else 0.5);
            r.s1 = r.s0;
        },
        inline TypeId.IQ2_XS, TypeId.IQ2_S => |id| {
            const b = blockAt(id, row, g);
            for (0..4) |l| {
                if (id == TypeId.IQ2_XS) {
                    const v = std.mem.readInt(u16, b[2 + 8 * j + 2 * l ..][0..2], .little);
                    signed8(tables.IQ2XS_GRID[v & 511], tables.KSIGNS_IQ2XS[v >> 9], r.q[8 * l ..][0..8]);
                } else {
                    const idx = @as(usize, b[2 + 4 * j + l]) |
                        ((@as(usize, b[66 + j]) << @intCast(8 - 2 * l)) & 0x300);
                    signed8(tables.IQ2S_GRID[idx], b[34 + 4 * j + l], r.q[8 * l ..][0..8]);
                }
            }
            const d = f16le(b);
            const sc = b[(if (id == TypeId.IQ2_XS) @as(usize, 66) else 74) + j];
            r.s0 = d * (0.5 + @as(f32, @floatFromInt(sc & 15))) * 0.25;
            r.s1 = d * (0.5 + @as(f32, @floatFromInt(sc >> 4))) * 0.25;
        },
        TypeId.IQ3_S => {
            const b = blockAt(TypeId.IQ3_S, row, g);
            const qh: usize = b[66 + j];
            for (0..4) |l| {
                const idx0 = @as(usize, b[2 + 8 * j + 2 * l]) | ((qh << @intCast(8 - 2 * l)) & 256);
                const idx1 = @as(usize, b[3 + 8 * j + 2 * l]) | ((qh << @intCast(7 - 2 * l)) & 256);
                const grid = @as(u64, tables.IQ3S_GRID[idx0]) | (@as(u64, tables.IQ3S_GRID[idx1]) << 32);
                signed8(grid, b[74 + 4 * j + l], r.q[8 * l ..][0..8]);
            }
            const sc = (b[106 + j / 2] >> @intCast(4 * (j & 1))) & 15;
            r.s0 = f16le(b) * @as(f32, @floatFromInt(1 + 2 * sc));
            r.s1 = r.s0;
        },
        TypeId.IQ1_S => {
            const b = blockAt(TypeId.IQ1_S, row, g);
            const qh = std.mem.readInt(u16, b[34 + 2 * j ..][0..2], .little);
            for (0..4) |l| {
                const idx = @as(usize, b[2 + 4 * j + l]) | (((qh >> @intCast(3 * l)) & 7) << 8);
                signed8(tables.IQ1S_GRID[idx], 0, r.q[8 * l ..][0..8]);
            }
            const dl = f16le(b) * @as(f32, @floatFromInt(2 * ((qh >> 12) & 7) + 1));
            const delta: f32 = if (qh & 0x8000 != 0) -0.125 else 0.125;
            r.s0 = dl;
            r.s1 = dl;
            r.m = -dl * delta;
        },
        inline TypeId.IQ4_NL, TypeId.MXFP4 => |id| {
            const b = blockAt(id, row, g);
            unpackNibbles(b[b.len - 16 ..], if (id == TypeId.IQ4_NL) &tables.KVALUES_IQ4NL else &tables.KVALUES_FP4, &r.q);
            r.s0 = if (id == TypeId.IQ4_NL) f16le(b) else e8m0Half(b[0]);
            r.s1 = r.s0;
        },
        TypeId.IQ4_XS => {
            const b = blockAt(TypeId.IQ4_XS, row, g);
            const sh = std.mem.readInt(u16, b[2..4], .little);
            const ls = ((b[4 + j / 2] >> @intCast(4 * (j % 2))) & 15) |
                (((sh >> @intCast(2 * j)) & 3) << 4);
            unpackNibbles(b[8 + 16 * j ..], &tables.KVALUES_IQ4NL, &r.q);
            r.s0 = f16le(b) * @as(f32, @floatFromInt(@as(i8, @intCast(ls)) - 32));
            r.s1 = r.s0;
        },
        inline TypeId.Q5_0, TypeId.Q5_1 => |id| {
            const b = blockAt(id, row, g);
            const offset = if (id == TypeId.Q5_0) 2 else 4;
            const bias = if (id == TypeId.Q5_0) 16 else 0;
            const qh = u32le(b[offset..]);
            for (b[offset + 4 ..], 0..) |v, l| {
                r.q[l] = @as(i8, @intCast((v & 15) | (((qh >> @intCast(l)) & 1) << 4))) - bias;
                r.q[l + 16] = @as(i8, @intCast((v >> 4) | (((qh >> @intCast(l + 16)) & 1) << 4))) - bias;
            }
            r.s0 = f16le(b);
            r.s1 = r.s0;
            if (id == TypeId.Q5_1) r.m = -f16le(b[2..]);
        },
        TypeId.IQ1_M => {
            const b = blockAt(TypeId.IQ1_M, row, g);
            var scales: [4]u16 = undefined;
            var bits: u16 = 0;
            for (&scales, 0..) |*sc, i| {
                sc.* = std.mem.readInt(u16, b[48 + 2 * i ..][0..2], .little);
                bits |= (sc.* >> 12) << @intCast(4 * i);
            }
            const d = f16ToF32(bits);
            for (0..4) |l| {
                const h = b[32 + 2 * j + l / 2] >> @intCast(4 * (l % 2));
                const gv = tables.IQ1S_GRID[@as(usize, b[4 * j + l]) | (@as(usize, h & 7) << 8)];
                const delta: i8 = if (h & 8 != 0) -1 else 1;
                for (r.q[8 * l ..][0..8], 0..) |*q, jj| {
                    const v: i8 = @bitCast(@as(u8, @truncate(gv >> @intCast(8 * jj))));
                    q.* = 8 * v + delta;
                }
            }
            const s = scales[j / 2] >> @intCast(6 * (j % 2));
            r.s0 = d * @as(f32, @floatFromInt(2 * (s & 7) + 1)) * 0.125;
            r.s1 = d * @as(f32, @floatFromInt(2 * ((s >> 3) & 7) + 1)) * 0.125;
        },
        TypeId.Q2_0 => {
            const b = blockAt(TypeId.Q2_0, row, g);
            const h = g % 2;
            for (&r.q, 0..) |*q, l| {
                q.* = @as(i8, @intCast((b[2 + 8 * h + l / 4] >> @intCast(2 * (l % 4))) & 3)) - 1;
            }
            r.s0 = f16le(b);
            r.s1 = r.s0;
        },
        else => unreachable,
    }
    return r;
}

pub fn dequantRow(type_id: u32, raw: []const u8, out: []f32) !void {
    const block = blockLayout(type_id) orelse return error.UnsupportedType;
    if (!block.decodable) return error.UnsupportedType;
    if (out.len % 32 != 0) return error.BadShape;
    const blocks = out.len / block.cols + @intFromBool(out.len % block.cols != 0);
    if (blocks > raw.len / block.bytes) return error.BadShape;
    for (0..out.len / 32) |g| {
        const group = g32(type_id, raw, g);
        for (out[g * 32 ..][0..32], group.q, 0..) |*weight, q, i| {
            weight.* = (if (i < 16) group.s0 else group.s1) * @as(f32, @floatFromInt(q)) - group.m;
        }
    }
}

test "f16 and bf16 Rust bit parity for all encodings" {
    var f16_bits = std.hash.Fnv1a_64.init();
    var bf16_bits = std.hash.Fnv1a_64.init();
    var le: [4]u8 = undefined;
    for (0..65536) |i| {
        const bits: u16 = @intCast(i);
        std.mem.writeInt(u32, &le, @bitCast(f16ToF32(bits)), .little);
        f16_bits.update(&le);
        std.mem.writeInt(u32, &le, @bitCast(bf16ToF32(bits)), .little);
        bf16_bits.update(&le);
    }
    try std.testing.expectEqual(@as(u64, 0x5d79f1b086f30345), f16_bits.final());
    try std.testing.expectEqual(@as(u64, 0x446e9707b1d12d25), bf16_bits.final());
}

test "native decoders match Rust on seeded blocks and extreme scales" {
    const rust_fingerprints = [_]struct { u32, u64 }{
        .{ TypeId.Q5_0, 0xdb10573cc1f0a3cd },
        .{ TypeId.Q5_1, 0x7220c9210b60cde8 },
        .{ TypeId.Q3_K, 0x58a007e2c8e58323 },
        .{ TypeId.Q4_K, 0xfccc8d51cd874d02 },
        .{ TypeId.Q5_K, 0x2bf938831f2d5a57 },
        .{ TypeId.Q6_K, 0x6de4bc95db844b04 },
        .{ TypeId.IQ2_XXS, 0x5487e9f7f6b8381f },
        .{ TypeId.IQ2_XS, 0xe39812cca7e64953 },
        .{ TypeId.IQ3_XXS, 0xe9faef2d23f1aad2 },
        .{ TypeId.IQ1_S, 0xeac4d9620fbcf183 },
        .{ TypeId.IQ4_NL, 0xfe457aa03e771579 },
        .{ TypeId.IQ3_S, 0x660ee2c7275f5112 },
        .{ TypeId.IQ2_S, 0x350a1ec0d47280f5 },
        .{ TypeId.IQ4_XS, 0x50eed47707b012c4 },
        .{ TypeId.IQ1_M, 0x28914efe107e28ef },
        .{ TypeId.MXFP4, 0xe6530140a1a9b5cc },
        .{ TypeId.Q2_0, 0x20cf731606d0c682 },
    };
    const count = 64;
    const edges = [_]u16{ 0x0000, 0x8000, 0x0001, 0x03ff, 0x0400, 0x7bff, 0xfbff, 0x8001, 0x83ff };
    var raw_buf: [count * 210]u8 = undefined;
    var out_buf: [count * 256]f32 = undefined;

    for (rust_fingerprints) |fixture| {
        const id, const expected = fixture;
        errdefer std.debug.print("GGML type {d}\n", .{id});
        const block = blockLayout(id).?;
        try std.testing.expect(supported(id));
        const out = out_buf[0 .. count * block.cols];
        const raw = raw_buf[0..try rowBytes(id, out.len)];
        var rng = std.Random.DefaultPrng.init(0x1122_3344_5566_7788);
        rng.fill(raw);
        @memset(raw[0..block.bytes], 0);
        @memset(raw[block.bytes .. 2 * block.bytes], 0xff);
        for (0..count) |i| {
            const bytes = raw[i * block.bytes ..][0..block.bytes];
            if (id == TypeId.MXFP4) {
                if (i < 5) bytes[0] = ([_]u8{ 0, 255, 1, 2, 254 })[i];
                continue;
            }
            const bits = if (i < edges.len) edges[i] else rng.random().int(u16) & 0xfbff;
            switch (id) {
                TypeId.IQ1_M => for (0..4) |j| {
                    const at = 49 + 2 * j;
                    bytes[at] = (bytes[at] & 15) | (@as(u8, @truncate(bits >> @intCast(4 * j))) << 4);
                },
                TypeId.Q3_K, TypeId.Q6_K => std.mem.writeInt(u16, bytes[block.bytes - 2 ..][0..2], bits, .little),
                else => {
                    std.mem.writeInt(u16, bytes[0..2], bits, .little);
                    if (id == TypeId.Q4_K or id == TypeId.Q5_K or id == TypeId.Q5_1)
                        std.mem.writeInt(u16, bytes[2..4], edges[i % edges.len], .little);
                },
            }
        }
        try dequantRow(id, raw, out);
        var actual = std.hash.Fnv1a_64.init();
        for (out) |weight| {
            var le: [4]u8 = undefined;
            std.mem.writeInt(u32, &le, @bitCast(weight), .little);
            actual.update(&le);
        }
        try std.testing.expectEqual(expected, actual.final());
    }
}

test "sizing includes layout-only types and decode rejects bad shapes" {
    for ([_]u32{ TypeId.Q8_0, TypeId.Q2_K, TypeId.NVFP4 }, [_]usize{ 272, 84, 144 }) |id, bytes| {
        try std.testing.expect(!supported(id));
        try std.testing.expectEqual(bytes, try rowBytes(id, 256));
        try std.testing.expectError(error.UnsupportedType, dequantRow(id, &.{}, &.{}));
    }
    try std.testing.expectError(error.UnsupportedType, rowBytes(999, 256));
    try std.testing.expectEqual(@as(usize, 22), try rowBytes(TypeId.Q5_0, 63));
    var out: [32]f32 = undefined;
    try std.testing.expectError(error.BadShape, dequantRow(TypeId.Q5_0, &.{}, &out));
    try std.testing.expectError(error.BadShape, dequantRow(TypeId.Q5_0, &(@as([22]u8, @splat(0))), out[0..31]));
}
