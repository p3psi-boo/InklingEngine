const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Data = union(enum) {
    f32: []f32,
    i32: []i32,
    i64: []i64,
    u32: []u32,
};

pub const Npy = struct {
    shape: []usize,
    data: Data,

    pub fn deinit(self: *Npy, allocator: Allocator) void {
        allocator.free(self.shape);
        switch (self.data) {
            inline else => |values| allocator.free(values),
        }
        self.* = undefined;
    }
};

pub fn read(allocator: Allocator, io: std.Io, path: []const u8) !Npy {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited);
    defer allocator.free(bytes);
    return parse(allocator, bytes);
}

pub fn parse(allocator: Allocator, bytes: []const u8) !Npy {
    if (!std.mem.startsWith(u8, bytes, "\x93NUMPY")) return error.InvalidNpyMagic;
    if (bytes.len < 10) return error.TruncatedNpy;
    const offset: usize = switch (bytes[6]) {
        1 => 10,
        2 => 12,
        else => return error.UnsupportedNpyVersion,
    };
    if (bytes.len < offset) return error.TruncatedNpy;
    const header_len = if (offset == 10)
        std.mem.readInt(u16, bytes[8..10], .little)
    else
        std.mem.readInt(u32, bytes[8..12], .little);
    if (header_len > bytes.len - offset) return error.TruncatedNpy;
    const header = bytes[offset..][0..header_len];
    if (!std.unicode.utf8ValidateSlice(header)) return error.InvalidNpyHeader;
    const descr_field = std.mem.trimStart(u8, try field(header, "descr"), &std.ascii.whitespace);
    if (descr_field.len < 2 or (descr_field[0] != '\'' and descr_field[0] != '"')) return error.InvalidNpyHeader;
    const descr_end = std.mem.findScalarPos(u8, descr_field, 1, descr_field[0]) orelse return error.InvalidNpyHeader;
    const descr = descr_field[1..descr_end];
    const order = std.mem.trimStart(u8, try field(header, "fortran_order"), &std.ascii.whitespace);
    if (std.mem.startsWith(u8, order, "True")) return error.UnsupportedFortranOrder;
    if (!std.mem.startsWith(u8, order, "False")) return error.InvalidNpyHeader;

    const shape_field = std.mem.trimStart(u8, try field(header, "shape"), &std.ascii.whitespace);
    if (shape_field.len == 0 or shape_field[0] != '(') return error.InvalidNpyHeader;
    const close = std.mem.findScalar(u8, shape_field, ')') orelse return error.InvalidNpyHeader;
    var parts = std.mem.splitScalar(u8, shape_field[1..close], ',');
    var shape: std.ArrayList(usize) = .empty;
    defer shape.deinit(allocator);
    while (parts.next()) |part| {
        const n = std.mem.trim(u8, part, &std.ascii.whitespace);
        if (n.len == 0) {
            if (parts.peek() != null) return error.InvalidNpyHeader;
            break;
        }
        try shape.append(allocator, try std.fmt.parseInt(usize, n, 10));
    }
    var count: usize = 1;
    if (std.mem.findScalar(usize, shape.items, 0) != null) {
        count = 0;
    } else {
        for (shape.items) |dim| count = try std.math.mul(usize, count, dim);
    }
    const owned_shape = try shape.toOwnedSlice(allocator);
    errdefer allocator.free(owned_shape);
    const raw = bytes[offset + header_len ..];
    const data: Data = if (std.mem.eql(u8, descr, "<f4"))
        .{ .f32 = try decode(f32, allocator, raw, count) }
    else if (std.mem.eql(u8, descr, "<i4"))
        .{ .i32 = try decode(i32, allocator, raw, count) }
    else if (std.mem.eql(u8, descr, "<i8"))
        .{ .i64 = try decode(i64, allocator, raw, count) }
    else if (std.mem.eql(u8, descr, "<u4"))
        .{ .u32 = try decode(u32, allocator, raw, count) }
    else
        return error.UnsupportedNpyDtype;
    return .{ .shape = owned_shape, .data = data };
}

fn field(header: []const u8, comptime key: []const u8) ![]const u8 {
    const i = std.mem.find(u8, header, "'" ++ key ++ "'") orelse
        std.mem.find(u8, header, "\"" ++ key ++ "\"") orelse return error.InvalidNpyHeader;
    const rest = std.mem.trimStart(u8, header[i + key.len + 2 ..], &std.ascii.whitespace);
    if (rest.len == 0 or rest[0] != ':') return error.InvalidNpyHeader;
    return rest[1..];
}

fn decode(comptime T: type, allocator: Allocator, raw: []const u8, count: usize) ![]T {
    if (count > raw.len / @sizeOf(T)) return error.TruncatedNpy;
    const Int = if (T == f32) u32 else T;
    const values = try allocator.alloc(T, count);
    for (values, 0..) |*value, i| {
        value.* = @bitCast(std.mem.readInt(Int, raw[i * @sizeOf(T) ..][0..@sizeOf(T)], .little));
    }
    return values;
}
