const std = @import("std");
const builtin = @import("builtin");
const utf8Lossy = @import("root.zig").utf8Lossy;
const Allocator = std.mem.Allocator;

pub const GgmlType = enum(u32) {
    f32 = 0,
    f16 = 1,
    q5_0 = 6,
    q5_1 = 7,
    q8_0 = 8,
    q2_k = 10,
    q3_k = 11,
    q4_k = 12,
    q5_k = 13,
    q6_k = 14,
    iq2_xxs = 16,
    iq2_xs = 17,
    iq3_xxs = 18,
    iq1_s = 19,
    iq4_nl = 20,
    iq3_s = 21,
    iq2_s = 22,
    iq4_xs = 23,
    iq1_m = 29,
    bf16 = 30,
    mxfp4 = 39,
    nvfp4 = 40,
    q2_0 = 42,
    _,

    pub fn block(self: GgmlType) error{UnsupportedGgmlType}!struct { usize, usize } {
        return switch (self) {
            .f32 => .{ 1, 4 },
            .f16, .bf16 => .{ 1, 2 },
            .q5_0 => .{ 32, 22 },
            .q5_1 => .{ 32, 24 },
            .q8_0 => .{ 32, 34 },
            .q2_k => .{ 256, 84 },
            .q3_k, .iq3_s => .{ 256, 110 },
            .q4_k => .{ 256, 144 },
            .q5_k => .{ 256, 176 },
            .q6_k => .{ 256, 210 },
            .iq2_xxs => .{ 256, 66 },
            .iq2_xs => .{ 256, 74 },
            .iq3_xxs => .{ 256, 98 },
            .iq1_s => .{ 256, 50 },
            .iq4_nl => .{ 32, 18 },
            .iq2_s => .{ 256, 82 },
            .iq4_xs => .{ 256, 136 },
            .iq1_m => .{ 256, 56 },
            .mxfp4 => .{ 32, 17 },
            .nvfp4 => .{ 64, 36 },
            .q2_0 => .{ 64, 18 },
            else => error.UnsupportedGgmlType,
        };
    }

    pub fn id(self: GgmlType) u32 {
        return @backingInt(self);
    }

    pub fn name(self: GgmlType, allocator: Allocator) ![]u8 {
        inline for (@typeInfo(GgmlType).@"enum".field_names) |field| {
            if (self == @field(GgmlType, field)) {
                return std.ascii.upperString(try allocator.alloc(u8, field.len), field);
            }
        }
        return std.fmt.allocPrint(allocator, "type {d}", .{self.id()});
    }
};

pub const Value = union(enum(u32)) {
    u8: u8,
    i8: i8,
    u16: u16,
    i16: i16,
    u32: u32,
    i32: i32,
    f32: f32,
    bool: bool,
    str: []const u8,
    arr: []const Value,
    u64: u64,
    i64: i64,
    f64: f64,

    pub fn asU64(self: Value) ?u64 {
        return switch (self) {
            .u8, .u16, .u32, .u64 => |v| v,
            .i8, .i16, .i32, .i64 => |v| std.math.cast(u64, v),
            .bool => |v| @intFromBool(v),
            else => null,
        };
    }

    pub fn asF64(self: Value) ?f64 {
        return switch (self) {
            .f32, .f64 => |v| v,
            else => if (self.asU64()) |v| @as(f64, @floatFromInt(v)) else null,
        };
    }

    pub fn asStr(self: Value) ?[]const u8 {
        return if (self == .str) self.str else null;
    }

    pub fn asArr(self: Value) ?[]const Value {
        return if (self == .arr) self.arr else null;
    }
};

pub const TensorInfo = struct {
    name: []const u8,
    dims: []const u64,
    ty: GgmlType,
    offset: usize,
    n_bytes: usize,

    pub fn nElements(self: TensorInfo) !u64 {
        var elements: u64 = 1;
        for (self.dims) |dim| elements = try std.math.mul(u64, elements, dim);
        return elements;
    }
};

const Cursor = struct {
    rest: []const u8,

    fn take(self: *Cursor, len: usize) error{TruncatedGguf}![]const u8 {
        if (len > self.rest.len) return error.TruncatedGguf;
        const bytes = self.rest[0..len];
        self.rest = self.rest[len..];
        return bytes;
    }

    fn int(self: *Cursor, comptime T: type) !T {
        return std.mem.readInt(T, (try self.take(@sizeOf(T)))[0..@sizeOf(T)], .little);
    }

    fn count(self: *Cursor, comptime T: type) !usize {
        return std.math.cast(usize, try self.int(T)) orelse error.Overflow;
    }

    fn str(self: *Cursor, allocator: Allocator) ![]const u8 {
        const bytes = try self.take(try self.count(u64));
        return if (std.unicode.utf8ValidateSlice(bytes)) bytes else try utf8Lossy(allocator, bytes);
    }

    fn value(self: *Cursor, allocator: Allocator, tag: u32, depth: usize) anyerror!Value {
        return switch (tag) {
            0 => .{ .u8 = try self.int(u8) },
            1 => .{ .i8 = try self.int(i8) },
            2 => .{ .u16 = try self.int(u16) },
            3 => .{ .i16 = try self.int(i16) },
            4 => .{ .u32 = try self.int(u32) },
            5 => .{ .i32 = try self.int(i32) },
            6 => .{ .f32 = @bitCast(try self.int(u32)) },
            7 => .{ .bool = try self.int(u8) != 0 },
            8 => .{ .str = try self.str(allocator) },
            9 => arr: {
                if (depth == 128) return error.MetadataNestingTooDeep;
                const element_tag = try self.int(u32);
                const len = try self.count(u64);
                if (len > self.rest.len) return error.TruncatedGguf;
                const items = try allocator.alloc(Value, len);
                for (items) |*item| item.* = try self.value(allocator, element_tag, depth + 1);
                break :arr .{ .arr = items };
            },
            10 => .{ .u64 = try self.int(u64) },
            11 => .{ .i64 = try self.int(i64) },
            12 => .{ .f64 = @bitCast(try self.int(u64)) },
            else => error.UnknownMetadataType,
        };
    }
};

pub const Gguf = struct {
    arena: std.heap.ArenaAllocator,
    map: ?std.Io.File.MemoryMap,
    version: u32,
    alignment: usize,
    kv: std.StringHashMapUnmanaged(Value),
    tensors: []const TensorInfo,
    index: std.StringHashMapUnmanaged(usize),

    pub fn open(allocator: Allocator, io: std.Io, path: []const u8) !Gguf {
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        errdefer file.close(io);
        const size = std.math.cast(usize, (try file.stat(io)).size) orelse return error.Overflow;
        if (size < 24) return error.TruncatedGguf;
        var map = try std.Io.File.MemoryMap.create(io, file, .{
            .len = size,
            .protection = .{ .read = true },
            .populate = false,
        });
        errdefer map.destroy(io);

        var g = try fromPrefix(allocator, map.memory, size);
        g.map = map;
        return g;
    }

    pub fn fromPrefix(allocator: Allocator, prefix: []const u8, size: usize) !Gguf {
        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const a = arena.allocator();
        var cursor: Cursor = .{ .rest = prefix };
        if (!std.mem.eql(u8, try cursor.take(4), "GGUF")) return error.InvalidGgufMagic;
        const version = try cursor.int(u32);
        if (version != 2 and version != 3) return error.UnsupportedGgufVersion;
        const n_tensors = try cursor.count(u64);
        const n_kv = try cursor.count(u64);
        if (n_kv > cursor.rest.len / 13) return error.TruncatedGguf;

        var kv: std.StringHashMapUnmanaged(Value) = .empty;
        for (0..n_kv) |_| {
            const key = try cursor.str(a);
            const tag = try cursor.int(u32);
            try kv.put(a, key, try cursor.value(a, tag, 0));
        }

        if (n_tensors > cursor.rest.len / 24) return error.TruncatedGguf;
        const tensors = try a.alloc(TensorInfo, n_tensors);
        var index: std.StringHashMapUnmanaged(usize) = .empty;
        for (tensors, 0..) |*t, i| {
            const name = try cursor.str(a);
            const nd = try cursor.count(u32);
            if (nd > cursor.rest.len / 8) return error.TruncatedGguf;
            const dims = try a.alloc(u64, nd);
            for (dims) |*dim| dim.* = try cursor.int(u64);
            const ty: GgmlType = @fromBackingInt(try cursor.int(u32));
            t.* = .{ .name = name, .dims = dims, .ty = ty, .offset = try cursor.count(u64), .n_bytes = 0 };
            const elements = std.math.cast(usize, try t.nElements()) orelse return error.Overflow;
            const block_elements, const block_bytes = try ty.block();
            if (elements % block_elements != 0) return error.InvalidTensorBlockSize;
            t.n_bytes = try std.math.mul(usize, elements / block_elements, block_bytes);
            try index.put(a, name, i);
        }

        const alignment = std.math.cast(usize, if (kv.get("general.alignment")) |v| v.asU64() orelse 32 else 32) orelse return error.Overflow;
        if (alignment == 0) return error.InvalidGgufAlignment;
        const pos = prefix.len - cursor.rest.len;
        const data_start = try std.math.add(usize, pos, (alignment - pos % alignment) % alignment);
        for (tensors) |*t| {
            t.offset = try std.math.add(usize, t.offset, data_start);
            if (t.offset > size or t.n_bytes > size - t.offset) return error.TruncatedTensor;
        }
        return .{ .arena = arena, .map = null, .version = version, .alignment = alignment, .kv = kv, .tensors = tensors, .index = index };
    }

    pub fn deinit(self: *Gguf, io: std.Io) void {
        self.arena.deinit();
        if (self.map) |*map| {
            const file = map.file;
            map.destroy(io);
            file.close(io);
        }
        self.* = undefined;
    }

    pub fn tensor(self: *const Gguf, name: []const u8) ?*const TensorInfo {
        return if (self.index.get(name)) |i| &self.tensors[i] else null;
    }

    pub fn require(self: *const Gguf, name: []const u8) !*const TensorInfo {
        return self.tensor(name) orelse error.MissingTensor;
    }

    pub fn data(self: *const Gguf, t: *const TensorInfo) []const u8 {
        return self.map.?.memory[t.offset..][0..t.n_bytes];
    }

    pub fn adviseSequential(self: *const Gguf) !void {
        if (builtin.os.tag == .linux and self.map.?.section != null) {
            try std.posix.madvise(@alignCast(self.map.?.memory.ptr), self.map.?.memory.len, std.posix.MADV.SEQUENTIAL);
        }
    }

    pub fn adviseWillNeed(self: *const Gguf, t: *const TensorInfo) !void {
        if (builtin.os.tag == .linux) try self.advise(t, std.posix.MADV.WILLNEED);
    }

    pub fn adviseDontNeed(self: *const Gguf, t: *const TensorInfo) !void {
        if (builtin.os.tag == .linux) try self.advise(t, std.posix.MADV.DONTNEED);
    }

    fn advise(self: *const Gguf, t: *const TensorInfo, advice: u32) !void {
        if (builtin.os.tag == .linux and self.map.?.section != null and t.n_bytes != 0) {
            const start = std.mem.alignBackward(usize, t.offset, std.heap.pageSize());
            try std.posix.madvise(@alignCast(self.map.?.memory[start..].ptr), t.offset - start + t.n_bytes, advice);
        }
    }

    pub fn get(self: *const Gguf, key: []const u8) ?Value {
        return self.kv.get(key);
    }

    pub fn getU64(self: *const Gguf, key: []const u8) !u64 {
        return (self.get(key) orelse return error.MissingMetadata).asU64() orelse error.InvalidMetadata;
    }

    pub fn getF64(self: *const Gguf, key: []const u8) !f64 {
        return (self.get(key) orelse return error.MissingMetadata).asF64() orelse error.InvalidMetadata;
    }

    pub fn getStr(self: *const Gguf, key: []const u8) ![]const u8 {
        return (self.get(key) orelse return error.MissingMetadata).asStr() orelse error.InvalidMetadata;
    }
};
