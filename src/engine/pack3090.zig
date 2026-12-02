const std = @import("std");
const codecs = @import("codecs.zig");
const repack = @import("repack.zig");
const Sha256 = std.crypto.hash.sha2.Sha256;
const Allocator = std.mem.Allocator;

pub const header_bytes = 128;
pub const entry_bytes = 128;
pub const slab_alignment = 4096;
pub const version = 1;
const plane_alignment = 16;
pub const magic = "INK3090\x00";

pub const Profile = enum(u32) { lossless, lowbit };
pub const Layout = enum(u8) { gguf, split3090, q4_3090, q3_3090 };
pub const TensorClass = enum { attn_q, attn_gate, attn_output, output, expert_gate_up, expert_down, preserved };

pub const Traffic = struct {
    layer_visits: []const u32,
    active_experts: usize,

    pub fn fromConfig(config: *const @import("core").Config, visits: []u32) !Traffic {
        if (visits.len != config.n_phys) return error.BadTrafficShape;
        for (visits, 0..) |*n, layer| {
            n.* = if (layer >= config.core_start and layer < config.core_end) std.math.cast(u32, config.n_passes) orelse return error.Overflow else 1;
        }
        return .{ .layer_visits = visits, .active_experts = config.n_expert_used };
    }
};

pub const Quality = struct {
    elements: u64 = 0,
    source_energy: f64 = 0,
    result_energy: f64 = 0,
    dot: f64 = 0,
    squared_error: f64 = 0,

    pub fn add(self: *Quality, source: []const f32, result: []const f32) void {
        for (source, result) |x, y| {
            const a: f64 = x;
            const b: f64 = y;
            self.source_energy += a * a;
            self.result_energy += b * b;
            self.dot += a * b;
            self.squared_error += (a - b) * (a - b);
        }
        self.elements += source.len;
    }

    pub fn cosine(self: Quality) f64 {
        if (self.source_energy == 0 and self.result_energy == 0) return 1;
        if (self.source_energy == 0 or self.result_energy == 0) return 0;
        return self.dot / @sqrt(self.source_energy * self.result_energy);
    }

    pub fn relativeL2(self: Quality) f64 {
        return if (self.source_energy == 0 and self.squared_error == 0) 0 else @sqrt(self.squared_error / self.source_energy);
    }

    pub fn rmse(self: Quality) f64 {
        return if (self.elements == 0) 0 else @sqrt(self.squared_error / @as(f64, @floatFromInt(self.elements)));
    }
};

pub const ClassStats = struct {
    source_active_bytes: u64 = 0,
    packed_active_bytes: u64 = 0,
    elements: u64 = 0,
    quality: ?Quality = null,
};

pub const Stats = struct {
    source_file_bytes: u64,
    packed_file_bytes: u64,
    elements: u64 = 0,
    source_active_bytes: u64 = 0,
    packed_active_bytes: u64 = 0,
    classes: [@typeInfo(TensorClass).@"enum".field_names.len]ClassStats = @splat(.{}),

    pub fn sourceBpw(self: Stats) f64 {
        return bpw(self.source_file_bytes, self.elements);
    }

    pub fn packedBpw(self: Stats) f64 {
        return bpw(self.packed_file_bytes, self.elements);
    }

    fn bpw(bytes: u64, elements: u64) f64 {
        return @as(f64, @floatFromInt(bytes)) * 8 / @as(f64, @floatFromInt(elements));
    }
};

pub const Entry = struct {
    name: []const u8,
    dims: [4]usize,
    rank: u8,
    ggml_type: u32,
    layout: Layout,
    quant_offset: usize,
    scale_offset: usize,
    end_offset: usize,
};

pub const Planes = struct { quant: []const u8, scales: []const u8 };

pub const Ink3090File = struct {
    map: std.Io.File.MemoryMap,
    profile: Profile,
    directory: []const u8,
    gguf_prefix: []const u8,
    slab: []align(slab_alignment) const u8,
    source_file_bytes: u64,
    slab_sha256: [32]u8,

    pub fn open(io: std.Io, path: []const u8) !Ink3090File {
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        errdefer file.close(io);
        const size = std.math.cast(usize, (try file.stat(io)).size) orelse return error.Overflow;
        if (size < header_bytes) return error.TruncatedInk3090;
        var map = try std.Io.File.MemoryMap.create(io, file, .{ .len = size, .protection = .{ .read = true }, .populate = false });
        errdefer map.destroy(io);
        if (map.section == null) return error.MmapUnavailable;

        const header = map.memory[0..header_bytes];
        if (!std.mem.eql(u8, header[0..8], magic)) return error.BadInk3090Magic;
        if (read(u32, header, 8) != version) return error.UnsupportedInk3090Version;
        const profile = std.enums.fromInt(Profile, read(u32, header, 12)) orelse return error.BadInk3090Profile;
        const entry_count = read(u32, header, 16);
        if (entry_count == 0 or read(u32, header, 20) != 0) return error.BadInk3090Header;
        const dir_end = try mulAdd(entry_count, entry_bytes, header_bytes);
        const prefix_len = try readSize(header, 24);
        const prefix_end = try std.math.add(usize, dir_end, prefix_len);
        const start = try readSize(header, 32);
        const slab_len = try readSize(header, 40);
        const source_bytes = read(u64, header, 48);
        if (prefix_len < 24 or source_bytes < prefix_len or read(u64, header, 56) != 0 or
            start != try alignSize(prefix_end, slab_alignment) or start > size or slab_len != size - start)
            return error.BadInk3090Header;
        const directory = map.memory[header_bytes..dir_end];
        const prefix = map.memory[dir_end..prefix_end];
        if (!std.mem.eql(u8, prefix[0..4], "GGUF") or
            !std.mem.eql(u8, &manifestHash(header, directory, prefix), header[64..96]))
            return error.BadInk3090Manifest;

        var end: usize = 0;
        var previous: []const u8 = "";
        for (0..entry_count) |i| {
            const raw = directory[i * entry_bytes ..][0..entry_bytes];
            const entry = try decodeEntry(raw);
            if (std.mem.order(u8, previous, entry.name) != .lt) return error.BadInk3090Directory;
            previous = entry.name;
            if (entry.layout != try tensorLayout(profile, tensorClass(entry.name), entry.ggml_type, entry.dims[0]))
                return error.BadInk3090Directory;
            const expected = try place(entry, end);
            if (entry.quant_offset != expected.quant_offset or entry.scale_offset != expected.scale_offset or
                entry.end_offset != expected.end_offset or entry.end_offset > slab_len)
                return error.BadInk3090Directory;
            end = entry.end_offset;
        }
        if (end != slab_len) return error.BadInk3090Directory;

        return .{
            .map = map,
            .profile = profile,
            .directory = directory,
            .gguf_prefix = prefix,
            .slab = @alignCast(map.memory[start..]),
            .source_file_bytes = source_bytes,
            .slab_sha256 = header[96..128].*,
        };
    }

    pub fn close(self: *Ink3090File, io: std.Io) void {
        const file = self.map.file;
        self.map.destroy(io);
        file.close(io);
        self.* = undefined;
    }

    pub fn verifySlab(self: *const Ink3090File) !void {
        var digest: [32]u8 = undefined;
        Sha256.hash(self.slab, &digest, .{});
        if (!std.mem.eql(u8, &digest, &self.slab_sha256)) return error.BadInk3090Slab;
    }

    pub fn count(self: *const Ink3090File) usize {
        return self.directory.len / entry_bytes;
    }

    pub fn at(self: *const Ink3090File, i: usize) Entry {
        return decodeEntry(self.directory[i * entry_bytes ..][0..entry_bytes]) catch unreachable;
    }

    pub fn tensor(self: *const Ink3090File, name: []const u8) ?Entry {
        var low: usize = 0;
        var high = self.count();
        while (low < high) {
            const mid = low + (high - low) / 2;
            const entry = self.at(mid);
            switch (std.mem.order(u8, entry.name, name)) {
                .lt => low = mid + 1,
                .gt => high = mid,
                .eq => return entry,
            }
        }
        return null;
    }

    pub fn planes(self: *const Ink3090File, entry: Entry) Planes {
        if (entry.scale_offset == 0) return .{ .quant = self.slab[entry.quant_offset..entry.end_offset], .scales = &.{} };
        const row = rowLayout(entry.layout, entry.ggml_type, entry.dims[0]) catch unreachable;
        const nrows = entry.dims[1] * entry.dims[2] * entry.dims[3];
        return .{
            .quant = self.slab[entry.quant_offset..][0 .. row.quant * nrows],
            .scales = self.slab[entry.scale_offset..entry.end_offset],
        };
    }
};

fn read(comptime T: type, bytes: []const u8, at: usize) T {
    return std.mem.readInt(T, bytes[at..][0..@sizeOf(T)], .little);
}

fn write(comptime T: type, bytes: []u8, at: usize, value: T) void {
    std.mem.writeInt(T, bytes[at..][0..@sizeOf(T)], value, .little);
}

fn readSize(bytes: []const u8, at: usize) !usize {
    return std.math.cast(usize, read(u64, bytes, at)) orelse error.Overflow;
}

fn mulAdd(count: usize, stride: usize, offset: usize) !usize {
    return std.math.add(usize, try std.math.mul(usize, count, stride), offset);
}

fn alignSize(size: usize, alignment: usize) !usize {
    return std.math.add(usize, size, (alignment - size % alignment) % alignment);
}

fn manifestHash(header: []const u8, directory: []const u8, prefix: []const u8) [32]u8 {
    var hash = Sha256.init(.{});
    hash.update(header[0..64]);
    hash.update(header[96..128]);
    hash.update(directory);
    hash.update(prefix);
    return hash.finalResult();
}

fn emptyTail(bytes: []const u8) bool {
    return std.mem.findNone(u8, bytes, &.{0}) == null;
}

fn decodeEntry(raw: *const [entry_bytes]u8) !Entry {
    const len = std.mem.indexOfScalar(u8, raw[0..64], 0) orelse return error.BadInk3090Directory;
    const rank = raw[101];
    if (len == 0 or !emptyTail(raw[len..64]) or !std.unicode.utf8ValidateSlice(raw[0..len]) or
        rank == 0 or rank > 4 or read(u16, raw, 102) != 0) return error.BadInk3090Directory;
    var dims: [4]usize = undefined;
    for (&dims, 0..) |*d, i| {
        d.* = try readSize(raw, 64 + i * 8);
        if (d.* == 0 or (i >= rank and d.* != 1)) return error.BadInk3090Directory;
    }
    return .{
        .name = raw[0..len],
        .dims = dims,
        .rank = rank,
        .ggml_type = read(u32, raw, 96),
        .layout = std.enums.fromInt(Layout, raw[100]) orelse return error.BadInk3090Directory,
        .quant_offset = try readSize(raw, 104),
        .scale_offset = try readSize(raw, 112),
        .end_offset = try readSize(raw, 120),
    };
}

fn encodeEntry(entry: Entry, raw: *[entry_bytes]u8) void {
    @memset(raw, 0);
    @memcpy(raw[0..entry.name.len], entry.name);
    for (entry.dims, 0..) |dim, i| write(u64, raw, 64 + 8 * i, dim);
    write(u32, raw, 96, entry.ggml_type);
    raw[100] = @backingInt(entry.layout);
    raw[101] = entry.rank;
    write(u64, raw, 104, entry.quant_offset);
    write(u64, raw, 112, entry.scale_offset);
    write(u64, raw, 120, entry.end_offset);
}

fn tensorClass(name: []const u8) TensorClass {
    if (std.mem.eql(u8, name, "output.weight")) return .output;
    const layer = layerName(name) orelse return .preserved;
    inline for (.{ "attn_q", "attn_gate", "attn_output", "ffn_gate_up_exps", "ffn_down_exps" }, .{
        TensorClass.attn_q, TensorClass.attn_gate, TensorClass.attn_output, TensorClass.expert_gate_up, TensorClass.expert_down,
    }) |key, class| {
        if (std.mem.eql(u8, layer.suffix, key ++ ".weight")) return class;
    }
    return .preserved;
}

fn layerName(name: []const u8) ?struct { layer: usize, suffix: []const u8 } {
    if (!std.mem.startsWith(u8, name, "blk.")) return null;
    const dot = std.mem.indexOfScalar(u8, name[4..], '.') orelse return null;
    return .{
        .layer = std.fmt.parseInt(usize, name[4..][0..dot], 10) catch return null,
        .suffix = name[5 + dot ..],
    };
}

fn tensorLayout(profile: Profile, class: TensorClass, ty: u32, cols: usize) !Layout {
    if (profile == .lowbit) {
        switch (class) {
            .attn_q, .attn_gate, .attn_output, .output => if (ty == codecs.TypeId.Q8_0) return .q4_3090,
            .expert_gate_up, .expert_down => if (ty == codecs.TypeId.Q4_K or ty == codecs.TypeId.Q5_0) {
                if (cols % 64 != 0) return error.BadQ3Shape;
                return .q3_3090;
            },
            .preserved => {},
        }
    }
    if (ty == codecs.TypeId.Q8_0 or ty == codecs.TypeId.NVFP4 or
        (repack.splits(ty) and ((ty != codecs.TypeId.Q5_0 and ty != codecs.TypeId.Q5_1) or cols % 128 == 0)))
        return .split3090;
    return .gguf;
}

fn rowLayout(layout: Layout, ty: u32, cols: usize) !struct { source: usize, quant: usize, scales: usize } {
    const block = codecs.blockLayout(ty) orelse switch (ty) {
        0 => codecs.Block{ .cols = 1, .bytes = 4 },
        1, 30 => codecs.Block{ .cols = 1, .bytes = 2 },
        else => return error.UnsupportedType,
    };
    const block_cols, const block_bytes = .{ block.cols, block.bytes };
    if (cols % block_cols != 0) return error.BadShape;
    const blocks = cols / block_cols;
    const source = try std.math.mul(usize, blocks, block_bytes);
    return switch (layout) {
        .gguf => .{ .source = source, .quant = source, .scales = 0 },
        .q4_3090 => .{ .source = source, .quant = cols / 2, .scales = cols / 16 },
        .q3_3090 => .{ .source = source, .quant = cols / 8 * 3, .scales = cols / 32 },
        .split3090 => switch (ty) {
            codecs.TypeId.Q8_0 => .{ .source = source, .quant = cols, .scales = blocks * 2 },
            codecs.TypeId.NVFP4 => .{ .source = source, .quant = cols / 2, .scales = blocks * 4 },
            else => split: {
                const split = try repack.splitLayout(ty);
                break :split .{ .source = source, .quant = blocks * split.quantBytes(), .scales = blocks * split.scale_bytes };
            },
        },
    };
}

fn place(seed: Entry, offset: usize) !Entry {
    var entry = seed;
    const nrows = try std.math.mul(usize, try std.math.mul(usize, seed.dims[1], seed.dims[2]), seed.dims[3]);
    const row = try rowLayout(seed.layout, seed.ggml_type, seed.dims[0]);
    entry.quant_offset = try alignSize(offset, plane_alignment);
    const quant_end = try mulAdd(row.quant, nrows, entry.quant_offset);
    entry.scale_offset = if (row.scales == 0) 0 else try alignSize(quant_end, plane_alignment);
    entry.end_offset = if (row.scales == 0) quant_end else try mulAdd(row.scales, nrows, entry.scale_offset);
    return entry;
}

fn activeRows(entry: Entry, class: TensorClass, traffic: Traffic) !usize {
    if (std.mem.eql(u8, entry.name, "token_embd.weight")) return 1;
    const rows = entry.dims[1] * entry.dims[2] * entry.dims[3];
    const name = layerName(entry.name) orelse return rows;
    if (name.layer >= traffic.layer_visits.len) return error.BadTrafficShape;
    const visits = traffic.layer_visits[name.layer];
    if (std.mem.startsWith(u8, name.suffix, "loop_")) return try std.math.mul(usize, rows, visits -| 1);
    if (class == .expert_gate_up or class == .expert_down) {
        if (entry.rank != 3 or traffic.active_experts > entry.dims[2]) return error.BadTrafficShape;
        return try std.math.mul(usize, entry.dims[1] * traffic.active_experts, visits);
    }
    return try std.math.mul(usize, rows, visits);
}

const Packing = struct {
    directory: []u8,
    entries: []Entry,
    prefix: []const u8,
    slab_offset: usize,
    stats: Stats,
};

fn plan(allocator: Allocator, gguf: *const @import("core").Gguf, profile: Profile, traffic: Traffic) !Packing {
    const tensors = gguf.tensors;
    if (tensors.len == 0 or tensors.len > std.math.maxInt(u32)) return error.BadTensorCount;
    const entries = try allocator.alloc(Entry, tensors.len);
    errdefer allocator.free(entries);
    const directory = try allocator.alloc(u8, try std.math.mul(usize, tensors.len, entry_bytes));
    errdefer allocator.free(directory);
    var prefix_end = gguf.map.?.memory.len;
    var stats: Stats = .{ .source_file_bytes = gguf.map.?.memory.len, .packed_file_bytes = 0 };
    for (tensors, entries) |t, *entry| {
        if (t.name.len == 0 or t.name.len >= 64 or std.mem.indexOfScalar(u8, t.name, 0) != null or
            t.dims.len == 0 or t.dims.len > 4) return error.BadShape;
        var dims: [4]usize = @splat(1);
        for (t.dims, dims[0..t.dims.len]) |dim, *d| {
            d.* = std.math.cast(usize, dim) orelse return error.Overflow;
            if (d.* == 0) return error.BadShape;
        }
        prefix_end = @min(prefix_end, t.offset);
        entry.* = .{
            .name = t.name,
            .dims = dims,
            .rank = @intCast(t.dims.len),
            .ggml_type = t.ty.id(),
            .layout = try tensorLayout(profile, tensorClass(t.name), t.ty.id(), dims[0]),
            .quant_offset = 0,
            .scale_offset = 0,
            .end_offset = 0,
        };
    }
    std.mem.sortUnstable(Entry, entries, {}, struct {
        fn lessThan(_: void, left: Entry, right: Entry) bool {
            return std.mem.order(u8, left.name, right.name) == .lt;
        }
    }.lessThan);

    var end: usize = 0;
    var previous: []const u8 = "";
    for (entries, 0..) |*entry, i| {
        if (std.mem.eql(u8, previous, entry.name)) return error.DuplicateTensor;
        previous = entry.name;
        entry.* = try place(entry.*, end);
        end = entry.end_offset;
        encodeEntry(entry.*, directory[i * entry_bytes ..][0..entry_bytes]);
        const class = tensorClass(entry.name);
        const row = try rowLayout(entry.layout, entry.ggml_type, entry.dims[0]);
        const n = try activeRows(entry.*, class, traffic);
        const before = try std.math.mul(usize, n, row.source);
        const after = try std.math.mul(usize, n, row.quant + row.scales);
        const elements = try gguf.tensor(entry.name).?.nElements();
        stats.source_active_bytes = try std.math.add(u64, stats.source_active_bytes, before);
        stats.packed_active_bytes = try std.math.add(u64, stats.packed_active_bytes, after);
        stats.elements = try std.math.add(u64, stats.elements, elements);
        const c = &stats.classes[@backingInt(class)];
        c.source_active_bytes = try std.math.add(u64, c.source_active_bytes, before);
        c.packed_active_bytes = try std.math.add(u64, c.packed_active_bytes, after);
        c.elements = try std.math.add(u64, c.elements, elements);
    }
    const slab_offset = try alignSize(try std.math.add(usize, header_bytes + directory.len, prefix_end), slab_alignment);
    stats.packed_file_bytes = try std.math.add(usize, slab_offset, end);
    return .{
        .directory = directory,
        .entries = entries,
        .prefix = gguf.map.?.memory[0..prefix_end],
        .slab_offset = slab_offset,
        .stats = stats,
    };
}

pub fn measureGguf(allocator: Allocator, gguf: *const @import("core").Gguf, profile: Profile, traffic: Traffic) !Stats {
    const packing = try plan(allocator, gguf, profile, traffic);
    defer allocator.free(packing.entries);
    defer allocator.free(packing.directory);
    return packing.stats;
}

pub fn packGgufToInk3090(allocator: Allocator, io: std.Io, gguf: *const @import("core").Gguf, path: []const u8, profile: Profile, traffic: Traffic) !Stats {
    var packing = try plan(allocator, gguf, profile, traffic);
    defer allocator.free(packing.entries);
    defer allocator.free(packing.directory);
    var output = try std.Io.Dir.cwd().createFileAtomic(io, path, .{});
    defer output.deinit(io);
    try output.file.setLength(io, packing.stats.packed_file_bytes);

    const results = try allocator.alloc(anyerror!?Quality, packing.entries.len);
    defer allocator.free(results);
    var job: PackJob = .{
        .io = io,
        .gguf = gguf,
        .file = output.file,
        .slab_offset = packing.slab_offset,
        .entries = packing.entries,
        .results = results,
    };
    var threads: [63]std.Thread = undefined;
    const count = @min(threads.len, (std.Thread.getCpuCount() catch 1) - 1);
    var spawned: usize = 0;
    while (spawned < count) : (spawned += 1) threads[spawned] = std.Thread.spawn(.{}, PackJob.run, .{&job}) catch break;
    job.run();
    for (threads[0..spawned]) |thread| thread.join();
    for (packing.entries, results) |entry, result| {
        if (try result) |quality| {
            const total = &packing.stats.classes[@backingInt(tensorClass(entry.name))].quality;
            if (total.* == null) total.* = .{};
            inline for (@typeInfo(Quality).@"struct".field_names) |name| @field(total.*.?, name) += @field(quality, name);
        }
    }

    var header: [header_bytes]u8 = @splat(0);
    @memcpy(header[0..8], magic);
    write(u32, &header, 8, version);
    write(u32, &header, 12, @backingInt(profile));
    write(u32, &header, 16, @intCast(packing.entries.len));
    write(u64, &header, 24, packing.prefix.len);
    write(u64, &header, 32, packing.slab_offset);
    write(u64, &header, 40, packing.stats.packed_file_bytes - packing.slab_offset);
    write(u64, &header, 48, packing.stats.source_file_bytes);
    {
        var slab = try std.Io.File.MemoryMap.create(io, output.file, .{
            .len = @intCast(packing.stats.packed_file_bytes),
            .protection = .{ .read = true },
            .populate = false,
        });
        defer slab.destroy(io);
        Sha256.hash(slab.memory[packing.slab_offset..], header[96..128], .{});
    }
    header[64..96].* = manifestHash(&header, packing.directory, packing.prefix);
    try output.file.writePositionalAll(io, &header, 0);
    try output.file.writePositionalAll(io, packing.directory, header_bytes);
    try output.file.writePositionalAll(io, packing.prefix, header_bytes + packing.directory.len);
    try output.link(io);
    return packing.stats;
}

const PackJob = struct {
    io: std.Io,
    gguf: *const @import("core").Gguf,
    file: std.Io.File,
    slab_offset: usize,
    entries: []const Entry,
    results: []anyerror!?Quality,
    next: std.atomic.Value(usize) = .init(0),

    fn run(self: *PackJob) void {
        while (true) {
            const j = self.next.fetchAdd(1, .monotonic);
            if (j >= self.entries.len) return;
            self.results[j] = packEntry(std.heap.page_allocator, self.io, self.gguf, self.file, self.slab_offset, self.entries[j]);
        }
    }
};

fn packEntry(allocator: Allocator, io: std.Io, gguf: *const @import("core").Gguf, file: std.Io.File, slab_offset: usize, entry: Entry) !?Quality {
    const raw = gguf.data(gguf.tensor(entry.name).?);
    const row = try rowLayout(entry.layout, entry.ggml_type, entry.dims[0]);
    const cols = entry.dims[0];
    const nrows = entry.dims[1] * entry.dims[2] * entry.dims[3];
    if (entry.layout == .gguf) {
        try file.writePositionalAll(io, raw, slab_offset + entry.quant_offset);
        return null;
    }
    const chunk_rows = @min(nrows, @max(1, 512 * 1024 / (row.quant + row.scales)));
    const quant = try allocator.alloc(u8, chunk_rows * row.quant);
    defer allocator.free(quant);
    const scales = try allocator.alloc(u8, chunk_rows * row.scales);
    defer allocator.free(scales);
    const changed = entry.layout == .q4_3090 or entry.layout == .q3_3090;
    const weights = try allocator.alloc(f32, if (changed) cols else 0);
    defer allocator.free(weights);
    const decoded = try allocator.alloc(f32, weights.len);
    defer allocator.free(decoded);
    var quality: Quality = .{};
    var first: usize = 0;
    while (first < nrows) {
        const count = @min(chunk_rows, nrows - first);
        const source = raw[first * row.source ..][0 .. count * row.source];
        const qs = quant[0 .. count * row.quant];
        const sc = scales[0 .. count * row.scales];
        if (entry.layout == .split3090) {
            switch (entry.ggml_type) {
                codecs.TypeId.Q8_0, codecs.TypeId.NVFP4 => {
                    const scale_bytes: usize = if (entry.ggml_type == codecs.TypeId.Q8_0) 2 else 4;
                    const code_bytes: usize = 32;
                    for (0..source.len / (scale_bytes + code_bytes)) |b| {
                        const block = source[b * (scale_bytes + code_bytes) ..][0 .. scale_bytes + code_bytes];
                        @memcpy(sc[b * scale_bytes ..][0..scale_bytes], block[0..scale_bytes]);
                        @memcpy(qs[b * code_bytes ..][0..code_bytes], block[scale_bytes..]);
                    }
                },
                else => (try repack.splitLayout(entry.ggml_type)).copyRows(null, source, qs, sc, count, cols / codecs.blockLayout(entry.ggml_type).?.cols),
            }
        } else for (0..count) |r| {
            const src = source[r * row.source ..][0..row.source];
            if (entry.ggml_type == codecs.TypeId.Q8_0) {
                for (0..cols / 32) |b| {
                    const block = src[b * 34 ..][0..34];
                    const d = codecs.f16ToF32(read(u16, block, 0));
                    for (block[2..], weights[b * 32 ..][0..32]) |q, *x| x.* = d * @as(f32, @floatFromInt(@as(i8, @bitCast(q))));
                }
            } else try codecs.dequantRow(entry.ggml_type, src, weights);
            const q = qs[r * row.quant ..][0..row.quant];
            const d = sc[r * row.scales ..][0..row.scales];
            if (entry.layout == .q4_3090) {
                try quantizeRowQ4_3090(weights, q, d);
                try dequantRowQ4_3090(q, d, decoded);
            } else {
                try quantizeRowQ3_3090(weights, q, d);
                try dequantRowQ3_3090(q, d, decoded);
            }
            quality.add(weights, decoded);
        }
        try file.writePositionalAll(io, qs, slab_offset + entry.quant_offset + first * row.quant);
        try file.writePositionalAll(io, sc, slab_offset + entry.scale_offset + first * row.scales);
        first += count;
    }
    return if (changed) quality else null;
}

const Fit = struct { scale: f16, error_sum: f64, dot: f64, norm: f64 };

fn score(comptime bits: comptime_int, values: []const f32, d: f64) Fit {
    const scale: f16 = @floatCast(std.math.clamp(d, 0x1p-24, 65504));
    const step: f64 = scale;
    const V = @Vector(8, f64);
    const lo: V = @splat(-(1 << (bits - 1)));
    const hi: V = @splat((1 << (bits - 1)) - 1);
    const inv: V = @splat(1 / step);
    var err: V = @splat(0);
    var dot: V = @splat(0);
    var norm: V = @splat(0);
    var i: usize = 0;
    while (i < values.len) : (i += 8) {
        const x: V = @floatCast(@as(@Vector(8, f32), values[i..][0..8].*));
        const q = @max(lo, @min(hi, @round(x * inv)));
        const r = x - q * @as(V, @splat(step));
        err += r * r;
        dot += x * q;
        norm += q * q;
    }
    return .{ .scale = scale, .error_sum = @reduce(.Add, err), .dot = @reduce(.Add, dot), .norm = @reduce(.Add, norm) };
}

fn fitScale(comptime bits: comptime_int, values: []const f32) !f16 {
    var extent: f64 = 0;
    for (values) |x| {
        if (!std.math.isFinite(x)) return error.NonFiniteWeight;
        const abs_scaled = if (x >= 0)
            @as(f64, x) / ((1 << (bits - 1)) - 1)
        else
            -@as(f64, x) / (1 << (bits - 1));
        extent = @max(extent, abs_scaled);
    }
    if (extent == 0) return 0;
    var best = score(bits, values, extent);
    for (8..24) |i| {
        const trial = score(bits, values, extent * @as(f64, @floatFromInt(i)) / 20);
        if (trial.error_sum < best.error_sum) best = trial;
    }
    for (0..4) |_| {
        if (best.norm == 0) break;
        const trial = score(bits, values, best.dot / best.norm);
        if (trial.error_sum >= best.error_sum) break;
        best = trial;
    }
    return best.scale;
}

fn quantCode(comptime bits: comptime_int, weight: f32, inverse: f64) u8 {
    const q: i8 = @intFromFloat(std.math.clamp(@round(@as(f64, weight) * inverse), -(1 << (bits - 1)), (1 << (bits - 1)) - 1));
    return @as(u8, @bitCast(q)) & ((1 << bits) - 1);
}

pub fn quantizeRowQ4_3090(weights: []const f32, quant: []u8, scales: []u8) !void {
    try quantizeRow(4, 32, weights, quant, scales);
}

pub fn dequantRowQ4_3090(quant: []const u8, scales: []const u8, weights: []f32) !void {
    try dequantRow(4, 32, quant, scales, weights);
}

pub fn quantizeRowQ3_3090(weights: []const f32, quant: []u8, scales: []u8) !void {
    try quantizeRow(3, 64, weights, quant, scales);
}

pub fn dequantRowQ3_3090(quant: []const u8, scales: []const u8, weights: []f32) !void {
    try dequantRow(3, 64, quant, scales, weights);
}

fn quantizeRow(comptime bits: comptime_int, comptime group: comptime_int, weights: []const f32, quant: []u8, scales: []u8) !void {
    if (weights.len % group != 0 or quant.len != weights.len / 8 * bits or scales.len != weights.len / group * 2)
        return error.BadShape;
    for (0..weights.len / group) |b| {
        const values = weights[b * group ..][0..group];
        const scale = try fitScale(bits, values);
        write(u16, scales, b * 2, @bitCast(scale));
        const inverse = if (scale == 0) 0 else 1 / @as(f64, scale);
        if (bits == 4) {
            for (0..16) |i| quant[b * 16 + i] = quantCode(4, values[i], inverse) | (quantCode(4, values[16 + i], inverse) << 4);
        } else {
            const stride = weights.len / 8;
            for (0..group / 32) |half| {
                var planes: [3]u32 = @splat(0);
                for (values[half * 32 ..][0..32], 0..) |weight, i| {
                    const q = quantCode(3, weight, inverse);
                    const bit: u5 = @intCast(i % 4 * 8 + i / 4);
                    inline for (0..3) |p| planes[p] |= @as(u32, (q >> p) & 1) << bit;
                }
                inline for (0..3) |p| write(u32, quant, p * stride + (b * (group / 32) + half) * 4, planes[p]);
            }
        }
    }
}

fn dequantRow(comptime bits: comptime_int, comptime group: comptime_int, quant: []const u8, scales: []const u8, weights: []f32) !void {
    if (weights.len % group != 0 or quant.len != weights.len / 8 * bits or scales.len != weights.len / group * 2)
        return error.BadShape;
    const S = if (bits == 4) i4 else i3;
    const U = if (bits == 4) u4 else u3;
    for (0..weights.len / 32) |b| {
        const scale = codecs.f16ToF32(read(u16, scales, b / (group / 32) * 2));
        const row = weights[b * 32 ..][0..32];
        if (bits == 4) {
            for (quant[b * 16 ..][0..16], 0..) |pair, i| {
                row[i] = scale * @as(f32, @floatFromInt(@as(S, @bitCast(@as(U, @truncate(pair))))));
                row[i + 16] = scale * @as(f32, @floatFromInt(@as(S, @bitCast(@as(U, @truncate(pair >> 4))))));
            }
        } else {
            const stride = weights.len / 8;
            const planes = [3]u32{ read(u32, quant, b * 4), read(u32, quant, stride + b * 4), read(u32, quant, 2 * stride + b * 4) };
            for (row, 0..) |*weight, i| {
                const bit: u5 = @intCast(i % 4 * 8 + i / 4);
                const q: U = @truncate(((planes[0] >> bit) & 1) | (((planes[1] >> bit) & 1) << 1) | (((planes[2] >> bit) & 1) << 2));
                weight.* = scale * @as(f32, @floatFromInt(@as(S, @bitCast(q))));
            }
        }
    }
}

test {
    _ = codecs;
    _ = repack;
    std.testing.refAllDecls(Ink3090File);

    _ = &quantizeRowQ4_3090;
    _ = &dequantRowQ4_3090;
    _ = &quantizeRowQ3_3090;
    _ = &dequantRowQ3_3090;
}
