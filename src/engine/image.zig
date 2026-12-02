const std = @import("std");
const Allocator = std.mem.Allocator;

pub const max_dimension = 4096;
pub const max_image_tokens = 4096;
pub const Dimensions = struct { width: usize, height: usize };
pub const ImageGrid = struct {
    width: usize,
    height: usize,
    patch_cols: usize,
    patch_rows: usize,
};

const Format = enum { png, jpeg, bmp, gif };
const png_signature = "\x89PNG\r\n\x1a\n";

fn format(bytes: []const u8) !Format {
    if (std.mem.startsWith(u8, bytes, png_signature)) return .png;
    if (std.mem.startsWith(u8, bytes, "\xff\xd8")) return .jpeg;
    if (std.mem.startsWith(u8, bytes, "BM")) return .bmp;
    if (std.mem.startsWith(u8, bytes, "GIF87a") or std.mem.startsWith(u8, bytes, "GIF89a")) return .gif;
    return error.UnsupportedImageFormat;
}

fn size(width: usize, height: usize) !Dimensions {
    if (width == 0 or height == 0) return error.InvalidImageDimensions;
    if (width > max_dimension or height > max_dimension) return error.ImageDimensionsExceeded;
    return .{ .width = width, .height = height };
}

pub const Image = struct {
    width: usize,
    height: usize,
    rgb: []u8,

    pub fn dimensions(bytes: []const u8) !Dimensions {
        return switch (try format(bytes)) {
            .png => (try Png.header(bytes)).size,
            .jpeg => blk: {
                var cursor: Cursor = .{ .rest = bytes[2..] };
                while (true) {
                    const marker = try jpegMarker(&cursor);
                    const segment = try jpegSegment(&cursor, marker);
                    if (marker == 0xc0) break :blk (try JpegFrame.parse(segment)).size;
                }
            },
            .bmp => (try Bmp.header(bytes)).size,
            .gif => try gifSize(bytes),
        };
    }

    pub fn decode(allocator: Allocator, bytes: []const u8) !Image {
        return switch (try format(bytes)) {
            .png => try Png.decode(allocator, bytes),
            .jpeg => try decodeJpeg(allocator, bytes[2..]),
            .bmp => try Bmp.decode(allocator, bytes),
            .gif => try decodeGif(allocator, bytes),
        };
    }

    pub fn deinit(self: *Image, allocator: Allocator) void {
        allocator.free(self.rgb);
        self.* = undefined;
    }

    pub fn hash(self: Image) u64 {
        var dimensions_le: [16]u8 = undefined;
        std.mem.writeInt(u64, dimensions_le[0..8], self.width, .little);
        std.mem.writeInt(u64, dimensions_le[8..16], self.height, .little);
        var h = std.hash.Fnv1a_64.init();
        h.update(&dimensions_le);
        h.update(self.rgb);
        return h.final();
    }

    pub fn resize(self: Image, allocator: Allocator, width: usize, height: usize) !Image {
        return self.resample(allocator, width, height, false);
    }

    pub fn resizeBicubic(self: Image, allocator: Allocator, width: usize, height: usize) !Image {
        return self.resample(allocator, width, height, true);
    }

    fn resample(self: Image, allocator: Allocator, width: usize, height: usize, comptime bicubic: bool) !Image {
        if (self.width == 0 or self.height == 0 or self.rgb.len != try rgbLength(self.width, self.height))
            return error.InvalidImageBuffer;
        if (width == 0 or height == 0) return error.InvalidImageDimensions;
        const rgb = try allocator.alloc(u8, try rgbLength(width, height));
        const sx = f32From(self.width) / f32From(width);
        const sy = f32From(self.height) / f32From(height);
        for (0..height) |y| {
            const center_y = (f32From(y) + 0.5) * sy - 0.5;
            const fy = if (bicubic) center_y else @max(center_y, 0);
            const y0 = @min(@as(isize, @intFromFloat(@floor(fy))), @as(isize, @intCast(self.height - 1)));
            const dy = fy - f32From(y0);
            for (0..width) |x| {
                const center_x = (f32From(x) + 0.5) * sx - 0.5;
                const fx = if (bicubic) center_x else @max(center_x, 0);
                const x0 = @min(@as(isize, @intFromFloat(@floor(fx))), @as(isize, @intCast(self.width - 1)));
                const dx = fx - f32From(x0);
                for (rgb[(y * width + x) * 3 ..][0..3], 0..) |*out, c| {
                    const p = if (bicubic) blk: {
                        var rows: [4]f32 = undefined;
                        for (cubicNeighbors(y0, self.height), &rows) |iy, *row| {
                            var samples: [4]f32 = undefined;
                            for (cubicNeighbors(x0, self.width), &samples) |ix, *sample| sample.* = self.pixel(ix, iy, c);
                            row.* = cubic(samples, dx);
                        }
                        break :blk cubic(rows, dy);
                    } else blk: {
                        const iy: usize = @intCast(y0);
                        const ix: usize = @intCast(x0);
                        const y1 = @min(iy + 1, self.height - 1);
                        const x1 = @min(ix + 1, self.width - 1);
                        break :blk self.pixel(ix, iy, c) * (1 - dx) * (1 - dy) +
                            self.pixel(x1, iy, c) * dx * (1 - dy) +
                            self.pixel(ix, y1, c) * (1 - dx) * dy +
                            self.pixel(x1, y1, c) * dx * dy;
                    };
                    out.* = @intFromFloat(std.math.clamp(@round(p), 0, 255));
                }
            }
        }
        return .{ .width = width, .height = height, .rgb = rgb };
    }

    fn pixel(self: Image, x: usize, y: usize, channel: usize) f32 {
        return f32From(self.rgb[(y * self.width + x) * 3 + channel]);
    }
};

fn rgbLength(w: usize, h: usize) !usize {
    return std.math.mul(usize, try std.math.mul(usize, w, h), 3);
}

fn f32From(n: anytype) f32 {
    return @floatFromInt(n);
}

fn cubicNeighbors(i: isize, len: usize) [4]usize {
    const last: isize = @intCast(len - 1);
    return .{ @intCast(@max(i - 1, 0)), @intCast(@max(i, 0)), @intCast(@min(i + 1, last)), @intCast(@min(i + 2, last)) };
}

fn cubic(p: [4]f32, t: f32) f32 {
    return p[1] + 0.5 * t * (p[2] - p[0] + t *
        (2 * p[0] - 5 * p[1] + 4 * p[2] - p[3] + t * (3 * (p[1] - p[2]) + p[3] - p[0])));
}

pub fn imageGrid(w: usize, h: usize, patch: usize, merge: usize, max_tokens: usize) ImageGrid {
    std.debug.assert(patch > 0 and merge > 0 and max_tokens > 0);
    const align_px = patch * merge;
    var sw = @max(w, 1);
    var sh = @max(h, 1);
    if (@as(u128, ceilDiv(sw, align_px)) * ceilDiv(sh, align_px) > max_tokens) {
        const aligned_area = @as(f64, @floatFromInt(max_tokens)) * @as(f64, @floatFromInt(align_px)) * @as(f64, @floatFromInt(align_px));
        const scale = @sqrt(aligned_area / @as(f64, @floatFromInt(@as(u128, sw) * sh)));
        sw = @max(1, @as(usize, @intFromFloat(@as(f64, @floatFromInt(sw)) * scale)) / align_px);
        sh = @max(1, @as(usize, @intFromFloat(@as(f64, @floatFromInt(sh)) * scale)) / align_px);
        while (@as(u128, sw) * sh > max_tokens) {
            if (sw >= sh) {
                sw = @min(sw - 1, @max(1, max_tokens / sh));
            } else {
                sh = @min(sh - 1, @max(1, max_tokens / sw));
            }
        }
        sw *= align_px;
        sh *= align_px;
    }
    return .{
        .width = sw,
        .height = sh,
        .patch_cols = ceilDiv(sw, align_px) * merge,
        .patch_rows = ceilDiv(sh, align_px) * merge,
    };
}

pub fn imageTokens(w: usize, h: usize, patch: usize, merge: usize, max_tokens: usize) usize {
    const grid = imageGrid(w, h, patch, merge, max_tokens);
    return (grid.patch_cols / merge) * (grid.patch_rows / merge);
}

fn ceilDiv(n: usize, d: usize) usize {
    return n / d + @intFromBool(n % d != 0);
}

const Cursor = struct {
    rest: []const u8,

    fn take(self: *Cursor, len: usize) ![]const u8 {
        if (len > self.rest.len) return error.TruncatedImage;
        const result = self.rest[0..len];
        self.rest = self.rest[len..];
        return result;
    }

    fn byte(self: *Cursor) !u8 {
        return (try self.take(1))[0];
    }

    fn int(self: *Cursor, comptime T: type, endian: std.builtin.Endian) !T {
        return std.mem.readInt(T, (try self.take(@sizeOf(T)))[0..@sizeOf(T)], endian);
    }
};

const Png = struct {
    size: Dimensions,
    depth: u8,
    color: u8,
    channels: usize,
    interlaced: bool,

    const passes = [_][4]usize{
        .{ 0, 0, 8, 8 }, .{ 4, 0, 8, 8 }, .{ 0, 4, 4, 8 }, .{ 2, 0, 4, 4 },
        .{ 0, 2, 2, 4 }, .{ 1, 0, 2, 2 }, .{ 0, 1, 1, 2 },
    };

    fn header(bytes: []const u8) !Png {
        var cursor: Cursor = .{ .rest = bytes[8..] };
        const ihdr = try chunk(&cursor);
        if (!std.mem.eql(u8, ihdr.kind, "IHDR") or ihdr.data.len != 13) return error.InvalidPng;
        const data = ihdr.data;
        const dimensions = try size(std.mem.readInt(u32, data[0..4], .big), std.mem.readInt(u32, data[4..8], .big));
        const depth = data[8];
        const channels: usize = switch (data[9]) {
            0 => if (depth == 1 or depth == 2 or depth == 4 or depth == 8 or depth == 16) 1 else return error.InvalidPng,
            2, 4, 6 => if (depth == 8 or depth == 16) @as(usize, if (data[9] == 2) 3 else if (data[9] == 4) 2 else 4) else return error.InvalidPng,
            3 => if (depth == 1 or depth == 2 or depth == 4 or depth == 8) 1 else return error.InvalidPng,
            else => return error.InvalidPng,
        };
        if (data[10] != 0 or data[11] != 0 or data[12] > 1) return error.InvalidPng;
        return .{ .size = dimensions, .depth = depth, .color = data[9], .channels = channels, .interlaced = data[12] == 1 };
    }

    fn chunk(cursor: *Cursor) !struct { kind: *const [4]u8, data: []const u8 } {
        const len = try cursor.int(u32, .big);
        if (len > 0x7fff_ffff) return error.InvalidPng;
        const raw = try cursor.take(@as(usize, len) + 4);
        if (std.hash.Crc32.hash(raw) != try cursor.int(u32, .big)) return error.InvalidPngChecksum;
        return .{ .kind = raw[0..4], .data = raw[4..] };
    }

    fn decode(allocator: Allocator, bytes: []const u8) !Image {
        const png = try header(bytes);
        const w = png.size.width;
        const h = png.size.height;
        var cursor: Cursor = .{ .rest = bytes[33..] };
        var compressed: std.ArrayList(u8) = .empty;
        defer compressed.deinit(allocator);
        var palette: []const u8 = &.{};
        var data_finished = false;
        while (true) {
            const next = try chunk(&cursor);
            const kind = std.mem.readInt(u32, next.kind, .big);
            switch (kind) {
                0x504c5445 => {
                    if (compressed.items.len != 0 or palette.len != 0 or next.data.len == 0 or
                        next.data.len % 3 != 0 or next.data.len > 768 or png.color == 0 or png.color == 4)
                        return error.InvalidPng;
                    if (png.color == 3 and next.data.len / 3 > (@as(usize, 1) << @intCast(png.depth))) return error.InvalidPng;
                    palette = next.data;
                },
                0x49444154 => {
                    if (data_finished or (png.color == 3 and palette.len == 0)) return error.InvalidPng;
                    try compressed.appendSlice(allocator, next.data);
                },
                0x49454e44 => {
                    if (next.data.len != 0 or compressed.items.len == 0) return error.InvalidPng;
                    break;
                },
                else => {
                    if (next.kind[0] & 0x20 == 0) return error.UnsupportedPngChunk;
                    if (compressed.items.len != 0) data_finished = true;
                },
            }
        }

        const rgb = try allocator.alloc(u8, w * h * 3);
        errdefer allocator.free(rgb);
        const pixel_bits = png.channels * png.depth;
        const stride = ceilDiv(pixel_bits, 8);
        const row_bytes = ceilDiv(w * pixel_bits, 8);
        const rows = try allocator.alloc(u8, 2 * row_bytes);
        defer allocator.free(rows);
        var input = std.Io.Reader.fixed(compressed.items);
        var window: [std.compress.flate.max_window_len]u8 = undefined;
        var zlib = std.compress.flate.Decompress.init(&input, .zlib, &window);
        const reader = &zlib.reader;
        for (if (png.interlaced) &passes else &[_][4]usize{.{ 0, 0, 1, 1 }}) |pass| {
            const x0, const y0, const dx, const dy = pass;
            if (x0 >= w or y0 >= h) continue;
            const cols = ceilDiv(w - x0, dx);
            const len = ceilDiv(cols * pixel_bits, 8);
            var prev = rows[0..len];
            var row = rows[row_bytes..][0..len];
            @memset(prev, 0);
            var y = y0;
            while (y < h) : (y += dy) {
                const filter = try reader.takeByte();
                try reader.readSliceAll(row);
                if (filter > 4) return error.InvalidPng;
                if (filter != 0) for (row, prev, 0..) |*v, up, i| {
                    const left = if (i < stride) 0 else row[i - stride];
                    v.* +%= switch (filter) {
                        1 => left,
                        2 => up,
                        3 => @intCast((@as(u16, left) + up) / 2),
                        4 => paeth(left, up, if (i < stride) 0 else prev[i - stride]),
                        else => unreachable,
                    };
                };
                for (0..cols) |col| {
                    const out = rgb[(y * w + x0 + col * dx) * 3 ..][0..3];
                    switch (png.color) {
                        0, 4 => @memset(out, png.sample(row, col * png.channels)),
                        2, 6 => for (out, 0..) |*value, c| {
                            value.* = png.sample(row, col * png.channels + c);
                        },
                        3 => {
                            const index = @as(usize, png.packedSample(row, col)) * 3;
                            if (index >= palette.len) return error.InvalidPng;
                            out.* = palette[index..][0..3].*;
                        },
                        else => unreachable,
                    }
                }
                std.mem.swap([]u8, &row, &prev);
            }
        }
        if (reader.takeByte()) |_| return error.InvalidPng else |err| {
            if (err != error.EndOfStream) return zlib.err orelse err;
        }
        return .{ .width = w, .height = h, .rgb = rgb };
    }

    fn packedSample(png: Png, row: []const u8, index: usize) u8 {
        const bit = index * png.depth;
        const mask: u8 = @intCast((@as(u16, 1) << @intCast(png.depth)) - 1);
        return (row[bit / 8] >> @intCast(8 - png.depth - bit % 8)) & mask;
    }

    fn sample(png: Png, row: []const u8, index: usize) u8 {
        if (png.depth == 16) {
            const v = std.mem.readInt(u16, row[index * 2 ..][0..2], .big);
            return @intCast((@as(u32, v) + 128) / 257);
        }
        return switch (png.depth) {
            8 => row[index],
            4 => png.packedSample(row, index) * 17,
            2 => png.packedSample(row, index) * 85,
            1 => png.packedSample(row, index) * 255,
            else => unreachable,
        };
    }

    fn paeth(a: u8, b: u8, c: u8) u8 {
        const p = @as(i16, a) + b - c;
        const da = @abs(p - a);
        const db = @abs(p - b);
        const dc = @abs(p - c);
        return if (da <= db and da <= dc) a else if (db <= dc) b else c;
    }
};

const Bmp = struct {
    size: Dimensions,
    pixel_offset: usize,
    channels: usize,
    top_down: bool,

    fn header(bytes: []const u8) !Bmp {
        if (bytes.len < 18) return error.TruncatedImage;
        const pixel_offset = std.mem.readInt(u32, bytes[10..14], .little);
        var cursor: Cursor = .{ .rest = bytes[14..] };
        const dib = try cursor.int(u32, .little);
        var width: usize = undefined;
        var height: i32 = undefined;
        if (dib == 12) {
            width = try cursor.int(u16, .little);
            height = try cursor.int(u16, .little);
        } else if (dib >= 40) {
            const signed_width = try cursor.int(i32, .little);
            if (signed_width <= 0) return error.InvalidImageDimensions;
            width = @intCast(signed_width);
            height = try cursor.int(i32, .little);
        } else return error.UnsupportedBmp;
        const dimensions = try size(width, @abs(height));
        if (try cursor.int(u16, .little) != 1) return error.InvalidBmp;
        const bits = try cursor.int(u16, .little);
        if (bits != 24 and bits != 32) return error.UnsupportedBmp;
        if (dib >= 40 and try cursor.int(u32, .little) != 0) return error.UnsupportedBmp;
        if (@as(u64, dib) + 14 > pixel_offset) return error.InvalidBmp;
        return .{ .size = dimensions, .pixel_offset = pixel_offset, .channels = bits / 8, .top_down = height < 0 };
    }

    fn decode(allocator: Allocator, bytes: []const u8) !Image {
        const bmp = try header(bytes);
        const w = bmp.size.width;
        const h = bmp.size.height;
        const stride = ceilDiv(w * bmp.channels, 4) * 4;
        if (bmp.pixel_offset > bytes.len or stride * h > bytes.len - bmp.pixel_offset) return error.TruncatedImage;
        const rgb = try allocator.alloc(u8, w * h * 3);
        for (0..h) |y| {
            const row = bmp.pixel_offset + (if (bmp.top_down) y else h - 1 - y) * stride;
            for (0..w) |x| {
                const bgr = bytes[row + x * bmp.channels ..][0..3];
                rgb[(y * w + x) * 3 ..][0..3].* = .{ bgr[2], bgr[1], bgr[0] };
            }
        }
        return .{ .width = w, .height = h, .rgb = rgb };
    }
};

fn gifSize(bytes: []const u8) !Dimensions {
    if (bytes.len < 13) return error.TruncatedImage;
    return size(std.mem.readInt(u16, bytes[6..8], .little), std.mem.readInt(u16, bytes[8..10], .little));
}

fn gifPalette(cursor: *Cursor, flags: u8) ![]const u8 {
    if (flags & 128 == 0) return &.{};
    return cursor.take(@as(usize, 6) << @intCast(flags & 7));
}

const GifBits = struct {
    cursor: *Cursor,
    available: usize = 0,
    bits: u24 = 0,
    bit_count: u5 = 0,

    fn code(self: *GifBits, width: u4) !u16 {
        while (self.bit_count < width) {
            if (self.available == 0) {
                self.available = try self.cursor.byte();
                if (self.available == 0) return error.TruncatedImage;
            }
            self.available -= 1;
            self.bits |= @as(u24, try self.cursor.byte()) << self.bit_count;
            self.bit_count += 8;
        }
        const value = self.bits & ((@as(u24, 1) << width) - 1);
        self.bits >>= width;
        self.bit_count -= width;
        return @intCast(value);
    }
};

fn decodeGif(allocator: Allocator, bytes: []const u8) !Image {
    const screen = try gifSize(bytes);
    var cursor: Cursor = .{ .rest = bytes[13..] };
    const global_palette = try gifPalette(&cursor, bytes[10]);
    var transparent: ?u8 = null;
    while (true) switch (try cursor.byte()) {
        0x2c => break,
        0x21 => {
            const label = try cursor.byte();
            if (label == 0xf9) {
                if (try cursor.byte() != 4) return error.InvalidGif;
                const control = try cursor.take(4);
                if (try cursor.byte() != 0) return error.InvalidGif;
                transparent = if (control[0] & 1 != 0) control[3] else null;
            } else {
                while (true) {
                    const len = try cursor.byte();
                    if (len == 0) break;
                    _ = try cursor.take(len);
                }
                if (label == 0x01) transparent = null;
            }
        },
        else => return error.InvalidGif,
    };

    const left = try cursor.int(u16, .little);
    const top = try cursor.int(u16, .little);
    const frame = try size(try cursor.int(u16, .little), try cursor.int(u16, .little));
    if (@as(usize, left) + frame.width > screen.width or @as(usize, top) + frame.height > screen.height)
        return error.InvalidGif;
    const flags = try cursor.byte();
    const local_palette = try gifPalette(&cursor, flags);
    const palette = if (local_palette.len == 0) global_palette else local_palette;
    if (palette.len == 0) return error.InvalidGif;
    const minimum = try cursor.byte();
    if (minimum < 2 or minimum > 8) return error.InvalidGif;

    const rgb = try allocator.alloc(u8, screen.width * screen.height * 3);
    errdefer allocator.free(rgb);
    @memset(rgb, 0);
    const starts = [_]usize{ 0, 4, 2, 1 };
    const steps = [_]usize{ 8, 8, 4, 2 };
    const interlaced = flags & 64 != 0;
    var x: usize = 0;
    var y: usize = 0;
    var pass: usize = 0;
    var written: usize = 0;

    var bits: GifBits = .{ .cursor = &cursor };
    const clear = @as(u16, 1) << @as(u4, @intCast(minimum));
    const end = clear + 1;
    var next = end + 1;
    var width: u4 = @intCast(minimum + 1);
    var previous: ?u16 = null;
    var first: u8 = undefined;
    var prefixes: [4096]u16 = undefined;
    var suffixes: [4096]u8 = undefined;
    var stack: [4096]u8 = undefined;
    while (true) {
        const code = try bits.code(width);
        if (code == clear) {
            next = end + 1;
            width = @intCast(minimum + 1);
            previous = null;
            continue;
        }
        if (code == end) break;
        if (code > next or (code >= clear and previous == null)) return error.InvalidGif;

        var current = code;
        var count: usize = 0;
        if (code == next) {
            current = previous orelse return error.InvalidGif;
            stack[0] = first;
            count = 1;
        }
        while (current >= clear) {
            stack[count] = suffixes[current];
            count += 1;
            current = prefixes[current];
        }
        first = @intCast(current);
        stack[count] = first;
        count += 1;

        if (previous) |prior| if (next < 4096) {
            prefixes[next] = prior;
            suffixes[next] = first;
            next += 1;
            if (next == @as(u16, 1) << width and width < 12) width += 1;
        };
        previous = code;

        if (count > frame.width * frame.height - written) return error.InvalidGif;
        while (count > 0) {
            count -= 1;
            const index = stack[count];
            const color = @as(usize, index) * 3;
            if (color >= palette.len) return error.InvalidGif;
            if (transparent != index) rgb[((top + y) * screen.width + left + x) * 3 ..][0..3].* = palette[color..][0..3].*;
            written += 1;
            x += 1;
            if (x == frame.width) {
                x = 0;
                y += if (interlaced) steps[pass] else 1;
                if (interlaced) while (y >= frame.height and pass + 1 < starts.len) {
                    pass += 1;
                    y = starts[pass];
                };
            }
        }
    }
    if (written != frame.width * frame.height) return error.InvalidGif;
    _ = try cursor.take(bits.available);
    while (true) {
        const len = try cursor.byte();
        if (len == 0) break;
        _ = try cursor.take(len);
    }
    return .{ .width = screen.width, .height = screen.height, .rgb = rgb };
}

const zigzag = [64]usize{
    0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6,  7,  14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
};

fn jpegMarker(cursor: *Cursor) !u8 {
    if (try cursor.byte() != 0xff) return error.InvalidJpeg;
    while (true) {
        const marker = try cursor.byte();
        if (marker == 0) return error.InvalidJpeg;
        if (marker != 0xff) return marker;
    }
}

fn jpegSegment(cursor: *Cursor, marker: u8) ![]const u8 {
    switch (marker) {
        0xc0, 0xc4, 0xda, 0xdb, 0xdd, 0xe0...0xef, 0xfe => {},
        0xc1...0xc3, 0xc5...0xcf, 0xdc, 0xde, 0xdf => return error.UnsupportedJpeg,
        else => return error.InvalidJpeg,
    }
    const len = try cursor.int(u16, .big);
    if (len < 2) return error.InvalidJpeg;
    return cursor.take(len - 2);
}

const JpegBits = struct {
    cursor: *Cursor,
    data: u8 = 0,
    left: u4 = 0,

    fn bit(self: *JpegBits) !u1 {
        if (self.left == 0) {
            self.data = try self.cursor.byte();
            if (self.data == 0xff and try self.cursor.byte() != 0) return error.TruncatedJpegScan;
            self.left = 8;
        }
        self.left -= 1;
        return @truncate(self.data >> @as(u3, @intCast(self.left)));
    }

    fn signed(self: *JpegBits, len: u8) !i32 {
        if (len == 0) return 0;
        var value: i32 = 0;
        for (0..len) |_| value = (value << 1) | try self.bit();
        return if (value < @as(i32, 1) << @as(u5, @intCast(len - 1)))
            value + 1 - (@as(i32, 1) << @as(u5, @intCast(len)))
        else
            value;
    }
};

const JpegHuffman = struct {
    start: [16]i32,
    count: [16]u8,
    offset: [16]usize,
    symbols: []const u8,

    fn parse(cursor: *Cursor) !JpegHuffman {
        const counts = (try cursor.take(16))[0..16].*;
        var table: JpegHuffman = .{ .start = undefined, .count = counts, .offset = undefined, .symbols = undefined };
        var code: i32 = 0;
        var total: usize = 0;
        var limit: i32 = 2;
        for (counts, 0..) |n, i| {
            if (code + n >= limit) return error.InvalidJpeg;
            table.start[i] = code;
            table.offset[i] = total;
            total += n;
            code = (code + n) << 1;
            limit <<= 1;
        }
        if (total == 0 or total > 256) return error.InvalidJpeg;
        table.symbols = try cursor.take(total);
        return table;
    }

    fn read(self: *const JpegHuffman, bits: *JpegBits) !u8 {
        var code: i32 = 0;
        for (self.start, self.count, self.offset) |first, count, offset| {
            code = (code << 1) | try bits.bit();
            const index = code - first;
            if (index >= 0 and index < count) return self.symbols[offset + @as(usize, @intCast(index))];
        }
        return error.InvalidJpegHuffmanCode;
    }
};

const JpegComponent = struct {
    id: u8,
    h: usize,
    v: usize,
    quant: u8,
    plane: []u8 = &.{},
    width: usize = 0,
    height: usize = 0,
    stride: usize = 0,
    decoded: bool = false,

    fn sample(self: JpegComponent, x: usize, y: usize, max_h: usize, max_v: usize) i32 {
        if (self.h == max_h and self.v == max_v) return self.plane[y * self.stride + x];
        const x0, const x1, const dx, const sx = jpegAxis(x, self.h, max_h, self.width);
        const y0, const y1, const dy, const sy = jpegAxis(y, self.v, max_v, self.height);
        const a = @as(i32, self.plane[y0 * self.stride + x0]) * (sx - dx) + @as(i32, self.plane[y0 * self.stride + x1]) * dx;
        const b = @as(i32, self.plane[y1 * self.stride + x0]) * (sx - dx) + @as(i32, self.plane[y1 * self.stride + x1]) * dx;
        return @divTrunc(a * (sy - dy) + b * dy + @divTrunc(sx * sy, 2), sx * sy);
    }
};

fn jpegAxis(pos: usize, factor: usize, max: usize, samples: usize) struct { usize, usize, i32, i32 } {
    if (factor == max) return .{ pos, pos, 0, 1 };
    const center: i32 = @as(i32, @intCast((2 * pos + 1) * factor)) - @as(i32, @intCast(max));
    const step: i32 = @intCast(2 * max);
    const lo = @divFloor(center, step);
    const hi: i32 = @intCast(samples - 1);
    return .{ @intCast(std.math.clamp(lo, 0, hi)), @intCast(std.math.clamp(lo + 1, 0, hi)), @mod(center, step), step };
}

const JpegFrame = struct {
    size: Dimensions,
    components: [3]JpegComponent = undefined,
    count: usize,
    max_h: usize = 1,
    max_v: usize = 1,

    fn parse(raw: []const u8) !JpegFrame {
        var cursor: Cursor = .{ .rest = raw };
        if (try cursor.byte() != 8) return error.UnsupportedJpeg;
        const height = try cursor.int(u16, .big);
        const width = try cursor.int(u16, .big);
        const dimensions = try size(width, height);
        const count = try cursor.byte();
        if (count != 1 and count != 3) return error.UnsupportedJpeg;
        if (cursor.rest.len != @as(usize, count) * 3) return error.InvalidJpeg;
        var frame: JpegFrame = .{ .size = dimensions, .count = count };
        for (frame.components[0..count], 0..) |*component, i| {
            const id = try cursor.byte();
            if (frame.find(id, i) != null) return error.InvalidJpeg;
            const factors = try cursor.byte();
            const h = factors >> 4;
            const v = factors & 15;
            const quant = try cursor.byte();
            if (h < 1 or h > 4 or v < 1 or v > 4 or quant > 3) return error.InvalidJpeg;
            frame.max_h = @max(frame.max_h, h);
            frame.max_v = @max(frame.max_v, v);
            component.* = .{ .id = id, .h = h, .v = v, .quant = quant };
        }
        return frame;
    }

    fn find(self: *const JpegFrame, id: u8, count: usize) ?usize {
        for (self.components[0..count], 0..) |c, i| if (c.id == id) return i;
        return null;
    }

    fn alloc(self: *JpegFrame, allocator: Allocator) !void {
        const cols = ceilDiv(self.size.width, self.max_h * 8);
        const rows = ceilDiv(self.size.height, self.max_v * 8);
        for (self.components[0..self.count]) |*c| {
            c.width = ceilDiv(self.size.width * c.h, self.max_h);
            c.height = ceilDiv(self.size.height * c.v, self.max_v);
            c.stride = cols * c.h * 8;
            c.plane = try allocator.alloc(u8, c.stride * rows * c.v * 8);
        }
    }

    fn image(self: JpegFrame, allocator: Allocator, adobe: ?u8) !Image {
        for (self.components[0..self.count]) |c| if (!c.decoded) return error.TruncatedJpegScan;
        const rgb_ids = self.find('R', self.count) != null and self.find('G', self.count) != null and self.find('B', self.count) != null;
        const direct_rgb = rgb_ids or adobe == 0;
        if (self.count == 3 and adobe != null and adobe.? > 1) return error.UnsupportedJpeg;
        const ids: [3]u8 = if (rgb_ids) .{ 'R', 'G', 'B' } else .{ 1, 2, 3 };
        const order: [3]usize = if (self.find(ids[0], self.count) != null and self.find(ids[1], self.count) != null and self.find(ids[2], self.count) != null)
            .{ self.find(ids[0], self.count).?, self.find(ids[1], self.count).?, self.find(ids[2], self.count).? }
        else
            .{ 0, 1, 2 };
        const w = self.size.width;
        const h = self.size.height;
        const rgb = try allocator.alloc(u8, w * h * 3);
        for (0..h) |y| {
            for (0..w) |x| {
                const out = rgb[(y * w + x) * 3 ..][0..3];
                const luma = self.components[order[0]].sample(x, y, self.max_h, self.max_v);
                if (self.count == 1) {
                    @memset(out, @intCast(luma));
                } else {
                    const cb = self.components[order[1]].sample(x, y, self.max_h, self.max_v);
                    const cr = self.components[order[2]].sample(x, y, self.max_h, self.max_v);
                    out.* = if (direct_rgb) .{ @intCast(luma), @intCast(cb), @intCast(cr) } else .{
                        @intCast(std.math.clamp(luma + @divFloor(91881 * (cr - 128) + 32768, 65536), 0, 255)),
                        @intCast(std.math.clamp(luma + @divFloor(-22554 * (cb - 128) - 46802 * (cr - 128) + 32768, 65536), 0, 255)),
                        @intCast(std.math.clamp(luma + @divFloor(116130 * (cb - 128) + 32768, 65536), 0, 255)),
                    };
                }
            }
        }
        return .{ .width = w, .height = h, .rgb = rgb };
    }
};

const JpegTables = struct {
    quant: [4]?[64]u16 = @splat(null),
    huffman: [2][4]?JpegHuffman = @splat(@splat(null)),
    restart: usize = 0,
};

const JpegScan = struct {
    component: *JpegComponent,
    quant: *const [64]u16,
    dc: *const JpegHuffman,
    ac: *const JpegHuffman,
    pred: i32 = 0,

    fn block(self: *JpegScan, bits: *JpegBits, x: usize, y: usize) !void {
        const dc_size = try self.dc.read(bits);
        if (dc_size > 11) return error.InvalidJpeg;
        self.pred += try bits.signed(dc_size);
        if (self.pred < -32768 or self.pred > 32767) return error.InvalidJpeg;
        var coeff: [64]f32 = @splat(0);
        coeff[0] = f32From(self.pred * @as(i32, self.quant[0]));
        var k: usize = 1;
        var has_ac = false;
        while (k < 64) {
            const symbol = try self.ac.read(bits);
            if (symbol == 0) break;
            if (symbol == 0xf0) {
                k += 16;
                if (k > 64) return error.InvalidJpeg;
                continue;
            }
            const len = symbol & 15;
            k += symbol >> 4;
            if (k >= 64 or len == 0 or len > 10) return error.InvalidJpeg;
            coeff[zigzag[k]] = f32From((try bits.signed(len)) * @as(i32, self.quant[k]));
            k += 1;
            has_ac = true;
        }
        const stride = self.component.stride;
        const dst = self.component.plane[y * stride + x ..];
        if (has_ac) {
            jpegIdct(&coeff, dst, stride);
        } else {
            const value = jpegSample(coeff[0] * 0.125);
            for (0..8) |row| @memset(dst[row * stride ..][0..8], value);
        }
    }
};

const idct_basis = blk: {
    @setEvalBranchQuota(10000);
    var basis: [8][8]f32 = undefined;
    for (&basis, 0..) |*row, x| {
        row[0] = 1.0 / @sqrt(8.0);
        for (1..8) |u| {
            const angle = @as(f64, @floatFromInt((2 * x + 1) * u)) * std.math.pi / 16.0;
            row[u] = @floatCast(0.5 * @cos(angle));
        }
    }
    break :blk basis;
};

fn jpegIdct(coeff: *const [64]f32, dst: []u8, stride: usize) void {
    var rows: [8][8]f32 = undefined;
    for (&rows, 0..) |*row, v| {
        for (row, &idct_basis) |*value, basis| {
            var sum: f32 = 0;
            inline for (0..8) |u| sum += coeff[v * 8 + u] * basis[u];
            value.* = sum;
        }
    }
    for (&idct_basis, 0..) |basis, y| {
        for (dst[y * stride ..][0..8], 0..) |*value, x| {
            var sum: f32 = 0;
            inline for (0..8) |v| sum += rows[v][x] * basis[v];
            value.* = jpegSample(sum);
        }
    }
}

fn jpegSample(value: f32) u8 {
    return @intFromFloat(std.math.clamp(@floor(value + 128.5), 0, 255));
}

fn jpegScan(frame: *JpegFrame, tables: *const JpegTables, raw: []const u8, cursor: *Cursor) !void {
    var header: Cursor = .{ .rest = raw };
    const count = try header.byte();
    if (count == 0 or count > frame.count) return error.InvalidJpeg;
    var scans: [3]JpegScan = undefined;
    var blocks: usize = 0;
    for (scans[0..count], 0..) |*scan, i| {
        const component = &frame.components[frame.find(try header.byte(), frame.count) orelse return error.InvalidJpeg];
        if (component.decoded) return error.InvalidJpeg;
        for (scans[0..i]) |other| if (other.component == component) return error.InvalidJpeg;
        const selectors = try header.byte();
        if (selectors >> 4 > 3 or selectors & 15 > 3) return error.InvalidJpeg;
        scan.* = .{
            .component = component,
            .quant = if (tables.quant[component.quant]) |*q| q else return error.InvalidJpeg,
            .dc = if (tables.huffman[0][selectors >> 4]) |*dc| dc else return error.InvalidJpeg,
            .ac = if (tables.huffman[1][selectors & 15]) |*ac| ac else return error.InvalidJpeg,
        };
        blocks += component.h * component.v;
    }
    if (!std.mem.eql(u8, header.rest, &.{ 0, 63, 0 })) return error.UnsupportedJpeg;
    if (count > 1 and blocks > 10) return error.InvalidJpeg;

    const cols = if (count == 1) ceilDiv(scans[0].component.width, 8) else ceilDiv(frame.size.width, 8 * frame.max_h);
    const rows = if (count == 1) ceilDiv(scans[0].component.height, 8) else ceilDiv(frame.size.height, 8 * frame.max_v);
    var interval: usize = 0;
    var restart: u3 = 0;
    var bits: JpegBits = .{ .cursor = cursor };
    for (0..rows) |row| {
        for (0..cols) |col| {
            if (tables.restart != 0 and interval == tables.restart) {
                if (try jpegMarker(cursor) != @as(u8, 0xd0) + restart) return error.InvalidJpegRestart;
                restart +%= 1;
                bits.left = 0;
                interval = 0;
                for (scans[0..count]) |*scan| scan.pred = 0;
            }
            for (scans[0..count]) |*scan| {
                const nx = if (count == 1) 1 else scan.component.h;
                const ny = if (count == 1) 1 else scan.component.v;
                for (0..ny) |y| for (0..nx) |x| {
                    try scan.block(&bits, (col * nx + x) * 8, (row * ny + y) * 8);
                };
            }
            interval += 1;
        }
    }
    for (scans[0..count]) |scan| scan.component.decoded = true;
}

fn decodeJpeg(allocator: Allocator, bytes: []const u8) !Image {
    var cursor: Cursor = .{ .rest = bytes };
    var frame: ?JpegFrame = null;
    defer if (frame) |*f| {
        for (f.components[0..f.count]) |c| allocator.free(c.plane);
    };
    var tables: JpegTables = .{};
    var adobe: ?u8 = null;
    while (true) {
        const marker = try jpegMarker(&cursor);
        if (marker == 0xd9) return if (frame) |f| f.image(allocator, adobe) else error.InvalidJpeg;
        const raw = try jpegSegment(&cursor, marker);
        var segment: Cursor = .{ .rest = raw };
        switch (marker) {
            0xc0 => {
                if (frame != null) return error.InvalidJpeg;
                frame = try JpegFrame.parse(raw);
                try frame.?.alloc(allocator);
            },
            0xc4 => while (segment.rest.len != 0) {
                const selector = try segment.byte();
                if (selector >> 4 > 1 or selector & 15 > 3) return error.InvalidJpeg;
                tables.huffman[selector >> 4][selector & 15] = try JpegHuffman.parse(&segment);
            },
            0xda => if (frame) |*f| try jpegScan(f, &tables, raw, &cursor) else return error.InvalidJpeg,
            0xdb => while (segment.rest.len != 0) {
                const selector = try segment.byte();
                if (selector >> 4 > 1 or selector & 15 > 3) return error.InvalidJpeg;
                var quant: [64]u16 = undefined;
                for (&quant) |*v| {
                    v.* = if (selector >> 4 == 0) try segment.byte() else try segment.int(u16, .big);
                    if (v.* == 0) return error.InvalidJpeg;
                }
                tables.quant[selector & 15] = quant;
            },
            0xdd => {
                tables.restart = try segment.int(u16, .big);
                if (segment.rest.len != 0) return error.InvalidJpeg;
            },
            0xee => if (raw.len >= 12 and std.mem.startsWith(u8, raw, "Adobe")) {
                adobe = raw[11];
            },
            else => {},
        }
    }
}
