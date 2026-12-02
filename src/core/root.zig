const std = @import("std");

pub const gguf = @import("gguf.zig");
pub const config = @import("config.zig");
pub const npy = @import("npy.zig");
pub const tokenizer = @import("tokenizer.zig");
pub const chat = @import("chat.zig");

pub const Gguf = gguf.Gguf;
pub const GgmlType = gguf.GgmlType;
pub const TensorInfo = gguf.TensorInfo;
pub const Config = config.Config;
pub const Pass = config.Pass;
pub const Tokenizer = tokenizer.Tokenizer;
pub const fatbin = @embedFile("inkling_fatbin");

comptime {
    if (@import("builtin").is_test) {
        _ = fatbin.len;
        for (.{ gguf, Gguf, GgmlType, gguf.Value, TensorInfo, Config, npy, npy.Npy, tokenizer, Tokenizer, tokenizer.PreTokenizer, chat, chat.Parser, chat.Rendered, chat.Events }) |T| {
            std.testing.refAllDecls(T);
        }
    }
}

pub fn utf8Chunk(bytes: []const u8) union(enum) { valid: usize, invalid: usize, incomplete } {
    if (bytes[0] == 0xc0 or bytes[0] == 0xc1 or bytes[0] >= 0xf5) return .{ .invalid = 1 };
    const len = std.unicode.utf8ByteSequenceLength(bytes[0]) catch return .{ .invalid = 1 };
    for (1..len) |i| {
        if (i == bytes.len) return .incomplete;
        const min: u8 = if (i == 1) switch (bytes[0]) {
            0xe0 => 0xa0,
            0xf0 => 0x90,
            else => 0x80,
        } else 0x80;
        const max: u8 = if (i == 1) switch (bytes[0]) {
            0xed => 0x9f,
            0xf4 => 0x8f,
            else => 0xbf,
        } else 0xbf;
        if (bytes[i] < min or bytes[i] > max) return .{ .invalid = i };
    }
    return .{ .valid = len };
}

pub fn utf8Lossy(allocator: std.mem.Allocator, bytes: []const u8) ![]u8 {
    if (std.unicode.utf8ValidateSlice(bytes)) return allocator.dupe(u8, bytes);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var i: usize = 0;
    while (i < bytes.len) {
        switch (utf8Chunk(bytes[i..])) {
            .valid => |len| {
                try out.appendSlice(allocator, bytes[i..][0..len]);
                i += len;
            },
            .invalid => |len| {
                try out.appendSlice(allocator, "\u{fffd}");
                i += len;
            },
            .incomplete => {
                try out.appendSlice(allocator, "\u{fffd}");
                break;
            },
        }
    }
    return out.toOwnedSlice(allocator);
}
