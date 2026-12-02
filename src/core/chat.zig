const std = @import("std");
const core = @import("root.zig");
const tokenizer = @import("tokenizer.zig");
const Allocator = std.mem.Allocator;
const Value = std.json.Value;
const end_message = "<|end_message|>";
const end_sampling = "<|content_model_end_sampling|>";
const content_text = "<|content_text|>";
const content_thinking = "<|content_thinking|>";
const content_tool = "<|content_invoke_tool_json|>";

const Role = enum {
    user,
    assistant,
    system,
    tool,

    fn token(self: Role) []const u8 {
        return switch (self) {
            .user => "<|message_user|>",
            .assistant => "<|message_model|>",
            .system => "<|message_system|>",
            .tool => "<|message_tool|>",
        };
    }
};

fn get(v: Value, key: []const u8) ?Value {
    const found = if (v == .object) v.object.get(key) orelse return null else return null;
    return if (found == .null) null else found;
}

fn string(v: ?Value) ?[]const u8 {
    const found = v orelse return null;
    return if (found == .string) found.string else null;
}

fn items(v: ?Value) []const Value {
    const found = v orelse return &.{};
    return if (found == .array) found.array.items else &.{};
}

fn truthy(v: ?Value) ?Value {
    const found = v orelse return null;
    return if (switch (found) {
        .null => false,
        .bool => |b| b,
        .integer => |n| n != 0,
        .float => |n| n != 0,
        .number_string => |n| (std.fmt.parseFloat(f64, n) catch 0) != 0,
        .string => |s| s.len != 0,
        .array => |a| a.items.len != 0,
        .object => |m| m.count() != 0,
    }) found else null;
}

fn trim(text: []const u8) []const u8 {
    var start: ?usize = null;
    var end: usize = 0;
    var it: std.unicode.Utf8Iterator = .{ .bytes = text, .i = 0 };
    while (it.i < text.len) {
        const prev = it.i;
        switch (it.nextCodepoint().?) {
            9...13, 0x20, 0x85, 0xa0, 0x1680, 0x2000...0x200a, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000 => {},
            else => {
                if (start == null) start = prev;
                end = it.i;
            },
        }
    }
    return text[start orelse end .. end];
}

fn effortValue(effort: ?Value) !f64 {
    const value = switch (effort orelse .null) {
        .null => 0.9,
        .string => |s| (std.StaticStringMap(f64).initComptime(.{
            .{ "none", 0.0 }, .{ "minimal", 0.1 }, .{ "low", 0.2 },  .{ "medium", 0.7 },
            .{ "high", 0.9 }, .{ "xhigh", 0.99 },  .{ "max", 0.99 },
        })).get(trim(s)) orelse return error.UnknownReasoningEffort,
        .integer => |n| @as(f64, @floatFromInt(n)),
        .float => |n| n,
        .number_string => |n| std.fmt.parseFloat(f64, n) catch return error.InvalidReasoningEffort,
        else => return error.InvalidReasoningEffort,
    };
    if (!(value >= 0 and value <= 0.99)) return error.InvalidReasoningEffort;
    return value;
}

const Order = enum { recursive, outer, preserve };

fn writeFloat(js: *std.json.Stringify, value: f64) !void {
    if (!std.math.isFinite(value)) return js.write(null);
    var scientific: [std.fmt.float.min_buffer_size]u8 = undefined;
    const formatted = std.fmt.float.render(&scientific, value, .{ .mode = .scientific }) catch unreachable;
    const e = std.mem.findScalar(u8, formatted, 'e').?;
    const exponent = std.fmt.parseInt(i16, formatted[e + 1 ..], 10) catch unreachable;
    if (exponent >= -5 and exponent < 16) {
        var decimal: [std.fmt.float.min_buffer_size]u8 = undefined;
        const rendered = std.fmt.float.render(&decimal, value, .{ .mode = .decimal }) catch unreachable;
        return js.print("{s}{s}", .{ rendered, if (std.mem.findScalar(u8, rendered, '.') == null) ".0" else "" });
    }
    if (exponent >= 0) return js.print("{s}e+{d}", .{ formatted[0..e], exponent });
    return js.print("{s}e{d}", .{ formatted[0..e], exponent });
}

fn writeJson(allocator: Allocator, js: *std.json.Stringify, value: Value, order: Order) anyerror!void {
    switch (value) {
        .object => |obj| {
            try js.beginObject();
            const nested: Order = if (order == .recursive) .recursive else .preserve;
            if (order == .preserve) {
                for (obj.keys(), obj.values()) |key, val| {
                    try js.objectField(key);
                    try writeJson(allocator, js, val, nested);
                }
            } else {
                const keys = try allocator.dupe([]const u8, obj.keys());
                defer allocator.free(keys);
                std.mem.sort([]const u8, keys, {}, struct {
                    fn lessThan(_: void, lhs: []const u8, rhs: []const u8) bool {
                        return std.mem.lessThan(u8, lhs, rhs);
                    }
                }.lessThan);
                for (keys) |key| {
                    try js.objectField(key);
                    try writeJson(allocator, js, obj.get(key).?, nested);
                }
            }
            try js.endObject();
        },
        .array => |arr| {
            try js.beginArray();
            for (arr.items) |val| try writeJson(allocator, js, val, order);
            try js.endArray();
        },
        .float => |v| try writeFloat(js, v),
        else => try js.write(value),
    }
}

pub const Rendered = struct {
    text: []u8,
    user: []tokenizer.Range,

    pub fn deinit(self: *Rendered, allocator: Allocator) void {
        allocator.free(self.text);
        allocator.free(self.user);
        self.* = undefined;
    }
};

const Builder = struct {
    text: std.Io.Writer.Allocating,
    user: std.ArrayList(tokenizer.Range) = .empty,

    fn mark(self: *Builder, start: usize) !void {
        const end = self.text.written().len;
        if (start != end) try self.user.append(self.text.allocator, .{ .start = start, .end = end });
    }

    fn request(self: *Builder, s: []const u8) !void {
        const start = self.text.written().len;
        try self.text.writer.writeAll(s);
        try self.mark(start);
    }

    fn block(self: *Builder, role: Role, name: []const u8, kind: []const u8, body: []const u8) !void {
        try self.text.writer.writeAll(role.token());
        try self.request(name);
        try self.text.writer.writeAll(kind);
        try self.request(body);
        try self.text.writer.writeAll(end_message);
    }

    fn emitEffort(self: *Builder, effort: f64) !void {
        try self.text.writer.writeAll("<|message_system|><|content_text|>Thinking effort level: ");
        if (effort == 0) {
            try self.text.writer.writeByte('0');
        } else {
            try self.text.writer.print("{d}", .{effort});
        }
        try self.text.writer.writeAll(end_message);
    }
};

pub fn render(allocator: Allocator, messages: []const Value, tools: ?[]const Value, reasoning_effort: ?Value) ![]u8 {
    const rendered = try renderPrompt(allocator, messages, tools, reasoning_effort);
    allocator.free(rendered.user);
    return rendered.text;
}

pub fn renderPrompt(allocator: Allocator, messages: []const Value, tools: ?[]const Value, reasoning_effort: ?Value) !Rendered {
    var out: Builder = .{ .text = .init(allocator) };
    defer out.text.deinit();
    defer out.user.deinit(allocator);
    if (tools) |list| if (list.len != 0) {
        try out.text.writer.writeAll("<|message_system|>tool_declare<|content_xml|>");
        const start = out.text.written().len;
        var js: std.json.Stringify = .{ .writer = &out.text.writer };
        try js.beginArray();
        for (list) |tool| {
            const f = get(tool, "function") orelse tool;
            try js.beginObject();
            try js.objectField("description");
            try writeJson(allocator, &js, truthy(get(f, "description")) orelse .{ .string = "" }, .recursive);
            try js.objectField("name");
            try writeJson(allocator, &js, get(f, "name") orelse return error.ToolWithoutName, .recursive);
            try js.objectField("parameters");
            try writeJson(allocator, &js, truthy(get(f, "parameters")) orelse .{ .object = .empty }, .recursive);
            try js.objectField("type");
            try writeJson(allocator, &js, truthy(get(tool, "type")) orelse .{ .string = "function" }, .recursive);
            try js.endObject();
        }
        try js.endArray();
        try out.mark(start);
        try out.text.writer.writeAll(end_message);
    };

    const effort = try effortValue(reasoning_effort);
    var effort_emitted = false;
    for (messages) |msg| {
        const role_str = string(get(msg, "role")) orelse return error.MessageWithoutRole;
        const role = std.meta.stringToEnum(Role, role_str) orelse return error.UnknownMessageRole;
        if (!effort_emitted and role != .system) {
            try out.emitEffort(effort);
            effort_emitted = true;
        }

        const explicit_name = string(get(msg, "name")) orelse "";
        var inferred_name: std.ArrayList(u8) = .empty;
        defer inferred_name.deinit(allocator);
        if (role == .tool and explicit_name.len == 0) {
            if (string(get(msg, "tool_call_id"))) |id| if (id.len != 0) {
                for (messages) |prev| {
                    if (!std.mem.eql(u8, string(get(prev, "role")) orelse "", "assistant")) continue;
                    for (items(get(prev, "tool_calls"))) |call| {
                        const prev_id = string(get(call, "id")) orelse continue;
                        if (!std.mem.eql(u8, id, prev_id)) continue;
                        const f = get(call, "function") orelse continue;
                        if (string(get(f, "name"))) |name| try inferred_name.appendSlice(allocator, name);
                    }
                }
            };
        }
        const name = switch (role) {
            .assistant => explicit_name,
            .tool => if (explicit_name.len != 0) explicit_name else inferred_name.items,
            else => "",
        };
        const calls = items(get(msg, "tool_calls"));
        const reasoning = string(get(msg, "reasoning_content")) orelse "";
        if (role == .assistant and reasoning.len != 0) try out.block(role, name, content_thinking, reasoning);
        switch (get(msg, "content") orelse .null) {
            .string => |s| {
                if (s.len != 0 or role != .assistant or (calls.len == 0 and reasoning.len == 0))
                    try out.block(role, name, content_text, s);
            },
            .array => |parts| for (parts.items) |part| {
                if (part == .string) {
                    try out.block(role, name, content_text, part.string);
                    continue;
                }
                const kind = string(get(part, "type")) orelse "text";
                switch ((std.StaticStringMap(enum { text, image, audio }).initComptime(.{
                    .{ "text", .text },         .{ "input_text", .text },
                    .{ "image", .image },       .{ "input_image", .image },
                    .{ "image_url", .image },   .{ "audio", .audio },
                    .{ "input_audio", .audio }, .{ "audio_url", .audio },
                })).get(kind) orelse return error.UnsupportedContentPart) {
                    .text => try out.block(role, name, content_text, string(get(part, "text")) orelse ""),
                    .image => {
                        if (role != .user and role != .tool) return error.InvalidImageRole;
                        try out.block(role, name, "<|content_image|><|unused_200054|>", "");
                    },
                    .audio => return error.UnsupportedAudio,
                }
            },
            else => {},
        }
        if (role == .assistant) {
            for (calls) |call| {
                const f = get(call, "function") orelse return error.ToolCallWithoutFunction;
                const fn_name = string(get(f, "name")) orelse return error.InvalidToolCallName;
                if (explicit_name.len != 0 and !std.mem.eql(u8, explicit_name, fn_name)) return error.ToolCallNameMismatch;
                var args = get(f, "arguments") orelse Value{ .object = .empty };
                var parsed: ?std.json.Parsed(Value) = null;
                defer if (parsed) |p| p.deinit();
                if (args == .string) {
                    if (trim(args.string).len == 0) {
                        args = .{ .object = .empty };
                    } else {
                        parsed = try std.json.parseFromSlice(Value, allocator, args.string, .{ .duplicate_field_behavior = .use_last });
                        args = parsed.?.value;
                    }
                }
                if (args != .object) return error.InvalidToolCallArguments;
                try out.text.writer.writeAll(role.token());
                try out.request(fn_name);
                try out.text.writer.writeAll(content_tool);
                const start = out.text.written().len;
                var js: std.json.Stringify = .{ .writer = &out.text.writer };
                try js.beginObject();
                try js.objectField("name");
                try js.write(fn_name);
                try js.objectField("args");
                try writeJson(allocator, &js, args, .outer);
                try js.endObject();
                try out.mark(start);
                try out.text.writer.writeAll(end_message);
            }
            try out.text.writer.writeAll(end_sampling);
        }
    }
    if (!effort_emitted) try out.emitEffort(effort);
    const text = try out.text.toOwnedSlice();
    errdefer allocator.free(text);
    return .{ .text = text, .user = try out.user.toOwnedSlice(allocator) };
}

pub const Event = union(enum) {
    reasoning: []u8,
    content: []u8,
    tool_call: struct { name: []u8, arguments: []u8 },
    end,
};

pub const Events = struct {
    events: [2]Event = undefined,
    len: usize = 0,

    pub fn slice(self: *const Events) []const Event {
        return self.events[0..self.len];
    }

    pub fn deinit(self: *Events, allocator: Allocator) void {
        for (self.slice()) |event| switch (event) {
            .reasoning, .content => |text| allocator.free(text),
            .tool_call => |call| {
                allocator.free(call.name);
                allocator.free(call.arguments);
            },
            .end => {},
        };
        self.len = 0;
    }

    fn append(self: *Events, event: Event) void {
        self.events[self.len] = event;
        self.len += 1;
    }
};

const Segment = enum { idle, header, thinking, text, tool };

pub const Parser = struct {
    allocator: Allocator,
    ids: struct { model: u32, thinking: u32, text: u32, tool: u32, end: u32, stop: u32 },
    segment: Segment = .idle,
    name: std.ArrayList(u8) = .empty,
    tool: std.ArrayList(u8) = .empty,
    pending: std.ArrayList(u8) = .empty,

    pub fn init(allocator: Allocator, tok: *const tokenizer.Tokenizer) !Parser {
        return .{ .allocator = allocator, .ids = .{
            .model = tok.tokenId(Role.assistant.token()) orelse return error.MissingSpecialToken,
            .thinking = tok.tokenId(content_thinking) orelse return error.MissingSpecialToken,
            .text = tok.tokenId(content_text) orelse return error.MissingSpecialToken,
            .tool = tok.tokenId(content_tool) orelse return error.MissingSpecialToken,
            .end = tok.tokenId(end_message) orelse return error.MissingSpecialToken,
            .stop = tok.tokenId(end_sampling) orelse return error.MissingSpecialToken,
        } };
    }

    pub fn deinit(self: *Parser) void {
        self.name.deinit(self.allocator);
        self.tool.deinit(self.allocator);
        self.pending.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn inThinking(self: *const Parser) bool {
        return self.segment == .thinking;
    }

    pub fn push(self: *Parser, tok: *const tokenizer.Tokenizer, id: u32) !Events {
        var out: Events = .{};
        errdefer out.deinit(self.allocator);
        const ids = self.ids;
        if (id == ids.stop or id == ids.model or id == ids.end) {
            try self.finishSegment(&out);
            if (id == ids.stop) out.append(.end);
            if (id == ids.model) {
                self.segment = .header;
                self.name.clearRetainingCapacity();
            }
        } else if (id == ids.thinking or id == ids.text or id == ids.tool) {
            switch (self.segment) {
                .text, .thinking, .tool => try self.finishSegment(&out),
                else => {},
            }
            self.segment = if (id == ids.thinking) .thinking else if (id == ids.text) .text else .tool;
            self.tool.clearRetainingCapacity();
        } else {
            const bytes = tok.tokenBytes(id, false);
            switch (self.segment) {
                .header => try self.name.appendSlice(self.allocator, bytes),
                .tool => try self.tool.appendSlice(self.allocator, bytes),
                .text, .thinking, .idle => {
                    if (self.segment == .idle) self.segment = .text;
                    try self.pending.appendSlice(self.allocator, bytes);
                    var end: usize = 0;
                    while (end < self.pending.items.len) {
                        switch (core.utf8Chunk(self.pending.items[end..])) {
                            .valid => |n| end += n,
                            .invalid => |n| {
                                end += n;
                                break;
                            },
                            .incomplete => break,
                        }
                    }
                    try self.flushText(end, &out);
                },
            }
        }
        return out;
    }

    fn flushText(self: *Parser, len: usize, out: *Events) !void {
        if (len == 0) return;
        const text = try core.utf8Lossy(self.allocator, self.pending.items[0..len]);
        out.append(if (self.segment == .thinking) .{ .reasoning = text } else .{ .content = text });
        const tail = self.pending.items[len..];
        std.mem.copyForwards(u8, self.pending.items[0..tail.len], tail);
        self.pending.shrinkRetainingCapacity(tail.len);
    }

    fn finishSegment(self: *Parser, out: *Events) !void {
        switch (self.segment) {
            .thinking, .text => try self.flushText(self.pending.items.len, out),
            .tool => {
                const a = self.allocator;
                const raw = try core.utf8Lossy(a, self.tool.items);
                var owns_raw = true;
                defer if (owns_raw) a.free(raw);
                const header = try core.utf8Lossy(a, self.name.items);
                defer a.free(header);
                const name = trim(header);
                if (std.json.parseFromSlice(Value, a, raw, .{ .duplicate_field_behavior = .use_last })) |parsed| {
                    defer parsed.deinit();
                    const owned_name = try a.dupe(u8, string(get(parsed.value, "name")) orelse name);
                    errdefer a.free(owned_name);
                    const args = get(parsed.value, "args") orelse get(parsed.value, "arguments") orelse Value{ .object = .empty };
                    var buf: std.Io.Writer.Allocating = .init(a);
                    defer buf.deinit();
                    var js: std.json.Stringify = .{ .writer = &buf.writer };
                    try writeJson(a, &js, args, .preserve);
                    const owned_args = try buf.toOwnedSlice();
                    out.append(.{ .tool_call = .{ .name = owned_name, .arguments = owned_args } });
                } else |err| {
                    if (err == error.OutOfMemory) return err;
                    out.append(.{ .tool_call = .{ .name = try a.dupe(u8, name), .arguments = raw } });
                    owns_raw = false;
                }
                self.tool.clearRetainingCapacity();
            },
            else => {},
        }
        self.segment = .idle;
    }
};
