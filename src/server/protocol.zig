const std = @import("std");
const Allocator = std.mem.Allocator;
const Value = std.json.Value;
const Writer = std.Io.Writer;
const json = std.json.Stringify;
const eql = std.mem.eql;
const structured = @import("structured.zig");

pub const Status = enum(u16) {
    ok = 200,
    bad_request = 400,
    unauthorized = 401,
    forbidden = 403,
    not_found = 404,
    method_not_allowed = 405,
    request_timeout = 408,
    payload_too_large = 413,
    unsupported_media_type = 415,
    too_many_requests = 429,
    internal_server_error = 500,
    service_unavailable = 503,
};

pub const Endpoint = enum { chat, completion };

pub const RequestOptions = struct {
    vocab_size: usize,
    image_pad: ?u32 = null,
    has_vision: bool = false,
    reasoning_budget: ?usize = null,
};

pub const Prompt = union(enum) { text: []const u8, tokens: []const u32 };

pub const Chat = struct {
    messages: []const Value,
    tools: ?[]const Value,
    reasoning_effort: f64,
    images: []const []const u8,
    response_format: structured.ResponseFormat,
    reasoning_budget: ?usize,
};

pub const SamplingOverrides = struct {
    temperature: ?f32 = null,
    top_p: ?f32 = null,
    min_p: ?f32 = null,
    top_k: ?i32 = null,
    seed: ?u64 = null,
    repeat_penalty: ?f32 = null,
    presence_penalty: ?f32 = null,
    frequency_penalty: ?f32 = null,
    last_n: ?i32 = null,

    pub fn apply(self: SamplingOverrides, defaults: anytype, fallback_seed: u64) @TypeOf(defaults) {
        var sampling = defaults;
        inline for (@typeInfo(SamplingOverrides).@"struct".field_names) |name| {
            if (@field(self, name)) |value| @field(sampling, name) = value;
        }
        sampling.seed = self.seed orelse fallback_seed;
        return sampling;
    }
};

pub const Request = struct {
    arena: std.heap.ArenaAllocator,
    input: union(Endpoint) { chat: Chat, completion: Prompt },
    max_tokens: ?usize,
    stop: []const []const u8,
    sampling: SamplingOverrides,
    stream: bool,
    include_usage: bool,

    pub fn deinit(self: *Request) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn maxNewTokens(self: *const Request, prompt_tokens: usize, context_length: usize) error{ EmptyPrompt, ContextExceeded }!usize {
        if (prompt_tokens == 0) return error.EmptyPrompt;
        if (prompt_tokens >= context_length) return error.ContextExceeded;
        const room = context_length - prompt_tokens;
        return @min(room, self.max_tokens orelse if (self.input == .completion) 16 else room);
    }
};

fn member(value: Value, key: []const u8) ?Value {
    return if (value == .object) value.object.get(key) else null;
}

fn get(value: Value, key: []const u8) ?Value {
    const found = member(value, key) orelse return null;
    return if (found == .null) null else found;
}

fn string(value: ?Value) ?[]const u8 {
    const found = value orelse return null;
    return if (found == .string) found.string else null;
}

fn int(comptime T: type, value: Value) ?T {
    if (value != .number_string or std.mem.findAny(u8, value.number_string, ".eE") != null) return null;
    if (@typeInfo(T).int.signedness == .unsigned and value.number_string[0] == '-') return null;
    return std.fmt.parseInt(T, value.number_string, 10) catch null;
}

fn number(comptime T: type, value: Value) ?T {
    if (value != .number_string) return null;
    const n = std.fmt.parseFloat(T, value.number_string) catch return null;
    return if (std.math.isFinite(n)) n else null;
}

fn parseSampling(body: Value) !SamplingOverrides {
    var out: SamplingOverrides = .{};
    inline for (.{ "temperature", "top_p", "min_p", "presence_penalty", "frequency_penalty" }) |key| {
        if (get(body, key)) |v| @field(out, key) = number(f32, v) orelse return error.InvalidSamplingParameter;
    }
    if (get(body, "top_k")) |v| out.top_k = int(i32, v) orelse return error.InvalidSamplingParameter;
    if (get(body, "seed")) |v| out.seed = int(u64, v) orelse return error.InvalidSeed;
    if (get(body, "repeat_last_n")) |v| out.last_n = @intCast(std.math.clamp(int(i64, v) orelse return error.InvalidSamplingParameter, 0, 1024));
    if (member(body, "repeat_penalty") orelse member(body, "repetition_penalty")) |v| {
        if (v != .null) {
            const penalty = number(f32, v) orelse return error.InvalidRepeatPenalty;
            if (penalty <= 0) return error.InvalidRepeatPenalty;
            out.repeat_penalty = penalty;
        }
    }
    return out;
}

fn parseStop(allocator: Allocator, value: ?Value) ![]const []const u8 {
    const stop = value orelse return &.{};
    const values = switch (stop) {
        .string => &[_]Value{stop},
        .array => |list| list.items,
        else => return error.InvalidStop,
    };
    if (values.len > 16) return error.TooManyStopStrings;
    var result: std.ArrayList([]const u8) = .empty;
    for (values) |v| {
        if (v != .string) return error.InvalidStop;
        if (v.string.len > 256) return error.StopStringTooLong;
        if (v.string.len != 0) try result.append(allocator, v.string);
    }
    return result.items;
}

fn parseMaxTokens(body: Value) !?usize {
    var selected: ?usize = null;
    for ([_][]const u8{ "max_completion_tokens", "max_tokens" }) |key| {
        const value = get(body, key) orelse continue;
        const n = int(usize, value) orelse return error.InvalidMaxTokens;
        if (n == 0) return error.InvalidMaxTokens;
        if (selected == null) selected = n;
    }
    return selected;
}

fn parsePrompt(allocator: Allocator, body: Value, options: RequestOptions) !Prompt {
    var prompt = get(body, "prompt") orelse return error.MissingPrompt;
    if (prompt == .array and prompt.array.items.len == 1 and prompt.array.items[0] != .number_string) {
        prompt = prompt.array.items[0];
    }
    return switch (prompt) {
        .string => |s| if (s.len == 0) error.EmptyPrompt else .{ .text = s },
        .array => |array| result: {
            if (array.items.len == 0) return error.EmptyPrompt;
            const ids = try allocator.alloc(u32, array.items.len);
            for (array.items, ids) |value, *id| {
                id.* = int(u32, value) orelse return error.InvalidPromptToken;
                if (id.* >= options.vocab_size) return error.InvalidPromptToken;
                if (options.image_pad == id.*) return error.RawPromptImage;
            }
            break :result .{ .tokens = ids };
        },
        else => error.InvalidPrompt,
    };
}

const effort_names = std.StaticStringMap(f64).initComptime(.{
    .{ "none", 0 },   .{ "minimal", 0.1 }, .{ "low", 0.2 },  .{ "medium", 0.7 },
    .{ "high", 0.9 }, .{ "xhigh", 0.99 },  .{ "max", 0.99 },
});

fn space(cp: u21) bool {
    return switch (cp) {
        9...13, 0x20, 0x85, 0xa0, 0x1680, 0x2000...0x200a, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000 => true,
        else => false,
    };
}

fn trim(text: []const u8) []const u8 {
    var start: ?usize = null;
    var end: usize = 0;
    var it: std.unicode.Utf8Iterator = .{ .bytes = text, .i = 0 };
    while (it.i < text.len) {
        const previous = it.i;
        if (!space(it.nextCodepoint().?)) {
            if (start == null) start = previous;
            end = it.i;
        }
    }
    return text[start orelse end .. end];
}

fn parseEffort(value: ?Value) !f64 {
    const found = value orelse return 0.9;
    const effort = (if (found == .string) effort_names.get(trim(found.string)) else number(f64, found)) orelse
        return error.InvalidReasoningEffort;
    if (effort < 0 or effort > 0.99) return error.InvalidReasoningEffort;
    return effort;
}

fn imageReference(part: Value) ?[]const u8 {
    for ([_][]const u8{ "image_url", "image" }) |key| {
        const value = get(part, key) orelse continue;
        if (string(value) orelse string(get(value, "url"))) |url| return url;
    }
    const source = get(part, "source") orelse return null;
    if (eql(u8, string(get(source, "type")) orelse "", "base64")) return string(get(source, "data"));
    return null;
}

fn imageBytes(allocator: Allocator, reference: []const u8) ![]const u8 {
    const raw = trim(reference);
    const base64 = if (std.mem.startsWith(u8, raw, "data:")) data: {
        const comma = std.mem.findScalar(u8, raw, ',') orelse return error.InvalidImageDataUri;
        if (!std.mem.endsWith(u8, raw[5..comma], ";base64")) return error.InvalidImageDataUri;
        break :data raw[comma + 1 ..];
    } else if (std.mem.startsWith(u8, raw, "http://") or std.mem.startsWith(u8, raw, "https://") or
        std.mem.startsWith(u8, raw, "file:")) return error.RemoteImageNotAllowed else raw;
    const clean = try allocator.alloc(u8, base64.len);
    var used: usize = 0;
    var it: std.unicode.Utf8Iterator = .{ .bytes = base64, .i = 0 };
    while (it.i < base64.len) {
        const cp = it.nextCodepoint().?;
        if (space(cp)) continue;
        if (cp >= 128) return error.InvalidImageBase64;
        clean[used] = @intCast(cp);
        used += 1;
    }
    const data = std.mem.trimEnd(u8, clean[0..used], "=");
    if (data.len == 0) return error.InvalidImageBase64;
    const decoder = std.base64.standard_no_pad.Decoder;
    const bytes = try allocator.alloc(u8, decoder.calcSizeForSlice(data) catch return error.InvalidImageBase64);
    decoder.decode(bytes, data) catch return error.InvalidImageBase64;
    return bytes;
}

fn parseChat(allocator: Allocator, body: Value, options: RequestOptions) !Chat {
    const messages = get(body, "messages") orelse return error.MissingMessages;
    if (messages != .array) return error.InvalidMessages;
    const Choice = enum { auto, none };
    const choice: Choice = if (get(body, "tool_choice")) |value|
        std.meta.stringToEnum(Choice, string(value) orelse return error.InvalidToolChoice) orelse return error.InvalidToolChoice
    else
        .auto;
    const tools = if (choice == .none) null else if (get(body, "tools")) |value| list: {
        if (value != .array) return error.InvalidTools;
        for (value.array.items) |tool| {
            const function = get(tool, "function") orelse tool;
            if ((string(get(function, "name")) orelse return error.InvalidToolName).len == 0) return error.InvalidToolName;
        }
        break :list value.array.items;
    } else null;

    const Part = enum { text, input_text, image, image_url, input_image, audio, input_audio, audio_url };
    const Role = enum { user, assistant, system, tool };
    var image_parts: [8]Value = undefined;
    var image_count: usize = 0;
    for (messages.array.items) |message| {
        const role = std.meta.stringToEnum(Role, string(get(message, "role")) orelse return error.InvalidMessageRole) orelse
            return error.InvalidMessageRole;
        switch (get(message, "content") orelse .null) {
            .string, .null => {},
            .array => |parts| for (parts.items) |part| {
                if (part == .string) continue;
                if (part != .object) return error.InvalidContentPart;
                const name = string(get(part, "type")) orelse "text";
                switch (std.meta.stringToEnum(Part, name) orelse return error.InvalidContentPart) {
                    .text, .input_text => if (get(part, "text")) |value| {
                        if (value != .string) return error.InvalidContentPart;
                    },
                    .image, .image_url, .input_image => {
                        if (role != .user and role != .tool) return error.InvalidImageRole;
                        if (image_count == image_parts.len) return error.TooManyImages;
                        image_parts[image_count] = part;
                        image_count += 1;
                    },
                    .audio, .input_audio, .audio_url => return error.UnsupportedAudio,
                }
            },
            else => return error.InvalidMessageContent,
        }
    }
    if (image_count != 0 and !options.has_vision) return error.VisionUnavailable;
    const images = try allocator.alloc([]const u8, image_count);
    for (images, image_parts[0..image_count]) |*item, part| {
        item.* = try imageBytes(allocator, imageReference(part) orelse return error.MissingImageData);
    }
    return .{
        .messages = messages.array.items,
        .tools = tools,
        .reasoning_effort = try parseEffort(get(body, "reasoning_effort")),
        .images = images,
        .response_format = try structured.requestedSchema(body),
        .reasoning_budget = if (get(body, "thinking_token_budget")) |value|
            int(usize, value) orelse return error.InvalidReasoningBudget
        else
            options.reasoning_budget,
    };
}

pub fn bodyLimit(context_length: usize) usize {
    return @max(context_length *| 16, 64 << 20);
}

pub fn isJsonContentType(headers: []const []const u8) bool {
    if (headers.len != 1) return false;
    var fields = std.mem.splitScalar(u8, headers[0], ';');
    const media_type = std.mem.trim(u8, fields.first(), " \t\r\n");
    const slash = std.mem.findScalar(u8, media_type, '/') orelse return false;
    if (!std.ascii.eqlIgnoreCase(media_type[0..slash], "application")) return false;
    const subtype = media_type[slash + 1 ..];
    for (subtype) |c| if (!std.ascii.isAlphanumeric(c) and std.mem.findScalar(u8, "!#$%&'*+-.^_`|~", c) == null) return false;
    if (std.ascii.eqlIgnoreCase(subtype, "json")) return true;
    const plus = std.mem.findScalarLast(u8, subtype, '+') orelse return false;
    return plus != 0 and std.ascii.eqlIgnoreCase(subtype[plus + 1 ..], "json");
}

pub fn parseRequest(allocator: Allocator, bytes: []const u8, endpoint: Endpoint, options: RequestOptions) !Request {
    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const a = arena.allocator();
    const body = std.json.parseFromSliceLeaky(Value, a, bytes, .{
        .allocate = .alloc_always,
        .parse_numbers = false,
        .duplicate_field_behavior = .use_last,
    }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidJson,
    };
    if (body != .object) return error.InvalidRequest;
    if (get(body, "n")) |v| if (int(u64, v) != 1) return error.UnsupportedCount;
    const max_tokens = try parseMaxTokens(body);
    const stop = try parseStop(a, get(body, "stop"));
    const sampling = try parseSampling(body);
    const stream = get(body, "stream") orelse Value{ .bool = false };
    if (stream != .bool) return error.InvalidStream;
    const stream_options = get(body, "stream_options") orelse Value{ .object = .empty };
    if (stream_options != .object) return error.InvalidStreamOptions;
    const include_usage = get(stream_options, "include_usage") orelse Value{ .bool = false };
    if (include_usage != .bool) return error.InvalidStreamOptions;
    const input: @FieldType(Request, "input") = switch (endpoint) {
        .chat => .{ .chat = try parseChat(a, body, options) },
        .completion => .{ .completion = try parsePrompt(a, body, options) },
    };
    return .{
        .arena = arena,
        .input = input,
        .max_tokens = max_tokens,
        .stop = stop,
        .sampling = sampling,
        .stream = stream.bool,
        .include_usage = include_usage.bool,
    };
}

pub fn isLoopbackHost(host: []const u8) bool {
    const h = std.mem.trimEnd(u8, std.mem.trimStart(u8, host, "["), "]");
    if (std.ascii.eqlIgnoreCase(h, "localhost")) return true;
    if (std.mem.findScalar(u8, h, '%') != null) return false;
    return switch (std.Io.net.IpAddress.parse(h, 0) catch return false) {
        .ip4 => |addr| addr.bytes[0] == 127,
        .ip6 => |addr| eql(u8, &addr.bytes, &std.Io.net.Ip6Address.loopback(0).bytes),
    };
}

pub fn hostHeaderIsLocal(host: []const u8) bool {
    const split = if (std.mem.startsWith(u8, host, "[")) split: {
        const end = std.mem.findScalar(u8, host, ']') orelse return false;
        break :split end + 1;
    } else std.mem.findScalar(u8, host, ':') orelse host.len;
    if (split != host.len) {
        if (host[split] != ':' or split + 1 == host.len) return false;
        for (host[split + 1 ..]) |c| if (!std.ascii.isDigit(c)) return false;
    }
    return isLoopbackHost(host[0..split]);
}

pub fn keysEqual(expected: []const u8, supplied: []const u8) bool {
    var diff = expected.len ^ supplied.len;
    for (expected, 0..) |byte, i| diff |= byte ^ if (i < supplied.len) supplied[i] else 0;
    std.mem.doNotOptimizeAway(diff);
    return diff == 0;
}

pub const Auth = struct {
    api_key: ?[]const u8,
    local_only: bool,

    pub fn init(host: []const u8, api_key: ?[]const u8, insecure_no_auth: bool) error{ApiKeyRequired}!Auth {
        if (api_key) |key| if (key.len != 0) return .{ .api_key = key, .local_only = false };
        if (insecure_no_auth) return .{ .api_key = null, .local_only = false };
        if (!isLoopbackHost(host)) return error.ApiKeyRequired;
        return .{ .api_key = null, .local_only = true };
    }

    pub fn authorize(self: Auth, path: []const u8, hosts: []const []const u8, authorization: []const []const u8) Status {
        if (eql(u8, path, "/health")) return .ok;
        if (self.local_only) return if (hosts.len == 1 and hostHeaderIsLocal(hosts[0])) .ok else .forbidden;
        const expected = self.api_key orelse return .ok;
        if (authorization.len != 1) return .unauthorized;
        const header = std.mem.trim(u8, authorization[0], " \t\r\n");
        const prefix = "Bearer ";
        if (!std.mem.startsWith(u8, header, prefix)) return .unauthorized;
        for (header) |byte| if (byte < 0x20 or byte >= 0x7f) return .unauthorized;
        return if (keysEqual(expected, header[prefix.len..])) .ok else .unauthorized;
    }
};

pub fn writeError(writer: *Writer, message: []const u8) Writer.Error!void {
    try json.value(.{ .@"error" = .{ .message = message, .type = "invalid_request_error" } }, .{}, writer);
}

pub fn writeHealth(writer: *Writer, worker_running: bool) Writer.Error!Status {
    if (!worker_running) {
        try writeError(writer, "GPU worker is not running");
        return .service_unavailable;
    }
    try json.value(.{ .status = "ok" }, .{}, writer);
    return .ok;
}

pub fn writeModels(writer: *Writer, model: []const u8, created: u64, context_length: usize) Writer.Error!void {
    try json.value(.{ .object = "list", .data = .{.{
        .id = model,
        .object = "model",
        .created = created,
        .owned_by = "inklingengine",
        .context_length = context_length,
    }} }, .{}, writer);
}

pub const Usage = struct {
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_tokens: usize = 0,

    pub fn jsonStringify(self: Usage, out: *json) Writer.Error!void {
        try out.write(.{
            .prompt_tokens = self.prompt_tokens,
            .completion_tokens = self.completion_tokens,
            .total_tokens = self.prompt_tokens + self.completion_tokens,
            .prompt_tokens_details = .{ .cached_tokens = self.cached_tokens },
        });
    }
};

pub const Meta = struct {
    id: []const u8,
    model: []const u8,
    created: u64,

    fn envelope(self: Meta, object: []const u8, choices: anytype, usage: anytype) Envelope(@TypeOf(choices), @TypeOf(usage)) {
        return .{ .id = self.id, .object = object, .created = self.created, .model = self.model, .choices = choices, .usage = usage };
    }

    fn Envelope(comptime Choices: type, comptime UsageField: type) type {
        return struct {
            id: []const u8,
            object: []const u8,
            created: u64,
            model: []const u8,
            choices: Choices,
            usage: UsageField,
        };
    }
};

pub const Finish = enum { stop, length, tool_calls };

pub const ToolCall = struct {
    id: []const u8,
    type: enum { function } = .function,
    function: struct { name: []const u8, arguments: []const u8 },
};

pub const AssistantMessage = struct {
    content: []const u8,
    reasoning_content: []const u8 = "",
    tool_calls: []const ToolCall = &.{},

    pub fn jsonStringify(self: AssistantMessage, out: *json) Writer.Error!void {
        try out.beginObject();
        try out.objectField("role");
        try out.write("assistant");
        try out.objectField("content");
        try out.write(@as(?[]const u8, if (self.content.len == 0 and self.tool_calls.len != 0) null else self.content));
        if (self.reasoning_content.len != 0) {
            try out.objectField("reasoning_content");
            try out.write(self.reasoning_content);
        }
        if (self.tool_calls.len != 0) {
            try out.objectField("tool_calls");
            try out.write(self.tool_calls);
        }
        try out.endObject();
    }
};

pub fn writeChatCompletion(writer: *Writer, meta: Meta, message: AssistantMessage, finish: Finish, usage: Usage) Writer.Error!void {
    try json.value(meta.envelope("chat.completion", .{.{ .index = 0, .message = message, .finish_reason = finish }}, usage), .{}, writer);
}

fn textChoice(text: []const u8, finish: ?Finish) struct { index: u8 = 0, text: []const u8, logprobs: ?u8 = null, finish_reason: ?Finish } {
    return .{ .text = text, .finish_reason = finish };
}

pub fn writeTextCompletion(writer: *Writer, meta: Meta, text: []const u8, finish: Finish, usage: Usage) Writer.Error!void {
    try json.value(meta.envelope("text_completion", .{textChoice(text, finish)}, usage), .{}, writer);
}

pub const Sse = struct {
    meta: Meta,
    endpoint: Endpoint,
    include_usage: bool,
    tool_count: usize = 0,

    fn event(writer: *Writer, payload: anytype) Writer.Error!void {
        try writer.writeAll("data: ");
        try json.value(payload, .{}, writer);
        try writer.writeAll("\n\n");
    }

    fn object(self: Sse) []const u8 {
        return switch (self.endpoint) {
            .chat => "chat.completion.chunk",
            .completion => "text_completion",
        };
    }

    fn chat(self: Sse, writer: *Writer, delta: anytype, finish_reason: ?Finish) Writer.Error!void {
        try event(writer, self.meta.envelope(self.object(), .{.{ .index = 0, .delta = delta, .finish_reason = finish_reason }}, {}));
    }

    fn text(self: Sse, writer: *Writer, value: []const u8, finish_reason: ?Finish) Writer.Error!void {
        try event(writer, self.meta.envelope(self.object(), .{textChoice(value, finish_reason)}, {}));
    }

    pub fn start(self: Sse, writer: *Writer) Writer.Error!void {
        if (self.endpoint == .chat) try self.chat(writer, .{ .role = "assistant", .content = "" }, null);
    }

    pub fn content(self: Sse, writer: *Writer, value: []const u8) Writer.Error!void {
        switch (self.endpoint) {
            .chat => try self.chat(writer, .{ .content = value }, null),
            .completion => try self.text(writer, value, null),
        }
    }

    pub fn reasoning(self: Sse, writer: *Writer, value: []const u8) Writer.Error!void {
        switch (self.endpoint) {
            .chat => try self.chat(writer, .{ .reasoning_content = value }, null),
            .completion => try self.text(writer, value, null),
        }
    }

    pub fn toolCall(self: *Sse, writer: *Writer, tool: ToolCall) Writer.Error!void {
        if (self.endpoint == .completion) return;
        try self.chat(writer, .{ .tool_calls = .{.{
            .index = self.tool_count,
            .id = tool.id,
            .type = tool.type,
            .function = tool.function,
        }} }, null);
        self.tool_count += 1;
    }

    pub fn finish(self: Sse, writer: *Writer, reason: Finish, usage: Usage) Writer.Error!void {
        switch (self.endpoint) {
            .chat => try self.chat(writer, struct {}{}, reason),
            .completion => try self.text(writer, "", reason),
        }
        if (self.include_usage) try event(writer, .{ .object = self.object(), .choices = [0]Value{}, .usage = usage });
        try writer.writeAll("data: [DONE]\n\n");
    }

    pub fn failure(writer: *Writer, message: []const u8) Writer.Error!void {
        try event(writer, .{ .@"error" = .{ .message = message } });
    }
};

pub const LoopGuard = struct {
    allocator: Allocator,
    ids: std.ArrayList(u32) = .empty,
    lengths: std.ArrayList(usize) = .empty,
    seen: std.AutoHashMapUnmanaged(u64, u8) = .empty,
    given: []const u32 = &.{},
    given_text: ?[]const u8 = null,

    pub fn init(allocator: Allocator, tokenizer: anytype, prompt: []const u32) !LoopGuard {
        var roles: std.ArrayList(u32) = .empty;
        defer roles.deinit(allocator);
        for ([_][]const u8{ "<|message_user|>", "<|message_system|>", "<|message_tool|>" }) |name| {
            if (tokenizer.tokenId(name)) |id| try roles.append(allocator, id);
        }
        return .{
            .allocator = allocator,
            .given = try givenIds(allocator, prompt, tokenizer.nVocab(), tokenizer.tokenId("<|message_model|>"), roles.items),
        };
    }

    pub fn deinit(self: *LoopGuard) void {
        self.ids.deinit(self.allocator);
        self.lengths.deinit(self.allocator);
        self.seen.deinit(self.allocator);
        self.allocator.free(self.given);
        if (self.given_text) |text| self.allocator.free(text);
        self.* = undefined;
    }

    pub fn push(self: *LoopGuard, tokenizer: anytype, id: u32) !bool {
        const start = try self.repeat(id, tokenizer.tokenBytes(id, false).len) orelse return false;
        if (self.given_text == null) self.given_text = try tokenizer.decode(self.allocator, self.given, false);
        const passage = try tokenizer.decode(self.allocator, self.ids.items[start..], false);
        defer self.allocator.free(passage);
        return std.mem.find(u8, self.given_text.?, passage) == null;
    }

    fn givenIds(allocator: Allocator, prompt: []const u32, vocab_size: usize, model: ?u32, roles: []const u32) ![]u32 {
        var result: std.ArrayList(u32) = .empty;
        defer result.deinit(allocator);
        var by_model = false;
        for (prompt) |id| {
            if (id == model) {
                by_model = true;
            } else if (std.mem.findScalar(u32, roles, id) != null) {
                by_model = false;
            }
            if (!by_model and id < vocab_size) try result.append(allocator, id);
        }
        return result.toOwnedSlice(allocator);
    }

    fn repeat(self: *LoopGuard, id: u32, bytes: usize) !?usize {
        try self.ids.ensureUnusedCapacity(self.allocator, 1);
        try self.lengths.ensureUnusedCapacity(self.allocator, 1);
        self.ids.appendAssumeCapacity(id);
        self.lengths.appendAssumeCapacity(bytes);
        var i = self.ids.items.len;
        var covered: usize = 0;
        while (i != 0 and covered < 200) {
            i -= 1;
            covered +|= self.lengths.items[i];
        }
        if (covered < 200) return null;
        var hash: u64 = 0xcbf2_9ce4_8422_2325;
        for (self.ids.items[i..]) |t| hash = (hash ^ t) *% 0x100_0000_01b3;
        const entry = try self.seen.getOrPut(self.allocator, hash);
        if (!entry.found_existing) entry.value_ptr.* = 0;
        entry.value_ptr.* +|= 1;
        return if (entry.value_ptr.* >= 3) i else null;
    }
};

pub const ReasoningBudget = struct {
    pub const Action = enum { continue_generation, force_close, length };

    limit: ?usize = null,
    count: usize = 0,
    in_thinking: bool = false,
    forced_once: bool = false,
    looped: bool = false,

    pub fn validateForceIds(limit: ?usize, force_ids: ?[3]u32) error{MissingReasoningControlTokens}!void {
        if (limit != null and force_ids == null) return error.MissingReasoningControlTokens;
    }

    pub fn observe(self: *ReasoningBudget, in_thinking: bool, looped: bool) Action {
        if (self.in_thinking and in_thinking) {
            self.count +|= 1;
            self.looped = self.looped or looped;
        }
        self.in_thinking = in_thinking;
        if (!in_thinking) return .continue_generation;
        if (self.forced_once) return .length;
        if (self.looped or (self.limit != null and self.count >= self.limit.?)) return .force_close;
        return .continue_generation;
    }

    pub fn needsExactStep(self: ReasoningBudget) bool {
        return !self.forced_once and self.in_thinking and self.limit != null and self.count +| 3 >= self.limit.?;
    }

    pub fn forceClose(self: *ReasoningBudget, ids: *const [3]u32, prompt_len: usize, context_length: usize, max_new: usize, generated: usize) []const u32 {
        self.forced_once = true;
        self.in_thinking = false;
        return ids[0..@min(ids.len, context_length -| prompt_len, max_new -| generated)];
    }
};

test "chat parses tools, multimodal data, response format, limits and sampling" {
    const allocator = std.testing.allocator;
    var request = try parseRequest(allocator,
        \\{"model":"ignored","n":1,"messages":[{"role":"user","content":[{"type":"text","text":"hello"},
        \\{"type":"image_url","image_url":{"url":"data:image/png;base64,AAEC\nAw=="}},
        \\{"type":"input_image","source":{"type":"base64","data":"BAU"}}]}],
        \\"tools":[{"type":"function","function":{"name":"test"}}],"tool_choice":"auto","reasoning_effort":" medium ",
        \\"thinking_token_budget":0,"response_format":{"type":"json_object"},"max_tokens":8,"max_completion_tokens":10,
        \\"stop":["","done"],"seed":18446744073709551615,"stream":true,"stream_options":{"include_usage":true},
        \\"temperature":0.1,"top_p":0.9,"top_k":4,"min_p":0.05,"repetition_penalty":1.2,"presence_penalty":-0.2,
        \\"frequency_penalty":0.3,"repeat_last_n":2048}
    , .chat, .{ .vocab_size = 100, .has_vision = true, .reasoning_budget = 8 });
    defer request.deinit();
    const chat = request.input.chat;
    try std.testing.expectEqual(@as(usize, 1), chat.messages.len);
    try std.testing.expectEqual(@as(usize, 1), chat.tools.?.len);
    try std.testing.expectEqual(0.7, chat.reasoning_effort);
    try std.testing.expectEqual(@as(?usize, 0), chat.reasoning_budget);
    try std.testing.expectEqual(structured.ResponseFormat.json_object, chat.response_format);
    try std.testing.expectEqualSlices(u8, &.{ 0, 1, 2, 3 }, chat.images[0]);
    try std.testing.expectEqualSlices(u8, &.{ 4, 5 }, chat.images[1]);
    try std.testing.expectEqual(@as(usize, 1), request.stop.len);
    try std.testing.expectEqualStrings("done", request.stop[0]);
    try std.testing.expectEqual(@as(?usize, 10), request.max_tokens);
    try std.testing.expectEqual(@as(usize, 6), try request.maxNewTokens(94, 100));
    try std.testing.expect(request.stream and request.include_usage);
    const sampling = request.sampling.apply(struct {
        temperature: f32 = 0,
        top_p: f32 = 1,
        top_k: i32 = 0,
        min_p: f32 = 0,
        repeat_penalty: f32 = 1,
        presence_penalty: f32 = 0,
        frequency_penalty: f32 = 0,
        seed: u64 = 0,
        last_n: i32 = 64,
    }{}, 42);
    try std.testing.expectEqual(std.math.maxInt(u64), sampling.seed);
    try std.testing.expectEqual(@as(f32, 1.2), sampling.repeat_penalty);
    try std.testing.expectEqual(@as(i32, 1024), sampling.last_n);
    try std.testing.expectEqual(@as(i32, 4), sampling.top_k);
}

test "raw prompts accept one string or token list and reject invalid ids" {
    const allocator = std.testing.allocator;
    const options: RequestOptions = .{ .vocab_size = 10, .image_pad = 9, .reasoning_budget = 5 };
    for ([_][]const u8{
        "{\"prompt\":\"hello\"}",
        "{\"prompt\":[\"hello\"],\"thinking_token_budget\":-1,\"response_format\":{\"type\":\"ignored\"}}",
    }) |body| {
        var request = try parseRequest(allocator, body, .completion, options);
        defer request.deinit();
        try std.testing.expectEqualStrings("hello", request.input.completion.text);
        try std.testing.expectEqual(@as(usize, 16), try request.maxNewTokens(5, 100));
        try std.testing.expectError(error.ContextExceeded, request.maxNewTokens(100, 100));
    }
    var request = try parseRequest(allocator, "{\"prompt\":[[1,2,3]]}", .completion, options);
    defer request.deinit();
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 3 }, request.input.completion.tokens);
    try std.testing.expectError(error.InvalidPromptToken, parseRequest(allocator, "{\"prompt\":[10]}", .completion, options));
    try std.testing.expectError(error.InvalidPromptToken, parseRequest(allocator, "{\"prompt\":[1.0]}", .completion, options));
    try std.testing.expectError(error.RawPromptImage, parseRequest(allocator, "{\"prompt\":[9]}", .completion, options));
    try std.testing.expectError(error.InvalidPromptToken, parseRequest(allocator, "{\"prompt\":[\"a\",\"b\"]}", .completion, options));
}

test "request rejects invalid counts, both token limit aliases and bad budgeting" {
    const allocator = std.testing.allocator;
    const options: RequestOptions = .{ .vocab_size = 10, .reasoning_budget = 5 };
    const invalid = [_]struct { expected: anyerror, body: []const u8 }{
        .{ .expected = error.UnsupportedCount, .body = "{\"messages\":[],\"n\":2}" },
        .{ .expected = error.UnsupportedCount, .body = "{\"messages\":[],\"n\":1.0}" },
        .{ .expected = error.InvalidMaxTokens, .body = "{\"messages\":[],\"max_tokens\":0,\"max_completion_tokens\":3}" },
        .{ .expected = error.InvalidMaxTokens, .body = "{\"messages\":[],\"max_completion_tokens\":1.0}" },
        .{ .expected = error.InvalidReasoningBudget, .body = "{\"messages\":[],\"thinking_token_budget\":-1}" },
        .{ .expected = error.InvalidReasoningBudget, .body = "{\"messages\":[],\"thinking_token_budget\":1.0}" },
        .{ .expected = error.InvalidReasoningEffort, .body = "{\"messages\":[],\"reasoning_effort\":1}" },
        .{ .expected = error.InvalidToolChoice, .body = "{\"messages\":[],\"tool_choice\":\"required\"}" },
        .{ .expected = error.InvalidRepeatPenalty, .body = "{\"messages\":[],\"repeat_penalty\":0,\"repetition_penalty\":1.2}" },
    };
    for (invalid) |sample| try std.testing.expectError(sample.expected, parseRequest(allocator, sample.body, .chat, options));
    var request = try parseRequest(allocator, "{\"messages\":[],\"tool_choice\":\"none\",\"tools\":[{\"function\":{\"name\":\"x\"}}],\"max_completion_tokens\":null,\"max_tokens\":2}", .chat, options);
    defer request.deinit();
    try std.testing.expect(request.input.chat.tools == null);
    try std.testing.expectEqual(@as(?usize, 5), request.input.chat.reasoning_budget);
    try std.testing.expectEqual(@as(?usize, 2), request.max_tokens);
}

test "stop validates element count and UTF-8 byte length" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var allowed: [256]u8 = undefined;
    for (0..128) |i| @memcpy(allowed[2 * i ..][0..2], "é");
    var entries: [17]Value = @splat(.{ .string = &allowed });
    const exact = try parseStop(a, .{ .array = .fromOwnedSlice(a, entries[0..16]) });
    try std.testing.expectEqual(@as(usize, 16), exact.len);
    try std.testing.expectEqual(@as(usize, 256), exact[0].len);
    try std.testing.expectError(error.TooManyStopStrings, parseStop(a, .{ .array = .fromOwnedSlice(a, &entries) }));
    const too_long = allowed ++ "é";
    try std.testing.expectError(error.StopStringTooLong, parseStop(a, .{ .string = too_long }));
    try std.testing.expectError(error.InvalidStop, parseStop(a, .{ .bool = false }));
    try std.testing.expectEqual(@as(usize, 0), (try parseStop(a, .{ .string = "" })).len);
}

test "multimodal validation rejects remote references and counts before decoding" {
    const allocator = std.testing.allocator;
    const options: RequestOptions = .{ .vocab_size = 1, .has_vision = true };
    const remote = "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":\"https://example.com/remote\"}]}]}";
    try std.testing.expectError(error.RemoteImageNotAllowed, parseRequest(allocator, remote, .chat, options));
    try std.testing.expectError(error.VisionUnavailable, parseRequest(allocator, remote, .chat, .{ .vocab_size = 1 }));
    const image = .{ .type = "image_url", .image_url = "invalid base64" };
    const many = try json.valueAlloc(allocator, .{ .messages = .{
        .{ .role = "user", .content = @as([5]@TypeOf(image), @splat(image)) },
        .{ .role = "user", .content = @as([4]@TypeOf(image), @splat(image)) },
    } }, .{});
    defer allocator.free(many);
    try std.testing.expectError(error.TooManyImages, parseRequest(allocator, many, .chat, options));
    try std.testing.expectError(error.InvalidImageDataUri, imageBytes(allocator, "data:image/png,abc"));
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    try std.testing.expectError(error.InvalidImageBase64, imageBytes(arena.allocator(), "data:image/png;base64,?"));
}

test "loopback binding, host validation and Bearer comparisons" {
    for ([_][]const u8{ "127.0.0.1", "127.1.2.3", "LocalHost", "::1", "[0:0:0:0:0:0:0:1]" }) |host|
        try std.testing.expect(isLoopbackHost(host));
    for ([_][]const u8{ "localhost.example.com", "", "0.0.0.0", "::", "::ffff:127.0.0.1" }) |host|
        try std.testing.expect(!isLoopbackHost(host));
    try std.testing.expectError(error.ApiKeyRequired, Auth.init("0.0.0.0", "", false));
    const local = try Auth.init("localhost", null, false);
    try std.testing.expectEqual(Status.ok, local.authorize("/health", &.{}, &.{}));
    try std.testing.expectEqual(Status.ok, local.authorize("/v1/models", &.{"[::1]:8080"}, &.{}));
    try std.testing.expectEqual(Status.forbidden, local.authorize("/v1/models", &.{"localhost.evil:8080"}, &.{}));
    try std.testing.expectEqual(Status.forbidden, local.authorize("/v1/models", &.{"[::1]evil"}, &.{}));
    const secured = try Auth.init("0.0.0.0", "test-key", true);
    try std.testing.expectEqual(Status.ok, secured.authorize("/v1/models", &.{}, &.{" Bearer test-key "}));
    for ([_][]const u8{ "Basic test-key", "bearer test-key", "Bearer test-keY", "Bearer test-key!", "Bearer test-key\xff" }) |header|
        try std.testing.expectEqual(Status.unauthorized, secured.authorize("/v1/models", &.{}, &.{header}));
    try std.testing.expectEqual(Status.unauthorized, secured.authorize("/v1/models", &.{}, &.{ "Bearer test-key", "Bearer test-key" }));
    try std.testing.expect(!keysEqual("test-key", "test-key\x00"));
    try std.testing.expectEqual(Status.ok, (try Auth.init("0.0.0.0", null, true)).authorize("/v1/models", &.{}, &.{}));
}

test "health, models and non-streaming responses match ordered JSON" {
    var out: Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try std.testing.expectEqual(Status.ok, try writeHealth(&out.writer, true));
    try std.testing.expectEqualStrings("{\"status\":\"ok\"}", out.written());
    out.clearRetainingCapacity();
    try std.testing.expectEqual(Status.service_unavailable, try writeHealth(&out.writer, false));
    try std.testing.expectEqualStrings("{\"error\":{\"message\":\"GPU worker is not running\",\"type\":\"invalid_request_error\"}}", out.written());
    out.clearRetainingCapacity();
    try writeModels(&out.writer, "test", 4, 42);
    try std.testing.expectEqualStrings("{\"object\":\"list\",\"data\":[{\"id\":\"test\",\"object\":\"model\",\"created\":4,\"owned_by\":\"inklingengine\",\"context_length\":42}]}", out.written());
    out.clearRetainingCapacity();
    const meta: Meta = .{ .id = "c", .model = "m", .created = 4 };
    const usage: Usage = .{ .prompt_tokens = 5, .completion_tokens = 1, .cached_tokens = 2 };
    try writeChatCompletion(&out.writer, meta, .{ .content = "", .reasoning_content = "h", .tool_calls = &.{.{
        .id = "call_0",
        .function = .{ .name = "f", .arguments = "{}" },
    }} }, .tool_calls, usage);
    try std.testing.expectEqualStrings(
        \\{"id":"c","object":"chat.completion","created":4,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":null,"reasoning_content":"h","tool_calls":[{"id":"call_0","type":"function","function":{"name":"f","arguments":"{}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":5,"completion_tokens":1,"total_tokens":6,"prompt_tokens_details":{"cached_tokens":2}}}
    , out.written());
    out.clearRetainingCapacity();
    try writeTextCompletion(&out.writer, meta, "hello", .length, usage);
    try std.testing.expectEqualStrings(
        \\{"id":"c","object":"text_completion","created":4,"model":"m","choices":[{"index":0,"text":"hello","logprobs":null,"finish_reason":"length"}],"usage":{"prompt_tokens":5,"completion_tokens":1,"total_tokens":6,"prompt_tokens_details":{"cached_tokens":2}}}
    , out.written());
}

test "SSE streams role, reasoning, content, indexed tools, terminal usage and DONE" {
    var out: Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    const meta: Meta = .{ .id = "c", .model = "m", .created = 4 };
    var sse: Sse = .{ .meta = meta, .endpoint = .chat, .include_usage = true };
    try sse.start(&out.writer);
    try sse.reasoning(&out.writer, "think");
    try sse.content(&out.writer, "a\nb");
    for ([_][]const u8{ "call_1", "call_2" }) |id| try sse.toolCall(&out.writer, .{ .id = id, .function = .{ .name = "f", .arguments = "{}" } });
    try sse.finish(&out.writer, .tool_calls, .{ .prompt_tokens = 6, .completion_tokens = 7 });
    try std.testing.expectEqualStrings(
        \\data: {"id":"c","object":"chat.completion.chunk","created":4,"model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}
        \\
        \\data: {"id":"c","object":"chat.completion.chunk","created":4,"model":"m","choices":[{"index":0,"delta":{"reasoning_content":"think"},"finish_reason":null}]}
        \\
        \\data: {"id":"c","object":"chat.completion.chunk","created":4,"model":"m","choices":[{"index":0,"delta":{"content":"a\nb"},"finish_reason":null}]}
        \\
        \\data: {"id":"c","object":"chat.completion.chunk","created":4,"model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"f","arguments":"{}"}}]},"finish_reason":null}]}
        \\
        \\data: {"id":"c","object":"chat.completion.chunk","created":4,"model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"call_2","type":"function","function":{"name":"f","arguments":"{}"}}]},"finish_reason":null}]}
        \\
        \\data: {"id":"c","object":"chat.completion.chunk","created":4,"model":"m","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}
        \\
        \\data: {"object":"chat.completion.chunk","choices":[],"usage":{"prompt_tokens":6,"completion_tokens":7,"total_tokens":13,"prompt_tokens_details":{"cached_tokens":0}}}
        \\
        \\data: [DONE]
        \\
        \\
    , out.written());
    out.clearRetainingCapacity();
    sse = .{ .meta = meta, .endpoint = .completion, .include_usage = false };
    try sse.start(&out.writer);
    try sse.reasoning(&out.writer, "raw");
    try sse.finish(&out.writer, .stop, .{ .prompt_tokens = 6, .completion_tokens = 7 });
    try std.testing.expectEqualStrings(
        \\data: {"id":"c","object":"text_completion","created":4,"model":"m","choices":[{"index":0,"text":"raw","logprobs":null,"finish_reason":null}]}
        \\
        \\data: {"id":"c","object":"text_completion","created":4,"model":"m","choices":[{"index":0,"text":"","logprobs":null,"finish_reason":"stop"}]}
        \\
        \\data: [DONE]
        \\
        \\
    , out.written());
    out.clearRetainingCapacity();
    try Sse.failure(&out.writer, "bad");
    try std.testing.expectEqualStrings("data: {\"error\":{\"message\":\"bad\"}}\n\n", out.written());
}

test "reasoning budget counts only content, limits closure tokens and stops reopened reasoning" {
    const ids = [3]u32{ 1, 2, 3 };
    try ReasoningBudget.validateForceIds(null, null);
    try std.testing.expectError(error.MissingReasoningControlTokens, ReasoningBudget.validateForceIds(0, null));
    var zero: ReasoningBudget = .{ .limit = 0 };
    try std.testing.expectEqual(ReasoningBudget.Action.force_close, zero.observe(true, false));
    var budget: ReasoningBudget = .{ .limit = 4 };
    try std.testing.expectEqual(ReasoningBudget.Action.continue_generation, budget.observe(true, false));
    try std.testing.expect(!budget.needsExactStep());
    for (0..3) |_| try std.testing.expectEqual(ReasoningBudget.Action.continue_generation, budget.observe(true, false));
    try std.testing.expect(budget.needsExactStep());
    try std.testing.expectEqual(ReasoningBudget.Action.force_close, budget.observe(true, false));
    try std.testing.expectEqualSlices(u32, ids[0..2], budget.forceClose(&ids, 18, 20, 10, 4));
    try std.testing.expectEqual(ReasoningBudget.Action.continue_generation, budget.observe(false, false));
    try std.testing.expectEqual(ReasoningBudget.Action.length, budget.observe(true, false));
    var looping: ReasoningBudget = .{};
    try std.testing.expectEqual(ReasoningBudget.Action.continue_generation, looping.observe(true, false));
    try std.testing.expectEqual(ReasoningBudget.Action.force_close, looping.observe(true, true));
    try std.testing.expectEqualSlices(u32, ids[0..1], looping.forceClose(&ids, 5, 20, 10, 9));
}

test "loop guard fires at a third 200-byte repeat and ignores short recurring snippets" {
    const a = std.testing.allocator;
    var guard: LoopGuard = .{ .allocator = a };
    defer guard.deinit();
    for (0..5000) |i| try std.testing.expect((try guard.repeat(@intCast(i), 4)) == null);
    guard.deinit();
    guard = .{ .allocator = a };
    for (0..2) |_| for (10000..10100) |i| try std.testing.expect((try guard.repeat(@intCast(i), 4)) == null);
    for (10000..10049) |i| try std.testing.expect((try guard.repeat(@intCast(i), 4)) == null);
    try std.testing.expectEqual(@as(?usize, 200), try guard.repeat(10049, 4));
    guard.deinit();
    guard = .{ .allocator = a };
    for (0..3) |repeat| {
        for (0..80) |i| try std.testing.expect((try guard.repeat(@intCast(30000 + repeat * 80 + i), 4)) == null);
        for (20000..20060) |i| try std.testing.expect((try guard.repeat(@intCast(i), 1)) == null);
    }
}

test "only user, system and tool text can excuse a reasoning loop" {
    const a = std.testing.allocator;
    const Fixture = struct {
        fn tokenId(_: @This(), name: []const u8) ?u32 {
            return (std.StaticStringMap(u32).initComptime(.{
                .{ "<|message_user|>", 1 }, .{ "<|message_system|>", 2 },
                .{ "<|message_tool|>", 3 }, .{ "<|message_model|>", 4 },
            })).get(name);
        }

        fn nVocab(_: @This()) usize {
            return 100;
        }

        fn tokenBytes(_: @This(), id: u32, _: bool) []const u8 {
            const passage = @as([200]u8, @splat('x'));
            return if (id == 20) &passage else "";
        }

        fn decode(self: @This(), allocator: Allocator, ids: []const u32, render_special: bool) ![]u8 {
            var result: std.ArrayList(u8) = .empty;
            defer result.deinit(allocator);
            for (ids) |id| try result.appendSlice(allocator, self.tokenBytes(id, render_special));
            return result.toOwnedSlice(allocator);
        }
    };
    const tokenizer: Fixture = .{};
    const given = try LoopGuard.givenIds(a, &.{ 2, 10, 1, 11, 200, 12, 4, 20, 21, 3, 13, 4, 22, 1, 14 }, 100, 4, &.{ 1, 2, 3 });
    defer a.free(given);
    try std.testing.expectEqualSlices(u32, &.{ 2, 10, 1, 11, 12, 3, 13, 1, 14 }, given);
    var model_only = try LoopGuard.init(a, tokenizer, &.{ 2, 4, 20 });
    defer model_only.deinit();
    var quoted = try LoopGuard.init(a, tokenizer, &.{ 4, 1, 20 });
    defer quoted.deinit();
    for (0..2) |_| {
        try std.testing.expect(!try model_only.push(tokenizer, 20));
        try std.testing.expect(!try quoted.push(tokenizer, 20));
    }
    try std.testing.expect(try model_only.push(tokenizer, 20));
    try std.testing.expect(!try quoted.push(tokenizer, 20));
}

test "body headers accept JSON media types and saturating context limits" {
    try std.testing.expect(isJsonContentType(&.{"Application/JSON; charset=utf-8"}));
    try std.testing.expect(isJsonContentType(&.{"application/vnd.api+json"}));
    try std.testing.expect(!isJsonContentType(&.{"application/+json"}));
    try std.testing.expect(!isJsonContentType(&.{"text/json"}));
    try std.testing.expect(!isJsonContentType(&.{ "application/json", "application/json" }));
    try std.testing.expectEqual(@as(usize, 64 << 20), bodyLimit(4096));
    try std.testing.expectEqual(@as(usize, 128 << 20), bodyLimit(1 << 23));
    try std.testing.expectEqual(std.math.maxInt(usize), bodyLimit(std.math.maxInt(usize)));
}
