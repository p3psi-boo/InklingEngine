const std = @import("std");
const Allocator = std.mem.Allocator;
const Value = std.json.Value;
const eql = std.mem.eql;
const none = std.math.maxInt(u32);

pub const ResponseFormat = union(enum) {
    text,
    json_object,
    json_schema: Value,
};

fn field(value: Value, key: []const u8) ?Value {
    return if (value == .object) value.object.get(key) else null;
}

pub fn requestedSchema(body: Value) error{ MissingJsonSchema, UnsupportedResponseFormat }!ResponseFormat {
    const format = field(body, "response_format") orelse return .text;
    const kind = field(format, "type") orelse return .text;
    if (kind != .string or eql(u8, kind.string, "text")) return .text;
    if (eql(u8, kind.string, "json_object")) return .json_object;
    if (eql(u8, kind.string, "json_schema"))
        return .{ .json_schema = field(field(format, "json_schema") orelse .null, "schema") orelse return error.MissingJsonSchema };
    return error.UnsupportedResponseFormat;
}

pub const VocabIndex = struct {
    pub const Token = struct { bytes: []const u8, special: bool = false };
    pub const Control = struct { text: u32, end: u32, end_sampling: u32, tool: u32 };
    const TrieNode = struct {
        child: u32 = none,
        next: u32 = none,
        terminal: u32 = none,
        byte: u8 = 0,
    };

    arena: std.heap.ArenaAllocator,
    nodes: []const TrieNode,
    tokens: []const Token,
    next_id: []const u32,
    mask_words: usize,
    control: Control,

    pub fn fromTokenizer(allocator: Allocator, tokenizer: anytype) !VocabIndex {
        const control: Control = .{
            .text = tokenizer.tokenId("<|content_text|>") orelse return error.MissingControlToken,
            .end = tokenizer.tokenId("<|end_message|>") orelse return error.MissingControlToken,
            .end_sampling = tokenizer.tokenId("<|content_model_end_sampling|>") orelse return error.MissingControlToken,
            .tool = tokenizer.tokenId("<|content_invoke_tool_json|>") orelse return error.MissingControlToken,
        };
        const tokens = try allocator.alloc(Token, tokenizer.nVocab());
        defer allocator.free(tokens);
        for (tokens, 0..) |*token, i| {
            const id: u32 = @intCast(i);
            token.* = .{ .bytes = tokenizer.tokenBytes(id, false), .special = tokenizer.isSpecial(id) };
        }
        return init(allocator, tokens, control);
    }

    pub fn init(allocator: Allocator, tokens: []const Token, control: Control) !VocabIndex {
        if (tokens.len >= none) return error.VocabularyTooLarge;
        const controls = [_]u32{ control.text, control.end, control.end_sampling, control.tool };
        for (controls, 0..) |id, i| {
            if (id >= tokens.len or std.mem.findScalar(u32, controls[0..i], id) != null) return error.InvalidControlToken;
        }

        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const a = arena.allocator();
        const words = try a.dupe(Token, tokens);
        const next_id = try a.alloc(u32, words.len);
        var nodes: std.ArrayList(TrieNode) = .empty;
        try nodes.append(a, .{});
        var first: [256]u32 = @splat(none);
        for (words, 0..) |*word, id| {
            if (word.special or word.bytes.len == 0 or std.mem.findScalar(u32, &controls, @intCast(id)) != null) {
                word.* = .{ .bytes = "", .special = true };
                continue;
            }
            word.bytes = try a.dupe(u8, word.bytes);
            var node: u32 = 0;
            for (word.bytes) |byte| {
                var child = if (node == 0) first[byte] else nodes.items[node].child;
                while (node != 0 and child != none and nodes.items[child].byte != byte) child = nodes.items[child].next;
                if (child == none) {
                    child = std.math.cast(u32, nodes.items.len) orelse return error.VocabularyTooLarge;
                    if (child == none) return error.VocabularyTooLarge;
                    try nodes.append(a, .{ .byte = byte, .next = nodes.items[node].child });
                    nodes.items[node].child = child;
                    if (node == 0) first[byte] = child;
                }
                node = child;
            }
            next_id[id] = nodes.items[node].terminal;
            nodes.items[node].terminal = @intCast(id);
        }
        return .{
            .arena = arena,
            .nodes = nodes.items,
            .tokens = words,
            .next_id = next_id,
            .mask_words = (tokens.len + 31) / 32,
            .control = control,
        };
    }

    pub fn deinit(self: *VocabIndex) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn start(self: *const VocabIndex, allocator: Allocator, format: ResponseFormat) !?Constrained {
        if (format == .text) return null;
        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const a = arena.allocator();
        const schema = switch (format) {
            .text => unreachable,
            .json_object => schema: {
                const root = try a.create(Schema);
                root.* = .{ .types = .{ .object = true } };
                break :schema root;
            },
            .json_schema => |value| schema: {
                const root = try a.create(Value);
                root.* = try ownSchema(a, value, 0);
                var compiler: Compiler = .{ .allocator = a, .root = root };
                const compiled = try compiler.compile(root);
                for (compiler.nodes.values()) |node| _ = try checkSameLevelCycles(node, 1);
                break :schema compiled;
            },
        };
        var store: Store = .{ .allocator = allocator };
        if (!try store.matches(schema, &.empty)) return error.UnsatisfiableSchema;
        return .{ .vocab = self, .arena = arena, .store = store, .schema = schema };
    }
};

const max_depth = 256;

fn ownSchema(allocator: Allocator, value: Value, depth: usize) (Allocator.Error || error{ SchemaTooDeep, InvalidJsonSchema })!Value {
    if (depth > max_depth) return error.SchemaTooDeep;
    return switch (value) {
        .object => |object| result: {
            var owned: std.json.ObjectMap = .empty;
            for (object.keys(), object.values()) |key, child|
                try owned.put(allocator, try allocator.dupe(u8, key), try ownSchema(allocator, child, depth + 1));
            break :result .{ .object = owned };
        },
        .array => |array| result: {
            const items = try allocator.alloc(Value, array.items.len);
            for (items, array.items) |*item, child| item.* = try ownSchema(allocator, child, depth + 1);
            break :result .{ .array = .fromOwnedSlice(allocator, items) };
        },
        .string => |string| .{ .string = try allocator.dupe(u8, string) },
        .number_string => |number| .{ .number_string = try allocator.dupe(u8, number) },
        .integer => |number| .{ .number_string = try std.fmt.allocPrint(allocator, "{d}", .{number}) },
        .float => |number| if (std.math.isFinite(number))
            .{ .number_string = try std.fmt.allocPrint(allocator, "{e}", .{number}) }
        else
            error.InvalidJsonSchema,
        .bool, .null => value,
    };
}

const Types = packed struct {
    object: bool = false,
    array: bool = false,
    string: bool = false,
    number: bool = false,
    integer: bool = false,
    boolean: bool = false,
    null_type: bool = false,
};

const Schema = struct {
    enabled: bool = true,
    types: Types = @bitCast(@as(u7, 127)),
    properties: std.StringHashMapUnmanaged(*Schema) = .empty,
    required: []const Value = &.{},
    additional: ?*Schema = null,
    items: ?*Schema = null,
    constants: ?[]const Value = null,
    constant: ?Value = null,
    any_of: ?[]const *Schema = null,
    one_of: ?[]const *Schema = null,
    ref: ?*Schema = null,
    min_items: usize = 0,
    max_items: usize = std.math.maxInt(usize),
    min_length: usize = 0,
    max_length: usize = std.math.maxInt(usize),
    visit: union(enum) { unseen, visiting, done: usize } = .unseen,

    fn property(self: *const Schema, key: []const u8) ?*const Schema {
        return self.properties.get(key) orelse self.additional;
    }
};

const Compiler = struct {
    allocator: Allocator,
    root: *const Value,
    nodes: std.AutoArrayHashMapUnmanaged(*const Value, *Schema) = .empty,
    depth: usize = 0,

    fn compile(self: *Compiler, source: *const Value) anyerror!*Schema {
        if (self.nodes.get(source)) |node| return node;
        if (self.depth == max_depth) return error.SchemaTooDeep;
        self.depth += 1;
        defer self.depth -= 1;
        const node = try self.allocator.create(Schema);
        node.* = .{};
        try self.nodes.put(self.allocator, source, node);
        switch (source.*) {
            .bool => |enabled| node.enabled = enabled,
            .object => |object| {
                for (object.keys(), object.values()) |key, *value| {
                    const Keyword = enum {
                        type,
                        properties,
                        required,
                        additionalProperties,
                        items,
                        @"enum",
                        @"const",
                        anyOf,
                        oneOf,
                        @"$ref",
                        minItems,
                        maxItems,
                        minLength,
                        maxLength,
                    };
                    switch (std.meta.stringToEnum(Keyword, key) orelse continue) {
                        .type => {
                            node.types = .{};
                            if (value.* == .array) {
                                if (value.array.items.len == 0) return error.InvalidJsonSchema;
                                for (value.array.items) |item| try addType(&node.types, item);
                            } else try addType(&node.types, value.*);
                        },
                        .properties => {
                            if (value.* != .object) return error.InvalidJsonSchema;
                            for (value.object.keys(), value.object.values()) |name, *child|
                                try node.properties.put(self.allocator, name, try self.compile(child));
                        },
                        .required => {
                            if (value.* != .array) return error.InvalidJsonSchema;
                            for (value.array.items) |item| if (item != .string) return error.InvalidJsonSchema;
                            node.required = value.array.items;
                        },
                        .additionalProperties => node.additional = try self.compile(value),
                        .items => node.items = try self.compile(value),
                        .@"enum" => {
                            if (value.* != .array or value.array.items.len == 0) return error.InvalidJsonSchema;
                            node.constants = value.array.items;
                        },
                        .@"const" => node.constant = value.*,
                        .anyOf => node.any_of = try self.alternatives(value.*),
                        .oneOf => node.one_of = try self.alternatives(value.*),
                        .@"$ref" => {
                            if (value.* != .string) return error.InvalidJsonSchema;
                            node.ref = try self.compile(try self.resolve(value.string));
                        },
                        .minItems => node.min_items = try size(value.*),
                        .maxItems => node.max_items = try size(value.*),
                        .minLength => node.min_length = try size(value.*),
                        .maxLength => node.max_length = try size(value.*),
                    }
                }
            },
            else => return error.InvalidJsonSchema,
        }
        return node;
    }

    fn alternatives(self: *Compiler, value: Value) ![]const *Schema {
        if (value != .array or value.array.items.len == 0) return error.InvalidJsonSchema;
        const result = try self.allocator.alloc(*Schema, value.array.items.len);
        for (result, value.array.items) |*result_node, *child| result_node.* = try self.compile(child);
        return result;
    }

    fn resolve(self: *Compiler, reference: []const u8) !*const Value {
        if (reference.len == 0 or reference[0] != '#') return error.UnsupportedSchemaReference;
        const decoded = try self.allocator.dupe(u8, reference[1..]);
        defer self.allocator.free(decoded);
        var n: usize = 0;
        var i: usize = 0;
        while (i < decoded.len) : (n += 1) {
            if (decoded[i] == '%') {
                if (i + 2 >= decoded.len) return error.InvalidSchemaReference;
                decoded[n] = (hex(decoded[i + 1]) orelse return error.InvalidSchemaReference) << 4 |
                    (hex(decoded[i + 2]) orelse return error.InvalidSchemaReference);
                i += 3;
            } else {
                decoded[n] = decoded[i];
                i += 1;
            }
        }
        var target = self.root;
        if (n == 0) return target;
        if (decoded[0] != '/') return error.UnsupportedSchemaReference;
        var path = std.mem.splitScalar(u8, decoded[1..n], '/');
        while (path.next()) |segment| {
            const key = decoded[@intFromPtr(segment.ptr) - @intFromPtr(decoded.ptr) ..][0..segment.len];
            i = 0;
            var write: usize = 0;
            while (i < key.len) : (write += 1) {
                const c = key[i];
                i += 1;
                key[write] = if (c != '~') c else escape: {
                    if (i == key.len) return error.InvalidSchemaReference;
                    i += 1;
                    break :escape switch (key[i - 1]) {
                        '0' => '~',
                        '1' => '/',
                        else => return error.InvalidSchemaReference,
                    };
                };
            }
            target = switch (target.*) {
                .object => target.object.getPtr(key[0..write]) orelse return error.InvalidSchemaReference,
                .array => |array| item: {
                    if (write == 0 or (key[0] == '0' and write > 1)) return error.InvalidSchemaReference;
                    const index = decimal(usize, key[0..write]) orelse return error.InvalidSchemaReference;
                    if (index >= array.items.len) return error.InvalidSchemaReference;
                    break :item &array.items[index];
                },
                else => return error.InvalidSchemaReference,
            };
        }
        return target;
    }
};

fn addType(types: *Types, value: Value) !void {
    if (value != .string) return error.InvalidJsonSchema;
    const name = if (eql(u8, value.string, "null")) "null_type" else value.string;
    inline for (@typeInfo(Types).@"struct".field_names) |field_name| {
        if (eql(u8, name, field_name)) {
            if (eql(u8, field_name, "null_type") and !eql(u8, value.string, "null")) return error.InvalidJsonSchema;
            @field(types, field_name) = true;
            return;
        }
    }
    return error.InvalidJsonSchema;
}

fn decimal(comptime T: type, s: []const u8) ?T {
    if (s.len == 0) return null;
    for (s) |c| if (!std.ascii.isDigit(c)) return null;
    return std.fmt.parseInt(T, s, 10) catch null;
}

fn size(value: Value) !usize {
    if (value != .number_string) return error.InvalidJsonSchema;
    const number = Decimal.init(value.number_string);
    if (number.significant == 0) return 0;
    if (number.negative) return error.InvalidJsonSchema;
    const exponent = if (number.exponent.len == 0) 0 else decimal(i128, number.exponent) orelse return error.InvalidJsonSchema;
    const shift = std.math.add(i128, if (number.exponent_negative) -exponent else exponent, number.shift) catch
        return error.InvalidJsonSchema;
    if (shift < 0 or shift > @bitSizeOf(usize)) return error.InvalidJsonSchema;
    var result: usize = 0;
    var digits = number.significant;
    for (number.mantissa) |byte| {
        if (byte == '.') continue;
        result = std.math.mul(usize, result, 10) catch return error.InvalidJsonSchema;
        result = std.math.add(usize, result, byte - '0') catch return error.InvalidJsonSchema;
        digits -= 1;
        if (digits == 0) break;
    }
    for (0..@as(usize, @intCast(shift))) |_| result = std.math.mul(usize, result, 10) catch return error.InvalidJsonSchema;
    return result;
}

fn checkSameLevelCycles(node: *Schema, depth: usize) error{ NonProductiveSchemaReference, SchemaTooDeep }!usize {
    if (depth > max_depth) return error.SchemaTooDeep;
    switch (node.visit) {
        .done => |height| return if (depth + height - 1 <= max_depth) height else error.SchemaTooDeep,
        .visiting => return error.NonProductiveSchemaReference,
        .unseen => {},
    }
    node.visit = .visiting;
    var height: usize = 1;
    if (node.ref) |ref| height = @max(height, 1 + try checkSameLevelCycles(ref, depth + 1));
    for ([_]?[]const *Schema{ node.any_of, node.one_of }) |alternatives| {
        for (alternatives orelse continue) |branch|
            height = @max(height, 1 + try checkSameLevelCycles(branch, depth + 1));
    }
    node.visit = .{ .done = height };
    return height;
}

fn hex(c: u8) ?u8 {
    return switch (c) {
        '0'...'9' => c - '0',
        'a'...'f' => c - 'a' + 10,
        'A'...'F' => c - 'A' + 10,
        else => null,
    };
}

const Span = struct { start: usize = 0, len: usize = 0 };
const Container = struct { head: ?usize = null, count: usize = 0 };

const Node = union(enum) {
    object: Container,
    array: Container,
    string: Span,
    number: Span,
    boolean: bool,
    null_type,
};

const Entry = struct { previous: ?usize, key: Span, value: Node };
const Stage = enum { first, key, colon, value, separator };
const Frame = struct {
    parent: ?usize,
    object: bool,
    depth: usize,
    stage: Stage = .first,
    contents: Container = .{},
    key: Span = .{},
};

const Number = struct {
    start: usize,
    stage: enum { minus, zero, whole, dot, fraction, exponent, sign, power },

    fn complete(self: Number) bool {
        return switch (self.stage) {
            .zero, .whole, .fraction, .power => true,
            else => false,
        };
    }

    fn next(self: *Number, c: u8) bool {
        const digit = std.ascii.isDigit(c);
        self.stage = switch (self.stage) {
            .minus => if (!digit) return false else if (c == '0') .zero else .whole,
            .zero, .whole => if (c == '.') .dot else if (c == 'e' or c == 'E') .exponent else if (digit and self.stage == .whole) .whole else return false,
            .dot => if (digit) .fraction else return false,
            .fraction => if (c == 'e' or c == 'E') .exponent else if (digit) .fraction else return false,
            .exponent => if (c == '+' or c == '-') .sign else if (digit) .power else return false,
            .sign, .power => if (digit) .power else return false,
        };
        return true;
    }
};

const String = struct {
    start: usize,
    length: usize = 0,
    stage: enum { plain, escape, hex, low_slash, low_u, low_hex, utf8 } = .plain,
    hex_value: u16 = 0,
    digits: u3 = 0,
    high: u16 = 0,
    utf8: [4]u8 = undefined,
    filled: u3 = 0,
    width: u3 = 0,

    fn advance(self: *String, store: *Store, c: u8) ParseError!bool {
        var scalar: u21 = c;
        switch (self.stage) {
            .plain => switch (c) {
                '"' => return true,
                '\\' => {
                    self.stage = .escape;
                    return false;
                },
                0...31 => return error.InvalidJson,
                32...33, 35...91, 93...127 => {},
                else => {
                    self.width = switch (c) {
                        0xc2...0xdf => 2,
                        0xe0...0xef => 3,
                        0xf0...0xf4 => 4,
                        else => return error.InvalidJson,
                    };
                    self.utf8[0] = c;
                    self.filled = 1;
                    self.stage = .utf8;
                    return false;
                },
            },
            .utf8 => {
                const first = self.utf8[0];
                if (c < 0x80 or c >= 0xc0 or (self.filled == 1 and
                    ((first == 0xe0 and c < 0xa0) or (first == 0xed and c >= 0xa0) or
                        (first == 0xf0 and c < 0x90) or (first == 0xf4 and c >= 0x90)))) return error.InvalidJson;
                self.utf8[self.filled] = c;
                self.filled += 1;
                if (self.filled < self.width) return false;
                try store.bytes.appendSlice(store.allocator, self.utf8[0..self.width]);
                self.stage = .plain;
                self.length += 1;
                return false;
            },
            .escape => scalar = switch (c) {
                '"', '\\', '/' => c,
                'b' => 8,
                'f' => 12,
                'n' => 10,
                'r' => 13,
                't' => 9,
                'u' => {
                    self.stage = .hex;
                    self.digits = 0;
                    self.hex_value = 0;
                    return false;
                },
                else => return error.InvalidJson,
            },
            .low_slash => {
                if (c != '\\') return error.InvalidJson;
                self.stage = .low_u;
                return false;
            },
            .low_u => {
                if (c != 'u') return error.InvalidJson;
                self.stage = .low_hex;
                self.digits = 0;
                self.hex_value = 0;
                return false;
            },
            .hex, .low_hex => {
                self.hex_value = self.hex_value << 4 | (hex(c) orelse return error.InvalidJson);
                self.digits += 1;
                if (self.stage == .low_hex and ((self.digits == 1 and self.hex_value != 0xd) or
                    (self.digits == 2 and self.hex_value < 0xdc))) return error.InvalidJson;
                if (self.stage == .hex and self.digits == 2 and self.hex_value >= 0xdc and self.hex_value <= 0xdf)
                    return error.InvalidJson;
                if (self.digits < 4) return false;
                scalar = self.hex_value;
                if (self.stage == .low_hex) {
                    scalar = 0x10000 + (@as(u21, self.high) - 0xd800) * 1024 + scalar - 0xdc00;
                } else if (scalar >= 0xd800 and scalar <= 0xdbff) {
                    self.high = self.hex_value;
                    self.stage = .low_slash;
                    return false;
                }
            },
        }
        var encoded: [4]u8 = undefined;
        const n = std.unicode.utf8Encode(scalar, &encoded) catch return error.InvalidJson;
        try store.bytes.appendSlice(store.allocator, encoded[0..n]);
        self.stage = .plain;
        self.length += 1;
        return false;
    }
};

const Literal = struct { node: Node, text: []const u8, consumed: usize = 1 };
const Lex = union(enum) { idle, string: String, number: Number, literal: Literal };
const ParseError = error{ InvalidJson, JsonTooDeep } || Allocator.Error;

const State = struct {
    frame: ?usize = null,
    lex: Lex = .idle,
    root: ?Node = null,

    fn pop(self: *State, store: *Store, frame: Frame) ParseError!void {
        self.frame = frame.parent;
        try self.finish(store, if (frame.object) .{ .object = frame.contents } else .{ .array = frame.contents });
    }

    fn finish(self: *State, store: *Store, value: Node) ParseError!void {
        if (self.frame) |id| {
            var frame = store.frames.items[id];
            const entry = store.entries.items.len;
            try store.entries.append(store.allocator, .{ .previous = frame.contents.head, .key = frame.key, .value = value });
            frame.contents = .{ .head = entry, .count = frame.contents.count + 1 };
            frame.stage = .separator;
            self.frame = try store.pushFrame(frame);
        } else {
            self.root = value;
        }
        self.lex = .idle;
    }

    fn advance(self: *State, store: *Store, byte: u8) ParseError!void {
        switch (self.lex) {
            .idle => {},
            .string => |*string| {
                if (try string.advance(store, byte)) {
                    const span = store.span(string.start);
                    if (self.frame) |id| {
                        var frame = store.frames.items[id];
                        if (frame.object and (frame.stage == .first or frame.stage == .key)) {
                            if (store.hasKey(frame.contents, store.slice(span))) return error.InvalidJson;
                            frame.key = span;
                            frame.stage = .colon;
                            self.frame = try store.pushFrame(frame);
                            self.lex = .idle;
                            return;
                        }
                    }
                    try self.finish(store, .{ .string = span });
                }
                return;
            },
            .number => |*number| {
                if (number.next(byte)) {
                    try store.bytes.append(store.allocator, byte);
                    return;
                }
                if (!number.complete()) return error.InvalidJson;
                try self.finish(store, .{ .number = store.span(number.start) });
            },
            .literal => |*literal| {
                if (byte != literal.text[literal.consumed]) return error.InvalidJson;
                literal.consumed += 1;
                if (literal.consumed == literal.text.len) try self.finish(store, literal.node);
                return;
            },
        }
        switch (byte) {
            ' ', '\t', '\r', '\n' => return,
            else => {},
        }
        var depth: usize = 0;
        if (self.frame) |id| {
            var frame = store.frames.items[id];
            depth = frame.depth;
            switch (frame.stage) {
                .first, .key => {
                    if (frame.stage == .first and byte == @as(u8, if (frame.object) '}' else ']'))
                        return self.pop(store, frame);
                    if (frame.object) {
                        if (byte != '"') return error.InvalidJson;
                        self.lex = .{ .string = .{ .start = store.bytes.items.len } };
                        return;
                    }
                },
                .colon => {
                    if (byte != ':') return error.InvalidJson;
                    frame.stage = .value;
                    self.frame = try store.pushFrame(frame);
                    return;
                },
                .separator => {
                    if (byte == @as(u8, if (frame.object) '}' else ']')) return self.pop(store, frame);
                    if (byte != ',') return error.InvalidJson;
                    frame.stage = if (frame.object) .key else .value;
                    self.frame = try store.pushFrame(frame);
                    return;
                },
                .value => {},
            }
        } else if (self.root != null) return error.InvalidJson;

        switch (byte) {
            '{', '[' => {
                if (depth == max_depth) return error.JsonTooDeep;
                self.frame = try store.pushFrame(.{ .parent = self.frame, .object = byte == '{', .depth = depth + 1 });
            },
            '"' => self.lex = .{ .string = .{ .start = store.bytes.items.len } },
            '-', '0'...'9' => {
                self.lex = .{ .number = .{
                    .start = store.bytes.items.len,
                    .stage = switch (byte) {
                        '-' => .minus,
                        '0' => .zero,
                        else => .whole,
                    },
                } };
                try store.bytes.append(store.allocator, byte);
            },
            't' => self.lex = .{ .literal = .{ .text = "true", .node = .{ .boolean = true } } },
            'f' => self.lex = .{ .literal = .{ .text = "false", .node = .{ .boolean = false } } },
            'n' => self.lex = .{ .literal = .{ .text = "null", .node = .null_type } },
            else => return error.InvalidJson,
        }
    }

    fn matches(self: State, store: *Store, schema: *const Schema) Allocator.Error!bool {
        const view: View = switch (self.lex) {
            .idle => if (self.root) |root| .{ .complete = root } else .empty,
            .literal => |literal| .{ .literal = literal.node },
            .string => |string| .{ .string = string },
            .number => |number| .{ .number = number },
        };
        return store.ascend(self.frame, &view, schema);
    }
};

const View = union(enum) {
    empty,
    complete: Node,
    literal: Node,
    string: String,
    number: Number,
    nested: struct { frame: Frame, child: *const View },
};

const Store = struct {
    allocator: Allocator,
    bytes: std.ArrayList(u8) = .empty,
    entries: std.ArrayList(Entry) = .empty,
    frames: std.ArrayList(Frame) = .empty,
    checked: std.AutoHashMapUnmanaged(CacheKey, bool) = .empty,
    committed_entries: usize = 0,

    const CacheKey = struct { schema: *const Schema, entry: usize, object: bool };
    const Checkpoint = struct { bytes: usize, entries: usize, frames: usize };

    fn checkpoint(self: *const Store) Checkpoint {
        return .{ .bytes = self.bytes.items.len, .entries = self.entries.items.len, .frames = self.frames.items.len };
    }

    fn restore(self: *Store, point: Checkpoint) void {
        self.bytes.shrinkRetainingCapacity(point.bytes);
        self.entries.shrinkRetainingCapacity(point.entries);
        self.frames.shrinkRetainingCapacity(point.frames);
    }

    fn pushFrame(self: *Store, frame: Frame) !usize {
        const id = self.frames.items.len;
        try self.frames.append(self.allocator, frame);
        return id;
    }

    fn span(self: *const Store, start: usize) Span {
        return .{ .start = start, .len = self.bytes.items.len - start };
    }

    fn slice(self: *const Store, part: Span) []const u8 {
        return self.bytes.items[part.start..][0..part.len];
    }

    fn hasKey(self: *const Store, container: Container, key: []const u8) bool {
        var head = container.head;
        while (head) |id| {
            const entry = self.entries.items[id];
            if (eql(u8, self.slice(entry.key), key)) return true;
            head = entry.previous;
        }
        return false;
    }

    fn ascend(self: *Store, parent: ?usize, child: *const View, schema: *const Schema) Allocator.Error!bool {
        const frame = self.frames.items[parent orelse return self.matches(schema, child)];
        const view: View = .{ .nested = .{ .frame = frame, .child = child } };
        return self.ascend(frame.parent, &view, schema);
    }

    fn entriesMatch(self: *Store, schema: *const Schema, object: bool, head: ?usize) Allocator.Error!bool {
        if (object and schema.properties.count() == 0 and schema.additional == null) return true;
        if (!object and schema.items == null) return true;
        const last = head orelse return true;
        var next = head;
        var valid = true;
        while (next) |id| {
            const cache_key: CacheKey = .{ .schema = schema, .entry = id, .object = object };
            if (id < self.committed_entries) if (self.checked.get(cache_key)) |known| {
                valid = known;
                break;
            };
            const entry = self.entries.items[id];
            if (if (object) schema.property(self.slice(entry.key)) else schema.items) |child| {
                if (!try self.matches(child, &.{ .complete = entry.value })) {
                    valid = false;
                    break;
                }
            }
            next = entry.previous;
        }
        if (last < self.committed_entries)
            try self.checked.put(self.allocator, .{ .schema = schema, .entry = last, .object = object }, valid);
        return valid;
    }

    fn matches(self: *Store, schema: *const Schema, view: *const View) Allocator.Error!bool {
        if (!schema.enabled) return false;
        switch (view.*) {
            .empty => {},
            .complete, .literal => |node| {
                switch (node) {
                    .object => |object| {
                        if (!schema.types.object or !try self.entriesMatch(schema, true, object.head)) return false;
                        for (schema.required) |key| if (!self.hasKey(object, key.string)) return false;
                    },
                    .array => |array| {
                        if (!schema.types.array or array.count < schema.min_items or array.count > schema.max_items or
                            !try self.entriesMatch(schema, false, array.head)) return false;
                    },
                    .string => |span_| {
                        if (!schema.types.string) return false;
                        if (schema.min_length != 0 or schema.max_length != std.math.maxInt(usize)) {
                            const count = std.unicode.utf8CountCodepoints(self.slice(span_)) catch unreachable;
                            if (count < schema.min_length or count > schema.max_length) return false;
                        }
                    },
                    .number => |span_| if (!schema.types.number and !(schema.types.integer and
                        Decimal.init(self.slice(span_)).isInteger())) return false,
                    .boolean => if (!schema.types.boolean) return false,
                    .null_type => if (!schema.types.null_type) return false,
                }
            },
            .string => |string| {
                if (!schema.types.string or schema.min_length > schema.max_length or
                    string.length + @intFromBool(string.stage != .plain) > schema.max_length) return false;
            },
            .number => |number| {
                if (!schema.types.number and !schema.types.integer) return false;
                if (!schema.types.number and !numberCanEqual(self.slice(self.span(number.start)), null)) return false;
            },
            .nested => |nested| {
                const frame = nested.frame;
                const child = nested.child;
                if (frame.object) {
                    if (!schema.types.object or !try self.entriesMatch(schema, true, frame.contents.head)) return false;
                    switch (frame.stage) {
                        .first, .key => if (child.* == .string or frame.stage == .key) {
                            if (schema.additional != null and !schema.additional.?.enabled) {
                                var keys = schema.properties.iterator();
                                while (keys.next()) |property| {
                                    if (property.value_ptr.*.enabled and !self.hasKey(frame.contents, property.key_ptr.*) and
                                        (child.* != .string or self.stringPrefix(child.string, property.key_ptr.*))) break;
                                } else return false;
                            }
                        },
                        .colon, .value => {
                            if (schema.property(self.slice(frame.key))) |constraint|
                                if (!try self.matches(constraint, child)) return false;
                        },
                        .separator => {},
                    }
                } else {
                    if (!schema.types.array or schema.min_items > schema.max_items or
                        !try self.entriesMatch(schema, false, frame.contents.head)) return false;
                    const pending = frame.stage == .value or child.* != .empty;
                    if (pending) {
                        if (frame.contents.count >= schema.max_items) return false;
                        if (schema.items) |items| if (!try self.matches(items, child)) return false;
                    }
                }
            },
        }
        if (schema.constant) |value| if (!self.matchesConstant(value, view)) return false;
        if (schema.constants) |values| {
            for (values) |value| {
                if (self.matchesConstant(value, view)) break;
            } else return false;
        }
        if (schema.ref) |ref| if (!try self.matches(ref, view)) return false;
        if (schema.any_of) |alternatives| {
            for (alternatives) |variant| {
                if (try self.matches(variant, view)) break;
            } else return false;
        }
        if (schema.one_of) |alternatives| {
            var found = false;
            for (alternatives) |variant| {
                if (try self.matches(variant, view)) {
                    if (view.* != .complete and view.* != .literal) break;
                    if (found) return false;
                    found = true;
                }
            } else if (!found) return false;
        }
        return true;
    }

    fn stringPrefix(self: *const Store, string: String, expected: []const u8) bool {
        const prefix = self.slice(self.span(string.start));
        if (!std.mem.startsWith(u8, expected, prefix)) return false;
        if (string.stage == .plain) return true;
        const rest = expected[prefix.len..];
        if (rest.len == 0) return false;
        if (string.stage == .utf8) return std.mem.startsWith(u8, rest, string.utf8[0..string.filled]);
        const width = std.unicode.utf8ByteSequenceLength(rest[0]) catch unreachable;
        const cp = std.unicode.utf8Decode(rest[0..width]) catch unreachable;
        const high = if (cp < 0x10000) cp else 0xd800 + ((cp - 0x10000) >> 10);
        const low = if (cp < 0x10000) 0 else 0xdc00 + ((cp - 0x10000) & 0x3ff);
        return switch (string.stage) {
            .hex => high >> @as(u5, @intCast((@as(u8, 4) - string.digits) * 4)) == string.hex_value,
            .low_slash, .low_u => low != 0 and high == string.high,
            .low_hex => low != 0 and high == string.high and
                low >> @as(u5, @intCast((@as(u8, 4) - string.digits) * 4)) == string.hex_value,
            .escape => true,
            else => unreachable,
        };
    }

    fn matchesConstant(self: *const Store, expected: Value, view: *const View) bool {
        switch (view.*) {
            .empty => return true,
            .literal, .complete => |node| return switch (node) {
                .null_type => expected == .null,
                .boolean => |value| expected == .bool and expected.bool == value,
                .string => |value| expected == .string and eql(u8, self.slice(value), expected.string),
                .number => |value| expected == .number_string and Decimal.init(self.slice(value)).equal(Decimal.init(expected.number_string)),
                .array => |value| expected == .array and value.count == expected.array.items.len and self.constantEntries(expected, value),
                .object => |value| expected == .object and value.count == expected.object.count() and self.constantEntries(expected, value),
            },
            .string => |string| return expected == .string and self.stringPrefix(string, expected.string),
            .number => |number| return expected == .number_string and
                numberCanEqual(self.slice(self.span(number.start)), expected.number_string),
            .nested => |nested| {
                const frame = nested.frame;
                const child = nested.child;
                if (frame.object) {
                    if (expected != .object or !self.constantEntries(expected, frame.contents)) return false;
                    return switch (frame.stage) {
                        .first, .key => if (child.* == .string or frame.stage == .key) key: {
                            for (expected.object.keys()) |key| {
                                if (!self.hasKey(frame.contents, key) and (child.* != .string or self.stringPrefix(child.string, key))) break :key true;
                            }
                            break :key false;
                        } else true,
                        .colon, .value => self.matchesConstant(expected.object.get(self.slice(frame.key)) orelse return false, child),
                        .separator => true,
                    };
                }
                if (expected != .array or !self.constantEntries(expected, frame.contents)) return false;
                if (frame.stage != .value and child.* == .empty) return true;
                return frame.contents.count < expected.array.items.len and
                    self.matchesConstant(expected.array.items[frame.contents.count], child);
            },
        }
    }

    fn constantEntries(self: *const Store, expected: Value, contents: Container) bool {
        var index = contents.count;
        if (index > (if (expected == .array) expected.array.items.len else expected.object.count())) return false;
        var head = contents.head;
        while (head) |id| {
            index -= 1;
            const entry = self.entries.items[id];
            const value = if (expected == .array) expected.array.items[index] else expected.object.get(self.slice(entry.key)) orelse return false;
            if (!self.matchesConstant(value, &.{ .complete = entry.value })) return false;
            head = entry.previous;
        }
        return true;
    }
};

const Decimal = struct {
    mantissa: []const u8,
    exponent: []const u8,
    exponent_negative: bool,
    negative: bool,
    shift: i128,
    significant: usize,

    fn init(raw: []const u8) Decimal {
        const negative = raw[0] == '-';
        const exp_start = std.mem.findAny(u8, raw, "eE") orelse raw.len;
        const mantissa = raw[@intFromBool(negative)..exp_start];
        const dot = std.mem.findScalar(u8, mantissa, '.') orelse mantissa.len;
        const fraction = mantissa.len - dot - @intFromBool(dot != mantissa.len);
        const exp = if (exp_start == raw.len) "" else raw[exp_start + 1 ..];
        const exp_negative = exp.len > 0 and exp[0] == '-';
        const exp_digits = std.mem.trimStart(u8, if (exp.len > 0 and (exp[0] == '+' or exp_negative)) exp[1..] else exp, "0");
        var significant: usize = 0;
        var trailing: usize = 0;
        for (mantissa) |byte| switch (byte) {
            '.' => {},
            '0' => if (significant != 0) {
                trailing += 1;
            },
            else => {
                significant += trailing + 1;
                trailing = 0;
            },
        };
        return .{
            .mantissa = std.mem.trimStart(u8, mantissa, "0."),
            .exponent = exp_digits,
            .exponent_negative = exp_negative and exp_digits.len != 0,
            .negative = negative,
            .shift = @as(i128, trailing) - fraction,
            .significant = significant,
        };
    }

    fn isInteger(self: Decimal) bool {
        const exp = decimal(i128, self.exponent) orelse return self.significant == 0 or
            self.exponent.len == 0 and self.shift >= 0 or self.exponent.len != 0 and !self.exponent_negative;
        return self.significant == 0 or (if (self.exponent_negative) -exp else exp) >= -self.shift;
    }

    fn equal(self: Decimal, other: Decimal) bool {
        if (self.significant == 0 or other.significant == 0) return self.significant == other.significant;
        if (self.negative != other.negative or self.significant != other.significant or
            !digitsAgree(self.mantissa, other.mantissa, self.significant, false)) return false;
        if (self.exponent_negative == other.exponent_negative) {
            const wanted = if (self.exponent_negative) self.shift - other.shift else other.shift - self.shift;
            return if (wanted >= 0)
                magnitudeDifference(self.exponent, other.exponent, @intCast(wanted))
            else
                magnitudeDifference(other.exponent, self.exponent, @intCast(-wanted));
        }
        const a = if (self.exponent.len == 0) 0 else decimal(i128, self.exponent) orelse return false;
        const b = if (other.exponent.len == 0) 0 else decimal(i128, other.exponent) orelse return false;
        const sum = std.math.add(i128, a, b) catch return false;
        return (if (self.exponent_negative) -sum else sum) == other.shift - self.shift;
    }
};

fn magnitudeDifference(a: []const u8, b: []const u8, target: u128) bool {
    if (a.len < b.len) return false;
    var borrow: i16 = 0;
    var remaining = target;
    for (0..a.len) |i| {
        const x: i16 = a[a.len - 1 - i] - '0';
        const y: i16 = if (i < b.len) b[b.len - 1 - i] - '0' else 0;
        const diff = x - y - borrow;
        borrow = @intFromBool(diff < 0);
        if (@as(u128, @intCast(@mod(diff, 10))) != remaining % 10) return false;
        remaining /= 10;
    }
    return remaining == 0 and borrow == 0;
}

fn digitsAgree(a: []const u8, b: []const u8, count: usize, trailing_zero: bool) bool {
    var i: usize = 0;
    var j: usize = 0;
    for (0..count) |_| {
        if (a[i] == '.') i += 1;
        if (j < b.len and b[j] == '.') j += 1;
        const c = if (j < b.len) b[j] else if (trailing_zero) '0' else return false;
        if (a[i] != c) return false;
        i += 1;
        j += 1;
    }
    return true;
}

fn numberCanEqual(raw: []const u8, expected: ?[]const u8) bool {
    if (expected) |text| {
        const value = Decimal.init(raw);
        const want = Decimal.init(text);
        if (want.significant != 0 and value.negative != want.negative) return false;
        if (constExponentPrefix(raw, value, want)) |possible| return possible;
        if (value.significant == 0) return true;
        if (want.significant == 0) return false;
        const digits = value.significant;
        if (!digitsAgree(value.mantissa, want.mantissa, @min(digits, want.significant), false)) return false;
        if (digits > want.significant) return false;
        return digitsAgree(value.mantissa, want.mantissa, @min(want.significant, digitCount(value.mantissa)), false);
    }
    const exp_start = std.mem.findAny(u8, raw, "eE") orelse return true;
    const exponent = raw[exp_start + 1 ..];
    return exponent.len == 0 or exponent[0] != '-' or Decimal.init(raw).isInteger();
}

fn digitCount(mantissa: []const u8) usize {
    return mantissa.len - @intFromBool(std.mem.findScalar(u8, mantissa, '.') != null);
}

fn constExponentPrefix(raw: []const u8, value: Decimal, want: Decimal) ?bool {
    const exp_start = std.mem.findAny(u8, raw, "eE") orelse return null;
    if (value.significant != want.significant or !digitsAgree(value.mantissa, want.mantissa, value.significant, false)) return false;
    if (value.significant == 0) return true;
    const typed = raw[exp_start + 1 ..];
    if (typed.len == 0) return true;
    const adjustment = want.shift - value.shift;
    const magnitude = if (want.exponent.len == 0) 0 else decimal(i128, want.exponent) orelse return true;
    const required = std.math.add(i128, if (want.exponent_negative) -magnitude else magnitude, adjustment) catch return true;
    if ((required < 0 and typed[0] == '+') or (required > 0 and typed[0] == '-')) return false;
    if (required < 0 and std.ascii.isDigit(typed[0])) return false;
    var buf: [40]u8 = undefined;
    const digits = std.fmt.bufPrint(&buf, "{d}", .{@abs(required)}) catch unreachable;
    return std.mem.startsWith(u8, digits, value.exponent);
}

const StepError = Allocator.Error || error{ DisallowedToken, InvalidToken, InvalidMaskSize };

pub const Constrained = struct {
    const Phase = enum { free, answer, close, done };

    vocab: *const VocabIndex,
    arena: std.heap.ArenaAllocator,
    schema: *const Schema,
    store: Store,
    state: State = .{},
    phase: Phase = .free,

    pub fn deinit(self: *Constrained) void {
        self.store.bytes.deinit(self.store.allocator);
        self.store.entries.deinit(self.store.allocator);
        self.store.frames.deinit(self.store.allocator);
        self.store.checked.deinit(self.store.allocator);
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn needsExactStep(self: *const Constrained) bool {
        return self.phase != .done;
    }

    pub fn isComplete(self: *const Constrained) bool {
        return switch (self.phase) {
            .free => false,
            .answer => self.state.root != null or self.rootNumberComplete(),
            .close, .done => true,
        };
    }

    fn rootNumberComplete(self: *const Constrained) bool {
        if (self.state.frame != null or self.state.lex != .number or !self.state.lex.number.complete()) return false;
        var store = self.store;
        return store.matches(self.schema, &.{ .complete = .{ .number = store.span(self.state.lex.number.start) } }) catch unreachable;
    }

    pub fn acceptToken(self: *Constrained, id: u32) StepError!void {
        if (id >= self.vocab.tokens.len) return error.InvalidToken;
        const control = self.vocab.control;
        switch (self.phase) {
            .free => {
                if (id == control.tool or id == control.end_sampling) return error.DisallowedToken;
                if (id == control.text) self.phase = .answer;
            },
            .answer => {
                if (id == control.end) {
                    if (!self.isComplete()) return error.DisallowedToken;
                    self.phase = .close;
                    return;
                }
                const token = self.vocab.tokens[id];
                if (token.special) return error.DisallowedToken;
                const point = self.store.checkpoint();
                errdefer self.store.restore(point);
                var candidate = self.state;
                for (token.bytes) |byte| if (!try self.advance(&candidate, byte)) return error.DisallowedToken;
                self.state = candidate;
                self.store.committed_entries = self.store.entries.items.len;
            },
            .close => {
                if (id != control.end_sampling) return error.DisallowedToken;
                self.phase = .done;
            },
            .done => return error.DisallowedToken,
        }
    }

    fn advance(self: *Constrained, state: *State, byte: u8) Allocator.Error!bool {
        state.advance(&self.store, byte) catch |err| switch (err) {
            error.InvalidJson, error.JsonTooDeep => return false,
            error.OutOfMemory => return error.OutOfMemory,
        };
        return state.matches(&self.store, self.schema);
    }

    fn allow(mask: []u32, token: u32) void {
        mask[token / 32] |= @as(u32, 1) << @as(u5, @truncate(token));
    }

    pub fn computeMask(self: *Constrained, out_mask: []u32) StepError!void {
        if (out_mask.len != self.vocab.mask_words) return error.InvalidMaskSize;
        @memset(out_mask, 0);
        switch (self.phase) {
            .free => {
                @memset(out_mask, std.math.maxInt(u32));
                const extra = self.vocab.tokens.len % 32;
                if (extra != 0) out_mask[out_mask.len - 1] = (@as(u32, 1) << @as(u5, @intCast(extra))) - 1;
                for ([_]u32{ self.vocab.control.tool, self.vocab.control.end_sampling }) |id|
                    out_mask[id / 32] &= ~(@as(u32, 1) << @as(u5, @truncate(id)));
            },
            .answer => {
                if (self.isComplete()) allow(out_mask, self.vocab.control.end);
                try self.walk(self.vocab.nodes[0].child, self.state, out_mask);
            },
            .close => allow(out_mask, self.vocab.control.end_sampling),
            .done => {},
        }
    }

    fn walk(self: *Constrained, first: u32, prior: State, mask: []u32) Allocator.Error!void {
        var id = first;
        while (id != none) {
            const node = self.vocab.nodes[id];
            id = node.next;
            const point = self.store.checkpoint();
            defer self.store.restore(point);
            var state = prior;
            if (!try self.advance(&state, node.byte)) continue;
            var terminal = node.terminal;
            while (terminal != none) : (terminal = self.vocab.next_id[terminal]) allow(mask, terminal);
            if (node.child != none) try self.walk(node.child, state, mask);
        }
    }
};

const test_control: VocabIndex.Control = .{ .text = 0, .end = 1, .end_sampling = 2, .tool = 3 };

fn testIndex(words: []const []const u8) !VocabIndex {
    const a = std.testing.allocator;
    const tokens = try a.alloc(VocabIndex.Token, words.len + 4);
    defer a.free(tokens);
    for (tokens[0..4]) |*token| token.* = .{ .bytes = "", .special = true };
    for (tokens[4..], words) |*token, bytes| token.* = .{ .bytes = bytes };
    return VocabIndex.init(a, tokens, test_control);
}

fn testFormat(schema: []const u8) !std.json.Parsed(Value) {
    return std.json.parseFromSlice(Value, std.testing.allocator, schema, .{ .parse_numbers = false });
}

fn expectAllowed(c: *Constrained, ids: []const u32) !void {
    const mask = try std.testing.allocator.alloc(u32, c.vocab.mask_words);
    defer std.testing.allocator.free(mask);
    try c.computeMask(mask);
    for (0..c.vocab.tokens.len) |id| {
        try std.testing.expectEqual(std.mem.findScalar(u32, ids, @intCast(id)) != null, (mask[id / 32] >> @as(u5, @truncate(id)) & 1) != 0);
    }
}

test "response formats follow the Rust request contract" {
    for ([_][]const u8{ "{}", "{\"response_format\":{\"type\":\"text\"}}" }) |body| {
        const parsed = try testFormat(body);
        defer parsed.deinit();
        try std.testing.expectEqual(ResponseFormat.text, try requestedSchema(parsed.value));
    }
    const object = try testFormat("{\"response_format\":{\"type\":\"json_object\"}}");
    defer object.deinit();
    try std.testing.expectEqual(ResponseFormat.json_object, try requestedSchema(object.value));
    const schema = try testFormat("{\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"schema\":{\"type\":\"array\"}}}}");
    defer schema.deinit();
    try std.testing.expectEqualStrings("array", (try requestedSchema(schema.value)).json_schema.object.get("type").?.string);
    const missing = try testFormat("{\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"r\"}}}");
    defer missing.deinit();
    try std.testing.expectError(error.MissingJsonSchema, requestedSchema(missing.value));
    const unknown = try testFormat("{\"response_format\":{\"type\":\"grammar\"}}");
    defer unknown.deinit();
    try std.testing.expectError(error.UnsupportedResponseFormat, requestedSchema(unknown.value));
}

test "reasoning stays free until the answer opens; EOS then requires JSON and closes the turn" {
    var index = try testIndex(&.{ "thinking", "{", "}", "{}", "{}", "[]", " ", "{} garbage" });
    defer index.deinit();
    try std.testing.expect((try index.start(std.testing.allocator, .text)) == null);
    var c = (try index.start(std.testing.allocator, .json_object)).?;
    defer c.deinit();
    try expectAllowed(&c, &.{ 0, 1, 4, 5, 6, 7, 8, 9, 10, 11 });
    try std.testing.expect(c.needsExactStep());
    try c.acceptToken(4);
    try c.acceptToken(test_control.end);
    try std.testing.expect(!c.isComplete());
    try c.acceptToken(test_control.text);
    try expectAllowed(&c, &.{ 5, 7, 8, 10 });
    try std.testing.expectError(error.DisallowedToken, c.acceptToken(test_control.end));
    try std.testing.expectError(error.DisallowedToken, c.acceptToken(11));
    try c.acceptToken(5);
    try expectAllowed(&c, &.{ 6, 10 });
    try c.acceptToken(6);
    try expectAllowed(&c, &.{ 1, 10 });
    try std.testing.expect(c.isComplete());
    try c.acceptToken(test_control.end);
    try expectAllowed(&c, &.{test_control.end_sampling});
    try c.acceptToken(test_control.end_sampling);
    try expectAllowed(&c, &.{});
    try std.testing.expect(!c.needsExactStep());
}

test "u32 mask crosses word boundaries and clears padding bits" {
    const allocator = std.testing.allocator;
    const tokens = try allocator.alloc(VocabIndex.Token, 65);
    defer allocator.free(tokens);
    for (tokens) |*token| token.* = .{ .bytes = "!" };
    tokens[32].bytes = "{}";
    tokens[64].bytes = "{}";
    var index = try VocabIndex.init(allocator, tokens, test_control);
    defer index.deinit();
    var c = (try index.start(allocator, .json_object)).?;
    defer c.deinit();
    var mask: [3]u32 = undefined;
    try c.computeMask(&mask);
    try std.testing.expectEqual([3]u32{ 0xfffffff3, 0xffffffff, 1 }, mask);
    try c.acceptToken(test_control.text);
    try c.computeMask(&mask);
    try std.testing.expectEqual([3]u32{ 0, 1, 1 }, mask);
    try std.testing.expectError(error.InvalidMaskSize, c.computeMask(mask[0..2]));
}

test "JSON grammar accepts split strings and exponent tokens and rejects malformed bytes" {
    const allocator = std.testing.allocator;
    var index = try testIndex(&.{
        "{\"a\":[true,false,null,-0.5", "E+",       "2,\"",            "\\uD83D",  "\\uDE00",
        "\xf0\x9f",                     "\x98\x80", "\\n\\\\\\\"\"]}", "\xed\xa0", "\xc0",
        "\xf5",                         "\\uDC00",  "\x01",
    });
    defer index.deinit();
    var c = (try index.start(allocator, .json_object)).?;
    defer c.deinit();
    for ([_]u32{ 0, 4, 5, 6 }) |id| try c.acceptToken(id);
    for ([_]u32{ 12, 13, 14, 15, 16 }) |id| try std.testing.expectError(error.DisallowedToken, c.acceptToken(id));
    for ([_]u32{ 7, 8, 9, 10, 11 }) |id| try c.acceptToken(id);
    try std.testing.expect(c.isComplete());
}

test "object properties prune key prefixes and require all required members" {
    const allocator = std.testing.allocator;
    const schema = try testFormat(
        \\{"type":"object","properties":{"key":{"type":"string","minLength":1,"maxLength":2,"enum":["😀","xy"]},
        \\"count":{"type":"integer"}},"required":["key","count"],"additionalProperties":false}
    );
    defer schema.deinit();
    var index = try testIndex(&.{
        "{\"", "k",     "q",        "ey\":\"", "x", "z",  "y",  "\\uD83D", "\\uD83C", "\\uDE00",
        "\"}", "\",\"", "count\":", "0.1",     "e", "1}", "0}", "0.1}",
    });
    defer index.deinit();
    var c = (try index.start(allocator, .{ .json_schema = schema.value })).?;
    defer c.deinit();
    try c.acceptToken(0);
    try c.acceptToken(4);
    try std.testing.expectError(error.DisallowedToken, c.acceptToken(6));
    for ([_]u32{ 5, 7 }) |id| try c.acceptToken(id);
    try expectAllowed(&c, &.{ 8, 11 });
    try std.testing.expectError(error.DisallowedToken, c.acceptToken(12));
    for ([_]u32{ 11, 13 }) |id| try c.acceptToken(id);
    try std.testing.expectError(error.DisallowedToken, c.acceptToken(14));
    for ([_]u32{ 15, 16, 17, 18 }) |id| try c.acceptToken(id);
    try std.testing.expectError(error.DisallowedToken, c.acceptToken(20));
    try c.acceptToken(19);
    try std.testing.expect(c.isComplete());
}

test "array lengths and pluggable additional properties constrain nested values" {
    const allocator = std.testing.allocator;
    const schema = try testFormat(
        \\{"type":"object","additionalProperties":{"type":"array","minItems":1,"maxItems":2,
        \\"items":{"type":["boolean","null"]}}}
    );
    defer schema.deinit();
    var index = try testIndex(&.{ "{\"x\":[", "]}", "1", "true", ",null", ",", "null", "}" });
    defer index.deinit();
    var c = (try index.start(allocator, .{ .json_schema = schema.value })).?;
    defer c.deinit();
    try c.acceptToken(0);
    try c.acceptToken(4);
    try expectAllowed(&c, &.{ 7, 10 });
    try c.acceptToken(7);
    try c.acceptToken(8);
    try expectAllowed(&c, &.{5});
    try c.acceptToken(5);
    try std.testing.expect(c.isComplete());
}

test "alternatives correlate object properties and oneOf excludes overlapping matches" {
    const allocator = std.testing.allocator;
    const schema = try testFormat(
        \\{"oneOf":[{"type":"object","properties":{"a":{"const":1},"b":{"const":2}}},
        \\{"type":"object","properties":{"a":{"const":2},"b":{"const":1}}}],
        \\"anyOf":[{"required":["a"]},{"required":["b"]}]}
    );
    defer schema.deinit();
    var index = try testIndex(&.{ "{\"a\":1,\"b\":", "1}", "2}", "{}", "{\"z\":true}", "{\"a\":1}" });
    defer index.deinit();
    var c = (try index.start(allocator, .{ .json_schema = schema.value })).?;
    defer c.deinit();
    try c.acceptToken(0);
    try expectAllowed(&c, &.{ 4, 9 });
    try c.acceptToken(4);
    try expectAllowed(&c, &.{6});
    try c.acceptToken(6);
    try std.testing.expect(c.isComplete());
}

test "JSON pointers support escaped local definitions and recursive item schemas" {
    const allocator = std.testing.allocator;
    const schema = try testFormat(
        \\{"$defs":{"a/b~c":{"anyOf":[{"const":null},{"type":"array","items":{"$ref":"#/$defs/a~1b~0c"}}]}},
        \\"$ref":"#/%24defs/a~1b~0c"}
    );
    defer schema.deinit();
    var index = try testIndex(&.{ "[[null],", "true", "null]", "null" });
    defer index.deinit();
    var c = (try index.start(allocator, .{ .json_schema = schema.value })).?;
    defer c.deinit();
    try c.acceptToken(0);
    try c.acceptToken(4);
    try std.testing.expectError(error.DisallowedToken, c.acceptToken(5));
    try c.acceptToken(6);
    try std.testing.expect(c.isComplete());
    const cycle = try testFormat("{\"definitions\":{\"same\":{\"$ref\":\"#\"}},\"$ref\":\"#/definitions/same\"}");
    defer cycle.deinit();
    try std.testing.expectError(error.NonProductiveSchemaReference, index.start(allocator, .{ .json_schema = cycle.value }));
}

test "structural constants compare object keys in any order and numbers exactly" {
    const allocator = std.testing.allocator;
    const schema = try testFormat(
        \\{"enum":[{"a":[9007199254740993,"x"],"b":true},1e999999999999999999999999999999999999999]}
    );
    defer schema.deinit();
    var index = try testIndex(&.{
        "{\"b\":true,\"a\":[9007199254740993.0,\"x\"]}",
        "{\"a\":[9007199254740992,\"x\"],\"b\":true}",
        "10e999999999999999999999999999999999999998",
        "1e1000000000000000000000000000000000000000",
    });
    defer index.deinit();
    var c = (try index.start(allocator, .{ .json_schema = schema.value })).?;
    defer c.deinit();
    try c.acceptToken(0);
    try std.testing.expectError(error.DisallowedToken, c.acceptToken(5));
    try c.acceptToken(4);
    try std.testing.expect(c.isComplete());
    var number = (try index.start(allocator, .{ .json_schema = schema.value })).?;
    defer number.deinit();
    try number.acceptToken(0);
    try number.acceptToken(7);
    try std.testing.expect(!number.isComplete());
    try std.testing.expectError(error.DisallowedToken, number.acceptToken(1));
    var equal = (try index.start(allocator, .{ .json_schema = schema.value })).?;
    defer equal.deinit();
    try equal.acceptToken(0);
    try equal.acceptToken(6);
    try std.testing.expect(equal.isComplete());
}

test "integer values can finish with exponent notation only when integral" {
    const allocator = std.testing.allocator;
    const schema = try testFormat("{\"type\":\"integer\"}");
    defer schema.deinit();
    var index = try testIndex(&.{ "1.5", " ", "e+", "1", "0", "e-" });
    defer index.deinit();
    var c = (try index.start(allocator, .{ .json_schema = schema.value })).?;
    defer c.deinit();
    try c.acceptToken(0);
    try c.acceptToken(4);
    try std.testing.expect(!c.isComplete());
    try std.testing.expectError(error.DisallowedToken, c.acceptToken(5));
    try std.testing.expectError(error.DisallowedToken, c.acceptToken(9));
    try c.acceptToken(6);
    try c.acceptToken(7);
    try std.testing.expect(c.isComplete());
    try c.acceptToken(5);
    try c.acceptToken(1);
}

test "tokenizer index uses raw bytes and preserves only applicable control tokens" {
    const Fixture = struct {
        pub fn nVocab(_: @This()) usize {
            return 7;
        }

        pub fn tokenId(_: @This(), name: []const u8) ?u32 {
            return (std.StaticStringMap(u32).initComptime(.{
                .{ "<|content_text|>", 0 },               .{ "<|end_message|>", 1 },
                .{ "<|content_model_end_sampling|>", 2 }, .{ "<|content_invoke_tool_json|>", 3 },
            })).get(name);
        }

        pub fn tokenBytes(_: @This(), id: u32, render_special: bool) []const u8 {
            std.debug.assert(!render_special);
            return switch (id) {
                4, 5 => "{}",
                6 => " ",
                else => "",
            };
        }

        pub fn isSpecial(_: @This(), id: u32) bool {
            return id < 4 or id == 5;
        }
    };
    const a = std.testing.allocator;
    var index = try VocabIndex.fromTokenizer(a, Fixture{});
    defer index.deinit();
    var c = (try index.start(a, .json_object)).?;
    defer c.deinit();
    try c.acceptToken(0);
    try expectAllowed(&c, &.{ 4, 6 });
}

test "standalone string length counts Unicode scalars and owns the schema" {
    const a = std.testing.allocator;
    const schema = try testFormat("{\"type\":\"string\",\"minLength\":1.0,\"maxLength\":1e0}");
    var index = try testIndex(&.{ "\"", "\"x", "\xf0\x9f", "\x98\x80", "a", "\\u0061" });
    defer index.deinit();
    var c = (try index.start(a, .{ .json_schema = schema.value })).?;
    schema.deinit();
    defer c.deinit();
    try c.acceptToken(0);
    try c.acceptToken(4);
    try std.testing.expectError(error.DisallowedToken, c.acceptToken(4));
    try c.acceptToken(6);
    try c.acceptToken(7);
    try expectAllowed(&c, &.{4});
    try c.acceptToken(4);
    try std.testing.expect(c.isComplete());
}
