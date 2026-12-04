const std = @import("std");
const core = @import("core");
const ink = @import("engine");
const protocol = @import("protocol.zig");
const structured = @import("structured.zig");
const Io = std.Io;
const HttpRequest = std.http.Server.Request;
const Allocator = std.mem.Allocator;
const eql = std.mem.eql;

pub const Defaults = struct {
    temperature: f32 = 0.8,
    top_p: f32 = 0.95,
    top_k: i32 = 40,
    min_p: f32 = 0.05,
    repeat_penalty: f32 = 1,
    repeat_last_n: i32 = 64,
};

pub const Options = struct {
    model_path: []const u8,
    host: []const u8 = "127.0.0.1",
    port: u16 = 8080,
    api_key: ?[]const u8 = null,
    insecure_no_auth: bool = false,
    cors: bool = false,
    silent: bool = false,
    model_id: []const u8 = "inkling-2-mini",
    reasoning_budget: ?usize = null,
    loop_guard: bool = true,
    defaults: Defaults = .{},
};

pub const Auth = protocol.Auth;

const Failure = struct { status: protocol.Status, message: []const u8 };
const Reply = union(enum) {
    start,
    chunk: []u8,
    final: []u8,
    failure: Failure,

    fn deinit(self: Reply, allocator: Allocator) void {
        switch (self) {
            .chunk, .final => |bytes| allocator.free(bytes),
            else => {},
        }
    }
};

const Job = struct {
    request: *protocol.Request,
    meta: protocol.Meta,
    serial: usize,
    replies: Io.Queue(Reply),
    cancelled: std.atomic.Value(bool) = .init(false),

    fn send(self: *Job, state: *const State, reply: Reply) !void {
        errdefer reply.deinit(state.allocator);
        if (self.cancelled.load(.acquire)) return error.ClientDisconnected;
        if (try self.replies.putUncancelable(state.io, &.{reply}, 0) == 0) {
            self.cancelled.store(true, .release);
            return error.ClientTooSlow;
        }
    }
};

const State = struct {
    allocator: Allocator,
    io: Io,
    options: Options,
    auth: Auth,
    context: usize,
    created: u64,
    parse_options: protocol.RequestOptions,
    jobs: Io.Queue(*Job),
    running: std.atomic.Value(bool) = .init(false),
    serial: std.atomic.Value(usize) = .init(0),

    const cors_headers = [_]std.http.Header{
        .{ .name = "access-control-allow-origin", .value = "*" },
        .{ .name = "access-control-allow-methods", .value = "GET, HEAD, POST, OPTIONS" },
        .{ .name = "access-control-allow-headers", .value = "authorization, content-type" },
    };

    fn respond(self: *const State, req: *HttpRequest, status: std.http.Status, bytes: []const u8, extra: ?std.http.Header) !void {
        var headers: [5]std.http.Header = undefined;
        var n: usize = 0;
        if (self.options.cors) {
            @memcpy(headers[0..cors_headers.len], &cors_headers);
            n += cors_headers.len;
        }
        if (status != .no_content) {
            headers[n] = .{ .name = "content-type", .value = "application/json" };
            n += 1;
        }
        if (extra) |header| {
            headers[n] = header;
            n += 1;
        }
        req.head.expect = null;
        try req.respond(bytes, .{ .status = status, .keep_alive = false, .extra_headers = headers[0..n] });
    }

    fn reject(self: *const State, req: *HttpRequest, status: protocol.Status, message: []const u8, extra: ?std.http.Header) !void {
        var out: Io.Writer.Allocating = .init(self.allocator);
        defer out.deinit();
        try protocol.writeError(&out.writer, message);
        try self.respond(req, @fromBackingInt(@intCast(@backingInt(status))), out.written(), extra);
    }

    fn connection(self: *State, stream: Io.net.Stream) void {
        defer stream.close(self.io);
        var in_buf: [16 * 1024]u8 = undefined;
        var out_buf: [4096]u8 = undefined;
        var in = stream.reader(self.io, &in_buf);
        var out = stream.writer(self.io, &out_buf);
        var http = std.http.Server.init(&in.interface, &out.interface);
        var req = http.receiveHead() catch return;
        self.route(&req) catch {};
    }

    fn route(self: *State, req: *HttpRequest) !void {
        const target = req.head.target;
        const path = target[0 .. std.mem.findScalar(u8, target, '?') orelse target.len];
        if (req.head.method == .OPTIONS and self.options.cors) return self.respond(req, .no_content, "", null);

        var values: [3][2][]const u8 = undefined;
        var counts: [3]usize = @splat(0);
        var it = req.iterateHeaders();
        while (it.next()) |header| {
            for ([_][]const u8{ "host", "authorization", "content-type" }, &values, &counts) |name, *headers, *count| {
                if (std.ascii.eqlIgnoreCase(header.name, name) and count.* < headers.len) {
                    headers[count.*] = header.value;
                    count.* += 1;
                }
            }
        }
        const auth = self.auth.authorize(path, values[0][0..counts[0]], values[1][0..counts[1]]);
        if (auth != .ok) return self.reject(req, auth, if (auth == .unauthorized) "Invalid or missing bearer token" else "Invalid Host header", if (auth == .unauthorized) .{ .name = "www-authenticate", .value = "Bearer" } else null);

        const health = eql(u8, path, "/health");
        if (health or eql(u8, path, "/v1/models")) {
            if (req.head.method != .GET and req.head.method != .HEAD)
                return self.reject(req, .method_not_allowed, "Method not allowed", .{ .name = "allow", .value = "GET, HEAD" });
            var out: Io.Writer.Allocating = .init(self.allocator);
            defer out.deinit();
            const status = if (health) try protocol.writeHealth(&out.writer, self.running.load(.acquire)) else status: {
                try protocol.writeModels(&out.writer, self.options.model_id, self.created, self.context);
                break :status protocol.Status.ok;
            };
            return self.respond(req, @fromBackingInt(@intCast(@backingInt(status))), out.written(), null);
        }
        const endpoint: protocol.Endpoint = if (eql(u8, path, "/v1/chat/completions")) .chat else if (eql(u8, path, "/v1/completions")) .completion else return self.reject(req, .not_found, "Route not found", null);
        if (req.head.method != .POST) return self.reject(req, .method_not_allowed, "Method not allowed", .{ .name = "allow", .value = "POST" });
        const limit = protocol.bodyLimit(self.context);
        if ((req.head.content_length orelse 0) > limit)
            return self.reject(req, .payload_too_large, "Request body too large", null);
        if (!protocol.isJsonContentType(values[2][0..counts[2]]) or req.head.transfer_compression != .identity)
            return self.reject(req, .unsupported_media_type, "Expected uncompressed application/json", null);
        if (req.head.expect) |expect| if (!eql(u8, expect, "100-continue")) return self.respond(req, .expectation_failed, "", null);

        var buf: [4096]u8 = undefined;
        const body = (try req.readerExpectContinue(&buf)).allocRemaining(self.allocator, .limited(limit +| 1)) catch |err| return switch (err) {
            error.StreamTooLong => self.reject(req, .payload_too_large, "Request body too large", null),
            error.ReadFailed => self.reject(req, .bad_request, "Could not read request body", null),
            else => err,
        };
        defer self.allocator.free(body);
        if (body.len > limit) return self.reject(req, .payload_too_large, "Request body too large", null);

        var parsed = protocol.parseRequest(self.allocator, body, endpoint, self.parse_options) catch |err|
            return self.reject(req, if (err == error.OutOfMemory) .service_unavailable else .bad_request, @errorName(err), null);
        defer parsed.deinit();
        try self.generate(req, &parsed, endpoint);
    }

    fn generate(self: *State, req: *HttpRequest, parsed: *protocol.Request, endpoint: protocol.Endpoint) !void {
        const serial = self.serial.fetchAdd(1, .monotonic) + 1;
        var id_buf: [64]u8 = undefined;
        const id = try std.fmt.bufPrint(&id_buf, "{s}-{d}", .{ if (endpoint == .chat) "chatcmpl" else "cmpl", serial });
        var replies: [128]Reply = undefined;
        var job: Job = .{
            .request = parsed,
            .meta = .{ .id = id, .model = self.options.model_id, .created = timestamp(self.io) },
            .serial = serial,
            .replies = .init(&replies),
        };
        const queued = self.jobs.put(self.io, &.{&job}, 0) catch |err| switch (err) {
            error.Closed => return self.reject(req, .service_unavailable, "GPU worker is not running", null),
            error.Canceled => return error.Canceled,
        };
        if (queued == 0) return self.reject(req, .too_many_requests, "GPU queue is full", null);
        defer {
            job.cancelled.store(true, .release);
            while (job.replies.getOneUncancelable(self.io)) |reply| reply.deinit(self.allocator) else |_| {}
        }

        const first = job.replies.getOne(self.io) catch |err| switch (err) {
            error.Closed => return self.reject(req, .service_unavailable, "GPU worker stopped", null),
            error.Canceled => return error.Canceled,
        };
        defer first.deinit(self.allocator);
        switch (first) {
            .failure => |err| try self.reject(req, err.status, err.message, null),
            .final => |bytes| try self.respond(req, .ok, bytes, null),
            .start => try self.sendStream(req, &job, endpoint),
            .chunk => unreachable,
        }
    }

    fn sendStream(self: *State, req: *HttpRequest, job: *Job, endpoint: protocol.Endpoint) !void {
        const sse_headers = [_]std.http.Header{
            .{ .name = "content-type", .value = "text/event-stream" },
            .{ .name = "cache-control", .value = "no-cache" },
        };
        var buf: [4096]u8 = undefined;
        var response = try req.respondStreaming(&buf, .{ .respond_options = .{
            .keep_alive = false,
            .extra_headers = if (self.options.cors) &(cors_headers ++ sse_headers) else &sse_headers,
        } });
        const sse: protocol.Sse = .{ .meta = job.meta, .endpoint = endpoint, .include_usage = job.request.include_usage };
        try sse.start(&response.writer);
        try response.flush();
        while (job.replies.getOne(self.io)) |reply| {
            defer reply.deinit(self.allocator);
            switch (reply) {
                .chunk => |bytes| try response.writer.writeAll(bytes),
                .final => |bytes| {
                    try response.writer.writeAll(bytes);
                    return response.end();
                },
                .failure => |err| {
                    try protocol.Sse.failure(&response.writer, err.message);
                    return response.end();
                },
                .start => unreachable,
            }
            try response.flush();
        } else |err| return err;
    }
};

fn timestamp(io: Io) u64 {
    return @intCast(@max(0, Io.Clock.real.now(io).toSeconds()));
}

const Run = struct {
    worker: *const Worker,
    job: *Job,
    allocator: Allocator,
    prompt: std.ArrayList(u32) = .empty,
    images: []ink.ImagePlacement = &.{},
    parser: ?core.chat.Parser = null,
    constraint: ?structured.Constrained = null,
    guard: ?protocol.LoopGuard = null,
    budget: protocol.ReasoningBudget = .{},
    action: protocol.ReasoningBudget.Action = .continue_generation,
    finish: ?protocol.Finish = null,
    pending: std.ArrayList(u8) = .empty,
    held: std.ArrayList(u8) = .empty,
    content: std.ArrayList(u8) = .empty,
    reasoning: std.ArrayList(u8) = .empty,
    tools: std.ArrayList(protocol.ToolCall) = .empty,
    tool_count: usize = 0,
    usage: protocol.Usage = .{ .prompt_tokens = 0, .completion_tokens = 0 },
    cache: ink.ram_cache.Telemetry = .{},
    sse: protocol.Sse,
    sampling: ink.Sampling,
    max_new: usize = 0,
    started: Io.Timestamp,

    fn init(worker: *Worker, job: *Job) !Run {
        const state = worker.state;
        const allocator = job.request.arena.allocator();
        const request = job.request;
        const endpoint: protocol.Endpoint = request.input;
        const d = state.options.defaults;
        var run: Run = .{
            .worker = worker,
            .job = job,
            .allocator = allocator,
            .sse = .{ .meta = job.meta, .endpoint = endpoint, .include_usage = request.include_usage },
            .sampling = request.sampling.apply(ink.Sampling{
                .temperature = d.temperature,
                .top_p = d.top_p,
                .top_k = d.top_k,
                .min_p = d.min_p,
                .repeat_penalty = d.repeat_penalty,
                .last_n = d.repeat_last_n,
            }, @intCast(job.serial)),
            .started = .now(state.io, .awake),
        };
        errdefer run.deinit();
        const tok = worker.tok;
        const pad = state.parse_options.image_pad;
        switch (request.input) {
            .completion => |prompt| {
                const ids = switch (prompt) {
                    .tokens => |ids| ids,
                    .text => |str| try tok.encode(allocator, str, true),
                };
                if (pad) |id| if (std.mem.findScalar(u32, ids, id) != null) return error.UnexpectedImagePlaceholder;
                try run.prompt.appendSlice(allocator, ids);
            },
            .chat => |chat| {
                run.parser = try core.chat.Parser.init(state.allocator, tok);
                run.budget.limit = chat.reasoning_budget;
                try protocol.ReasoningBudget.validateForceIds(chat.reasoning_budget, worker.force_ids);
                run.constraint = try worker.vocab.start(state.allocator, chat.response_format);
                var rendered = try core.chat.renderPrompt(allocator, chat.messages, chat.tools, .{ .float = chat.reasoning_effort });
                defer rendered.deinit(allocator);
                const ids = try tok.encodePrompt(allocator, rendered.text, rendered.user);
                if ((if (pad) |id| std.mem.countScalar(u32, ids, id) else 0) != chat.images.len)
                    return error.InvalidImagePlaceholders;
                const places = try allocator.alloc(ink.ImagePlacement, chat.images.len);
                for (ids) |id| {
                    if (pad != null and id == pad.?) {
                        if (job.cancelled.load(.acquire)) return error.ClientDisconnected;
                        var image = try ink.Image.decode(state.allocator, chat.images[run.images.len]);
                        defer image.deinit(state.allocator);
                        const vision = worker.engine.vision().?;
                        const rows = vision.nTokens(image.width, image.height);
                        if (run.prompt.items.len + rows >= state.context) return error.ContextExceeded;
                        const pos = run.prompt.items.len;
                        try run.prompt.appendNTimes(allocator, ink.EMBED_TOKEN_BASE, rows);
                        const embed = try worker.imageEmbedding(&image, job.serial);
                        places[run.images.len] = .{ .pos = pos, .embed = .{
                            .n = embed.n,
                            .data = try allocator.dupe(f32, embed.data),
                            .hash = embed.hash,
                            .allocator = allocator,
                        } };
                        run.images = places[0 .. run.images.len + 1];
                    } else try run.prompt.append(allocator, id);
                }
                if (state.options.loop_guard and worker.force_ids != null)
                    run.guard = try protocol.LoopGuard.init(state.allocator, tok, run.prompt.items);
            },
        }
        run.usage.prompt_tokens = run.prompt.items.len;
        run.max_new = try request.maxNewTokens(run.prompt.items.len, state.context);
        try run.prompt.ensureUnusedCapacity(allocator, run.max_new);
        return run;
    }

    fn deinit(self: *Run) void {
        if (self.parser) |*parser| parser.deinit();
        if (self.constraint) |*constraint| constraint.deinit();
        if (self.guard) |*guard| guard.deinit();
    }

    fn mask(ctx: ?*anyopaque, words: []u32) anyerror!bool {
        const self: *Run = @ptrCast(@alignCast(ctx.?));
        if (self.constraint) |*constraint| {
            try constraint.computeMask(words);
            return true;
        }
        return false;
    }

    fn exact(ctx: ?*anyopaque) bool {
        const self: *const Run = @ptrCast(@alignCast(ctx.?));
        return self.budget.needsExactStep() or if (self.constraint) |*constraint| constraint.needsExactStep() else false;
    }

    fn token(ctx: ?*anyopaque, id: u32) anyerror!bool {
        const self: *Run = @ptrCast(@alignCast(ctx.?));
        if (self.job.cancelled.load(.acquire)) return false;
        try self.consume(id);
        return self.finish == null and self.action == .continue_generation and self.usage.completion_tokens < self.max_new;
    }

    fn consume(self: *Run, id: u32) !void {
        self.prompt.appendAssumeCapacity(id);
        self.usage.completion_tokens += 1;
        if (self.constraint) |*constraint| try constraint.acceptToken(id);
        const tok = self.worker.tok;
        if (self.parser) |*parser| {
            const was_thinking = parser.inThinking();
            var events = try parser.push(tok, id);
            defer events.deinit(self.worker.state.allocator);
            const looped = if (was_thinking and parser.inThinking()) if (self.guard) |*guard| try guard.push(tok, id) else false else false;
            for (events.slice()) |event| {
                switch (event) {
                    .content => |str| try self.text(str),
                    .reasoning => |str| try self.emit(.{ .reasoning = str }),
                    .tool_call => |call| try self.tool(call.name, call.arguments),
                    .end => self.finish = if (self.tool_count != 0) .tool_calls else .stop,
                }
                if (self.finish != null) return;
            }
            self.action = self.budget.observe(parser.inThinking(), looped);
            if (self.action == .length) self.finish = .length;
        } else if (id == self.worker.eos) {
            self.finish = .stop;
        } else {
            try self.pending.appendSlice(self.allocator, tok.tokenBytes(id, true));
            var end: usize = 0;
            while (end < self.pending.items.len) {
                switch (core.utf8Chunk(self.pending.items[end..])) {
                    .valid, .invalid => |n| end += n,
                    .incomplete => break,
                }
            }
            if (end == 0) return;
            const a = self.worker.state.allocator;
            const str = try core.utf8Lossy(a, self.pending.items[0..end]);
            defer a.free(str);
            try self.text(str);
            const tail = self.pending.items[end..];
            std.mem.copyForwards(u8, self.pending.items[0..tail.len], tail);
            self.pending.shrinkRetainingCapacity(tail.len);
        }
    }

    fn forceClose(self: *Run) !bool {
        if (self.action != .force_close or self.finish != null) return false;
        const ids = &(self.worker.force_ids orelse return error.MissingReasoningControlTokens);
        const forced = self.budget.forceClose(ids, self.prompt.items.len, self.worker.state.context, self.max_new, self.usage.completion_tokens);
        self.action = .continue_generation;
        for (forced) |id| try self.consume(id);
        return forced.len == ids.len and self.usage.completion_tokens < self.max_new and self.finish == null;
    }

    fn text(self: *Run, str: []const u8) !void {
        const stops = self.job.request.stop;
        if (stops.len == 0) return self.emit(.{ .content = str });
        try self.held.appendSlice(self.allocator, str);
        const bytes = self.held.items;
        var hit = bytes.len;
        var keep: usize = 0;
        for (stops) |stop| {
            if (std.mem.find(u8, bytes, stop)) |pos| hit = @min(hit, pos);
            var n = @min(stop.len - 1, bytes.len);
            while (n > keep) : (n -= 1) {
                if (std.mem.endsWith(u8, bytes, stop[0..n])) {
                    keep = n;
                    break;
                }
            }
        }
        if (hit != bytes.len) {
            try self.emit(.{ .content = bytes[0..hit] });
            self.held.clearRetainingCapacity();
            self.finish = .stop;
        } else {
            try self.emit(.{ .content = bytes[0 .. bytes.len - keep] });
            std.mem.copyForwards(u8, bytes[0..keep], bytes[bytes.len - keep ..]);
            self.held.shrinkRetainingCapacity(keep);
        }
    }

    fn tool(self: *Run, name: []const u8, arguments: []const u8) !void {
        var buf: [96]u8 = undefined;
        const id = try std.fmt.bufPrint(&buf, "call_{d}_{d}", .{ self.job.serial, self.tool_count });
        self.tool_count += 1;
        const call: protocol.ToolCall = .{ .id = id, .function = .{ .name = name, .arguments = arguments } };
        try self.emit(.{ .tool = call });
    }

    fn emit(self: *Run, event: union(enum) { content: []const u8, reasoning: []const u8, tool: protocol.ToolCall }) !void {
        switch (event) {
            .content, .reasoning => |str| if (str.len == 0) return,
            .tool => {},
        }
        if (self.job.request.stream) {
            const state = self.worker.state;
            var out: Io.Writer.Allocating = .init(state.allocator);
            defer out.deinit();
            switch (event) {
                .content => |str| try self.sse.content(&out.writer, str),
                .reasoning => |str| try self.sse.reasoning(&out.writer, str),
                .tool => |call| try self.sse.toolCall(&out.writer, call),
            }
            try self.job.send(state, .{ .chunk = try out.toOwnedSlice() });
        } else switch (event) {
            .content => |str| try self.content.appendSlice(self.allocator, str),
            .reasoning => |str| try self.reasoning.appendSlice(self.allocator, str),
            .tool => |call| try self.tools.append(self.allocator, .{ .id = try self.allocator.dupe(u8, call.id), .function = .{
                .name = try self.allocator.dupe(u8, call.function.name),
                .arguments = try self.allocator.dupe(u8, call.function.arguments),
            } }),
        }
    }

    fn recordCache(self: *Run, telemetry: ink.ram_cache.Telemetry, continuing: bool) void {
        if (!continuing) {
            self.usage.cached_tokens = telemetry.cached_tokens;
            self.cache = telemetry;
            return;
        }
        self.cache.restore_bytes += telemetry.restore_bytes;
        self.cache.restore_ns += telemetry.restore_ns;
        self.cache.save_bytes += telemetry.save_bytes;
        self.cache.save_ns += telemetry.save_ns;
        self.cache.evicted += telemetry.evicted;
        self.cache.pool_bytes = telemetry.pool_bytes;
    }

    fn report(self: *Run) !void {
        const state = self.worker.state;
        try self.emit(.{ .content = self.held.items });
        const finish = self.finish orelse .length;
        var out: Io.Writer.Allocating = .init(state.allocator);
        defer out.deinit();
        if (self.job.request.stream) {
            try self.sse.finish(&out.writer, finish, self.usage);
        } else switch (self.job.request.input) {
            .chat => try protocol.writeChatCompletion(&out.writer, self.job.meta, .{
                .content = self.content.items,
                .reasoning_content = self.reasoning.items,
                .tool_calls = self.tools.items,
            }, finish, self.usage),
            .completion => try protocol.writeTextCompletion(&out.writer, self.job.meta, self.content.items, finish, self.usage),
        }
        try self.job.send(state, .{ .final = try out.toOwnedSlice() });
        if (!state.options.silent) {
            const cache = self.cache;
            const pool_bytes = if (self.worker.engine.ram_cache) |*pool| pool.bytes else cache.pool_bytes;
            var suffix: [256]u8 = undefined;
            const details = if (pool_bytes != 0 or cache.save_bytes != 0 or cache.restore_bytes != 0)
                std.fmt.bufPrint(&suffix, " | cache={s} anchor={s} restore_mib={d:.2} restore_ms={d:.2} save_mib={d:.2} save_ms={d:.2} pool_mib={d:.2} evicted={d}", .{
                    @tagName(cache.source),                                   if (cache.anchor) |anchor| @tagName(anchor) else "none",
                    @as(f64, @floatFromInt(cache.restore_bytes)) / (1 << 20), @as(f64, @floatFromInt(cache.restore_ns)) / std.time.ns_per_ms,
                    @as(f64, @floatFromInt(cache.save_bytes)) / (1 << 20),    @as(f64, @floatFromInt(cache.save_ns)) / std.time.ns_per_ms,
                    @as(f64, @floatFromInt(pool_bytes)) / (1 << 20),          cache.evicted,
                }) catch unreachable
            else
                "";
            std.log.info("request {d} {s}: {d} prompt ({d} cached), {d} output, {s} in {d:.2} s{s}", .{
                self.job.serial,                                                                                          @tagName(self.sse.endpoint), self.usage.prompt_tokens, self.usage.cached_tokens, self.usage.completion_tokens, @tagName(finish),
                @as(f64, @floatFromInt(self.started.durationTo(.now(state.io, .awake)).nanoseconds)) / std.time.ns_per_s, details,
            });
        }
    }
};

const Worker = struct {
    state: *State,
    engine: *ink.Engine,
    tok: *const core.Tokenizer,
    vocab: *const structured.VocabIndex,
    force_ids: ?[3]u32,
    eos: u32,
    ready: Io.Event = .unset,
    image_cache: std.ArrayList(ink.ImageEmbed) = .empty,
    image_cache_bytes: usize = 0,

    fn imageEmbedding(self: *Worker, image: *const ink.Image, serial: usize) !*const ink.ImageEmbed {
        const hash = image.hash();
        for (self.image_cache.items, 0..) |embed, i| {
            if (embed.hash != hash) continue;
            self.image_cache.appendAssumeCapacity(self.image_cache.orderedRemove(i));
            if (!self.state.options.silent) std.log.info("request {d}: image embedding cache hit", .{serial});
            return &self.image_cache.items[self.image_cache.items.len - 1];
        }
        try self.image_cache.ensureUnusedCapacity(self.state.allocator, 1);
        const embed = try self.engine.encodeImage(image);
        self.image_cache_bytes += embed.data.len * @sizeOf(f32);
        while (self.image_cache_bytes > 512 << 20 and self.image_cache.items.len != 0) {
            var oldest = self.image_cache.orderedRemove(0);
            self.image_cache_bytes -= oldest.data.len * @sizeOf(f32);
            oldest.deinit();
        }
        self.image_cache.appendAssumeCapacity(embed);
        return &self.image_cache.items[self.image_cache.items.len - 1];
    }

    fn fail(self: *const Worker, job: *Job, status: protocol.Status, err: anyerror) void {
        if (!job.cancelled.load(.acquire) and !self.state.options.silent)
            std.log.warn("request {d}: {s}", .{ job.serial, @errorName(err) });
        job.send(self.state, .{ .failure = .{ .status = status, .message = @errorName(err) } }) catch {};
    }

    fn prepare(self: *Worker, job: *Job) ?Run {
        if (job.cancelled.load(.acquire)) {
            job.replies.close(self.state.io);
            return null;
        }
        var run = Run.init(self, job) catch |err| {
            self.fail(job, if (err == error.OutOfMemory) .service_unavailable else .bad_request, err);
            job.replies.close(self.state.io);
            return null;
        };
        if (job.request.stream) job.send(self.state, .start) catch {
            run.deinit();
            job.replies.close(self.state.io);
            return null;
        };
        return run;
    }

    fn finish(self: *const Worker, run: *Run, failure: ?anyerror) void {
        const job = run.job;
        defer job.replies.close(self.state.io);
        defer run.deinit();
        if (job.cancelled.load(.acquire)) return;
        if (failure) |err| return self.fail(job, .internal_server_error, err);
        run.report() catch |err| self.fail(job, .internal_server_error, err);
    }

    fn single(self: *const Worker, run: *Run) !void {
        self.engine.setStreamScope(0, 0);
        while (!run.job.cancelled.load(.acquire)) {
            const continuing = run.budget.forced_once;
            const generated, _ = try self.engine.generateMmSteered(run.prompt.items, run.images, &run.sampling, run.max_new - run.usage.completion_tokens, .{
                .ctx = run,
                .mask = if (run.constraint != null) Run.mask else null,
                .exact = if (run.budget.limit != null or run.constraint != null) Run.exact else null,
                .continuing = continuing,
            }, run, Run.token);
            run.recordCache(self.engine.last_cache_telemetry, continuing);
            self.engine.gpu.allocator.free(generated);
            if (!try run.forceClose()) break;
        }
    }

    fn assign(self: *Worker, slots: []?Run, job: *Job) void {
        var run = self.prepare(job) orelse return;
        var idle: [ink.MAX_STREAMS]usize = undefined;
        var count: usize = 0;
        for (slots, 0..) |slot, idx| {
            if (slot != null) continue;
            idle[count] = idx;
            count += 1;
        }
        const query: ink.ram_cache.Query = .{ .head = run.prompt.items[0 .. run.prompt.items.len - 1], .images = run.images, .draft = .none };
        const idx = self.engine.planReuse(idle[0..count], query).slot;
        self.engine.setStreamScope(idx, query.scope);
        _ = self.engine.parBegin(idx, run.prompt.items, run.images, &run.sampling, run.max_new, false) catch |err| return self.finish(&run, err);
        run.recordCache(self.engine.last_cache_telemetry, false);
        slots[idx] = run;
    }

    fn advance(self: *const Worker, idx: usize, run: *Run, id: u32) !bool {
        if (try Run.token(run, id)) return true;
        if (run.job.cancelled.load(.acquire)) return false;
        if (!try run.forceClose()) return false;
        _ = try self.engine.parBegin(idx, run.prompt.items, run.images, &run.sampling, run.max_new - run.usage.completion_tokens, true);
        run.recordCache(self.engine.last_cache_telemetry, true);
        return true;
    }

    fn parallel(self: *Worker, words: []u32) void {
        const io = self.state.io;
        var runs: [ink.MAX_STREAMS]?Run = @splat(null);
        const slots = runs[0..self.engine.nStreams()];
        while (true) {
            var available: usize = 0;
            for (slots) |slot| available += @intFromBool(slot == null);
            if (available == slots.len) {
                self.assign(slots, self.state.jobs.getOneUncancelable(io) catch return);
                available -= 1;
            }
            for (0..available) |_| {
                var incoming: [1]*Job = undefined;
                if ((self.state.jobs.getUncancelable(io, &incoming, 0) catch 0) == 0) break;
                self.assign(slots, incoming[0]);
            }
            var order: [ink.MAX_STREAMS]usize = undefined;
            var count: usize = 0;
            for (slots, 0..) |*slot, idx| if (slot.*) |*run| {
                if (run.job.cancelled.load(.acquire) or self.engine.parRoom(idx) == 0) {
                    self.finish(run, null);
                    slot.* = null;
                    continue;
                }
                const masked = Run.mask(run, words) catch |err| {
                    self.finish(run, err);
                    slot.* = null;
                    continue;
                };
                self.engine.parMask(idx, if (masked) words else null) catch |err| {
                    self.finish(run, err);
                    slot.* = null;
                    continue;
                };
                order[count] = idx;
                count += 1;
            };
            if (count == 0) continue;
            var ids: [ink.MAX_STREAMS]u32 = undefined;
            self.engine.parStep(order[0..count], ids[0..count]) catch |err| {
                for (order[0..count]) |idx| {
                    self.finish(&slots[idx].?, err);
                    slots[idx] = null;
                }
                continue;
            };
            for (order[0..count], ids[0..count]) |idx, id| {
                const run = &slots[idx].?;
                if (self.advance(idx, run, id)) |more| {
                    if (more) continue;
                    self.finish(run, null);
                } else |err| self.finish(run, err);
                slots[idx] = null;
            }
        }
    }

    fn work(self: *Worker, words: []u32) void {
        const io = self.state.io;
        self.engine.gpu.bind() catch {
            self.ready.set(io);
            return;
        };
        self.state.running.store(true, .release);
        defer self.state.running.store(false, .release);
        defer {
            for (self.image_cache.items) |*embed| embed.deinit();
            self.image_cache.deinit(self.state.allocator);
        }
        self.ready.set(io);
        if (self.engine.nStreams() > 1) return self.parallel(words);
        while (self.state.jobs.getOneUncancelable(io)) |job| {
            var request = self.prepare(job) orelse continue;
            if (self.single(&request)) |_| self.finish(&request, null) else |err| self.finish(&request, err);
        } else |_| {}
    }
};

fn acceptConnections(state: *State, listener: *Io.net.Server) Io.Cancelable!void {
    while (true) {
        const stream = listener.accept(state.io) catch |err| switch (err) {
            error.ConnectionAborted, error.ProtocolFailure => continue,
            error.Canceled => return error.Canceled,
            else => {
                std.log.warn("HTTP accept: {s}", .{@errorName(err)});
                return;
            },
        };
        state.connection(stream);
    }
}

pub fn serve(allocator: Allocator, io: Io, engine: *ink.Engine, options: Options) !void {
    const auth = try Auth.init(options.host, options.api_key, options.insecure_no_auth);
    const host = std.mem.trim(u8, options.host, "[]");
    const address = if (std.ascii.eqlIgnoreCase(host, "localhost")) Io.net.IpAddress{ .ip4 = .loopback(options.port) } else try Io.net.IpAddress.resolve(io, host, options.port);
    var listener = try address.listen(io, .{ .reuse_address = true });
    defer listener.deinit(io);
    var tokenizer = tokenizer: {
        var model = try ink.Model.open(allocator, io, options.model_path);
        defer model.deinit(io);
        break :tokenizer try core.Tokenizer.fromGguf(allocator, &model.gguf);
    };
    defer tokenizer.deinit();
    var vocab = try structured.VocabIndex.fromTokenizer(allocator, &tokenizer);
    defer vocab.deinit();
    var parser = try core.chat.Parser.init(allocator, &tokenizer);
    defer parser.deinit();
    var jobs: [32]*Job = undefined;
    var state: State = .{
        .allocator = allocator,
        .io = io,
        .options = options,
        .auth = auth,
        .context = engine.n_ctx,
        .created = timestamp(io),
        .parse_options = .{
            .vocab_size = tokenizer.nVocab(),
            .image_pad = tokenizer.tokenId("<|unused_200054|>"),
            .has_vision = engine.vision() != null,
            .reasoning_budget = options.reasoning_budget,
        },
        .jobs = .init(&jobs),
    };
    var worker: Worker = .{
        .state = &state,
        .engine = engine,
        .tok = &tokenizer,
        .vocab = &vocab,
        .force_ids = .{ parser.ids.end, parser.ids.model, parser.ids.text },
        .eos = parser.ids.stop,
    };
    const words = try allocator.alloc(u32, engine.maskWords());
    defer allocator.free(words);
    const thread = try std.Thread.spawn(.{}, Worker.work, .{ &worker, words });
    defer {
        state.jobs.close(io);
        thread.join();
    }
    try worker.ready.wait(io);
    if (!state.running.load(.acquire)) return error.GpuWorkerNotRunning;

    var connections: Io.Group = .init;
    defer connections.cancel(io);
    for (0..@max(8, engine.nStreams() * 2)) |_| try connections.concurrent(io, acceptConnections, .{ &state, &listener });
    if (!options.silent) std.log.info("listening on {f} ({d} streams, {d} context)", .{ listener.socket.address, engine.nStreams(), engine.n_ctx });
    try connections.await(io);
}

test "loopback HTTP routes, auth, CORS and body limits without CUDA" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    const address: Io.net.IpAddress = .{ .ip4 = .loopback(0) };
    var listener = try address.listen(io, .{});
    defer listener.deinit(io);
    var jobs: [1]*Job = undefined;
    var state: State = .{
        .allocator = a,
        .io = io,
        .options = .{ .cors = true, .model_id = "offline", .model_path = "" },
        .auth = try Auth.init("127.0.0.1", "loopback-example", false),
        .context = 128,
        .created = 0,
        .parse_options = .{ .vocab_size = 1 },
        .jobs = .init(&jobs),
        .running = .init(true),
    };
    var group: Io.Group = .init;
    defer group.cancel(io);
    try group.concurrent(io, acceptConnections, .{ &state, &listener });
    const cases = .{
        .{ "GET /health", "", "200", "{\"status\":\"ok\"}" },
        .{ "GET /v1/models", "", "401", "Invalid or missing bearer token" },
        .{ "HEAD /v1/models", "Authorization: Bearer loopback-example\r\n", "200", "" },
        .{ "GET /v1/models", "Authorization: Bearer loopback-example\r\n", "200", "\"id\":\"offline\"" },
        .{ "OPTIONS /v1/models", "", "204", "" },
        .{ "GET /absent", "Authorization: Bearer loopback-example\r\n", "404", "Route not found" },
        .{ "GET /v1/chat/completions", "Authorization: Bearer loopback-example\r\n", "405", "allow: POST" },
        .{ "POST /v1/completions", "Authorization: Bearer loopback-example\r\nContent-Length: 100000000\r\n", "413", "Request body too large" },
        .{ "POST /v1/completions", "Authorization: Bearer loopback-example\r\nContent-Type: text/plain\r\n", "415", "application/json" },
    };
    inline for (cases) |case| {
        const stream = try listener.socket.address.connect(io, .{ .mode = .stream });
        defer stream.close(io);
        var write_buf: [1024]u8 = undefined;
        var writer = stream.writer(io, &write_buf);
        try writer.interface.print("{s} HTTP/1.1\r\nHost: localhost\r\n{s}\r\n", .{ case[0], case[1] });
        try writer.interface.flush();
        var read_buf: [1024]u8 = undefined;
        var reader = stream.reader(io, &read_buf);
        const bytes = try reader.interface.allocRemaining(a, .limited(4096));
        defer a.free(bytes);
        try std.testing.expect(std.mem.startsWith(u8, bytes, "HTTP/1.1 " ++ case[2]));
        try std.testing.expect(std.mem.find(u8, bytes, "access-control-allow-origin: *") != null);
        try std.testing.expect(std.mem.find(u8, bytes, case[3]) != null);
        if (case[3].len == 0) try std.testing.expect(std.mem.endsWith(u8, bytes, "\r\n\r\n"));
    }
}

comptime {
    if (@import("builtin").is_test) std.testing.refAllDecls(@This());
}
