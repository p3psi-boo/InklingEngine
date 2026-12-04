const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const ink = @import("engine");
const server = @import("server");
const Engine = ink.Engine;
const KvPair = ink.KvPair;
const KvType = ink.KvType;
const Sampling = ink.Sampling;
const Allocator = std.mem.Allocator;
const Io = std.Io;
const Writer = Io.Writer;
const Dir = Io.Dir;
const version = @import("options").version;
const eql = std.mem.eql;

const Cli = struct {
    a: Allocator,
    permanent: Allocator,
    io: Io,
    env: *const std.process.Environ.Map,
    out: *Writer,
    err: *Writer,
    top_k: u4 = 8,
    load_options: ink.LoadOptions = .{ .offload = .auto },
    draft_path: ?[]const u8 = null,
    draft: ink.DraftOptions = .{},

    fn loadDraft(self: Cli, eng: *Engine) !void {
        if (self.draft_path) |path| {
            if (std.ascii.eqlIgnoreCase(std.fs.path.extension(path), ".gguf")) {
                try eng.attachDraft(path);
                try eng.setDraftWidth(self.draft.chain);
            } else try eng.setDraft(path, self.draft);
        }
    }

    fn load(self: Cli, model: []const u8, ctx: usize, kv: KvPair) !Engine {
        return Engine.load(self.a, self.io, model, ctx, kv, self.env, self.top_k, self.load_options);
    }

    fn tokenizer(self: Cli, model: []const u8) !core.Tokenizer {
        var source = try ink.Model.open(self.a, self.io, model);
        defer source.deinit(self.io);
        return core.Tokenizer.fromGguf(self.a, &source.gguf);
    }

    fn elapsed(self: Cli, start: Io.Timestamp) f64 {
        return number(start.durationTo(.now(self.io, .awake)).nanoseconds) / std.time.ns_per_s;
    }

    fn run(initial: Cli, raw: []const [:0]const u8) !void {
        var self = initial;
        var args: std.ArrayList([]const u8) = .empty;
        var both = self.env.get("INKLING_KV") orelse "";
        var k = self.env.get("INKLING_KV_K") orelse "";
        var v = self.env.get("INKLING_KV_V") orelse "";
        var list = self.env.get("INKLING_KV_LIST");
        var offload = self.env.get("INKLING_OFFLOAD");
        var streams = self.env.get("INKLING_PARALLEL");
        var draft_n = self.env.get("INKLING_DRAFT_N");
        var draft_tree = self.env.get("INKLING_DRAFT_TREE");
        self.draft_path = self.env.get("INKLING_DRAFT");
        self.load_options.lora_path = self.env.get("INKLING_LORA");
        var it = Args{ .items = raw };
        while (it.next()) |arg| {
            const flag = Flag.parse(arg);
            if (eql(u8, flag.name, "--top-k") and !(args.items.len != 0 and eql(u8, args.items[0], "serve"))) {
                const k_value = try std.fmt.parseInt(u32, try flag.take(&it), 10);
                if (k_value < 4 or k_value > 8) return error.InvalidTopK;
                self.top_k = @intCast(k_value);
            } else if (eql(u8, flag.name, "--kv")) {
                const val = try flag.take(&it);
                if (std.mem.findScalar(u8, val, ',') != null) {
                    var pairs = std.mem.splitScalar(u8, val, ',');
                    while (pairs.next()) |part| _ = try KvPair.parse(part);
                    list = val;
                } else if (std.mem.findScalar(u8, val, ':')) |colon| {
                    _ = try KvPair.parse(val);
                    k = val[0..colon];
                    v = val[colon + 1 ..];
                } else {
                    _ = try KvType.parse(val);
                    both = val;
                }
            } else if (eql(u8, flag.name, "--kv-k")) {
                k = try flag.take(&it);
                _ = try KvType.parse(k);
            } else if (eql(u8, flag.name, "--kv-v")) {
                v = try flag.take(&it);
                _ = try KvType.parse(v);
            } else if (eql(u8, flag.name, "--offload")) {
                offload = try flag.take(&it);
            } else if (eql(u8, flag.name, "--parallel")) {
                streams = try flag.take(&it);
            } else if (eql(u8, flag.name, "--lora")) {
                const path = try flag.take(&it);
                if ((try Dir.cwd().statFile(self.io, path, .{})).kind != .file) return error.InvalidLoraPath;
                self.load_options.lora_path = path;
            } else if (eql(u8, flag.name, "--draft")) {
                const path = try flag.take(&it);
                try Dir.cwd().access(self.io, path, .{});
                self.draft_path = path;
            } else if (eql(u8, flag.name, "--draft-n")) {
                draft_n = try flag.take(&it);
            } else if (eql(u8, flag.name, "--draft-tree")) {
                draft_tree = try flag.take(&it);
            } else try args.append(self.permanent, arg);
        }
        const argv = args.items;
        if (argv.len == 0) return self.usage();
        const cmd = argv[0];
        if (list != null and !eql(u8, cmd, "bench")) return error.KvListOnlyForBenchmark;
        if (eql(u8, cmd, "version") or eql(u8, cmd, "-V") or eql(u8, cmd, "--version"))
            return self.out.print("inkling {s}\n", .{version});
        if (eql(u8, cmd, "vraminfo")) {
            const gpu = try cuda.Gpu.init(self.a, self.io, 0, core.fatbin, false);
            defer gpu.deinit();
            const info = try gpu.vram();
            return self.out.print("{s}: {d} MiB total, CUDA reports {d} MiB free, usable (with NVML) {d} MiB\n", .{ gpu.info.deviceName(), info.total >> 20, info.free >> 20, (try gpu.freeVram()) >> 20 });
        }
        if (offload) |mode| {
            self.load_options.offload = try ink.OffloadMode.parse(mode);
        } else if (eql(u8, cmd, "cpumoetest")) self.load_options.offload = .all;
        if (streams) |count| {
            self.load_options.n_streams = try std.fmt.parseInt(usize, count, 10);
            if (self.load_options.n_streams == 0 or self.load_options.n_streams > ink.MAX_STREAMS) return error.InvalidStreamCount;
        }
        if (draft_n) |width| self.draft.chain = try std.fmt.parseInt(usize, width, 10);
        if (draft_tree) |width| self.draft.tree = try std.fmt.parseInt(usize, width, 10);
        try self.draft.validate();

        if (eql(u8, cmd, "smoke") and argv.len == 1) return smoke(self);
        if (argv.len < 2) return self.usage();
        if (eql(u8, cmd, "attnbench") and argv.len <= 4)
            return attnBench(self, try parseTokens(argv[1]), if (argv.len >= 3) try KvPair.parse(argv[2]) else .{}, try position(argv, 3, 200));
        const model = argv[1];
        if (eql(u8, cmd, "pack-3090") and argv.len >= 3) return pack3090(self, model, argv[2], argv[3..]);
        if (eql(u8, cmd, "inspect")) return inspect(self, model);
        if (eql(u8, cmd, "rendertest")) return renderTest(self, model);
        if (eql(u8, cmd, "tokenize") and argv.len >= 3) return tokenize(self, model, argv[2], hasFlag(argv[3..], "--special"));
        if (eql(u8, cmd, "codectest")) return codecTest(self, model, if (argv.len > 2) argv[2] else "codectest-out");

        const common = if (both.len == 0 or list != null) .q6 else try KvType.parse(both);
        const kv: KvPair = if (list != null) .{} else .{
            .k = if (k.len == 0) common else try KvType.parse(k),
            .v = if (v.len == 0) common else try KvType.parse(v),
        };
        if (eql(u8, cmd, "serve")) return serve(self, model, argv[2..], kv);
        if (eql(u8, cmd, "partest") and argv.len <= 3) return parTest(self, model, kv, try position(argv, 2, 128));
        if (eql(u8, cmd, "visiontest") and argv.len >= 3 and argv.len <= 4) return visionTest(self, model, kv, argv[2], try position(argv, 3, 400));
        if (eql(u8, cmd, "cpumoetest") and argv.len == 2) return cpuMoeTest(self, model, kv);
        if (eql(u8, cmd, "chaintest") and argv.len == 2) return chainTest(self, model, kv);
        if (eql(u8, cmd, "kvstudy") and argv.len <= 3) return kvStudy(self, model, try position(argv, 2, 32768));
        if (eql(u8, cmd, "gemmtest") and argv.len == 2) return gemmTest(self, model, kv);
        if (eql(u8, cmd, "specbench") and argv.len <= 3) return specBench(self, model, kv, if (argv.len > 2) try parseTokens(argv[2]) else 4096);
        if (eql(u8, cmd, "generate")) return generate(self, model, argv[2..], kv);
        if (eql(u8, cmd, "spectest") and argv.len >= 3) return specTest(self, model, argv[2], argv[3..], kv);
        if (eql(u8, cmd, "bench")) return bench(self, model, argv[2..], kv, list);
        if (eql(u8, cmd, "profile")) return profile(self, model, argv[2..], kv);
        if (eql(u8, cmd, "cachetest")) return cacheTest(self, model, kv, argv[2..]);
        if (eql(u8, cmd, "validate") and argv.len >= 3) return validate(self, model, argv[2], hasFlag(argv[3..], "--prefill"), kv);
        return self.usage();
    }

    fn usage(self: Cli) !void {
        try self.err.writeAll(
            "InklingEngine " ++ version ++ " - Inkling 2 Mini inference on NVIDIA GPUs\n\n" ++
                "usage: inkling [--top-k 4..8] [--kv K[:V] | --kv-k K --kv-v V] COMMAND\n" ++
                "  engine: --offload auto|off|all|N --parallel 1..8 --lora PATH --draft PATH\n" ++
                "  serve MODEL [--mmproj PATH] [--ctx 131072] [--host 127.0.0.1] [--port 8080]\n" ++
                "    [--api-key K] [--model-id ID] [--insecure-no-auth] [--cors] [--silent]\n" ++
                "    [--reasoning-budget N] [--no-loop-guard] [--temp 0.8] [--top-p 0.95] [--top-k 40]\n" ++
                "    [--min-p 0.05] [--repeat-penalty 1.0] [--repeat-last-n 64] [--prompt-cache-ram-mib N]\n" ++
                "  smoke | attnbench DEPTH [q6] [200] | partest MODEL [128] | visiontest MODEL MMPROJ [400]\n" ++
                "  cpumoetest MODEL | chaintest MODEL | kvstudy MODEL [32768] | gemmtest MODEL | specbench MODEL [4096]\n" ++
                "  pack-3090 INPUT.gguf OUTPUT.ink3090 [--profile=0|1]\n" ++
                "  version | vraminfo | inspect MODEL | tokenize MODEL FILE [--special]\n" ++
                "  rendertest CASES | codectest MODEL [OUT_DIR] | cachetest MODEL [--ram-mib N]\n" ++
                "  generate MODEL PROMPT_OR_FILE [MAX_NEW] [--temp T] [--seed N] [--ctx N] [--draft DIR]\n" ++
                "  bench MODEL [--ctx N] [--fill LIST] [--gen N] [--kv LIST] [--draft DIR]\n" ++
                std.fmt.comptimePrint("  --draft-n N defaults to {d}; --draft-tree W defaults to {d} (0: chain)\n", .{ (ink.DraftOptions{}).chain, (ink.DraftOptions{}).tree }) ++
                "  spectest MODEL DRAFT [--tree W] [--gen N] [--prompt TEXT] [--probe-cascade] [--profile-tree]\n" ++
                "  profile MODEL [--ctx N] [--fill LIST] [--steps 32] [--kv q6]\n" ++
                "  validate MODEL DUMP [--prefill]\n",
        );
        return error.InvalidUsage;
    }
};

const Args = struct {
    items: []const []const u8,
    index: usize = 0,

    fn next(self: *Args) ?[]const u8 {
        if (self.index == self.items.len) return null;
        defer self.index += 1;
        return self.items[self.index];
    }
};

const Flag = struct {
    name: []const u8,
    value: ?[]const u8 = null,

    fn parse(arg: []const u8) Flag {
        if (std.mem.startsWith(u8, arg, "--")) {
            if (std.mem.findScalar(u8, arg, '=')) |off| return .{ .name = arg[0..off], .value = arg[off + 1 ..] };
        }
        return .{ .name = arg };
    }

    fn take(self: Flag, args: *Args) ![]const u8 {
        return self.value orelse args.next() orelse error.MissingOptionValue;
    }
};

pub fn main(init: std.process.Init) !u8 {
    var stdout_buffer: [4096]u8 = undefined;
    var stderr_buffer: [1024]u8 = undefined;
    var stdout = Io.File.stdout().writer(init.io, &stdout_buffer);
    var stderr = Io.File.stderr().writer(init.io, &stderr_buffer);
    const arena = init.arena.allocator();
    const cli: Cli = .{ .a = init.gpa, .permanent = arena, .io = init.io, .env = init.environ_map, .out = &stdout.interface, .err = &stderr.interface };
    const args = try init.minimal.args.toSlice(arena);
    cli.run(args[1..]) catch |err| {
        try cli.out.flush();
        if (err != error.InvalidUsage) try cli.err.print("error: {s}\n", .{@errorName(err)});
        try cli.err.flush();
        return 1;
    };
    try cli.out.flush();
    try cli.err.flush();
    return 0;
}

fn number(x: anytype) f64 {
    return @floatFromInt(x);
}

fn hasFlag(args: []const []const u8, name: []const u8) bool {
    for (args) |arg| if (eql(u8, arg, name)) return true;
    return false;
}

fn renderTest(cli: Cli, path: []const u8) !void {
    const data = try Dir.cwd().readFileAlloc(cli.io, path, cli.a, .unlimited);
    defer cli.a.free(data);
    const Value = std.json.Value;
    const parsed = try std.json.parseFromSlice([]Value, cli.a, data, .{ .duplicate_field_behavior = .use_last });
    defer parsed.deinit();
    for (parsed.value) |c| {
        const msgs = if (c == .object) c.object.get("messages") orelse .null else .null;
        const tools = if (c == .object) c.object.get("tools") orelse .null else .null;
        const r = try core.chat.render(cli.a, if (msgs == .array) msgs.array.items else &.{}, if (tools == .array) tools.array.items else null, if (c == .object) c.object.get("reasoning_effort") else null);
        defer cli.a.free(r);
        try std.json.Stringify.value(r, .{}, cli.out);
        try cli.out.writeByte('\n');
    }
}

fn pack3090(cli: Cli, input: []const u8, output: []const u8, args: []const []const u8) !void {
    const pack = ink.pack3090;
    var profile_id: pack.Profile = .lowbit;
    var it: Args = .{ .items = args };
    while (it.next()) |arg| {
        const flag = Flag.parse(arg);
        if (!eql(u8, flag.name, "--profile")) return error.UnknownPackOption;
        const val = try flag.take(&it);
        profile_id = if (eql(u8, val, "0")) .lossless else if (eql(u8, val, "1")) .lowbit else return error.BadInk3090Profile;
    }
    const start: Io.Timestamp = .now(cli.io, .awake);
    var gguf = try core.Gguf.open(cli.a, cli.io, input);
    defer gguf.deinit(cli.io);
    var cfg = try core.Config.fromGguf(cli.a, &gguf);
    defer cfg.deinit(cli.a);
    const visits = try cli.a.alloc(u32, cfg.n_phys);
    defer cli.a.free(visits);
    const traffic = try pack.Traffic.fromConfig(&cfg, visits);
    const stats = try pack.packGgufToInk3090(cli.a, cli.io, &gguf, output, profile_id, traffic);
    try cli.out.print("profile {d}: {d} bytes ({d:.3} GB), {d:.3} bpw, active {d} bytes/token (source {d}), packed in {d:.2} s\n", .{
        @backingInt(profile_id), stats.packed_file_bytes, number(stats.packed_file_bytes) / 1e9, stats.packedBpw(), stats.packed_active_bytes, stats.source_active_bytes, cli.elapsed(start),
    });
}

fn inspect(cli: Cli, model: []const u8) !void {
    const start = Io.Timestamp.now(cli.io, .awake);
    var g = try core.Gguf.open(cli.a, cli.io, model);
    defer g.deinit(cli.io);
    var cfg = try core.Config.fromGguf(cli.a, &g);
    defer cfg.deinit(cli.a);
    try cli.out.print("parsed GGUF v{d} in {d:.0} ms: {d} tensors, {d} metadata keys\n", .{ g.version, cli.elapsed(start) * 1e3, g.tensors.len, g.kv.count() });
    inline for (@typeInfo(core.Config).@"struct".field_names) |field| {
        try cli.out.print("  " ++ field ++ ": {any}\n", .{@field(cfg, field)});
    }
    const schedule = try cfg.schedule(cli.a);
    defer cli.a.free(schedule);
    try cli.out.print("{d} passes per token; full-attention slots: [", .{schedule.len});
    var sep: []const u8 = "";
    for (schedule) |pass| {
        if (cfg.is_swa[pass.phys]) continue;
        try cli.out.print("{s}{d}", .{ sep, pass.slot });
        sep = ", ";
    }
    try cli.out.writeAll("]\nschedule (phys, ' = repeated pass):");
    for (schedule) |pass| {
        try cli.out.print(" {d}", .{pass.phys});
        try cli.out.splatByteAll('\'', pass.pass);
    }
    try cli.out.writeByte('\n');
    const Size = struct { bytes: usize = 0, read: f64 = 0 };
    var by_type: std.StringHashMapUnmanaged(Size) = .empty;
    var arena = std.heap.ArenaAllocator.init(cli.a);
    defer arena.deinit();
    const a = arena.allocator();
    var per_token: f64 = 0;
    for (g.tensors) |t| {
        var visits: usize = 1;
        if (std.mem.startsWith(u8, t.name, "blk.")) {
            const suffix = t.name[4..];
            const dot = std.mem.findScalar(u8, suffix, '.') orelse suffix.len;
            if (std.fmt.parseInt(usize, suffix[0..dot], 10)) |phys| {
                if (phys >= cfg.core_start and phys < cfg.core_end) visits = cfg.n_passes;
            } else |_| {}
        }
        const frac = if (std.mem.find(u8, t.name, "_exps.weight") != null) number(cfg.n_expert_used) / number(cfg.n_expert) else 1;
        const read = if (eql(u8, t.name, "token_embd.weight")) 0 else number(t.n_bytes) * number(visits) * frac;
        const entry = try by_type.getOrPut(a, try t.ty.name(a));
        if (!entry.found_existing) entry.value_ptr.* = .{};
        entry.value_ptr.bytes += t.n_bytes;
        entry.value_ptr.read += read;
        per_token += read;
    }
    const names = try a.alloc([]const u8, by_type.count());
    var keys = by_type.keyIterator();
    for (names) |*name| name.* = keys.next().?.*;
    std.mem.sort([]const u8, names, {}, struct {
        fn less(_: void, left: []const u8, right: []const u8) bool {
            return std.mem.lessThan(u8, left, right);
        }
    }.less);
    for (names) |name| {
        const entry = by_type.get(name).?;
        try cli.out.print("  {s:>6}: {d:>8.2} GiB stored, {d:>7.1} MB read/token\n", .{ name, gib(entry.bytes), entry.read / 1e6 });
    }
    try cli.out.print("weights read per token ≈ {d:.2} GB → roofline at 888 GB/s ≈ {d:.0} tok/s\n", .{ per_token / 1e9, 888e9 / per_token });
}

fn tokenize(cli: Cli, model: []const u8, file: []const u8, special: bool) !void {
    var g = try core.Gguf.open(cli.a, cli.io, model);
    defer g.deinit(cli.io);
    const t0 = Io.Timestamp.now(cli.io, .awake);
    var tok = try core.Tokenizer.fromGguf(cli.a, &g);
    defer tok.deinit();
    const load_ms = cli.elapsed(t0) * 1e3;
    const text = try Dir.cwd().readFileAlloc(cli.io, file, cli.a, .unlimited);
    defer cli.a.free(text);
    const t1 = Io.Timestamp.now(cli.io, .awake);
    const ids = try tok.encode(cli.a, text, special);
    defer cli.a.free(ids);
    const encode_ms = cli.elapsed(t1) * 1e3;
    try cli.out.writeByte('[');
    for (ids, 0..) |id, j| {
        if (j > 0) try cli.out.writeAll(", ");
        try cli.out.print("{d}", .{id});
    }
    try cli.out.writeAll("]\n");
    const decoded = try tok.decode(cli.a, ids, true);
    defer cli.a.free(decoded);
    try cli.err.print("{d} tokens | tokenizer load {d:.0} ms | encode {d:.1} ms | roundtrip {s}\n", .{
        ids.len, load_ms, encode_ms, if (eql(u8, decoded, text)) "OK" else "MISMATCH",
    });
}

fn codecTest(cli: Cli, model: []const u8, path: []const u8) !void {
    const codecs = ink.codecs;
    var g = try core.Gguf.open(cli.a, cli.io, model);
    defer g.deinit(cli.io);
    const gpu = try cuda.Gpu.init(cli.a, cli.io, 0, core.fatbin, false);
    defer gpu.deinit();
    var dir = try Dir.cwd().createDirPathOpen(cli.io, path, .{});
    defer dir.close(cli.io);
    var index: Writer.Allocating = .init(cli.a);
    defer index.deinit();
    var seen: std.AutoHashMapUnmanaged(u32, usize) = .empty;
    defer seen.deinit(cli.a);
    var worst: f32 = 0;
    for (g.tensors, 0..) |*t, j| {
        const id = t.ty.id();
        if (!codecs.supported(id)) continue;
        const entry = try seen.getOrPut(cli.a, id);
        if (!entry.found_existing) entry.value_ptr.* = 0;
        if (entry.value_ptr.* >= 3) continue;
        entry.value_ptr.* += 1;
        if (t.dims.len == 0) return error.BadCodecShape;
        const k: usize = @intCast(t.dims[0]);
        const stride = try codecs.rowBytes(id, k);
        if (stride == 0) return error.BadCodecShape;
        const rows = @min(4, t.n_bytes / stride);
        if (rows == 0) return error.BadCodecShape;
        const data = g.data(t)[0 .. rows * stride];
        const cpu = try cli.a.alloc(f32, rows * k);
        defer cli.a.free(cpu);
        for (0..rows) |r| try codecs.dequantRow(id, data[r * stride ..][0..stride], cpu[r * k ..][0..k]);
        const split = t.ty == .q4_k or (t.ty == .q5_0 and k % 128 == 0);
        const planes = if (split) try ink.repack.splitD(null, cli.a, data, rows, k, id) else null;
        defer if (planes) |soa| soa.deinit(cli.a);
        var sc = if (planes) |soa| try gpu.upload(soa.sc) else null;
        defer if (sc) |*buf| buf.deinit();
        const quants = if (planes) |soa| soa.qs else data;
        const padded = try cli.a.alloc(u8, quants.len + ink.weights.NATIVE_PAD);
        defer cli.a.free(padded);
        @memcpy(padded[0..quants.len], quants);
        @memset(padded[quants.len..], 0);
        var wb = try gpu.upload(padded);
        defer wb.deinit();
        var ob = try gpu.allocUninit(cpu.len * @sizeOf(f32));
        defer ob.deinit();
        try gpu.launch(.ink_dequant_rows, @intCast(rows), 128, &.{
            .{ .Ptr = wb.ptr() }, .{ .I32 = @intCast(id + if (split) @as(u32, 64) else 0) }, .{ .I32 = @intCast(k) }, .{ .Ptr = ob.ptr() }, .{ .Ptr = if (sc) |buf| buf.ptr() else 0 },
        });
        const got = try gpu.readF32(ob.ptr(), cpu.len);
        defer cli.a.free(got);
        var mag: f32 = 0;
        var err: f32 = 0;
        for (cpu, got) |a, b| {
            mag = @max(mag, @abs(a));
            err = @max(err, @abs(a - b));
        }
        worst = @max(worst, err / @max(mag, 1e-30));
        const ty = try t.ty.name(cli.a);
        defer cli.a.free(ty);
        try cli.out.print("{s:<8} {s:<40} k={d:>5}: max |zig - cuda| = {e:.3} (max |w| {e:.3})\n", .{ ty, t.name, k, err, mag });
        var file: [32]u8 = undefined;
        const name = try std.fmt.bufPrint(&file, "{d}.bin", .{j});
        try dir.writeFile(cli.io, .{ .sub_path = name, .data = std.mem.sliceAsBytes(cpu) });
        try index.writer.print("{s}\t{s}\t{d}\t{d}\n", .{ t.name, name, rows, k });
    }
    try dir.writeFile(cli.io, .{ .sub_path = "index.tsv", .data = index.written() });
    try cli.out.print("worst relative |zig - cuda|: {e:.2}; Zig rows in {s}/ (check with tools/codec_oracle.py)\n", .{ worst, path });
}

fn envFloat(env: *const std.process.Environ.Map, name: []const u8, fallback: f32) f32 {
    return std.fmt.parseFloat(f32, env.get(name) orelse return fallback) catch fallback;
}

fn sampling(env: *const std.process.Environ.Map) Sampling {
    return .{
        .temperature = envFloat(env, "INKLING_TEMP", 0),
        .top_p = envFloat(env, "INKLING_TOP_P", 1),
        .min_p = envFloat(env, "INKLING_MIN_P", 0),
        .top_k = @intFromFloat(std.math.clamp(envFloat(env, "INKLING_TOP_K", 0), -2147483648, 2147483520)),
        .seed = std.fmt.parseInt(u64, env.get("INKLING_SEED") orelse "", 10) catch 42,
        .repeat_penalty = envFloat(env, "INKLING_REPEAT_PENALTY", 1),
        .presence_penalty = envFloat(env, "INKLING_PRESENCE_PENALTY", 0),
        .frequency_penalty = envFloat(env, "INKLING_FREQUENCY_PENALTY", 0),
        .last_n = @intFromFloat(std.math.clamp(envFloat(env, "INKLING_REPEAT_LAST_N", 64), 0, 1024)),
    };
}

const FirstToken = struct {
    cli: Cli,
    start: Io.Timestamp,
    first: ?f64 = null,
    tok: ?*const core.Tokenizer = null,

    fn record(context: *anyopaque, token: u32) !bool {
        const self: *FirstToken = @ptrCast(@alignCast(context));
        if (self.first == null) self.first = self.cli.elapsed(self.start);
        if (self.tok) |tok| {
            if (token == tok.eos) return false;
            const bytes = try core.utf8Lossy(self.cli.a, tok.tokenBytes(token, true));
            defer self.cli.a.free(bytes);
            try self.cli.out.writeAll(bytes);
            try self.cli.out.flush();
        }
        return true;
    }

    fn callback(self: *FirstToken) ink.TokenCallback {
        return .{ .context = self, .call = record };
    }
};

fn generate(cli: Cli, model: []const u8, args: []const []const u8, kv: KvPair) !void {
    var params = sampling(cli.env);
    var ctx: usize = 16384;
    var prompt: ?[]const u8 = null;
    var n_gen: ?usize = null;
    var it: Args = .{ .items = args };
    while (it.next()) |arg| {
        const flag = Flag.parse(arg);
        if (eql(u8, flag.name, "--temp")) {
            params.temperature = try std.fmt.parseFloat(f32, try flag.take(&it));
        } else if (eql(u8, flag.name, "--seed")) {
            params.seed = try std.fmt.parseInt(u64, try flag.take(&it), 10);
        } else if (eql(u8, flag.name, "--ctx")) {
            ctx = try parseTokens(try flag.take(&it));
        } else if (std.mem.startsWith(u8, flag.name, "--")) {
            return error.UnknownGenerateOption;
        } else if (prompt == null) {
            prompt = arg;
        } else if (n_gen == null) {
            n_gen = try parseTokens(arg);
        } else return error.InvalidUsage;
    }
    const raw = prompt orelse return cli.usage();
    var eng = try cli.load(model, ctx, kv);
    defer eng.deinit();
    try cli.loadDraft(&eng);
    var tok = try cli.tokenizer(model);
    defer tok.deinit();
    const file = Dir.cwd().readFileAlloc(cli.io, raw, cli.a, .unlimited) catch null;
    defer if (file) |bytes| cli.a.free(bytes);
    const text = if (file) |bytes| if (std.unicode.utf8ValidateSlice(bytes)) bytes else raw else raw;
    const ids = try tok.encode(cli.a, text, true);
    defer cli.a.free(ids);
    try cli.out.writeAll(text);
    var timing: FirstToken = .{ .cli = cli, .start = .now(cli.io, .awake), .tok = &tok };
    const out = try eng.generate(ids, n_gen orelse 64, &params, timing.callback());
    defer cli.a.free(out);
    const total = cli.elapsed(timing.start);
    const ttft = timing.first orelse total;
    const n = out.len -| 1;
    try cli.out.print("\n---\nprompt {d} tok, time to first token {d:.0} ms ({d:.0} tok/s) | decode {d} tok in {d:.2}s ({d:.1} tok/s)\n", .{
        ids.len, ttft * 1e3, number(ids.len) / ttft, n, total - ttft, number(n) / @max(1e-9, total - ttft),
    });
}

fn specTest(cli: Cli, model: []const u8, draft: []const u8, args: []const []const u8, kv: KvPair) !void {
    var prompt: []const u8 = "<|im_start|>user\nImplement a red-black tree in C. Explain the insertion invariants.<|im_end|>\n<|im_start|>assistant\n";
    var count: usize = 256;
    var tree: ?usize = null;
    var probe = false;
    var profile_tree = false;
    var it: Args = .{ .items = args };
    while (it.next()) |arg| {
        const flag = Flag.parse(arg);
        if (eql(u8, flag.name, "--gen")) {
            count = try parseTokens(try flag.take(&it));
        } else if (eql(u8, flag.name, "--tree")) {
            tree = try parseTokens(try flag.take(&it));
        } else if (eql(u8, flag.name, "--prompt")) {
            prompt = try flag.take(&it);
        } else if (eql(u8, arg, "--probe-cascade")) {
            probe = true;
        } else if (eql(u8, arg, "--profile-tree")) {
            profile_tree = true;
        } else return error.UnknownSpecTestOption;
    }
    if (count == 0) return error.InvalidGenerationLength;
    if (tree) |w| try (ink.DraftOptions{ .tree = w }).validate();
    var tok = try cli.tokenizer(model);
    defer tok.deinit();
    const ids = try tok.encode(cli.a, prompt, true);
    defer cli.a.free(ids);
    const ctx: usize = @max(4096, try std.math.add(usize, ids.len, count));
    var eng = try cli.load(model, ctx, kv);
    defer eng.deinit();
    const greedy = Sampling.greedy();
    cli.a.free(try eng.generate(ids, 4, &greedy, null));
    try eng.reset();
    var timing: FirstToken = .{ .cli = cli, .start = .now(cli.io, .awake) };
    const baseline = try eng.generate(ids, count, &greedy, timing.callback());
    defer cli.a.free(baseline);
    const dec = cli.elapsed(timing.start) - timing.first.?;
    try cli.out.print("no draft: {d:.1} tok/s | 1.00 tokens/pass | {d:.2} ms/pass\n", .{ number(count - 1) / @max(1e-9, dec), 1000 * dec / number(@max(1, count - 1)) });
    const text = try tok.decode(cli.a, baseline, true);
    defer cli.a.free(text);
    try cli.out.print("no draft text:\n{s}\n", .{text});
    try cli.out.flush();
    const widths: []const usize = if (tree) |w| if (w == 0) &.{0} else &.{ 0, w } else &.{ 0, 8, 12, 16 };
    for (widths) |w| {
        var options: ink.DraftOptions = .{ .chain = cli.draft.chain, .tree = w, .profile_tree = profile_tree and w != 0 };
        try eng.setDraft(draft, options);
        cli.a.free(try eng.generate(ids, 4, &greedy, null));
        try eng.reset();
        const out = try eng.generate(ids, count, &greedy, null);
        defer cli.a.free(out);
        const st = eng.draft_stats.?;
        var common: usize = 0;
        while (common < count and out[common] == baseline[common]) : (common += 1) {}
        const label = if (w == 0) "chain" else "tree";
        try cli.out.print("{s} {d}: {d:.1} tok/s | {d:.2} tokens/pass | {d:.2} ms/pass | acceptance {d:.1}% | matching prefix {d}/{d}\n", .{
            label,                                                                options.rows() - 1, number(count) / st.seconds, number(count) / number(st.passes), 1000 * st.seconds / number(st.passes),
            100 * number(st.accepted) / number(st.passes * (options.rows() - 1)), common,             count,
        });
        if (common != count) {
            const result = try tok.decode(cli.a, out, true);
            defer cli.a.free(result);
            try cli.out.print("first difference: expected id {d}, got {d}\n{s}\n", .{ baseline[common], out[common], result });
        }
        if (eng.draft.?.timeline) |timeline| {
            const ms = timeline.ms;
            try cli.out.print("tree pass GPU ms: draft {d:.3} | select {d:.3} | qkv {d:.3} | attention {d:.3} | o_proj {d:.3} | router {d:.3} | moe {d:.3} | conv {d:.3} | lm_head {d:.3} | commit {d:.3}\n", .{
                ms.get(.draft),                                                                      ms.get(.draft_select),
                ms.get(.embed) + ms.get(.mix_norm_qkv_gemm) + ms.get(.controls) + ms.get(.kv_write), ms.get(.attn_prefill),
                ms.get(.o_proj_gemm),                                                                ms.get(.router_sort),
                ms.get(.moe_prefill_gemm),                                                           ms.get(.moe_combine_conv),
                ms.get(.lm_head) + ms.get(.tree_lm_head),                                            ms.get(.tree_commit),
            });
        }
        if (probe) {
            options.probe = true;
            try eng.setDraft(draft, options);
            const probed = try eng.generate(ids, count, &greedy, null);
            defer cli.a.free(probed);
            if (!eql(u32, out, probed)) return error.CascadeProbeChangedTokens;
            const top = eng.draft_stats.?.top;
            try cli.out.print("Pass 0 Top-1/4/8: {d:.1}% / {d:.1}% / {d:.1}% (n={d})\n", .{
                100 * number(top[0]) / number(count), 100 * number(top[1]) / number(count), 100 * number(top[2]) / number(count), count,
            });
        }
        try cli.out.flush();
    }
}

fn parseTokens(s: []const u8) !usize {
    const text = std.mem.trim(u8, s, &std.ascii.whitespace);
    if (text.len == 0) return error.InvalidTokenCount;
    const scale: f64 = switch (std.ascii.toLower(text[text.len - 1])) {
        'k' => 1024,
        'm' => 1048576,
        else => 1,
    };
    const count = @round((try std.fmt.parseFloat(f64, if (scale == 1) text else text[0 .. text.len - 1])) * scale);
    if (!std.math.isFinite(count) or count < 0 or count >= number(std.math.maxInt(usize))) return error.InvalidTokenCount;
    return @intFromFloat(count);
}

fn fmtTokens(a: Allocator, n: usize) ![]const u8 {
    if (n >= 1 << 20 and n % (1 << 20) == 0) return std.fmt.allocPrint(a, "{d}M", .{n >> 20});
    if (n >= 1024 and n % 1024 == 0) return std.fmt.allocPrint(a, "{d}k", .{n >> 10});
    return std.fmt.allocPrint(a, "{d}", .{n});
}

fn gib(bytes: usize) f64 {
    return number(bytes) / (1 << 30);
}

fn bench(cli: Cli, model: []const u8, args: []const []const u8, default_kv: KvPair, kv_list: ?[]const u8) !void {
    const a = cli.permanent;
    var chosen_ctx: ?usize = null;
    var fill: []usize = try a.dupe(usize, &.{0});
    var n_gen: usize = 128;
    var it: Args = .{ .items = args };
    while (it.next()) |arg| {
        const flag = Flag.parse(arg);
        if (eql(u8, flag.name, "--ctx")) {
            chosen_ctx = try parseTokens(try flag.take(&it));
        } else if (eql(u8, flag.name, "--fill")) {
            const raw = try flag.take(&it);
            fill = try a.alloc(usize, std.mem.count(u8, raw, ",") + 1);
            var parts = std.mem.splitScalar(u8, raw, ',');
            for (fill) |*dest| dest.* = try parseTokens(parts.next().?);
        } else if (eql(u8, flag.name, "--gen")) {
            n_gen = try parseTokens(try flag.take(&it));
        } else return error.UnknownBenchmarkOption;
    }
    if (n_gen < 1 or n_gen > 2000) return error.InvalidBenchmarkGenerationLength;
    std.mem.sort(usize, fill, {}, std.sort.asc(usize));
    const max_ctx, const base = blk: {
        var source = try ink.Model.open(cli.a, cli.io, model);
        defer source.deinit(cli.io);
        var cfg = try core.Config.fromGguf(cli.a, &source.gguf);
        defer cfg.deinit(cli.a);
        var tok = try core.Tokenizer.fromGguf(cli.a, &source.gguf);
        defer tok.deinit();
        break :blk .{ cfg.context_length, try tok.encode(cli.a, @embedFile("bench_corpus"), false) };
    };
    defer cli.a.free(base);
    if (base.len == 0) return error.EmptyBenchmarkCorpus;
    const max_fill = fill[fill.len - 1];
    const desired = max_fill +| (n_gen + 1);
    const rounded = desired +| ((1024 - desired % 1024) % 1024);
    const ctx = chosen_ctx orelse @min(max_ctx, @max(4096, rounded));
    if (ctx <= n_gen + 1) return error.BenchmarkContextTooSmall;
    const limit = ctx - n_gen - 1;
    const Depth = struct { n: usize, label: []const u8 };
    var depths: std.ArrayList(Depth) = .empty;
    for (fill) |n| {
        const depth = std.math.clamp(n, 1, limit);
        if (depths.items.len > 0 and depths.items[depths.items.len - 1].n == depth) continue;
        try depths.append(a, .{ .n = depth, .label = try fmtTokens(a, n) });
    }
    if (max_fill > limit) try cli.out.print("note: --fill {s} is capped to {d} tokens so that the {d} decoded tokens fit in --ctx {d}\n", .{
        try fmtTokens(a, max_fill), limit, n_gen, ctx,
    });
    const seq = try cli.a.alloc(u32, depths.items[depths.items.len - 1].n);
    defer cli.a.free(seq);
    for (seq, 0..) |*token, pos| token.* = base[pos % base.len];

    var kvs: std.ArrayList(KvPair) = .empty;
    if (kv_list) |list| {
        var parts = std.mem.splitScalar(u8, list, ',');
        while (parts.next()) |part| try kvs.append(a, try KvPair.parse(part));
    } else try kvs.append(a, default_kv);
    const labels = try a.alloc([]const u8, kvs.items.len);
    const rates = try a.alloc(f64, kvs.items.len * depths.items.len);
    try cli.out.print("{s}, context {s} ({d} tokens), {d} decoded tokens at each depth\n", .{ std.fs.path.stem(model), try fmtTokens(a, ctx), ctx, n_gen });
    for (kvs.items, labels, 0..) |kv, *label, j| {
        label.* = if (kv.k == kv.v) @tagName(kv.k) else try std.fmt.allocPrint(a, "{s}:{s}", .{ @tagName(kv.k), @tagName(kv.v) });
        const load_start = Io.Timestamp.now(cli.io, .awake);
        var eng = try cli.load(model, ctx, kv);
        defer eng.deinit();
        try cli.loadDraft(&eng);
        const info = try eng.gpu.vram();
        const per_token = ink.kvBytesPerToken(&eng.cfg, kv.k, kv.v);
        try cli.out.print("\nKV {s}: {d:.1} KiB/token, {d:.2} GiB at this context | loaded in {d:.3} s, VRAM in use {d:.1} / {d:.1} GiB ({s})\n", .{
            label.*, number(per_token) / 1024, gib(per_token * ctx), cli.elapsed(load_start), gib(info.total - info.free), gib(info.total), eng.gpu.info.deviceName(),
        });
        const greedy = Sampling.greedy();
        cli.a.free(try eng.generate(seq[0..@min(seq.len, 16)], 4, &greedy, null));
        try eng.reset();
        try cli.out.print("  {s:>7}  {s:<38}  decode\n", .{ "depth", "prompt" });
        var prev = Depth{ .n = 0, .label = "0" };
        for (depths.items, 0..) |depth, idx| {
            try cli.out.print("  {s:>7}  ", .{depth.label});
            try cli.out.flush();
            var timing: FirstToken = .{ .cli = cli, .start = .now(cli.io, .awake) };
            const out, const reused = try eng.generateEx(seq[0..depth.n], n_gen, &greedy, timing.callback());
            defer cli.a.free(out);
            const total = cli.elapsed(timing.start);
            const ttft = timing.first orelse total;
            const dec = if (eng.draft_stats) |stats| number(out.len) / stats.seconds else number(out.len - 1) / @max(total - ttft, 1e-9);
            const from: Depth = if (reused > 0) prev else .{ .n = 0, .label = "0" };
            var scratch: [128]u8 = undefined;
            const pp = if (depth.n - from.n >= 512)
                try std.fmt.bufPrint(&scratch, "{s}→{s}: {d:.0} tok/s in {d:.1} s", .{ from.label, depth.label, number(depth.n - from.n) / ttft, ttft })
            else
                "";
            try cli.out.print("{s:<38}  {d:.1} tok/s", .{ pp, dec });
            if (eng.draft_stats) |stats| try cli.out.print(", {d:.2} tokens/pass, {d:.2} ms/pass", .{
                number(out.len) / number(stats.passes), 1000 * stats.seconds / number(stats.passes),
            });
            try cli.out.writeByte('\n');
            rates[j * depths.items.len + idx] = dec;
            prev = depth;
        }
    }
    if (labels.len > 1) {
        try cli.out.print("\ndecode tok/s by depth:\n  {s:>7}", .{"depth"});
        for (labels) |label| try cli.out.print("  {s:>8}", .{label});
        try cli.out.writeByte('\n');
        for (depths.items, 0..) |depth, idx| {
            try cli.out.print("  {s:>7}", .{depth.label});
            for (0..labels.len) |j| try cli.out.print("  {d:>8.1}", .{rates[j * depths.items.len + idx]});
            try cli.out.writeByte('\n');
        }
    }
}

fn profile(cli: Cli, model: []const u8, args: []const []const u8, kv: KvPair) !void {
    var ctx: usize = 131072;
    var fill: []const u8 = "0,8192,32768,128000";
    var steps: usize = 32;
    var it: Args = .{ .items = args };
    while (it.next()) |arg| {
        const flag = Flag.parse(arg);
        if (eql(u8, flag.name, "--ctx")) {
            ctx = try parseTokens(try flag.take(&it));
        } else if (eql(u8, flag.name, "--fill")) {
            fill = try flag.take(&it);
        } else if (eql(u8, flag.name, "--steps")) {
            steps = try parseTokens(try flag.take(&it));
        } else return error.UnknownProfileOption;
    }
    if (steps == 0 or steps > ink.prefill.PREFILL_CHUNK or steps >= ctx) return error.InvalidProfileSteps;
    const depths = try cli.a.alloc(usize, std.mem.count(u8, fill, ",") + 1);
    defer cli.a.free(depths);
    var parts = std.mem.splitScalar(u8, fill, ',');
    for (depths) |*depth| {
        depth.* = try parseTokens(parts.next().?);
        if (depth.* > ctx - steps) return error.ProfileContextTooSmall;
    }
    std.mem.sort(usize, depths, {}, std.sort.asc(usize));

    var tok = try cli.tokenizer(model);
    defer tok.deinit();
    const corpus = try tok.encode(cli.a, @embedFile("bench_corpus"), false);
    defer cli.a.free(corpus);
    if (corpus.len == 0) return error.EmptyBenchmarkCorpus;
    const pre_depth = @min(ctx, 8192);
    const seq = try cli.a.alloc(u32, @max(pre_depth, depths[depths.len - 1] + 1));
    defer cli.a.free(seq);
    for (seq, 0..) |*token, pos| token.* = corpus[pos % corpus.len];

    var eng = try cli.load(model, ctx, kv);
    defer eng.deinit();
    try eng.prefillFresh(seq[0..@min(pre_depth, ink.prefill.PREFILL_CHUNK)]);
    try eng.gpu.sync();
    {
        var timeline: ink.profile.Timeline = .{ .gpu = eng.gpu, .capture = false };
        defer timeline.deinit();
        try eng.reset();
        try ink.prefill.run(&eng, seq[0..pre_depth], 0, null, &timeline);
        try timeline.collect();
        try cli.out.print("prefill {d} tokens: {s}, ms (lm_head: output norm only)\n", .{
            pre_depth, if (eng.gpu.prefill_gqa) "GQA" else "per head",
        });
        for ([_]ink.profile.Stage{
            .embed,            .mix_norm_qkv_gemm, .controls, .kv_write, .attn_prefill, .o_proj_gemm, .router_sort,
            .moe_prefill_gemm, .moe_combine_conv,  .lm_head,
        }) |stage| try cli.out.print("  {s:<20} {d:>10.3}\n", .{ @tagName(stage), timeline.ms.get(stage) });
        try cli.out.flush();
    }

    try eng.reset();
    var filled: usize = 0;
    for (depths) |depth| {
        var timeline: ink.profile.Timeline = .{ .gpu = eng.gpu, .capture = true };
        defer timeline.deinit();
        try ink.prefill.run(&eng, seq[filled..depth], filled, null, null);
        const graph_ms = try eng.profileDecode(seq[depth], depth, steps, &timeline);
        filled = depth;
        const us_per_ms = 1000 / number(steps);
        try cli.out.print("\ndecode depth {d}, {d} steps: graph {d:.3} ms/step ({d:.1} tok/s); staged us/step\n", .{
            depth, steps, graph_ms, 1000 / graph_ms,
        });
        for ([_]ink.profile.Stage{
            .embed,       .mix_norm_qkv, .kv_write, .attn_sliding, .attn_full, .o_proj, .router,
            .moe_compute, .conv_res,     .lm_head,  .sample,
        }) |stage| try cli.out.print("  {s:<24} {d:>10.2}\n", .{ @tagName(stage), timeline.ms.get(stage) * us_per_ms });
        var kernels = timeline.kernels_ms.iterator();
        while (kernels.next()) |kernel| {
            if (kernel.value.* > 0) try cli.out.print("    {s:<22} {d:>10.2}\n", .{ @tagName(kernel.key), kernel.value.* * us_per_ms });
        }
        try cli.out.flush();
    }
}

fn cacheTest(cli: Cli, model: []const u8, kv: KvPair, args: []const []const u8) !void {
    var ram_mib: ?usize = null;
    var it: Args = .{ .items = args };
    while (it.next()) |arg| {
        const flag = Flag.parse(arg);
        if (!eql(u8, flag.name, "--ram-mib")) return error.UnknownCacheTestOption;
        ram_mib = try std.fmt.parseInt(usize, try flag.take(&it), 10);
        if (ram_mib.? == 0) return error.RamCacheBudgetTooSmall;
    }
    var eng = try cli.load(model, if (ram_mib != null) 16384 else 8192, kv);
    defer eng.deinit();
    var tok = try cli.tokenizer(model);
    defer tok.deinit();
    const allocator = cli.a;
    const g = Sampling.greedy();
    const a = try tok.encode(allocator, "<|message_user|><|content_text|>Name three rivers in Europe.<|end_message|><|message_model|><|content_text|>", true);
    defer allocator.free(a);
    const out_a = try eng.generate(a, 24, &g, null);
    defer allocator.free(out_a);
    var success = true;
    for ([_][]const u8{ " Also, ", " The Danube, the Rhine and" }, 0..) |suffix, j| {
        const more = try tok.encode(allocator, suffix, false);
        defer allocator.free(more);
        const prompt = try std.mem.concat(allocator, u32, &.{ a, if (j == 0) out_a else &.{}, more });
        defer allocator.free(prompt);
        try eng.reset();
        const expected = try eng.generate(prompt, 24, &g, null);
        defer allocator.free(expected);
        try eng.reset();
        allocator.free(try eng.generate(a, 24, &g, null));
        const got, const reused = try eng.generateEx(prompt, 24, &g, null);
        defer allocator.free(got);
        const same = eql(u32, got, expected);
        success = success and same and reused > 0;
        try cli.out.print("{s}: reused {d} of {d} prompt tokens, identical to fresh: {s}\n", .{ if (j == 0) "extension" else "snapshot", reused, prompt.len, (if (same) "true" else "false") });
        if (j == 1) {
            const repeat, const rp = try eng.generateEx(prompt, 24, &g, null);
            defer allocator.free(repeat);
            const identical = eql(u32, repeat, expected);
            success = success and identical and rp > 0;
            try cli.out.print("repeat: reused {d} of {d} prompt tokens, identical: {s}\n", .{ rp, prompt.len, (if (identical) "true" else "false") });
        }
    }
    const s1: Sampling = .{ .temperature = 0.8, .top_p = 0.95, .seed = 1 };
    const s2: Sampling = .{ .temperature = 0.8, .top_p = 0.95, .seed = 2 };
    const x1 = try eng.generate(a, 24, &s1, null);
    defer allocator.free(x1);
    const x1b = try eng.generate(a, 24, &s1, null);
    defer allocator.free(x1b);
    const x2 = try eng.generate(a, 24, &s2, null);
    defer allocator.free(x2);
    const repeatable = eql(u32, x1, x1b);
    try cli.out.print("sampling: seed 1 repeatable: {s}, seed 2 differs: {s}\n", .{ (if (repeatable) "true" else "false"), (if (!eql(u32, x1, x2)) "true" else "false") });
    for ([_][]const u8{ "greedy", "seed 1", "seed 2" }, [_][]const u32{ out_a, x1, x2 }) |label, ids| {
        const text = try tok.decode(allocator, ids, false);
        defer allocator.free(text);
        std.mem.replaceScalar(u8, text, '\n', ' ');
        try cli.out.print("  {s}: {s}\n", .{ label, text });
    }
    if (!success or !repeatable) return error.PromptCacheMismatch;
    if (ram_mib) |budget| {
        try cli.loadDraft(&eng);
        try eng.enableRamCache(budget);
        try ramCacheTest(cli, &eng, &tok);
    }
}

fn checkRamRestore(eng: *Engine, prompt: []const u32, anchor: ink.ram_cache.Anchor) !void {
    const draft = eng.draftKind();
    const pool = &eng.ram_cache.?;
    const head = prompt[0 .. prompt.len - 1];
    const hit = pool.find(.{ .scope = 1, .head = head, .images = &.{}, .draft = draft }) orelse return error.RamCacheMiss;
    if (hit.anchor != anchor or hit.len != head.len) return error.RamCacheAnchorMismatch;
    const reused = try eng.preparePromptMm(prompt, &.{}, draft, 0, false);
    if (reused != hit.len or eng.last_cache_telemetry.source != .ram or eng.last_cache_telemetry.anchor != anchor)
        return error.RamCacheRestoreMismatch;
    try pool.verifyLive(eng, hit, draft);
}

fn ramCacheTest(cli: Cli, eng: *Engine, tok: *const core.Tokenizer) !void {
    const a = cli.a;
    const greedy = Sampling.greedy();
    const corpus = try tok.encode(a, @embedFile("bench_corpus"), false);
    defer a.free(corpus);
    if (corpus.len == 0) return error.EmptyBenchmarkCorpus;
    const draft = eng.draftKind();
    const long_gen = @max(2049, eng.effectiveSnapMargin(draft) +| 1);
    const long = try a.alloc(u32, 13395);
    defer a.free(long);
    if (long.len +| long_gen > eng.n_ctx) return error.RamCacheTestNeedsSlidingWindow;
    for (long, 0..) |*id, j| id.* = corpus[j % corpus.len];
    const short = long[0..1100];
    const other = try a.dupe(u32, short);
    defer a.free(other);
    other[0] = (other[0] + 1) % @as(u32, @intCast(eng.cfg.n_vocab_unpadded));

    eng.setStreamScope(0, 1);
    const generated = try eng.generate(short, 24, &greedy, null);
    defer a.free(generated);
    const turn = try std.mem.concat(a, u32, &.{ short, generated });
    defer a.free(turn);
    _ = try eng.preparePromptMm(other, &.{}, draft, 0, false);
    try checkRamRestore(eng, turn, .turn);
    const restored = try eng.generate(turn, 24, &greedy, null);
    defer a.free(restored);
    eng.setStreamScope(0, 2);
    const repeated = try eng.generate(short, 24, &greedy, null);
    defer a.free(repeated);
    if (eng.last_cache_telemetry.source != .none or !eql(u32, generated, repeated)) return error.RamCacheScopeMismatch;
    const expected = try eng.generate(turn, 24, &greedy, null);
    defer a.free(expected);
    if (!eql(u32, expected, restored)) return error.PromptCacheMismatch;
    try cli.out.print("RAM {s}: A -> B -> A turn bytes and greedy tokens match; scope isolated\n", .{@tagName(draft)});

    eng.bumpCacheGeneration();
    eng.setStreamScope(0, 1);
    long[long.len - 1] = tok.tokenId("<|content_thinking|>") orelse return error.MissingSpecialToken;
    const thinking = try eng.generate(long, long_gen, &greedy, null);
    defer a.free(thinking);
    if (eng.streams[0].eager_prompt_saved_id == null or eng.last_cache_telemetry.save_bytes == 0)
        return error.RamCacheEagerSaveMiss;
    const long_turn = try std.mem.concat(a, u32, &.{ long, thinking });
    defer a.free(long_turn);
    _ = try eng.preparePromptMm(other, &.{}, draft, 0, false);
    try checkRamRestore(eng, long_turn, .turn);

    _ = try eng.preparePromptMm(other, &.{}, draft, 0, false);
    long[long.len - 1] = tok.tokenId("<|content_text|>") orelse return error.MissingSpecialToken;
    try checkRamRestore(eng, long, .prompt);
    const stripped = try eng.generate(long, 24, &greedy, null);
    defer a.free(stripped);
    eng.setStreamScope(0, 2);
    const fresh, const reused = try eng.generateEx(long, 24, &greedy, null);
    defer a.free(fresh);
    if (reused != 0 or !eql(u32, stripped, fresh)) return error.PromptCacheMismatch;
    try cli.out.print("RAM {s}: after {d} generated tokens, turn and stripped-thinking prompt bytes and greedy tokens match\n", .{ @tagName(draft), thinking.len });
}

fn readNpy(cli: Cli, dir: []const u8, name: []const u8) !core.npy.Npy {
    const path = try std.fs.path.join(cli.a, &.{ dir, name });
    defer cli.a.free(path);
    return core.npy.read(cli.a, cli.io, path);
}

fn npyIds(cli: Cli, data: core.npy.Data) ![]u32 {
    return switch (data) {
        .u32 => |ids| cli.a.dupe(u32, ids),
        inline else => |ids, tag| blk: {
            const out = try cli.a.alloc(u32, ids.len);
            errdefer cli.a.free(out);
            for (out, ids) |*dest, id| {
                dest.* = if (tag == .f32) id: {
                    if (!std.math.isFinite(id) or id < 0 or id >= 4294967296.0 or id != @trunc(id)) return error.InvalidReferenceId;
                    break :id @intFromFloat(id);
                } else std.math.cast(u32, id) orelse return error.InvalidReferenceId;
            }
            break :blk out;
        },
    };
}

const Reference = struct {
    file: core.npy.Npy,
    cols: usize,

    fn read(cli: Cli, dir: []const u8, name: []const u8, rows: usize, min_cols: usize) !Reference {
        var file = try readNpy(cli, dir, name);
        errdefer file.deinit(cli.a);
        if (file.data != .f32 or file.shape.len < 2 or file.shape[0] != rows) return error.BadReferenceShape;
        var cols: usize = 1;
        for (file.shape[1..]) |dim| cols = try std.math.mul(usize, cols, dim);
        if (cols < min_cols) return error.BadReferenceShape;
        return .{ .file = file, .cols = cols };
    }

    fn row(self: *const Reference, index: usize, width: usize) []const f32 {
        return self.file.data.f32[index * self.cols ..][0..width];
    }
};

fn lse(values: []const f32) f64 {
    var largest = -std.math.inf(f32);
    for (values) |val| largest = @max(largest, val);
    const m: f64 = largest;
    var sum: f64 = 0;
    for (values) |val| sum += @exp(@as(f64, val) - m);
    return m + @log(sum);
}

fn argmax(values: []const f32) usize {
    var best: usize = 0;
    var key: u32 = 0;
    for (values, 0..) |val, j| {
        const bits: u32 = @bitCast(val);
        const ordered = if (bits >> 31 != 0) ~bits else bits ^ 0x80000000;
        if (ordered >= key) {
            best = j;
            key = ordered;
        }
    }
    return best;
}

fn klTop1(ours: []const f32, reference: []const f32) struct { f64, bool } {
    const lo = lse(ours);
    const lr = lse(reference);
    var kl: f64 = 0;
    for (ours, reference) |o, r| {
        const rlog = @as(f64, r) - lr;
        kl += @exp(rlog) * (rlog - (@as(f64, o) - lo));
    }
    return .{ kl, argmax(ours) == argmax(reference) };
}

fn relErr(ours: []const f32, reference: []const f32) f64 {
    var num: f64 = 0;
    var den: f64 = 0;
    for (ours, reference) |x, y| {
        const diff: f64 = x - y;
        num += diff * diff;
        den += @as(f64, y) * y;
    }
    return @sqrt(num / @max(den, 1e-30));
}

const Stats = struct {
    sum: f64 = 0,
    max: f64 = 0,
    count: usize = 0,
    agree: usize = 0,

    fn add(self: *Stats, kl: f64, same: bool) void {
        self.sum += kl;
        self.max = @max(self.max, kl);
        self.count += 1;
        self.agree += @intFromBool(same);
    }
};

const DeepStats = struct {
    const bands = [_]usize{ 0, 1024, 4096, 8192, 16384, 32768, 65536, 131072, std.math.maxInt(usize) };
    pos: []const u32,
    ref: *const Reference,
    next: usize = 0,
    stats: [2][bands.len - 1]Stats = @splat(@splat(.{})),

    fn add(self: *DeepStats, kind: usize, t: usize, row: []const f32) void {
        if (self.next == self.pos.len or t != self.pos[self.next]) return;
        const kl, const same = klTop1(row, self.ref.row(self.next, row.len));
        for (bands[1..], 0..) |end, j| {
            if (t < end) {
                self.stats[kind][j].add(kl, same);
                break;
            }
        }
        self.next += 1;
    }

    fn onPrefill(context: *anyopaque, t: usize, row: []const f32) !void {
        const self: *DeepStats = @ptrCast(@alignCast(context));
        self.add(0, t, row);
    }
};

fn validate(cli: Cli, model: []const u8, dir: []const u8, want_prefill: bool, kv: KvPair) !void {
    var tokens = try readNpy(cli, dir, "tokens.npy");
    defer tokens.deinit(cli.a);
    const ids = try npyIds(cli, tokens.data);
    defer cli.a.free(ids);
    if (ids.len == 0) return error.EmptyReferenceTokens;
    var deep = if (readNpy(cli, dir, "positions.npy")) |value| value else |err| switch (err) {
        error.FileNotFound => null,
        else => return err,
    };
    defer if (deep) |*np| np.deinit(cli.a);
    const pos = if (deep) |np| try npyIds(cli, np.data) else &.{};
    defer if (deep != null) cli.a.free(pos);
    for (pos, 0..) |t, j| {
        if (t >= ids.len or (j > 0 and t <= pos[j - 1])) return error.InvalidReferencePositions;
    }

    const ctx = if (deep != null) @max(4096, try std.math.ceilPowerOfTwo(usize, try std.math.add(usize, ids.len, 64))) else 4096;
    const start = Io.Timestamp.now(cli.io, .awake);
    var eng = try cli.load(model, ctx, kv);
    defer eng.deinit();
    const nv = eng.cfg.n_vocab_unpadded;
    var ref = try Reference.read(cli, dir, "logits.npy", if (deep != null) pos.len else ids.len, nv);
    defer ref.file.deinit(cli.a);

    if (deep != null) {
        const first_decode = ids.len - @min(32, ids.len - 1);
        var stats: DeepStats = .{ .pos = pos, .ref = &ref };
        try eng.prefillEach(ids[0..first_decode], .{ .context = &stats, .call = DeepStats.onPrefill });
        for (ids[first_decode..], first_decode..) |id, t| {
            const logits = try eng.step(id, t, null);
            defer cli.a.free(logits);
            stats.add(1, t, logits);
        }
        for (DeepStats.bands[0 .. DeepStats.bands.len - 1], DeepStats.bands[1..], 0..) |lo, hi, j| {
            for ([_][]const u8{ "prefill", "decode" }, 0..) |name, kind| {
                const stat = stats.stats[kind][j];
                if (stat.count == 0) continue;
                try cli.out.print("{s:>7} positions {d:>6}..{d:<6} n={d:>4}  mean KL {d:.5}  max {d:.4}  top-1 {d}/{d}\n", .{
                    name, lo, @min(hi, ids.len), stat.count, stat.sum / number(stat.count), stat.max, stat.agree, stat.count,
                });
            }
        }
    } else if (want_prefill) {
        cli.a.free(try eng.prefillLogits(ids));
        const t0 = Io.Timestamp.now(cli.io, .awake);
        const out = try eng.prefillLogits(ids);
        defer cli.a.free(out);
        const ms = cli.elapsed(t0) * 1e3;
        var stats: Stats = .{};
        const kls = try cli.a.alloc(f64, ids.len);
        defer cli.a.free(kls);
        for (kls, 0..) |*val, t| {
            const kl, const same = klTop1(out[t * nv ..][0..nv], ref.row(t, nv));
            if (!std.math.isFinite(kl)) return error.NonFiniteLogits;
            if (t < 3 or kl > 0.05 or cli.env.contains("INKLING_KL_ALL")) {
                try cli.out.print("t={d:>3}  KL={d:.5}  top1={s}\n", .{ t, kl, if (same) "same" else "DIFF" });
            }
            val.* = kl;
            stats.add(kl, same);
        }
        std.mem.sort(f64, kls, {}, std.sort.asc(f64));
        try cli.out.print("--- prefill {d} tokens: mean KL {d:.5}, median {d:.6}, p99 {d:.4}, top-1 agreement {d}/{d} ({d:.0} ms incl. logits readback)\n", .{
            ids.len, stats.sum / number(ids.len), kls[ids.len / 2], kls[@min(ids.len * 99 / 100, ids.len - 1)], stats.agree, ids.len, ms,
        });
    } else {
        try cli.out.print("loaded {d:.2} GiB of weights in {d:.1} s\n", .{ gib(eng.w.bytes), cli.elapsed(start) });
        try validateSteps(cli, &eng, dir, ids, &ref);
    }
}

const LayerCheck = struct {
    cli: Cli,
    dir: []const u8,
    refs: []?Reference,
    errs: []f64,
    token_count: usize,
    pos: usize = 0,
    debug_slot: ?usize,
    debug_pos: usize,

    fn capture(context: *anyopaque, slot: usize, eng: *const Engine) !void {
        const self: *LayerCheck = @ptrCast(@alignCast(context));
        if (self.refs[slot]) |r| {
            const x = try eng.debugBuf("x");
            defer self.cli.a.free(x);
            self.errs[slot] = relErr(x, r.row(self.pos, x.len));
        }
        if (self.pos != self.debug_pos or self.debug_slot != slot) return;
        for ([_][]const u8{ "q", "k", "v", "r", "attn_out", "rlog", "wts", "ffn_out", "x" }, [_][]const u8{ "Qcur", "Kcur", "Vcur", "Rcur", "attn_out", "ffn_moe_logits", "ffn_moe_weights_scaled", "ffn_out", "l_out" }) |ours, refname| {
            var key: [96]u8 = undefined;
            const name = try std.fmt.bufPrint(&key, "{s}-{d}.npy", .{ refname, slot });
            var found = Reference.read(self.cli, self.dir, name, self.token_count, 1) catch |err| switch (err) {
                error.FileNotFound => {
                    try self.cli.out.print("  slot {d}: no reference {s}\n", .{ slot, refname });
                    continue;
                },
                else => return err,
            };
            defer found.file.deinit(self.cli.a);
            const values = try eng.debugBuf(ours);
            defer self.cli.a.free(values);
            if (found.cols != values.len) return error.BadReferenceShape;
            const r = found.row(self.pos, values.len);
            const n = @min(4, values.len);
            try self.cli.out.print("  slot {d} t={d} {s:>8} vs {s:<24} rel.err {d:.5}   ours[..4]={any} ref[..4]={any}\n", .{
                slot, self.pos, ours, refname, relErr(values, r), values[0..n], r[0..n],
            });
        }
    }
};

fn validateSteps(cli: Cli, eng: *Engine, dir: []const u8, ids: []const u32, ref: *const Reference) !void {
    eng.use_graph = false;
    const slots = eng.schedule.len;
    const refs = try cli.a.alloc(?Reference, slots);
    @memset(refs, null);
    defer {
        for (refs) |*r| {
            if (r.*) |*value| value.file.deinit(cli.a);
        }
        cli.a.free(refs);
    }
    for (refs, 0..) |*r, slot| {
        var key: [48]u8 = undefined;
        const name = try std.fmt.bufPrint(&key, "l_out-{d}.npy", .{slot});
        r.* = if (Reference.read(cli, dir, name, ids.len, eng.cfg.n_embd)) |value| value else |err| switch (err) {
            error.FileNotFound => null,
            else => return err,
        };
    }
    const errs = try cli.a.alloc(f64, slots);
    defer cli.a.free(errs);
    const worst = try cli.a.alloc(f64, slots);
    defer cli.a.free(worst);
    @memset(worst, 0);
    var check: LayerCheck = .{
        .cli = cli,
        .dir = dir,
        .refs = refs,
        .errs = errs,
        .token_count = ids.len,
        .debug_slot = std.fmt.parseInt(usize, cli.env.get("INKLING_DEBUG_SLOT") orelse "", 10) catch null,
        .debug_pos = std.fmt.parseInt(usize, cli.env.get("INKLING_DEBUG_T") orelse "", 10) catch 0,
    };
    var stats: Stats = .{};
    for (ids, 0..) |id, t| {
        check.pos = t;
        @memset(errs, 0);
        const out = try eng.step(id, t, .{ .context = &check, .call = LayerCheck.capture });
        defer cli.a.free(out);
        var worst_here: f64 = 0;
        for (worst, errs) |*dest, err| {
            dest.* = @max(dest.*, err);
            worst_here = @max(worst_here, err);
        }
        const kl, const same = klTop1(out, ref.row(t, out.len));
        stats.add(kl, same);
        if (t == 0 and cli.env.contains("INKLING_VERBOSE")) {
            try cli.out.writeAll("t=0 per-slot rel.err:");
            for (eng.schedule) |pass| try cli.out.print(" {d}:{d:.4}", .{ pass.slot, errs[pass.slot] });
            try cli.out.writeByte('\n');
        }
        if (t < 3 or t + 1 == ids.len or kl > 0.02 or !same or cli.env.contains("INKLING_KL_ALL")) {
            try cli.out.print("t={d:>3}  KL={d:.5}  top1={s}  max layer rel.err={d:.4}", .{ t, kl, if (same) "same" else "DIFF", worst_here });
            for (eng.schedule) |pass| {
                if (errs[pass.slot] <= 0.05) continue;
                try cli.out.print("  (first >5% at slot {d})", .{pass.slot});
                break;
            }
            try cli.out.writeByte('\n');
        }
    }
    try cli.out.print("--- {d} tokens: mean KL {d:.5}, top-1 agreement {d}/{d}\nworst rel.err per slot (execution order):", .{
        ids.len, stats.sum / number(ids.len), stats.agree, ids.len,
    });
    for (eng.schedule) |pass| try cli.out.print(" {d}:{d:.3}", .{ pass.slot, worst[pass.slot] });
    try cli.out.writeByte('\n');
}

fn position(args: []const []const u8, index: usize, fallback: usize) !usize {
    return if (args.len > index) std.fmt.parseInt(usize, args[index], 10) else fallback;
}

fn serve(cli: Cli, model: []const u8, args: []const []const u8, kv: KvPair) !void {
    var opts: server.Options = .{
        .model_path = model,
        .model_id = std.fs.path.stem(model),
        .api_key = cli.env.get("INKLING_API_KEY"),
    };
    var context: usize = 131072;
    var mmproj: ?[]const u8 = null;
    var ram_mib = cli.env.get("INKLING_PROMPT_CACHE_RAM_MIB") orelse "0";
    var it: Args = .{ .items = args };
    while (it.next()) |arg| {
        const flag = Flag.parse(arg);
        const Option = enum {
            @"--host",
            @"--port",
            @"--ctx",
            @"--mmproj",
            @"--prompt-cache-ram-mib",
            @"--model-id",
            @"--api-key",
            @"--insecure-no-auth",
            @"--cors",
            @"--silent",
            @"--reasoning-budget",
            @"--no-loop-guard",
            @"--temp",
            @"--top-p",
            @"--top-k",
            @"--min-p",
            @"--repeat-penalty",
            @"--repeat-last-n",
        };
        switch (std.meta.stringToEnum(Option, flag.name) orelse return error.UnknownServeOption) {
            .@"--host" => opts.host = try flag.take(&it),
            .@"--port" => opts.port = try std.fmt.parseInt(u16, try flag.take(&it), 10),
            .@"--ctx" => context = try parseTokens(try flag.take(&it)),
            .@"--mmproj" => mmproj = try flag.take(&it),
            .@"--prompt-cache-ram-mib" => ram_mib = try flag.take(&it),
            .@"--model-id" => opts.model_id = try flag.take(&it),
            .@"--api-key" => {
                const key = try flag.take(&it);
                if (key.len == 0 or std.mem.startsWith(u8, key, "--")) return error.MissingApiKey;
                opts.api_key = key;
            },
            .@"--insecure-no-auth", .@"--cors", .@"--silent", .@"--no-loop-guard" => |boolean| {
                if (flag.value != null) return error.UnexpectedOptionValue;
                switch (boolean) {
                    .@"--insecure-no-auth" => opts.insecure_no_auth = true,
                    .@"--cors" => opts.cors = true,
                    .@"--silent" => opts.silent = true,
                    .@"--no-loop-guard" => opts.loop_guard = false,
                    else => unreachable,
                }
            },
            .@"--reasoning-budget" => opts.reasoning_budget = try std.fmt.parseInt(usize, try flag.take(&it), 10),
            .@"--temp" => opts.defaults.temperature = try std.fmt.parseFloat(f32, try flag.take(&it)),
            .@"--top-p" => opts.defaults.top_p = try std.fmt.parseFloat(f32, try flag.take(&it)),
            .@"--top-k" => opts.defaults.top_k = try std.fmt.parseInt(i32, try flag.take(&it), 10),
            .@"--min-p" => opts.defaults.min_p = try std.fmt.parseFloat(f32, try flag.take(&it)),
            .@"--repeat-penalty" => opts.defaults.repeat_penalty = try std.fmt.parseFloat(f32, try flag.take(&it)),
            .@"--repeat-last-n" => opts.defaults.repeat_last_n = try std.fmt.parseInt(i32, try flag.take(&it), 10),
        }
    }
    const d = opts.defaults;
    if (!std.math.isFinite(d.temperature) or d.temperature < 0 or
        !(d.top_p > 0 and d.top_p <= 1) or !(d.min_p >= 0 and d.min_p <= 1) or
        d.top_k < 0 or !std.math.isFinite(d.repeat_penalty) or d.repeat_penalty <= 0 or
        d.repeat_last_n < 0 or d.repeat_last_n > 1024) return error.InvalidSamplingDefaults;
    const ram_cache_mib = try std.fmt.parseInt(usize, ram_mib, 10);
    _ = try server.Auth.init(opts.host, opts.api_key, opts.insecure_no_auth);
    var eng = try cli.load(model, context, kv);
    defer eng.deinit();
    if (mmproj) |path| try eng.loadVision(path);
    try cli.loadDraft(&eng);
    if (ram_cache_mib != 0) try eng.enableRamCache(ram_cache_mib);
    try server.serve(cli.a, cli.io, &eng, opts);
}

fn parTest(cli: Cli, model: []const u8, kv: KvPair, n_gen: usize) !void {
    if (n_gen == 0) return error.InvalidGenerationLength;
    var eng = try cli.load(model, 16384, kv);
    defer eng.deinit();
    var tok = try cli.tokenizer(model);
    defer tok.deinit();
    const topics = [_][]const u8{
        "Write a Python function that returns the n-th Fibonacci number iteratively, with a short docstring.",
        "Explain in a few paragraphs why the sky is blue.",
        "List the planets of the solar system with one fact about each.",
        "Write a haiku about GPUs, then explain it.",
        "What are the main differences between TCP and UDP?",
        "Give me a recipe for a simple tomato pasta.",
        "Summarize the plot of a heist movie you invent, in five sentences.",
        "Write a Rust function that reverses the words of a sentence.",
    };
    const n = eng.nStreams();
    const a = cli.permanent;
    const params = sampling(cli.env);
    var rows: [ink.MAX_STREAMS]usize = undefined;
    var prompts: [ink.MAX_STREAMS][]const u32 = undefined;
    for (0..n) |s| {
        rows[s] = s;
        const input = try std.json.Stringify.valueAlloc(a, .{.{ .role = "user", .content = topics[s] }}, .{});
        const messages = try std.json.parseFromSliceLeaky([]std.json.Value, a, input, .{});
        var rendered = try core.chat.renderPrompt(a, messages, null, .{ .float = 0 });
        defer rendered.deinit(a);
        prompts[s] = try tok.encodePrompt(a, rendered.text, rendered.user);
        if (prompts[s].len +| n_gen > eng.n_ctx) return error.ContextExceeded;
    }
    const alone = try a.alloc(u32, n * n_gen);
    const batch = try a.alloc(u32, n * n_gen);
    for (0..n) |s| {
        _ = try eng.parBegin(s, prompts[s], &.{}, &params, n_gen, false);
        for (alone[s * n_gen ..][0..n_gen]) |*id| try eng.parStep(rows[s..][0..1], @as(*[1]u32, id));
    }
    for (0..n) |s| {
        const reused = try eng.parBegin(s, prompts[s], &.{}, &params, n_gen, false);
        if (reused + 1 != prompts[s].len) {
            try cli.err.print("stream {d}: expected {d} prompt tokens from cache, got {d}\n", .{ s, prompts[s].len - 1, reused });
            return error.IncompletePromptReuse;
        }
    }
    var sampled: [ink.MAX_STREAMS]u32 = undefined;
    const start: Io.Timestamp = .now(cli.io, .awake);
    for (0..n_gen) |step| {
        try eng.parStep(rows[0..n], sampled[0..n]);
        for (sampled[0..n], 0..) |id, s| batch[s * n_gen + step] = id;
    }
    const dt = cli.elapsed(start);
    var exact = true;
    for (0..n) |s| {
        const same = std.mem.indexOfDiff(u32, alone[s * n_gen ..][0..n_gen], batch[s * n_gen ..][0..n_gen]) orelse n_gen;
        exact = exact and same == n_gen;
        try cli.out.print("stream {d}: batched = alone for {d}/{d} tokens\n", .{ s, same, n_gen });
    }
    try cli.out.print("{d} streams x {d} tokens: {d:.1} tok/s in total, {d:.1} tok/s per stream, {d:.2} ms per step\n", .{
        n, n_gen, number(n * n_gen) / dt, number(n_gen) / dt, dt * 1e3 / number(n_gen),
    });
    try eng.selectStream(0);
    const single_start: Io.Timestamp = .now(cli.io, .awake);
    const single, const reused = try eng.generateEx(prompts[0], n_gen, &params, null);
    defer cli.a.free(single);
    const same = std.mem.indexOfDiff(u32, single, batch[0..n_gen]) orelse n_gen;
    try cli.out.print("single stream: {d:.1} tok/s; stream 0 agrees with it for {d}/{d} tokens ({d} of {d} prompt tokens cached)\n", .{
        number(n_gen) / cli.elapsed(single_start), same, n_gen, reused, prompts[0].len,
    });
    const raw = try tok.decode(a, batch[(n - 1) * n_gen ..], true);
    const text = try core.utf8Lossy(a, raw);
    var view = (try std.unicode.Utf8View.init(text)).iterator();
    for (0..240) |_| _ = view.nextCodepoint() orelse break;
    for (text[0..view.i]) |*c| if (c.* == '\n') {
        c.* = ' ';
    };
    try cli.out.print("stream {d}: {s}\n", .{ n - 1, text[0..view.i] });
    if (!exact) {
        if (n <= 6 or cli.env.contains("INKLING_NO_MV_B")) return error.BatchedStepsDiffer;
        try cli.out.writeAll("note: with more than 6 streams the projections use another kernel; run with INKLING_NO_MV_B=1 for an exact comparison\n");
    }
}

fn visionTest(cli: Cli, model: []const u8, kv: KvPair, mmproj: []const u8, n: usize) !void {
    if (n == 0 or n > ink.image.max_dimension) return error.InvalidImageDimensions;
    var eng = try cli.load(model, 4096, kv);
    defer eng.deinit();
    try eng.loadVision(mmproj);
    const pixels = try cli.a.alloc(f32, n * n * 3);
    defer cli.a.free(pixels);
    const center: f32 = @as(f32, @floatFromInt(n)) / 2;
    const max_dist = @sqrt(2.0) * center;
    for (0..n) |y| for (0..n) |x| {
        const dx = @as(f32, @floatFromInt(x)) - center;
        const dy = @as(f32, @floatFromInt(y)) - center;
        const hue = std.math.atan2(dy, dx) / (2 * std.math.pi);
        const sat = @min(1, @sqrt(dx * dx + dy * dy) / max_dist);
        const h6 = (hue + @as(f32, if (hue < 0) 1 else 0)) * 6;
        const sector: u32 = @intFromFloat(h6);
        const frac = h6 - @as(f32, @floatFromInt(sector));
        const p = 1 - sat;
        const q = 1 - sat * frac;
        const t = 1 - sat * (1 - frac);
        pixels[(y * n + x) * 3 ..][0..3].* = switch (sector % 6) {
            0 => .{ 1, t, p },
            1 => .{ q, 1, p },
            2 => .{ p, 1, t },
            3 => .{ p, q, 1 },
            4 => .{ t, p, 1 },
            else => .{ 1, p, q },
        };
    };
    const cfg = eng.vision().?.config;
    const grid = std.math.divCeil(usize, n, cfg.patch * cfg.merge) catch unreachable;
    var embed = try eng.encodePixels(n, n, grid * cfg.merge, grid * cfg.merge, pixels, @splat(0));
    defer embed.deinit();
    const w = eng.cfg.n_embd;
    try cli.out.print("projected {{{d}, {d}}}\n", .{ w, embed.n });
    for ([_]usize{ 0, @min(1, embed.n - 1), @min(2, embed.n - 1), embed.n -| 3, embed.n -| 2, embed.n - 1 }) |i| {
        const row = embed.data[i * w ..][0..w];
        try cli.out.print("  [{d: >11.4}, {d: >11.4}, {d: >11.4}, ..., {d: >11.4}, {d: >11.4}, {d: >11.4}]\n", .{ row[0], row[1], row[2], row[w - 3], row[w - 2], row[w - 1] });
    }
    var sum: f64 = 0;
    for (embed.data) |x| sum += x;
    try cli.out.print("  sum = {d:.6}\n", .{sum});
    for ([_]usize{ 640, 1280, 2560 }) |side| {
        const rgb = try cli.a.alloc(u8, side * side * 3);
        defer cli.a.free(rgb);
        @memset(rgb, 128);
        const img: ink.Image = .{ .width = side, .height = side, .rgb = rgb };
        var warm = try eng.encodeImage(&img);
        warm.deinit();
        const start: Io.Timestamp = .now(cli.io, .awake);
        var result = try eng.encodeImage(&img);
        defer result.deinit();
        try cli.out.print("encode {d}x{d}: {d} tokens in {d:.1} ms\n", .{ side, side, result.n, cli.elapsed(start) * 1e3 });
    }
}

fn cpuMoeTest(cli: Cli, model: []const u8, kv: KvPair) !void {
    var eng = try cli.load(model, 4096, kv);
    defer eng.deinit();
    const comparisons = try eng.testCpuMoe(4);
    defer cli.a.free(comparisons);
    for (comparisons) |r| try cli.out.print("layer {d: >2}: relative RMS |cpu - gpu| = {e:.2} (max |y| {d:.3})\n", .{ r.layer, r.relative_rms, r.max_abs });
    for ([_]usize{ comparisons[0].layer, comparisons[comparisons.len - 1].layer }) |layer| {
        const r = try eng.benchCpuMoe(layer, 200);
        try cli.out.print("layer {d: >2}: {d:.0} us per visit, {d:.1} GB/s of expert weights (plain parallel read: {d:.1} GB/s)\n", .{ layer, r.us, r.gbs, r.raw_gbs });
    }
    const before = eng.cpuMoeStats().?.calls;
    const tokens = try eng.generate(&.{ 1000, 1001, 1002 }, 8, &.greedy(), null);
    defer cli.a.free(tokens);
    const calls = eng.cpuMoeStats().?.calls - before;
    if (calls == 0 or tokens.len != 8) return error.CpuMoeGraphDidNotRun;
    try cli.out.print("CUDA Graph: {d} generated tokens, {d} CPU MoE visits\n", .{ tokens.len, calls });
}

fn gemmTest(cli: Cli, model: []const u8, kv: KvPair) !void {
    var eng = try cli.load(model, 4096, kv);
    defer eng.deinit();
    for ([_]usize{ 1, 37, 64, 512 }) |rows| {
        const r = try eng.testGemm(0, rows, 20);
        const flops = 2 * number(rows) * 2304 * (6528 + 2048);
        try cli.out.print("T={d: >4}: max |gemm - matvec| = {e:.3} (max |y| {d:.2}) | {d:.3} ms = {d:.1} TOPS\n", .{
            rows, r.max_error, r.max_abs, r.ms, flops / r.ms / 1e9,
        });
    }
}

fn chainTest(cli: Cli, model: []const u8, kv: KvPair) !void {
    var eng = try cli.load(model, 8192, kv);
    defer eng.deinit();
    var tok = try cli.tokenizer(model);
    defer tok.deinit();
    const base = try tok.encode(cli.a, @embedFile("bench_corpus"), false);
    defer cli.a.free(base);
    const offset = 800;
    const Compare = struct {
        rows: []f32,

        fn collect(ctx: *anyopaque, pos: usize, row: []const f32) !void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            @memcpy(self.rows[(pos - offset) * row.len ..][0..row.len], row);
        }
    };
    const nv = eng.cfg.n_vocab_unpadded;
    const buffer = try cli.a.alloc(f32, 8 * nv);
    defer cli.a.free(buffer);
    for ([_]usize{ 1, 2, 3, 5, 8 }) |n| {
        var cmp: Compare = .{ .rows = buffer };
        const ids = base[offset..][0..n];
        try eng.prefillFresh(base[0..offset]);
        try ink.prefill.run(&eng, ids, offset, .{ .context = &cmp, .call = Compare.collect }, null);
        try eng.prefillFresh(base[0..offset]);
        var kl_max: f64 = 0;
        var agreements: usize = 0;
        for (ids, 0..) |id, i| {
            const row = try eng.step(id, offset + i, null);
            defer cli.a.free(row);
            const kl, const agree = klTop1(buffer[i * nv ..][0..nv], row);
            kl_max = @max(kl_max, kl);
            agreements += @intFromBool(agree);
        }
        try cli.out.print("T={d}: max KL(step || chain) {d:.5}, argmax agree {d}/{d}\n", .{ n, kl_max, agreements, n });
        if (agreements != n or !std.math.isFinite(kl_max)) return error.ChainLogitsDiffer;
    }
}

fn kvStudy(cli: Cli, model: []const u8, n: usize) !void {
    if (n == 0) return error.InvalidTokenCount;
    const a = cli.permanent;
    var tok = try cli.tokenizer(model);
    defer tok.deinit();
    var ids: std.ArrayList(u32) = .empty;
    for ([_][]const u8{ "reference/src/docs", "reference/src/src" }) |path| {
        var dir = Dir.cwd().openDir(cli.io, path, .{ .iterate = true }) catch |err| {
            if (err == error.FileNotFound) return error.KvStudyNeedsReferenceCheckout;
            return err;
        };
        defer dir.close(cli.io);
        var walk = try dir.walk(cli.a);
        defer walk.deinit();
        var paths: std.ArrayList([]const u8) = .empty;
        while (try walk.next(cli.io)) |entry| {
            if (entry.kind != .file) continue;
            const ext = std.fs.path.extension(entry.basename);
            if (eql(u8, ext, ".md") or eql(u8, ext, ".cpp") or eql(u8, ext, ".h"))
                try paths.append(a, try a.dupe(u8, entry.path));
        }
        std.mem.sort([]const u8, paths.items, {}, struct {
            fn less(_: void, first: []const u8, second: []const u8) bool {
                return std.mem.lessThan(u8, first, second);
            }
        }.less);
        for (paths.items) |file| {
            const data = try dir.readFileAlloc(cli.io, file, cli.a, .unlimited);
            defer cli.a.free(data);
            if (!std.unicode.utf8ValidateSlice(data)) continue;
            const joined = try std.mem.concat(cli.a, u8, &.{ data, "\n\n" });
            defer cli.a.free(joined);
            const tokens = try tok.encode(cli.a, joined, false);
            defer cli.a.free(tokens);
            try ids.appendSlice(a, tokens);
            if (ids.items.len >= n) break;
        }
        if (ids.items.len >= n) break;
    }
    if (ids.items.len < n) return error.InsufficientKvStudyCorpus;

    const Eval = struct {
        stride: usize,
        base: []f32,
        kls: []f64 = &.{},
        agree: usize = 0,

        fn row(ctx: *anyopaque, pos: usize, values: []const f32) !void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if ((pos + 1) % self.stride != 0) return;
            const i = pos / self.stride;
            const reference = self.base[i * values.len ..][0..values.len];
            if (self.kls.len == 0) {
                @memcpy(reference, values);
            } else {
                const kl, const agree = klTop1(values, reference);
                if (!std.math.isFinite(kl)) return error.NonFiniteKl;
                self.kls[i] = kl;
                self.agree += @intFromBool(agree);
            }
        }
    };
    const stride = @max(1, n / 2048);
    const count = n / stride;
    const base = try cli.a.alloc(f32, count * tok.nVocab());
    defer cli.a.free(base);
    var eval: Eval = .{ .stride = stride, .base = base };
    {
        var eng = try cli.load(model, @max(1024, n) * cli.load_options.n_streams, .{ .k = .f16, .v = .f16 });
        defer eng.deinit();
        try eng.prefillEach(ids.items[0..n], .{ .context = &eval, .call = Eval.row });
    }
    try cli.out.print("== {d} tokens of llama.cpp docs + sources, KL against the f16 cache at {d} positions\n", .{ n, count });
    var env = try cli.env.clone(cli.a);
    defer env.deinit();
    var variant = cli;
    variant.env = &env;
    if (env.get("INKLING_KVSTUDY_FAKE")) |spec| {
        var kv = std.mem.splitScalar(u8, spec, ':');
        const k = kv.first();
        try env.put("INKLING_KQ", k);
        try env.put("INKLING_VQ", kv.next() orelse k);
    }
    const kls = try cli.a.alloc(f64, count);
    defer cli.a.free(kls);
    var pairs = std.mem.splitScalar(u8, env.get("INKLING_KVSTUDY") orelse "f16,q8,q6,q6:q5,q5,q4,q8:q6,q8:q4,q6:q4,q4:q6", ',');
    while (pairs.next()) |pair| {
        const kv = try KvPair.parse(pair);
        var eng = try variant.load(model, @max(1024, n) * cli.load_options.n_streams, kv);
        defer eng.deinit();
        eval.kls = kls;
        eval.agree = 0;
        try eng.prefillEach(ids.items[0..n], .{ .context = &eval, .call = Eval.row });
        var sum: f64 = 0;
        var late: f64 = 0;
        for (kls, 0..) |kl, j| {
            sum += kl;
            if (j >= 3 * count / 4) late += kl;
        }
        std.mem.sort(f64, kls, {}, std.sort.asc(f64));
        try cli.out.print("  K {s: <3} V {s: <3} {d: >6.2} KB/token  mean KL {d:.5} (last quarter {d:.5})  p99 {d:.4}  top-1 {d:.2}%\n", .{
            @tagName(kv.k),                           @tagName(kv.v),                       number(ink.kvBytesPerToken(&eng.cfg, kv.k, kv.v)) / 1024,
            sum / number(count),                      late / number(count - 3 * count / 4), kls[count * 99 / 100],
            100 * number(eval.agree) / number(count),
        });
    }
}

fn specBench(cli: Cli, model: []const u8, kv: KvPair, depth: usize) !void {
    var eng = try cli.load(model, @max(1024, try std.math.add(usize, depth, 64)) * cli.load_options.n_streams, kv);
    defer eng.deinit();
    var tok = try cli.tokenizer(model);
    defer tok.deinit();
    const corpus = try tok.encode(cli.a, @embedFile("bench_corpus"), false);
    defer cli.a.free(corpus);
    const fill = try cli.a.alloc(u32, depth);
    defer cli.a.free(fill);
    for (fill, 0..) |*id, i| id.* = corpus[i % corpus.len];
    try eng.prefillFresh(fill);
    var parts = std.mem.splitScalar(u8, cli.env.get("INKLING_SPEC_TS") orelse "1,2,3,4,5,6,8,12,16", ',');
    var rows: std.ArrayList(usize) = .empty;
    while (parts.next()) |part| try rows.append(cli.permanent, try std.fmt.parseInt(usize, std.mem.trim(u8, part, &std.ascii.whitespace), 10));
    const times = try cli.a.alloc(f64, rows.items.len);
    defer cli.a.free(times);
    const dec = try eng.benchVerify(depth, rows.items, times, 50);
    try cli.out.print("depth {s}: decode step {d:.2} ms ({d:.1} tok/s)\n", .{ try fmtTokens(cli.permanent, depth), dec, 1e3 / dec });
    try cli.out.print("{s: >4} {s: >10} {s: >10} {s: >16}\n", .{ "t", "verify ms", "x decode", "break-even acc" });
    for (rows.items, times) |n, ms| try cli.out.print("{d: >4} {d: >10.2} {d: >10.2} {d: >16.2}\n", .{ n, ms, ms / dec, ms / dec });
}

fn smoke(cli: Cli) !void {
    const gpu = try cuda.Gpu.init(cli.a, cli.io, 0, core.fatbin, false);
    defer gpu.deinit();
    const info = gpu.info;
    try cli.out.print("GPU 0: {s} | sm_{d}{d} | {d} SMs | {d:.1} GiB | L2 {d} MiB\n", .{
        info.deviceName(), info.compute_capability.major, info.compute_capability.minor, info.sm_count, gib(info.total_mem), info.l2_bytes >> 20,
    });
    {
        const n = 1 << 20;
        const x = try cli.a.alloc(f32, n);
        defer cli.a.free(x);
        const y = try cli.a.alloc(f32, n);
        defer cli.a.free(y);
        for (x, y, 0..) |*xx, *yy, j| {
            const v: f32 = @floatFromInt(j);
            xx.* = v * 0.5;
            yy.* = 1 - v;
        }
        var dx = try gpu.upload(std.mem.sliceAsBytes(x));
        defer dx.deinit();
        var dy = try gpu.upload(std.mem.sliceAsBytes(y));
        defer dy.deinit();
        const axpy = try ink.lora.DynamicKernel.resolve(gpu, "ink_axpy_f32");
        try axpy.launch(gpu, .{ n / 256, 1, 1 }, 256, &.{ .{ .F32 = 2 }, .{ .Ptr = dx.ptr() }, .{ .Ptr = dy.ptr() }, .{ .Ptr = n } });
        const out = try gpu.readF32(dy.ptr(), n);
        defer cli.a.free(out);
        var bad: usize = 0;
        for (out, x, y) |got, xx, yy| bad += @intFromBool(!std.math.isFinite(got) or @abs(got - (2 * xx + yy)) > 1e-3);
        try cli.out.print("axpy: {d} mismatch\n", .{bad});
        if (bad != 0) return error.AxpyMismatch;
    }
    try loraCheck(cli, gpu);
    try cli.out.writeAll("lora kernels: 0 mismatch\n");

    const bytes = 2 << 30;
    var src = try gpu.allocZeroed(bytes);
    defer src.deinit();
    var sink = try gpu.allocZeroed(4096 * @sizeOf(u32));
    defer sink.deinit();
    const read = try ink.lora.DynamicKernel.resolve(gpu, "ink_read_bw");
    const sms: u32 = @intCast(info.sm_count);
    var best = std.math.inf(f64);
    for (0..6) |_| {
        const start: Io.Timestamp = .now(cli.io, .awake);
        try read.launch(gpu, .{ sms * 8, 1, 1 }, 512, &.{ .{ .Ptr = src.ptr() }, .{ .Ptr = bytes / 16 }, .{ .Ptr = sink.ptr() } });
        try gpu.sync();
        best = @min(best, cli.elapsed(start));
    }
    try cli.out.print("DRAM read bandwidth: {d:.0} GB/s (decode roofline)\n", .{bytes / best / 1e9});
    for ([_]usize{ 1, 4, 12, 24, 48 }) |mb| {
        const slab = mb << 20;
        const n = @min(bytes / slab, 64);
        best = std.math.inf(f64);
        for (0..3) |_| {
            const start: Io.Timestamp = .now(cli.io, .awake);
            for (0..n) |j| try read.launch(gpu, .{ @min(@as(u32, @intCast(slab / 8192)), sms * 8), 1, 1 }, 512, &.{
                .{ .Ptr = src.sliceOffset(j * slab) }, .{ .Ptr = slab / 16 }, .{ .Ptr = sink.ptr() },
            });
            try gpu.sync();
            best = @min(best, cli.elapsed(start) / number(n));
        }
        try cli.out.print("  {d: >2} MiB slab: {d:.1} us/kernel = {d:.0} GB/s\n", .{ mb, best * 1e6, number(slab) / best / 1e9 });
    }
    const rows = (24 << 20) / 1152;
    for ([_][:0]const u8{ "ink_pattern_bw8", "ink_pattern_bw4", "ink_pattern_bw2", "ink_pattern_bw8s" }, 0..) |name, j| {
        const kernel = try ink.lora.DynamicKernel.resolve(gpu, name);
        const widths: []const u32 = if (j == 3) &.{ 1, 2 } else &.{ 2, 4, 6 };
        for (widths) |width| {
            const slab = rows * @as(usize, if (j == 3) 1296 else 1152);
            const blocks = sms * (if (j == 3) 4 else width);
            best = std.math.inf(f64);
            for (0..3) |_| {
                const start: Io.Timestamp = .now(cli.io, .awake);
                for (0..64) |s| {
                    const args: [4]cuda.Arg = .{ .{ .Ptr = src.sliceOffset(s * slab) }, .{ .I32 = rows }, .{ .Ptr = sink.ptr() }, .{ .U32 = width } };
                    try kernel.launch(gpu, .{ blocks, 1, 1 }, 256, args[0..if (j == 3) 4 else 3]);
                }
                try gpu.sync();
                best = @min(best, cli.elapsed(start) / 64);
            }
            if (j == 3) {
                try cli.out.print("  {s} scales {s}: {d:.1} us = {d:.0} GB/s\n", .{ name, if (width == 1) "separate" else "after row", best * 1e6, number(slab) / best / 1e9 });
            } else try cli.out.print("  {s} {d} blocks/SM: {d:.1} us = {d:.0} GB/s\n", .{ name, width, best * 1e6, number(slab) / best / 1e9 });
        }
    }
}

fn loraCheck(cli: Cli, gpu: *cuda.Gpu) !void {
    const k = 2304;
    const r = 32;
    const t = 3;
    const scale: f32 = 2;
    var rng: std.Random.DefaultPrng = .init(0x2545F4914F6CDD1D);
    const rand = rng.random();
    var u = try gpu.allocUninit(t * 4 * r * @sizeOf(f32));
    defer u.deinit();
    var args: cuda.abi.LoraArgs = .{ .k = k, .r = r, .u = u.ptr(), .scale = scale, .nseg = 2 };
    const widths = [_]usize{ 1000, 300 };
    var dev: [widths.len * 5]cuda.DevBuf = undefined;
    var used: usize = 0;
    defer for (dev[0..used]) |*buf| buf.deinit();
    var expect: [widths.len][]f32 = undefined;
    var magnitudes: [widths.len]f32 = @splat(0);
    for (widths, 0..) |n, seg| {
        const a = cli.permanent;
        const am = try a.alloc(f16, r * k);
        const b = try a.alloc(f16, r * n);
        const xq = try a.alloc(i8, t * k);
        const xd = try a.alloc(f32, t * k / 32);
        const y = try a.alloc(f32, t * n);
        const wanted = try a.alloc(f32, t * n);
        expect[seg] = wanted;
        for (am) |*x| x.* = @floatCast((rand.float(f32) * 2 - 1) * 0.05);
        for (b) |*x| x.* = @floatCast((rand.float(f32) * 2 - 1) * 0.01);
        for (xq) |*x| x.* = @intFromFloat((rand.float(f32) * 2 - 1) * 127);
        for (xd) |*x| x.* = 0.01 + rand.float(f32) * 0.02;
        for (y) |*x| x.* = rand.float(f32) * 2 - 1;
        for (0..t) |row| {
            var ax: [r]f32 = @splat(0);
            for (&ax, 0..) |*sum, j| for (0..k) |i| {
                sum.* += @as(f32, am[j * k + i]) * @as(f32, @floatFromInt(xq[row * k + i])) * xd[(row * k + i) / 32];
            };
            for (0..n) |col| {
                var delta: f32 = 0;
                for (ax, 0..) |v, j| delta += @as(f32, b[j * n + col]) * v;
                delta *= scale * 2;
                magnitudes[seg] = @max(magnitudes[seg], @abs(delta));
                wanted[row * n + col] = y[row * n + col] + delta;
            }
        }
        for ([_][]const u8{ std.mem.sliceAsBytes(am), std.mem.sliceAsBytes(b), std.mem.sliceAsBytes(xq), std.mem.sliceAsBytes(xd), std.mem.sliceAsBytes(y) }) |bytes| {
            dev[used] = try gpu.upload(bytes);
            used += 1;
        }
        const buffers = dev[seg * 5 ..][0..5];
        args.s[seg] = .{ .a = buffers[0].ptr(), .b = buffers[1].ptr(), .xq = buffers[2].ptr(), .xd = buffers[3].ptr(), .y = buffers[4].ptr(), .n = @intCast(n), .ldy = @intCast(n) };
    }
    try (try ink.lora.DynamicKernel.resolve(gpu, "ink_lora_a")).launch(gpu, .{ 2, r, t }, 128, &.{.{ .Lora = args }});
    try (try ink.lora.DynamicKernel.resolve(gpu, "ink_lora_b32")).launch(gpu, .{ 4, 2, 1 }, 256, &.{ .{ .Lora = args }, .{ .I32 = t } });
    try (try ink.lora.DynamicKernel.resolve(gpu, "ink_lora_b1")).launch(gpu, .{ 4, 2, t }, 256, &.{.{ .Lora = args }});
    for (expect, magnitudes, 0..) |wanted, max_delta, seg| {
        const got = try gpu.readF32(args.s[seg].y, wanted.len);
        defer cli.a.free(got);
        for (got, wanted) |actual, reference| {
            if (!std.math.isFinite(actual) or @abs(actual - reference) > 1e-3 * max_delta) return error.LoraMismatch;
        }
    }
}

fn attnBench(cli: Cli, depth: usize, kv: KvPair, reps: usize) !void {
    const window = if (cli.env.get("INKLING_WINDOW")) |s| try parseTokens(s) else 0;
    const nt = if (cli.env.get("INKLING_ATTN_T")) |s| try parseTokens(s) else 1;
    const ns = if (cli.env.get("INKLING_SPLITS")) |s| try std.fmt.parseInt(u32, s, 10) else if (depth <= 32768) @as(u32, 32) else 64;
    if (depth == 0 or depth >= std.math.maxInt(i32) - 2048 or window >= std.math.maxInt(i32) - 2048 or
        reps == 0 or nt == 0 or nt > @min(depth, 2048) or ns == 0 or ns > 64) return error.InvalidAttentionBenchmark;
    const gpu = try cuda.Gpu.init(cli.a, cli.io, 0, core.fatbin, false);
    defer gpu.deinit();
    const cap = if (window > 0) window + 2048 else depth + 16;
    const rows = @min(depth, cap);
    var kc = try gpu.allocUninit(cap * 8 * kv.k.headBytes());
    defer kc.deinit();
    var vc = try gpu.allocUninit(cap * 8 * kv.v.headBytes());
    defer vc.deinit();
    const fill = try ink.lora.DynamicKernel.resolve(gpu, "ink_kv_fill");
    for ([_]u64{ kc.ptr(), vc.ptr() }, [_]KvType{ kv.k, kv.v }, 1..) |address, format, j| {
        try fill.launch(gpu, .{ @intCast(rows), 8, 1 }, 128, &.{
            .{ .Ptr = address },     .{ .I32 = @backingInt(format) },  .{ .I32 = @intCast(cap) }, .{ .I32 = @intCast(rows) },
            .{ .U32 = @intCast(j) }, .{ .F32 = @floatFromInt(3 - j) },
        });
    }

    const width = 24 * 128;
    const rel = 24 * 16;
    const stride = 2 * width + rel;
    var rng: std.Random.DefaultPrng = .init(0x2545F4914F6CDD1D);
    const rand = rng.random();
    const qrg = try cli.a.alloc(f32, nt * stride);
    defer cli.a.free(qrg);
    for (qrg, 0..) |*x, j| x.* = (rand.float(f32) * 2 - 1) * @as(f32, if (j % stride < width) 3 else if (j % stride < width + rel) 0.5 else 2);
    const sinks = try cli.a.alloc(f32, nt * 24);
    defer cli.a.free(sinks);
    for (sinks) |*x| x.* = (rand.float(f32) * 2 - 1) * 2;
    var biases: [1024 * 16]f32 = undefined;
    for (&biases) |*x| x.* = rand.float(f32) - 0.5;
    var qb = try gpu.upload(std.mem.sliceAsBytes(qrg));
    defer qb.deinit();
    var sb = try gpu.upload(std.mem.sliceAsBytes(sinks));
    defer sb.deinit();
    var rb = try gpu.upload(std.mem.asBytes(&biases));
    defer rb.deinit();
    var step = try gpu.upload(std.mem.asBytes(&[4]i32{ 0, @intCast(depth - nt), 0, 0 }));
    defer step.deinit();

    var out = try gpu.allocUninit(nt * width * @sizeOf(f32));
    defer out.deinit();
    var oq = try gpu.allocUninit(nt * width);
    defer oq.deinit();
    var od = try gpu.allocUninit(nt * 24 * 4 * @sizeOf(f32));
    defer od.deinit();
    var part = try gpu.allocUninit(nt * 8 * 64 * 3 * 130 * @sizeOf(f32));
    defer part.deinit();
    var count = try gpu.allocZeroed(nt * 8 * @sizeOf(u32));
    defer count.deinit();

    const fmt = @backingInt(kv.k) | (@backingInt(kv.v) << 4);
    var args = [_]cuda.Arg{
        .{ .Ptr = qb.ptr() },                  .{ .Ptr = qb.sliceOffset(width * 4) }, .{ .Ptr = sb.ptr() },                          .{ .Ptr = kc.ptr() },
        .{ .Ptr = vc.ptr() },                  .{ .Ptr = rb.ptr() },                  .{ .Ptr = qb.sliceOffset((width + rel) * 4) }, .{ .Ptr = out.ptr() },
        .{ .Ptr = oq.ptr() },                  .{ .Ptr = od.ptr() },                  .{ .Ptr = step.ptr() },                        .{ .I32 = @intCast(cap) },
        .{ .I32 = @intCast(window) },          .{ .I32 = 1024 },                      .{ .Ptr = part.ptr() },                        .{ .Ptr = count.ptr() },
        .{ .I32 = if (nt > 1) stride else 0 }, .{ .I32 = if (nt > 1) 24 else 0 },     .{ .I32 = fmt },                               .{ .Ptr = 0 },
        .{ .Ptr = 0 },                         .{ .Ptr = 0 },
    };
    const kernels: [2]cuda.Kernel = if (nt == 1) .{ .ink_attn_split, .ink_attn_mma } else .{ .ink_attn_mma, .ink_attn_chain };
    const grid: [2]u32 = .{ @intCast(nt), @intCast(if (nt > 1) (nt + 4) / 5 else 1) };
    var results: [2][]f32 = undefined;
    var obtained: usize = 0;
    defer for (results[0..obtained]) |row| cli.a.free(row);
    var timings: [2]f64 = undefined;
    for (kernels, 0..) |kernel, j| {
        args[19] = if (kernel == .ink_attn_chain) .{ .I32 = @intCast(nt) } else .{ .Ptr = 0 };
        const params = args[0..switch (kernel) {
            .ink_attn_split => 19,
            .ink_attn_chain => 20,
            else => 22,
        }];
        try gpu.memsetZero(out.ptr(), out.bytes);
        for (0..3) |_| try gpu.launch3D(kernel, .{ 8, ns, grid[j] }, 128, params);
        results[j] = try gpu.readF32(out.ptr(), nt * width);
        obtained += 1;
        const start: Io.Timestamp = .now(cli.io, .awake);
        for (0..reps) |_| try gpu.launch3D(kernel, .{ 8, ns, grid[j] }, 128, params);
        try gpu.sync();
        timings[j] = cli.elapsed(start) * 1e6 / number(reps);
    }
    var mag: f32 = 0;
    var err: f32 = 0;
    const per_token = try cli.a.alloc(f32, nt);
    defer cli.a.free(per_token);
    for (per_token, 0..) |*worst, j| {
        worst.* = 0;
        for (results[0][j * width ..][0..width], results[1][j * width ..][0..width]) |a, b| {
            if (!std.math.isFinite(a) or !std.math.isFinite(b)) return error.NonFiniteAttentionOutput;
            mag = @max(mag, @abs(a));
            worst.* = @max(worst.*, @abs(a - b));
        }
        err = @max(err, worst.*);
    }
    try cli.out.print("depth {d}", .{depth});
    if (nt > 1) try cli.out.print(", {d} tokens", .{nt});
    try cli.out.print(", K {s} V {s}, window {d}: max |{s}| = {e:.2} (max |out| {d:.3})", .{
        @tagName(kv.k), @tagName(kv.v), window, if (nt == 1) "mma - split" else "chain - mma", err, mag,
    });
    if (nt > 1) {
        try cli.out.writeAll(", per token");
        for (per_token) |value| try cli.out.print(" {e:.1}", .{value});
    }
    try cli.out.writeByte('\n');
    const bytes = (if (window == 0) depth else @min(depth, window)) * 8 * (kv.k.headBytes() + kv.v.headBytes());
    for (kernels, timings) |kernel, us| {
        try cli.out.print("  {s: <15} {d: >8.1} us", .{ @tagName(kernel), us });
        if (nt == 1) try cli.out.print("  {d: >6.0} GB/s", .{number(bytes) / us / 1e3});
        try cli.out.writeByte('\n');
    }
}
