const std = @import("std");
const builtin = @import("builtin");

pub fn build(b: *std.Build) !void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const archs = b.option([]const u8, "cuda-archs", "CUDA architectures (native or comma-separated compute capabilities)") orelse "native";
    const precompiled = b.option([]const u8, "fatbin", "Use a precompiled CUDA fatbin");
    const no_cuda = b.option(bool, "no-cuda", "Embed an empty fatbin") orelse false;
    const verbose = b.option(bool, "ptxas-verbose", "Pass -v to ptxas") orelse false;
    const fatbin = if (precompiled) |path|
        b.graph.cwdRelativePath(path)
    else if (no_cuda)
        b.addWriteFiles().add("inkling_kernels.fatbin", "")
    else
        try compileKernels(b, archs, verbose);

    const core = b.addModule("core", .{
        .root_source_file = b.path("src/core/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    core.addAnonymousImport("inkling_fatbin", .{ .root_source_file = fatbin });

    const cuda = b.addModule("cuda", .{
        .root_source_file = b.path("src/cuda/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    const engine = b.addModule("engine", .{
        .root_source_file = b.path("src/engine/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = target.result.os.tag == .linux,
        .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "cuda", .module = cuda } },
    });
    const server = b.addModule("server", .{
        .root_source_file = b.path("src/server/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "engine", .module = engine } },
    });
    const cli = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = target.result.os.tag == .linux,
        .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "cuda", .module = cuda }, .{ .name = "engine", .module = engine }, .{ .name = "server", .module = server } },
    });
    const options = b.addOptions();
    const manifest: struct {
        name: enum { inkling_engine },
        version: []const u8,
        fingerprint: u64,
        minimum_zig_version: []const u8,
        paths: []const []const u8,
    } = @import("build.zig.zon");
    options.addOption([]const u8, "version", manifest.version);
    cli.addOptions("options", options);
    cli.addAnonymousImport("bench_corpus", .{ .root_source_file = b.path("tests/data/prompt_long.txt") });
    b.installArtifact(b.addExecutable(.{ .name = "inkling", .root_module = cli }));

    const test_core = b.step("test-core", "Run Inkling core and module checks");
    const test_engine = b.step("test-engine", "Run Inkling engine and CUDA checks");
    const test_server = b.step("test-server", "Run Inkling HTTP, protocol and structured output checks");
    test_core.dependOn(test_engine);
    test_core.dependOn(test_server);
    test_core.dependOn(&b.addRunArtifact(b.addTest(.{ .name = "inkling-core", .root_module = core })).step);
    test_engine.dependOn(&b.addRunArtifact(b.addTest(.{ .name = "inkling-engine", .root_module = engine })).step);
    test_engine.dependOn(&b.addRunArtifact(b.addTest(.{ .name = "inkling-cuda", .root_module = cuda })).step);
    test_server.dependOn(&b.addRunArtifact(b.addTest(.{ .name = "inkling-server", .root_module = server })).step);
}

fn compileKernels(b: *std.Build, archs: []const u8, verbose: bool) !std.Build.LazyPath {
    const io = b.graph.io;
    const env = &b.graph.environ_map;
    const kernel_dir = "kernels";
    const nvcc = env.get("NVCC") orelse nvcc: {
        if (env.get("CUDA_PATH")) |cuda| {
            const path = b.pathJoin(&.{ cuda, "bin", if (builtin.os.tag == .windows) "nvcc.exe" else "nvcc" });
            if (std.Io.Dir.cwd().access(io, path, .{})) |_| break :nvcc path else |_| {}
        }
        break :nvcc "nvcc";
    };

    const run = b.addSystemCommand(&.{ nvcc, "--fatbin", "-O3", "-std=c++17", "--use_fast_math", "-lineinfo" });
    if (verbose) run.addArgs(&.{ "-Xptxas", "-v" });
    run.addArg("-I");
    run.addDirectoryArg(b.path(kernel_dir));
    run.addArg("-o");
    const fatbin = run.addOutputFileArg("inkling_kernels.fatbin");
    if (std.mem.eql(u8, archs, "native")) {
        run.addArg("-arch=native");
    } else {
        var parts = std.mem.splitScalar(u8, archs, ',');
        var highest: ?[]const u8 = null;
        var max: u32 = 0;
        while (parts.next()) |part| {
            const arch = trimWhitespace(part);
            if (arch.len == 0) continue;
            run.addArg(b.fmt("-gencode=arch=compute_{s},code=sm_{s}", .{ arch, arch }));
            const digits = if (arch[0] == '+') arch[1..] else arch;
            const value = if (digits.len > 0 and std.mem.findNone(u8, digits, "0123456789") == null)
                std.fmt.parseInt(u32, arch, 10) catch 0
            else
                0;
            if (value >= max) {
                max = value;
                highest = arch;
            }
        }
        const arch = highest orelse return error.EmptyCudaArchs;
        run.addArg(b.fmt("-gencode=arch=compute_{s},code=compute_{s}", .{ arch, arch }));
    }

    var dir = try b.root.openDir(io, kernel_dir, .{ .iterate = true });
    defer dir.close(io);
    var it = dir.iterate();
    var sources: std.ArrayList([]const u8) = .empty;
    while (try it.next(io)) |entry| {
        const ext = std.fs.path.extension(entry.name);
        if (std.mem.eql(u8, ext, ".cu")) {
            try sources.append(b.allocator, try b.allocator.dupe(u8, entry.name));
        } else if (std.mem.eql(u8, ext, ".cuh")) {
            run.addFileInput(b.path(b.pathJoin(&.{ kernel_dir, entry.name })));
        }
    }
    std.mem.sort([]const u8, sources.items, {}, struct {
        fn lessThan(_: void, a: []const u8, c: []const u8) bool {
            return std.mem.lessThan(u8, a, c);
        }
    }.lessThan);

    var umbrella: std.Io.Writer.Allocating = .init(b.allocator);
    for (sources.items) |source| {
        run.addFileInput(b.path(b.pathJoin(&.{ kernel_dir, source })));
        const absolute = try dir.realPathFileAlloc(io, source, b.allocator);
        std.mem.replaceScalar(u8, absolute, '\\', '/');
        try umbrella.writer.print("#include \"{s}\"\n", .{if (std.mem.startsWith(u8, absolute, "//?/")) absolute[4..] else absolute});
    }
    run.addFileArg(b.addWriteFiles().add("all_kernels.cu", umbrella.written()));
    if (env.get("NVCC_CCBIN")) |ccbin| {
        run.addArgs(&.{ "-ccbin", ccbin });
    } else if (builtin.os.tag == .windows) {
        try addMsvcEnvironment(b, run);
    }
    return fatbin;
}

fn trimWhitespace(text: []const u8) []const u8 {
    var start: ?usize = null;
    var end: usize = 0;
    var it: std.unicode.Utf8Iterator = .{ .bytes = text, .i = 0 };
    if (!std.unicode.utf8ValidateSlice(text)) return text;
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

fn addMsvcEnvironment(b: *std.Build, run: *std.Build.Step.Run) !void {
    const sdk = std.zig.WindowsSdk.find(b.allocator, b.graph.io, builtin.cpu.arch, &b.graph.environ_map) catch |err| switch (err) {
        error.NotFound, error.PathTooLong => return,
        error.OutOfMemory => return err,
    };
    const msvc_lib = sdk.msvc_lib_dir orelse return;
    const msvc = std.fs.path.dirname(std.fs.path.dirname(msvc_lib) orelse return) orelse return;
    const arch = std.fs.path.basename(msvc_lib);
    const host = switch (builtin.cpu.arch) {
        .x86 => "Hostx86",
        .x86_64 => "Hostx64",
        .aarch64 => "Hostarm64",
        else => return,
    };
    const bin = b.pathJoin(&.{ msvc, "bin", host, arch });
    std.Io.Dir.cwd().access(b.graph.io, b.pathJoin(&.{ bin, "cl.exe" }), .{}) catch return;
    run.addArgs(&.{ "-ccbin", bin });
    var includes: std.ArrayList([]const u8) = .empty;
    var libs: std.ArrayList([]const u8) = .empty;
    try includes.append(b.allocator, b.pathJoin(&.{ msvc, "include" }));
    try libs.append(b.allocator, msvc_lib);
    if (sdk.windows10sdk) |kit| {
        for ([_][]const u8{ "ucrt", "shared", "um", "winrt", "cppwinrt" }) |part|
            try includes.append(b.allocator, b.pathJoin(&.{ kit.path, "Include", kit.version, part }));
        for ([_][]const u8{ "ucrt", "um" }) |part|
            try libs.append(b.allocator, b.pathJoin(&.{ kit.path, "Lib", kit.version, part, arch }));
        run.setEnvironmentVariable("PATH", b.fmt("{s};{s};{s}", .{ bin, b.pathJoin(&.{ kit.path, "bin", kit.version, arch }), b.graph.environ_map.get("PATH") orelse "" }));
    }
    for ([_][]const u8{ "INCLUDE", "LIB" }, [_]*std.ArrayList([]const u8){ &includes, &libs }) |name, entries| {
        if (b.graph.environ_map.get(name)) |inherited| try entries.append(b.allocator, inherited);
        run.setEnvironmentVariable(name, try std.mem.join(b.allocator, ";", entries.items));
    }
    if (sdk.windows10sdk == null) run.setEnvironmentVariable("PATH", b.fmt("{s};{s}", .{ bin, b.graph.environ_map.get("PATH") orelse "" }));
}
