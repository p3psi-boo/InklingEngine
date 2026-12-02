const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const codecs = @import("codecs.zig");
const image = @import("image.zig");
const Allocator = std.mem.Allocator;

pub const Image = image.Image;
pub const ImageGrid = image.ImageGrid;
pub const max_image_tokens = image.max_image_tokens;

pub const VisionConfig = struct {
    patch: usize,
    merge: usize,
    d: usize,
    ff: usize,
    n_layers: usize,
    heads: usize,
    grid: usize,
    n_out: usize,
    eps: f32,
    mean: [3]f32,
    stddev: [3]f32,

    pub fn fromGguf(g: *const core.Gguf) !VisionConfig {
        if (!std.mem.eql(u8, try g.getStr("general.architecture"), "clip") or
            !std.mem.eql(u8, try g.getStr("clip.vision.projector_type"), "inkling2v"))
            return error.UnsupportedVisionModel;
        const d = try g.getU64("clip.vision.embedding_length");
        const ff = try g.getU64("clip.vision.feed_forward_length");
        const n_layers = try g.getU64("clip.vision.block_count");
        const heads = try g.getU64("clip.vision.attention.head_count");
        const patch = try g.getU64("clip.vision.patch_size");
        const merge = try g.getU64("clip.vision.spatial_merge_size");
        const eps: f32 = @floatCast(g.getF64("clip.vision.attention.layer_norm_eps") catch |err| switch (err) {
            error.MissingMetadata => try g.getF64("clip.vision.attention.layer_norm_epsilon"),
            else => return err,
        });
        if (d != 1024 or heads != 16 or merge != 2 or ff == 0 or ff % 128 != 0 or ff > std.math.maxInt(i32) or
            n_layers == 0 or n_layers > g.tensors.len or patch == 0 or patch > image.max_dimension or !std.math.isFinite(eps) or eps <= 0)
            return error.InvalidVisionConfig;

        const pos = try g.require("v.position_embd.weight");
        if (pos.dims.len < 2 or pos.dims.len > 3 or pos.dims[0] != d) return error.InvalidVisionTensorShape;
        const n_pos = (try pos.nElements()) / d;
        if (n_pos == 0 or n_pos > std.math.maxInt(i32)) return error.InvalidVisionTensorShape;
        const grid = std.math.sqrt(n_pos);
        if (@as(u64, grid) * grid != n_pos or (pos.dims.len == 3 and (pos.dims[1] != grid or pos.dims[2] != grid)))
            return error.InvalidVisionTensorShape;

        const mm2 = try g.require("mm.2.weight");
        if (mm2.dims.len != 2 or mm2.dims[0] != d * 4 or mm2.dims[1] == 0 or mm2.dims[1] % 128 != 0 or mm2.dims[1] > std.math.maxInt(i32))
            return error.InvalidVisionTensorShape;

        return .{
            .patch = @intCast(patch),
            .merge = @intCast(merge),
            .d = @intCast(d),
            .ff = @intCast(ff),
            .n_layers = @intCast(n_layers),
            .heads = @intCast(heads),
            .grid = grid,
            .n_out = @intCast(mm2.dims[1]),
            .eps = eps,
            .mean = try channels(g, "clip.vision.image_mean", false),
            .stddev = try channels(g, "clip.vision.image_std", true),
        };
    }

    fn channels(g: *const core.Gguf, key: []const u8, positive: bool) ![3]f32 {
        const values = (g.get(key) orelse return error.MissingMetadata).asArr() orelse return error.InvalidVisionConfig;
        if (values.len != 3) return error.InvalidVisionConfig;
        var result: [3]f32 = undefined;
        for (&result, values) |*dst, value| {
            dst.* = @floatCast(value.asF64() orelse return error.InvalidVisionConfig);
            if (!std.math.isFinite(dst.* * 255) or (positive and dst.* <= 0)) return error.InvalidVisionConfig;
        }
        return result;
    }

    fn normalize(self: VisionConfig, channel: usize, value: f32) f32 {
        return (value - self.mean[channel] * 255) / (self.stddev[channel] * 255);
    }
};

pub const ImageEmbed = struct {
    n: usize,
    data: []f32,
    hash: u64,
    allocator: Allocator,

    pub fn deinit(self: *ImageEmbed) void {
        self.allocator.free(self.data);
        self.* = undefined;
    }
};

const Norm = struct { weight: u64, bias: u64 };
const Linear = struct { weight: u64, bias: u64 };
const Layer = struct {
    ln1: Norm,
    ln2: Norm,
    qkv: Linear,
    attn_out: Linear,
    up: Linear,
    down: Linear,
    ls1: u64,
    ls2: u64,
};

const Kernel = enum { ink_vit_gemm, ink_vit_ln, ink_vit_embed, ink_vit_rope, ink_vit_attn, ink_vit_merge };

pub const Vision = struct {
    config: VisionConfig,
    allocator: Allocator,
    gpu: *const cuda.Gpu,
    kernels: [@typeInfo(Kernel).@"enum".field_names.len]cuda.driver.CUfunction,
    bufs: std.ArrayList(cuda.DevBuf) = .empty,
    layers: []Layer,
    patch_w: u64 = undefined,
    kp: usize,
    pos: u64 = undefined,
    cls: u64 = undefined,
    cls_pos: u64 = undefined,
    pre: Norm = undefined,
    mm1: u64 = undefined,
    mm2: u64 = undefined,

    pub fn load(allocator: Allocator, io: std.Io, gpu: *const cuda.Gpu, path: []const u8) !Vision {
        var g = try core.Gguf.open(allocator, io, path);
        defer g.deinit(io);
        const cfg = try VisionConfig.fromGguf(&g);
        const k = 3 * cfg.patch * cfg.patch;
        var v: Vision = .{
            .config = cfg,
            .allocator = allocator,
            .gpu = gpu,
            .kernels = undefined,
            .layers = try allocator.alloc(Layer, cfg.n_layers),
            .kp = std.mem.alignForward(usize, k, 32),
        };
        errdefer v.deinit();
        const d = cfg.d;
        const ff = cfg.ff;
        var loader: Loader = .{ .vision = &v, .g = &g };

        const patch = try g.require("v.patch_embd.weight");
        const ps = cfg.patch;
        if (!std.mem.eql(u64, patch.dims, &.{ k, d }) and !std.mem.eql(u64, patch.dims, &.{ ps, ps, 3, d }))
            return error.InvalidVisionTensorShape;
        {
            const patch_weights = try allocator.alloc(f16, d * v.kp);
            defer allocator.free(patch_weights);
            try loader.convert(f16, patch, patch_weights, k, v.kp);
            v.patch_w = try loader.upload(std.mem.sliceAsBytes(patch_weights));
        }
        v.pos = try loader.putTensor(f32, try g.require("v.position_embd.weight"));
        v.cls = try loader.embedding("v.class_embd", d);
        v.cls_pos = try loader.embedding("v.class_position_embd.weight", d);
        v.pre = .{
            .weight = try loader.put(f32, "v.pre_ln.weight", &.{d}),
            .bias = try loader.put(f32, "v.pre_ln.bias", &.{d}),
        };
        v.mm1 = try loader.put(f16, "mm.1.weight", &.{ 4 * d, 4 * d });
        v.mm2 = try loader.put(f16, "mm.2.weight", &.{ 4 * d, cfg.n_out });

        for (v.layers, 0..) |*layer, i| {
            loader.layer = i;
            layer.* = .{
                .ln1 = try loader.norm("ln1", d),
                .ln2 = try loader.norm("ln2", d),
                .qkv = .{ .weight = try loader.qkv(f16, "weight", &.{ d, d }), .bias = try loader.qkv(f32, "bias", &.{d}) },
                .attn_out = try loader.linear("attn_out", d, d),
                .up = try loader.linear("ffn_up", d, ff),
                .down = try loader.linear("ffn_down", ff, d),
                .ls1 = try loader.put(f32, loader.name("ls1", "weight"), &.{d}),
                .ls2 = try loader.put(f32, loader.name("ls2", "weight"), &.{d}),
            };
        }

        try gpu.bind();
        inline for (@typeInfo(Kernel).@"enum".field_names, 0..) |name, i| {
            try gpu.cuda.call(.cuModuleGetFunction, .{ &v.kernels[i], gpu.module, name.ptr });
        }
        return v;
    }

    pub fn deinit(self: *Vision) void {
        for (self.bufs.items) |*buf| buf.deinit();
        self.bufs.deinit(self.allocator);
        self.allocator.free(self.layers);
        self.* = undefined;
    }

    pub fn gridFor(self: *const Vision, w: usize, h: usize) ImageGrid {
        return image.imageGrid(w, h, self.config.patch, self.config.merge, max_image_tokens);
    }

    pub fn nTokens(self: *const Vision, w: usize, h: usize) usize {
        return image.imageTokens(w, h, self.config.patch, self.config.merge, max_image_tokens);
    }

    pub fn encodeImage(self: *const Vision, img: *const Image) !ImageEmbed {
        if (img.width == 0 or img.height == 0 or img.width > image.max_dimension or img.height > image.max_dimension or
            img.rgb.len != img.width * img.height * 3)
            return error.InvalidImageBuffer;
        const grid = self.gridFor(img.width, img.height);
        var resized: ?Image = null;
        defer if (resized) |*img_buf| img_buf.deinit(self.allocator);
        if (grid.width != img.width or grid.height != img.height) resized = try img.resize(self.allocator, grid.width, grid.height);
        const rgb = if (resized) |img_buf| img_buf.rgb else img.rgb;
        const pix = try self.allocator.alloc(f32, rgb.len);
        defer self.allocator.free(pix);
        for (pix, rgb, 0..) |*out, value, i| out.* = self.config.normalize(i % 3, @floatFromInt(value));
        const pad = [3]f32{ self.config.normalize(0, -1), self.config.normalize(1, -1), self.config.normalize(2, -1) };
        var result = try self.encodePixels(grid.width, grid.height, grid.patch_cols, grid.patch_rows, pix, pad);
        result.hash = img.hash();
        return result;
    }

    pub fn encodePixels(self: *const Vision, w: usize, h: usize, wp: usize, hp: usize, pix: []const f32, pad: [3]f32) !ImageEmbed {
        const cfg = self.config;
        const ps = cfg.patch;
        const merge = cfg.merge;
        if (wp == 0 or hp == 0 or wp % merge != 0 or hp % merge != 0 or
            wp / merge > max_image_tokens / (hp / merge) or w == 0 or h == 0 or w > wp * ps or h > hp * ps or
            pix.len != try std.math.mul(usize, try std.math.mul(usize, w, h), 3))
            return error.InvalidVisionPixelGrid;

        const d = cfg.d;
        const np = wp * hp;
        const n = np + 1;
        const m = np / (merge * merge);
        const kp = self.kp;
        const patches = blk: {
            const data = try self.allocator.alloc(f16, try std.math.mul(usize, np, kp));
            defer self.allocator.free(data);
            for (0..hp) |py| {
                for (0..wp) |px| {
                    const row = data[(py * wp + px) * kp ..][0..kp];
                    for (0..3) |c| {
                        for (0..ps) |ky| {
                            const y = py * ps + ky;
                            for (0..ps) |kx| {
                                const x = px * ps + kx;
                                row[(c * ps + ky) * ps + kx] = @floatCast(if (x < w and y < h) pix[(y * w + x) * 3 + c] else pad[c]);
                            }
                        }
                    }
                    @memset(row[3 * ps * ps ..], 0);
                }
            }
            break :blk try self.gpu.upload(std.mem.sliceAsBytes(data));
        };
        var a = patches;
        defer a.deinit();
        var res = try self.gpu.allocUninit(n * d * @sizeOf(f32));
        defer res.deinit();
        var xn = try self.gpu.allocUninit(n * d * @sizeOf(f16));
        defer xn.deinit();
        var qkv = try self.gpu.allocUninit(n * 3 * d * @sizeOf(f16));
        defer qkv.deinit();
        var hid = try self.gpu.allocUninit(n * @max(cfg.ff, 4 * d) * @sizeOf(f16));
        defer hid.deinit();
        var out = try self.gpu.allocUninit(m * cfg.n_out * @sizeOf(f32));
        defer out.deinit();

        try self.gemm(a.ptr(), kp, .{ .weight = self.patch_w, .bias = 0 }, 0, res.sliceOffset(d * @sizeOf(f32)), np, d, .f32_out);
        try self.launch(.ink_vit_embed, .{ @intCast(n), 1 }, 256, .{
            res.ptr(), self.pos, i32From(cfg.grid), self.cls, self.cls_pos, i32From(wp), i32From(hp), i32From(d),
        });
        try self.layerNorm(n, res.ptr(), self.pre, 0, res.ptr());
        for (self.layers) |layer| {
            try self.layerNorm(n, res.ptr(), layer.ln1, xn.ptr(), 0);
            try self.gemm(xn.ptr(), d, layer.qkv, 0, qkv.ptr(), n, 3 * d, .f16_out);
            try self.launch(.ink_vit_rope, .{ @intCast(n), 1 }, 256, .{ qkv.ptr(), i32From(wp), @as(f32, 10000) });
            try self.launch(.ink_vit_attn, .{ @intCast((n + 63) / 64), @intCast(cfg.heads) }, 128, .{ qkv.ptr(), xn.ptr(), i32From(n) });
            try self.gemm(xn.ptr(), d, layer.attn_out, layer.ls1, res.ptr(), n, d, .residual);
            try self.layerNorm(n, res.ptr(), layer.ln2, xn.ptr(), 0);
            try self.gemm(xn.ptr(), d, layer.up, 0, hid.ptr(), n, cfg.ff, .gelu);
            try self.gemm(hid.ptr(), cfg.ff, layer.down, layer.ls2, res.ptr(), n, d, .residual);
        }
        try self.launch(.ink_vit_merge, .{ @intCast(m), 1 }, 256, .{ res.ptr(), hid.ptr(), i32From(wp), i32From(d) });
        try self.gemm(hid.ptr(), 4 * d, .{ .weight = self.mm1, .bias = 0 }, 0, qkv.ptr(), m, 4 * d, .gelu);
        try self.gemm(qkv.ptr(), 4 * d, .{ .weight = self.mm2, .bias = 0 }, 0, out.ptr(), m, cfg.n_out, .f32_out);
        return .{ .n = m, .data = try self.gpu.readF32(out.ptr(), m * cfg.n_out), .hash = 0, .allocator = self.gpu.allocator };
    }

    const Epilogue = enum(i32) { f16_out = 0, gelu = 1, residual = 2, f32_out = 3 };

    fn gemm(self: *const Vision, x: u64, k: usize, mat: Linear, scale: u64, out: u64, rows: usize, width: usize, mode: Epilogue) !void {
        try self.launch(.ink_vit_gemm, .{ @intCast(width / 128), @intCast((rows + 127) / 128) }, 256, .{
            x, i32From(k), mat.weight, mat.bias, scale, out, i32From(width), i32From(rows), i32From(k), @backingInt(mode),
        });
    }

    fn layerNorm(self: *const Vision, n: usize, res: u64, norm: Norm, out16: u64, out32: u64) !void {
        try self.launch(.ink_vit_ln, .{ @intCast(n), 1 }, 256, .{
            res, norm.weight, norm.bias, out16, out32, i32From(self.config.d), self.config.eps,
        });
    }

    fn launch(self: *const Vision, kernel: Kernel, grid: [2]u32, block: u32, args: anytype) !void {
        const types = comptime blk: {
            var types: [args.len]type = undefined;
            for (&types, 0..) |*T, i| T.* = @TypeOf(args[i]);
            break :blk types;
        };
        var values: @Tuple(&types) = args;
        var params: [args.len]*anyopaque = undefined;
        inline for (0..params.len) |i| params[i] = @ptrCast(&values[i]);
        try self.gpu.cuda.call(.cuLaunchKernel, .{
            self.kernels[@backingInt(kernel)], grid[0], grid[1], 1, block, 1, 1, 0, self.gpu.stream.handle, &params, null,
        });
    }
};

fn i32From(value: usize) i32 {
    return @intCast(value);
}

const Loader = struct {
    vision: *Vision,
    g: *const core.Gguf,
    layer: usize = 0,
    key: [80]u8 = undefined,

    fn name(self: *Loader, stem: []const u8, suffix: []const u8) []const u8 {
        return std.fmt.bufPrint(&self.key, "v.blk.{d}.{s}.{s}", .{ self.layer, stem, suffix }) catch unreachable;
    }

    fn upload(self: *Loader, data: []const u8) !u64 {
        const v = self.vision;
        try v.bufs.ensureUnusedCapacity(v.allocator, 1);
        const buf = try v.gpu.upload(data);
        v.bufs.appendAssumeCapacity(buf);
        return buf.ptr();
    }

    fn tensor(self: *const Loader, key: []const u8, shape: []const u64) !*const core.TensorInfo {
        const t = try self.g.require(key);
        if (!std.mem.eql(u64, t.dims, shape)) return error.InvalidVisionTensorShape;
        return t;
    }

    fn put(self: *Loader, comptime T: type, key: []const u8, shape: []const u64) !u64 {
        return self.putTensor(T, try self.tensor(key, shape));
    }

    fn embedding(self: *Loader, key: []const u8, width: usize) !u64 {
        const t = try self.g.require(key);
        if (!std.mem.eql(u64, t.dims, &.{width}) and !std.mem.eql(u64, t.dims, &.{ width, 1 }))
            return error.InvalidVisionTensorShape;
        return self.putTensor(f32, t);
    }

    fn putTensor(self: *Loader, comptime T: type, t: *const core.TensorInfo) !u64 {
        if ((T == f32 and t.ty == .f32) or (T == f16 and t.ty == .f16)) return self.upload(self.g.data(t));
        const cols: usize = @intCast(t.dims[0]);
        const data = try self.vision.allocator.alloc(T, @intCast(try t.nElements()));
        defer self.vision.allocator.free(data);
        try self.convert(T, t, data, cols, cols);
        return self.upload(std.mem.sliceAsBytes(data));
    }

    fn norm(self: *Loader, stem: []const u8, d: usize) !Norm {
        return .{
            .weight = try self.put(f32, self.name(stem, "weight"), &.{d}),
            .bias = try self.put(f32, self.name(stem, "bias"), &.{d}),
        };
    }

    fn linear(self: *Loader, stem: []const u8, rows_in: usize, rows_out: usize) !Linear {
        return .{
            .weight = try self.put(f16, self.name(stem, "weight"), &.{ rows_in, rows_out }),
            .bias = try self.put(f32, self.name(stem, "bias"), &.{rows_out}),
        };
    }

    fn qkv(self: *Loader, comptime T: type, suffix: []const u8, shape: []const u64) !u64 {
        const cols: usize = @intCast(shape[0]);
        const count = cols * if (shape.len == 1) @as(usize, 1) else @as(usize, @intCast(shape[1]));
        const data = try self.vision.allocator.alloc(T, 3 * count);
        defer self.vision.allocator.free(data);
        for ([_][]const u8{ "attn_q", "attn_k", "attn_v" }, 0..) |stem, i| {
            const t = try self.tensor(self.name(stem, suffix), shape);
            try self.convert(T, t, data[i * count ..][0..count], cols, cols);
        }
        return self.upload(std.mem.sliceAsBytes(data));
    }

    fn convert(self: *const Loader, comptime T: type, t: *const core.TensorInfo, dst: []T, cols: usize, stride: usize) !void {
        const raw = self.g.data(t);
        const block_cols, const block_bytes = try t.ty.block();
        if (cols % block_cols != 0) return error.InvalidVisionTensorShape;
        const row_bytes = cols / block_cols * block_bytes;
        for (0..dst.len / stride) |i| {
            const row = dst[i * stride ..][0..stride];
            const src = raw[i * row_bytes ..][0..row_bytes];
            switch (t.ty) {
                .f32 => for (row[0..cols], 0..) |*value, j| {
                    value.* = @floatCast(@as(f32, @bitCast(std.mem.readInt(u32, src[j * 4 ..][0..4], .little))));
                },
                .f16, .bf16 => for (row[0..cols], 0..) |*value, j| {
                    const bits = std.mem.readInt(u16, src[j * 2 ..][0..2], .little);
                    value.* = if (T == f16 and t.ty == .f16)
                        @bitCast(bits)
                    else
                        @floatCast(if (t.ty == .f16) codecs.f16ToF32(bits) else codecs.bf16ToF32(bits));
                },
                .q8_0 => for (0..cols / 32) |j| {
                    const block = src[j * 34 ..][0..34];
                    const scale = codecs.f16ToF32(std.mem.readInt(u16, block[0..2], .little));
                    for (row[j * 32 ..][0..32], block[2..]) |*value, q| {
                        value.* = @floatCast(scale * @as(f32, @floatFromInt(@as(i8, @bitCast(q)))));
                    }
                },
                else => return error.UnsupportedVisionTensorType,
            }
            @memset(row[cols..], 0);
        }
    }
};
