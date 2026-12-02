const std = @import("std");
const cuda = @import("cuda");

pub const Stage = enum {
    start,
    draft,
    draft_select,
    tree_lm_head,
    tree_commit,
    embed,
    mix_norm_qkv,
    mix_norm_qkv_gemm,
    controls,
    kv_write,
    attn_sliding,
    attn_full,
    attn_prefill,
    o_proj,
    o_proj_gemm,
    conv_res,
    router,
    router_sort,
    moe_compute,
    moe_prefill_gemm,
    moe_combine_conv,
    lm_head,
    sample,
};

pub const Timeline = struct {
    const Point = struct {
        event: cuda.Event,
        stage: Stage,
        kernel: ?cuda.Kernel,
    };

    gpu: *const cuda.Gpu,
    capture: bool,
    points: std.ArrayList(Point) = .empty,
    ms: std.EnumArray(Stage, f64) = .initFill(0),
    kernels_ms: std.EnumArray(cuda.Kernel, f64) = .initFill(0),

    pub fn deinit(self: *Timeline) void {
        for (self.points.items) |*point| point.event.deinit();
        self.points.deinit(self.gpu.allocator);
    }

    pub fn collect(self: *Timeline) !void {
        try self.points.items[self.points.items.len - 1].event.sync();
        for (self.points.items[0 .. self.points.items.len - 1], self.points.items[1..]) |prev, point| {
            if (point.stage == .start) continue;
            const ms = try prev.event.elapsedMs(point.event);
            self.ms.getPtr(point.stage).* += ms;
            if (point.kernel) |kernel| self.kernels_ms.getPtr(kernel).* += ms;
        }
    }
};

pub inline fn mark(prof: anytype, stage: Stage) !void {
    try markKernel(prof, stage, null);
}

pub inline fn markKernel(prof: anytype, stage: Stage, kernel: ?cuda.Kernel) !void {
    if (@TypeOf(prof) != @TypeOf(null)) {
        try prof.points.ensureUnusedCapacity(prof.gpu.allocator, 1);
        var event = try prof.gpu.createTimingEvent();
        errdefer event.deinit();
        if (prof.capture) try event.recordInGraph(prof.gpu.stream) else try event.record(prof.gpu.stream);
        prof.points.appendAssumeCapacity(.{ .event = event, .stage = stage, .kernel = kernel });
    }
}
