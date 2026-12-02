pub const Ptrs8 = extern struct {
    p: [8]u64 = @splat(0),
};

pub const MvSeg = extern struct {
    qs: u64 = 0,
    d: u64 = 0,
    x: u64 = 0,
    y: u64 = 0,
    n: i32 = 0,
};

pub const Mv4 = extern struct {
    s: [4]MvSeg = @splat(.{}),
    nseg: i32 = 0,
    k: i32 = 0,
};

pub const MvSegB = extern struct {
    w: u64 = 0,
    x: u64 = 0,
    y: u64 = 0,
    n: i32 = 0,
    f32w: i32 = 0,
    sc: u64 = 0,
};

pub const LoraSeg = extern struct {
    a: u64 = 0,
    b: u64 = 0,
    xq: u64 = 0,
    xd: u64 = 0,
    y: u64 = 0,
    n: i32 = 0,
    ldy: i32 = 0,
};

pub const LoraArgs = extern struct {
    s: [4]LoraSeg = @splat(.{}),
    u: u64 = 0,
    nseg: i32 = 0,
    k: i32 = 0,
    r: i32 = 0,
    scale: f32 = 0,
};

pub const MvB4 = extern struct {
    s: [4]MvSegB = @splat(.{}),
    nseg: i32 = 0,
    k: i32 = 0,
};

pub const ExpW = extern struct {
    qs: u64 = 0,
    sc: u64 = 0,
    scale: u64 = 0,
    fmt: i32 = 0,
    erange: i32 = 0,
};

pub const MvSegQB = extern struct {
    qs: u64 = 0,
    d: u64 = 0,
    xq: u64 = 0,
    xd: u64 = 0,
    y: u64 = 0,
    n: i32 = 0,
    ldy: i32 = 0,
};

pub const MvQB4 = extern struct {
    s: [4]MvSegQB = @splat(.{}),
    nseg: i32 = 0,
    k: i32 = 0,
    t: i32 = 0,
};

pub const ConvCommit = extern struct {
    state: [64]u64 = @splat(0),
    x: [64]u64 = @splat(0),
    ch: [64]i32 = @splat(0),
};

pub const Ctrl4 = extern struct {
    c: [4]u64 = @splat(0),
    m: [4]u64 = @splat(0),
    wd: [4]u64 = @splat(0),
    wg: [4]u64 = @splat(0),
    wf: [4]u64 = @splat(0),
    g: [4]u64 = @splat(0),
    out: [4]u64 = @splat(0),
    n: i32 = 0,
    sd: [4]u64 = @splat(0),
    sg: [4]u64 = @splat(0),
    sf: [4]u64 = @splat(0),
};

pub const MixArgs = extern struct {
    st: [8]u64 = @splat(0),
    q: u64 = 0,
    out: u64 = 0,
    outn: u64 = 0,
    nw: [4]u64 = @splat(0),
    n: i32 = 0,
    nq: i32 = 0,
    d: i32 = 0,
    eps: f32 = 0,
};

pub const MvSegQ = extern struct {
    qs: u64 = 0,
    d: u64 = 0,
    xq: u64 = 0,
    xd: u64 = 0,
    y: u64 = 0,
    n: i32 = 0,
};

pub const MvQ4 = extern struct {
    s: [4]MvSegQ = @splat(.{}),
    nseg: i32 = 0,
    k: i32 = 0,
};

pub const MixArgsQ = extern struct {
    m: MixArgs = .{},
    xq: u64 = 0,
    xd: u64 = 0,
};

pub const NormQ4 = extern struct {
    x: [4]u64 = @splat(0),
    w: [4]u64 = @splat(0),
    y: [4]u64 = @splat(0),
    xq: [4]u64 = @splat(0),
    xd: [4]u64 = @splat(0),
};

pub const GemmSeg = extern struct {
    w: u64 = 0,
    wd: u64 = 0,
    x: u64 = 0,
    xd: u64 = 0,
    y: u64 = 0,
    n: i32 = 0,
    ldy: i32 = 0,
};

pub const GemmArgs = extern struct {
    s: [4]GemmSeg = @splat(.{}),
    nseg: i32 = 0,
    t: i32 = 0,
    k: i32 = 0,
};

pub const MvSegG = extern struct {
    w: u64 = 0,
    wd: u64 = 0,
    xq: u64 = 0,
    xd: u64 = 0,
    y: u64 = 0,
    n: i32 = 0,
    fmt: i32 = 0,
};

pub const MvGen = extern struct {
    s: [8]MvSegG = @splat(.{}),
    nseg: i32 = 0,
    k: i32 = 0,
};

pub const GemmSegG = extern struct {
    w: u64 = 0,
    wd: u64 = 0,
    x: u64 = 0,
    xd: u64 = 0,
    y: u64 = 0,
    n: i32 = 0,
    ldy: i32 = 0,
    fmt: i32 = 0,
    pad: i32 = 0,
};

pub const GemmGen = extern struct {
    s: [8]GemmSegG = @splat(.{}),
    nseg: i32 = 0,
    t: i32 = 0,
    k: i32 = 0,
};

fn assertLayout(comptime T: type, comptime size: usize, comptime offsets: anytype) void {
    if (@sizeOf(T) != size or @alignOf(T) != 8) @compileError(@typeName(T) ++ " has an incompatible CUDA layout");
    for (@typeInfo(@TypeOf(offsets)).@"struct".field_names) |name| {
        if (@offsetOf(T, name) != @field(offsets, name))
            @compileError(@typeName(T) ++ "." ++ name ++ " has an incompatible CUDA offset");
    }
}

comptime {
    assertLayout(Ptrs8, 64, .{ .p = 0 });
    assertLayout(MvSeg, 40, .{ .qs = 0, .d = 8, .x = 16, .y = 24, .n = 32 });
    assertLayout(Mv4, 168, .{ .s = 0, .nseg = 160, .k = 164 });
    assertLayout(MvSegB, 40, .{ .w = 0, .x = 8, .y = 16, .n = 24, .f32w = 28, .sc = 32 });
    assertLayout(LoraSeg, 48, .{ .a = 0, .b = 8, .xq = 16, .xd = 24, .y = 32, .n = 40, .ldy = 44 });
    assertLayout(LoraArgs, 216, .{ .s = 0, .u = 192, .nseg = 200, .k = 204, .r = 208, .scale = 212 });
    assertLayout(MvB4, 168, .{ .s = 0, .nseg = 160, .k = 164 });
    assertLayout(ExpW, 32, .{ .qs = 0, .sc = 8, .scale = 16, .fmt = 24, .erange = 28 });
    assertLayout(MvSegQB, 48, .{ .qs = 0, .d = 8, .xq = 16, .xd = 24, .y = 32, .n = 40, .ldy = 44 });
    assertLayout(MvQB4, 208, .{ .s = 0, .nseg = 192, .k = 196, .t = 200 });
    assertLayout(ConvCommit, 1280, .{ .state = 0, .x = 512, .ch = 1024 });
    assertLayout(Ctrl4, 328, .{ .c = 0, .m = 32, .wd = 64, .wg = 96, .wf = 128, .g = 160, .out = 192, .n = 224, .sd = 232, .sg = 264, .sf = 296 });
    assertLayout(MixArgs, 136, .{ .st = 0, .q = 64, .out = 72, .outn = 80, .nw = 88, .n = 120, .nq = 124, .d = 128, .eps = 132 });
    assertLayout(MvSegQ, 48, .{ .qs = 0, .d = 8, .xq = 16, .xd = 24, .y = 32, .n = 40 });
    assertLayout(MvQ4, 200, .{ .s = 0, .nseg = 192, .k = 196 });
    assertLayout(MixArgsQ, 152, .{ .m = 0, .xq = 136, .xd = 144 });
    assertLayout(NormQ4, 160, .{ .x = 0, .w = 32, .y = 64, .xq = 96, .xd = 128 });
    assertLayout(GemmSeg, 48, .{ .w = 0, .wd = 8, .x = 16, .xd = 24, .y = 32, .n = 40, .ldy = 44 });
    assertLayout(GemmArgs, 208, .{ .s = 0, .nseg = 192, .t = 196, .k = 200 });
    assertLayout(MvSegG, 48, .{ .w = 0, .wd = 8, .xq = 16, .xd = 24, .y = 32, .n = 40, .fmt = 44 });
    assertLayout(MvGen, 392, .{ .s = 0, .nseg = 384, .k = 388 });
    assertLayout(GemmSegG, 56, .{ .w = 0, .wd = 8, .x = 16, .xd = 24, .y = 32, .n = 40, .ldy = 44, .fmt = 48, .pad = 52 });
    assertLayout(GemmGen, 464, .{ .s = 0, .nseg = 448, .t = 452, .k = 456 });
}
