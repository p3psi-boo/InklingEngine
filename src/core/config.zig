const std = @import("std");
const Gguf = @import("gguf.zig").Gguf;
const Allocator = std.mem.Allocator;

pub const Pass = struct {
    slot: usize,
    phys: usize,
    pass: usize,
};

pub const Config = struct {
    n_embd: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    n_vocab: usize,
    n_vocab_unpadded: usize,
    n_phys: usize,
    n_expert: usize,
    n_expert_used: usize,
    n_ff_exp: usize,
    expert_weights_scale: f32,
    situ_beta: f32,
    situ_linear_beta: f32,
    rms_eps: f32,
    n_swa: usize,
    is_swa: []bool,
    n_conv: usize,
    attn_res_block: usize,
    n_rel: usize,
    rel_extent: usize,
    qk_clip: f32,
    rel_clip: f32,
    log_scale_floor: f32,
    log_scale_alpha: f32,
    final_softcap: f32,
    core_start: usize,
    core_end: usize,
    n_passes: usize,
    gate_rank: usize,
    context_length: usize,
    eos_token: u32,
    pad_token: ?u32,

    pub fn fromGguf(allocator: Allocator, g: *const Gguf) !Config {
        const arch = try g.getStr("general.architecture");
        const meta: Metadata = .{ .g = g, .merged = if (std.mem.eql(u8, arch, "inkling2_loop"))
            true
        else if (std.mem.eql(u8, arch, "inkling2"))
            false
        else
            return error.UnsupportedArchitecture };
        const block_count = try meta.int("block_count");
        const core_start = if (meta.merged) try meta.int("loop.start") else try meta.int("loop.core_start");
        const core_end = if (meta.merged) try meta.int("loop.end") else try meta.int("loop.core_end");
        const n_passes = if (meta.merged) try meta.int("loop.count") else try meta.int("num_loops");
        if (meta.merged) {
            if (g.get("inkling2_loop.loop.varying")) |v| {
                if (v == .bool and v.bool) return error.VariableLoopCount;
            }
        }
        if (n_passes < 2 or core_start >= core_end) return error.InvalidLoopLayout;
        const n_core = core_end - core_start;
        const extra = try std.math.mul(usize, n_passes - 1, n_core);
        const n_phys = if (meta.merged) block_count else std.math.sub(usize, block_count, extra) catch return error.InvalidLoopLayout;
        if (core_end > n_phys) return error.InvalidLoopLayout;
        const n_visit = try std.math.add(usize, n_phys, extra);

        const attn_res_block = try meta.int("attn_res.block_size");
        if (attn_res_block == 0 or core_start % attn_res_block != 0 or core_end % attn_res_block != 0)
            return error.MisalignedLoopCore;

        const pattern = try meta.integers(allocator, "attention.sliding_window_pattern");
        defer allocator.free(pattern);
        if (pattern.len != n_phys and pattern.len != n_visit) return error.InvalidSlidingWindowPattern;
        const is_swa = try allocator.alloc(bool, n_phys);
        errdefer allocator.free(is_swa);
        for (pattern, 0..) |s, i| {
            const phys = if (pattern.len == n_phys or i < core_start)
                i
            else if (i < core_end + extra)
                core_start + (i - core_start) % n_core
            else
                i - extra;
            is_swa[phys] = s != 0;
        }

        return .{
            .n_embd = try meta.int("embedding_length"),
            .n_head = try meta.headCount(allocator, "attention.head_count"),
            .n_head_kv = try meta.headCount(allocator, "attention.head_count_kv"),
            .head_dim = try meta.int("attention.key_length"),
            .n_vocab = try meta.int("vocab_size"),
            .n_vocab_unpadded = try meta.int("vocab_size_unpadded"),
            .n_phys = n_phys,
            .n_expert = try meta.int("expert_count"),
            .n_expert_used = try meta.int("expert_used_count"),
            .n_ff_exp = try meta.int("expert_feed_forward_length"),
            .expert_weights_scale = try meta.float("expert_weights_scale"),
            .situ_beta = try meta.float("activation.situ_beta"),
            .situ_linear_beta = try meta.float("activation.situ_linear_beta"),
            .rms_eps = try meta.float("attention.layer_norm_rms_epsilon"),
            .n_swa = try meta.int("attention.sliding_window"),
            .is_swa = is_swa,
            .n_conv = try meta.int("shortconv.l_cache"),
            .attn_res_block = attn_res_block,
            .n_rel = try meta.int("attention.relative_length"),
            .rel_extent = try meta.int("attention.relative_extent"),
            .qk_clip = try meta.float("attention.qk_clip"),
            .rel_clip = try meta.float("attention.relative_clip"),
            .log_scale_floor = try meta.float("attention.log_scale_floor"),
            .log_scale_alpha = try meta.float("attention.log_scale_alpha"),
            .final_softcap = meta.float("final_logit_softcapping") catch 0,
            .core_start = core_start,
            .core_end = core_end,
            .n_passes = n_passes,
            .gate_rank = try meta.int("loop.gate_rank"),
            .context_length = try meta.int("context_length"),
            .eos_token = @truncate(try g.getU64("tokenizer.ggml.eos_token_id")),
            .pad_token = if (g.getU64("tokenizer.ggml.padding_token_id")) |v| @truncate(v) else |_| null,
        };
    }

    pub fn deinit(self: *Config, allocator: Allocator) void {
        allocator.free(self.is_swa);
        self.* = undefined;
    }

    pub fn nCore(self: *const Config) usize {
        return self.core_end - self.core_start;
    }

    pub fn nSlots(self: *const Config) usize {
        return self.n_phys + (self.n_passes - 1) * self.nCore();
    }

    pub fn schedule(self: *const Config, allocator: Allocator) ![]Pass {
        const visits = try allocator.alloc(Pass, self.nSlots());
        var i: usize = 0;
        for (0..self.core_start) |phys| {
            visits[i] = .{ .slot = phys, .phys = phys, .pass = 0 };
            i += 1;
        }
        for (0..self.n_passes) |pass| {
            for (self.core_start..self.core_end) |phys| {
                const slot = if (pass == 0) phys else self.n_phys + (pass - 1) * self.nCore() + (phys - self.core_start);
                visits[i] = .{ .slot = slot, .phys = phys, .pass = pass };
                i += 1;
            }
        }
        for (self.core_end..self.n_phys) |phys| {
            visits[i] = .{ .slot = phys, .phys = phys, .pass = 0 };
            i += 1;
        }
        return visits;
    }
};

const Metadata = struct {
    g: *const Gguf,
    merged: bool,

    fn key(self: Metadata, comptime suffix: []const u8) []const u8 {
        return if (self.merged) "inkling2_loop." ++ suffix else "inkling2." ++ suffix;
    }

    fn int(self: Metadata, comptime suffix: []const u8) !usize {
        return std.math.cast(usize, try self.g.getU64(self.key(suffix))) orelse error.Overflow;
    }

    fn float(self: Metadata, comptime suffix: []const u8) !f32 {
        return @floatCast(try self.g.getF64(self.key(suffix)));
    }

    fn integers(self: Metadata, allocator: Allocator, comptime suffix: []const u8) ![]u64 {
        const v = self.g.get(self.key(suffix)) orelse return error.MissingMetadata;
        if (v.asArr()) |arr| {
            var list: std.ArrayList(u64) = .empty;
            errdefer list.deinit(allocator);
            for (arr) |item| {
                if (item.asU64()) |n| try list.append(allocator, n);
            }
            return list.toOwnedSlice(allocator);
        }
        return allocator.dupe(u64, &.{v.asU64() orelse 0});
    }

    fn headCount(self: Metadata, allocator: Allocator, comptime suffix: []const u8) !usize {
        const counts = try self.integers(allocator, suffix);
        defer allocator.free(counts);
        if (counts.len == 0) return error.MissingHeadCount;
        for (counts[1..]) |count| if (count != counts[0]) return error.InconsistentHeadCounts;
        return std.math.cast(usize, counts[0]) orelse error.Overflow;
    }
};
