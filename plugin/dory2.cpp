/* dory2 -- NVIDIA Nemotron-Labs Dory 2.0 4B: a looped GDP / attention / relu^2 hybrid.
 *
 * 52 physical sublayers: an input block (14), a shared block (24) run `loops` times, an output
 * block (14). Weights are declared once per physical sublayer; every (loop, sublayer) has its own
 * recurrent state, conv window and KV cache, bound at its virtual index. The loop conditioning is a
 * function of (loops, loop) alone and arrives folded into [10, n] tables (prep.py): row
 * (K-1)K/2 + k. One rank. The recurrent state is kept per verified row, so drafts roll back.
 *
 * self-draft N: the model drafts for itself with one loop (NVIDIA's loop_draft) as a RAD_DRAFT_BLOCK
 * head. The input block does not depend on the loop count, so the draft path shares it with the
 * trunk: the context pass starts from the trunk's own input_h, and a draft round reads the trunk's
 * input-block state. The shared and output blocks have caches of their own, past the trunk's virtual
 * layers. A query pass runs N rounds of one row a sequence: round 0 takes the state of the committed
 * end (column 0 plus the accepted records) into a scratch, which the later rounds carry. */
#include <arch/rad_linear.h>
#include <arch/rad_calib_full.h>
#include "rad_spechub.h"
#include <memory>
#include <string>
#include <vector>
namespace dory2 {
using namespace rad::arch;
enum Kind { kGdp, kMlp, kAttn };
struct Layer {
    Kind kind = kMlp;
    bool cond = false;
    rad_weight gain = 0, shift = 0, gate = 0, adapt = 0;
    std::vector<rad_op> pre, scale, post;       /* one a table row this deployment uses */
    std::vector<rad_op> fdown, fup;             /* the same for a few rows: norm, adapter and quantiser in two launches */
    rad_op op_gateq = 0;
    LinearQ down{}, upw{};                      /* the adapter */
    LinearQ in{}, out{};
    rad_weight ab = 0, conv = 0, alog = 0, dtb = 0, norm = 0;
    int cs_in = -1, cs_out = -1;                /* calibration inputs (--calib-dir) */
    int dk = 0, dv = -1, ds = -1;               /* self-draft: op index, virtual layer, scratch index */
    rad_op op_conv1 = 0, op_gdp1 = 0;
    rad_op op_ab = 0, op_conv = 0, op_gdp = 0, op_gate = 0;
};
struct Model {
    Names nm{}; Geom g{};
    int n_in = 0, n_rec = 0, n_out = 0, loops = 4;
    int64_t HV = 0, SV = 0, HK = 0, SK = 0, H = 0, W = 0, rank = 0;
    std::vector<Layer> layers;
    rad_kvgroup kv = 0, kst = 0, kcv = 0;
    bool i8 = false; int64_t g8 = RAD_SCALE_GROUP;
    rad_buf x = 0, h0 = 0, st = 0, li = 0, u = 0, y = 0, dn = 0, up = 0, gin = 0, ab = 0, cv = 0, core = 0;
    rad_buf qkv = 0, q = 0, ffu = 0, fin = 0, lin = 0, logits = 0;
    ActQ act{}, go{}, at{}, ff{};
    QuantAct q_act{}, q_go{}, q_at{}, q_ff{};
    rad_weight token = 0, head = 0, fgain = 0, s_gain = 0, s_shift = 0, s_mix = 0, s_coef = 0, s_bias = 0;
    LinearQ s_proj{};
    ActQ li_act{};
    rad_op embed = 0, gather = 0, head_op = 0, op_adapt = 0, op_relu = 0, op_lift = 0, op_store = 0, op_attn = 0, op_final = 0;
    rad_op op_reluq = 0; rad_buf kn = 0;
    rad_op op_li = 0, op_copy = 0;
    std::vector<rad_op> seam_in, seam_out;
    CalibFull calib;
    /* self-draft */
    int draft = 0, depth = 0, last_state = 0;
    bool coupled = false;
    int64_t CD = 0;
    rad_kvgroup dkv = 0, dkst = 0, dkcv = 0, dwin = 0;
    rad_buf d_base = 0, d_form = 0, d_acc = 0, d_na = 0, d_tok = 0, d_cu = 0, d_sT = 0, d_uT = 0, d_sD = 0, d_uD = 0;
    rad_buf d_idx = 0, d_val = 0, d_prop = 0, d_logits = 0, d_scr = 0, d_cscr = 0, d_draws = 0, d_state = 0;
    rad_op op_note[2] = {}, op_keep = 0, op_top8 = 0, op_seam_d = 0;
    std::vector<rad_op> op_prep, op_put, op_couple;
    int64_t D = 0, DT = 0, S = 0, T = 0;        /* the trunk step the next context pass mirrors */
};
/* One pass over some rows: the trunk, the draft path's context, or a draft round. */
struct Pass { const RadBatch* b; int64_t T, S; int round = -1; bool draft = false; };
/* Steps of at most this many rows (decode) take the fused forms: a launch costs more than its work. */
constexpr int64_t kFew = 32;
static std::unique_ptr<Model> models[MAX_SLOTS];
static thread_local std::unique_ptr<Model> probe_model;

static rad_op d_pre(RadBuilder* b, const Geom& g, int row, rad_weight gain, rad_weight shift, rad_weight mix,
                    std::initializer_list<rad_buf> rd, rad_buf y) {
    const RadParam p[] = { RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd), RAD_INT("row", row),
                           RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16") };
    rad_weight w[3]; int n = 0;
    w[n++] = gain; if (shift) w[n++] = shift; if (mix) w[n++] = mix;
    return rw(b, rad_decl_op(b, "dory_pre", p, 5, w, n), rd, { y });
}
static rad_op d_elem(RadBuilder* b, const Geom& g, int kind, int64_t n, int row, std::initializer_list<rad_weight> ws,
                     std::initializer_list<rad_buf> rd, rad_buf y) {
    const RadParam p[] = { RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", n), RAD_INT("row", row),
                           RAD_INT("kind", kind), RAD_STR("dtype", "bf16") };
    return rw(b, rad_decl_op(b, "dory_elem", p, 5, ws.begin(), (int)ws.size()), rd, { y });
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->is_draft || ctx->rank < 0 || ctx->rank >= MAX_RANKS || rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;
    if (ctx->world_size > 1) { fprintf(stderr, "radiance: dory2: one card only (tp 1)\n"); return RAD_E_UNSUPPORTED; }
    auto& slot = ctx->shape_probe ? probe_model : models[rad_build_slot(ctx)];
    slot = std::make_unique<Model>();
    auto& m = *slot; auto& g = m.g;
    m.nm = Names(ctx->scope); auto& nm = m.nm;
    RAD_ARCH_TRY(geom_from(g, meta, ctx, "bf16", RAD_BF16));
    auto ci = [&](const char* k) { return rad_meta_geti(meta, k, 0); };
    m.n_in = (int)ci("n_input_layers"); m.n_rec = (int)ci("n_recurrent_layers"); m.n_out = (int)ci("n_output_layers");
    m.HV = ci("linear_num_value_heads"); m.SV = ci("linear_value_head_dim");
    m.HK = ci("linear_num_key_heads"); m.SK = ci("linear_key_head_dim");
    m.H = ci("linear_num_householder"); m.W = ci("linear_conv_kernel_dim"); m.rank = ci("loop_adapter_rank");
    const int maxl = (int)ci("loop_conditioning_max_loops");
    m.loops = (int)rad_param_geti(meta->options, meta->n_options, "loops", 4);
    std::vector<Kind> kind; bool ok = true;
    for_each_token(rad_meta_gets(meta, "layer_types", ""), [&](const char* t, size_t n) {
        const std::string k(t, n);
        if (k == "linear_attention") kind.push_back(kGdp); else if (k == "mlp") kind.push_back(kMlp);
        else if (k == "full_attention") kind.push_back(kAttn); else ok = false;
        return true;
    });
    if (!ok || (int64_t)kind.size() != g.n_layer || m.n_in + m.n_rec + m.n_out != g.n_layer || m.SV != 32 || m.SK != 64 ||
        m.H != 3 || m.W != 4 || m.HK < 1 || m.HV % m.HK || m.HV * m.SV != g.n_embd || m.rank < 1 || maxl != 4 ||
        m.loops < 1 || m.loops > maxl) {
        fprintf(stderr, "radiance: dory2: this checkpoint's geometry (or loops=%d) is not one the plugin serves\n", m.loops);
        return RAD_E_UNSUPPORTED;
    }
    if (ctx->max_spec > 6) {
        fprintf(stderr, "radiance: dory2: the recurrent state keeps replay records for 7 rows: at most 6 drafts (spec-ngram: 6)\n");
        return RAD_E_UNSUPPORTED;
    }
    const int64_t T = g.max_tok, E = g.n_embd, VD = m.HV * m.SV, KD = m.HK * m.SK;
    const int64_t CD = m.H * VD + (m.H + 1) * KD, R = maxl * (maxl + 1) / 2, F = g.n_ff;
    const int row0 = (m.loops - 1) * m.loops / 2;
    const int want = (int)rad_param_geti(meta->options, meta->n_options, "self-draft", 0);
    if (want > 0 && m.loops > 1 && rad_ctx_draft_head(ctx) && ctx->max_spec >= 2) {
        m.depth = ctx->max_spec; m.draft = std::min(want, m.depth); m.coupled = ctx->draft_coupling != 0;
    }
    const int64_t SQ = g.max_seqs;
    m.CD = CD;
    m.layers.resize((size_t)g.n_layer);
    /* The trunk's format, from the first MLP's down projection. */
    for (int l = 0; l < (int)g.n_layer; ++l) if (kind[l] == kMlp) {
        LinearQ& o = m.layers[l].out;
        RAD_ARCH_TRY(o.probe(b, nm, g, nm.f("blk.%d.ffn_down", l), { nm.ckpt("model.layers.%d.mixer.down_proj.weight", l) }));
        m.i8 = o.probed_i8; m.g8 = o.probed_g8; g.w_bf16 = !m.i8;
        break;
    }
    auto bf = [&](const char* n, std::initializer_list<int64_t> s, int fl = 0) { return decl_b(b, nm.f("%s", n), RAD_BF16, s, fl); };
    m.x = bf("residual", { T, E }, RAD_BUF_PERSIST); m.h0 = bf("input_h", { T, E }, RAD_BUF_PERSIST);
    m.st = bf("loop_state", { T, E }, RAD_BUF_PERSIST); m.li = bf("loop_input", { T, E }, RAD_BUF_PERSIST);
    m.u = bf("seam_u", { T, E }); m.y = bf("delta", { T, E });
    m.dn = bf("adapt_dn", { T, m.rank }); m.up = bf("adapt_up", { T, E });
    m.gin = bf("gdp_in", { T, CD + VD }); m.ab = bf("gdp_ab", { T, (m.H + 1) * m.HV });
    m.cv = bf("gdp_conv", { T, CD }); m.core = bf("gdp_core", { T, VD });
    m.qkv = bf("attn_qkv", { T, g.qkv_dim() }); m.q = bf("attn_q", { T, g.q_dim() }); m.ffu = bf("ffn_u", { T, F });
    m.fin = bf("final_hidden", { T, E }, RAD_BUF_PERSIST); m.lin = bf("logit_input", { g.max_logit_rows, E });
    m.logits = decl_b(b, nm.f("logits"), RAD_F32, { g.max_logit_rows, g.n_vocab });
    RAD_ARCH_TRY(rad_declare_logits(b, m.logits));
    m.act.x = bf("normed", { T, E }); m.go.x = bf("gdp_o", { T, VD }); m.at.x = bf("attn_out", { T, g.q_dim() }); m.ff.x = bf("ffn_a", { T, F });
    auto pair = [&](ActQ& a, const char* n, int64_t w) { return a.declare_pair(b, nm, g, n, w, 0, m.i8, m.g8, "had_quant_act_i8g"); };
    RAD_ARCH_TRY(pair(m.act, "normed", E)); RAD_ARCH_TRY(pair(m.go, "gdp_o", VD));
    RAD_ARCH_TRY(pair(m.at, "attn_out", g.q_dim())); RAD_ARCH_TRY(pair(m.ff, "ffn_a", F));
    {
        RadKVGroupDecl d{};
        d.kind = RAD_KV_FULL; d.dtype = rad_kv_cache_dtype(ctx, RAD_BF16); d.n_head_kv = g.n_head_kv; d.head_dim = g.head_dim;
        m.kv = rad_decl_kv_group(b, nm.f("kv_attn"), &d); g.kv_dtype = rad_dtype_name(d.dtype);
        d = {}; d.kind = RAD_KV_LINEAR; d.dtype = RAD_F32; d.n_head_kv = m.HV; d.state_dim[0] = m.SV; d.state_dim[1] = m.SK;
        m.kst = rad_decl_kv_group(b, nm.f("kv_gdp_state"), &d);
        d = {}; d.kind = RAD_KV_CONV; d.dtype = RAD_BF16; d.n_head_kv = 1; d.head_dim = CD; d.conv_width = m.W;
        m.kcv = rad_decl_kv_group(b, nm.f("kv_gdp_conv"), &d);
        if (!m.kv || !m.kst || !m.kcv) return RAD_E_INVAL;
        if (m.draft) {
            d = {}; d.kind = RAD_KV_FULL; d.dtype = rad_kv_cache_dtype(ctx, RAD_BF16); d.n_head_kv = g.n_head_kv; d.head_dim = g.head_dim;
            m.dkv = rad_decl_kv_group(b, nm.f("draft_attn"), &d);
            d = {}; d.kind = RAD_KV_LINEAR; d.dtype = RAD_F32; d.n_head_kv = m.HV; d.state_dim[0] = m.SV; d.state_dim[1] = m.SK;
            m.dkst = rad_decl_kv_group(b, nm.f("draft_gdp_state"), &d);
            d = {}; d.kind = RAD_KV_CONV; d.dtype = RAD_BF16; d.n_head_kv = 1; d.head_dim = CD; d.conv_width = m.W;
            m.dkcv = rad_decl_kv_group(b, nm.f("draft_gdp_conv"), &d);
            /* Nothing reads this window. With checkpoint-draft-window it makes the core save a
             * checkpoint behind the context pass, so a prefix hit restores a current draft state. */
            d = {}; d.kind = RAD_KV_WINDOW; d.dtype = RAD_BF16; d.n_head_kv = 1; d.head_dim = 16; d.window = 16;
            m.dwin = rad_decl_kv_group(b, nm.f("draft_mark"), &d);
            if (!m.dkv || !m.dkst || !m.dkcv || !m.dwin) return RAD_E_INVAL;
        }
    }
    auto f32w = [&](const char* dn, const char* src, std::initializer_list<int64_t> s, RadWeightGroup gr) -> rad_weight {
        if (map_copy(b, dn, src) < 0) return 0;
        return decl_w(b, dn, RAD_F32, s, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, gr);
    };
    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"), nm.ckpt("model.embed_tokens.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output.weight"), nm.ckpt("lm_head.weight")));
    m.token = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, { g.n_vocab, E }, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    m.head = decl_w(b, nm.f("output.weight"), weight_codes_dtype(b, nm.f("output.weight"), RAD_BF16), { g.n_vocab, E }, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    m.fgain = f32w(nm.f("output_norm.weight"), nm.ckpt("model.norm_f.weight"), { E }, grp_model());
    m.s_gain = f32w(nm.f("seam.gain"), nm.ckpt("model.seam.gain"), { R, E }, grp_model());
    m.s_shift = f32w(nm.f("seam.shift"), nm.ckpt("model.seam.shift"), { R, E }, grp_model());
    m.s_mix = f32w(nm.f("seam.mix"), nm.ckpt("model.seam.mix"), { R, E }, grp_model());
    m.s_coef = f32w(nm.f("seam.coef"), nm.ckpt("model.seam.coef"), { R, E }, grp_model());
    m.s_bias = f32w(nm.f("seam.bias"), nm.ckpt("model.seam.bias"), { E }, grp_model());
    if (!m.token || !m.head || !m.fgain || !m.s_gain || !m.s_shift || !m.s_mix || !m.s_coef || !m.s_bias) return RAD_E_INVAL;
    m.embed = rw(b, RAD_OP(b, "embed_lookup", RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", E), RAD_INT("n_vocab", g.n_vocab),
                 RAD_STR("dtype", "bf16"), RAD_INT("vocab_offset", 0)), RAD_WEIGHTS(m.token)), {}, { m.x });
    Geom gb = g; gb.w_bf16 = true;                 /* adapters, a/b and the seam stay bf16 */
    /* seam */
    m.op_copy = cast_op(b, T, E, "bf16", "bf16", m.x, m.st);
    m.op_li = d_elem(b, g, 2, E, 0, {}, { m.st, m.h0 }, m.li);
    m.li_act.x = m.li;
    RAD_ARCH_TRY(m.s_proj.declare(b, nm, gb, nm.f("seam_proj"), E, E, RAD_SHARD_NONE, grp_model(),
                                  { nm.ckpt("model.state_update.proj.weight") }, m.li_act, m.u));
    for (int k = 0; k < m.loops; ++k) {
        m.seam_in.push_back(k ? d_pre(b, g, row0 + k, m.s_gain, m.s_shift, m.s_mix, { m.li, m.h0 }, m.x) : cast_op(b, T, E, "bf16", "bf16", m.li, m.x));
        m.seam_out.push_back(d_elem(b, g, 4, E, row0 + k, { m.s_coef, m.s_bias }, { m.st, m.x, m.u }, m.st));
    }
    if (m.draft) m.op_seam_d = d_elem(b, g, 4, E, 0, { m.s_coef, m.s_bias }, { m.st, m.x, m.u }, m.st);
    /* shared ops */
    m.op_adapt = d_elem(b, g, 2, E, 0, {}, { m.act.x, m.up }, m.act.x);
    m.op_relu = d_elem(b, g, 3, F, 0, {}, { m.ffu }, m.ff.x);
    RAD_ARCH_TRY(m.q_act.declare(b, g, m.act, E)); RAD_ARCH_TRY(m.q_go.declare(b, g, m.go, VD));
    RAD_ARCH_TRY(m.q_at.declare(b, g, m.at, g.q_dim())); RAD_ARCH_TRY(m.q_ff.declare(b, g, m.ff, F));
    if (m.i8) {
        m.kn = decl_b(b, nm.f("norm_k"), RAD_F32, { kFew }, RAD_BUF_PERSIST);
        m.op_reluq = rw(b, RAD_OP(b, "dory_reluq", RAD_PARAMS(RAD_RANGE("M", 1, kFew), RAD_INT("n", F), RAD_INT("group", m.g8), RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS),
                        { m.ffu }, { m.ff.cq(), m.ff.cs() });
        if (!m.op_reluq) return RAD_E_INVAL;
    }
    m.op_lift = cast_op(b, T, g.q_dim(), "bf16", "bf16", m.qkv, m.q);
    m.op_attn = rw(b, rad_decl_op(b, "attn_paged", RAD_PARAMS(RAD_RANGE("q_len", 1, T), RAD_INT("head_dim", g.head_dim),
                   RAD_INT("gqa", g.gqa()), RAD_INT("causal", 1), RAD_INT("window", 0), RAD_INT("n_head", g.n_head),
                   RAD_INT("block_size", RAD_KV_BLOCK), RAD_INT("max_seqs", g.max_seqs), RAD_INT("max_ctx", g.max_ctx),
                   RAD_STR("q_dtype", "bf16"), RAD_STR("kv_dtype", g.kv_dtype)), RAD_NOWEIGHTS), { m.q }, { m.at.x });
    if (m.draft)                                   /* never issued: draft_mark takes its block size from it */
        rw(b, rad_decl_op(b, "attn_paged", RAD_PARAMS(RAD_RANGE("q_len", 1, T), RAD_INT("head_dim", g.head_dim),
           RAD_INT("gqa", g.gqa()), RAD_INT("causal", 1), RAD_INT("window", 0), RAD_INT("n_head", g.n_head),
           RAD_INT("block_size", RAD_KV_BLOCK), RAD_INT("max_seqs", g.max_seqs), RAD_INT("max_ctx", g.max_ctx),
           RAD_STR("q_dtype", "bf16"), RAD_STR("kv_dtype", g.kv_dtype)), RAD_NOWEIGHTS), { m.q }, { m.at.x });
    RAD_ARCH_TRY(m.calib.begin(b, nm, g, ctx, g.n_layer, F, F));
    if (m.calib.on && m.i8) { fprintf(stderr, "radiance: dory2: calibrate the bf16 container\n"); return RAD_E_UNSUPPORTED; }
    bool stored = false;
    auto fused = [&](Layer& y, int row) {
        const RadParam p[] = { RAD_RANGE("M", 1, kFew), RAD_INT("n", E), RAD_INT("rank", m.rank), RAD_INT("row", row), RAD_INT("group", m.g8),
                               RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16") };
        const rad_weight wd[] = { y.gain, y.shift, y.down.w, y.adapt }, wu[] = { y.gain, y.shift, y.upw.w };
        if (y.cond) y.fdown.push_back(rw(b, rad_decl_op(b, "dory_down", p, 7, wd, 4), { m.x }, { m.dn, m.kn }));
        y.fup.push_back(rw(b, rad_decl_op(b, "dory_upq", p, 7, wu, y.cond ? 3 : 1), { m.x, m.dn, m.kn }, { m.act.x, m.act.cq(), m.act.cs() }));
        return (y.cond && !y.fdown.back()) || !y.fup.back() ? RAD_E_INVAL : RAD_OK;
    };
    int ngdp = 0, dvn = m.n_in + m.loops * m.n_rec + m.n_out;
    if (m.draft) {
        auto pb = [&](const char* n, uint32_t t, std::initializer_list<int64_t> s) { return decl_b(b, nm.f("%s", n), t, s, RAD_BUF_PERSIST); };
        for (int l = 0; l < (int)g.n_layer; ++l) { if (kind[l] == kGdp) ++ngdp; if (kind[l] != kMlp) m.last_state = l; }
        m.d_base = pb("draft_base", RAD_I32, { SQ }); m.d_form = pb("draft_form", RAD_I32, { SQ });
        m.d_acc = pb("draft_acc", RAD_I32, { SQ }); m.d_na = pb("draft_na", RAD_I32, { SQ });
        m.d_tok = pb("draft_tok", RAD_I32, { SQ }); m.d_cu = pb("draft_cu", RAD_I32, { SQ + 1 });
        m.d_sT = pb("draft_slot_t", RAD_I32, { SQ }); m.d_uT = pb("draft_used_t", RAD_I32, { SQ });
        m.d_sD = pb("draft_slot_d", RAD_I32, { SQ }); m.d_uD = pb("draft_used_d", RAD_I32, { SQ });
        m.d_idx = pb("draft_idx", RAD_I32, { SQ, 8 }); m.d_val = pb("draft_val", RAD_F32, { SQ, 8 });
        m.d_prop = pb("draft_proposal", RAD_I32, { SQ, m.depth }); m.d_logits = pb("draft_logits", RAD_F32, { SQ, g.n_vocab });
        m.d_scr = pb("draft_state", RAD_F32, { ngdp * SQ, m.HV * m.SV * m.SK }); m.d_cscr = pb("draft_conv", RAD_BF16, { ngdp * SQ, CD * (m.W - 1) });
        for (int f = 0; f < 2; ++f)
            m.op_note[f] = rw(b, RAD_OP(b, "dory_note", RAD_PARAMS(RAD_RANGE("M", 1, SQ), RAD_INT("form", f)), RAD_NOWEIGHTS), {}, { m.d_base, m.d_form, m.d_acc });
        for (int r = 0; r < m.depth; ++r) {
            if (r < m.draft)
                m.op_prep.push_back(rw(b, RAD_OP(b, "dory_round", RAD_PARAMS(RAD_RANGE("M", 1, SQ), RAD_INT("round", r)), RAD_NOWEIGHTS),
                                       { m.d_prop, m.d_base, m.d_form }, { m.d_tok, m.d_na, m.d_cu, m.d_sT, m.d_uT, m.d_sD, m.d_uD }));
            m.op_put.push_back(rw(b, RAD_OP(b, "dory_put", RAD_PARAMS(RAD_RANGE("M", 1, SQ), RAD_INT("round", r)), RAD_NOWEIGHTS), { m.d_idx }, { m.d_prop }));
        }
        m.op_top8 = rw(b, RAD_OP(b, "dory_top8", RAD_PARAMS(RAD_RANGE("M", 1, SQ), RAD_INT("n", g.n_vocab)), RAD_NOWEIGHTS), { m.d_logits }, { m.d_idx, m.d_val });
        if (m.coupled) {
            if (!rad_op_declared(b, "mtp_couple_propose")) { fprintf(stderr, "radiance: dory2: draft-coupling needs the spechub kernels\n"); return RAD_E_UNSUPPORTED; }
            m.d_draws = pb("mtp_couple_draws", RAD_U32, { SQ, (int64_t)RAD_MTP_COUPLE_DRAW_WORDS });
            m.d_state = pb("mtp_couple_state", RAD_U32, { m.depth, SQ, (int64_t)RAD_MTP_COUPLE_STATE_WORDS });
        }
        for (int r = 0; m.coupled && r < m.depth; ++r)
            m.op_couple.push_back(rw(b, RAD_OP(b, "mtp_couple_propose", RAD_PARAMS(RAD_RANGE("M", 1, SQ), RAD_INT("n_vocab", g.n_vocab),
                RAD_INT("round", r + 1), RAD_INT("max_rounds", m.depth)), RAD_NOWEIGHTS), { m.d_idx, m.d_val, m.d_draws }, { m.d_idx, m.d_state }));
        RadDrafterDecl dd{};
        dd.name = "dory-1-loop"; dd.kind = RAD_DRAFT_BLOCK; dd.depth = m.depth; dd.block = m.depth;
        dd.proposal = m.d_prop; dd.proposal_pitch = m.depth; dd.mask_token = 0; dd.window = 0;
        RAD_ARCH_TRY(rad_declare_drafter(b, &dd));
    }
    int gi = 0;
    for (int l = 0; l < (int)g.n_layer; ++l) {
        Layer& y = m.layers[l]; const auto gr = grp_layer(l);
        y.kind = kind[l]; y.cond = l >= m.n_in;
        const bool rec = y.cond && l < m.n_in + m.n_rec;
        const char *mx = nm.ckpt("model.layers.%d.mixer", l), *lc = nm.ckpt("model.layers.%d.loop_conditioning", l);
        for (int k = 0; k < (rec ? m.loops : 1); ++k) {
            const int v = l < m.n_in ? l : rec ? l + k * m.n_rec : l + (m.loops - 1) * m.n_rec;
            if (y.kind == kAttn) RAD_ARCH_TRY(rad_bind_layer_kv(b, v, m.kv));
            if (y.kind == kGdp) { RAD_ARCH_TRY(rad_bind_layer_kv(b, v, m.kst)); RAD_ARCH_TRY(rad_bind_layer_kv(b, v, m.kcv)); }
        }
        if (m.draft) {
            if (y.kind == kGdp) y.ds = gi++;
            y.dv = l;                                       /* the input block reads the trunk's caches */
            if (y.cond && y.kind != kMlp) {
                y.dv = dvn++;
                if (y.kind == kAttn) RAD_ARCH_TRY(rad_bind_layer_kv(b, y.dv, m.dkv));
                else { RAD_ARCH_TRY(rad_bind_layer_kv(b, y.dv, m.dkst)); RAD_ARCH_TRY(rad_bind_layer_kv(b, y.dv, m.dkcv)); }
            }
        }
        if (!y.cond) {
            y.gain = f32w(nm.f("blk.%d.norm.weight", l), nm.ckpt("model.layers.%d.norm.weight", l), { E }, gr);
            y.pre.push_back(d_pre(b, g, 0, y.gain, 0, 0, { m.x }, m.act.x));
            if (m.i8) RAD_ARCH_TRY(fused(y, 0));
            y.post.push_back(d_elem(b, g, 2, E, 0, {}, { m.x, m.y }, m.x));
        } else {
            y.gain = f32w(nm.f("blk.%d.cond_gain", l), nm.ckpt("%s.gain", lc), { R, E }, gr);
            y.shift = f32w(nm.f("blk.%d.cond_shift", l), nm.ckpt("%s.shift", lc), { R, E }, gr);
            y.gate = f32w(nm.f("blk.%d.cond_gate", l), nm.ckpt("%s.gate", lc), { R, E }, gr);
            y.adapt = f32w(nm.f("blk.%d.cond_adapter", l), nm.ckpt("%s.adapter", lc), { R, m.rank }, gr);
            if (!y.gain || !y.shift || !y.gate || !y.adapt) return RAD_E_INVAL;
            ActQ ax{}, ad{}; ax.x = m.act.x; ad.x = m.dn;
            RAD_ARCH_TRY(y.down.declare(b, nm, gb, nm.f("blk.%d.adapter_down", l), m.rank, E, RAD_SHARD_NONE, gr, { nm.ckpt("%s.down_proj.weight", lc) }, ax, m.dn));
            RAD_ARCH_TRY(y.upw.declare(b, nm, gb, nm.f("blk.%d.adapter_up", l), E, m.rank, RAD_SHARD_NONE, gr, { nm.ckpt("%s.up_proj.weight", lc) }, ad, m.up));
            for (int k = rec ? 0 : m.loops - 1; k < m.loops; ++k) {
                y.pre.push_back(d_pre(b, g, row0 + k, y.gain, y.shift, 0, { m.x }, m.act.x));
                if (m.i8) RAD_ARCH_TRY(fused(y, row0 + k));
                y.scale.push_back(d_elem(b, g, 0, m.rank, row0 + k, { y.adapt }, { m.dn }, m.dn));
                y.post.push_back(d_elem(b, g, 1, E, row0 + k, { y.gate }, { m.x, m.y }, m.x));
            }
            if (m.draft) {
                y.dk = (int)y.pre.size();
                y.pre.push_back(d_pre(b, g, 0, y.gain, y.shift, 0, { m.x }, m.act.x));
                if (m.i8) RAD_ARCH_TRY(fused(y, 0));
                y.scale.push_back(d_elem(b, g, 0, m.rank, 0, { y.adapt }, { m.dn }, m.dn));
                y.post.push_back(d_elem(b, g, 1, E, 0, { y.gate }, { m.x, m.y }, m.x));
            }
        }
        if (y.kind == kMlp) {
            RAD_ARCH_TRY(y.in.declare(b, nm, g, nm.f("blk.%d.ffn_up", l), F, E, RAD_SHARD_ROW, gr, { nm.ckpt("%s.up_proj.weight", mx) }, m.act, m.ffu));
            RAD_ARCH_TRY(y.out.declare(b, nm, g, nm.f("blk.%d.ffn_down", l), E, F, RAD_SHARD_COL, gr, { nm.ckpt("%s.down_proj.weight", mx) }, m.ff, m.y));
        } else if (y.kind == kAttn) {
            RAD_ARCH_TRY(y.in.declare(b, nm, g, nm.f("blk.%d.attn_qkv", l), g.qkv_dim(), E, RAD_SHARD_ROW, gr,
                { nm.ckpt("%s.q_proj.weight", mx), nm.ckpt("%s.k_proj.weight", mx), nm.ckpt("%s.v_proj.weight", mx) }, m.act, m.qkv));
            RAD_ARCH_TRY(y.out.declare(b, nm, g, nm.f("blk.%d.attn_output", l), E, g.q_dim(), RAD_SHARD_COL, gr, { nm.ckpt("%s.o_proj.weight", mx) }, m.at, m.y));
            if (!stored) {
                stored = true;
                m.op_store = rw(b, RAD_OP(b, "kv_store", RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", g.head_dim), RAD_INT("n_head_kv", g.n_head_kv),
                    RAD_INT("block_size", rad_kv_block_size(b, m.kv)), RAD_STR("kv_dtype", g.kv_dtype)), RAD_NOWEIGHTS), { m.qkv }, {});
            }
        } else {
            RAD_ARCH_TRY(y.in.declare(b, nm, g, nm.f("blk.%d.gdp_in", l), CD + VD, E, RAD_SHARD_ROW, gr,
                { nm.ckpt("%s.v_proj.weight", mx), nm.ckpt("%s.k_proj.weight", mx), nm.ckpt("%s.q_proj.weight", mx), nm.ckpt("%s.z_proj.weight", mx) }, m.act, m.gin));
            RAD_ARCH_TRY(y.out.declare(b, nm, g, nm.f("blk.%d.gdp_out", l), E, VD, RAD_SHARD_COL, gr, { nm.ckpt("%s.out_proj.weight", mx) }, m.go, m.y));
            const char *an = nm.f("blk.%d.gdp_ab.weight", l), *cn = nm.f("blk.%d.gdp_conv1d.weight", l);
            RAD_ARCH_TRY(map_concat(b, an, { nm.ckpt("%s.a_proj.weight", mx), nm.ckpt("%s.b_proj.weight", mx) }, 0));
            RAD_ARCH_TRY(map_copy(b, cn, nm.ckpt("%s.conv1d.weight", mx)));
            y.ab = decl_w(b, an, RAD_BF16, { (m.H + 1) * m.HV, E }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, gr);
            y.conv = decl_w(b, cn, RAD_BF16, { CD, m.W }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, gr);
            y.alog = f32w(nm.f("blk.%d.gdp_a_log", l), nm.ckpt("%s.A_log", mx), { m.HV }, gr);
            y.dtb = f32w(nm.f("blk.%d.gdp_dt.bias", l), nm.ckpt("%s.dt_bias", mx), { m.HV }, gr);
            y.norm = f32w(nm.f("blk.%d.gdp_norm.weight", l), nm.ckpt("%s.norm.weight", mx), { VD }, gr);
            if (!y.ab || !y.conv || !y.alog || !y.dtb || !y.norm) return RAD_E_INVAL;
            y.op_ab = rw(b, RAD_OP(b, "gemm_nt", RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("N", (m.H + 1) * m.HV), RAD_INT("K", E), RAD_STR("dtype", "bf16")),
                         RAD_WEIGHTS(y.ab)), { m.act.x }, { m.ab });
            y.op_conv = rw(b, RAD_OP(b, "ple_conv", RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", CD), RAD_INT("width", m.W), RAD_INT("dilation", 1),
                           RAD_STR("dtype", "bf16")), RAD_WEIGHTS(y.conv)), { m.gin }, { m.cv });
            y.op_gdp = rw(b, RAD_OP(b, "dory_gdp", RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("heads", m.HV), RAD_INT("key_heads", m.HK),
                          RAD_INT("householder", m.H), RAD_STR("dtype", "bf16")), RAD_WEIGHTS(y.alog, y.dtb)), { m.cv, m.ab }, { m.core });
            if (m.draft) {
                y.op_conv1 = rw(b, RAD_OP(b, "dory_conv1", RAD_PARAMS(RAD_RANGE("M", 1, SQ), RAD_INT("n", CD), RAD_INT("width", m.W), RAD_STR("dtype", "bf16")),
                                RAD_WEIGHTS(y.conv)), { m.gin, m.d_na, m.d_cscr }, { m.d_cscr, m.cv });
                y.op_gdp1 = rw(b, RAD_OP(b, "dory_gdp1", RAD_PARAMS(RAD_RANGE("M", 1, SQ), RAD_INT("heads", m.HV), RAD_INT("key_heads", m.HK),
                                RAD_INT("householder", m.H), RAD_STR("dtype", "bf16")), RAD_WEIGHTS(y.alog, y.dtb)), { m.cv, m.ab, m.d_na, m.d_scr }, { m.d_scr, m.core });
                if (!y.op_conv1 || !y.op_gdp1) return RAD_E_INVAL;
            }
            y.op_gate = rw(b, RAD_OP(b, "dory_gate", RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", VD), RAD_INT("group", VD / m.HK),
                           RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")), RAD_WEIGHTS(y.norm)), { m.gin, m.core }, { m.go.x });
            if (m.i8) {
                y.op_gateq = rw(b, RAD_OP(b, "dory_gateq", RAD_PARAMS(RAD_RANGE("M", 1, kFew), RAD_INT("n", VD), RAD_INT("ngroup", VD / m.HK), RAD_INT("group", m.g8),
                                RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")), RAD_WEIGHTS(y.norm)), { m.gin, m.core }, { m.go.cq(), m.go.cs() });
                if (!y.op_gateq) return RAD_E_INVAL;
            }
            if (!y.op_ab || !y.op_conv || !y.op_gdp || !y.op_gate) return RAD_E_INVAL;
        }
        if (m.calib.records(l)) {              /* summed over the loops: the weights are shared */
            const char* in = nm.f(kind[l] == kMlp ? "blk.%d.ffn_up" : kind[l] == kAttn ? "blk.%d.attn_qkv" : "blk.%d.gdp_in", l);
            const char* on = nm.f(kind[l] == kMlp ? "blk.%d.ffn_down" : kind[l] == kAttn ? "blk.%d.attn_output" : "blk.%d.gdp_out", l);
            const rad_buf ob = kind[l] == kMlp ? m.ff.x : kind[l] == kAttn ? m.at.x : m.go.x;
            const int64_t ok = kind[l] == kMlp ? F : kind[l] == kAttn ? g.q_dim() : VD;
            y.cs_in = (int)m.calib.sites.size();  RAD_ARCH_TRY(m.calib.site(b, g, l, in, in, m.act.x, E, E));
            y.cs_out = (int)m.calib.sites.size(); RAD_ARCH_TRY(m.calib.site(b, g, l, on, on, ob, ok, ok));
        }
    }
    if (m.draft) RAD_ARCH_TRY(rad_bind_layer_kv(b, dvn, m.dwin));
    m.op_final = d_pre(b, g, 0, m.fgain, 0, 0, { m.x }, m.fin);
    m.gather = rw(b, RAD_OP(b, "gather_rows", RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", E), RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS), { m.fin }, { m.lin });
    m.head_op = rw(b, RAD_OP(b, "logits_gemm", RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n_vocab", g.n_vocab), RAD_INT("n_embd", E),
                   RAD_STR("dtype", "bf16")), RAD_WEIGHTS(m.head)), { m.lin }, { m.logits });
    if (!m.embed || !m.op_final || !m.gather || !m.head_op || !m.op_attn || !m.op_store) return RAD_E_INVAL;
    rad_note(b, "Dory 2.0 (dory2): %d loops, %d sublayers a token, trunk %s", m.loops, m.n_in + m.loops * m.n_rec + m.n_out, m.i8 ? "int8/int4" : "bf16");
    if (m.draft) rad_note(b, "Dory 2.0 (dory2): drafts for itself with 1 loop, %d a step of a window of %d%s", m.draft, m.depth, m.coupled ? ", coupled" : "");
    return RAD_OK;
}

static void dump(RadCtx* c, const RadBatch* batch, rad_buf x, int64_t E, int at) {
    static const char* dir = std::getenv("DORY_DUMP");
    if (!dir || !*dir) return;
    std::vector<uint16_t> h((size_t)(batch->n_tok * E));
    if (rad_memcpy_async(h.data(), rad_buf_ptr(c, x), (int64_t)h.size() * 2, rad_stream(c)) < 0) return;
    rad_stream_sync(rad_stream(c));
    char p[512]; std::snprintf(p, sizeof p, "%s/s%d.t%lld.v%d.bf16", dir, batch->step, (long long)batch->n_tok, at);
    if (FILE* f = std::fopen(p, "wb")) { std::fwrite(h.data(), 2, h.size(), f); std::fclose(f); }
}
/* A slice of a persistent [layer * max_seqs, w] scratch, flat. */
static RadOperand scratch(RadCtx* c, rad_buf h, uint32_t dt, int64_t esz, int64_t at, int64_t rows, int64_t w) {
    return praw((char*)rad_buf_ptr(c, h) + at * w * esz, dt, rows * w);
}
static void sublayer(RadCtx* c, const Pass& P, const Model& m, int l, int k, int v, bool state_only = false) {
    const RadBatch* batch = P.b;
    const Layer& y = m.layers[l]; const Geom& g = m.g; const int64_t T = P.T, E = g.n_embd;
    const bool own = P.draft && y.cond, q = P.round >= 0;     /* the draft path's caches; a draft round */
    const rad_kvgroup gkv = own ? m.dkv : m.kv, gst = own ? m.dkst : m.kst, gcv = own ? m.dkcv : m.kcv;
    const bool few = m.i8 && T <= kFew;
    if (few) {
        const RadOperand sh = y.cond ? RAD_W(y.shift) : RAD_NONE;
        if (y.cond) RAD_ISSUE_N(c, y.fdown[k], T, brows(m.x, T), RAD_W(y.gain), sh, RAD_W(y.down.w), RAD_W(y.adapt), brows(m.dn, T), brows(m.kn, T));
        RAD_ISSUE_N(c, y.fup[k], T, brows(m.x, T), RAD_W(y.gain), sh, y.cond ? RAD_W(y.upw.w) : RAD_NONE, y.cond ? brows(m.dn, T) : RAD_NONE,
                    y.cond ? brows(m.kn, T) : RAD_NONE, brows(m.act.x, T), brows(m.act.cq(), T), brows(m.act.cs(), T));
    } else
        RAD_ISSUE_N(c, y.pre[k], T, brows(m.x, T), RAD_W(y.gain), y.shift ? RAD_W(y.shift) : RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, brows(m.act.x, T));
    if (y.cond && !few) {
        ActQ ax{}, ad{}; ax.x = m.act.x; ad.x = m.dn;
        y.down.step(c, ax, m.dn, T);
        RAD_ISSUE_N(c, y.scale[k], T, RAD_NONE, brows(m.dn, T), RAD_NONE, RAD_W(y.adapt), RAD_NONE, brows(m.dn, T));
        y.upw.step(c, ad, m.up, T);
        RAD_ISSUE_N(c, m.op_adapt, T, brows(m.act.x, T), brows(m.up, T), RAD_NONE, RAD_NONE, RAD_NONE, brows(m.act.x, T));
    }
    auto tap = [&](int s) { if (s >= 0 && !P.draft) models[rad_slot(c)]->calib.tap(c, (size_t)s, T); };
    tap(y.cs_in);
    if (!few) m.q_act.step(c, T);
    if (y.kind == kMlp) {
        y.in.step(c, m.act, m.ffu, T);
        if (few) RAD_ISSUE_N(c, m.op_reluq, T, brows(m.ffu, T), brows(m.ff.cq(), T), brows(m.ff.cs(), T));
        else {
            RAD_ISSUE_N(c, m.op_relu, T, RAD_NONE, brows(m.ffu, T), RAD_NONE, RAD_NONE, RAD_NONE, brows(m.ff.x, T));
            tap(y.cs_out);
            m.q_ff.step(c, T);
        }
        y.out.step(c, m.ff, m.y, T);
    } else if (y.kind == kAttn) {
        const RadKVGroupBatch* kb = kv_batch(batch, gkv);
        if (!kb) { rad_step_fail(c, "dory2: no KV batch"); return; }
        const int64_t qd = g.q_dim(), kd = g.kv_dim();
        y.in.step(c, m.act, m.qkv, T);
        RAD_ISSUE(c, m.op_store, bcol(m.qkv, qd, kd, T), bcol(m.qkv, qd + kd, kd, T), q ? brows(own ? m.d_sD : m.d_sT, T) : praw(kb->slot_mapping, RAD_I32, T), kv_cache(gkv, v));
        RAD_ISSUE(c, m.op_lift, bcol(m.qkv, 0, qd, T), brows(m.q, T));
        RAD_ISSUE_N(c, m.op_attn, q ? 1 : batch->max_q_len, brows(m.q, T), kv_cache(gkv, v), praw2(kb->block_table, RAD_I32, P.S, kb->block_table_pitch),
                    q ? brows(own ? m.d_uD : m.d_uT, P.S) : praw(kb->seqused, RAD_I32, P.S), RAD_NONE, RAD_NONE,
                    q ? brows(m.d_cu, P.S + 1) : praw(batch->cu_seqlens, RAD_I32, P.S + 1), brows(m.at.x, T));
        tap(y.cs_out);
        m.q_at.step(c, T);
        y.out.step(c, m.at, m.y, T);
    } else {
        const auto *st = kv_batch(batch, gst), *cv = kv_batch(batch, gcv);
        if (!st || !cv || !st->state_index || !cv->state_index) { rad_step_fail(c, "dory2: no recurrent state indices"); return; }
        const int64_t S = P.S, pitch = st->state_index_pitch > 0 ? st->state_index_pitch : 1;
        const int64_t VD = m.HV * m.SV, CD = m.H * VD + (m.H + 1) * m.HK * m.SK;
        y.in.step(c, m.act, m.gin, T);
        RAD_ISSUE_N(c, y.op_ab, T, brows(m.act.x, T), RAD_W(y.ab), brows(m.ab, T));
        if (q) {
            const int64_t cw = m.CD * (m.W - 1), sw = m.HV * m.SV * m.SK, at = (int64_t)y.ds * g.max_seqs;
            const bool first = P.round == 0;
            RAD_ISSUE_N(c, y.op_conv1, S, bcol(m.gin, 0, CD, S), RAD_W(y.conv), first ? kv_cache(gcv, v) : RAD_NONE, praw(cv->state_index, RAD_I32, S),
                        brows(m.d_na, S), scratch(c, m.d_cscr, RAD_BF16, 2, at, S, cw), brows(m.cv, S));
            RAD_ISSUE_N(c, y.op_gdp1, S, brows(m.cv, S), brows(m.ab, S), RAD_W(y.alog), RAD_W(y.dtb), first ? kv_cache(gst, v) : RAD_NONE,
                        praw2(st->state_index, RAD_I32, S, pitch), brows(m.d_na, S), scratch(c, m.d_scr, RAD_F32, 4, at, S, sw), brows(m.core, S));
        }
        const int64_t D = m.D, DT = m.DT;
        for (int dec = 1; dec >= 0 && !q; --dec) {
            const int64_t s0 = dec ? 0 : D, n = dec ? D : S - D, rows = dec ? DT : T;
            if (!n) continue;
            const RadOperand cu = praw(batch->cu_seqlens + s0, RAD_I32, n + 1), init = praw(batch->ctx_lens + s0, RAD_I32, n);
            /* A context pass repeats the trunk step's rows; its own batch says 1 accepted for each. */
            const RadOperand acc = !dec ? RAD_NONE : P.draft ? brows(m.d_acc, n) : praw(batch->num_accepted, RAD_I32, n);
            RAD_ISSUE_N(c, y.op_conv, rows, bcol(m.gin, 0, CD, rows), RAD_W(y.conv), kv_cache(gcv, v), cu, RAD_NONE,
                        praw(cv->state_index + s0, RAD_I32, n), init, acc, brows(m.cv, rows));
            RAD_ISSUE_N(c, y.op_gdp, rows, brows(m.cv, rows), brows(m.ab, rows), RAD_W(y.alog), RAD_W(y.dtb), kv_cache(gst, v),
                        praw2(st->state_index + s0 * pitch, RAD_I32, n, pitch), cu, acc, init, brows(m.core, rows));
        }
        if (state_only) return;
        if (few) RAD_ISSUE_N(c, y.op_gateq, T, bcol(m.gin, CD, VD, T), brows(m.core, T), RAD_W(y.norm), brows(m.go.cq(), T), brows(m.go.cs(), T));
        else {
            RAD_ISSUE_N(c, y.op_gate, T, bcol(m.gin, CD, VD, T), brows(m.core, T), RAD_W(y.norm), brows(m.go.x, T));
            tap(y.cs_out);
            m.q_go.step(c, T);
        }
        y.out.step(c, m.go, m.y, T);
    }
    RAD_ISSUE_N(c, y.post[k], T, brows(m.x, T), brows(m.y, T), RAD_NONE, y.cond ? RAD_W(y.gate) : RAD_NONE, RAD_NONE, brows(m.x, T));
    if (!P.draft) dump(c, batch, m.x, E, v);
}
/* The one-loop path after the input block, whose output is in m.h0. A context pass stops at the
 * last sublayer that keeps something. */
static void one_loop(RadCtx* c, const Pass& P, const Model& m) {
    const int64_t T = P.T;
    RAD_ISSUE(c, m.op_copy, brows(m.h0, T), brows(m.st, T));
    RAD_ISSUE_N(c, m.op_li, T, brows(m.st, T), brows(m.h0, T), RAD_NONE, RAD_NONE, RAD_NONE, brows(m.li, T));
    RAD_ISSUE(c, m.seam_in[0], brows(m.li, T), brows(m.x, T));
    const int rec = m.n_in + m.n_rec, end = P.round >= 0 ? (int)m.g.n_layer : m.last_state + 1;
    for (int l = m.n_in; l < rec; ++l) sublayer(c, P, m, l, m.layers[l].dk, m.layers[l].dv);
    m.s_proj.step(c, m.li_act, m.u, T);
    RAD_ISSUE_N(c, m.op_seam_d, T, brows(m.st, T), brows(m.x, T), brows(m.u, T), RAD_W(m.s_coef), RAD_W(m.s_bias), brows(m.st, T));
    RAD_ISSUE(c, m.op_copy, brows(m.st, T), brows(m.x, T));
    for (int l = rec; l < end; ++l)
        sublayer(c, P, m, l, m.layers[l].dk, m.layers[l].dv, P.round < 0 && l == m.last_state && m.layers[l].kind == kGdp);
}
static void draft_step(RadCtx* c, const RadBatch* batch, Model& m) {
    const int64_t S = batch->n_seq;
    if (!m.draft) { rad_step_fail(c, "dory2: a draft pass without self-draft"); return; }
    if (batch->draft_pass < 0) {
        if (batch->n_tok != m.T || S != m.S) { rad_step_fail(c, "dory2: the context pass is not the trunk step's rows"); return; }
        Pass P{ batch, batch->n_tok, S, -1, true };
        one_loop(c, P, m);
        return;
    }
    const auto *kt = kv_batch(batch, m.kv), *kd = kv_batch(batch, m.dkv), *st = kv_batch(batch, m.kst);
    if (!kt || !kd || !st || !st->state_index || batch->n_tok != S * m.depth) { rad_step_fail(c, "dory2: a query pass of another shape"); return; }
    const int64_t T = batch->n_tok, pitch = st->state_index_pitch > 0 ? st->state_index_pitch : 1;
    for (int r = 0; r < m.draft; ++r) {
        RAD_ISSUE_N(c, m.op_prep[r], S, praw(batch->token_ids, RAD_I32, T), brows(m.d_prop, S), praw(batch->ctx_lens, RAD_I32, S),
                    praw2(st->state_index, RAD_I32, S, pitch), RAD_B(m.d_base), RAD_B(m.d_form), praw(kt->slot_mapping, RAD_I32, T), praw(kt->seqused, RAD_I32, S),
                    praw(kd->slot_mapping, RAD_I32, T), praw(kd->seqused, RAD_I32, S), brows(m.d_tok, S), brows(m.d_na, S), brows(m.d_cu, S + 1),
                    brows(m.d_sT, S), brows(m.d_uT, S), brows(m.d_sD, S), brows(m.d_uD, S));
        Pass P{ batch, S, S, r, true };
        RAD_ISSUE_N(c, m.embed, S, brows(m.d_tok, S), RAD_W(m.token), brows(m.x, S));
        for (int l = 0; l < m.n_in; ++l) sublayer(c, P, m, l, 0, l);
        RAD_ISSUE(c, m.op_copy, brows(m.x, S), brows(m.h0, S));
        one_loop(c, P, m);
        RAD_ISSUE_N(c, m.op_final, S, brows(m.x, S), RAD_W(m.fgain), RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, brows(m.fin, S));
        RAD_ISSUE_N(c, m.head_op, S, brows(m.fin, S), RAD_W(m.head), brows(m.d_logits, S));
        /* The window may be longer than the rounds (prompt lookup's): the rest repeat the last law. */
        for (int e = r; e < (r + 1 < m.draft ? r + 1 : m.depth); ++e) {
            RAD_ISSUE_N(c, m.op_top8, S, brows(m.d_logits, S), brows(m.d_idx, S), brows(m.d_val, S));
            if (m.coupled) RAD_ISSUE_N(c, m.op_couple[e], S, brows(m.d_idx, S), brows(m.d_val, S), praw(batch->seq_ids, RAD_I32, S), brows(m.d_draws, S), RAD_B(m.d_state));
            RAD_ISSUE_N(c, m.op_put[e], S, brows(m.d_idx, S), brows(m.d_prop, S));
        }
    }
}
static void step(RadCtx* c, const RadBatch* batch) {
    auto& m = *models[rad_slot(c)];
    const int64_t T = batch->n_tok;
    if (batch->enc) { rad_step_fail(c, "dory2: no encoder"); return; }
    if (batch->draft_pass) { draft_step(c, batch, m); return; }
    m.T = T; m.S = batch->n_seq;
    batch_split(batch, &m.D, &m.DT);
    Pass P{ batch, T, m.S };
    if (m.draft) {
        const auto* st = kv_batch(batch, m.kst);
        if (!st || !st->state_index) { rad_step_fail(c, "dory2: no recurrent state indices"); return; }
        const int64_t pitch = st->state_index_pitch > 0 ? st->state_index_pitch : 1;
        for (int dec = 1; dec >= 0; --dec) {
            const int64_t s0 = dec ? 0 : m.D, n = dec ? m.D : m.S - m.D;
            if (n) RAD_ISSUE_N(c, m.op_note[dec], n, praw(batch->ctx_lens + s0, RAD_I32, n), praw2(st->state_index + s0 * pitch, RAD_I32, n, pitch),
                               dec ? praw(batch->num_accepted, RAD_I32, n) : RAD_NONE, RAD_B(m.d_base), RAD_B(m.d_form), RAD_B(m.d_acc));
        }
    }
    RAD_ISSUE_N(c, m.embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.token), brows(m.x, T));
    int v = 0;
    for (int l = 0; l < m.n_in; ++l) sublayer(c, P, m, l, 0, v++);
    RAD_ISSUE(c, m.op_copy, brows(m.x, T), brows(m.st, T));
    RAD_ISSUE(c, m.op_copy, brows(m.x, T), brows(m.h0, T));
    for (int k = 0; k < m.loops; ++k) {
        RAD_ISSUE_N(c, m.op_li, T, brows(m.st, T), brows(m.h0, T), RAD_NONE, RAD_NONE, RAD_NONE, brows(m.li, T));
        if (k) RAD_ISSUE_N(c, m.seam_in[k], T, brows(m.li, T), RAD_W(m.s_gain), RAD_W(m.s_shift), RAD_NONE, brows(m.h0, T), RAD_W(m.s_mix), brows(m.x, T));
        else RAD_ISSUE(c, m.seam_in[k], brows(m.li, T), brows(m.x, T));
        for (int l = m.n_in; l < m.n_in + m.n_rec; ++l) sublayer(c, P, m, l, k, v++);
        m.s_proj.step(c, m.li_act, m.u, T);
        RAD_ISSUE_N(c, m.seam_out[k], T, brows(m.st, T), brows(m.x, T), brows(m.u, T), RAD_W(m.s_coef), RAD_W(m.s_bias), brows(m.st, T));
    }
    RAD_ISSUE(c, m.op_copy, brows(m.st, T), brows(m.x, T));
    for (int l = m.n_in + m.n_rec; l < (int)m.g.n_layer; ++l) sublayer(c, P, m, l, 0, v++);
    RAD_ISSUE_N(c, m.op_final, T, brows(m.x, T), RAD_W(m.fgain), RAD_NONE, RAD_NONE, RAD_NONE, RAD_NONE, brows(m.fin, T));
    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.gather, batch->n_out, brows(m.fin, T), praw(batch->out_ids, RAD_I32, batch->n_out), brows(m.lin, batch->n_out));
        RAD_ISSUE_N(c, m.head_op, batch->n_out, brows(m.lin, batch->n_out), RAD_W(m.head), brows(m.logits, batch->n_out));
    }
    m.calib.after_step(c, T);
}
static int probe(const RadModelMeta* meta, RadArchProbe* out) { if (!meta || !out) return RAD_E_INVAL; out->shape_probe_ok = 1; return RAD_OK; }
}  // namespace dory2
static const RadOptionSpec kOpts[] = { { "loops", RAD_OPT_INT, "4", nullptr, 0, "how many times the shared block runs, 1..4" },
    { "self-draft", RAD_OPT_INT, "0", nullptr, 0, "tokens a step the model drafts for itself with one loop (0 off)" } };
extern "C" int rad_plugin_option_count(void) { return 2; }
extern "C" const RadOptionSpec* rad_plugin_option_at(int i) { return i >= 0 && i < 2 ? &kOpts[i] : nullptr; }
RAD_ARCH_PROBE(dory2)
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(dory2, "dory2", "", "0.2", "Nemotron-Labs Dory 2.0: looped GDP / attention / relu^2 hybrid")
