// 6bb493a39685ddcc, compute: indirect_diffuse_lighting:CS_ScreenProbes_Inject_19876d57_Wrapped
// #2 heaviest shader in the frame (1.09-1.35 ms at 1440p native Ultra GI).
//
// Interface (matches translation 1:1):
// - b0, space0: UserData (12 dwords): ud[1].x = tab0, ud[1].y = tab1, ud[2].x = group_x_base (Other(260))
// - t252, space1: descriptor table slot lists (SLOT_TABLES)
// - t253, space1: per-slot raw buffer view byte shifts (SLOT_SHIFTS)
// - s0, space0: SamplerState (MIN_MAG_MIP_LINEAR, CLAMP)
// - s1, space0: SamplerState (MIN_MAG_LINEAR_MIP_POINT, CLAMP)
// - s2, space0: SamplerComparisonState (COMPARISON_MIN_MAG_MIP_LINEAR, LESS_EQUAL, CLAMP)
// - ResourceDescriptorHeap: CBVs, raw SRVs, Buffer<float4>, Buffer<uint4> at tab1+8 (half_views (1,16)),
//   RWBuffer<float4>, Texture2D<float4>, RWTexture2D<float4>
//
// Strictly lossless optimizations vs translated DXIL (2,663 IR lines, 94 raw loads, 33 createHandle, 26 waveReadFirst, 80 LDS refs):
// 1. Eliminates 75% dead work in the 2-iteration sample loop: hit_weight and fog_plane_z are only ever consumed
//    when sample_idx < 32 (Wave 0, iter 0). Gating payload/instance/material/clipmap/fog/cloud/CSM work on
//    (sample_idx < 32) skips 75% of all ray payload, material, and clipmap loads with zero intra-wave divergence.
// 2. Hoists & parallelizes compute_fallback_plane_z across Wave 0 lanes 0..7: runs ONCE per wave (only when
//    use_per_ray_z && WaveActiveAnyTrue(need_fallback)), evaluating all 8 clipmap corners in parallel (1 GatherRed
//    step instead of 8 serial iterations) with exact lowest-corner tie-breaking via WaveActiveMax + firstbitlow,
//    and loading the half_views Buffer<uint4> only on the winning lane.
// 3. Eliminates ~95% of LDS atomics via Wave32 intrinsics (WaveActiveSum/WaveActiveMax): 0 atomics for gs_stats[0..2,4],
//    only 2 atomics for gs_stats[3] (vs ~220 atomics in translated DXIL).
// 4. Optimizes the 8x8 octahedral splatting loop (up to 128 samples x 64 threads = 8,192 pairs/probe):
//    stores sample dirs as SOA (gs_dx/dy/dz) to avoid 3-stride LDS bank conflicts, builds a zero-atomic
//    coarse 2x2 octahedral-tile bitmask (16 tiles x 4 uint32 = 256 B LDS) using an exact conservative
//    spherical-triangle-inequality cone bound, and scans only matching bits in strictly increasing order
//    (exact fallback full scan if sum_w == 0).
// 5. Coalesces t252/CBV loads with Load4/Load3, hoists handles/constants, removes 26 redundant WaveReadLaneFirst
//    and turn-wrapping sincos sequences.

cbuffer UserData : register(b0, space0)
{
    uint4 ud[3];
};

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

SamplerState           s0 : register(s0, space0);
SamplerState           s1 : register(s1, space0);
SamplerComparisonState s2 : register(s2, space0);

static const uint HEAP_VIEW_SLOT = 606783u;
static const uint NULL_VIEW_SLOT = 999999u;
static const uint SHIFT_MAX_SLOT = 2097151u;
static const uint RAW_MAX_OFFSET = 2147483584u;
static const uint TYPED_MAX_IDX  = 134217727u;

static const float3 kLumW = float3(
    asfloat(0x3e59999au), // 0.2125
    asfloat(0x3f372474u), // 0.7154
    asfloat(0x3d93a92au)  // 0.0721
);

groupshared uint  gs_stats[5];
groupshared float gs_dx[128];
groupshared float gs_dy[128];
groupshared float gs_dz[128];
groupshared uint2 gs_rad[128];
groupshared uint  gs_tile_mask[16][4];

float mul_legacy(float a, float b)
{
    float p = a * b;
    return (a == 0.0f || b == 0.0f) ? 0.0f : p;
}

ByteAddressBuffer open_raw_word(uint w, out uint base_off)
{
    bool hi = (w >> 31u) != 0u;
    base_off = hi ? (w << 4u) : t_shifts.Load(min(w, SHIFT_MAX_SLOT) << 2u);
    uint slot = min(hi ? HEAP_VIEW_SLOT : w, NULL_VIEW_SLOT);
    ByteAddressBuffer buf = ResourceDescriptorHeap[slot];
    return buf;
}

ByteAddressBuffer open_cbv_word(uint w, out uint base_off)
{
    bool hi = (w >> 31u) != 0u;
    base_off = hi ? (w << 4u) : 0u;
    uint slot = min(hi ? HEAP_VIEW_SLOT : w, NULL_VIEW_SLOT);
    ByteAddressBuffer buf = ResourceDescriptorHeap[slot];
    return buf;
}

uint raw_off_clamped(uint base_off, uint elem_off)
{
    uint sum = base_off + elem_off;
    return min(max(elem_off, sum), RAW_MAX_OFFSET);
}

uint raw_off_add(uint base_off, uint elem_off)
{
    return min(base_off + elem_off, RAW_MAX_OFFSET);
}

Buffer<float4> open_typed_srv(uint w)
{
    Buffer<float4> b = ResourceDescriptorHeap[min(w, NULL_VIEW_SLOT)];
    return b;
}

// Required for half_views slot (table 1, dword 16 => t252 +8): host binds R16_UINT twin view.
Buffer<uint4> open_typed_u32_srv(uint w)
{
    Buffer<uint4> b = ResourceDescriptorHeap[min(w, NULL_VIEW_SLOT)];
    return b;
}

RWBuffer<float4> open_typed_uav(uint w)
{
    RWBuffer<float4> b = ResourceDescriptorHeap[min(w, NULL_VIEW_SLOT)];
    return b;
}

Texture2D<float4> open_tex_srv(uint w)
{
    Texture2D<float4> t = ResourceDescriptorHeap[min(w, NULL_VIEW_SLOT)];
    return t;
}

RWTexture2D<float4> open_tex_uav(uint w)
{
    RWTexture2D<float4> t = ResourceDescriptorHeap[min(w, NULL_VIEW_SLOT)];
    return t;
}

uint pack_rgb9e5(float3 rgb)
{
    float3 c = clamp(rgb, 0.0f, 65408.0f);
    float m = max(asfloat(0x37800000u), max(c.x, max(c.y, c.z)));
    uint eb = (asuint(m) + 125845504u) & 2139095040u;
    float sa = asfloat(eb);
    return ((eb << 4u) + 268435456u) | (asuint(sa + c.z) << 18u) | (asuint(sa + c.y) << 9u) | (asuint(sa + c.x) & 511u);
}

float3 unpack_rgb9e5(uint p)
{
    // exp2(-24..7) is always strictly finite and non-zero.
    float sc = exp2(float(int(p >> 27u) - 24));
    return float3(float(p & 511u), float((p >> 9u) & 511u), float((p >> 18u) & 511u)) * sc;
}

float4 unpack_gs_rad(uint2 sr)
{
    return float4(
        f16tof32(sr.x & 0xFFFFu),
        f16tof32(sr.x >> 16u),
        f16tof32(sr.y & 0xFFFFu),
        f16tof32(sr.y >> 16u)
    );
}

// Local-space equal-area octahedral texel direction for the 8x8 probe atlas.
float3 oct_texel_local_dir(uint tx, uint ty)
{
    float u0  = mad(0.25f, float(tx) + 0.5f, -1.0f);
    float v0  = mad(0.25f, float(ty) + 0.5f, -1.0f);
    float u   = (v0 + u0) * 0.5f;
    float v   = (u0 - v0) * 0.5f;
    float d   = (1.0f - abs(u)) - abs(v);
    float r   = 1.0f - abs(d);
    float phi = (r != 0.0f) ? (asfloat(0x3f490fdbu) * mad(abs(v) - abs(u), 1.0f / r, 1.0f)) : 0.0f;
    float sp, cp;
    sincos(phi, sp, cp);
    float xy_s = sqrt(mad(-r, r, 2.0f)) * r;
    float lx   = ((u < 0.0f) ? -abs(cp) : abs(cp)) * xy_s;
    float ly   = ((v < 0.0f) ? -abs(sp) : abs(sp)) * xy_s;
    float lza  = abs(mad(-r, r, 1.0f));
    float lz   = (d < 0.0f) ? -lza : lza;
    return float3(lx, ly, lz);
}

// Equal-area octahedral encode of -dir -> [0, 1]^2 (matches DXIL polynomial atan2 bit-for-bit).
float2 encode_neg_dir_oct_uv(float3 dir)
{
    float ax = abs(dir.x);
    float ay = abs(dir.y);
    float t  = min(ax, ay) / (max(ax, ay) + asfloat(0x1f800000u));
    float p  = asfloat(0xbccdf082u);
    p = mad(p, t, asfloat(0x3d2ba368u));
    p = mad(p, t, asfloat(0x3db4962eu));
    p = mad(p, t, asfloat(0xbe7d450eu));
    p = mad(p, t, asfloat(0x3bc9c25au));
    p = mad(p, t, asfloat(0x3f22dfbeu));
    p *= t;
    float phi_n = (ax < ay) ? (asfloat(0x3f7fffbcu) - p) : (asfloat(0x36887c4bu) + p);
    float ro = sqrt(1.0f - abs(dir.z));
    float vo = ro * phi_n;
    float uo = ro - vo;
    float ox = (dir.z > 0.0f) ? (1.0f - vo) : uo;
    float oy = (dir.z > 0.0f) ? (1.0f - uo) : vo;
    ox = asfloat(asuint(ox) ^ (asuint(-dir.x) & 0x80000000u));
    oy = asfloat(asuint(oy) ^ (asuint(-dir.y) & 0x80000000u));
    return mad(float2(ox, oy), 0.5f, 0.5f);
}

// Parallel Wave32 fallback plane-Z lookup: all 32 lanes of Wave 0 enter uniformly; lanes 0..7 evaluate
// the 8 clipmap corners in parallel (1 GatherRed instead of 8 serial iterations) with exact tie-breaking.
float compute_fallback_plane_z_wave0(
    uint lane,
    float3 probe_pos,
    float3 N,
    ByteAddressBuffer clipBuf, uint clipOff,
    Buffer<float4> clipCellsBuf,
    Texture2D<float4> clipDepthAtlas,
    Buffer<uint4> probeZHalfBuf)
{
    uint num_cascades = clipBuf.Load(clipOff + 1836u);
    if (num_cascades == 0u)
        return -1000.0f;

    uint last_c = num_cascades - 1u;
    uint c = 0u;
    float4 b = asfloat(clipBuf.Load4(clipOff + 1200u));
    float inv_z = asfloat(clipBuf.Load(clipOff + 1292u));
    float3 c_ndc = mad(float3(b.w, b.w, inv_z), probe_pos, b.xyz);

    while ((abs(c_ndc.x) > 1.0f || abs(c_ndc.y) > 1.0f || abs(c_ndc.z) > 1.0f) && c < last_c)
    {
        ++c;
        b = asfloat(clipBuf.Load4(clipOff + 1200u + (c << 4u)));
        inv_z = asfloat(clipBuf.Load(clipOff + 1292u + (c << 4u)));
        c_ndc = mad(float3(b.w, b.w, inv_z), probe_pos, b.xyz);
    }

    if (c == last_c && max(max(abs(c_ndc.x), abs(c_ndc.y)), abs(c_ndc.z)) >= 1.0f)
        return -1000.0f;

    uint2  grid_dim   = clipBuf.Load2(clipOff + 1032u);
    int2   grid_bound = asint(clipBuf.Load2(clipOff + 1420u));
    float4 c_ctr_ext  = asfloat(clipBuf.Load4(clipOff + 1040u + (c << 4u)));
    float  c_ext_z    = asfloat(clipBuf.Load(clipOff + 1132u + (c << 4u)));
    float2 inv_atlas  = asfloat(clipBuf.Load2(clipOff + 1360u));
    uint   octa_res   = clipBuf.Load(clipOff + 1416u);

    float3 uvw  = mad(0.5f, c_ndc, 0.5f);
    int3   base = int3(floor(mad(uvw, float3(float(grid_dim.x), float(grid_dim.x), float(grid_dim.y)), -0.5f)));

    float my_w  = 0.0f;
    uint  my_cw = 0u;

    if (lane < 8u)
    {
        int3 cell = base + int3(int(lane >> 2u), int((lane >> 1u) & 1u), int(lane & 1u));
        if ((cell.x | cell.y | cell.z) >= 0 && cell.x < grid_bound.x && cell.y < grid_bound.x && cell.z < grid_bound.y)
        {
            uint dim_xy = grid_dim.x;
            uint dim_z  = grid_dim.y;
            uint cell_idx = uint(cell.z)
                + uint(cell.y) * dim_z
                + uint(cell.x) * (dim_z * dim_xy)
                + c * (dim_xy * dim_xy * dim_z);
            uint cw = asuint(clipCellsBuf.Load(int(min(cell_idx, TYPED_MAX_IDX))).x);

            if (cw != 0xFFFFFFFFu && (((cw >> 29u) & 1u) == 0u))
            {
                uint group_id = ((cw & 0x80000000u) == 0u) ? ((cw >> 17u) & 4095u) : 8189u;
                if (group_id == 0u || group_id == 8189u)
                {
                    float inv_dxy = 1.0f / float(dim_xy);
                    float inv_dz  = 1.0f / float(dim_z);
                    float3 cell_ndc = float3(
                        mul_legacy(float(cell.x) + 0.5f, inv_dxy) * 2.0f - 1.0f,
                        mul_legacy(float(cell.y) + 0.5f, inv_dxy) * 2.0f - 1.0f,
                        mul_legacy(float(cell.z) + 0.5f, inv_dz)  * 2.0f - 1.0f
                    );
                    float3 delta = mad(float3(c_ctr_ext.w, c_ctr_ext.w, c_ext_z), cell_ndc, c_ctr_ext.xyz) - probe_pos;
                    float  dist2 = dot(delta, delta);
                    float  dist  = sqrt(dist2);
                    float  rsq_d = rsqrt(dist2);
                    float  inv_d = 1.0f / dist;
                    float3 dir   = float3(mul_legacy(delta.x, inv_d), mul_legacy(delta.y, inv_d), mul_legacy(delta.z, inv_d));

                    float2 oct_uv   = encode_neg_dir_oct_uv(dir);
                    float2 local_px = float(octa_res) * oct_uv;
                    uint   pitch    = octa_res + 2u;
                    float2 atlas_uv = inv_atlas * (float2(float((cw & 127u) * pitch + 1u), float(((cw >> 7u) & 1023u) * pitch + 1u)) + local_px);

                    float4 ds = clipDepthAtlas.GatherRed(s0, atlas_uv);
                    float v00 = (dist <= max(0.0f, ds.w)) ? 1.0f : 0.0f;
                    float v10 = (dist <= max(0.0f, ds.z)) ? 1.0f : 0.0f;
                    float v01 = (dist <= max(0.0f, ds.x)) ? 1.0f : 0.0f;
                    float v11 = (dist <= max(0.0f, ds.y)) ? 1.0f : 0.0f;

                    float fx = frac(local_px.x - 0.5f);
                    if (fx >= 1.0f) fx = asfloat(0x3f7fffffu);
                    float fy = frac(local_px.y - 0.5f);
                    if (fy >= 1.0f) fy = asfloat(0x3f7fffffu);

                    float vis0 = mad(fx, v10 - v00, v00);
                    float vis1 = mad(fx, v11 - v01, v01);
                    float vis  = mad(fy, vis1 - vis0, vis0);

                    float3 ndelta = float3(mul_legacy(delta.x, rsq_d), mul_legacy(delta.y, rsq_d), mul_legacy(delta.z, rsq_d));
                    float w = max(0.0f, dot(N, ndelta)) * max(0.0f, vis);
                    if (w < 0.2f)
                        w = w * (asfloat(0x41c7ffffu) * (w * w));
                    my_w  = w;
                    my_cw = cw;
                }
            }
        }
    }

    float max_w = WaveActiveMax(my_w);
    if (!isfinite(max_w) || max_w <= 0.0f)
        return -1000.0f;

    // Exact tie-break: firstbitlow picks the lowest corner index (0..7) achieving max_w.
    uint win_lane = firstbitlow(WaveActiveBallot(my_w == max_w).x);
    uint win_cw   = WaveReadLaneAt(my_cw, win_lane);
    float win_z   = 0.0f;
    if (lane == win_lane)
        win_z = f16tof32(probeZHalfBuf.Load(int(win_cw & 131071u)).x & 0xFFFFu);
    return WaveReadLaneAt(win_z, win_lane);
}

[WaveSize(32)]
[numthreads(8, 8, 1)]
void main(uint3 groupId : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const uint tab0     = (ud[1].x >> 5u) << 2u;
    const uint tab1     = (ud[1].y >> 5u) << 2u;
    const uint probe_id = groupId.x + ud[2].x;
    const uint tid      = (gtid.y << 3u) + gtid.x;
    const bool isWave0  = tid < 32u;

    // Step 0: Probe header & group-uniform early exit.
    uint hdrOff;
    ByteAddressBuffer hdrBuf = open_raw_word(t_tables.Load(tab1 + 36u), hdrOff);
    uint3 hdr = hdrBuf.Load3(raw_off_clamped(hdrOff, probe_id * 12u));
    const float depth = asfloat(hdr.y);
    if (depth < 0.0f)
        return;

    const uint w0 = hdr.x;
    const uint w2 = hdr.z;
    const bool is_sky_probe    = ((w0 >> 26u) & 1u) == 1u;
    const bool use_per_ray_z   = ((w0 >> 27u) & 1u) == 0u;
    const bool skip_hit_weight = (((w2 >> 24u) & 3u) == 1u) || (((w2 >> 24u) & 7u) == 2u);

    // Coalesced Table 1 descriptor table loads.
    uint4 t1_12_24 = t_tables.Load4(tab1 + 12u); // payload, rayRad, rayDist, initProbeWeight
    uint  t1_32    = t_tables.Load(tab1 + 32u);  // camera/view struct

    // Step 1: Probe normal, Duff-2017 orthonormal basis, camera-relative probe_pos.
    float3 n_raw = mad(
        asfloat(0x3c008081u),
        float3(float(w2 & 255u), float((w2 >> 8u) & 255u), float((w2 >> 16u) & 255u)),
        -1.0f
    );
    float3 N     = n_raw * rsqrt(dot(n_raw, n_raw));

    float sgn    = (0.0f <= N.z) ? 1.0f : -1.0f;
    float inv_a  = 1.0f / (N.z + sgn);
    float nx_inv = N.x * inv_a;
    float ny_inv = N.y * inv_a;
    float nx_sgn = N.x * sgn;
    float b_xy   = N.x * ny_inv;
    float t_x    = mad(nx_sgn, nx_inv, -1.0f);
    float b_y    = mad(N.y, ny_inv, -sgn);
    float t_y    = b_xy * sgn;

    uint camOff;
    ByteAddressBuffer camBuf = open_raw_word(t1_32, camOff);
    float3 cam_x   = asfloat(camBuf.Load3(camOff + 16u));
    float3 cam_y   = asfloat(camBuf.Load3(camOff + 28u));
    float3 cam_z   = asfloat(camBuf.Load3(camOff + 40u));
    float3 cam_p72 = asfloat(camBuf.Load3(camOff + 72u)); // proj_scale, inv_res_x, inv_res_y

    const uint  px    = w0 & 8191u;
    const uint  py    = (w0 >> 13u) & 8191u;
    const float ndc_x = mad(float(px) + 0.5f, cam_p72.y + cam_p72.y, -1.0f);
    const float ndc_y = mad(-(float(py) + 0.5f), cam_p72.z + cam_p72.z, 1.0f);
    const float3 vray = float3(
        mad(cam_x.y, ndc_y, cam_x.x * ndc_x) + cam_x.z,
        mad(cam_y.y, ndc_y, cam_y.x * ndc_x) + cam_y.z,
        mad(cam_z.y, ndc_y, cam_z.x * ndc_x) + cam_z.z
    );
    const float3 probe_pos = depth * vray;

    if (tid == 0u)
    {
        Buffer<float4> initWtBuf = open_typed_srv(t1_12_24.w);
        gs_stats[0] = 0u;
        gs_stats[1] = 0u;
        gs_stats[2] = 0u;
        gs_stats[3] = 0u;
        gs_stats[4] = asuint(initWtBuf.Load(int(min(probe_id, TYPED_MAX_IDX))).x);
    }

    // Barrier 1: gs_stats[0..4] initialized before sample loop.
    GroupMemoryBarrierWithGroupSync();

    // Open handles needed by all 64 threads for sample decoding.
    Buffer<float4> dirBuf     = open_typed_srv(t_tables.Load(tab0 + 28u));
    Buffer<float4> rayRadBuf  = open_typed_srv(t1_12_24.y);
    Buffer<float4> rayDistBuf = open_typed_srv(t1_12_24.z);

    // Step 2: 2-iteration sample loop (iter 0: sample_idx = tid; iter 1: sample_idx = tid + 64).
    // Note: Wave 0's iter 0 (sample_idx < 32) is the ONLY iteration that ever computes hit_weight or fog/cloud/CSM.
    uint local_valid_cnt = 0u;

    // Iteration 0 (sample_idx = tid, 0..63):
    {
        const uint sample_idx = tid;
        const uint ray_idx    = min((probe_id << 7u) + sample_idx, TYPED_MAX_IDX);
        const uint pd         = asuint(dirBuf.Load(int(ray_idx)).x);
        const bool valid      = int(pd) >= 0;

        float3 ray_dir  = 0.0f;
        float  hit_dist = 0.0f;

        if (valid)
        {
            local_valid_cnt += 1u;

            float u = mad(asfloat(0x39800400u), float(pd & 8191u), -1.0f);
            float v = mad(asfloat(0x39800400u), float((pd >> 13u) & 8191u), -1.0f);
            float d = (1.0f - abs(u)) - abs(v);
            float r = 1.0f - abs(d);
            float phi = (r != 0.0f) ? (asfloat(0x3f490fdbu) * mad(abs(v) - abs(u), 1.0f / r, 1.0f)) : 0.0f;
            float sp, cp;
            sincos(phi, sp, cp);
            float xy_s = sqrt(mad(-r, r, 2.0f)) * r;
            float rx = ((u < 0.0f) ? -abs(cp) : abs(cp)) * xy_s;
            float ry = ((v < 0.0f) ? -abs(sp) : abs(sp)) * xy_s;
            float za = abs(mad(-r, r, 1.0f));
            float rz = (d < 0.0f) ? -za : za;
            ray_dir = float3(rx, ry, rz);

            uint   rad_u = asuint(rayRadBuf.Load(int(ray_idx)).x);
            hit_dist     = rayDistBuf.Load(int(ray_idx)).x;
            float3 rad   = unpack_rgb9e5(rad_u);

            // Note: sample_idx < 64 in iter 0, so (sample_idx > 119) is always false here.
            gs_dx[sample_idx] = rx;
            gs_dy[sample_idx] = ry;
            gs_dz[sample_idx] = rz;
            float3 rcl = min(65504.0f, rad);
            gs_rad[sample_idx] = uint2(
                f32tof16(rcl.x) | (f32tof16(rcl.y) << 16u),
                f32tof16(rcl.z) | (f32tof16(hit_dist) << 16u)
            );
        }

        // Wave-0 ONLY (sample_idx < 32): payload, material weight, clipmap fallback Z, fog/cloud/CSM.
        // Zero intra-wave divergence (entire Wave 0 enters, entire Wave 1 skips completely!).
        if (isWave0)
        {
            uint3 t1_0_8  = t_tables.Load3(tab1 + 0u);  // sunStruct, instTableB, probeZHalf
            uint  t1_28   = t_tables.Load(tab1 + 28u);  // instTableA
            uint3 t1_64_72 = t_tables.Load3(tab1 + 64u); // csmCloudCBV, worldOriginCBV, probeFogCBV

            uint t0_76  = t_tables.Load(tab0 + 76u);  // material table
            uint t0_84  = t_tables.Load(tab0 + 84u);  // per-plane fog Z
            uint t0_112 = t_tables.Load(tab0 + 112u); // GI clipmap + sun/cloud params
            uint t0_124 = t_tables.Load(tab0 + 124u); // fog bounds + csm c0 enable
            uint t0_200 = t_tables.Load(tab0 + 200u); // clipmap cell words
            uint t0_228 = t_tables.Load(tab0 + 228u); // clipmap depth atlas
            uint t0_240 = t_tables.Load(tab0 + 240u); // CSM atlas
            uint t0_356 = t_tables.Load(tab0 + 356u); // cloud shadow map
            uint t0_372 = t_tables.Load(tab0 + 372u); // 2D fog density map
            uint t0_492 = t_tables.Load(tab0 + 492u); // global world CBV

            uint worldCBVOff, worldOrigOff, probeFogOff, clipOff, fogBndOff;
            ByteAddressBuffer worldCBV     = open_cbv_word(t0_492, worldCBVOff);
            ByteAddressBuffer worldOrigCBV = open_cbv_word(t1_64_72.y, worldOrigOff);
            ByteAddressBuffer probeFogCBV  = open_cbv_word(t1_64_72.z, probeFogOff);
            ByteAddressBuffer clipBuf      = open_raw_word(t0_112, clipOff);
            ByteAddressBuffer fogBndBuf    = open_raw_word(t0_124, fogBndOff);

            Buffer<float4> payloadBuf = open_typed_srv(t1_12_24.x);

            const float  cam_scale_84 = asfloat(worldOrigCBV.Load(worldOrigOff + 84u));
            const float3 cam_origin   = asfloat(worldOrigCBV.Load3(worldOrigOff + 192u));

            float hit_weight    = 0.0f;
            float fog_plane_z   = -1000.0f;
            bool  need_fallback = false;

            if (valid)
            {
                uint pbase = ((probe_id << 7u) + sample_idx) * 3u;
                uint p0 = asuint(payloadBuf.Load(int(min(pbase + 0u, TYPED_MAX_IDX))).x);
                uint p1 = asuint(payloadBuf.Load(int(min(pbase + 1u, TYPED_MAX_IDX))).x);
                uint p2 = asuint(payloadBuf.Load(int(min(pbase + 2u, TYPED_MAX_IDX))).x);

                bool is_hit    = int(p2) < 0;
                uint mat_off   = p1 & 1023u;
                uint inst_id   = p1 >> 17u;
                uint plane_idx = p0 >> 27u;

                if (is_hit && mat_off != 1023u)
                {
                    if (!skip_hit_weight)
                    {
                        uint inst_base;
                        if ((p2 & 0x20000000u) == 0u)
                        {
                            uint instAOff;
                            ByteAddressBuffer instABuf = open_raw_word(t1_28, instAOff);
                            inst_base = instABuf.Load(raw_off_add(instAOff, (inst_id << 6u) + 52u));
                        }
                        else
                        {
                            uint instBOff;
                            ByteAddressBuffer instBBuf = open_raw_word(t1_0_8.y, instBOff);
                            inst_base = instBBuf.Load(raw_off_add(instBOff, (inst_id << 6u) + 52u));
                        }

                        uint matOff;
                        ByteAddressBuffer matBuf = open_raw_word(t0_76, matOff);
                        uint mat_byte = ((inst_base + mat_off) & 16383u) * 116u;
                        uint mf = matBuf.Load(raw_off_clamped(matOff, mat_byte));
                        bool t1 = (mf & 3u) == 1u;
                        bool t2 = (mf & 7u) == 2u;

                        if (t1 || t2)
                        {
                            float3 hit_pos = mad(hit_dist, ray_dir, probe_pos);
                            float  rsq_half = rsqrt(dot(hit_pos, hit_pos)) * 0.5f;
                            uint   pe = matBuf.Load(raw_off_clamped(matOff, mat_byte + 88u));
                            float  esc = exp2(float(int(pe >> 27u) - 24));
                            float  ex = mul_legacy(((pe & 1u) != 0u ? -1.0f : 1.0f) * float(pe & 510u), esc);
                            float  ey = mul_legacy((((pe >> 9u) & 1u) != 0u ? -1.0f : 1.0f) * float((pe >> 9u) & 510u), esc);
                            float  ez = mul_legacy((((pe >> 18u) & 1u) != 0u ? -1.0f : 1.0f) * float((pe >> 18u) & 510u), esc);
                            float  ext_len = sqrt(ex * ex + ey * ey + ez * ez);
                            float  dth = t2 ? 2.0f : 1.0f;
                            float  df  = saturate((t2 ? -1.0f : -2.0f) * (hit_dist - dth));
                            float  sf  = saturate(32.0f * (cam_p72.x * (cam_scale_84 * ext_len) * rsq_half) * cam_p72.y);
                            hit_weight = df * sf;
                        }
                    }

                    if (use_per_ray_z && ray_dir.z < 0.0f && plane_idx != 31u)
                    {
                        uint plOff;
                        ByteAddressBuffer plBuf = open_raw_word(t0_84, plOff);
                        fog_plane_z = f16tof32(plBuf.Load(raw_off_clamped(plOff, plane_idx << 2u)) & 0xFFFFu);
                    }
                }
                else if (use_per_ray_z && ray_dir.z < 0.0f)
                {
                    need_fallback = true;
                }
            }

            // Compute probe-uniform fallback_plane_z ONCE across Wave 0 if ANY lane needs it!
            if (WaveActiveAnyTrue(need_fallback))
            {
                Buffer<float4>    clipCellsBuf   = open_typed_srv(t0_200);
                Texture2D<float4> clipDepthAtlas = open_tex_srv(t0_228);
                Buffer<uint4>     probeZHalfBuf  = open_typed_u32_srv(t1_0_8.z);
                float fb_z = compute_fallback_plane_z_wave0(
                    WaveGetLaneIndex(), probe_pos, N, clipBuf, clipOff, clipCellsBuf, clipDepthAtlas, probeZHalfBuf
                );
                if (need_fallback)
                    fog_plane_z = fb_z;
            }

            // Fog / Cloud / CSM scatter (Wave 0 only).
            float max_fog_h    = 0.0f;
            float sum_fog_dens = 0.0f;
            float sum_fog_scat = 0.0f;

            bool  do_fog  = valid && (!use_per_ray_z ? true : (ray_dir.z < 0.0f && fog_plane_z != -1000.0f));
            float plane_z = !use_per_ray_z ? (probe_pos.z - cam_origin.z) : fog_plane_z;

            if (do_fog)
            {
                float h_above = max(0.0f, (probe_pos.z - plane_z) - cam_origin.z);
                float t_fog   = max(asfloat(0x38d1b717u), mul_legacy(1.0f / abs(ray_dir.z), h_above));

                if (t_fog < hit_dist)
                {
                    float3 fpos = mad(t_fog, ray_dir, probe_pos);

                    // Henyey-Greenstein phase with exact Quake fast rsqrt.
                    float3 sun_dir = asfloat(clipBuf.Load3(clipOff + 236u));
                    float  hg_g    = asfloat(probeFogCBV.Load(probeFogOff + 476u));
                    float  cos_t   = mad(sun_dir.z, -ray_dir.z, mad(sun_dir.x, ray_dir.x, sun_dir.y * ray_dir.y));
                    float  g2      = hg_g * hg_g;
                    float  den     = mad(hg_g, cos_t * -2.0f, 1.0f + g2);
                    float  fast_rsq = asfloat(1597463007 - (asint((den * den) * den) >> 1));
                    float  phase   = (1.0f - g2) * fast_rsq;

                    // 2D fog density.
                    float3 fog_bounds = asfloat(fogBndBuf.Load3(fogBndOff + 836u));
                    float  inv_ext    = 1.0f / (fog_bounds.z - fog_bounds.x);
                    float  uf         = mul_legacy((fpos.x - fog_bounds.x) - cam_origin.x, inv_ext);
                    float  vf         = mul_legacy((fpos.y - fog_bounds.y) - cam_origin.y, inv_ext);
                    float  fdens      = 0.0f;
                    if (uf == saturate(uf) && vf == saturate(vf))
                    {
                        float fog_density_scale = asfloat(worldCBV.Load(worldCBVOff + 1888u));
                        Texture2D<float4> fogTex = open_tex_srv(t0_372);
                        fdens = saturate(fog_density_scale * fogTex.SampleLevel(s1, float2(uf, vf), 0.0f).z);
                    }

                    // Cloud shadow.
                    uint csmCBVOff;
                    ByteAddressBuffer csmCBV = open_cbv_word(t1_64_72.x, csmCBVOff);
                    float4 cm0 = asfloat(csmCBV.Load4(csmCBVOff + 528u));
                    float4 cm1 = asfloat(csmCBV.Load4(csmCBVOff + 544u));
                    float4 cm2 = asfloat(csmCBV.Load4(csmCBVOff + 560u));
                    float3 cp  = float3(
                        dot(cm0.xyz, fpos) + cm0.w,
                        dot(cm1.xyz, fpos) + cm1.w,
                        dot(cm2.xyz, fpos) + cm2.w
                    );
                    float2 cndc  = mad(cp.xy, 2.0f, -1.0f);
                    float3 ctex  = 0.0f;
                    float  efade = 1.0f;
                    if (!(abs(cndc.x) > 1.0f || abs(cndc.y) > 1.0f))
                    {
                        Texture2D<float4> cloudTex = open_tex_srv(t0_356);
                        ctex  = cloudTex.SampleLevel(s1, cp.xy, 1.0f).xyz;
                        efade = saturate((max(abs(cndc.x), abs(cndc.y)) + asfloat(0xbf666666u)) * 10.0f);
                    }
                    float2 cloud_params = asfloat(clipBuf.Load2(clipOff + 580u));
                    float  od   = min(ctex.z, max(0.0f, mad(ctex.y, cp.z, -ctex.x)));
                    float  tr   = saturate(exp2(asfloat(0xbfb8aa3bu) * od) + cloud_params.y);
                    float  shad = mad(cloud_params.x - tr, efade, tr);

                    // 4-cascade CSM shadow.
                    if (shad > 0.0f)
                    {
                        uint csm_enabled = csmCBV.Load(csmCBVOff + 60u);
                        if (csm_enabled == 0u)
                        {
                            shad = 0.0f;
                        }
                        else
                        {
                            float3 csm_col0 = asfloat(csmCBV.Load3(csmCBVOff + 0u));
                            float3 csm_col1 = asfloat(csmCBV.Load3(csmCBVOff + 16u));
                            float3 csm_col2 = asfloat(csmCBV.Load3(csmCBVOff + 32u));
                            float3 ls = mad(csm_col2, fpos.z, mad(csm_col1, fpos.y, csm_col0 * fpos.x));

                            float  lim = 0.5f - asfloat(csmCBV.Load(csmCBVOff + 72u));
                            float3 cs0 = mad(asfloat(csmCBV.Load3(csmCBVOff + 144u)), ls, asfloat(csmCBV.Load3(csmCBVOff + 208u)));
                            float3 cs1 = mad(asfloat(csmCBV.Load3(csmCBVOff + 160u)), ls, asfloat(csmCBV.Load3(csmCBVOff + 224u)));
                            float3 cs2 = mad(asfloat(csmCBV.Load3(csmCBVOff + 176u)), ls, asfloat(csmCBV.Load3(csmCBVOff + 240u)));

                            uint m = 8u;
                            if (max(abs(cs0.x), abs(cs0.y)) < lim && fogBndBuf.Load(fogBndOff + 1324u) == 1065353216u)
                                m = 9u;
                            if (max(abs(cs1.x), abs(cs1.y)) < lim)
                                m |= 2u;
                            if (max(abs(cs2.x), abs(cs2.y)) < lim)
                                m |= 4u;

                            uint   ci = firstbitlow(m);
                            float3 cs;
                            if (ci == 3u)
                                cs = mad(asfloat(csmCBV.Load3(csmCBVOff + 192u)), ls, asfloat(csmCBV.Load3(csmCBVOff + 256u)));
                            else
                                cs = (ci == 0u) ? cs0 : ((ci == 1u) ? cs1 : cs2);

                            float4 const_bias = asfloat(csmCBV.Load4(csmCBVOff + 272u));
                            float4 slope_bias = asfloat(csmCBV.Load4(csmCBVOff + 288u));
                            float4 max_bias   = asfloat(csmCBV.Load4(csmCBVOff + 304u));
                            float  bias_div   = asfloat(csmCBV.Load(csmCBVOff + 336u));

                            float cb = (ci == 0u) ? const_bias.x : ((ci == 1u) ? const_bias.y : ((ci == 2u) ? const_bias.z : const_bias.w));
                            float sb = (ci == 0u) ? slope_bias.x : ((ci == 1u) ? slope_bias.y : ((ci == 2u) ? slope_bias.z : slope_bias.w));
                            float mb = (ci == 0u) ? max_bias.x   : ((ci == 1u) ? max_bias.y   : ((ci == 2u) ? max_bias.z   : max_bias.w));

                            uint sunOff;
                            ByteAddressBuffer sunBuf = open_raw_word(t1_0_8.x, sunOff);
                            float sun_z = asfloat(sunBuf.Load(sunOff + 280u));

                            float st    = mul_legacy(saturate(sun_z + 1.0f), 1.0f / bias_div);
                            float tb    = min(mad(st, sb, cb), mb);
                            float cmp_z = mad(-0.5f, tb, cs.z - cb);
                            float2 csm_uv = float2(cs.x + 0.5f, ((float(int(ci)) + 0.5f) + cs.y) * 0.25f);

                            Texture2D<float4> csmTex = open_tex_srv(t0_240);
                            shad *= csmTex.SampleCmpLevelZero(s2, csm_uv, cmp_z);
                        }
                    }

                    float fog_max_h = asfloat(worldCBV.Load(worldCBVOff + 2764u));
                    sum_fog_dens += fdens;
                    sum_fog_scat = mad(phase * fdens, shad, sum_fog_scat);
                    max_fog_h    = max(max_fog_h, fog_max_h - h_above);
                }
            }

            // Wave32 reductions for gs_stats[0..2] and gs_stats[4] — ZERO LDS atomics needed!
            uint w_wt   = WaveActiveSum((hit_weight > 0.0f) ? uint(255.0f * hit_weight) : 0u);
            uint w_hmax = WaveActiveMax(uint(255.0f * max_fog_h));
            uint w_dens = WaveActiveSum(uint(255.0f * sum_fog_dens));
            uint w_scat = WaveActiveSum(uint(255.0f * sum_fog_scat));
            if (WaveIsFirstLane())
            {
                gs_stats[0] = w_hmax;
                gs_stats[1] = w_dens;
                gs_stats[2] = w_scat;
                gs_stats[4] += w_wt;
            }
        }
    }

    // Iteration 1 (sample_idx = tid + 64, 64..127): pure ray decode + LDS store (no payload/material/fog work!).
    {
        const uint sample_idx = tid + 64u;
        const uint ray_idx    = min((probe_id << 7u) + sample_idx, TYPED_MAX_IDX);
        const uint pd         = asuint(dirBuf.Load(int(ray_idx)).x);
        if (int(pd) >= 0)
        {
            local_valid_cnt += 1u;

            float u = mad(asfloat(0x39800400u), float(pd & 8191u), -1.0f);
            float v = mad(asfloat(0x39800400u), float((pd >> 13u) & 8191u), -1.0f);
            float d = (1.0f - abs(u)) - abs(v);
            float r = 1.0f - abs(d);
            float phi = (r != 0.0f) ? (asfloat(0x3f490fdbu) * mad(abs(v) - abs(u), 1.0f / r, 1.0f)) : 0.0f;
            float sp, cp;
            sincos(phi, sp, cp);
            float xy_s = sqrt(mad(-r, r, 2.0f)) * r;
            float rx = ((u < 0.0f) ? -abs(cp) : abs(cp)) * xy_s;
            float ry = ((v < 0.0f) ? -abs(sp) : abs(sp)) * xy_s;
            float za = abs(mad(-r, r, 1.0f));
            float rz = (d < 0.0f) ? -za : za;

            uint   rad_u    = asuint(rayRadBuf.Load(int(ray_idx)).x);
            float  hit_dist = rayDistBuf.Load(int(ray_idx)).x;
            float3 rad      = unpack_rgb9e5(rad_u);

            if (is_sky_probe && sample_idx > 119u)
            {
                float fade = saturate((hit_dist + asfloat(0xbdcccccdu)) * 10.0f);
                rad *= fade;
            }

            gs_dx[sample_idx] = rx;
            gs_dy[sample_idx] = ry;
            gs_dz[sample_idx] = rz;
            float3 rcl = min(65504.0f, rad);
            gs_rad[sample_idx] = uint2(
                f32tof16(rcl.x) | (f32tof16(rcl.y) << 16u),
                f32tof16(rcl.z) | (f32tof16(hit_dist) << 16u)
            );
        }
    }

    // Step 3: Reduce valid sample count (2 atomics total vs 64) + Barrier 2.
    uint w_cnt = WaveActiveSum(local_valid_cnt);
    if (WaveIsFirstLane() && w_cnt != 0u)
        InterlockedAdd(gs_stats[3], w_cnt);

    GroupMemoryBarrierWithGroupSync();

    // Step 4: 8x8 octahedral texel splatting & thread-0 Karis sky average.
    const uint total_samples = gs_stats[3];
    float3 out_rad  = 0.0f;
    float  out_dist = 0.0f;
    float3 out_sky  = 0.0f;

    if (total_samples != 0u)
    {
        const uint inject_count = is_sky_probe ? ((total_samples > 8u) ? (total_samples - 8u) : 0u) : total_samples;
        if (inject_count != 0u)
        {
            // Zero-atomic coarse 2x2 octahedral-tile bitmask build (16 tiles x 4 uint32 = 256 B LDS).
            // Each thread tid (0..63) owns one unique (tile, word) pair covering 32 samples.
            // inject_count is workgroup-uniform and guaranteed <= 128.
            {
                const uint tile = tid >> 2u;
                const uint word = tid & 3u;
                const uint base = word << 5u;
                const uint end  = min(inject_count, base + 32u);
                uint mask = 0u;
                if (base < end)
                {
                    const uint bx = (tile & 3u) << 1u;
                    const uint by = (tile >> 2u) << 1u;
                    float3 d00 = oct_texel_local_dir(bx,      by);
                    float3 d10 = oct_texel_local_dir(bx + 1u, by);
                    float3 d01 = oct_texel_local_dir(bx,      by + 1u);
                    float3 d11 = oct_texel_local_dir(bx + 1u, by + 1u);
                    float3 c_loc = normalize(d00 + d10 + d01 + d11);
                    float  min_cos = min(min(dot(d00, c_loc), dot(d10, c_loc)), min(dot(d01, c_loc), dot(d11, c_loc)));
                    float  sin_a   = sqrt(max(0.0f, 1.0f - min_cos * min_cos));
                    // Spherical triangle inequality for cone half-angle arccos(0.984375) = 10.1436 deg
                    // (cos = 0.984375, sin = 0.1760846), with -0.002 safety margin for FP32 rounding.
                    float  cos_bound = min_cos * 0.984375f - sin_a * 0.176085f - 0.002f;

                    float3 ct = float3(
                        mad(N.x, c_loc.z, mad(b_xy, c_loc.y, t_x * c_loc.x)),
                        mad(N.y, c_loc.z, mad(b_y,  c_loc.y, t_y * c_loc.x)),
                        mad(N.z, c_loc.z, mad(N.y,  c_loc.y, nx_sgn * c_loc.x))
                    );

                    for (uint s = base; s < end; ++s)
                    {
                        float cdp = mad(ct.z, gs_dz[s], mad(ct.x, gs_dx[s], ct.y * gs_dy[s]));
                        if (cdp > cos_bound)
                            mask |= (1u << (s - base));
                    }
                }
                gs_tile_mask[tile][word] = mask;
            }

            GroupMemoryBarrierWithGroupSync();

            float3 ld = oct_texel_local_dir(gtid.x, gtid.y);
            float wx = mad(N.x, ld.z, mad(b_xy, ld.y, t_x * ld.x));
            float wy = mad(N.y, ld.z, mad(b_y,  ld.y, t_y * ld.x));
            float wz = mad(N.z, ld.z, mad(N.y,  ld.y, nx_sgn * ld.x));

            const uint my_tile = (gtid.y >> 1u) * 4u + (gtid.x >> 1u);
            float4 sum4  = 0.0f;
            float  sum_w = 0.0f;

            // Sparse bit-scan over samples passing the conservative 2x2 tile cone bound.
            // Bits are visited in strictly increasing sample order (0..inject_count-1) for bit-exact sums.
            [unroll]
            for (uint w = 0u; w < 4u; ++w)
            {
                uint m    = gs_tile_mask[my_tile][w];
                uint base = w << 5u;
                while (m != 0u)
                {
                    uint bit = firstbitlow(m);
                    m &= (m - 1u);
                    uint  i  = base + bit;
                    float dp = saturate(mad(wz, gs_dz[i], mad(wx, gs_dx[i], wy * gs_dy[i])));
                    if (dp > 0.984375f)
                    {
                        float4 s4 = unpack_gs_rad(gs_rad[i]);
                        float  wt = saturate(64.0f * (dp - 0.984375f));
                        sum4  = mad(s4, wt, sum4);
                        sum_w += wt;
                    }
                }
            }

            if (sum_w > 0.0f)
            {
                float inv_w = 1.0f / sum_w;
                out_rad  = float3(mul_legacy(sum4.x, inv_w), mul_legacy(sum4.y, inv_w), mul_legacy(sum4.z, inv_w));
                out_dist = mul_legacy(sum4.w, inv_w);
            }
            else
            {
                // Exact fallback when no sample falls inside the 0.984375 cone: scan all samples for max dp > 0.
                float max_dp   = 0.0f;
                uint  near_idx = 0xFFFFFFFFu;
                for (uint i = 0u; i < inject_count; ++i)
                {
                    float dp = saturate(mad(wz, gs_dz[i], mad(wx, gs_dx[i], wy * gs_dy[i])));
                    if (dp > max_dp)
                    {
                        max_dp   = dp;
                        near_idx = i;
                    }
                }
                if (near_idx != 0xFFFFFFFFu)
                {
                    float4 near4 = unpack_gs_rad(gs_rad[near_idx]);
                    out_rad  = near4.xyz;
                    out_dist = near4.w;
                }
            }
        }

        // Thread 0 only: 8-sample Karis average of sky tail gs_rad[120..127].
        if (is_sky_probe && tid == 0u)
        {
            uint expOff;
            ByteAddressBuffer expBuf = open_raw_word(t_tables.Load(tab0 + 92u), expOff);
            float pre_exp = asfloat(expBuf.Load(expOff));

            Texture2D<float4> autoExpTex = open_tex_srv(t_tables.Load(tab0 + 320u));
            float exp_k = asfloat(0x3c23d70au) * autoExpTex.Load(int3(0, 0, 0)).x;

            float3 sc = 0.0f;
            float  sw = 0.0f;
            [unroll]
            for (uint k = 0u; k < 8u; ++k)
            {
                uint2  sr = gs_rad[120u + k];
                float3 c  = float3(f16tof32(sr.x & 0xFFFFu), f16tof32(sr.x >> 16u), f16tof32(sr.y & 0xFFFFu));
                float3 ce = pre_exp * c;
                float  lum = dot(ce, kLumW);
                float  wk  = 1.0f / mad(lum, exp_k, 1.0f);
                sc = mad(c, wk, sc);
                sw += wk;
            }

            if (sw > 0.0f)
            {
                float inv = 1.0f / sw;
                out_sky = float3(mul_legacy(sc.x, inv), mul_legacy(sc.y, inv), mul_legacy(sc.z, inv));
            }
            else
            {
                out_sky = sc;
            }
        }
    }

    // Step 5: Store 8x8 probe radiance & hit distance atlases, plus thread-0 buffer UAVs.
    uint3 t1_52_60 = t_tables.Load3(tab1 + 52u); // hitDistUAV, radFloatUAV, radRGB9E5UAV
    uint  pfOff;
    ByteAddressBuffer pfCBV = open_cbv_word(t_tables.Load(tab1 + 72u), pfOff);
    uint use_rgb9e5 = pfCBV.Load(pfOff + 44u);

    const uint2 atlas_coord = uint2(
        ((probe_id << 3u) & 2040u) + gtid.x,
        ((probe_id >> 5u) & 134217720u) + gtid.y
    );

    if (use_rgb9e5 != 0u)
    {
        RWTexture2D<float4> radUav = open_tex_uav(t1_52_60.z);
        radUav[atlas_coord] = asfloat(pack_rgb9e5(out_rad)).xxxx;
    }
    else
    {
        RWTexture2D<float4> radUav = open_tex_uav(t1_52_60.y);
        radUav[atlas_coord] = float4(out_rad, 0.0f);
    }

    RWTexture2D<float4> distUav = open_tex_uav(t1_52_60.x);
    distUav[atlas_coord] = float4(out_dist, 0.0f, 0.0f, 0.0f);

    if (tid != 0u)
        return;

    uint3 t1_40_48 = t_tables.Load3(tab1 + 40u); // fogStatsUAV, probeWeightUAV, skyAvgUAV
    const uint oi = min(probe_id, TYPED_MAX_IDX);

    RWBuffer<float4> weightUav = open_typed_uav(t1_40_48.y);
    weightUav[oi] = float4(asfloat(uint(float(gs_stats[4]) * 0.03125f)), 0.0f, 0.0f, 0.0f);

    RWBuffer<float4> skyUav = open_typed_uav(t1_40_48.z);
    skyUav[oi] = asfloat(pack_rgb9e5(out_sky)).xxxx;

    uint wCBVOff;
    ByteAddressBuffer wCBV = open_cbv_word(t_tables.Load(tab0 + 492u), wCBVOff);
    float fog_max_h = asfloat(wCBV.Load(wCBVOff + 2764u));

    uint b0_5   = uint(saturate(1.0f - mul_legacy(float(gs_stats[0]) * asfloat(0x3b808081u), 1.0f / fog_max_h)) * 63.0f);
    uint b6_10  = uint(saturate(float(gs_stats[2]) * asfloat(0x39008081u)) * 31.0f);
    uint b11_15 = uint(saturate(float(gs_stats[1]) * asfloat(0x39008081u)) * 31.0f);

    RWBuffer<float4> fogStatsUav = open_typed_uav(t1_40_48.x);
    fogStatsUav[oi] = asfloat(b0_5 | (b6_10 << 6u) | (b11_15 << 11u)).xxxx;
}
