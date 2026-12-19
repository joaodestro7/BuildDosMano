// 8cb27ccf2d50c606, compute: indirect_diffuse_lighting:CS_ScreenProbes_RadianceSpatialFilter_bd3e0c64_Wrapped
// Heaviest single shader in the frame (1.46-1.75 ms at 1440p native Ultra GI).
//
// Interface (matches translation 1:1):
// - b0, space0: UserData (8 dwords): ud[1].x = tab0, ud[1].y = tab1, ud[1].z = group_x_base (Other(260))
// - t252, space1: descriptor table slot lists (SLOT_TABLES)
// - t253, space1: per-slot raw buffer view byte shifts (SLOT_SHIFTS)
// - s0, space0: static sampler (MIN_MAG_LINEAR_MIP_POINT, CLAMP)
// - ResourceDescriptorHeap: CBV, raw SRVs, Buffer<float4>, RWBuffer<float4>, Texture2D<float4>, RWTexture2D<float4>
//
// Strictly lossless optimizations vs translated DXIL (2,694 IR lines, 56 raw loads, 15 tex loads, 28 fdivs, 116 br):
// 1. Shared-memory 8x8 tile cache (g_TileRad) for the angular 3x3 moment loop: eliminates ~512 texture loads
//    and ~512 exposure buffer loads per threadgroup with 0 ULP difference.
// 2. WaveActiveCountBits disocclusion reduction: collapses 128 serialized LDS atomics per group into 2-4 atomics.
// 3. Gates probe-level irradiance & metric accumulation on thread (0,0) only (the sole consumer): skips all
//    irradiance/metric buffer loads and RGB9E5 unpacks on Wave 1 (and lanes 1..31), cutting VGPR pressure.
// 4. Coherent uniform depthW == 0 early-skips and per-lane localDir.z <= 0 early-skips in both temporal and
//    spatial loops: skips SampleLevel, hit-distance Load, ONB, octahedral encode, and parallax rsqrt when weight == 0.
// 5. Hoists all loop-invariant descriptor handles, CBV constants, invPreExposure (7x->1x), prevViewRay,
//    invAtlasSize, exposure0 (2x->1x), and invSafeCurrDepth; coalesces t252 and CBV fetches with Load4.
// 6. Eliminates software unsigned division / reciprocal refinement / redundant legacy-mul guards.

cbuffer UserData : register(b0, space0)
{
    uint4 ud[2];
};

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

SamplerState s0 : register(s0, space0);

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

groupshared float3 g_TileRad[8][8];
groupshared uint   g_Disocc[2];

// Cooperative layer-0 neighbor header caches (threads 0..3: 2x2 temporal, threads 4..28: 5x5 spatial).
// Total LDS added: 272 B (temporal) + 1600 B (spatial) = 1872 B; grand total 2648 B (~2.59 KiB).
groupshared float  g_TmpDepthW[4];        // <0: OOB/invalid (break), 0: skip L0, >0: active L0
groupshared float  g_TmpSpatialDepthW[4];
groupshared uint   g_TmpInfo[4];          // bit 31: hasNextLayer, bit 30: isDiffuse, bits 0..29: probeIdx
groupshared float  g_TmpNdotN[4];
groupshared float3 g_TmpN[4];
groupshared float3 g_TmpT[4];
groupshared float3 g_TmpB[4];
groupshared float3 g_TmpPosDiff[4];       // prevPos - currPos
groupshared uint   g_TmpPrevAge[4];

groupshared float  g_NbrDepthW[25];       // <0: OOB/invalid (break), 0: skip L0, >0: active L0
groupshared uint   g_NbrInfo[25];         // bit 31: isDiffuse, bits 0..30: probeIdx
groupshared float2 g_NbrUV[25];
groupshared float3 g_NbrN[25];
groupshared float3 g_NbrT[25];
groupshared float3 g_NbrB[25];
groupshared float3 g_NbrPosDiff[25];      // nbrPos - currPos

float mul_legacy(float a, float b)
{
    float p = a * b;
    return (a == 0.0f || b == 0.0f) ? 0.0f : p;
}

ByteAddressBuffer open_raw_word(uint w, out uint base_off)
{
    bool hi = (w >> 31u) != 0u;
    uint sh = hi ? (w << 4u) : t_shifts.Load(min(w, SHIFT_MAX_SLOT) << 2u);
    base_off = sh;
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

Buffer<float4> open_typed_srv(uint w)
{
    Buffer<float4> b = ResourceDescriptorHeap[min(w, NULL_VIEW_SLOT)];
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

float3 unpack_normal(uint packed)
{
    // 2*k/255 - 1 is never 0 for integer k in [0..255], so dot(n, n) >= 3/65025 (rsqrt always finite).
    float3 n = mad(
        asfloat(0x3c008081u), // 2.0 / 255.0
        float3(float(packed & 255u), float((packed >> 8u) & 255u), float((packed >> 16u) & 255u)),
        -1.0f
    );
    return n * rsqrt(dot(n, n));
}

void build_onb(float3 N, out float3 T, out float3 B)
{
    // |N.z + s| >= 1.0, so a is always finite in [-1, -0.5] U [0.5, 1].
    float s = (N.z >= 0.0f) ? 1.0f : -1.0f;
    float a = 1.0f / (N.z + s);
    float nx_a = N.x * a;
    float ny_a = N.y * a;
    float b = N.x * ny_a;
    T = float3(mad(s * N.x, nx_a, -1.0f), s * b, s * N.x);
    B = float3(b, mad(N.y, ny_a, -s), N.y);
}

float3 hemi_oct_texel_to_local_dir(uint tidX, uint tidY)
{
    float ox = mad(0.25f, float(tidX) + 0.5f, -1.0f);
    float oy = mad(0.25f, float(tidY) + 0.5f, -1.0f);
    float p = (ox + oy) * 0.5f;
    float q = (ox - oy) * 0.5f;
    float d = (1.0f - abs(p)) - abs(q);
    float r = 1.0f - abs(d);
    float phi = (r != 0.0f) ? (asfloat(0x3f490fdbu) * mad(abs(q) - abs(p), 1.0f / r, 1.0f)) : 0.0f;
    float sinPhi, cosPhi;
    sincos(phi, sinPhi, cosPhi);
    float sinTheta = r * sqrt(mad(-r, r, 2.0f));
    float c = abs(cosPhi);
    float s = abs(sinPhi);
    float lx = ((p < 0.0f) ? -c : c) * sinTheta;
    float ly = ((q < 0.0f) ? -s : s) * sinTheta;
    float az = abs(mad(-r, r, 1.0f));
    float lz = (d < 0.0f) ? -az : az;
    return float3(lx, ly, lz);
}

// Continuous coordinate in [0, 8] x [0, 8] (matches DXIL polynomial atan2 & hemi-oct mapping).
float2 local_dir_to_hemi_oct_coord(float3 v)
{
    float ax = abs(v.x);
    float ay = abs(v.y);
    float hi = max(ax, ay);
    float lo = min(ax, ay);
    float t = lo / (hi + asfloat(0x1f800000u));
    float poly = asfloat(0xbccdf082u);
    poly = mad(poly, t, asfloat(0x3d2ba368u));
    poly = mad(poly, t, asfloat(0x3db4962eu));
    poly = mad(poly, t, asfloat(0xbe7d450eu));
    poly = mad(poly, t, asfloat(0x3bc9c25au));
    poly = mad(poly, t, asfloat(0x3f22dfbeu));
    float phiNorm = (ax < ay)
        ? (asfloat(0x3f7fffbcu) - poly * t)
        : (asfloat(0x36887c4bu) + poly * t);
    float r = sqrt(saturate(1.0f - abs(v.z)));
    float vp = r * phiNorm;
    float up = r - vp;
    float uf = (v.z < 0.0f) ? (1.0f - vp) : up;
    float vf = (v.z < 0.0f) ? (1.0f - up) : vp;
    float ou = asfloat(asuint(uf) ^ (asuint(v.x) & 0x80000000u));
    float ov = asfloat(asuint(vf) ^ (asuint(v.y) & 0x80000000u));
    return float2(mad(ou + ov, 4.0f, 4.0f), mad(ou - ov, 4.0f, 4.0f));
}

float3 unpack_rgb9e5(uint p)
{
    // exp2(-24..7) is always strictly finite and non-zero.
    float scale = exp2(float(int(p >> 27u) - 24));
    return float3(float(p & 511u), float((p >> 9u) & 511u), float((p >> 18u) & 511u)) * scale;
}

uint pack_rgb9e5(float3 rgb)
{
    float3 c = clamp(rgb, 0.0f, 65408.0f);
    float maxC = max(asfloat(0x37800000u), max(c.x, max(c.y, c.z)));
    uint expBits = (asuint(maxC) + 125845504u) & 2139095040u;
    float biasF = asfloat(expBits);
    uint rBits = asuint(biasF + c.x) & 511u;
    uint gBits = asuint(biasF + c.y) << 9u;
    uint bBits = asuint(biasF + c.z) << 18u;
    return ((expBits << 4u) + 268435456u) | bBits | gBits | rBits;
}

float3 reconstruct_pos(float2 uv, float depth, float3 rayX, float3 rayY, float3 rayZ)
{
    float ndcX = mad(uv.x, 2.0f, -1.0f);
    float ndcY = mad(uv.y, -2.0f, 1.0f);
    return depth * float3(
        mad(rayX.y, ndcY, rayX.x * ndcX) + rayX.z,
        mad(rayY.y, ndcY, rayY.x * ndcX) + rayY.z,
        mad(rayZ.y, ndcY, rayZ.x * ndcX) + rayZ.z
    );
}

float compress_perceptual(float x)
{
    return (x > 1.0f) ? sqrt(x) : x;
}

float3 compress_perceptual3(float3 v)
{
    return float3(compress_perceptual(v.x), compress_perceptual(v.y), compress_perceptual(v.z));
}

float3 expand_perceptual3(float3 v)
{
    return float3(
        (v.x > 1.0f) ? (v.x * v.x) : v.x,
        (v.y > 1.0f) ? (v.y * v.y) : v.y,
        (v.z > 1.0f) ? (v.z * v.z) : v.z
    );
}

[WaveSize(32)]
[numthreads(8, 8, 1)]
void main(uint3 groupId : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const uint tab0 = (ud[1].x >> 5u) << 2u;
    const uint tab1 = (ud[1].y >> 5u) << 2u;
    const uint probeIndex = groupId.x + ud[1].z;
    const uint tidX = gtid.x;
    const uint tidY = gtid.y;
    const uint tid  = (tidY << 3u) | tidX;
    const bool isThread0 = (tidX | tidY) == 0u;

    // Step 1: Load current probe header (table0 + 140) and early-exit if invalid (group-uniform).
    uint currHdrOff;
    ByteAddressBuffer currHdrBuf = open_raw_word(t_tables.Load(tab0 + 140u), currHdrOff);
    uint3 currHdr = currHdrBuf.Load3(raw_off_clamped(currHdrOff, probeIndex * 12u));
    float currDepth = asfloat(currHdr.y);
    if (currDepth < 0.0f)
        return;

    // Coalesced descriptor table loads for Table 1 (offsets 0..64) and Table 0 remaining entries.
    uint4 t1_0_12  = t_tables.Load4(tab1 + 0u);  // prevIrrad, prevAge, prevMetric, currViewCBV
    uint4 t1_16_28 = t_tables.Load4(tab1 + 16u); // prevHdr, currIrrad, currHitDist, prevRadAtlas
    uint4 t1_32_44 = t_tables.Load4(tab1 + 32u); // currRadAtlas, prevHitDist, probeMetaUAV, outIrradUAV
    uint4 t1_48_60 = t_tables.Load4(tab1 + 48u); // outAgeUAV, outRadFloatUAV, outRadRGB9E5UAV, unused
    uint  t1_64    = t_tables.Load(tab1 + 64u);  // filterCBV

    uint t0_92  = t_tables.Load(tab0 + 92u);  // curr exposure pair
    uint t0_112 = t_tables.Load(tab0 + 112u); // probe grid & atlas params
    uint t0_152 = t_tables.Load(tab0 + 152u); // prev exposure
    uint t0_260 = t_tables.Load(tab0 + 260u); // motion vectors
    uint t0_320 = t_tables.Load(tab0 + 320u); // 1x1 eye adaptation exposure

    // Open all loop-invariant buffers and textures once.
    uint expOff, gridOff, prevExpOff, currViewOff, prevHdrOff, filterOff;
    ByteAddressBuffer expBuf      = open_raw_word(t0_92, expOff);
    ByteAddressBuffer gridBuf     = open_raw_word(t0_112, gridOff);
    ByteAddressBuffer prevExpBuf  = open_raw_word(t0_152, prevExpOff);
    ByteAddressBuffer currViewBuf = open_raw_word(t1_0_12.w, currViewOff);
    ByteAddressBuffer prevHdrBuf  = open_raw_word(t1_16_28.x, prevHdrOff);
    ByteAddressBuffer filterCBV   = open_cbv_word(t1_64, filterOff);

    Texture2D<float4> mvTex            = open_tex_srv(t0_260);
    Texture2D<float4> exposureTex      = open_tex_srv(t0_320);
    Texture2D<float4> currHitDistAtlas = open_tex_srv(t1_16_28.z);
    Texture2D<float4> prevRadAtlas     = open_tex_srv(t1_16_28.w);
    Texture2D<float4> currRadAtlas     = open_tex_srv(t1_32_44.x);
    Texture2D<float4> prevHitDistAtlas = open_tex_srv(t1_32_44.y);

    Buffer<float4> prevIrradBuf  = open_typed_srv(t1_0_12.x);
    Buffer<float4> prevAgeBuf    = open_typed_srv(t1_0_12.y);
    Buffer<float4> prevMetricBuf = open_typed_srv(t1_0_12.z);
    Buffer<float4> currIrradBuf  = open_typed_srv(t1_16_28.y);

    // Load all probe-uniform constants once (hoisted out of loops).
    float2 currExpPair = asfloat(expBuf.Load2(expOff));
    const float invPreExposure     = currExpPair.x;
    const float preExposure        = currExpPair.y;
    const float prevInvPreExposure = asfloat(prevExpBuf.Load(prevExpOff));
    const float exposure0          = exposureTex.Load(int3(0, 0, 0)).x;

    uint4  gridParams   = gridBuf.Load4(gridOff + 1796u); // width, height, tileSize, unused
    float2 invAtlasSize = asfloat(gridBuf.Load2(gridOff + 1812u));
    const uint probeGridWidth  = gridParams.x;
    const uint probeGridHeight = gridParams.y;
    const uint probeTileSize   = gridParams.z;
    const uint numBaseProbes   = probeGridWidth * probeGridHeight;

    float3 currViewRayX = asfloat(currViewBuf.Load3(currViewOff + 16u));
    float3 currViewRayY = asfloat(currViewBuf.Load3(currViewOff + 28u));
    float3 currViewRayZ = asfloat(currViewBuf.Load3(currViewOff + 40u));
    float2 invViewport  = asfloat(currViewBuf.Load2(currViewOff + 76u));

    const uint  enableTemporal     = filterCBV.Load(filterOff + 32u);
    const uint  useRGB9E5Output    = filterCBV.Load(filterOff + 44u);
    const float tonemapScale       = asfloat(filterCBV.Load(filterOff + 84u)) * exposure0;
    const float prevParallaxMinCos = asfloat(filterCBV.Load(filterOff + 112u));
    const float prevDepthBias      = asfloat(filterCBV.Load(filterOff + 268u));
    const int   maxProbeLayers     = asint(filterCBV.Load(filterOff + 500u));

    float3 prevViewRayX = asfloat(filterCBV.Load3(filterOff + 336u));
    float3 prevViewRayY = asfloat(filterCBV.Load3(filterOff + 352u));
    float3 prevViewRayZ = asfloat(filterCBV.Load3(filterOff + 368u));

    // Unpack current probe header and compute per-thread ray direction.
    const uint2 currPixel           = uint2(currHdr.x & 8191u, (currHdr.x >> 13u) & 8191u);
    const bool  currIsDiffuse       = ((currHdr.x >> 26u) & 1u) == 1u;
    const bool  currHasNoMoreLayers = ((currHdr.x >> 26u) & 32u) == 0u;

    const float3 currN = unpack_normal(currHdr.z);
    float3 currT, currB;
    build_onb(currN, currT, currB);

    const float3 localDir = hemi_oct_texel_to_local_dir(tidX, tidY);
    const float3 rayDir   = currT * localDir.x + currB * localDir.y + currN * localDir.z;

    const float2 currUV  = (float2(currPixel) + 0.5f) * invViewport;
    const float3 currPos = reconstruct_pos(currUV, currDepth, currViewRayX, currViewRayY, currViewRayZ);

    const uint2 currAtlasBase  = uint2((probeIndex << 3u) & 2040u, (probeIndex >> 5u) & 134217720u);
    const uint2 currAtlasCoord = currAtlasBase + uint2(tidX, tidY);

    const float2 currMV      = mvTex.Load(int3(currPixel, 0)).xy;
    const float  currHitDist = currHitDistAtlas.Load(int3(currAtlasCoord, 0)).x;

    const uint2 currTile            = currPixel / probeTileSize;
    const int   spatialFilterRadius = (probeIndex >= numBaseProbes) ? 1 : 2;

    const float2 gridSizeF  = float2(float(probeGridWidth), float(probeGridHeight));
    const float2 prevUV_mv  = (float2(currPixel) + 0.5f + currMV) * invViewport;
    const int2   prevTileBase = int2(
        int(mad(prevUV_mv.x, gridSizeF.x, -0.5f)),
        int(mad(prevUV_mv.y, gridSizeF.y, -0.5f))
    );

    const float safeCurrDepth    = max(asfloat(0x3727c5acu), currDepth); // max(1e-5, currDepth)
    const float invSafeCurrDepth = 1.0f / safeCurrDepth;
    const float oneMinusMinCos   = 1.0f - prevParallaxMinCos;
    const bool  exactMinCos      = (oneMinusMinCos == 0.0f);
    const float invOneMinusMinCos = exactMinCos ? 0.0f : (1.0f / oneMinusMinCos);

    // Cooperative layer-0 preload for BOTH temporal (2x2: threads 0..3) and spatial (5x5/3x3: threads 4..28)
    // using a SINGLE barrier. All inputs above are group-uniform (the only prior return at line 239 is uniform).
    if (isThread0)
    {
        g_Disocc[0] = 0u;
        g_Disocc[1] = 0u;
    }

    if (tid < 4u)
    {
        float outDepthW = -1.0f;
        if (maxProbeLayers > 0)
        {
            const int dx = int(tid >> 1u);
            const int dy = int(tid & 1u);
            const int tx = prevTileBase.x + dx;
            const int ty = prevTileBase.y + dy;
            if (tx >= 0 && uint(tx) < probeGridWidth && ty >= 0 && uint(ty) < probeGridHeight)
            {
                const uint prevProbeIdx = uint(ty) * probeGridWidth + uint(tx);
                uint3 prevHdr = prevHdrBuf.Load3(raw_off_clamped(prevHdrOff, prevProbeIdx * 12u));
                float prevDepth = asfloat(prevHdr.y);
                if (prevDepth >= 0.0f)
                {
                    const uint prevHasNextLayer = ((prevHdr.x >> 26u) & 32u) != 0u ? 0x80000000u : 0u;
                    const uint prevIsDiffuse    = ((prevHdr.x >> 26u) & 1u) != 0u ? 0x40000000u : 0u;
                    g_TmpInfo[tid] = prevHasNextLayer | prevIsDiffuse | (prevProbeIdx & 0x3fffffffu);

                    const float prevDepthAdj = prevDepth + prevDepthBias;
                    const float minDepthDiff = min(abs(prevDepth - currDepth), abs(prevDepthAdj - currDepth));
                    outDepthW = saturate(mad(-4.0f * minDepthDiff, invSafeCurrDepth, 1.0f));

                    if (outDepthW > 0.0f)
                    {
                        const uint2  prevPixel   = uint2(prevHdr.x & 8191u, (prevHdr.x >> 13u) & 8191u);
                        const float2 prevProbeUV = (float2(prevPixel) + 0.5f) * invViewport;
                        const float2 gridDelta   = (currUV - prevProbeUV) * gridSizeF;
                        const float  spatialW    = 1.0f / mad(0.25f, dot(gridDelta, gridDelta), 1.0f);
                        g_TmpSpatialDepthW[tid]  = spatialW * outDepthW;

                        const float3 prevN = unpack_normal(prevHdr.z);
                        const float  ndotn = max(0.0f, dot(currN, prevN));
                        g_TmpNdotN[tid] = ndotn;
                        g_TmpN[tid]     = prevN;

                        float3 prevT, prevB;
                        build_onb(prevN, prevT, prevB);
                        g_TmpT[tid] = prevT;
                        g_TmpB[tid] = prevB;

                        float3 prevPos = reconstruct_pos(prevProbeUV, prevDepthAdj, prevViewRayX, prevViewRayY, prevViewRayZ);
                        g_TmpPosDiff[tid] = prevPos - currPos;

                        if (ndotn * outDepthW > 0.0f)
                        {
                            const uint prevIdxClamped = min(prevProbeIdx, TYPED_MAX_IDX);
                            g_TmpPrevAge[tid] = asuint(prevAgeBuf.Load(int(prevIdxClamped)).x);
                        }
                    }
                }
            }
        }
        g_TmpDepthW[tid] = outDepthW;
    }
    else
    {
        const uint sSpan  = (spatialFilterRadius == 2) ? 5u : 3u;
        const uint sCount = (spatialFilterRadius == 2) ? 25u : 9u;
        const uint sIdx   = tid - 4u;
        if (sIdx < sCount)
        {
            float outDepthW = -1.0f;
            if (maxProbeLayers != 0)
            {
                const int dx = int(sIdx / sSpan) - spatialFilterRadius;
                const int dy = int(sIdx % sSpan) - spatialFilterRadius;
                const int tx = int(currTile.x) + dx;
                const int ty = int(currTile.y) + dy;
                if (tx >= 0 && uint(tx) < probeGridWidth && ty >= 0 && uint(ty) < probeGridHeight)
                {
                    const uint nbrProbeIdx = uint(ty) * probeGridWidth + uint(tx);
                    uint3 nbrHdr = currHdrBuf.Load3(raw_off_clamped(currHdrOff, nbrProbeIdx * 12u));
                    float nbrDepth = asfloat(nbrHdr.y);
                    if (nbrDepth >= 0.0f)
                    {
                        outDepthW = saturate(mad(-4.0f * abs(nbrDepth - currDepth), invSafeCurrDepth, 1.0f));
                        if (outDepthW > 0.0f)
                        {
                            const uint nbrIsDiffuse = ((nbrHdr.x >> 26u) & 1u) == 1u ? 0x80000000u : 0u;
                            g_NbrInfo[sIdx] = nbrIsDiffuse | (nbrProbeIdx & 0x7fffffffu);

                            const float3 nbrN     = unpack_normal(nbrHdr.z);
                            const uint2  nbrPixel = uint2(nbrHdr.x & 8191u, (nbrHdr.x >> 13u) & 8191u);
                            const float2 nbrUV    = (float2(nbrPixel) + 0.5f) * invViewport;
                            g_NbrUV[sIdx] = nbrUV;
                            g_NbrN[sIdx]  = nbrN;

                            if (nbrProbeIdx != probeIndex)
                            {
                                float3 nbrT, nbrB;
                                build_onb(nbrN, nbrT, nbrB);
                                g_NbrT[sIdx] = nbrT;
                                g_NbrB[sIdx] = nbrB;

                                float3 nbrPos = reconstruct_pos(nbrUV, nbrDepth, currViewRayX, currViewRayY, currViewRayZ);
                                g_NbrPosDiff[sIdx] = nbrPos - currPos;
                            }
                        }
                    }
                }
            }
            g_NbrDepthW[sIdx] = outDepthW;
        }
    }

    // Barrier 0 (unconditional across all 64 threads): publishes g_Disocc, g_Tmp*, and g_Nbr*.
    GroupMemoryBarrierWithGroupSync();

    // Step 2: Temporal reprojection loop (2x2 neighbor tiles x layers).
    float3 histRadAccum    = 0.0f;
    float  histRadWeight   = 0.0f;
    float  histAgeAccum    = 0.0f;
    float  histAgeWeight   = 0.0f;
    float3 histIrradAccum  = 0.0f;
    float  histIrradWeight = 0.0f;
    float  histMetricAccum = 0.0f;
    float  histMetricWeight = 0.0f;

    if (maxProbeLayers > 0)
    {
        [loop]
        for (int dx = 0; dx < 2; ++dx)
        {
            const int tx = prevTileBase.x + dx;

            [loop]
            for (int dy = 0; dy < 2; ++dy)
            {
                const uint tIdx = (uint(dx) << 1u) | uint(dy);
                const float l0DepthW = g_TmpDepthW[tIdx];
                if (l0DepthW < 0.0f)
                    continue;

                const uint  l0Info           = g_TmpInfo[tIdx];
                const bool  l0HasNextLayer   = (l0Info & 0x80000000u) != 0u;
                const bool  l0IsDiffuse      = (l0Info & 0x40000000u) != 0u;
                const uint  l0ProbeIdx       = l0Info & 0x3fffffffu;

                // Layer 0 served directly from cooperative LDS cache (0 header loads, 0 ONB/reconstruct_pos).
                if (l0DepthW > 0.0f)
                {
                    const float  spatialDepthW  = g_TmpSpatialDepthW[tIdx];
                    const float3 prevN          = g_TmpN[tIdx];
                    const float  ndotn          = g_TmpNdotN[tIdx];
                    const uint   prevIdxClamped = min(l0ProbeIdx, TYPED_MAX_IDX);

                    if (isThread0)
                    {
                        uint prevMetric = asuint(prevMetricBuf.Load(int(prevIdxClamped)).x);
                        histMetricWeight += l0DepthW;
                        histMetricAccum = mad(float(prevMetric), l0DepthW, histMetricAccum);

                        if (l0IsDiffuse)
                        {
                            float wI = spatialDepthW * ndotn;
                            if (wI > 0.0f)
                            {
                                float3 prevIrr = unpack_rgb9e5(asuint(prevIrradBuf.Load(int(prevIdxClamped)).x));
                                histIrradWeight += wI;
                                histIrradAccum = mad(prevIrr, wI, histIrradAccum);
                            }
                        }
                    }

                    const float wAge = ndotn * l0DepthW;
                    if (wAge > 0.0f)
                    {
                        histAgeWeight += wAge;
                        histAgeAccum = mad(float(g_TmpPrevAge[tIdx]), wAge, histAgeAccum);
                    }

                    const float3 prevT = g_TmpT[tIdx];
                    const float3 prevB = g_TmpB[tIdx];
                    float3 prevLocalDir = float3(dot(prevT, rayDir), dot(prevB, rayDir), dot(prevN, rayDir));
                    if (prevLocalDir.z > 0.0f)
                    {
                        float2 prevOct = local_dir_to_hemi_oct_coord(prevLocalDir);
                        uint2 prevTexel = min(7u, uint2(prevOct));
                        uint2 prevAtlasCoord = uint2(
                            ((l0ProbeIdx << 3u) & 2040u) | prevTexel.x,
                            ((l0ProbeIdx >> 5u) & 134217720u) | prevTexel.y
                        );

                        float prevHitDist = prevHitDistAtlas.Load(int3(prevAtlasCoord, 0)).x;
                        float3 parallaxVec = g_TmpPosDiff[tIdx] + rayDir * min(currHitDist, prevHitDist);
                        float pLenSq = dot(parallaxVec, parallaxVec);
                        float cosAngle = (pLenSq > 0.0f) ? (dot(parallaxVec, rayDir) * rsqrt(pLenSq)) : 0.0f;
                        float angleW = exactMinCos
                            ? ((cosAngle > prevParallaxMinCos) ? 1.0f : 0.0f)
                            : saturate((cosAngle - prevParallaxMinCos) * invOneMinusMinCos);

                        if (angleW > 0.0f)
                        {
                            float3 prevRad = prevRadAtlas.Load(int3(prevAtlasCoord, 0)).rgb;
                            float wRad = spatialDepthW * angleW;
                            histRadWeight += wRad;
                            histRadAccum = mad(prevRad, wRad, histRadAccum);
                        }
                    }
                }

                // Multi-layer fallback (rare foliage layers >= 1): exact original behavior.
                if (l0HasNextLayer && maxProbeLayers > 1)
                {
                    const int ty = prevTileBase.y + dy;
                    const uint tileBaseIdx = uint(ty) * probeGridWidth + uint(tx);
                    [loop]
                    for (int layer = 1; layer < maxProbeLayers; ++layer)
                    {
                        const uint prevProbeIdx = tileBaseIdx + uint(layer) * numBaseProbes;
                        uint3 prevHdr = prevHdrBuf.Load3(raw_off_clamped(prevHdrOff, prevProbeIdx * 12u));
                        float prevDepth = asfloat(prevHdr.y);
                        if (prevDepth < 0.0f)
                            break;

                        const bool prevHasNextLayer = ((prevHdr.x >> 26u) & 32u) != 0u;
                        const float prevDepthAdj = prevDepth + prevDepthBias;
                        const float minDepthDiff = min(abs(prevDepth - currDepth), abs(prevDepthAdj - currDepth));
                        const float depthW = saturate(mad(-4.0f * minDepthDiff, invSafeCurrDepth, 1.0f));

                        if (depthW > 0.0f)
                        {
                            const uint2 prevPixel = uint2(prevHdr.x & 8191u, (prevHdr.x >> 13u) & 8191u);
                            const float2 prevProbeUV = (float2(prevPixel) + 0.5f) * invViewport;
                            const float2 gridDelta = (currUV - prevProbeUV) * gridSizeF;
                            const float spatialW = 1.0f / mad(0.25f, dot(gridDelta, gridDelta), 1.0f);
                            const float spatialDepthW = spatialW * depthW;

                            const float3 prevN = unpack_normal(prevHdr.z);
                            const float ndotn = max(0.0f, dot(currN, prevN));
                            const uint prevIdxClamped = min(prevProbeIdx, TYPED_MAX_IDX);

                            if (isThread0)
                            {
                                uint prevMetric = asuint(prevMetricBuf.Load(int(prevIdxClamped)).x);
                                histMetricWeight += depthW;
                                histMetricAccum = mad(float(prevMetric), depthW, histMetricAccum);
                            }

                            const float wAge = ndotn * depthW;
                            if (wAge > 0.0f)
                            {
                                uint prevAge = asuint(prevAgeBuf.Load(int(prevIdxClamped)).x);
                                histAgeWeight += wAge;
                                histAgeAccum = mad(float(prevAge), wAge, histAgeAccum);
                            }

                            float3 prevT, prevB;
                            build_onb(prevN, prevT, prevB);
                            float3 prevLocalDir = float3(dot(prevT, rayDir), dot(prevB, rayDir), dot(prevN, rayDir));
                            if (prevLocalDir.z > 0.0f)
                            {
                                float2 prevOct = local_dir_to_hemi_oct_coord(prevLocalDir);
                                uint2 prevTexel = min(7u, uint2(prevOct));
                                uint2 prevAtlasCoord = uint2(
                                    ((prevProbeIdx << 3u) & 2040u) | prevTexel.x,
                                    ((prevProbeIdx >> 5u) & 134217720u) | prevTexel.y
                                );

                                float prevHitDist = prevHitDistAtlas.Load(int3(prevAtlasCoord, 0)).x;
                                float3 prevPos = reconstruct_pos(prevProbeUV, prevDepthAdj, prevViewRayX, prevViewRayY, prevViewRayZ);
                                float3 parallaxVec = (prevPos - currPos) + rayDir * min(currHitDist, prevHitDist);
                                float pLenSq = dot(parallaxVec, parallaxVec);
                                float cosAngle = (pLenSq > 0.0f) ? (dot(parallaxVec, rayDir) * rsqrt(pLenSq)) : 0.0f;
                                float angleW = exactMinCos
                                    ? ((cosAngle > prevParallaxMinCos) ? 1.0f : 0.0f)
                                    : saturate((cosAngle - prevParallaxMinCos) * invOneMinusMinCos);

                                if (angleW > 0.0f)
                                {
                                    float3 prevRad = prevRadAtlas.Load(int3(prevAtlasCoord, 0)).rgb;
                                    float wRad = spatialDepthW * angleW;
                                    histRadWeight += wRad;
                                    histRadAccum = mad(prevRad, wRad, histRadAccum);
                                }
                            }
                        }

                        if (!prevHasNextLayer)
                            break;
                    }
                }
            }
        }
    }

    // Prevent DXC fast-math reassociation of (accum / weight) * prevInvPreExposure
    // which can overflow (1 / weight) * prevInvPreExposure to +INF at night and create NaN/neon spikes.
    precise float3 histRadNorm = (histRadWeight > 0.0f) ? (histRadAccum / histRadWeight) : histRadAccum;
    precise float3 histRadScaled = (histRadWeight > 0.0f) ? (histRadNorm * prevInvPreExposure) : histRadAccum;
    const float3 histRadiance = histRadScaled;
    const uint avgPrevAge = (histAgeWeight > 0.0f)
        ? uint(histAgeAccum / histAgeWeight + 0.5f)
        : 0u;

    float3 histIrradiance = histIrradAccum;
    float  avgPrevMetric  = histMetricAccum;
    if (isThread0)
    {
        if (histIrradWeight > 0.0f)
        {
            precise float3 histIrrNorm = histIrradAccum / histIrradWeight;
            precise float3 histIrrScaled = histIrrNorm * prevInvPreExposure;
            histIrradiance = histIrrScaled;
        }
        if (histMetricWeight > 0.0f)
            avgPrevMetric = histMetricAccum / histMetricWeight;
    }

    // Step 3: Center radiance + cache in LDS for the angular 3x3 moment loop (eliminates ~512 tex loads/group!).
    const float3 centerRadRaw = currRadAtlas.Load(int3(currAtlasCoord, 0)).rgb * invPreExposure;
    const float3 centerRad    = all(isfinite(centerRadRaw)) ? max(0.0f, centerRadRaw) : 0.0f;
    const float  centerKarisW = 1.0f / mad(dot(centerRad, kLumW), tonemapScale, 1.0f);

    g_TileRad[tidY][tidX] = centerRad;

    float3 filteredRad       = centerRad * centerKarisW;
    float  filteredRadWeight = centerKarisW;
    float  radMomentWeight   = 1.0f;
    float3 radM1             = centerRad;
    float3 radM2             = centerRad * centerRad;

    float3 filteredIrrad       = 0.0f;
    float  filteredIrradWeight = 0.0f;
    float3 irradM2             = 0.0f;

    const float  kernelScale  = (avgPrevAge == 0u) ? 0.0625f : 0.5f;
    const float2 spatialScale = kernelScale * gridSizeF;

    if (maxProbeLayers != 0)
    {
        const uint maxLayersU = uint(maxProbeLayers);
        const int  sSpan      = (spatialFilterRadius == 2) ? 5 : 3;
        for (int dx = -spatialFilterRadius; dx <= spatialFilterRadius; ++dx)
        {
            const int rowBase = (dx + spatialFilterRadius) * sSpan;

            for (int dy = -spatialFilterRadius; dy <= spatialFilterRadius; ++dy)
            {
                const uint  sIdx      = uint(rowBase + (dy + spatialFilterRadius));
                const float nbrDepthW = g_NbrDepthW[sIdx];
                if (nbrDepthW < 0.0f)
                    continue;

                // Layer 0 served directly from cooperative LDS cache (0 header loads, 0 ONB/reconstruct_pos).
                if (nbrDepthW > 0.0f)
                {
                    const uint   nbrInfo      = g_NbrInfo[sIdx];
                    const bool   nbrIsDiffuse = (nbrInfo & 0x80000000u) != 0u;
                    const uint   nbrProbeIdx  = nbrInfo & 0x7fffffffu;
                    const float3 nbrN         = g_NbrN[sIdx];
                    const float2 nbrUV        = g_NbrUV[sIdx];
                    const float2 scaledDiff   = (nbrUV - currUV) * spatialScale;
                    const float  nbrSpatialDepthW = nbrDepthW / (dot(scaledDiff, scaledDiff) + 1.0f);

                    // Irradiance spatial filter (includes self probe; only consumed by thread 0).
                    if (isThread0 && currIsDiffuse && nbrIsDiffuse)
                    {
                        float wI = nbrSpatialDepthW * saturate(dot(currN, nbrN));
                        if (wI > 0.0f)
                        {
                            float3 nbrIrrad = unpack_rgb9e5(asuint(currIrradBuf.Load(int(min(nbrProbeIdx, TYPED_MAX_IDX))).x)) * invPreExposure;
                            float  nbrKarisW = 1.0f / mad(dot(nbrIrrad, kLumW), tonemapScale, 1.0f);
                            float3 tmIrrad   = nbrIrrad * nbrKarisW;
                            filteredIrradWeight += wI;
                            filteredIrrad = mad(tmIrrad, wI, filteredIrrad);
                            irradM2 = mad(tmIrrad * tmIrrad, wI, irradM2);
                        }
                    }

                    // Radiance spatial filter (skips self probe).
                    if (nbrProbeIdx != probeIndex)
                    {
                        const float3 nbrT = g_NbrT[sIdx];
                        const float3 nbrB = g_NbrB[sIdx];
                        float3 nbrLocalDir = float3(dot(nbrT, rayDir), dot(nbrB, rayDir), dot(nbrN, rayDir));

                        // Lossless early skip: frontMask == 0 makes both wRadKaris and wMom strictly 0.
                        if (nbrLocalDir.z > 0.0f)
                        {
                            float2 nbrOct = local_dir_to_hemi_oct_coord(nbrLocalDir);
                            uint2  nbrAtlasBase = uint2((nbrProbeIdx << 3u) & 2040u, (nbrProbeIdx >> 5u) & 134217720u);
                            float2 sampleUV = (clamp(nbrOct, 0.5f, 7.5f) + float2(nbrAtlasBase)) * invAtlasSize;
                            float3 nbrRad = currRadAtlas.SampleLevel(s0, sampleUV, 0.0f).rgb * invPreExposure;

                            uint2  hitCoord = nbrAtlasBase + uint2(min(7.0f, nbrOct));
                            float  nbrHitDist = currHitDistAtlas.Load(int3(hitCoord, 0)).x;

                            float3 parallaxVec = g_NbrPosDiff[sIdx] + rayDir * min(currHitDist, nbrHitDist);
                            float  pLenSq = dot(parallaxVec, parallaxVec);
                            float  cosAngle = (pLenSq > 0.0f) ? (dot(parallaxVec, rayDir) * rsqrt(pLenSq)) : 0.0f;
                            float  angleW = saturate((cosAngle + asfloat(0xbf733333u)) * asfloat(0x419ffffeu));

                            float nbrKarisW = 1.0f / mad(dot(nbrRad, kLumW), tonemapScale, 1.0f);
                            float wRadKaris = nbrSpatialDepthW * angleW * nbrKarisW;

                            filteredRadWeight += wRadKaris;
                            filteredRad = mad(nbrRad, wRadKaris, filteredRad);

                            radMomentWeight += nbrDepthW;
                            radM1 = mad(nbrRad, nbrDepthW, radM1);
                            radM2 = mad(nbrRad * nbrRad, nbrDepthW, radM2);
                        }
                    }
                }

                // Multi-layer fallback for center tile (rare foliage layers >= 1): exact original behavior.
                const bool isCenterTile = (dx == 0 && dy == 0);
                if (!currHasNoMoreLayers && isCenterTile && maxLayersU > 1u)
                {
                    const uint tileBaseIdx = currTile.y * probeGridWidth + currTile.x;
                    for (uint layer = 1u; layer < maxLayersU; ++layer)
                    {
                        const uint nbrProbeIdx = tileBaseIdx + layer * numBaseProbes;
                        uint3 nbrHdr = currHdrBuf.Load3(raw_off_clamped(currHdrOff, nbrProbeIdx * 12u));
                        float nbrDepth = asfloat(nbrHdr.y);
                        if (nbrDepth < 0.0f)
                            break;

                        const float lDepthW = saturate(mad(-4.0f * abs(nbrDepth - currDepth), invSafeCurrDepth, 1.0f));
                        if (lDepthW > 0.0f)
                        {
                            const float3 nbrN     = unpack_normal(nbrHdr.z);
                            const uint2  nbrPixel = uint2(nbrHdr.x & 8191u, (nbrHdr.x >> 13u) & 8191u);
                            const float2 nbrUV    = (float2(nbrPixel) + 0.5f) * invViewport;
                            const float2 scaledDiff = (nbrUV - currUV) * spatialScale;
                            const float  nbrSpatialDepthW = lDepthW / (dot(scaledDiff, scaledDiff) + 1.0f);

                            if (nbrProbeIdx != probeIndex)
                            {
                                float3 nbrT, nbrB;
                                build_onb(nbrN, nbrT, nbrB);
                                float3 nbrLocalDir = float3(dot(nbrT, rayDir), dot(nbrB, rayDir), dot(nbrN, rayDir));

                                if (nbrLocalDir.z > 0.0f)
                                {
                                    float2 nbrOct = local_dir_to_hemi_oct_coord(nbrLocalDir);
                                    uint2  nbrAtlasBase = uint2((nbrProbeIdx << 3u) & 2040u, (nbrProbeIdx >> 5u) & 134217720u);
                                    float2 sampleUV = (clamp(nbrOct, 0.5f, 7.5f) + float2(nbrAtlasBase)) * invAtlasSize;
                                    float3 nbrRad = currRadAtlas.SampleLevel(s0, sampleUV, 0.0f).rgb * invPreExposure;

                                    uint2  hitCoord = nbrAtlasBase + uint2(min(7.0f, nbrOct));
                                    float  nbrHitDist = currHitDistAtlas.Load(int3(hitCoord, 0)).x;

                                    float3 nbrPos = reconstruct_pos(nbrUV, nbrDepth, currViewRayX, currViewRayY, currViewRayZ);
                                    float3 parallaxVec = (nbrPos - currPos) + rayDir * min(currHitDist, nbrHitDist);
                                    float  pLenSq = dot(parallaxVec, parallaxVec);
                                    float  cosAngle = (pLenSq > 0.0f) ? (dot(parallaxVec, rayDir) * rsqrt(pLenSq)) : 0.0f;
                                    float  angleW = saturate((cosAngle + asfloat(0xbf733333u)) * asfloat(0x419ffffeu));

                                    float nbrKarisW = 1.0f / mad(dot(nbrRad, kLumW), tonemapScale, 1.0f);
                                    float wRadKaris = nbrSpatialDepthW * angleW * nbrKarisW;

                                    filteredRadWeight += wRadKaris;
                                    filteredRad = mad(nbrRad, wRadKaris, filteredRad);

                                    radMomentWeight += lDepthW;
                                    radM1 = mad(nbrRad, lDepthW, radM1);
                                    radM2 = mad(nbrRad * nbrRad, lDepthW, radM2);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    const float3 spatialRad = (filteredRadWeight > 0.0f)
        ? (filteredRad * (1.0f / filteredRadWeight))
        : filteredRad;
    const float3 spatialIrrad = (isThread0 && filteredIrradWeight > 0.0f)
        ? (filteredIrrad * (1.0f / filteredIrradWeight))
        : filteredIrrad;

    // Barrier 1: ensures g_TileRad[8][8] and g_Disocc[0..1] = 0 are visible to all 64 threads.
    GroupMemoryBarrierWithGroupSync();

    // Step 4: Angular 3x3 moment accumulation from g_TileRad LDS cache (replaces 9 texture + 9 exposure loads!).
    // Preserves exact original skip condition: (nx != 0 || ny != 0).
    [unroll]
    for (int ox = -1; ox <= 1; ++ox)
    {
        int nx = int(tidX) + ox;
        if (nx >= 0 && nx <= 7)
        {
            [unroll]
            for (int oy = -1; oy <= 1; ++oy)
            {
                int ny = int(tidY) + oy;
                if (ny >= 0 && ny <= 7 && ((nx | ny) != 0))
                {
                    float3 r = g_TileRad[ny][nx];
                    radMomentWeight += 1.0f;
                    radM1 += r;
                    radM2 = mad(r, r, radM2);
                }
            }
        }
    }

    // Step 5: Temporal variance clamping & perceptual blend (radiance).
    uint   newAge        = 1u;
    float  temporalBlend = 0.0f;
    float  disoccFlag    = 0.0f;
    float3 finalRad      = spatialRad;

    if (enableTemporal != 0u)
    {
        const uint  maxHistoryFrames = filterCBV.Load(filterOff + 456u);
        const float maxTemporalBlend = asfloat(filterCBV.Load(filterOff + 56u));
        newAge = min(maxHistoryFrames, avgPrevAge + 1u);
        temporalBlend = min(maxTemporalBlend, 1.0f - (1.0f / float(int(newAge))));

        if (histRadWeight > 0.0f && all(isfinite(histRadiance)))
        {
            float  invW   = 1.0f / radMomentWeight;
            float3 mean   = radM1 * invW;
            float3 m2     = radM2 * invW;
            float3 stdDev = sqrt(abs(mad(-mean, mean, m2)));

            float3 clampedHist = clamp(histRadiance, mean - stdDev, mean + stdDev);

            float3 clampParams = asfloat(filterCBV.Load3(filterOff + 528u)); // slope, bias, sigmaMult
            float  lumScale    = mad(clampParams.x, exposure0, clampParams.y);

            float histLumC   = compress_perceptual(dot(histRadiance * lumScale, kLumW));
            float meanLumC   = compress_perceptual(dot(mean * lumScale, kLumW));
            float stdDevLumC = compress_perceptual(max(asfloat(0x3c23d70au), dot(stdDev * lumScale, kLumW)));

            float excess = abs(histLumC - meanLumC) - clampParams.z * stdDevLumC;
            disoccFlag = (excess > 0.0f) ? 1.0f : 0.0f;

            float3 effectiveHist = (disoccFlag > 0.0f) ? clampedHist : histRadiance;
            float3 currC         = compress_perceptual3(spatialRad);
            float3 histC         = compress_perceptual3(effectiveHist);
            float3 blendedC      = mad(histC - currC, temporalBlend, currC);
            finalRad             = expand_perceptual3(blendedC);
        }
        else if (histRadWeight > 0.0f)
        {
            disoccFlag = 1.0f;
        }
    }

    // Step 6: Wave32 disocclusion reduction (2-4 atomics total vs 128 in original) + Barrier 2.
    uint waveDisocc = WaveActiveCountBits(disoccFlag > 0.0f) * 2047u;
    uint waveTotal  = WaveActiveCountBits(true) * 2047u;
    if (WaveIsFirstLane())
    {
        InterlockedAdd(g_Disocc[0], waveTotal);
        if (waveDisocc != 0u)
            InterlockedAdd(g_Disocc[1], waveDisocc);
    }
    GroupMemoryBarrierWithGroupSync();

    // Store filtered radiance to atlas UAV.
    float3 outRad = finalRad * preExposure;
    if (useRGB9E5Output != 0u)
    {
        RWTexture2D<float4> outRadUav = open_tex_uav(t1_48_60.z);
        float packedF = asfloat(pack_rgb9e5(outRad));
        outRadUav[currAtlasCoord] = packedF.xxxx;
    }
    else
    {
        RWTexture2D<float4> outRadUav = open_tex_uav(t1_48_60.y);
        outRadUav[currAtlasCoord] = float4(outRad, 0.0f);
    }

    // Step 7: Thread (0,0) only — disocclusion metrics, irradiance temporal blend, and 3 UAV buffer stores.
    if (!isThread0)
        return;

    float temporalDisocc = 0.0f;
    uint  disoccNum      = g_Disocc[1];
    uint  disoccDen      = g_Disocc[0];
    if (disoccNum != 0u && disoccDen != 0u)
    {
        float disoccCountScale = asfloat(filterCBV.Load(filterOff + 468u));
        float numF  = float(disoccNum) * asfloat(0x3a001002u); // * (1/2047)
        float denF  = float(disoccDen) * asfloat(0x3a001002u); // * (1/2047)
        float ratio = numF / denF;
        float s0_v  = saturate(ratio * disoccCountScale);
        float s1_v  = saturate((s0_v + asfloat(0xbdcccccdu)) * asfloat(0x3f8e38e4u));
        temporalDisocc = (s1_v > 0.0f) ? exp2(log2(s1_v) * asfloat(0x3e19999au)) : 0.0f;
    }

    const uint clampedProbeIdx = min(probeIndex, TYPED_MAX_IDX);
    RWBuffer<float4> probeMetaUAV = open_typed_uav(t1_32_44.z);
    float4 meta = probeMetaUAV[clampedProbeIdx];

    float metricDisocc = 0.0f;
    uint  flag2 = (currHdr.z >> 24u) & 3u;
    uint  flag3 = (currHdr.z >> 24u) & 7u;
    if (flag2 != 1u && flag3 != 2u && histMetricWeight > 0.0f)
    {
        float metricDiffScale = asfloat(filterCBV.Load(filterOff + 484u));
        float currMetricF = float(asuint(meta.x));
        metricDisocc = saturate(abs(currMetricF - avgPrevMetric) * asfloat(0x3b808081u) * metricDiffScale);
    }

    const float maxDisocc = max(temporalDisocc, metricDisocc);

    float3 finalIrrad = spatialIrrad;
    if (histIrradWeight > 0.0f && all(isfinite(histIrradiance)))
    {
        precise float  tmHistDen = mad(dot(histIrradiance, kLumW), tonemapScale, 1.0f);
        precise float3 tmHistIrr = (tmHistDen > 0.0f) ? (histIrradiance / tmHistDen) : 0.0f;

        // Exact original quirk: irradMean divides by radMomentWeight, irradM2Norm divides by filteredIrradWeight.
        // Pre-operation guards prevent 0 * +INF = NaN when filteredIrradWeight == 0 (multi-layer foliage probes).
        float3 irradMean     = (radMomentWeight > 0.0f) ? (filteredIrrad / radMomentWeight) : 0.0f;
        float3 irradM2N      = (filteredIrradWeight > 0.0f) ? (irradM2 / filteredIrradWeight) : 0.0f;
        float3 irradStd      = sqrt(abs(mad(-irradMean, irradMean, irradM2N)));
        float3 clampedTMHist = clamp(tmHistIrr, irradMean - irradStd, irradMean + irradStd);

        float irradDisoccPower = asfloat(filterCBV.Load(filterOff + 128u));
        float disoccFactor     = (irradDisoccPower == 0.0f)
            ? 1.0f
            : ((temporalDisocc < 1.0f) ? exp2(irradDisoccPower * log2(1.0f - temporalDisocc)) : 0.0f);
        float irradBlend       = disoccFactor * temporalBlend;

        precise float3 blendedTM = mad(clampedTMHist - spatialIrrad, irradBlend, spatialIrrad);
        precise float  invDenBase = mad(-dot(blendedTM, kLumW), tonemapScale, 1.0f);
        finalIrrad = (invDenBase > 0.0f) ? (blendedTM / invDenBase) : 0.0f;
    }

    uint packedDisocc = (uint(15.0f * metricDisocc) << 4u) | uint(15.0f * temporalDisocc);
    probeMetaUAV[clampedProbeIdx] = float4(meta.x, asfloat(packedDisocc), meta.z, meta.w);

    RWBuffer<float4> outIrradUAV = open_typed_uav(t1_32_44.w);
    outIrradUAV[clampedProbeIdx] = float4(asfloat(pack_rgb9e5(finalIrrad * preExposure)), 0.0f, 0.0f, 0.0f);

    RWBuffer<float4> outAgeUAV = open_typed_uav(t1_48_60.x);
    int newAgeOut = max(1, int((1.0f - maxDisocc) * float(int(newAge))));
    outAgeUAV[clampedProbeIdx] = asfloat(uint(newAgeOut)).xxxx;
}
