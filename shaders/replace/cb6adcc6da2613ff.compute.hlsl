// cb6adcc6da2613ff, compute: indirect_diffuse_lighting:CS_ScreenProbes_EvaluateRayRequests_RayBinning_19e9e6fd_Wrapped
// #2 heaviest unreplaced compute shader (0.647 ms avg across 24/24 windows).
//
// Interface (matches translation 1:1):
// - b0, space0: UserData (8 dwords): ud[1].x = tab0, ud[1].y = tab1, ud[1].z = group_x_base (Other(260))
// - t252, space1: descriptor table slot lists (SLOT_TABLES)
// - t253, space1: per-slot raw buffer view byte shifts (SLOT_SHIFTS)
// - s0, space0: SamplerState (POINT, CLAMP)
// - s1, space0: SamplerState (MIN_MAG_MIP_LINEAR, CLAMP)
// - ResourceDescriptorHeap: CBVs, raw SRVs, RWByteAddressBuffer UAVs, Buffer<float4>, RWBuffer<float4>, Texture2D<float4>
//
// Strictly lossless optimizations vs translated DXIL (1,498 IR lines, 72 raw loads, 29 createHandle, 14 fdiv, 69 select):
// 1. Wave-uniform probeIdx = groupX >> 2 promotion: moves probe header, probePos, startClip/Ndc/UV, maxRayDist,
//    adaptive budget, RNG seed, and tileFlatIdx onto Ada's scalar uniform datapath (UR), cutting VGPR pressure.
// 2. Gates 3 full-res texture fetches (table1+36 GatherRed, table0+260 motion SampleLevel, table1+20 prevDepth GatherRed)
//    + ~60 VALU on hitFound / (validHit && enableScreenSpaceHits != 0): eliminates all 3 texture ops on every SSR miss.
// 3. Wave32 atomic coalescing on BOTH InterlockedAdd UAVs:
//    - table1+56 (wave-uniform probeIdx): WaveActiveSum(motionScore) + single WaveIsFirstLane() atomic (up to 32x fewer atomics).
//    - table1+40 (wave-uniform tileFlatIdx, 3-bit rayDirBin): WaveMatch(rayDirBin) + countbits (4x-32x fewer L2 atomics).
// 4. Deletes 100% dead table0+280 texture load, prunes 3-deep dependent surface-class chain (table0+380->196->32) when
//    baseClass != probeClass && probeClass != 2, and sinks full-res depth load inside if (classMismatch).
// 5. Skips adaptive-culling buffer loads (table1+0, table1+8) for groupQuad == 0 (25% of all dispatches).
// 6. Coalesces t252 and CBV/camera loads, uses direct sincos and native integer division, and packs newRayReq directly.

cbuffer UserData : register(b0, space0)
{
    uint4 ud[2];
};

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

SamplerState s0 : register(s0, space0);
SamplerState s1 : register(s1, space0);

static const uint HEAP_VIEW_SLOT = 606783u;
static const uint NULL_VIEW_SLOT = 999999u;
static const uint SHIFT_MAX_SLOT = 2097151u;
static const uint RAW_MAX_OFFSET = 2147483584u;
static const uint TYPED_MAX_IDX  = 134217727u;

static const float INV_8191   = asfloat(0x39000400u);
static const float PI_OVER_4  = asfloat(0x3f490fdbu);
static const float INV_2_24   = asfloat(0x33800000u);
static const float EPS_1E4    = asfloat(0x38d1b717u);
static const float EPS_1E5    = asfloat(0x3727c5acu);
static const float INV_4095   = asfloat(0x39800801u);
static const float RGB9E5_MAX = 65408.0f;
static const float RGB9E5_MIN = asfloat(0x37800000u);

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

RWByteAddressBuffer open_rwbab_word(uint w, out uint base_off)
{
    base_off = t_shifts.Load(min(w, SHIFT_MAX_SLOT) << 2u);
    RWByteAddressBuffer buf = ResourceDescriptorHeap[min(w, NULL_VIEW_SLOT)];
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

float3 frustum_dir(float ndcX, float ndcY, float3 fx, float3 fy, float3 fz)
{
    return float3(
        mad(fx.x, ndcX, fx.y * ndcY) + fx.z,
        mad(fy.x, ndcX, fy.y * ndcY) + fy.z,
        mad(fz.x, ndcX, fz.y * ndcY) + fz.z
    );
}

uint pack_rgb9e5(float3 rgb)
{
    float3 c = clamp(rgb, 0.0f, RGB9E5_MAX);
    float maxC = max(RGB9E5_MIN, max(c.x, max(c.y, c.z)));
    uint expBits = (asuint(maxC) + 125845504u) & 2139095040u;
    float biasF = asfloat(expBits);
    return ((expBits << 4u) + 268435456u)
         | (asuint(biasF + c.z) << 18u)
         | (asuint(biasF + c.y) << 9u)
         | (asuint(biasF + c.x) & 511u);
}

[WaveSize(32)]
[numthreads(32, 1, 1)]
void main(uint3 groupId : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const uint tab0        = (ud[1].x >> 5u) << 2u;
    const uint tab1        = (ud[1].y >> 5u) << 2u;
    const uint groupX      = groupId.x + ud[1].z;
    const uint probeIdx    = groupX >> 2u; // 100% wave-uniform!
    const uint groupQuad   = groupX & 3u;  // 100% wave-uniform!
    const uint rayIdx      = (groupX << 5u) + gtid.x;
    const uint rayLocalIdx = (groupQuad << 5u) + gtid.x;

    // Step 0: Early-out #1 (wave-uniform probe bounds check).
    uint gridOff, cb1Off;
    ByteAddressBuffer gridBuf = open_raw_word(t_tables.Load(tab0 + 112u), gridOff);
    ByteAddressBuffer cb1     = open_cbv_word(t_tables.Load(tab1 + 64u), cb1Off);

    uint2 gridDims    = gridBuf.Load2(gridOff + 1796u);
    uint  layerCount  = cb1.Load(cb1Off + 500u);
    uint  totalProbes = gridDims.x * gridDims.y * layerCount;
    if (probeIdx >= totalProbes)
        return;

    // Step 1: Probe header & Early-out #2 (wave-uniform).
    uint hdrOff;
    ByteAddressBuffer hdrBuf = open_raw_word(t_tables.Load(tab1 + 16u), hdrOff);
    uint3 probeHdr = hdrBuf.Load3(min(probeIdx * 12u + hdrOff, RAW_MAX_OFFSET));
    const float probeDepth = asfloat(probeHdr.y);
    if (!isfinite(probeDepth) || probeDepth < 0.0f)
        return;

    // Step 2: Load ray request & Early-out #3.
    uint4 t1_40_52 = t_tables.Load4(tab1 + 40u); // binHistUAV, hitDistUAV, radOutUAV, rayReqUAV
    const uint rayIdxClamped = min(rayIdx, TYPED_MAX_IDX);
    RWBuffer<float4> rayReqUAV = open_typed_uav(t1_40_52.w);
    const uint rayReq = asuint(rayReqUAV[rayIdxClamped].x);
    if (asint(rayReq) < 0)
        return;

    // Step 3: Unpack probe (wave-uniform) & ray fields, reconstruct probePos, adaptive culling.
    const uint probeWord0 = probeHdr.x;
    const uint probePxX   = probeWord0 & 8191u;
    const uint probePxY   = (probeWord0 >> 13u) & 8191u;
    const bool isFlagged  = ((probeWord0 >> 26u) & 1u) == 1u;
    const uint probeClass = probeHdr.z >> 24u;

    const float rayOctU   = float(rayReq & 8191u) * INV_8191;
    const float rayOctV   = float((rayReq >> 13u) & 8191u) * INV_8191;
    const uint  rayDirBin = (rayReq >> 26u) & 7u;

    // Camera view buffer (table1 + 12): contiguous bytes 8..51 + 68..83.
    uint camOff;
    ByteAddressBuffer camBuf = open_raw_word(t_tables.Load(tab1 + 12u), camOff);
    float2 linZParams   = asfloat(camBuf.Load2(camOff + 8u));
    float3 camFrustX    = asfloat(camBuf.Load3(camOff + 16u));
    float3 camFrustY    = asfloat(camBuf.Load3(camOff + 28u));
    float3 camFrustZ    = asfloat(camBuf.Load3(camOff + 40u));
    float4 screenParams = asfloat(camBuf.Load4(camOff + 68u)); // resX, resY, invResX, invResY
    const float2 resXY    = screenParams.xy;
    const float2 invResXY = screenParams.zw;

    const float probeNdcX = mad((float(probePxX) + 0.5f) * invResXY.x, 2.0f, -1.0f);
    const float probeNdcY = mad((float(probePxY) + 0.5f) * invResXY.y, -2.0f, 1.0f);
    const float3 probePos = frustum_dir(probeNdcX, probeNdcY, camFrustX, camFrustY, camFrustZ) * probeDepth;

    const bool isTailRay = isFlagged && (rayLocalIdx >= 120u);
    bool culled = false;

    // Adaptive culling only applies when groupQuad != 0 (rayLocalIdx >= 32) and !isTailRay.
    if (groupQuad != 0u && !isTailRay)
    {
        uint3 t1_0_8 = t_tables.Load3(tab1 + 0u); // probeMeta, unused, tileTotal
        Buffer<float4> probeMetaBuf = open_typed_srv(t1_0_8.x);
        Buffer<float4> tileTotalBuf = open_typed_srv(t1_0_8.z);
        uint probeMeta   = asuint(probeMetaBuf.Load(int(min(probeIdx, TYPED_MAX_IDX))).x);
        uint tileTotal   = asuint(tileTotalBuf.Load(int(min(probeMeta >> 8u, TYPED_MAX_IDX))).x);
        float ratio      = (tileTotal != 0u) ? (float(probeMeta & 255u) * rcp(float(tileTotal))) : 1.0f;
        uint maxAdaptive = cb1.Load(cb1Off + 448u);
        uint budget      = uint(ratio * float(min(maxAdaptive, tileTotal)));
        culled = ((rayLocalIdx - 32u) > budget);
    }

    bool   ssrHit      = false;
    bool   zeroDist    = culled || isTailRay;
    float3 endPos      = probePos;
    uint   motionScore = 0u;

    if (!zeroDist)
    {
        // Step 4: Octahedral equal-area ray direction & screen-space ray setup.
        float u  = mad(rayOctU, 2.0f, -1.0f);
        float v  = mad(rayOctV, 2.0f, -1.0f);
        float au = abs(u);
        float av = abs(v);
        float d  = 1.0f - (au + av);
        float r  = 1.0f - abs(d);
        float phi = (r != 0.0f) ? (PI_OVER_4 * mad(av - au, rcp(r), 1.0f)) : 0.0f;
        float r2 = -r * r;
        float sinTheta = r * sqrt(2.0f + r2);
        float absZ = abs(1.0f + r2);
        float dirZ = (d < 0.0f) ? -absZ : absZ;
        float sinPhi, cosPhi;
        sincos(phi, sinPhi, cosPhi);
        float dirX = sinTheta * ((u < 0.0f) ? -abs(cosPhi) : abs(cosPhi));
        float dirY = sinTheta * ((v < 0.0f) ? -abs(sinPhi) : abs(sinPhi));
        const float3 rayDir = float3(dirX, dirY, dirZ);

        // Wave-uniform CBV0 & SSR march constants.
        uint cb0Off;
        ByteAddressBuffer cb0 = open_cbv_word(t_tables.Load(tab1 + 60u), cb0Off);
        float  camDistScaleDenom = asfloat(cb0.Load(cb0Off + 84u));
        float4 c2c0 = asfloat(cb0.Load4(cb0Off + 352u));
        float4 c2c1 = asfloat(cb0.Load4(cb0Off + 368u));
        float4 c2c2 = asfloat(cb0.Load4(cb0Off + 384u));
        float4 c2c3 = asfloat(cb0.Load4(cb0Off + 400u));

        float2 ssrDistBounds     = asfloat(cb1.Load2(cb1Off + 168u)); // baseMaxDist, clampMaxDist
        uint2  ssrThickSteps     = cb1.Load2(cb1Off + 312u);          // thicknessFactor (f32), numSteps (i32)
        float  ssrThicknessFactor = asfloat(ssrThickSteps.x);
        int    ssrNumSteps        = asint(ssrThickSteps.y);
        float  ssrDistDepthScale  = asfloat(cb1.Load(cb1Off + 480u));

        float distScale  = max(1.0f, mul_legacy(ssrDistDepthScale * probeDepth, rcp(camDistScaleDenom)));
        float maxRayDist = min(min(probeDepth, ssrDistBounds.x * distScale), ssrDistBounds.y);

        // Wave-uniform startClip / startNdc / startUV.
        float4 startClip = probePos.x * c2c0 + probePos.y * c2c1 + probePos.z * c2c2 + c2c3;
        float3 startNdc  = startClip.xyz * rcp(startClip.w);
        float2 startUV   = float2(mad(startNdc.x, 0.5f, 0.5f), mad(startNdc.y, -0.5f, 0.5f));

        float3 rayEndPos = mad(rayDir, maxRayDist, probePos);
        float4 endClip   = rayEndPos.x * c2c0 + rayEndPos.y * c2c1 + rayEndPos.z * c2c2 + c2c3;
        float3 deltaNdc  = mad(endClip.xyz, rcp(endClip.w), -startNdc);

        float maxDeltaXY = max(abs(deltaNdc.x), abs(deltaNdc.y));
        float domStart   = (maxDeltaXY == abs(deltaNdc.x)) ? startNdc.x : startNdc.y;
        float clipT      = min(1.0f, mul_legacy(1.0f - abs(domStart), rcp(maxDeltaXY)));
        float rayDeltaZ  = deltaNdc.z * clipT;
        float2 rayDeltaUV = float2(0.5f * (deltaNdc.x * clipT), -0.5f * (deltaNdc.y * clipT));

        const float invSteps       = rcp(float(ssrNumSteps));
        const float depthThreshold = invSteps * (ssrThicknessFactor * abs(rayDeltaZ));

        // Coalesce Table 1 texture descriptors (offsets 20, 24, 28, 32, 36).
        uint4 t1_20_32 = t_tables.Load4(tab1 + 20u); // prevDepth, normal, marchDepth, prevColor
        uint  t1_36    = t_tables.Load(tab1 + 36u);  // fullResDepth

        // Step 5: Screen-space ray marching (if ssrNumSteps > 1).
        float hitT         = 1.0f;
        float firstBehindT = 0.0f;
        bool  hitFound     = false;

        if (ssrNumSteps > 1)
        {
            Texture2D<float4> marchDepthTex = open_tex_srv(t1_20_32.z);

            uint frameSeed = cb1.Load(cb1Off + 40u);
            uint b   = (frameSeed & 0xFFFFFFu) * 12616645u + 1013904223u;
            uint b24 = b & 0xFFFFFFu;
            uint a   = rayLocalIdx * 12616645u + 1013904223u;
            uint c   = b24 * 3110692u + a;
            uint c24 = c & 0xFFFFFFu;
            uint dv  = c24 * 3110692u + b;
            uint d24 = dv & 0xFFFFFFu;
            uint e   = c24 * d24 + 1026520868u;
            dv ^= (dv >> 12u);
            e  ^= (e >> 12u);
            c  ^= (c >> 12u);
            uint h = ((dv & 0xFFFFFFu) * (e & 0xFFFFFFu) + c) & 0xFFFFFFu;
            float t = mad(float(h) * INV_2_24, invSteps, invSteps);

            // Step 0:
            float sceneZ = marchDepthTex.SampleLevel(s0, mad(rayDeltaUV, t, startUV), 0.0f).x;
            float dz     = mad(rayDeltaZ, t, startNdc.z) - sceneZ;
            firstBehindT = (dz < 0.0f) ? t : 0.0f;

            if (abs(dz + depthThreshold) < depthThreshold)
            {
                float fr = saturate(mul_legacy(-dz, rcp(max(EPS_1E4, -dz))));
                hitT     = mad(fr, -invSteps, t);
                hitFound = true;
            }
            else
            {
                float prevDz = dz;
                int limit = ssrNumSteps - 1;
                [loop]
                for (int step = 1; step < limit; ++step)
                {
                    t += invSteps;
                    sceneZ = marchDepthTex.SampleLevel(s0, mad(rayDeltaUV, t, startUV), 0.0f).x;
                    dz     = mad(rayDeltaZ, t, startNdc.z) - sceneZ;
                    if (firstBehindT == 0.0f && dz < 0.0f)
                        firstBehindT = t;
                    if (abs(dz + depthThreshold) < depthThreshold)
                    {
                        float fr = saturate(mul_legacy(-dz, rcp(max(EPS_1E4, prevDz - dz))));
                        hitT     = mad(fr, -invSteps, t);
                        hitFound = true;
                        break;
                    }
                    prevDz = dz;
                }
            }
        }

        // Step 6: Hit verification (ONLY fetch full-res depth GatherRed if hitFound!).
        float  clampedT = saturate(hitT);
        float2 hitUV    = mad(rayDeltaUV, clampedT, startUV);
        float  hitRayZ  = mad(rayDeltaZ, clampedT, startNdc.z);

        bool  validHit   = false;
        float minGatherZ = 0.0f;
        if (hitFound)
        {
            Texture2D<float4> fullDepthTex = open_tex_srv(t1_36);
            float4 g = fullDepthTex.GatherRed(s0, hitUV);
            minGatherZ = min(min(g.x, g.y), min(g.z, g.w));
            validHit   = (abs(minGatherZ - hitRayZ) < depthThreshold);
        }

        float2 finalUV;
        float  finalZ;
        if (validHit)
        {
            finalZ  = minGatherZ;
            finalUV = hitUV;
        }
        else if (firstBehindT > 0.0f)
        {
            float safeT = max(0.0f, mad(-2.0f, invSteps, firstBehindT));
            finalZ  = mad(rayDeltaZ, safeT, startNdc.z);
            finalUV = mad(rayDeltaUV, safeT, startUV);
        }
        else
        {
            finalZ  = hitRayZ;
            finalUV = hitUV;
        }

        const float linZDenomBase = linZParams.y + 1.0f;
        const float finalLinDepth = mul_legacy(linZParams.x, rcp(linZDenomBase - finalZ));

        if (!validHit)
        {
            // SSR miss: reconstruct march-end position and skip Steps 7-9 completely!
            float endNdcX = mad(finalUV.x, 2.0f, -1.0f);
            float endNdcY = mad(finalUV.y, -2.0f, 1.0f);
            endPos = frustum_dir(endNdcX, endNdcY, camFrustX, camFrustY, camFrustZ) * finalLinDepth;
        }
        else
        {
            // validHit == true -> hitDist is 0.0f whether accepted or rejected in Steps 7-8.
            zeroDist = true;

            uint enableScreenSpaceHits = cb1.Load(cb1Off + 32u);
            if (enableScreenSpaceHits != 0u)
            {
                // Step 7: Temporal reprojection & disocclusion test.
                Texture2D<float4> mvTex = open_tex_srv(t_tables.Load(tab0 + 260u));
                float2 mv     = mvTex.SampleLevel(s0, finalUV, 0.0f).xy;
                float2 mvUV   = mv * invResXY;
                float2 prevUV = finalUV + mvUV;

                if (all(isfinite(prevUV)) && all(prevUV >= 0.0f) && all(prevUV <= 1.0f))
                {
                    Texture2D<float4> prevDepthTex = open_tex_srv(t1_20_32.x);
                    float4 pg = prevDepthTex.GatherRed(s0, prevUV);
                    float  prevLinDepth = max(max(abs(pg.x), abs(pg.y)), max(abs(pg.z), abs(pg.w)));

                    float3 prevFrustX = asfloat(cb1.Load3(cb1Off + 336u));
                    float3 prevFrustY = asfloat(cb1.Load3(cb1Off + 352u));
                    float3 prevFrustZ = asfloat(cb1.Load3(cb1Off + 368u));
                    float3 camDelta   = asfloat(cb1.Load3(cb1Off + 384u));

                    float  prevNdcX   = mad(prevUV.x, 2.0f, -1.0f);
                    float  prevNdcY   = mad(prevUV.y, -2.0f, 1.0f);
                    float3 prevRayDir = frustum_dir(prevNdcX, prevNdcY, prevFrustX, prevFrustY, prevFrustZ);
                    float3 delta      = camDelta + (probePos - prevLinDepth * prevRayDir);
                    float  relDepthErr = abs(prevLinDepth - finalLinDepth) * rcp(max(EPS_1E5, prevLinDepth));

                    if (min(saturate(length(delta)), saturate(8.0f * relDepthErr)) < 0.5f)
                    {
                        // Step 8: GBuffer normal backface check.
                        int2 hitPx = int2(int(resXY.x * finalUV.x), int(resXY.y * finalUV.y));
                        Texture2D<float4> normalTex = open_tex_srv(t1_20_32.y);
                        float3 nRgb = normalTex.Load(int3(hitPx, 0)).xyz;
                        uint packed = uint(255.0f * nRgb.x)
                                    | (uint(255.0f * nRgb.y) << 8u)
                                    | (uint(255.0f * nRgb.z) << 16u);
                        float ox = mad(float(packed & 4095u) * INV_4095, 2.0f, -1.0f);
                        float oy = mad(float((packed >> 12u) & 4095u) * INV_4095, 2.0f, -1.0f);
                        float oz = 1.0f - abs(ox) - abs(oy);
                        float ot = saturate(-oz);
                        float nx = ox + ((ox >= 0.0f) ? -ot : ot);
                        float ny = oy + ((oy >= 0.0f) ? -ot : ot);
                        float3 hitN = float3(nx, ny, oz) * rsqrt(nx * nx + ny * ny + oz * oz);

                        if (dot(hitN, rayDir) <= 0.0f)
                        {
                            // Step 9: Accepted SSR hit!
                            // 9a: Surface-class mismatch check (dead table0+280 eliminated, 3-deep chain pruned).
                            Texture2D<float4> gbufTex = open_tex_srv(t_tables.Load(tab0 + 232u));
                            uint gbufWord  = asuint(gbufTex.Load(int3(hitPx, 0)).y);
                            uint baseClass = gbufWord & 7u;

                            bool classMismatch;
                            if (baseClass == 2u)
                            {
                                classMismatch = (probeClass != 2u);
                            }
                            else if (probeClass != 2u && baseClass != probeClass)
                            {
                                classMismatch = true;
                            }
                            else
                            {
                                bool overrideTo2 = false;
                                uint gfOff;
                                ByteAddressBuffer gfBuf = open_raw_word(t_tables.Load(tab0 + 124u), gfOff);
                                uint globalFlags = gfBuf.Load(gfOff + 1804u);
                                if ((globalFlags & 0x200000u) != 0u && (baseClass == 0u || (gbufWord & 3u) == 1u))
                                {
                                    Texture2D<float4> visTex = open_tex_srv(t_tables.Load(tab0 + 380u));
                                    float2 zw = visTex.Load(int3(hitPx, 0)).zw;
                                    uint instIdx = uint(255.0f * zw.x) | (uint(255.0f * zw.y) << 8u);

                                    uint instOff, matOff;
                                    ByteAddressBuffer instBuf = open_raw_word(t_tables.Load(tab0 + 196u), instOff);
                                    ByteAddressBuffer matBuf  = open_raw_word(t_tables.Load(tab0 + 32u), matOff);
                                    uint matIdx  = instBuf.Load(raw_off_clamped(instOff, instIdx * 48u + 12u)) >> 16u;
                                    uint matByte = matBuf.Load(min((matIdx << 5u) + 24u + matOff, RAW_MAX_OFFSET)) & 255u;
                                    overrideTo2  = (matByte != 0u);
                                }
                                uint hitClass = overrideTo2 ? 2u : baseClass;
                                classMismatch = (hitClass != probeClass);
                            }

                            // 9b: Temporal motion discrepancy score (sunk depth load inside if (classMismatch)!).
                            if (classMismatch)
                            {
                                uint depthFlags = cb1.Load(cb1Off + 324u);
                                float rawDepth;
                                if ((depthFlags & 1u) != 0u)
                                {
                                    Texture2D<float4> dTex = open_tex_srv(t_tables.Load(tab0 + 376u));
                                    rawDepth = asfloat(asuint(dTex.Load(int3(hitPx, 0)).x) & 0x7FFFFFFFu);
                                }
                                else
                                {
                                    Texture2D<float4> dTex = open_tex_srv(t_tables.Load(tab0 + 344u));
                                    rawDepth = dTex.Load(int3(hitPx, 0)).x;
                                }

                                float  hitPixNdcX    = mad(2.0f * invResXY.x, float(uint(hitPx.x)) + 0.5f, -1.0f);
                                float  hitPixNdcY    = mad(-2.0f * invResXY.y, float(uint(hitPx.y)) + 0.5f, 1.0f);
                                float3 hitPixDir     = frustum_dir(hitPixNdcX, hitPixNdcY, camFrustX, camFrustY, camFrustZ);
                                float  hitPixLinDepth = mul_legacy(linZParams.x, rcp(linZDenomBase - rawDepth));
                                float3 hitPixPos     = hitPixDir * hitPixLinDepth;

                                float4 p2c0 = asfloat(cb0.Load4(cb0Off + 416u));
                                float4 p2c1 = asfloat(cb0.Load4(cb0Off + 432u));
                                float4 p2c2 = asfloat(cb0.Load4(cb0Off + 448u));
                                float4 p2c3 = asfloat(cb0.Load4(cb0Off + 464u));
                                float4 prevClip = hitPixPos.x * p2c0 + hitPixPos.y * p2c1 + hitPixPos.z * p2c2 + p2c3;
                                float  invPrevW = rcp(prevClip.w);
                                float2 prevReprojNdc = float2(
                                    mul_legacy(prevClip.x, invPrevW),
                                    mul_legacy(prevClip.y, invPrevW)
                                );
                                float2 motionDiff = float2(
                                    mad(-0.5f, prevReprojNdc.x, finalUV.x - 0.5f) + mvUV.x,
                                    mad(0.5f, prevReprojNdc.y, finalUV.y - 0.5f) + mvUV.y
                                );
                                motionScore = uint(255.0f * saturate(16.0f * length(motionDiff)));
                            }

                            // 9c: Sample previous lit color, scale exposure, pack RGB9E5 & store.
                            Texture2D<float4> prevColorTex = open_tex_srv(t1_20_32.w);
                            float3 prevColor = prevColorTex.SampleLevel(s1, prevUV, 0.0f).xyz;

                            uint prevExpOff, currExpOff;
                            ByteAddressBuffer prevExpBuf = open_raw_word(t_tables.Load(tab0 + 152u), prevExpOff);
                            ByteAddressBuffer currExpBuf = open_raw_word(t_tables.Load(tab0 + 92u), currExpOff);
                            float prevExp = asfloat(prevExpBuf.Load(prevExpOff));
                            float currExp = asfloat(currExpBuf.Load(currExpOff + 4u));

                            precise float3 prevScaled = prevColor * prevExp;
                            precise float3 currScaled = prevScaled * currExp;
                            uint packedRGB9E5 = pack_rgb9e5(currScaled);
                            RWBuffer<float4> radOutUAV = open_typed_uav(t1_40_52.z);
                            radOutUAV[rayIdxClamped] = float4(asfloat(packedRGB9E5), 0.0f, 0.0f, 0.0f);
                            ssrHit = true;
                        }
                    }
                }
            }
        }
    }

    // Wave32 coalesced motion discrepancy atomic (probeIdx is wave-uniform -> up to 32x fewer L2 atomics!).
    uint waveMotion = WaveActiveSum(motionScore);
    if (waveMotion != 0u && WaveIsFirstLane())
    {
        uint motionOff;
        RWByteAddressBuffer motionUAV = open_rwbab_word(t_tables.Load(tab1 + 56u), motionOff);
        uint dummy;
        motionUAV.InterlockedAdd((probeIdx << 2u) + motionOff, waveMotion, dummy);
    }

    // Step 10: Store hit/march distance & updated ray request.
    float hitDist = zeroDist ? 0.0f : length(endPos - probePos);
    uint newRayReq = (rayReq & 0x1FFFFFFFu)
                   | (ssrHit ? 0x40000000u : 0u)
                   | (culled ? 0x80000000u : 0u);

    RWBuffer<float4> hitDistUAV = open_typed_uav(t1_40_52.y);
    hitDistUAV[rayIdxClamped] = hitDist.xxxx;
    rayReqUAV[rayIdxClamped]  = asfloat(newRayReq).xxxx;

    if (ssrHit || culled)
        return;

    // Ray binning: tileFlatIdx is wave-uniform, rayDirBin is 3-bit -> WaveMatch coalesces atomics 4x-32x!
    uint probeSpacing = cb1.Load(cb1Off + 72u);
    uint numBinTilesX = cb1.Load(cb1Off + 144u);
    uint tileX        = (probePxX / probeSpacing) >> 4u;
    uint tileY        = (probePxY / probeSpacing) >> 4u;
    uint tileFlatIdx  = tileY * numBinTilesX + tileX;

    uint4 m = WaveMatch(rayDirBin);
    uint firstLane = firstbitlow(m.x);
    if (WaveGetLaneIndex() == firstLane)
    {
        uint count = countbits(m.x);
        uint histOff;
        RWByteAddressBuffer histUAV = open_rwbab_word(t1_40_52.x, histOff);
        uint relOff = ((tileFlatIdx << 3u) | rayDirBin) << 2u;
        uint dummy;
        histUAV.InterlockedAdd(raw_off_clamped(histOff, relOff), count, dummy);
    }
}
