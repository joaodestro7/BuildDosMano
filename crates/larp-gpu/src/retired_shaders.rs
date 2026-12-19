/// Replacements that shipped broken and are no longer shipped. A launcher
/// update only adds and overwrites files, so their `.dxil` can still be in
/// an installed folder; skipping them by name keeps the translation in use.
/// Take a name out of this list when a fixed replacement comes back.
const RETIRED: &[&str] = &[
    // Issue #16: PBR meshlet replacement removed in v0.4.9 pending audit.
    "b7a81f5b96f4ca93.mesh",
    // Issue #109 / #123 / #31 / #63 / #80: hand-written graphics-stage replacements whose
    // constant-row user-data cbuffer reads bypass the #2811 NVIDIA USER_ZERO fix (black objects,
    // red foliage flicker, and tree model swapping on NVIDIA).
    "43e24028d4a1faef.pixel",
    "2d0cace65bc05bb2.pixel",
    "f841ad74ec6e7367.mesh",
    "5bd95fdec765c0d6.mesh",
    // #663, #675: the 0.6.0 local light march leaves bright blocks in nightclub fog.
    "6697dff15287e544.compute",
];
