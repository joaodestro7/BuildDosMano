# Disabled replacements

The hand-written mesh shaders below were retired in v0.4.9 pending audit.

- `b7a81f5b96f4ca93` PBR meshlet shader (removed with the foliage shaders in v0.4.9; not yet audited)

Restored to `../replace/` in `v1.6.3-dev`:
- `a6a6702e5c2a8ba9` ground cover, `adc5c689b0552cc2` rigid prop foliage, `89a622617919c92a` skinned prop foliage (and shared `foliage_mesh_common.hlsli`), plus their paired pixel shaders `43fc2af1f70920f1`, `64ea0f3428db6a24`, and `6539386abadf88c7`.
- Auditing against the translated DXIL confirmed the packed meshlet math (`subV`/`subP`/`mDesc`/`localV`/`localP`/`primVertBase`) already matched the console shaders 1:1. All 6 shaders were fixed with NVIDIA #2811 `USER_ZERO` dynamic row indexing (and `TITLE_VIEW_LIMIT` clamp on `typedSlot` in `foliage_mesh_common.hlsli`).
