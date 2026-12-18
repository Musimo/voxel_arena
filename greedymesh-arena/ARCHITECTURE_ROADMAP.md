# Architecture Roadmap — Permanent Fixes

Список ключевых архитектурных улучшений, закрывающих оставшиеся «полумеры» движка `greedymesh-arena` на системном уровне.

---

## 1. Persistent Toroidal Clipmap + Dirty Ring (`DONE`)
- **Проблема:** раньше в `SparseVoxelPipeline` каждый кадр полностью сбрасывалась page table, заново вокселизировались все 5 000–10 000 чанков в клипмапе и заново прогонялся greedy-mesher — даже когда камера стояла на месте, вращалась или сдвинулась на пару метров.
- **Реализация:**
  - Тороидальная адресация `(lc + min_mod) & 127` во всех LOD-шейдерах (`fragment.glsl`, `sparse_greedy.comp`, `sparse_lunar_cull.comp`, `sparse_lunar_fill.comp`, `sparse_voxelize.comp`, `sparse_resolve.comp`).
  - Новый compute-шейдер `sparse_clipmap_maintain.comp` + GPU кольцевой стек свободных слотов `free_slots` + послотовый учёт `slot_vox_count` с точным 64-битным вычитанием вокселей при eviction.
  - 4 пути кадра: **Path A (Zero-Work Hit)** `0.00ms/0.00ms`, **Path B (Rotate-Only Re-Mesh)** `0.00ms Vox`, **Path C (Toroidal Dirty-Ring Delta)** по 64 попарно непересекающимся грязным боксам (`X/Y/Z` слабы + раскрытая `old_hole \ new_hole`), **Path D (Full Rebuild)** при смене масштаба/кратеров/вращении.
- **Замеры ДО → ПОСЛЕ (RTX 5070 Ti):**
  - `Moon 10m STEADY`: `MedVox 9.36ms + MedMesh 0.87ms` → **`0.00ms + 0.00ms`**
  - `Moon 10m ROTATE (5°/f)`: `AvgVM 10.46ms` → **`2.22ms`** (`MedVox = 0.00ms`, **4.7×**)
  - `Moon 10m FLY (8m/f)`: `AvgVM 10.76ms` → **`1.40ms`** (**7.7×**)
  - `Moon 10m FLY (64m/f)`: `MedVox 9.26ms` → **`0.54ms`** (**17×** по вокселизации)
  - `Hypergiant Ø100B 10m FLY (64m/f)`: `MedVox 4.37ms` → **`0.27ms`** (**16×** по вокселизации)
  - 2K-кадр 1:1 Луны (`bench_real_moon_surface`): `100m` `73 → 100 FPS`, `1km` `73 → 106 FPS`, `10km` `40 → 66 FPS`, `45km` `52 → 70 FPS`, `1500km` `1020 → 1935 FPS`, `10m clip=48` `35 → 53 FPS`.
  - Точность дельты (тест `persistent_toroidal_clipmap_matches_full_rebuild`): после 16 кадров диагонального полёта расхождение с полным ребилдом — **1 квад из 5 234 228** (`0.00002%`).

---

## 2. GPU-Driven Multi-Draw-Indirect (MDI) + Two-Pass Hi-Z Occlusion Culling (`DONE`)
- **Проблема:** в `ChunkRenderer` все 3–12 млн квадов рисовались одним `draw_indexed`, включая миллионы квадов за ближайшими холмами, валами кратеров и за пределами shadow-фрустума — `Shadow + Render2K` занимали ~83–100% времени кадра у поверхности (`15–23 ms`).
- **Реализация:**
  - Включены Vulkan-фичи `multi_draw_indirect` и `draw_indirect_count` (`src/vulkan_init.rs`).
  - `sparse_greedy.comp` собирает квады каждой `(chunk, face)` в `shared uint s_quads[1024]`, коммитит одним contiguous `atomicAdd` и записывает метаданные `DrawMeta(first_instance, instance_count, pos_slot, face)` (до 1M записей с авто-ростом в `SparseVoxelPipeline`).
  - Новый compute-шейдер `hiz_reduce.comp` строит консервативную `MAX`-пирамиду глубины (`2048×1024`, 12 мипов) прямо из `D32_SFLOAT` depth-буфера.
  - Новый compute-шейдер `cull_mdi_hiz.comp`:
    - **Shadow Ortho MDI (`mode 0`)**: directional backface + 8-corner AABB фрустум по `light_space_matrix` → `vkCmdDrawIndexedIndirectCount` в `ShadowMapSystem::render_shadow_map_with_mdi`.
    - **Main Pass 1 (`mode 1`)**: консервативный per-chunk-face backface + 6-plane фрустум + тест по прошлокадровой Hi-Z с репроекцией через сдвиг `Floating Origin` (`cur_origin_d - prev_origin_d`).
    - **Main Pass 2 (`mode 2`)**: доотрисовка `occluded_indices[]` по свежей Pass-1 Hi-Z в тот же кадр (`render_pass_load`) — **0% popping** при резком развороте камеры.
  - Включён аппаратный **Early-Z** (`layout(early_fragment_tests) in;` в `fragment.glsl`, обрезка Race Mode перенесена с `discard` на аппаратный `gl_ClipDistance[0]` в `vertex.glsl` + `shader_clip_distance`), а `computeFragmentAO()` переведён на однократное чтение заголовка `page_table`, быстрый путь внутри чанка (3 чтения колонок для вертикальных граней и 0 для пустых чанков) без лишнего fallback в `slot_lod + 1`, плюс пропуск `computeShadow()` при `NdotL <= 0`.
  - **Дожатие потенциала MDI+Hi-Z (Tight AABB + Front-to-Back + SPD Hi-Z):**
    - В свободные биты `draw_meta.w` упакован плотный 4-битный per-chunk-face AABB (`subgroupMin/Max` в `sparse_greedy.comp`, 0 лишних байт VRAM) — Hi-Z отсекает ещё на `+21..73%` больше чанков (`477K → 604K` на `clip=32`, `1.78M → 1.99M` на `clip=48`, число draw calls упало на `-24%`).
    - Pass 1 разбит на **8 логарифмических Front-to-Back бакетов** для максимального Early-Z.
    - Пирамида Hi-Z переведена на `1024×512` и **Single-Pass Downsampler (5 мипов за 1 dispatch → 3 диспатча вместо 12)**.
- **Замеры ДО → ПОСЛЕ (RTX 5070 Ti, 2560×1440, 1:1 Луна Ø3.47Mv, прогретые частоты P0):**
  - **На реальной поверхности процедурного рельефа (`surf_r = 1743.0 км`, ДО Item 2 → ПОСЛЕ):**
    - `Surf+10m (clip=32, 6.39M квадов)`: было `15.68ms (64 FPS)` → **`Shad 0.70 + Rend2K 1.96 = 2.66ms (376 FPS)`** (**5.9×**, A/B против Legacy с тем же Early-Z: **3.22×**, Hi-Z отсёк `604K`).
    - `Surf+100m (clip=32, 6.62M квадов)`: было `15.07ms (66 FPS)` → **`Shad 0.81 + Rend2K 2.56 = 3.37ms (297 FPS)`** (**4.5×**, Hi-Z отсёк `485K`).
    - `Surf+1km (clip=32, 6.39M квадов)`: было `15.69ms (64 FPS)` → **`Shad 1.37 + Rend2K 2.47 = 3.84ms (260 FPS)`** (**4.1×**, Hi-Z отсёк `350K`).
    - `Surf+10m (clip=48, 12.14M квадов)`: было `23.40ms (43 FPS)` → **`Shad 0.88 + Rend2K 2.59 = 3.47ms (288 FPS)`** (**6.7×**, A/B против Legacy: **3.66×**, Hi-Z отсёк `1.99M`, Shadow отсёк `91.2%`).
  - **Базовая таблица `bench_real_moon_surface` (ДО Item 2 → ПОСЛЕ):**
    - `10m`: `88 → 696 FPS` (`11.39 → 1.44ms`, **7.9×**), `100m`: `100 → 660 FPS`, `1km`: `106 → 475 FPS`, `10km`: `66 → 258 FPS`, `45km`: `70 → 297 FPS` (`14.25 → 3.37ms`, **4.2×**), `1500km`: `1724 FPS` (`0.58ms`), `10m clip=48`: `53 → 393 FPS`.
  - **Тест `mdi_hiz_occlusion_culls_shadows_and_preserves_visibility`**: Shadow MDI отсёк `86.1%`, Pass 1 сократился до `11 926` draws (`-24%`), Hi-Z отсёк `6 706` чанк-граней (`+73%` к куб-AABB), стационарный Pass 2 = `0` квадов, при развороте на `35°` Pass 2 мгновенно поймал `7 489` разблокированных чанк-граней (`884 523` квадов).

---

## 3. Reversed-Z Infinite Far Projection (`DONE`)
- **Проблема:** обычный Z-буфер `0..1` требовал эвристического пересчёта `camera.near` / `camera.far`, на дальних дистанциях (`>100 м`) сминал глубину в `0.9999..1.0` (из-за чего деградировала и точность Z-буфера, и Hi-Z отсечение дальних гор), а при отлёте на огромные масштабы мог обрезать горизонт.
- **Реализация:**
  - `Camera::perspective_infinite_reverse_vulkan()` (`Mat4::perspective_infinite_reverse_rh` + инверсия Y для Vulkan: `near → 1.0`, `∞ → 0.0`) в `src/camera.rs`, убрана конечная `far`-плоскость в `src/app.rs` (`camera.near` теперь держится плотным `0.15 м` у поверхности).
  - Основной пайплайн и скайбокс переведены на `CompareOp::GreaterOrEqual`, очистку depth-буфера в `0.0`, `space_sky_vert.glsl` перенесён на `z = 0.0`, `lens_flare_frag.glsl` переведён на Reversed-Z тест (`depth <= src_depth + bias`, фон `== 0.0`).
  - `hiz_reduce.comp` переведён на консервативную `MIN`-пирамиду, а `cull_mdi_hiz.comp` — на 5-плоскостной фрустум без `far`-плоскости и масштабно-инвариантный относительный Hi-Z тест `max_z < hiz_min * (1 - 1e-4)` (работает одинаково точно от `0.15 м` до `10^15 м`).
- **Неожиданный бонус по производительности и точности (RTX 5070 Ti, `2560×1440`):**
  - Благодаря равномерной точности Reversed-Z, Hi-Z стал отсекать на **`+16..31%` больше дальних гор/кратеров**!
  - `Surf+10m (clip=32, 6.39M)`: `HiZOcc 604K → 792K`, `Rend2K 1.96 → 1.70ms`, `TOTAL 2.66ms (376 FPS) → 2.38ms (420 FPS)`!
  - `Surf+100m (clip=32, 6.62M)`: `HiZOcc 485K → 562K`, `TOTAL 3.37ms (297 FPS) → 2.99ms (334 FPS)`!
  - `Surf+1km (clip=32, 6.39M)`: `TOTAL 3.84ms (260 FPS) → 3.50ms (286 FPS)`!
  - `Surf+10m (clip=48, 12.14M)`: `HiZOcc 1.99M → 2.32M`, `Rend2K 2.59 → 2.34ms`, `TOTAL 3.47ms (288 FPS) → 3.19ms (313 FPS)` (**3.74×** к Legacy, **7.3×** к до-MDI)!
  - Новый unit-тест `reversed_z_infinite_far_preserves_precision_from_near_to_hypergiant`: >1000 ULP разделения на `100M км` при `near = 0.15 м`, точная обратная проекция луча скайбокса/свечения.

---

## 4. Логарифмический 3-каскадный CSM в Floating-Origin координатах (`DONE`)
- **Проблема:** в режиме модели использовался 1 орто-каскад теней с резким переключением «локальный квадрат у камеры / вся планета на 25% R» — дальние горы у поверхности оставались без теней, а на 25% R был заметен скачок резкости.
- **Реализация:**
  - `Sun::gpu_data_model_csm()` в `src/sun.rs` строит **3 логарифмических каскада** (`2048×2048 × 3` VSM) в точных `f64` Floating-Origin координатах (`shadow_origin = cam_rel`):
    - На 1:1 Луне (`alt = 10 м`): Каскад 0 (`0..450 м`, ~`0.44 м/тексель`), Каскад 1 (`450 м..7 км`, ~`7 м/тексель`), Каскад 2 (`7..110+ км` — горы и кратеры до горизонта!).
    - В глубокой орбите (`alt >= 0.85 × R`) или на малых моделях (`R < 4 км`) плавно сворачивается в 1 плотный планетарный каскад без резких переключений.
    - `f64` world-space **texel snapping** по ортонормированному базису света → **0% shadow swimming** даже на гипергиганте `Ø100B`!
  - В `cull_mdi_hiz.comp` добавлено субтексельное отсечение для дальних каскадов (`i > 0`): чанки, которые мельче текселя каскада `i` и глубоко внутри каскада `i - 1`, отсекаются на GPU (`-37..58%` квадов в Каскаде 2).
  - В `fragment.glsl` добавлено плавное 4%-е затухание по краю внешнего каскада 2 (0 резких прямоугольных границ на горизонте).
- **Замеры (RTX 5070 Ti, `2560×1440`, 1:1 Луна Ø3.47Mv, 3 полных `2048²` VSM-каскада):**
  - `Surf+10m (clip=32, 6.39M)`: `CSM3 = 209K / 1581K / 1626K`, `Shad 2.51ms + Rend2K 1.72ms = 4.23ms` (**236 FPS**, в **2.60×** быстрее Legacy 3-каскадного CSM `11.00ms / 91 FPS`).
  - `Surf+100m (clip=32, 6.62M)`: `Shad 2.68ms + Rend2K 2.24ms = 4.93ms` (**203 FPS**, **2.36×** vs Legacy).
  - `Surf+1km (clip=32, 6.39M)`: `Shad 3.33ms + Rend2K 2.45ms = 5.78ms` (**173 FPS**, **1.95×** vs Legacy).
  - `Surf+10m (clip=48, 12.14M)`: `Shad 3.96ms + Rend2K 2.35ms = 6.31ms` (**158 FPS**, **3.24×** vs Legacy `20.44ms / 49 FPS`).
  - Тест `floating_origin_csm_cascades_are_texel_snapped_and_cover_horizon`: подтверждает логарифмическое покрытие от `450 м` до `110+ км`, нулевое дрожание текселей (`<0.01` текселя) на гипергиганте `Ø100B` и авто-схлопывание в 1 каскад на орбите.

---

## 7. Самоподобные октавы детального рельефа (Scale-Adaptive Detail Cascades) (`PENDING`)
- **Проблема:** сейчас в `sparse_lunar_cull.comp` / `sparse_lunar_fill.comp` зашиты 3 фиксированных метрических периода (`25 км`, `3 км`, `350 м`). На Луне 1:1 они идеально стыкуются с макро-кубмапом `2048²` (~1.3 км/тексель), но на Солнце (`Ø1.39B`) или Гипергиганте (`Ø100B`) между макро-кубмапом (тысячи км/тексель) и `25 км`-каскадом образуется пустой частотный зазор.
- **Решение:**
  - Заменить фиксированные метрические периоды на логарифмическую лестницу самоподобных октав, привязанных к `scale_vox_d` и текущему `vox_step` (плавный ввод/вывод октав в окне `[2 × vox_step .. 0.05 × planet_r]`).
- **Ожидаемый эффект:** одинаково богатый, многоуровневый рельеф без «пустых зон» на любой высоте и на любом масштабе — от астероида 500 м до гипергиганта `Ø100B` м.
