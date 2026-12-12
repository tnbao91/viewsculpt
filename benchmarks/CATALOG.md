# Danh mục benchmark

939 script Python thuộc 137 nhóm. Tạo lại bằng `make catalog`. Các số là mã đợt nghiên cứu lấy từ tên file.

## Theo đợt nghiên cứu

- 44 · [fair44](#fair44) · Lưới, tối ưu và sửa hình học
- 45 · [join45](#join45) · Lòng vật thể, thành và tay cầm
- 46 · [patch46](#patch46) · Lòng vật thể, thành và tay cầm
- 47 · [well47](#well47) · Lòng vật thể, thành và tay cầm
- 48 · [curve48](#curve48) · Lòng vật thể, thành và tay cầm
- 49 · [edge49](#edge49) · Mặt phẳng, cạnh và vách ngăn
- 50 · [rim50](#rim50) · Độ sâu và chi tiết bề mặt
- 51 · [keys51](#keys51) · Mặt phẳng, cạnh và vách ngăn
- 52 · [caps52](#caps52) · Mặt phẳng, cạnh và vách ngăn
- 53 · [fillet53](#fillet53) · Mặt phẳng, cạnh và vách ngăn
- 54 · [rib54](#rib54) · Mặt phẳng, cạnh và vách ngăn
- 55 · [depth55](#depth55) · Độ sâu và chi tiết bề mặt
- 56 · [gamma56](#gamma56) · Màu, vật liệu và ánh sáng
- 57 · [general57](#general57) · Căn ảnh và kết hợp nhiều góc
- 58 · [limb58](#limb58) · Chân, nhánh và vùng bị che
- 59 · [trace59](#trace59) · Chân, nhánh và vùng bị che
- 60 · [trace60](#trace60) · Chân, nhánh và vùng bị che
- 61 · [evidence61](#evidence61) · Chân, nhánh và vùng bị che
- 62 · [axis62](#axis62) · Chân, nhánh và vùng bị che
- 63 · [cues63](#cues63) · Chân, nhánh và vùng bị che
- 64 · [light64](#light64) · Màu, vật liệu và ánh sáng
- 65 · [cross65](#cross65) · Chân, nhánh và vùng bị che
- 66 · [radial66](#radial66) · Lòng vật thể, thành và tay cầm
- 67 · [vessel67](#vessel67) · Lòng vật thể, thành và tay cầm
- 68 · [rings68](#rings68) · Lòng vật thể, thành và tay cầm
- 69 · [inner69](#inner69) · Lòng vật thể, thành và tay cầm
- 70 · [joint70](#joint70) · Lòng vật thể, thành và tay cầm
- 71 · [material71](#material71) · Màu, vật liệu và ánh sáng
- 72 · [arms72](#arms72) · Chân, nhánh và vùng bị che
- 73 · [planes73](#planes73) · Mặt phẳng, cạnh và vách ngăn
- 74 · [light74](#light74) · Màu, vật liệu và ánh sáng
- 75 · [sections75](#sections75) · Mặt phẳng, cạnh và vách ngăn
- 76 · [match76](#match76) · Mặt phẳng, cạnh và vách ngăn
- 77 · [albedo77](#albedo77) · Màu, vật liệu và ánh sáng
- 78 · [link78](#link78) · Chân, nhánh và vùng bị che
- 79 · [sweep79](#sweep79) · Đường cong, vòng và khối tròn
- 80 · [solid80](#solid80) · Đường cong, vòng và khối tròn
- 81 · [detail81](#detail81) · Độ sâu và chi tiết bề mặt
- 82 · [rim82](#rim82) · Độ sâu và chi tiết bề mặt
- 83 · [light83](#light83) · Màu, vật liệu và ánh sáng
- 84 · [stereo84](#stereo84) · Độ sâu và chi tiết bề mặt
- 85 · [parallax85](#parallax85) · Mặt phẳng, cạnh và vách ngăn
- 86 · [sections86](#sections86) · Mặt phẳng, cạnh và vách ngăn
- 87 · [round87](#round87) · Đường cong, vòng và khối tròn
- 88 · [frame88](#frame88) · Mặt phẳng, cạnh và vách ngăn
- 89 · [plane89](#plane89) · Mặt phẳng, cạnh và vách ngăn

## Bộ chuẩn và báo cáo

### run

[run](core/run.py)

### fixtures

[fixtures](generators/fixtures.py)

### evaluate

[evaluate](evaluation/evaluate.py)

### holdout

[holdout](generators/holdout.py) · [holdout_pot](generators/holdout_pot.py)

### unseen

[unseen](generators/unseen.py)

### frozen

[frozen](core/frozen.py)

### report

[report](evaluation/report.py)

### examples

[examples](core/examples.py)


## Đo sai số và kiểm tra kết quả

### audit

[audit](experiments/diagnostics/audit.py)

### check

[check_policy](experiments/diagnostics/check_policy.py)

### compare

[compare_candidates](experiments/diagnostics/compare_candidates.py)

### landmark

[landmark_audit](experiments/diagnostics/landmark_audit.py)

### research

[research_build](core/research_build.py) · [research_cli](core/research_cli.py) · [research_geometry](core/research_geometry.py) · [research_maps](core/research_maps.py) · [research_pipeline](core/research_pipeline.py) · [research_providers](core/research_providers.py) · [research_worker](core/research_worker.py)

### hunyuan

[hunyuan_compare](evaluation/hunyuan_compare.py) · [hunyuan_refine](evaluation/hunyuan_refine.py)

### providers

[providers_compare](evaluation/providers_compare.py)

### model

[model_audit](experiments/diagnostics/model_audit.py)

### oblique

[oblique_audit](experiments/diagnostics/oblique_audit.py)

### review

[review_glb](experiments/diagnostics/review_glb.py)

### section

[section](experiments/diagnostics/section.py)

### signal

[signal_audit](experiments/diagnostics/signal_audit.py)

### transfer

[transfer_build](experiments/diagnostics/transfer_build.py) · [transfer_clean](experiments/diagnostics/transfer_clean.py) · [transfer_compare](experiments/diagnostics/transfer_compare.py) · [transfer_detail](experiments/diagnostics/transfer_detail.py) · [transfer_extra](experiments/diagnostics/transfer_extra.py) · [transfer_replay](experiments/diagnostics/transfer_replay.py) · [transfer_review](experiments/diagnostics/transfer_review.py) · [transfer_robot](experiments/diagnostics/transfer_robot.py) · [transfer_shapes](experiments/diagnostics/transfer_shapes.py) · [transfer_stress](experiments/diagnostics/transfer_stress.py) · [transfer_trial](experiments/diagnostics/transfer_trial.py) · [transfer_verify](experiments/diagnostics/transfer_verify.py)


## Căn ảnh và kết hợp nhiều góc

### axis

[axis_check](experiments/fusion/axis_check.py)

### clay

[clay_five](experiments/fusion/clay_five.py)

### front

[front_audit](experiments/fusion/front_audit.py)

### fusion

[fusion_probe](experiments/fusion/fusion_probe.py) · [fusion_report](experiments/fusion/fusion_report.py) · [fusion_review](experiments/fusion/fusion_review.py)

### general57

[general57](experiments/fusion/general57.py) · [general57_bridge](experiments/fusion/general57_bridge.py) · [general57_cache256](experiments/fusion/general57_cache256.py) · [general57_fit](experiments/fusion/general57_fit.py) · [general57_fresh](experiments/fusion/general57_fresh.py) · [general57_gap](experiments/fusion/general57_gap.py) · [general57_local](experiments/fusion/general57_local.py) · [general57_maps](experiments/fusion/general57_maps.py) · [general57_orbit](experiments/fusion/general57_orbit.py) · [general57_overview](experiments/fusion/general57_overview.py) · [general57_panel](experiments/fusion/general57_panel.py) · [general57_pose](experiments/fusion/general57_pose.py) · [general57_project](experiments/fusion/general57_project.py) · [general57_score](experiments/fusion/general57_score.py) · [general57_ship](experiments/fusion/general57_ship.py) · [general57_summary](experiments/fusion/general57_summary.py) · [general57_trial](experiments/fusion/general57_trial.py)

### inverse

[inverse](experiments/fusion/inverse.py) · [inverse_controls](experiments/fusion/inverse_controls.py) · [inverse_refine](experiments/fusion/inverse_refine.py) · [inverse_report](experiments/fusion/inverse_report.py) · [inverse_stages](experiments/fusion/inverse_stages.py) · [inverse_trial](experiments/fusion/inverse_trial.py)

### lateral

[lateral_audit](experiments/fusion/lateral_audit.py)

### occ

[occ_batch](experiments/fusion/occ_batch.py) · [occ_cross](experiments/fusion/occ_cross.py) · [occ_ears](experiments/fusion/occ_ears.py) · [occ_rotation](experiments/fusion/occ_rotation.py) · [occ_sections](experiments/fusion/occ_sections.py)

### profile

[profile_audit](experiments/fusion/profile_audit.py)

### register

[register_baseline](experiments/fusion/register_baseline.py) · [register_build](experiments/fusion/register_build.py) · [register_cases](experiments/fusion/register_cases.py) · [register_gallery](experiments/fusion/register_gallery.py) · [register_pixels](experiments/fusion/register_pixels.py) · [register_review](experiments/fusion/register_review.py) · [register_stress](experiments/fusion/register_stress.py)

### select

[select_mesh](experiments/fusion/select_mesh.py)

### subset

[subset_audit](experiments/fusion/subset_audit.py)

### subpixel

[subpixel_build](experiments/fusion/subpixel_build.py) · [subpixel_holdout](experiments/fusion/subpixel_holdout.py) · [subpixel_opposite](experiments/fusion/subpixel_opposite.py) · [subpixel_probe](experiments/fusion/subpixel_probe.py) · [subpixel_review](experiments/fusion/subpixel_review.py) · [subpixel_stress](experiments/fusion/subpixel_stress.py)

### try

[try_fusion](experiments/fusion/try_fusion.py)

### warm

[warm](experiments/fusion/warm.py)

### warp

[warp_batch](experiments/fusion/warp_batch.py) · [warp_bend](experiments/fusion/warp_bend.py) · [warp_build](experiments/fusion/warp_build.py) · [warp_carve](experiments/fusion/warp_carve.py) · [warp_cavity](experiments/fusion/warp_cavity.py) · [warp_controls](experiments/fusion/warp_controls.py) · [warp_cross](experiments/fusion/warp_cross.py) · [warp_deep](experiments/fusion/warp_deep.py) · [warp_edge](experiments/fusion/warp_edge.py) · [warp_fair](experiments/fusion/warp_fair.py) · [warp_floor](experiments/fusion/warp_floor.py) · [warp_grid](experiments/fusion/warp_grid.py) · [warp_objects](experiments/fusion/warp_objects.py) · [warp_pack](experiments/fusion/warp_pack.py) · [warp_polish](experiments/fusion/warp_polish.py) · [warp_regions](experiments/fusion/warp_regions.py) · [warp_review](experiments/fusion/warp_review.py) · [warp_run](experiments/fusion/warp_run.py) · [warp_shell](experiments/fusion/warp_shell.py) · [warp_trial](experiments/fusion/warp_trial.py) · [warp_tv](experiments/fusion/warp_tv.py) · [warp_verify](experiments/fusion/warp_verify.py) · [warp_vessel](experiments/fusion/warp_vessel.py)

### weighted

[weighted_audit](experiments/fusion/weighted_audit.py) · [weighted_report](experiments/fusion/weighted_report.py)


## Màu, vật liệu và ánh sáng

### albedo77

[albedo77](experiments/appearance/albedo77.py) · [albedo77_extra](experiments/appearance/albedo77_extra.py) · [albedo77_gallery](experiments/appearance/albedo77_gallery.py) · [albedo77_refs](experiments/appearance/albedo77_refs.py) · [albedo77_score](experiments/appearance/albedo77_score.py) · [albedo77_smooth](experiments/appearance/albedo77_smooth.py)

### chroma

[chroma](experiments/appearance/chroma.py) · [chroma_edge](experiments/appearance/chroma_edge.py) · [chroma_fresh](experiments/appearance/chroma_fresh.py) · [chroma_shape](experiments/appearance/chroma_shape.py)

### gamma56

[gamma56_blur](experiments/appearance/gamma56_blur.py) · [gamma56_diag](experiments/appearance/gamma56_diag.py) · [gamma56_eval](experiments/appearance/gamma56_eval.py) · [gamma56_generate](experiments/appearance/gamma56_generate.py) · [gamma56_glb](experiments/appearance/gamma56_glb.py) · [gamma56_noise](experiments/appearance/gamma56_noise.py) · [gamma56_panel](experiments/appearance/gamma56_panel.py) · [gamma56_probe](experiments/appearance/gamma56_probe.py) · [gamma56_recheck](experiments/appearance/gamma56_recheck.py) · [gamma56_summary](experiments/appearance/gamma56_summary.py)

### lamp

[lamp](experiments/appearance/lamp.py) · [lamp_data](experiments/appearance/lamp_data.py) · [lamp_fixed](experiments/appearance/lamp_fixed.py) · [lamp_masks](experiments/appearance/lamp_masks.py) · [lamp_replay](experiments/appearance/lamp_replay.py) · [lamp_review](experiments/appearance/lamp_review.py) · [lamp_run](experiments/appearance/lamp_run.py) · [lamp_surface](experiments/appearance/lamp_surface.py) · [lamp_world](experiments/appearance/lamp_world.py)

### light64

[light64_cases](experiments/appearance/light64_cases.py) · [light64_confirm](experiments/appearance/light64_confirm.py) · [light64_diagnose](experiments/appearance/light64_diagnose.py) · [light64_materials](experiments/appearance/light64_materials.py) · [light64_panel](experiments/appearance/light64_panel.py) · [light64_replay](experiments/appearance/light64_replay.py) · [light64_report](experiments/appearance/light64_report.py) · [light64_residual](experiments/appearance/light64_residual.py) · [light64_run](experiments/appearance/light64_run.py) · [light64_sections](experiments/appearance/light64_sections.py) · [light64_stress](experiments/appearance/light64_stress.py) · [light64_trial_panel](experiments/appearance/light64_trial_panel.py)

### light74

[light74_blind](experiments/appearance/light74_blind.py) · [light74_cases](experiments/appearance/light74_cases.py) · [light74_check](experiments/appearance/light74_check.py) · [light74_export](experiments/appearance/light74_export.py) · [light74_fresh](experiments/appearance/light74_fresh.py) · [light74_inspect](experiments/appearance/light74_inspect.py) · [light74_metrics](experiments/appearance/light74_metrics.py) · [light74_report](experiments/appearance/light74_report.py) · [light74_run](experiments/appearance/light74_run.py) · [light74_trial](experiments/appearance/light74_trial.py)

### light83

[light83](experiments/appearance/light83.py) · [light83_blind](experiments/appearance/light83_blind.py) · [light83_generalize](experiments/appearance/light83_generalize.py) · [light83_report](experiments/appearance/light83_report.py) · [light83_run](experiments/appearance/light83_run.py) · [light83_screen](experiments/appearance/light83_screen.py)

### material71

[material71_blind](experiments/appearance/material71_blind.py) · [material71_cases](experiments/appearance/material71_cases.py) · [material71_extension_view](experiments/appearance/material71_extension_view.py) · [material71_fetch](experiments/appearance/material71_fetch.py) · [material71_forced](experiments/appearance/material71_forced.py) · [material71_gaps](experiments/appearance/material71_gaps.py) · [material71_mix](experiments/appearance/material71_mix.py) · [material71_panel](experiments/appearance/material71_panel.py) · [material71_repair](experiments/appearance/material71_repair.py) · [material71_report](experiments/appearance/material71_report.py) · [material71_screen](experiments/appearance/material71_screen.py) · [material71_trial](experiments/appearance/material71_trial.py)

### paint

[paint_control](experiments/appearance/paint_control.py) · [paint_guard](experiments/appearance/paint_guard.py) · [paint_sweep](experiments/appearance/paint_sweep.py)

### pigment

[pigment_cases](experiments/appearance/pigment_cases.py) · [pigment_challenge](experiments/appearance/pigment_challenge.py) · [pigment_check](experiments/appearance/pigment_check.py) · [pigment_cli](experiments/appearance/pigment_cli.py) · [pigment_cold](experiments/appearance/pigment_cold.py) · [pigment_hidden](experiments/appearance/pigment_hidden.py) · [pigment_inside](experiments/appearance/pigment_inside.py) · [pigment_legs](experiments/appearance/pigment_legs.py) · [pigment_light](experiments/appearance/pigment_light.py) · [pigment_linear](experiments/appearance/pigment_linear.py) · [pigment_mix](experiments/appearance/pigment_mix.py) · [pigment_occluded](experiments/appearance/pigment_occluded.py) · [pigment_review](experiments/appearance/pigment_review.py) · [pigment_soft](experiments/appearance/pigment_soft.py) · [pigment_stress](experiments/appearance/pigment_stress.py) · [pigment_verify](experiments/appearance/pigment_verify.py)

### relight

[relight](experiments/appearance/relight.py)


## Độ sâu và chi tiết bề mặt

### crease

[crease_ambiguity](experiments/depth/crease_ambiguity.py) · [crease_cases](experiments/depth/crease_cases.py) · [crease_gate](experiments/depth/crease_gate.py) · [crease_layers](experiments/depth/crease_layers.py) · [crease_profile](experiments/depth/crease_profile.py) · [crease_replay](experiments/depth/crease_replay.py) · [crease_review](experiments/depth/crease_review.py) · [crease_slot](experiments/depth/crease_slot.py)

### depth55

[depth55](experiments/depth/depth55.py) · [depth55_cast](experiments/depth/depth55_cast.py) · [depth55_check](experiments/depth/depth55_check.py) · [depth55_fit](experiments/depth/depth55_fit.py) · [depth55_holdout](experiments/depth/depth55_holdout.py) · [depth55_light](experiments/depth/depth55_light.py) · [depth55_negative](experiments/depth/depth55_negative.py) · [depth55_panel](experiments/depth/depth55_panel.py) · [depth55_score](experiments/depth/depth55_score.py) · [depth55_stress](experiments/depth/depth55_stress.py) · [depth55_verify](experiments/depth/depth55_verify.py) · [depth55_visual](experiments/depth/depth55_visual.py)

### detail

[detail_audit](experiments/depth/detail_audit.py) · [detail_distance](experiments/depth/detail_distance.py) · [detail_raking](experiments/depth/detail_raking.py) · [detail_review](experiments/depth/detail_review.py)

### detail81

[detail81_blind](experiments/depth/detail81_blind.py) · [detail81_depth](experiments/depth/detail81_depth.py) · [detail81_fresh](experiments/depth/detail81_fresh.py) · [detail81_gallery](experiments/depth/detail81_gallery.py) · [detail81_hold](experiments/depth/detail81_hold.py) · [detail81_regression](experiments/depth/detail81_regression.py) · [detail81_run](experiments/depth/detail81_run.py) · [detail81_score](experiments/depth/detail81_score.py) · [detail81_sealed](experiments/depth/detail81_sealed.py)

### groove

[groove_cases](experiments/depth/groove_cases.py) · [groove_control](experiments/depth/groove_control.py) · [groove_counter](experiments/depth/groove_counter.py) · [groove_depth](experiments/depth/groove_depth.py) · [groove_detect](experiments/depth/groove_detect.py) · [groove_local](experiments/depth/groove_local.py) · [groove_paint](experiments/depth/groove_paint.py) · [groove_preserve](experiments/depth/groove_preserve.py) · [groove_profile](experiments/depth/groove_profile.py) · [groove_review](experiments/depth/groove_review.py) · [groove_verify](experiments/depth/groove_verify.py)

### inset

[inset_case](experiments/depth/inset_case.py) · [inset_controls](experiments/depth/inset_controls.py) · [inset_full](experiments/depth/inset_full.py) · [inset_maps](experiments/depth/inset_maps.py) · [inset_region](experiments/depth/inset_region.py) · [inset_review](experiments/depth/inset_review.py)

### interior

[interior_audit](experiments/depth/interior_audit.py)

### micro

[micro_bench](experiments/depth/micro_bench.py) · [micro_report](experiments/depth/micro_report.py) · [micro_surface](experiments/depth/micro_surface.py)

### normal

[normal_audit](experiments/depth/normal_audit.py)

### relief

[relief_ablate](experiments/depth/relief_ablate.py) · [relief_all](experiments/depth/relief_all.py) · [relief_audit](experiments/depth/relief_audit.py) · [relief_blend](experiments/depth/relief_blend.py) · [relief_bound](experiments/depth/relief_bound.py) · [relief_build](experiments/depth/relief_build.py) · [relief_contour](experiments/depth/relief_contour.py) · [relief_detect](experiments/depth/relief_detect.py) · [relief_extra](experiments/depth/relief_extra.py) · [relief_gain](experiments/depth/relief_gain.py) · [relief_holdout](experiments/depth/relief_holdout.py) · [relief_junction](experiments/depth/relief_junction.py) · [relief_pack](experiments/depth/relief_pack.py) · [relief_patch](experiments/depth/relief_patch.py) · [relief_polish](experiments/depth/relief_polish.py) · [relief_probe](experiments/depth/relief_probe.py) · [relief_reject](experiments/depth/relief_reject.py) · [relief_replay](experiments/depth/relief_replay.py) · [relief_review](experiments/depth/relief_review.py) · [relief_run](experiments/depth/relief_run.py) · [relief_score](experiments/depth/relief_score.py) · [relief_seam](experiments/depth/relief_seam.py) · [relief_shell](experiments/depth/relief_shell.py) · [relief_trial](experiments/depth/relief_trial.py)

### rim

[rim](experiments/depth/rim.py) · [rim_angles](experiments/depth/rim_angles.py) · [rim_batch](experiments/depth/rim_batch.py) · [rim_line](experiments/depth/rim_line.py) · [rim_opt](experiments/depth/rim_opt.py) · [rim_pack](experiments/depth/rim_pack.py) · [rim_review](experiments/depth/rim_review.py) · [rim_signal](experiments/depth/rim_signal.py) · [rim_trial](experiments/depth/rim_trial.py)

### rim50

[rim50_ambiguity](experiments/depth/rim50_ambiguity.py) · [rim50_cases](experiments/depth/rim50_cases.py) · [rim50_eval](experiments/depth/rim50_eval.py) · [rim50_full](experiments/depth/rim50_full.py) · [rim50_panel](experiments/depth/rim50_panel.py) · [rim50_profiles](experiments/depth/rim50_profiles.py) · [rim50_read](experiments/depth/rim50_read.py) · [rim50_relight](experiments/depth/rim50_relight.py) · [rim50_review](experiments/depth/rim50_review.py) · [rim50_run](experiments/depth/rim50_run.py)

### rim82

[rim82](experiments/depth/rim82.py) · [rim82_cases](experiments/depth/rim82_cases.py) · [rim82_hold](experiments/depth/rim82_hold.py) · [rim82_lighting](experiments/depth/rim82_lighting.py) · [rim82_report](experiments/depth/rim82_report.py) · [rim82_screen](experiments/depth/rim82_screen.py) · [rim82_sealed](experiments/depth/rim82_sealed.py)

### stereo84

[stereo84](experiments/depth/stereo84.py) · [stereo84_blind](experiments/depth/stereo84_blind.py) · [stereo84_report](experiments/depth/stereo84_report.py) · [stereo84_screen](experiments/depth/stereo84_screen.py) · [stereo84_shell](experiments/depth/stereo84_shell.py) · [stereo84_stress](experiments/depth/stereo84_stress.py)

### tilt

[tilt_case](experiments/depth/tilt_case.py) · [tilt_controls](experiments/depth/tilt_controls.py) · [tilt_diagnostics](experiments/depth/tilt_diagnostics.py) · [tilt_full](experiments/depth/tilt_full.py) · [tilt_maps](experiments/depth/tilt_maps.py) · [tilt_region](experiments/depth/tilt_region.py) · [tilt_review](experiments/depth/tilt_review.py)


## Lòng vật thể, thành và tay cầm

### basin

[basin_audit](experiments/vessels/basin_audit.py) · [basin_controls](experiments/vessels/basin_controls.py) · [basin_debug](experiments/vessels/basin_debug.py) · [basin_fresh](experiments/vessels/basin_fresh.py) · [basin_probe](experiments/vessels/basin_probe.py) · [basin_replay](experiments/vessels/basin_replay.py) · [basin_review](experiments/vessels/basin_review.py)

### curve48

[curve48_case](experiments/vessels/curve48_case.py) · [curve48_controls](experiments/vessels/curve48_controls.py) · [curve48_full](experiments/vessels/curve48_full.py) · [curve48_gap](experiments/vessels/curve48_gap.py) · [curve48_maps](experiments/vessels/curve48_maps.py) · [curve48_masks](experiments/vessels/curve48_masks.py) · [curve48_old](experiments/vessels/curve48_old.py) · [curve48_openings](experiments/vessels/curve48_openings.py) · [curve48_predictions](experiments/vessels/curve48_predictions.py) · [curve48_region](experiments/vessels/curve48_region.py) · [curve48_review](experiments/vessels/curve48_review.py)

### grip

[grip_case](experiments/vessels/grip_case.py) · [grip_controls](experiments/vessels/grip_controls.py) · [grip_full](experiments/vessels/grip_full.py) · [grip_maps](experiments/vessels/grip_maps.py) · [grip_region](experiments/vessels/grip_region.py) · [grip_review](experiments/vessels/grip_review.py)

### handle

[handle_case](experiments/vessels/handle_case.py) · [handle_controls](experiments/vessels/handle_controls.py) · [handle_full](experiments/vessels/handle_full.py) · [handle_maps](experiments/vessels/handle_maps.py) · [handle_region](experiments/vessels/handle_region.py) · [handle_review](experiments/vessels/handle_review.py)

### inner69

[inner69_cases](experiments/vessels/inner69_cases.py) · [inner69_probe](experiments/vessels/inner69_probe.py) · [inner69_report](experiments/vessels/inner69_report.py)

### join45

[join45_case](experiments/vessels/join45_case.py) · [join45_controls](experiments/vessels/join45_controls.py) · [join45_full](experiments/vessels/join45_full.py) · [join45_maps](experiments/vessels/join45_maps.py) · [join45_masks](experiments/vessels/join45_masks.py) · [join45_region](experiments/vessels/join45_region.py) · [join45_review](experiments/vessels/join45_review.py) · [join45_seam](experiments/vessels/join45_seam.py)

### joint70

[joint70_cases](experiments/vessels/joint70_cases.py) · [joint70_replay](experiments/vessels/joint70_replay.py) · [joint70_report](experiments/vessels/joint70_report.py)

### meridian

[meridian_ambiguity](experiments/vessels/meridian_ambiguity.py) · [meridian_cases](experiments/vessels/meridian_cases.py) · [meridian_check](experiments/vessels/meridian_check.py) · [meridian_controls](experiments/vessels/meridian_controls.py) · [meridian_full](experiments/vessels/meridian_full.py) · [meridian_light](experiments/vessels/meridian_light.py) · [meridian_probe](experiments/vessels/meridian_probe.py) · [meridian_report](experiments/vessels/meridian_report.py) · [meridian_trial](experiments/vessels/meridian_trial.py)

### patch46

[patch46_case](experiments/vessels/patch46_case.py) · [patch46_cavity](experiments/vessels/patch46_cavity.py) · [patch46_controls](experiments/vessels/patch46_controls.py) · [patch46_full](experiments/vessels/patch46_full.py) · [patch46_maps](experiments/vessels/patch46_maps.py) · [patch46_masks](experiments/vessels/patch46_masks.py) · [patch46_predictions](experiments/vessels/patch46_predictions.py) · [patch46_region](experiments/vessels/patch46_region.py) · [patch46_review](experiments/vessels/patch46_review.py) · [patch46_sections](experiments/vessels/patch46_sections.py)

### radial66

[radial66_cavity](experiments/vessels/radial66_cavity.py) · [radial66_check](experiments/vessels/radial66_check.py) · [radial66_depth](experiments/vessels/radial66_depth.py) · [radial66_hold](experiments/vessels/radial66_hold.py) · [radial66_report](experiments/vessels/radial66_report.py) · [radial66_trial](experiments/vessels/radial66_trial.py)

### rings68

[rings68_blind](experiments/vessels/rings68_blind.py) · [rings68_cases](experiments/vessels/rings68_cases.py) · [rings68_check](experiments/vessels/rings68_check.py) · [rings68_joint](experiments/vessels/rings68_joint.py) · [rings68_probe](experiments/vessels/rings68_probe.py) · [rings68_relax](experiments/vessels/rings68_relax.py) · [rings68_report](experiments/vessels/rings68_report.py)

### shell

[shell_frames](experiments/vessels/shell_frames.py) · [shell_holdout](experiments/vessels/shell_holdout.py)

### vessel67

[vessel67_blind](experiments/vessels/vessel67_blind.py) · [vessel67_cases](experiments/vessels/vessel67_cases.py) · [vessel67_density](experiments/vessels/vessel67_density.py) · [vessel67_extra](experiments/vessels/vessel67_extra.py) · [vessel67_probe](experiments/vessels/vessel67_probe.py) · [vessel67_report](experiments/vessels/vessel67_report.py) · [vessel67_stress](experiments/vessels/vessel67_stress.py)

### wall

[wall_case](experiments/vessels/wall_case.py) · [wall_full](experiments/vessels/wall_full.py) · [wall_maps](experiments/vessels/wall_maps.py) · [wall_region](experiments/vessels/wall_region.py) · [wall_review](experiments/vessels/wall_review.py)

### well47

[well47_case](experiments/vessels/well47_case.py) · [well47_full](experiments/vessels/well47_full.py) · [well47_light](experiments/vessels/well47_light.py) · [well47_predictions](experiments/vessels/well47_predictions.py) · [well47_review](experiments/vessels/well47_review.py) · [well47_show](experiments/vessels/well47_show.py)


## Chân, nhánh và vùng bị che

### arch

[arch_cases](experiments/occlusion/arch_cases.py) · [arch_color](experiments/occlusion/arch_color.py) · [arch_control](experiments/occlusion/arch_control.py) · [arch_fixture](experiments/occlusion/arch_fixture.py) · [arch_hidden](experiments/occlusion/arch_hidden.py) · [arch_replay](experiments/occlusion/arch_replay.py) · [arch_review](experiments/occlusion/arch_review.py) · [arch_spot](experiments/occlusion/arch_spot.py)

### arms72

[arms72_audit](experiments/occlusion/arms72_audit.py) · [arms72_blind](experiments/occlusion/arms72_blind.py) · [arms72_chime](experiments/occlusion/arms72_chime.py) · [arms72_data](experiments/occlusion/arms72_data.py) · [arms72_detail](experiments/occlusion/arms72_detail.py) · [arms72_facets](experiments/occlusion/arms72_facets.py) · [arms72_fixture](experiments/occlusion/arms72_fixture.py) · [arms72_history](experiments/occlusion/arms72_history.py) · [arms72_link](experiments/occlusion/arms72_link.py) · [arms72_planes](experiments/occlusion/arms72_planes.py) · [arms72_report](experiments/occlusion/arms72_report.py) · [arms72_run](experiments/occlusion/arms72_run.py)

### axis62

[axis62_ablation](experiments/occlusion/axis62_ablation.py) · [axis62_alternatives](experiments/occlusion/axis62_alternatives.py) · [axis62_confirm](experiments/occlusion/axis62_confirm.py) · [axis62_holdout](experiments/occlusion/axis62_holdout.py) · [axis62_mirror](experiments/occlusion/axis62_mirror.py) · [axis62_panel](experiments/occlusion/axis62_panel.py) · [axis62_replay](experiments/occlusion/axis62_replay.py) · [axis62_report](experiments/occlusion/axis62_report.py) · [axis62_run](experiments/occlusion/axis62_run.py) · [axis62_sections](experiments/occlusion/axis62_sections.py) · [axis62_symmetry](experiments/occlusion/axis62_symmetry.py)

### body

[body_build](experiments/occlusion/body_build.py) · [body_caps](experiments/occlusion/body_caps.py) · [body_eval](experiments/occlusion/body_eval.py) · [body_field](experiments/occlusion/body_field.py) · [body_guard](experiments/occlusion/body_guard.py) · [body_join](experiments/occlusion/body_join.py) · [body_lock](experiments/occlusion/body_lock.py) · [body_mirror](experiments/occlusion/body_mirror.py) · [body_polish](experiments/occlusion/body_polish.py) · [body_probe](experiments/occlusion/body_probe.py) · [body_review](experiments/occlusion/body_review.py) · [body_round](experiments/occlusion/body_round.py) · [body_sweep](experiments/occlusion/body_sweep.py) · [body_trial](experiments/occlusion/body_trial.py)

### bridge

[bridge_open](experiments/occlusion/bridge_open.py) · [bridge_probe](experiments/occlusion/bridge_probe.py) · [bridge_trial](experiments/occlusion/bridge_trial.py)

### cross65

[cross65_cases](experiments/occlusion/cross65_cases.py) · [cross65_confirm](experiments/occlusion/cross65_confirm.py) · [cross65_finish](experiments/occlusion/cross65_finish.py) · [cross65_finish_panel](experiments/occlusion/cross65_finish_panel.py) · [cross65_materials](experiments/occlusion/cross65_materials.py) · [cross65_panel](experiments/occlusion/cross65_panel.py) · [cross65_replay](experiments/occlusion/cross65_replay.py) · [cross65_report](experiments/occlusion/cross65_report.py) · [cross65_run](experiments/occlusion/cross65_run.py) · [cross65_sections](experiments/occlusion/cross65_sections.py) · [cross65_stress](experiments/occlusion/cross65_stress.py) · [cross65_sweep](experiments/occlusion/cross65_sweep.py) · [cross65_sweep_panel](experiments/occlusion/cross65_sweep_panel.py)

### cues63

[cues63_candidate](experiments/occlusion/cues63_candidate.py) · [cues63_cases](experiments/occlusion/cues63_cases.py) · [cues63_confirm](experiments/occlusion/cues63_confirm.py) · [cues63_identical](experiments/occlusion/cues63_identical.py) · [cues63_lighting](experiments/occlusion/cues63_lighting.py) · [cues63_panel](experiments/occlusion/cues63_panel.py) · [cues63_probe](experiments/occlusion/cues63_probe.py) · [cues63_profile](experiments/occlusion/cues63_profile.py) · [cues63_profile_test](experiments/occlusion/cues63_profile_test.py) · [cues63_replay](experiments/occlusion/cues63_replay.py) · [cues63_report](experiments/occlusion/cues63_report.py) · [cues63_run](experiments/occlusion/cues63_run.py) · [cues63_sections](experiments/occlusion/cues63_sections.py) · [cues63_stress](experiments/occlusion/cues63_stress.py) · [cues63_trial_panel](experiments/occlusion/cues63_trial_panel.py)

### evidence61

[evidence61_cases](experiments/occlusion/evidence61_cases.py) · [evidence61_fresh](experiments/occlusion/evidence61_fresh.py) · [evidence61_misses](experiments/occlusion/evidence61_misses.py) · [evidence61_native](experiments/occlusion/evidence61_native.py) · [evidence61_orbit](experiments/occlusion/evidence61_orbit.py) · [evidence61_panel](experiments/occlusion/evidence61_panel.py) · [evidence61_report](experiments/occlusion/evidence61_report.py) · [evidence61_run](experiments/occlusion/evidence61_run.py) · [evidence61_sections](experiments/occlusion/evidence61_sections.py) · [evidence61_summary](experiments/occlusion/evidence61_summary.py)

### hidden

[hidden_arc](experiments/occlusion/hidden_arc.py) · [hidden_build](experiments/occlusion/hidden_build.py) · [hidden_challenge](experiments/occlusion/hidden_challenge.py) · [hidden_check](experiments/occlusion/hidden_check.py) · [hidden_fill](experiments/occlusion/hidden_fill.py) · [hidden_gallery](experiments/occlusion/hidden_gallery.py) · [hidden_holdout](experiments/occlusion/hidden_holdout.py) · [hidden_pinned](experiments/occlusion/hidden_pinned.py) · [hidden_protect](experiments/occlusion/hidden_protect.py) · [hidden_protected](experiments/occlusion/hidden_protected.py) · [hidden_review](experiments/occlusion/hidden_review.py) · [hidden_score](experiments/occlusion/hidden_score.py) · [hidden_side](experiments/occlusion/hidden_side.py) · [hidden_trial](experiments/occlusion/hidden_trial.py)

### horse

[horse_slices](experiments/occlusion/horse_slices.py)

### limb

[limb_ambiguity](experiments/occlusion/limb_ambiguity.py) · [limb_controls](experiments/occlusion/limb_controls.py) · [limb_fixture](experiments/occlusion/limb_fixture.py) · [limb_limit](experiments/occlusion/limb_limit.py) · [limb_review](experiments/occlusion/limb_review.py) · [limb_transfer](experiments/occlusion/limb_transfer.py)

### limb58

[limb58_holdout](experiments/occlusion/limb58_holdout.py) · [limb58_native](experiments/occlusion/limb58_native.py) · [limb58_orbit](experiments/occlusion/limb58_orbit.py) · [limb58_panel](experiments/occlusion/limb58_panel.py) · [limb58_report](experiments/occlusion/limb58_report.py) · [limb58_run](experiments/occlusion/limb58_run.py) · [limb58_slices](experiments/occlusion/limb58_slices.py) · [limb58_verify](experiments/occlusion/limb58_verify.py)

### link78

[link78](experiments/occlusion/link78.py) · [link78_archive](experiments/occlusion/link78_archive.py) · [link78_detail](experiments/occlusion/link78_detail.py) · [link78_fair](experiments/occlusion/link78_fair.py) · [link78_panel](experiments/occlusion/link78_panel.py) · [link78_report](experiments/occlusion/link78_report.py) · [link78_run](experiments/occlusion/link78_run.py) · [link78_score](experiments/occlusion/link78_score.py) · [link78_screen](experiments/occlusion/link78_screen.py) · [link78_transfer](experiments/occlusion/link78_transfer.py) · [link78_trial](experiments/occlusion/link78_trial.py)

### part

[part_build](experiments/occlusion/part_build.py) · [part_controls](experiments/occlusion/part_controls.py) · [part_evidence](experiments/occlusion/part_evidence.py) · [part_fit](experiments/occlusion/part_fit.py) · [part_holdout](experiments/occlusion/part_holdout.py) · [part_metrics](experiments/occlusion/part_metrics.py) · [part_nested](experiments/occlusion/part_nested.py) · [part_refine](experiments/occlusion/part_refine.py) · [part_report](experiments/occlusion/part_report.py) · [part_trial](experiments/occlusion/part_trial.py) · [part_unseen](experiments/occlusion/part_unseen.py)

### trace59

[trace59_blind](experiments/occlusion/trace59_blind.py) · [trace59_depth](experiments/occlusion/trace59_depth.py) · [trace59_diagnostic](experiments/occlusion/trace59_diagnostic.py) · [trace59_native](experiments/occlusion/trace59_native.py) · [trace59_orbit](experiments/occlusion/trace59_orbit.py) · [trace59_panel](experiments/occlusion/trace59_panel.py) · [trace59_report](experiments/occlusion/trace59_report.py) · [trace59_run](experiments/occlusion/trace59_run.py) · [trace59_sections](experiments/occlusion/trace59_sections.py)

### trace60

[trace60_counterfactual](experiments/occlusion/trace60_counterfactual.py) · [trace60_native](experiments/occlusion/trace60_native.py) · [trace60_orbit](experiments/occlusion/trace60_orbit.py) · [trace60_panel](experiments/occlusion/trace60_panel.py) · [trace60_report](experiments/occlusion/trace60_report.py) · [trace60_run](experiments/occlusion/trace60_run.py) · [trace60_sections](experiments/occlusion/trace60_sections.py) · [trace60_unseen](experiments/occlusion/trace60_unseen.py)

### track

[track_cases](experiments/occlusion/track_cases.py) · [track_compare](experiments/occlusion/track_compare.py) · [track_controls](experiments/occlusion/track_controls.py) · [track_holdout](experiments/occlusion/track_holdout.py) · [track_pairing](experiments/occlusion/track_pairing.py) · [track_parity](experiments/occlusion/track_parity.py) · [track_peak_check](experiments/occlusion/track_peak_check.py) · [track_rotated_slices](experiments/occlusion/track_rotated_slices.py) · [track_slices](experiments/occlusion/track_slices.py)

### under

[under_ambiguity](experiments/occlusion/under_ambiguity.py) · [under_box](experiments/occlusion/under_box.py) · [under_build](experiments/occlusion/under_build.py) · [under_compare](experiments/occlusion/under_compare.py) · [under_eval](experiments/occlusion/under_eval.py) · [under_fair](experiments/occlusion/under_fair.py) · [under_hidden](experiments/occlusion/under_hidden.py) · [under_holdout](experiments/occlusion/under_holdout.py) · [under_lift](experiments/occlusion/under_lift.py) · [under_light](experiments/occlusion/under_light.py) · [under_predict](experiments/occlusion/under_predict.py) · [under_profile](experiments/occlusion/under_profile.py) · [under_reflect](experiments/occlusion/under_reflect.py) · [under_relax](experiments/occlusion/under_relax.py) · [under_replay](experiments/occlusion/under_replay.py) · [under_review](experiments/occlusion/under_review.py) · [under_run](experiments/occlusion/under_run.py) · [under_screen](experiments/occlusion/under_screen.py) · [under_seam](experiments/occlusion/under_seam.py) · [under_select](experiments/occlusion/under_select.py) · [under_solid](experiments/occlusion/under_solid.py) · [under_trial](experiments/occlusion/under_trial.py)


## Mặt phẳng, cạnh và vách ngăn

### band

[band_cabinet](experiments/panels/band_cabinet.py) · [band_compare](experiments/panels/band_compare.py) · [band_delta](experiments/panels/band_delta.py) · [band_depth](experiments/panels/band_depth.py) · [band_folds](experiments/panels/band_folds.py) · [band_local](experiments/panels/band_local.py) · [band_probe](experiments/panels/band_probe.py) · [band_project](experiments/panels/band_project.py) · [band_residual](experiments/panels/band_residual.py) · [band_unseen](experiments/panels/band_unseen.py)

### caps52

[caps52_cases](experiments/panels/caps52_cases.py) · [caps52_normals](experiments/panels/caps52_normals.py) · [caps52_oracle](experiments/panels/caps52_oracle.py) · [caps52_panel](experiments/panels/caps52_panel.py) · [caps52_profiles](experiments/panels/caps52_profiles.py) · [caps52_review](experiments/panels/caps52_review.py) · [caps52_run](experiments/panels/caps52_run.py) · [caps52_witness](experiments/panels/caps52_witness.py)

### edge

[edge_controls](experiments/panels/edge_controls.py) · [edge_exposure](experiments/panels/edge_exposure.py) · [edge_force](experiments/panels/edge_force.py) · [edge_otter](experiments/panels/edge_otter.py) · [edge_parts](experiments/panels/edge_parts.py) · [edge_select](experiments/panels/edge_select.py)

### edge49

[edge49_batch](experiments/panels/edge49_batch.py) · [edge49_case](experiments/panels/edge49_case.py) · [edge49_full](experiments/panels/edge49_full.py) · [edge49_maps](experiments/panels/edge49_maps.py) · [edge49_profiles](experiments/panels/edge49_profiles.py) · [edge49_review](experiments/panels/edge49_review.py)

### fillet53

[fillet53_blind](experiments/panels/fillet53_blind.py) · [fillet53_cases](experiments/panels/fillet53_cases.py) · [fillet53_fresh](experiments/panels/fillet53_fresh.py) · [fillet53_inverse](experiments/panels/fillet53_inverse.py) · [fillet53_local](experiments/panels/fillet53_local.py) · [fillet53_maps](experiments/panels/fillet53_maps.py) · [fillet53_panel](experiments/panels/fillet53_panel.py) · [fillet53_profiles](experiments/panels/fillet53_profiles.py) · [fillet53_retry](experiments/panels/fillet53_retry.py) · [fillet53_review](experiments/panels/fillet53_review.py) · [fillet53_run](experiments/panels/fillet53_run.py) · [fillet53_stress](experiments/panels/fillet53_stress.py)

### frame88

[frame88](experiments/panels/frame88.py) · [frame88_cases](experiments/panels/frame88_cases.py) · [frame88_local](experiments/panels/frame88_local.py) · [frame88_report](experiments/panels/frame88_report.py) · [frame88_validation](experiments/panels/frame88_validation.py) · [frame88_views](experiments/panels/frame88_views.py)

### keys51

[keys51_ambiguity](experiments/panels/keys51_ambiguity.py) · [keys51_cases](experiments/panels/keys51_cases.py) · [keys51_hold](experiments/panels/keys51_hold.py) · [keys51_panel](experiments/panels/keys51_panel.py) · [keys51_profiles](experiments/panels/keys51_profiles.py) · [keys51_review](experiments/panels/keys51_review.py) · [keys51_run](experiments/panels/keys51_run.py)

### line

[line_filter](experiments/panels/line_filter.py) · [line_probe](experiments/panels/line_probe.py)

### match76

[match76](experiments/panels/match76.py) · [match76_color](experiments/panels/match76_color.py) · [match76_extra](experiments/panels/match76_extra.py) · [match76_fresh](experiments/panels/match76_fresh.py) · [match76_report](experiments/panels/match76_report.py) · [match76_score](experiments/panels/match76_score.py) · [match76_screen](experiments/panels/match76_screen.py) · [match76_unseen](experiments/panels/match76_unseen.py)

### nested

[nested](experiments/panels/nested.py) · [nested_audit](experiments/panels/nested_audit.py)

### parallax85

[parallax85](experiments/panels/parallax85.py) · [parallax85_blend](experiments/panels/parallax85_blend.py) · [parallax85_blind](experiments/panels/parallax85_blind.py) · [parallax85_ellipse](experiments/panels/parallax85_ellipse.py) · [parallax85_external](experiments/panels/parallax85_external.py) · [parallax85_ink](experiments/panels/parallax85_ink.py) · [parallax85_local](experiments/panels/parallax85_local.py) · [parallax85_prior](experiments/panels/parallax85_prior.py) · [parallax85_report](experiments/panels/parallax85_report.py) · [parallax85_scores](experiments/panels/parallax85_scores.py) · [parallax85_screen](experiments/panels/parallax85_screen.py) · [parallax85_stress](experiments/panels/parallax85_stress.py) · [parallax85_turn](experiments/panels/parallax85_turn.py)

### plane

[plane_batch](experiments/panels/plane_batch.py) · [plane_build](experiments/panels/plane_build.py) · [plane_controls](experiments/panels/plane_controls.py) · [plane_cut](experiments/panels/plane_cut.py) · [plane_eval](experiments/panels/plane_eval.py) · [plane_fit](experiments/panels/plane_fit.py) · [plane_fresh](experiments/panels/plane_fresh.py) · [plane_mirror](experiments/panels/plane_mirror.py) · [plane_pack](experiments/panels/plane_pack.py) · [plane_pocket](experiments/panels/plane_pocket.py) · [plane_polish](experiments/panels/plane_polish.py) · [plane_preflight](experiments/panels/plane_preflight.py) · [plane_probe](experiments/panels/plane_probe.py) · [plane_review](experiments/panels/plane_review.py) · [plane_section](experiments/panels/plane_section.py) · [plane_select](experiments/panels/plane_select.py) · [plane_trial](experiments/panels/plane_trial.py)

### plane89

[plane89](experiments/panels/plane89.py) · [plane89_cases](experiments/panels/plane89_cases.py) · [plane89_holdout](experiments/panels/plane89_holdout.py) · [plane89_summary](experiments/panels/plane89_summary.py)

### planes73

[planes73_ambiguity](experiments/panels/planes73_ambiguity.py) · [planes73_bevel](experiments/panels/planes73_bevel.py) · [planes73_blind](experiments/panels/planes73_blind.py) · [planes73_cases](experiments/panels/planes73_cases.py) · [planes73_metrics](experiments/panels/planes73_metrics.py) · [planes73_probe](experiments/panels/planes73_probe.py) · [planes73_profile](experiments/panels/planes73_profile.py) · [planes73_relief](experiments/panels/planes73_relief.py) · [planes73_report](experiments/panels/planes73_report.py) · [planes73_screen](experiments/panels/planes73_screen.py) · [planes73_shadow](experiments/panels/planes73_shadow.py) · [planes73_stress](experiments/panels/planes73_stress.py) · [planes73_test](experiments/panels/planes73_test.py) · [planes73_transfer](experiments/panels/planes73_transfer.py) · [planes73_trial](experiments/panels/planes73_trial.py) · [planes73_verify](experiments/panels/planes73_verify.py)

### rib54

[rib54_atlas](experiments/panels/rib54_atlas.py) · [rib54_cases](experiments/panels/rib54_cases.py) · [rib54_fresh](experiments/panels/rib54_fresh.py) · [rib54_inputs](experiments/panels/rib54_inputs.py) · [rib54_joint](experiments/panels/rib54_joint.py) · [rib54_local](experiments/panels/rib54_local.py) · [rib54_maps](experiments/panels/rib54_maps.py) · [rib54_normals](experiments/panels/rib54_normals.py) · [rib54_orbit](experiments/panels/rib54_orbit.py) · [rib54_panel](experiments/panels/rib54_panel.py) · [rib54_planar](experiments/panels/rib54_planar.py) · [rib54_profiles](experiments/panels/rib54_profiles.py) · [rib54_review](experiments/panels/rib54_review.py) · [rib54_run](experiments/panels/rib54_run.py) · [rib54_shadows](experiments/panels/rib54_shadows.py) · [rib54_trial_panel](experiments/panels/rib54_trial_panel.py)

### sections

[sections_build](experiments/panels/sections_build.py) · [sections_controls](experiments/panels/sections_controls.py)

### sections75

[sections75](experiments/panels/sections75.py) · [sections75_metrics](experiments/panels/sections75_metrics.py) · [sections75_report](experiments/panels/sections75_report.py) · [sections75_screen](experiments/panels/sections75_screen.py) · [sections75_try](experiments/panels/sections75_try.py)

### sections86

[sections86](experiments/panels/sections86.py) · [sections86_cases](experiments/panels/sections86_cases.py) · [sections86_local](experiments/panels/sections86_local.py) · [sections86_report](experiments/panels/sections86_report.py) · [sections86_screen](experiments/panels/sections86_screen.py)


## Đường cong, vòng và khối tròn

### curve

[curve_adjust](experiments/curves/curve_adjust.py) · [curve_build](experiments/curves/curve_build.py) · [curve_check](experiments/curves/curve_check.py) · [curve_controls](experiments/curves/curve_controls.py) · [curve_detect](experiments/curves/curve_detect.py) · [curve_eval](experiments/curves/curve_eval.py) · [curve_fit](experiments/curves/curve_fit.py) · [curve_negative](experiments/curves/curve_negative.py) · [curve_polish](experiments/curves/curve_polish.py) · [curve_refine](experiments/curves/curve_refine.py) · [curve_report](experiments/curves/curve_report.py) · [curve_restart](experiments/curves/curve_restart.py) · [curve_search](experiments/curves/curve_search.py) · [curve_smooth](experiments/curves/curve_smooth.py) · [curve_trial](experiments/curves/curve_trial.py) · [curve_validate](experiments/curves/curve_validate.py)

### hermite

[hermite_cases](experiments/curves/hermite_cases.py) · [hermite_color](experiments/curves/hermite_color.py) · [hermite_edge](experiments/curves/hermite_edge.py) · [hermite_external](experiments/curves/hermite_external.py) · [hermite_gallery](experiments/curves/hermite_gallery.py) · [hermite_masks](experiments/curves/hermite_masks.py) · [hermite_register](experiments/curves/hermite_register.py) · [hermite_replay](experiments/curves/hermite_replay.py) · [hermite_review](experiments/curves/hermite_review.py) · [hermite_shift](experiments/curves/hermite_shift.py) · [hermite_spot](experiments/curves/hermite_spot.py) · [hermite_summary](experiments/curves/hermite_summary.py)

### round87

[round87](experiments/curves/round87.py) · [round87_angles](experiments/curves/round87_angles.py) · [round87_blind](experiments/curves/round87_blind.py) · [round87_cases](experiments/curves/round87_cases.py) · [round87_local](experiments/curves/round87_local.py) · [round87_report](experiments/curves/round87_report.py) · [round87_validation](experiments/curves/round87_validation.py)

### slit

[slit_aa](experiments/curves/slit_aa.py) · [slit_board](experiments/curves/slit_board.py) · [slit_cases](experiments/curves/slit_cases.py) · [slit_clay](experiments/curves/slit_clay.py) · [slit_geometry](experiments/curves/slit_geometry.py) · [slit_parallel](experiments/curves/slit_parallel.py) · [slit_retry](experiments/curves/slit_retry.py) · [slit_review](experiments/curves/slit_review.py) · [slit_sign](experiments/curves/slit_sign.py) · [slit_trial](experiments/curves/slit_trial.py) · [slit_validate](experiments/curves/slit_validate.py) · [slit_width](experiments/curves/slit_width.py)

### solid80

[solid80](experiments/curves/solid80.py) · [solid80_apply](experiments/curves/solid80_apply.py) · [solid80_archive](experiments/curves/solid80_archive.py) · [solid80_cases](experiments/curves/solid80_cases.py) · [solid80_debug](experiments/curves/solid80_debug.py) · [solid80_extra](experiments/curves/solid80_extra.py) · [solid80_hold](experiments/curves/solid80_hold.py) · [solid80_join](experiments/curves/solid80_join.py) · [solid80_last](experiments/curves/solid80_last.py) · [solid80_new](experiments/curves/solid80_new.py) · [solid80_previous](experiments/curves/solid80_previous.py) · [solid80_refit](experiments/curves/solid80_refit.py) · [solid80_reject](experiments/curves/solid80_reject.py) · [solid80_render](experiments/curves/solid80_render.py) · [solid80_review](experiments/curves/solid80_review.py) · [solid80_run](experiments/curves/solid80_run.py) · [solid80_score](experiments/curves/solid80_score.py) · [solid80_shelf](experiments/curves/solid80_shelf.py) · [solid80_trial](experiments/curves/solid80_trial.py)

### sweep

[sweep_cases](experiments/curves/sweep_cases.py) · [sweep_compare](experiments/curves/sweep_compare.py) · [sweep_controls](experiments/curves/sweep_controls.py) · [sweep_probe](experiments/curves/sweep_probe.py) · [sweep_sections](experiments/curves/sweep_sections.py)

### sweep79

[sweep79](experiments/curves/sweep79.py) · [sweep79_archive](experiments/curves/sweep79_archive.py) · [sweep79_blind](experiments/curves/sweep79_blind.py) · [sweep79_cases](experiments/curves/sweep79_cases.py) · [sweep79_check](experiments/curves/sweep79_check.py) · [sweep79_counts](experiments/curves/sweep79_counts.py) · [sweep79_feet](experiments/curves/sweep79_feet.py) · [sweep79_final](experiments/curves/sweep79_final.py) · [sweep79_fresh](experiments/curves/sweep79_fresh.py) · [sweep79_line](experiments/curves/sweep79_line.py) · [sweep79_pairs](experiments/curves/sweep79_pairs.py) · [sweep79_probe](experiments/curves/sweep79_probe.py) · [sweep79_replay](experiments/curves/sweep79_replay.py) · [sweep79_report](experiments/curves/sweep79_report.py) · [sweep79_run](experiments/curves/sweep79_run.py) · [sweep79_score](experiments/curves/sweep79_score.py) · [sweep79_ship](experiments/curves/sweep79_ship.py) · [sweep79_trial](experiments/curves/sweep79_trial.py) · [sweep79_verify](experiments/curves/sweep79_verify.py) · [sweep79_warp](experiments/curves/sweep79_warp.py)

### tube

[tube_break](experiments/curves/tube_break.py) · [tube_cases](experiments/curves/tube_cases.py) · [tube_diag](experiments/curves/tube_diag.py) · [tube_gaps](experiments/curves/tube_gaps.py) · [tube_holdout](experiments/curves/tube_holdout.py) · [tube_light](experiments/curves/tube_light.py) · [tube_pair](experiments/curves/tube_pair.py) · [tube_polish](experiments/curves/tube_polish.py) · [tube_residual](experiments/curves/tube_residual.py) · [tube_review](experiments/curves/tube_review.py) · [tube_trial](experiments/curves/tube_trial.py)


## Lưới, tối ưu và sửa hình học

### fair

[fair_alt](experiments/mesh/fair_alt.py) · [fair_build](experiments/mesh/fair_build.py) · [fair_cases](experiments/mesh/fair_cases.py) · [fair_dip](experiments/mesh/fair_dip.py) · [fair_energy](experiments/mesh/fair_energy.py) · [fair_freeze](experiments/mesh/fair_freeze.py) · [fair_probe](experiments/mesh/fair_probe.py) · [fair_residual](experiments/mesh/fair_residual.py) · [fair_review](experiments/mesh/fair_review.py) · [fair_support](experiments/mesh/fair_support.py) · [fair_width](experiments/mesh/fair_width.py)

### fair44

[fair44_case](experiments/mesh/fair44_case.py) · [fair44_controls](experiments/mesh/fair44_controls.py) · [fair44_full](experiments/mesh/fair44_full.py) · [fair44_maps](experiments/mesh/fair44_maps.py) · [fair44_masks](experiments/mesh/fair44_masks.py) · [fair44_region](experiments/mesh/fair44_region.py) · [fair44_review](experiments/mesh/fair44_review.py) · [fair44_seam](experiments/mesh/fair44_seam.py)

### filter

[filter_build](experiments/mesh/filter_build.py) · [filter_controls](experiments/mesh/filter_controls.py) · [filter_join](experiments/mesh/filter_join.py) · [filter_link](experiments/mesh/filter_link.py) · [filter_lock](experiments/mesh/filter_lock.py) · [filter_negative](experiments/mesh/filter_negative.py) · [filter_normal](experiments/mesh/filter_normal.py) · [filter_probe](experiments/mesh/filter_probe.py) · [filter_review](experiments/mesh/filter_review.py) · [filter_search](experiments/mesh/filter_search.py) · [filter_seed](experiments/mesh/filter_seed.py) · [filter_settle](experiments/mesh/filter_settle.py) · [filter_trace](experiments/mesh/filter_trace.py) · [filter_trial](experiments/mesh/filter_trial.py)

### freeform

[freeform](experiments/mesh/freeform.py) · [freeform_controls](experiments/mesh/freeform_controls.py) · [freeform_gate](experiments/mesh/freeform_gate.py) · [freeform_polish](experiments/mesh/freeform_polish.py) · [freeform_probe](experiments/mesh/freeform_probe.py) · [freeform_rebuild](experiments/mesh/freeform_rebuild.py) · [freeform_review](experiments/mesh/freeform_review.py) · [freeform_summary](experiments/mesh/freeform_summary.py) · [freeform_worst](experiments/mesh/freeform_worst.py)

### inner

[inner_blind](experiments/mesh/inner_blind.py) · [inner_build](experiments/mesh/inner_build.py) · [inner_bump](experiments/mesh/inner_bump.py) · [inner_frames](experiments/mesh/inner_frames.py) · [inner_normals](experiments/mesh/inner_normals.py) · [inner_release](experiments/mesh/inner_release.py) · [inner_report](experiments/mesh/inner_report.py) · [inner_rollback](experiments/mesh/inner_rollback.py)

### island

[island_trial](experiments/mesh/island_trial.py)

### islands

[islands](experiments/mesh/islands.py)

### lod

[lod_audit](experiments/mesh/lod_audit.py) · [lod_fine](experiments/mesh/lod_fine.py) · [lod_repair](experiments/mesh/lod_repair.py) · [lod_review](experiments/mesh/lod_review.py) · [lod_shift](experiments/mesh/lod_shift.py) · [lod_surface](experiments/mesh/lod_surface.py) · [lod_verify](experiments/mesh/lod_verify.py)

### organic

[organic_closed](experiments/mesh/organic_closed.py) · [organic_data](experiments/mesh/organic_data.py) · [organic_edge](experiments/mesh/organic_edge.py) · [organic_guard](experiments/mesh/organic_guard.py) · [organic_pack](experiments/mesh/organic_pack.py) · [organic_probe](experiments/mesh/organic_probe.py) · [organic_review](experiments/mesh/organic_review.py) · [organic_scan](experiments/mesh/organic_scan.py) · [organic_transfer](experiments/mesh/organic_transfer.py)

### patch

[patch_controls](experiments/mesh/patch_controls.py) · [patch_full](experiments/mesh/patch_full.py) · [patch_maps](experiments/mesh/patch_maps.py) · [patch_review](experiments/mesh/patch_review.py) · [patch_stress](experiments/mesh/patch_stress.py)

### polish

[polish_clay](experiments/mesh/polish_clay.py)

### robust

[robust_controls](experiments/mesh/robust_controls.py) · [robust_full](experiments/mesh/robust_full.py) · [robust_maps](experiments/mesh/robust_maps.py) · [robust_review](experiments/mesh/robust_review.py)

### surface

[surface_audit](experiments/mesh/surface_audit.py)

### topo

[topo_batch](experiments/mesh/topo_batch.py) · [topo_ears](experiments/mesh/topo_ears.py) · [topo_local](experiments/mesh/topo_local.py) · [topo_probe](experiments/mesh/topo_probe.py) · [topo_restore](experiments/mesh/topo_restore.py) · [topo_sections](experiments/mesh/topo_sections.py) · [topo_try](experiments/mesh/topo_try.py)
