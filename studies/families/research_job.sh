#!/bin/bash
source "$(dirname "$0")/env.sh"
"$PY" -Bu "$p/research_supervisor.py" "$1"
case "$1" in
 254|255) program=access_dispatch.py ;;
 384) export ICRL_SSH_SOCKET="$HOME/.icrl-connection/a6000"; program=room_support_384.py ;;
 389) program=bar_risk_389.py ;;
 388) export ICRL_SSH_SOCKET="$HOME/.icrl-connection/a6000"; program=bar_profile_388.py ;;
 387) export ICRL_SSH_SOCKET="$HOME/.icrl-connection/a6000"; program=bar_exposure_387.py ;;
 386) export ICRL_SSH_SOCKET="$HOME/.icrl-connection/a6000"; program=bar_scale_386.py ;;
 385) export ICRL_SSH_SOCKET="$HOME/.icrl-connection/a6000"; program=bar_guided_385.py ;;
 383) program=alchemy_representative_383.py ;;
 382) program=alchemy_older_382.py ;;
 381) program=room_adjacent_381.py ;;
 380) program=room_escape_380.py ;;
 379) program=bar_height_379.py ;;
 378) program=alchemy_rank.py ;;
 377) program=alchemy_vote.py ;;
 376) program=alchemy_transfer.py ;;
 375) program=alchemy_color.py ;;
 374) program=alchemy_null.py ;;
 373) program=alchemy_replan.py ;;
 372) program=alchemy_persistence.py ;;
 371) program=room_radius.py ;;
 370) program=room_fork.py ;;
 369) program=room_axis.py ;;
 368) program=room_redraw.py ;;
 367) program=room_novelty.py ;;
 366) program=bar_candidates.py ;;
 365) program=bar_fusion.py ;;
 364) program=bar_timing.py ;;
 363) program=bar_commands.py ;;
 362) program=alchemy_mass.py ;;
 361) program=alchemy_rank.py ;;
 360) program=alchemy_public_ties.py ;;
 359) program=alchemy_ties.py ;;
 358) program=alchemy_lookahead.py ;;
 357) program=room_direction.py ;;
 356) program=room_frontier.py ;;
 355) program=room_exclusion.py ;;
 354) program=room_temporal.py ;;
 353) program=room_persistence.py ;;
 352) program=room_handoff.py ;;
 351) program=room_location.py ;;
 350) program=alchemy_reveal.py ;;
 349) program=alchemy_refresh.py ;;
 348) program=alchemy_continuity.py ;;
 347) program=alchemy_variation.py ;;
 346) program=alchemy_scarcity.py ;;
 345) program=alchemy_selection.py ;;
 344) program=alchemy_signal.py ;;
 343) program=alchemy_routing.py ;;
 342) program=alchemy_recovery.py ;;
 341) program=alchemy_fullset.py ;;
 340) program=room_transfer.py ;;
 339) program=room_restore.py ;;
 338) program=room_crossseed.py ;;
 337) program=room_access.py ;;
 336) program=room_feedback.py ;;
 335) program=room_bridge.py ;;
 334) program=room_exposure.py ;;
 333) program=room_paths.py ;;
 332) program=room_twins.py ;;
 331) program=room_centroid.py ;;
 330) program=room_repair.py ;;
 329)
   program=room_phase.py
   "$PY" -Bu "$repo/research/evidence/20261222_program/stage_329.py" >> "$res/logs/E329-controls.log" 2>&1
   ;;
 328) program=suffix_control.py ;;
 327) program=supported_goal.py ;;
 326) program=original_maps.py ;;
 325) program=matched_options.py ;;
 324) program=room_spread.py ;;
 323) program=public_options.py ;;
 322) program=hazard_options.py ;;
 321) program=hazard_path.py ;;
 320) program=bar_detail.py ;;
 319) program=bar_assign.py ;;
 318) program=bar_free.py ;;
 317) program=bar_branch.py ;;
 316) program=bar_probe.py ;;
 315) program=bar_pool.py ;;
 314) program=bar_mask.py ;;
 313) program=bar_frame.py ;;
 312) program=bar_reset.py ;;
 311) program=bar_cross.py ;;
 310) program=reach_memory.py ;;
 309) program=reach_prior.py ;;
 308) program=reach_reveal.py ;;
 307) program=reach_geometry.py ;;
 306) program=bar_matched.py ;;
 305) program=bar_range.py ;;
 304) program=bar_twins.py ;;
 303) program=bar_new.py ;;
 302) program=bar_matching.py ;;
 301) program=bar_job.py ;;
 300) program=alchemy_nested.py ;;
 298) program=alchemy_consistency.py ;;
 297) program=alchemy_adaptive.py ;;
 296) program=alchemy_bound.py ;;
 295) program=alchemy_direction.py ;;
 294) program=alchemy_twins.py ;;
 292) program=alchemy_feedback.py ;;
 291) program=alchemy_choice.py ;;
 290) program=paired_residual.py ;;
 289) program=residual_action.py ;;
 287) program=channel_memory.py ;;
 286) program=key_search.py ;;
 285) program=delayed_reward.py ;;
 284) program=collector_training.py ;;
 283) program=shared_failures.py ;;
 282) program=collector_pair.py ;;
 281) program=archive_transfer.py ;;
 280) program=loss_rank.py ;;
 279) program=fm_factor.py ;;
 278) program=training_hit.py ;;
 277) program=center_cross.py ;;
 276) program=darkpoint_center.py ;;
 275) program=update_bridge.py ;;
 274) program=route_conditional_shape.py ;;
 273) program=route_first_response.py ;;
 272) program=door_response_rank.py ;;
 271) program=door_noise.py ;;
 270) program=door_controls.py ;;
 269) program=door_spatial.py ;;
 267) program=door_response.py ;;
 262) program=door_scout.py ;;
 260) program=door_pairing.py ;;
 258) program=door_generalization.py ;;
 256) program=door_observed.py ;;
 *) exit 64 ;;
esac
if [[ "$1" -ge 354 ]]; then "$PY" -Bu "$p/research_supervisor.py" "$1" "$program"; fi
[[ ! -f "$repo/research/PAUSE_AUTONOMY" ]] || exit 8
if [[ "$1" == 256 || "$1" == 258 || "$1" == 260 || "$1" == 262 || "$1" == 267 || "$1" == 269 || "$1" == 270 || "$1" == 271 || "$1" == 272 || "$1" == 273 || "$1" == 274 || "$1" == 275 || "$1" == 276 || "$1" == 277 || "$1" == 278 || "$1" == 279 || "$1" == 280 || "$1" == 281 || "$1" == 282 || "$1" == 283 || "$1" == 284 || "$1" == 285 || "$1" == 286 || "$1" == 287 || "$1" == 289 || "$1" == 290 || "$1" == 291 || "$1" == 292 || "$1" == 294 || "$1" == 295 || "$1" == 296 || "$1" == 297 || "$1" == 298 || "$1" == 300 || "$1" == 301 || "$1" == 302 || "$1" == 303 || "$1" == 304 || "$1" == 305 || "$1" == 306 || "$1" == 307 || "$1" == 308 || "$1" == 309 || "$1" == 310 || "$1" == 311 || "$1" == 312 || "$1" == 313 || "$1" == 314 || "$1" == 315 || "$1" == 316 || "$1" == 317 || "$1" == 318 || "$1" == 319 || "$1" == 320 || "$1" == 321 || "$1" == 322 || "$1" == 323 || "$1" == 324 || "$1" == 325 || "$1" == 326 || "$1" == 327 || "$1" == 328 || "$1" == 329 || "$1" == 330 || "$1" == 331 || "$1" == 332 || "$1" == 333 || "$1" == 334 || "$1" == 335 || "$1" == 336 || "$1" == 337 || "$1" == 338 || "$1" == 339 || "$1" == 340 || "$1" == 341 || "$1" == 342 || "$1" == 343 || "$1" == 344 || "$1" == 345 || "$1" == 346 || "$1" == 347 || "$1" == 348 || "$1" == 349 || "$1" == 350 || "$1" == 351 || "$1" == 352 || "$1" == 353 || "$1" == 354 || "$1" == 355 || "$1" == 356 || "$1" == 357 || "$1" == 358 || "$1" == 359 || "$1" == 360 || "$1" == 361 || "$1" == 362 || "$1" == 363 || "$1" == 364 || "$1" == 365 || "$1" == 366 || "$1" == 367 || "$1" == 368 || "$1" == 369 || "$1" == 370 || "$1" == 371 || "$1" == 372 || "$1" == 373 || "$1" == 374 || "$1" == 375 || "$1" == 376 || "$1" == 377 || "$1" == 378 || "$1" == 379 || "$1" == 380 || "$1" == 381 || "$1" == 382 || "$1" == 383 || "$1" == 384 || "$1" == 385 || "$1" == 386 || "$1" == 387 || "$1" == 388 || "$1" == 389 ]]; then
 if [[ ! -f "$res/chat/main-review/E$1.json" && ! -f "$res/reports/E$1.md" ]]; then "$PY" "$p/main_review_watch.py" enroll "E$1" "$$"; fi
 exec "$PY" -Bu "$p/$program" pipeline >> "$res/logs/E$1-pipeline.log" 2>&1
fi
exec "$PY" -u "$p/$program" "$1" >> "$res/logs/E$1-pipeline.log" 2>&1
