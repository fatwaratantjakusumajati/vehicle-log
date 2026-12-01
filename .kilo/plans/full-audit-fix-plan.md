# Full Audit Fix Plan — plate-det

## Overview
Fix all 38 issues identified in the codebase scan across 5 categories. Organized into 6 phases by dependency and impact.

---

## Phase 1: Core Vehicle Classification (Foundation)

### 1.1 Fix `PICKUP_LABEL` default and distinct labeling
**Files:** `aw.py:1112`, `aw.py:1128-1136`
- Change `PICKUP_LABEL` default from `"Truk"` to `"Pickup"`
- Modify `_jenis_label` to return `"Pickup"` when `vehicle.get("is_pickup")` regardless of `vehicle_label` config
- Add explicit `"Pickup"` label in cam1 payload (`cam1.py:2378`)

### 1.2 Enable pickup marking for cam1
**File:** `aw.py:1139-1149`
- Remove `config.get("vehicle_label")` early return in `_maybe_mark_pickup`
- Allow pickup marking when `vehicle_label` is set (cam1)
- Keep `voted_cls == 2` requirement but log when skipped

### 1.3 Fix `_cargo_model_has_reject` to check all reject classes
**File:** `aw.py:1116-1125`
```python
def _cargo_model_has_reject():
    classes = {str(c) for c in b["model"].classes_}
    return any(c in classes for c in ("bukan_truk", "forklift", "tertutup"))
```

### 1.4 Fix cargo detection call sites to use `_is_cargo_class`
**Files:** `aw.py:4108, 4264, 4414`
- Replace `_is_truck_class(voted_cls, config)` → `_is_cargo_class(voted_cls, config)`
- Same for `final_cls` at lines 4264, 4414
- This enables cargo detection for pickups (cls 2) in cam1

### 1.5 Add class stability for {2,7} transitions
**File:** `aw.py:499-506` (`_weighted_cls`)
- Require 2+ consecutive frames with same max-weight class before switching
- Add hysteresis: don't flip if weight difference < 0.15

### 1.6 Fix cam1 session class initialization and updates
**Files:** `cam1.py:1871, 3059-3065`
- Initialize `s.cls = None` instead of 7
- Update `s.cls` on merged detections too (remove skip at 3054-3056)
- Use voted class for `s.cls` when `cls_vote` enabled

---

## Phase 2: Cargo Detection Pipeline (Core Logic)

### 2.1 Make closed-box gate vehicle-type aware
**File:** `aw.py:895-987` (`best_cargo_detection`)
- Add `is_pickup = vehicle.get("is_pickup", False)` at function start
- Skip box gate when `is_pickup`:
```python
skip_box_gate = is_pickup
...
if CARGO_BOX_GATE_ENABLED and not skip_box_gate:
    _is_box_c, _ = _looks_like_closed_box(item["crop"])
    ...
```

### 2.2 Make `is_box_body` reversible
**Files:** `aw.py:844-851`, `aw.py:973-987`, `activity_estimator.py:272-274, 537-538`
- Track `box_body_hits` and `non_box_hits` separately
- Clear `is_box_body` when `non_box_hits >= NON_BOX_CLEAR_HITS` (new config, default 5)
- Add decay: `box_body_hits = max(0, box_body_hits - 1)` on non-box crop
- Never return UNKNOWN immediately if `is_box_body` — let downstream logic decide

### 2.3 Improve `_looks_like_closed_box` for pickup beds
**File:** `aw.py:1259-1315`
- Add `is_pickup` parameter (pass from caller)
- For pickups: use different thresholds (higher variance tolerance for open bed)
- Check for tonneau cover: if `hue_diff < 10 and sat_diff < 20` AND bed region has uniform color → likely covered, treat as box
- Return metrics with `vehicle_type` hint for debugging

### 2.4 Fix box gate not overriding ML classifier
**File:** `aw.py:1168-1192` (`detect_cargo_status`)
- Change box gate from hard return to soft signal:
```python
if CARGO_BOX_GATE_ENABLED:
    _is_box, _box_metrics = _looks_like_closed_box(truck_crop)
    if _is_box:
        # Don't return UNKNOWN — let ML decide, but pass box flag
        _box_flag = True
...
ml_result = cargo_classifier.predict(_crop_for_ml)
if ml_result is not None:
    status, confidence = ml_result
    if _box_flag and status == CARGO_LOADED:
        # Box-like but ML says loaded → trust ML (could be covered bed with cargo)
        return status, confidence * 0.8  # slight penalty
    return status, confidence
```

### 2.5 Fix rule-based fallback when ML rejected
**File:** `aw.py:1189-1190`
- When ML available but returns `None`, fall back to rule-based instead of UNKNOWN
- Add config `CARGO_ML_REJECT_FALLBACK = True`

### 2.6 Fix `fk` calculation mixing units
**File:** `activity_estimator.py:504`
```python
fk_seconds = st.get("fk_seconds", 0.0)
orange_skipped = st.get("orange_skipped", 0)
# Convert orange_skipped to estimated seconds (assume ~0.5s per crop at 4fps)
fk = max(fk_seconds, orange_skipped * 0.5)
```

### 2.7 Add vehicle-type-specific thresholds for rule-based detection
**File:** `aw.py:1349-1410` (`_detect_cargo_status_rule_based`)
- Accept `is_pickup` parameter
- For pickups: lower `vivid_ratio` threshold (0.25 vs 0.35), adjust texture thresholds for smaller bed
- Add config: `CARGO_PICKUP_THRESHOLDS = {...}`

### 2.8 Fix aspect ratio gate for pickups
**File:** `aw.py:2501-2522`
- For pickups (`vehicle.get("is_pickup")`): use relaxed aspect ratio (3.0) immediately
- Don't wait for `CARGO_ASPECT_RELAX_SECONDS` for known pickups

---

## Phase 3: Stage Activity Logic (cam1.py)

### 3.1 Distinguish STAGE_ACT from UNSURE in status text
**File:** `cam1.py:115`
- Change: `STAGE_ACT = "Aktivitas di Stage (Arah Tidak Diketahui)"`
- Keep `UNSURE = "Tidak Dapat Dipastikan"`
- Update all comparisons: `res.get("status") == STAGE_ACT` etc.

### 3.2 Fix `_lemah` override to preserve valid weak guesses
**File:** `cam1.py:2523-2533`
- Only override to STAGE_ACT if:
  - `res.get("source") not in ("skor", "forklift", "orang_arah", "orang_arah_stage", "orang_jarak")`
  - OR confidence < 0.35 (new threshold)
- Don't discard `source="skor"` with confidence >= 0.35

### 3.3 Add `is_box_body` check to STAGE_ACT condition
**File:** `cam1.py:2525`
```python
and not s.vehicle.get("is_box_body", False)  # don't downgrade open vehicles
```

### 3.4 Make `stage_act_min` configurable per vehicle type
**File:** `cam1.py:277`
- Add `CAM1_STAGE_ACT_MIN_PICKUP` (default 4.0s) for pickups
- Use shorter threshold when `vehicle.get("is_pickup")`

---

## Phase 4: Session Handling & Payload

### 4.1 Fix `time_out` to use actual last-seen time
**Files:** `aw.py:4422-4423`, `aw.py:2784`
- In `finalize_exit`: use `vehicle.get("time_out_seen", timestamp)` instead of `timestamp`
- Ensure `time_out_seen` is updated on every detection

### 4.2 Unify cargo_in/cargo_out determination logic
**File:** `aw.py:2833-2847`
- Use same `arrival_state` logic for exit:
```python
_ast_out = _act.get("departure_state") or (_act["score_out"] >= 0.5 and "penuh" or "kosong")
vehicle["cargo_out"] = {
    "kosong": CARGO_EMPTY, "penuh": CARGO_LOADED, "ragu": CARGO_UNKNOWN
}.get(_ast_out, CARGO_UNKNOWN)
```

### 4.3 Fix dock_events.summarize() not overwriting decide()
**File:** `aw.py:2811-2824`
- Merge instead of overwrite: prefer `decide()` for single-event, `summarize()` for multi-event
- Normalize activity labels to match `activity_estimator` constants
- Only use `summarize()` result if multiple transitions detected

### 4.4 Fix `_cargo_out_override` string matching
**File:** `aw.py:2828-2847`
- Use activity enum/constants instead of string matching
- Check `_act.get("final_direction")` if available, else use score_out

### 4.5 Fix session resume preserving duration
**File:** `aw.py:2062-2068, 4492-4499`
- On resume: recalculate `duration_seconds` from `time_in` to `now` (not old `time_out`)
- Keep original `time_out` as `time_out_initial` for audit

### 4.6 Add "Pickup" to cam1 payload
**File:** `cam1.py:2378`
```python
voted = self._vote_cls(s)
if voted == 7:
    jenis = "Truk"
elif voted == 2 and s.vehicle.get("is_pickup"):
    jenis = "Pickup"
else:
    jenis = "Mobil"
"jenis_kendaraan": jenis,
```

### 4.7 Fix `_vehicle_ok` for quick pickup stops
**File:** `cam1.py:3165-3188`
- Reduce `park_confirm` for pickups (3s vs 6s)
- Reduce `announce_min_samples` for pickups (2 vs 4)
- Skip cargo sample requirement if `is_pickup` and forklift detected nearby

---

## Phase 5: Forklift/Orange Gate & Misc

### 5.1 Fix orange gate for pickups
**Files:** `aw.py:3868-3898`, `cam1.py:2024-2082`
- Exempt pickups from orange gate: add `is_pickup` check in `is_likely_truck` / forklift gate
- In cam1: if `vehicle.get("is_pickup")`, skip orange-based forklift classification

### 5.2 Fix aspect gate for rear-view pickups
**File:** `aw.py:3904-3911`
- Add pickup exemption: if `is_pickup`, don't require wide aspect ratio
- Or lower `FORKLIFT_TRUCK_ASPECT_MIN` for pickups (1.2 vs 1.65)

### 5.3 Fix `is_available()` to validate model loadability
**File:** `cargo_classifier.py:41-42`
```python
def is_available():
    if not os.path.isfile(CARGO_MODEL_PATH):
        return False
    try:
        with open(CARGO_MODEL_PATH, "rb") as f:
            pickle.load(f)
        return True
    except Exception:
        return False
```

### 5.4 Document/adjust reject threshold
**File:** `cargo_classifier.py:128`
- Make 0.5 configurable: `CARGO_REJECT_THRESHOLD = env("CARGO_REJECT_THRESHOLD", float, 0.5)`
- Add comment explaining rationale

### 5.5 Fix box_streak reset on single non-box
**File:** `activity_estimator.py:304`
- Only reset streak if `consecutive_non_box >= 3`
- Or use sliding window: require 5 boxes in last 8 crops

### 5.6 Increase `CARGO_ENTRY_CROPS_MAX`
**File:** `aw.py:448, 2645-2647`
- Change default from 5 to 10
- Add time-based retention: keep crops from last 30s before entry

---

## Phase 6: Validation & Testing

### 6.1 Create test scenarios
- Pickup empty bed → should detect "Kosong" (not UNKNOWN)
- Pickup loaded bed → should detect "Bermuatan"
- Pickup with tonneau cover → should not misclassify as closed box
- Truck closed box → should still trigger box gate
- Quick pickup stop (< 6s) → should still announce MASUK
- Orange pickup/cargo → should not be classified as forklift

### 6.2 Add debug logging for vehicle type decisions
- Log when `is_pickup` is set/cleared
- Log box gate skip for pickups
- Log cargo detection path taken (ML vs rule-based vs box gate)

### 6.3 Regression tests
- Existing truck sessions still work
- cam2 (no vehicle_label) still works
- Activity estimator decide/summarize consistency

---

## Execution Order

| Phase | Tasks | Est. Files | Priority |
|-------|-------|------------|----------|
| 1 | 1.1-1.6 | aw.py, cam1.py | Critical — enables all downstream fixes |
| 2 | 2.1-2.8 | aw.py, activity_estimator.py | Critical — core cargo logic |
| 3 | 3.1-3.4 | cam1.py | High — fixes immediate "Tidak Dapat Dipastikan" |
| 4 | 4.1-4.7 | aw.py, cam1.py | High — data quality |
| 5 | 5.1-5.6 | aw.py, cam1.py, cargo_classifier.py, activity_estimator.py | Medium — edge cases |
| 6 | 6.1-6.3 | New test files | Required before merge |

---

## Risks & Mitigations

| Risk | Mitigation |
|------|------------|
| Phase 1 changes break cam2 | Test cam2 explicitly; `_is_cargo_class` already includes both classes |
| Box gate changes cause false LOADED on empty trucks | Keep box gate for non-pickups; only skip for `is_pickup=True` |
| `is_pickup` flag flapping | Add stability (Phase 1.5) before enabling pickup-specific logic |
| Duration calculation changes break n8n integration | Add `time_out_initial` for audit; new `duration_seconds` is more accurate |

---

## Open Questions

1. **Pickup label in n8n payload**: Should cam1 send "Pickup" or keep "Truk" for backward compatibility? (Recommend: "Pickup" with config flag `CAM1_PICKUP_LABEL`)
2. **Box gate threshold for pickups with covers**: How to distinguish tonneau cover vs closed box? (Current: hue/sat uniformity check)
3. **Rule-based thresholds**: Need real pickup crop samples to calibrate. Any labeled dataset available?
4. **Activity label change**: `STAGE_ACT` text change may break dashboards. Add config `CAM1_STAGE_ACT_LABEL`?

---

## Files to Modify

**Primary:**
- `aw.py` — ~15 functions across vehicle classification, cargo detection, session handling
- `cam1.py` — Session class, stage activity, payload, vehicle_ok, forklift gate
- `activity_estimator.py` — decide(), add_samples(), fk calculation
- `cargo_classifier.py` — is_available(), reject threshold

**Config/Constants:**
- Environment variables for new thresholds (PICKUP_LABEL, CARGO_PICKUP_THRESHOLDS, etc.)

---

## Next Steps

1. Confirm plan scope and priorities
2. Start Phase 1 implementation (vehicle classification foundation)
3. Validate each phase with targeted tests before proceeding