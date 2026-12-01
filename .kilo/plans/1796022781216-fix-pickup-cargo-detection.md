# Fix: Pickup Cargo Detection - Skip Closed Box Gate

## Problem
Session `CAM1_20261130_132355_0020` was a **pickup truck** (open bed), but the system returned status "Tidak Dapat Dipastikan" with reason: "arah muat/bongkar tidak bisa dipastikan (boks tertutup / tanpa forklift)".

The cargo detection logic in `best_cargo_detection()` (aw.py:843) applies the closed box gate (`_looks_like_closed_box`) to ALL vehicles. For pickups with open beds, this incorrectly triggers because:
- Empty pickup bed = flat uniform surface → looks like "closed box"
- The gate returns `CARGO_UNKNOWN` → direction cannot be determined

## Root Cause
In `best_cargo_detection()` (aw.py:902-905), the closed box check runs for every candidate crop without checking if the vehicle is a pickup:

```python
if CARGO_BOX_GATE_ENABLED:
    _is_box_c, _ = _looks_like_closed_box(item["crop"])
    if _is_box_c:
        box_hits += 1
```

The `vehicle` object already has `is_pickup` flag set by `_maybe_mark_pickup()` (aw.py:1139), but it's not used in cargo detection.

## Solution
Modify `best_cargo_detection()` to skip the closed box gate for pickups:

1. At the start of `best_cargo_detection()`, check `vehicle.get("is_pickup")`
2. If pickup, set a local `skip_box_gate = True`
3. Use `skip_box_gate` instead of `CARGO_BOX_GATE_ENABLED` in the loop

## Files to Change
- `aw.py`: Function `best_cargo_detection()` (around line 843)

## Validation
- Test with pickup sessions that have open beds
- Verify cargo status can be determined (Bermuatan/Kosong) instead of UNKNOWN
- Ensure regular trucks (closed box) still use the gate correctly