//! KV against expert slots (ADR 0050 addendum 2026-12-21b, tree node `planner-kv-slot-prize`):
//! the VRAM expert slots per layer the planner gives Qwen3-235B-A22B on a 24 GB and a 48 GB card
//! at 4K, 32K and 128K rows of the shared KV pool, per KV format. The count is the planner's fill
//! tier (the most slots the budget holds, ADR 0045). The budget is the card's nominal size; host
//! RAM is not limiting, so the table isolates the KV effect. `KV_PRIZE_OUT=<file>` also writes the
//! table as JSON; run with `--nocapture` to print it.

use tetraeder_plan::KvFormat;
use tetraeder_planner::builder::feasible_vram_tiers_kv;
use tetraeder_planner::{Budget, ModelLayout, Workload};

const LAYOUT: &str = include_str!("../../../bench/results/segment-confirm-20261125b/layout.json");
const CARDS_GIB: [u64; 2] = [24, 48];
const ROWS: [u32; 3] = [4096, 32768, 131072];
const FORMATS: [(&str, KvFormat); 3] = [
    ("F16", KvFormat::F16),
    ("Q8_0", KvFormat::Q8_0),
    ("Q8_0/Q4_0", KvFormat::Q8_0_Q4_0),
];

fn slots(layout: &ModelLayout, gib: u64, kv: KvFormat, rows: u32) -> u32 {
    let budget = Budget {
        gpu_bytes: gib << 30,
        ram_bytes: 1 << 40,
        threads: 8,
    };
    let w = Workload {
        prompt: rows,
        r#gen: 0,
    };
    feasible_vram_tiers_kv(&budget, layout, &w, kv, &mut Vec::new())
        .into_iter()
        .max()
        .unwrap_or(0)
}

#[test]
fn vram_slots_by_pool_rows_card_and_kv_format() {
    let layout: ModelLayout = serde_json::from_str(LAYOUT).unwrap();
    let mut rows_out = Vec::new();
    for gib in CARDS_GIB {
        for (name, kv) in FORMATS {
            let per_rows: Vec<u32> = ROWS.iter().map(|&r| slots(&layout, gib, kv, r)).collect();
            // A longer pool never gives more slots.
            assert!(per_rows.windows(2).all(|w| w[0] >= w[1]), "{gib} {name}");
            println!("{gib} GiB {name:10} rows {ROWS:?} -> slots {per_rows:?}");
            rows_out.push(serde_json::json!({
                "card_gib": gib, "kv": name, "rows": ROWS, "vram_slots": per_rows,
                "kv_bytes_per_row": layout.kv_bytes_per_token_per_layer_as(kv) * u64::from(layout.n_layer),
            }));
        }
    }
    // A smaller format never gives fewer slots.
    for gib in CARDS_GIB {
        for r in ROWS {
            let s: Vec<u32> = FORMATS
                .iter()
                .map(|&(_, kv)| slots(&layout, gib, kv, r))
                .collect();
            assert!(s.windows(2).all(|w| w[0] <= w[1]), "{gib} {r}");
        }
    }
    if let Ok(p) = std::env::var("KV_PRIZE_OUT") {
        let doc = serde_json::json!({
            "layout": "bench/results/segment-confirm-20261125b/layout.json",
            "budget": "card nominal GiB as the GPU budget, host RAM not limiting",
            "table": rows_out,
        });
        std::fs::write(p, serde_json::to_string_pretty(&doc).unwrap()).unwrap();
    }
}
