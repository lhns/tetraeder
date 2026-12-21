//! ADR 0097 check 1: the per-layer alloc, copy and free sequence of the elastic KV rebind at
//! Qwen3-235B-A22B sizes on a nearly full card. No model: only buffers.
//!
//! Each layer owns two backend buffers, each in its own ggml context: the expert slots (gate, up
//! and down tensors, `slots` rows of one expert each) and the KV rows (K and V, f16). Band A holds
//! many slots and few KV rows, band B fewer slots and more KV rows (18 to 13 slots against 4K to
//! 32K rows, the 24 GiB case of the ADR). A switch visits every layer: the buffer that shrinks is
//! replaced by a smaller one (allocate, copy the kept prefix device to device, free the old one),
//! then the one that grows by a larger one. The card is filled first, so that the free memory at
//! the start of a switch exceeds the largest transient peak by a configurable headroom only.
//! Then N up and N down switches must not fail an allocation, must keep every layer's data, and
//! must return the free VRAM to its start value.
//!
//! Hardware labels: `cpu_` tests run everywhere (the same sequence at toy sizes on the CPU
//! backend, with the free memory counted by the test). `gpu_` tests need a CUDA device and return
//! early without one (`TETRAEDER_REQUIRE_GPU=1` turns the skip into a failure). On a box
//! (docs/sessions.md, "Box brief"):
//! `cargo test --release -p tetraeder-ggml-sys --features cuda --test elastic_kv_rebind gpu_ -- --nocapture --test-threads=1`
//! Prints a line `ELASTIC_KV_REBIND {json}` and writes the same JSON to the file named by
//! `TETRAEDER_ELASTIC_JSON` when set. Knobs (env, GPU test): `TETRAEDER_ELASTIC_LAYERS` (94),
//! `_SLOTS_A` (18), `_SLOTS_B` (13), `_ROWS_A` (4096), `_ROWS_B` (32768), `_HEADROOM_MIB` (1024,
//! free memory kept above the largest switch peak), `_SWITCHES` (50 up and 50 down), `_TOL_MIB`
//! (2, the allowed drift of the free memory after a full cycle), `_TOL_END_MIB` (64, the allowed
//! loss between the empty card and the end).

use std::cell::Cell;
use std::rc::Rc;
use std::time::Instant;
use tetraeder_ggml_sys::ggml::{Backend, Context, OwnedTensor, Type};
use tetraeder_ggml_sys::llama::{DeviceKind, devices};

const MIB: u64 = 1 << 20;

/// bench/results/segment-confirm-20261125b/layout.json: 94 layers, 1566572544 expert bytes per
/// layer over 128 experts, n_head_kv 4 at head size 128.
const LAYOUT_JSON: &str = "../../bench/results/segment-confirm-20261125b/layout.json";
const LAYERS_235B: usize = 94;
const LAYER_EXPERT_BYTES: u64 = 1_566_572_544;
const EXPERTS_235B: u64 = 128;
/// gate, up and down hold a third of an expert each (`n_ff_exp` 1536, `n_embd` 4096, Q4_K_M mix).
const SLOT_TENSOR_BYTES_235B: u64 = LAYER_EXPERT_BYTES / EXPERTS_235B / 3;
/// `n_head_kv` x head size: f16 elements per KV row (1024 B; K and V are 2048 B per token and layer).
const KV_ROW_ELEMS_235B: i64 = 512;

#[derive(Clone, Debug)]
struct Cfg {
    layers: usize,
    /// Bytes of one expert's gate (or up, or down) tensor: the row size of a slot tensor.
    slot_tensor_bytes: u64,
    kv_row_elems: i64,
    /// Band A: (slots per layer, KV rows per layer); band B likewise.
    a: (u64, u64),
    b: (u64, u64),
    headroom: u64,
    switches: usize,
    tol: u64,
    /// Allowed loss of free memory between the empty card and the end.
    tol_end: u64,
    /// Size of one ballast buffer.
    ballast_chunk: u64,
}

impl Cfg {
    fn slot_bytes(&self, slots: u64) -> u64 {
        3 * self.slot_tensor_bytes * slots
    }
    fn kv_bytes(&self, rows: u64) -> u64 {
        2 * self.kv_row_elems as u64 * 2 * rows
    }
    fn band_bytes(&self, band: (u64, u64)) -> u64 {
        self.layers as u64 * (self.slot_bytes(band.0) + self.kv_bytes(band.1))
    }
}

/// Bytes extra over the state at the start of a switch: the largest running sum of
/// (new buffer allocated and old one not yet freed), over all layers in order, and the net change
/// when the switch is done. The buffer that shrinks goes first in every layer.
fn switch_peak(cfg: &Cfg, from: (u64, u64), to: (u64, u64)) -> (u64, i64) {
    let mut ops = [
        (cfg.slot_bytes(from.0), cfg.slot_bytes(to.0)),
        (cfg.kv_bytes(from.1), cfg.kv_bytes(to.1)),
    ];
    ops.sort_by_key(|&(old, new)| new > old);
    let (mut cum, mut peak) = (0i64, 0i64);
    for _ in 0..cfg.layers {
        for &(old, new) in &ops {
            cum += new as i64;
            peak = peak.max(cum);
            cum -= old as i64;
        }
    }
    (peak as u64, cum)
}

/// Free device memory, and the bytes this test holds (for the CPU variant, whose "device" is
/// the process heap).
trait Mem {
    fn free(&self) -> u64;
}

struct GpuMem;

impl Mem for GpuMem {
    fn free(&self) -> u64 {
        let all = devices();
        let d = all
            .iter()
            .find(|d| d.kind == DeviceKind::Gpu)
            .or_else(|| all.iter().find(|d| d.kind == DeviceKind::IGpu))
            .expect("no GPU device");
        d.memory_free
    }
}

/// A made-up card of `cap` bytes: free is the cap less the live bytes of this test.
struct CountedMem {
    cap: u64,
    live: Rc<Cell<u64>>,
}

impl Mem for CountedMem {
    fn free(&self) -> u64 {
        self.cap.saturating_sub(self.live.get())
    }
}

/// Tensors of one context in one backend buffer, with the buffer's bytes counted while alive.
struct Held {
    /// Owns the buffer: dropping the last share frees it.
    _ctx: Rc<Context>,
    tensors: Vec<OwnedTensor>,
    /// Prefix view with `view_n` rows of each tensor, when the tensor has more.
    views: Vec<Option<OwnedTensor>>,
    n: u64,
    bytes: u64,
    live: Rc<Cell<u64>>,
}

impl Drop for Held {
    fn drop(&mut self) {
        self.live.set(self.live.get() - self.bytes);
    }
}

/// One buffer of `shapes.len()` tensors `[row_len, n]`; a tensor with more than `view_n` rows
/// gets a view of its first `view_n` rows, which has the layout of a `view_n`-row tensor.
fn alloc_group(
    backend: &Backend,
    live: &Rc<Cell<u64>>,
    ty: Type,
    row_len: i64,
    count: usize,
    n: u64,
    view_n: u64,
) -> Result<Held, String> {
    let ctx = Rc::new(Context::with_graphs(2 * count, &[]).map_err(|e| e.to_string())?);
    let tensors: Vec<OwnedTensor> = (0..count)
        .map(|_| ctx.new_persistent(ty, &[row_len, n as i64]))
        .collect();
    let views: Vec<Option<OwnedTensor>> = tensors
        .iter()
        .map(|t| {
            (n > view_n).then(|| {
                let nb1 = t.get().nb()[1];
                let v = ctx.view(t.get(), &[row_len, view_n as i64], &[nb1], 0);
                ctx.keep(v).expect("view belongs to its context")
            })
        })
        .collect();
    let bytes = ctx.alloc_tensors(backend).map_err(|e| e.to_string())? as u64;
    live.set(live.get() + bytes);
    Ok(Held {
        _ctx: ctx,
        tensors,
        views,
        n,
        bytes,
        live: Rc::clone(live),
    })
}

impl Held {
    /// The tensor that holds the first `n` rows, as copy source or destination.
    fn prefix(&self, i: usize, n: u64) -> OwnedTensor {
        if self.n == n {
            self.tensors[i].clone()
        } else {
            self.views[i].clone().expect("a view for the kept rows")
        }
    }
}

/// Which of the two buffers of a layer.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Slots,
    Kv,
}

struct Layer {
    slots: Held,
    kv: Held,
}

struct Sizes {
    slots: (u64, u64),
    rows: (u64, u64),
}

fn alloc_kind(
    cfg: &Cfg,
    backend: &Backend,
    live: &Rc<Cell<u64>>,
    sz: &Sizes,
    kind: Kind,
    n: u64,
) -> Result<Held, String> {
    match kind {
        Kind::Slots => alloc_group(
            backend,
            live,
            Type::I8,
            cfg.slot_tensor_bytes as i64,
            3,
            n,
            sz.slots.0.min(sz.slots.1),
        ),
        Kind::Kv => alloc_group(
            backend,
            live,
            Type::F16,
            cfg.kv_row_elems,
            2,
            n,
            sz.rows.0.min(sz.rows.1),
        ),
    }
}

/// 16 bytes that differ per layer, buffer kind, tensor and offset, so a copy to the wrong place
/// or from the wrong tensor shows.
fn marker(layer: usize, kind: Kind, tensor: usize, at: usize) -> [u8; 16] {
    let seed = layer * 31 + tensor * 7 + usize::from(kind == Kind::Kv) * 3 + at;
    std::array::from_fn(|i| (seed + i * 5) as u8)
}

/// Writes the markers at the start and at the end of the first `keep` bytes of every tensor.
fn stamp(h: &Held, layer: usize, kind: Kind, keep: usize) -> Result<(), String> {
    for (i, t) in h.tensors.iter().enumerate() {
        for at in [0, keep - 16] {
            t.get()
                .set_bytes(&marker(layer, kind, i, at), at)
                .map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

fn verify(h: &Held, layer: usize, kind: Kind, keep: usize) -> Result<(), String> {
    for (i, t) in h.tensors.iter().enumerate() {
        for at in [0, keep - 16] {
            let got = t.get().get_bytes(at, 16).map_err(|e| e.to_string())?;
            if got != marker(layer, kind, i, at) {
                return Err(format!(
                    "layer {layer} {} tensor {i}: data at byte {at} changed by the switch",
                    if kind == Kind::Slots { "slots" } else { "kv" }
                ));
            }
        }
    }
    Ok(())
}

#[derive(Default)]
struct Report {
    layers: usize,
    band_a_bytes: u64,
    band_b_bytes: u64,
    peak_up: u64,
    peak_down: u64,
    free_empty: u64,
    free_a: u64,
    ballast: u64,
    min_free_seen: u64,
    max_drift: u64,
    switches: usize,
    switch_ms_max: f64,
    switch_ms_mean: f64,
    free_end: u64,
    error: Option<String>,
}

impl Report {
    fn json(&self) -> String {
        format!(
            "{{\"layers\":{},\"band_a_bytes\":{},\"band_b_bytes\":{},\"peak_up_bytes\":{},\"peak_down_bytes\":{},\
             \"free_empty_bytes\":{},\"free_a_bytes\":{},\"ballast_bytes\":{},\"min_free_seen_bytes\":{},\
             \"max_drift_bytes\":{},\"switches\":{},\"switch_ms_max\":{:.1},\"switch_ms_mean\":{:.1},\
             \"free_end_bytes\":{},\"ok\":{},\"error\":{:?}}}",
            self.layers,
            self.band_a_bytes,
            self.band_b_bytes,
            self.peak_up,
            self.peak_down,
            self.free_empty,
            self.free_a,
            self.ballast,
            self.min_free_seen,
            self.max_drift,
            self.switches,
            self.switch_ms_max,
            self.switch_ms_mean,
            self.free_end,
            self.error.is_none(),
            self.error,
        )
    }
}

/// One switch of every layer to `to` (slots, rows). Returns the lowest free memory seen.
#[allow(clippy::too_many_arguments)]
fn switch(
    cfg: &Cfg,
    backend: &Backend,
    mem: &dyn Mem,
    live: &Rc<Cell<u64>>,
    sz: &Sizes,
    layers: &mut [Layer],
    to: (u64, u64),
    min_free: &mut u64,
) -> Result<(), String> {
    for l in layers.iter_mut() {
        let mut order = [Kind::Slots, Kind::Kv];
        // the buffer that shrinks first: it hands memory back before the other asks for more
        let shrinks = |k: Kind| match k {
            Kind::Slots => to.0 < l.slots.n,
            Kind::Kv => to.1 < l.kv.n,
        };
        order.sort_by_key(|&k| !shrinks(k));
        for kind in order {
            let (old, n) = match kind {
                Kind::Slots => (&l.slots, to.0),
                Kind::Kv => (&l.kv, to.1),
            };
            if old.n == n {
                continue;
            }
            let new = alloc_kind(cfg, backend, live, sz, kind, n)?;
            *min_free = (*min_free).min(mem.free());
            let kept = old.n.min(n);
            for i in 0..old.tensors.len() {
                old.prefix(i, kept)
                    .get()
                    .copy_tensor_async(backend, backend, new.prefix(i, kept).get())
                    .map_err(|e| e.to_string())?;
            }
            backend.synchronize();
            match kind {
                Kind::Slots => l.slots = new,
                Kind::Kv => l.kv = new,
            }
        }
    }
    Ok(())
}

/// The whole check. `r` is filled as far as the run gets, so a failure still leaves its numbers.
fn run(
    cfg: &Cfg,
    backend: &Backend,
    mem: &dyn Mem,
    live: &Rc<Cell<u64>>,
    r: &mut Report,
) -> Result<(), String> {
    let sz = Sizes {
        slots: (cfg.a.0, cfg.b.0),
        rows: (cfg.a.1, cfg.b.1),
    };
    *r = Report {
        layers: cfg.layers,
        band_a_bytes: cfg.band_bytes(cfg.a),
        band_b_bytes: cfg.band_bytes(cfg.b),
        free_empty: mem.free(),
        min_free_seen: u64::MAX,
        ..Report::default()
    };
    let (up, up_net) = switch_peak(cfg, cfg.a, cfg.b);
    let (down, down_net) = switch_peak(cfg, cfg.b, cfg.a);
    assert_eq!(up_net, -down_net, "the switches are inverses");
    r.peak_up = up;
    r.peak_down = down;

    // band A, every layer stamped
    let mut layers = Vec::with_capacity(cfg.layers);
    for li in 0..cfg.layers {
        let slots = alloc_kind(cfg, backend, live, &sz, Kind::Slots, cfg.a.0)?;
        let kv = alloc_kind(cfg, backend, live, &sz, Kind::Kv, cfg.a.1)?;
        stamp(
            &slots,
            li,
            Kind::Slots,
            kept_bytes(&slots, &sz, Kind::Slots),
        )?;
        stamp(&kv, li, Kind::Kv, kept_bytes(&kv, &sz, Kind::Kv))?;
        layers.push(Layer { slots, kv });
    }

    // fill the card: free at the start of the up switch must exceed its peak by the headroom, and
    // so must free at the start of the down switch, which is free in band A less the net growth
    // `up_net` (negative when band B is the smaller one)
    let h = cfg.headroom as i64;
    let need_a = (up as i64 + h).max(down as i64 + h + up_net);
    let free_a0 = mem.free();
    if (free_a0 as i64) < need_a {
        return Err(format!(
            "band A and the switch peak do not fit: free {} MiB after band A, need {} MiB (peak {} MiB \
             + headroom {} MiB); lower the slots or rows",
            free_a0 / MIB,
            need_a as u64 / MIB,
            up.max(down) / MIB,
            cfg.headroom / MIB
        ));
    }
    r.ballast = free_a0 - need_a as u64;
    let mut ballast_ctx = Vec::new();
    let mut left = r.ballast;
    while left >= MIB {
        let n = left.min(cfg.ballast_chunk);
        let h = alloc_group(backend, live, Type::I8, n as i64, 1, 1, 1)?;
        left -= h.bytes.min(left);
        ballast_ctx.push(h);
    }

    // one warm-up cycle so that the driver's own allocations (streams, events) are done, then
    // the start value
    let mut times = Vec::new();
    switch(
        cfg,
        backend,
        mem,
        live,
        &sz,
        &mut layers,
        cfg.b,
        &mut r.min_free_seen,
    )?;
    switch(
        cfg,
        backend,
        mem,
        live,
        &sz,
        &mut layers,
        cfg.a,
        &mut r.min_free_seen,
    )?;
    r.free_a = mem.free();

    for cycle in 0..cfg.switches {
        for (to, name) in [(cfg.b, "up"), (cfg.a, "down")] {
            let t0 = Instant::now();
            switch(
                cfg,
                backend,
                mem,
                live,
                &sz,
                &mut layers,
                to,
                &mut r.min_free_seen,
            )
            .map_err(|e| format!("cycle {cycle} {name}: {e}"))?;
            times.push(t0.elapsed().as_secs_f64() * 1e3);
            let (slots, rows) = to;
            for (li, l) in layers.iter().enumerate() {
                if l.slots.n != slots || l.kv.n != rows {
                    return Err(format!("layer {li} not in the target band after {name}"));
                }
                // the kept prefix, as stamped in band A: the smaller of the two row counts
                verify(
                    &l.slots,
                    li,
                    Kind::Slots,
                    kept_bytes(&l.slots, &sz, Kind::Slots),
                )
                .map_err(|e| format!("cycle {cycle} {name}: {e}"))?;
                verify(&l.kv, li, Kind::Kv, kept_bytes(&l.kv, &sz, Kind::Kv))
                    .map_err(|e| format!("cycle {cycle} {name}: {e}"))?;
            }
        }
        let drift = mem.free().abs_diff(r.free_a);
        r.max_drift = r.max_drift.max(drift);
        if drift > cfg.tol {
            return Err(format!(
                "cycle {cycle}: free VRAM {} B, start value {} B (drift {} B, tolerance {} B)",
                mem.free(),
                r.free_a,
                drift,
                cfg.tol
            ));
        }
    }
    r.switches = times.len();
    r.switch_ms_max = times.iter().copied().fold(0.0, f64::max);
    r.switch_ms_mean = times.iter().sum::<f64>() / times.len().max(1) as f64;

    // everything freed: back to the empty card
    drop(layers);
    drop(ballast_ctx);
    r.free_end = mem.free();
    // a leak would be a buffer per switch; the empty card was read before the driver's own
    // allocations (streams, events), so only less free memory than at the start counts
    if r.free_empty.saturating_sub(r.free_end) > cfg.tol_end {
        return Err(format!(
            "after freeing everything: free {} B, empty card {} B (tolerance {} B)",
            r.free_end, r.free_empty, cfg.tol_end
        ));
    }
    Ok(())
}

/// Bytes of a tensor's prefix that every band keeps (the markers sit inside it).
fn kept_bytes(h: &Held, sz: &Sizes, kind: Kind) -> usize {
    let rows = match kind {
        Kind::Slots => sz.slots.0.min(sz.slots.1),
        Kind::Kv => sz.rows.0.min(sz.rows.1),
    };
    let row_bytes = h.tensors[0].get().nb()[1] as u64;
    (rows * row_bytes) as usize
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn gpu_cfg() -> Cfg {
    let e = |s: &str, d: u64| env_u64(&format!("TETRAEDER_ELASTIC_{s}"), d);
    Cfg {
        layers: e("LAYERS", LAYERS_235B as u64) as usize,
        slot_tensor_bytes: SLOT_TENSOR_BYTES_235B,
        kv_row_elems: KV_ROW_ELEMS_235B,
        a: (e("SLOTS_A", 18), e("ROWS_A", 4096)),
        b: (e("SLOTS_B", 13), e("ROWS_B", 32768)),
        headroom: e("HEADROOM_MIB", 1024) * MIB,
        switches: e("SWITCHES", 50) as usize,
        tol: e("TOL_MIB", 2) * MIB,
        tol_end: e("TOL_END_MIB", 64) * MIB,
        ballast_chunk: 256 * MIB,
    }
}

fn report(r: &Report) {
    let json = r.json();
    println!("ELASTIC_KV_REBIND {json}");
    if let Some(path) = std::env::var_os("TETRAEDER_ELASTIC_JSON") {
        std::fs::write(path, format!("{json}\n")).expect("write TETRAEDER_ELASTIC_JSON");
    }
}

/// hardware: cpu. The layout constants are the ones of the committed 235B layout.
#[test]
fn cpu_constants_match_the_235b_layout() {
    let path = format!("{}/{LAYOUT_JSON}", env!("CARGO_MANIFEST_DIR"));
    let Ok(text) = std::fs::read_to_string(&path) else {
        eprintln!("skip: {path} not in this checkout");
        return;
    };
    assert_eq!(text.matches("\"expert_bytes\"").count(), LAYERS_235B);
    assert!(text.contains(&format!("\"expert_bytes\": {LAYER_EXPERT_BYTES}")));
    assert!(text.contains("\"n_expert\": 128") && text.contains("\"n_head_kv\": 4"));
    assert!(text.contains("\"head_dim\": 128") && text.contains("\"n_layer\": 94"));
    assert_eq!(
        SLOT_TENSOR_BYTES_235B * 3 * EXPERTS_235B,
        LAYER_EXPERT_BYTES
    );
    assert_eq!(KV_ROW_ELEMS_235B, 4 * 128);
}

/// hardware: cpu. The peak sum of a switch at 235B sizes: one layer's new buffers beat nothing,
/// the net change is the same both ways, and the shrinking buffer going first keeps the peak low.
#[test]
fn cpu_switch_peak_at_235b_sizes() {
    let cfg = gpu_cfg();
    let (up, up_net) = switch_peak(&cfg, cfg.a, cfg.b);
    let (down, down_net) = switch_peak(&cfg, cfg.b, cfg.a);
    assert_eq!(up_net, -down_net);
    // slots 18 to 13 free 5 x 3 x 4079616 B, rows 4096 to 32768 take 28672 x 2048 B per layer
    let per_layer = cfg.slot_bytes(13) as i64 - cfg.slot_bytes(18) as i64
        + cfg.kv_bytes(32768) as i64
        - cfg.kv_bytes(4096) as i64;
    assert_eq!(up_net, per_layer * 94);
    assert!(up as i64 >= cfg.kv_bytes(32768) as i64);
    assert!(down > 0);
    // the peak is far below the layer's two buffers in every layer at once
    assert!(up < cfg.band_bytes(cfg.b) / 4, "peak {up}");
}

/// hardware: cpu. The whole sequence at toy sizes on the CPU backend: views, device-to-device
/// copies (synchronous here), the data markers, the free-memory bookkeeping and the fill.
#[test]
fn cpu_rebind_sequence_toy_sizes() {
    let cpu = Backend::cpu(2).unwrap();
    let live = Rc::new(Cell::new(0u64));
    let cfg = Cfg {
        layers: 5,
        slot_tensor_bytes: 4096,
        kv_row_elems: 64,
        a: (6, 64),
        b: (4, 256),
        headroom: MIB / 4,
        switches: 6,
        tol: 0,
        tol_end: 0,
        ballast_chunk: MIB,
    };
    let mem = CountedMem {
        cap: 16 * MIB,
        live: Rc::clone(&live),
    };
    let mut r = Report::default();
    run(&cfg, &cpu, &mem, &live, &mut r).unwrap();
    assert_eq!(r.switches, 12);
    assert_eq!(r.max_drift, 0);
    assert_eq!(r.free_end, r.free_empty);
    assert!(r.ballast > 0);
    // the fill left about the headroom above the peak (a ballast chunk may overshoot it)
    assert!(
        (cfg.headroom..cfg.headroom + 2 * MIB).contains(&r.min_free_seen),
        "min free {} B",
        r.min_free_seen
    );
    assert_eq!(live.get(), 0);
}

/// hardware: cpu. Band B smaller than band A (the "up" switch frees memory, the "down" switch
/// needs the room): the fill must still leave the headroom above the larger of the two peaks.
#[test]
fn cpu_rebind_sequence_smaller_band_b() {
    let cpu = Backend::cpu(2).unwrap();
    let live = Rc::new(Cell::new(0u64));
    let cfg = Cfg {
        layers: 5,
        slot_tensor_bytes: 4096,
        kv_row_elems: 64,
        a: (4, 256),
        b: (2, 64),
        headroom: MIB / 4,
        switches: 4,
        tol: 0,
        tol_end: 0,
        ballast_chunk: MIB,
    };
    let (up, up_net) = switch_peak(&cfg, cfg.a, cfg.b);
    assert!(up_net < 0, "band B must be the smaller one");
    let mem = CountedMem {
        cap: 16 * MIB,
        live: Rc::clone(&live),
    };
    let mut r = Report::default();
    run(&cfg, &cpu, &mem, &live, &mut r).unwrap();
    assert!(up > 0);
    assert!(
        (cfg.headroom..cfg.headroom + 2 * MIB).contains(&r.min_free_seen),
        "min free {} B",
        r.min_free_seen
    );
    assert_eq!(live.get(), 0);
}

/// hardware: cpu. A card too small for the switch peak is an error, not an abort.
#[test]
fn cpu_card_too_small_is_an_error() {
    let cpu = Backend::cpu(2).unwrap();
    let live = Rc::new(Cell::new(0u64));
    let cfg = Cfg {
        layers: 5,
        slot_tensor_bytes: 4096,
        kv_row_elems: 64,
        a: (6, 64),
        b: (4, 256),
        headroom: MIB,
        switches: 1,
        tol: 0,
        tol_end: 0,
        ballast_chunk: MIB,
    };
    let mem = CountedMem {
        cap: 300 * 1024,
        live: Rc::clone(&live),
    };
    let err = run(&cfg, &cpu, &mem, &live, &mut Report::default())
        .err()
        .expect("must not fit");
    assert!(err.contains("do not fit"), "{err}");
}

/// hardware: gpu (CUDA). ADR 0097 check 1 at 235B sizes: 50 up and 50 down switches on a card
/// filled to the largest switch peak plus the headroom; no allocation failure, every layer's data
/// kept, free VRAM back at its start value after every cycle and after freeing everything.
#[test]
fn gpu_elastic_kv_rebind_at_235b_sizes() {
    if !Backend::gpu_available() {
        return;
    }
    let gpu = Backend::gpu(0).unwrap();
    let cfg = gpu_cfg();
    let live = Rc::new(Cell::new(0u64));
    let mut r = Report::default();
    let res = run(&cfg, &gpu, &GpuMem, &live, &mut r);
    r.error = res.as_ref().err().cloned();
    report(&r);
    if let Err(e) = res {
        panic!("elastic KV rebind: {e}");
    }
    assert_eq!(r.switches, 2 * cfg.switches);
}
