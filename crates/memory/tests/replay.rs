//! The RAM-tier replay (ADR 0050 (c)) on synthetic traces: Belady bounds LRU, frequency pins
//! help a skewed workload and are neutral on a uniform one, the pin invariants hold, and the
//! shared prefetch selection equals the engine's former inline code.
//!
//! Hardware label: none (pure host code).

use proptest::prelude::*;
use tetraeder_memory::replay::prefetch_plan;
use tetraeder_memory::replay::sim::{
    Config, Outcome, Policy, Scope, Trace, VramPolicy, replay, replay_checked, replay_scoped,
};
use tetraeder_memory::replay::trace::{LayerStep, Record, TraceHeader};
use tetraeder_memory::slots::{LayerSlots, Lookup};

const EXPERT_BYTES: u64 = 1000;

fn header(n_layer: u32, n_expert: u32, n_used: u32) -> TraceHeader {
    let mut h = TraceHeader::new(n_layer, n_expert, n_used);
    h.expert_bytes = vec![EXPERT_BYTES; n_layer as usize];
    h
}

/// Tiny deterministic generator (xorshift).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// One decode step per entry of `steps`, each `[layer][ids]`.
fn decode_trace(h: TraceHeader, steps: &[Vec<Vec<u16>>], marker_after: Option<usize>) -> Trace {
    let mut records = Vec::new();
    for (s, layers) in steps.iter().enumerate() {
        for (il, ids) in layers.iter().enumerate() {
            records.push(Record::Step(LayerStep {
                step: s as u32,
                layer: il as u16,
                n_tokens: 1,
                ids: ids.clone(),
                predicted: None,
                predicted2: None,
            }));
        }
        if marker_after == Some(s) {
            records.push(Record::HotRefresh { step: s as u32 });
        }
    }
    Trace { header: h, records }
}

fn cfg(vram: u32, ram: u32, policy: Policy, prefetch: bool) -> Config {
    Config {
        vram_slots: vram,
        ram_slots: ram,
        policy,
        vram_policy: VramPolicy::Static,
        prefetch,
    }
}

fn total_hits(o: &Outcome) -> u64 {
    o.prefill.ram_hits + o.decode.ram_hits
}

fn step(step: u32, n_tokens: u32, ids: &[u16]) -> Record {
    Record::Step(LayerStep {
        step,
        layer: 0,
        n_tokens,
        ids: ids.to_vec(),
        predicted: None,
        predicted2: None,
    })
}

/// One layer of 8 experts, 2 routed per token. Prefill of 4 tokens routing every expert once,
/// the hot-set refresh (experts 0 and 1 by the count tie), then `second` more prefills of the
/// same routing and `decode` decode steps routing experts of both tiers.
fn covering_trace(second: u32, decode: u32) -> Trace {
    let all: Vec<u16> = (0..8).collect();
    let mut records = vec![step(0, 4, &all), Record::HotRefresh { step: 0 }];
    for s in 1..=second {
        records.push(step(s, 4, &all));
    }
    for s in 0..decode {
        records.push(step(second + 1 + s, 1, &[1 + (s % 7) as u16, 5]));
    }
    Trace {
        header: header(1, 8, 2),
        records,
    }
}

fn prefill_bytes(o: &Outcome) -> u64 {
    (o.prefill.disk_bytes_per_token * o.prefill.tokens as f64).round() as u64
}

#[test]
fn covering_slots_leave_the_ram_tier_holding_the_complement() {
    // 2 VRAM + 6 RAM slots hold all 8 experts. The first prefill reads 8; the refresh reads the
    // hot pair, which left the RAM tier meanwhile, and then the 2 others its loads evicted. It
    // frees the RAM copies of the hot pair, so the second prefill reads nothing more.
    let c = cfg(2, 6, Policy::Lru, false);
    let once = replay(&covering_trace(0, 0), &c);
    let twice = replay(&covering_trace(1, 0), &c);
    assert_eq!(prefill_bytes(&once), 12 * EXPERT_BYTES);
    assert_eq!(
        prefill_bytes(&twice),
        prefill_bytes(&once),
        "second prefill"
    );
    let decode = replay(&covering_trace(1, 20), &c);
    assert_eq!(decode.decode.disk_bytes_per_token, 0.0);
    assert_eq!(decode.decode.ram_hit_rate, 1.0);
}

#[test]
fn slots_that_do_not_cover_a_layer_behave_as_before() {
    // 2 VRAM + 4 RAM slots leave 6 experts for 4 slots: the refresh keeps its copies and the
    // second prefill re-reads (hand-checked LRU: 8 + 2 reads before the second prefill, 4 in it).
    let c = cfg(2, 4, Policy::Lru, false);
    let once = replay(&covering_trace(0, 0), &c);
    let twice = replay(&covering_trace(1, 0), &c);
    assert_eq!(prefill_bytes(&once), 10 * EXPERT_BYTES);
    assert_eq!(prefill_bytes(&twice), 14 * EXPERT_BYTES);
}

#[test]
fn lru_and_belady_on_a_hand_checked_sequence() {
    let steps: Vec<Vec<Vec<u16>>> = [0, 1, 0, 2, 1].iter().map(|&e| vec![vec![e]]).collect();
    let t = decode_trace(header(1, 4, 1), &steps, None);
    let lru = replay(&t, &cfg(0, 2, Policy::Lru, false));
    assert_eq!((lru.decode.ram_hits, lru.decode.ram_lookups), (1, 5));
    assert_eq!(lru.decode.tokens, 5);
    assert_eq!(
        lru.decode.sync_miss_bytes_per_token,
        4.0 * EXPERT_BYTES as f64 / 5.0
    );
    assert_eq!(lru.decode.prefetch_bytes_per_token, 0.0);
    let opt = replay(&t, &cfg(0, 2, Policy::Belady, false));
    assert_eq!((opt.decode.ram_hits, opt.decode.ram_lookups), (2, 5));
}

#[test]
fn vram_hot_set_takes_pairs_off_the_ram_tier() {
    // Expert 3 is routed most; after the marker it is VRAM-resident and leaves the RAM lookups.
    let steps: Vec<Vec<Vec<u16>>> = [3, 3, 3, 1, 3, 2, 3]
        .iter()
        .map(|&e| vec![vec![e]])
        .collect();
    let t = decode_trace(header(1, 8, 1), &steps, Some(2));
    let o = replay(&t, &cfg(1, 4, Policy::Lru, false));
    // Steps 0..=2 (all expert 3) hit nothing in VRAM; the marker makes 3 resident (one RAM hit);
    // later pairs of 3 (two) are VRAM pairs.
    assert_eq!(o.decode.pairs, 7);
    assert_eq!(o.decode.vram_share, 2.0 / 7.0);
}

/// Distinct ids per token, `n_used` per token, drawn with `draw`.
fn draw_ids(rng: &mut Rng, n_used: usize, draw: &mut impl FnMut(&mut Rng) -> u16) -> Vec<u16> {
    let mut ids: Vec<u16> = Vec::new();
    while ids.len() < n_used {
        let e = draw(rng);
        if !ids.contains(&e) {
            ids.push(e);
        }
    }
    ids
}

/// Four layers of 16 experts, top-2, a 3-token prefill step then decode, random predictions at
/// depth 1 and 2, a marker after the prefill.
fn prefetch_trace(seed: u64, n_steps: usize) -> Trace {
    let (n_layer, n_expert, n_used) = (4u32, 16u32, 2usize);
    let mut rng = Rng(seed);
    let mut records = Vec::new();
    for s in 0..n_steps {
        let n_tokens = if s == 0 { 3 } else { 1 };
        for il in 0..n_layer {
            let mut ids = Vec::new();
            for _ in 0..n_tokens {
                ids.extend(draw_ids(&mut rng, n_used, &mut |r| {
                    r.below(u64::from(n_expert)) as u16
                }));
            }
            let pred = |r: &mut Rng| {
                let mut p = Vec::new();
                for _ in 0..n_tokens {
                    p.extend(draw_ids(r, n_used, &mut |r| {
                        r.below(u64::from(n_expert)) as u16
                    }));
                }
                p
            };
            let predicted = (il + 1 < n_layer).then(|| pred(&mut rng));
            let predicted2 = (il + 2 < n_layer).then(|| pred(&mut rng));
            records.push(Record::Step(LayerStep {
                step: s as u32,
                layer: il as u16,
                n_tokens,
                ids,
                predicted,
                predicted2,
            }));
        }
        if s == 0 {
            records.push(Record::HotRefresh { step: 0 });
        }
    }
    Trace {
        header: header(n_layer, n_expert, n_used as u32),
        records,
    }
}

proptest! {
    /// Rule 5 style: without prefetch the offline optimum never has fewer RAM hits than LRU, at
    /// every slot count that leaves experts outside both tiers (a covering LRU tier also holds the
    /// complement of the hot set; Belady does not model that fill).
    #[test]
    fn belady_never_loses_to_lru(
        seed in 1u64..u64::MAX,
        n_expert in 6u32..24,
        n_used in 1usize..4,
        n_steps in 4usize..80,
        marker in proptest::option::of(0usize..20),
    ) {
        let mut rng = Rng(seed);
        let steps: Vec<Vec<Vec<u16>>> = (0..n_steps)
            .map(|_| {
                (0..2)
                    .map(|_| draw_ids(&mut rng, n_used, &mut |r| r.below(u64::from(n_expert)) as u16))
                    .collect()
            })
            .collect();
        let t = decode_trace(header(2, n_expert, n_used as u32), &steps, marker);
        for ram in (n_used as u32).max(2)..n_expert - 2 {
            let lru = replay(&t, &cfg(2, ram, Policy::Lru, false));
            let opt = replay(&t, &cfg(2, ram, Policy::Belady, false));
            prop_assert_eq!(lru.decode.ram_lookups + lru.prefill.ram_lookups,
                            opt.decode.ram_lookups + opt.prefill.ram_lookups);
            prop_assert!(total_hits(&opt) >= total_hits(&lru),
                "ram {}: belady {} < lru {}", ram, total_hits(&opt), total_hits(&lru));
        }
    }

    /// Frequency pins plus the pins of reads in flight never exceed the active slots, no pinned
    /// expert is evicted, and nothing is dropped from a pin set, with prefetch replayed from
    /// random predictions.
    #[test]
    fn pins_never_exceed_slots(
        seed in 1u64..u64::MAX,
        share in prop::sample::select(vec![0.25f64, 0.5, 0.75, 1.0]),
        ram in 2u32..14,
        n_steps in 4usize..60,
    ) {
        let t = prefetch_trace(seed, n_steps);
        for policy in [Policy::Lru, Policy::Freq { share }] {
            let (_, violations) = replay_checked(&t, &cfg(2, ram, policy, true));
            prop_assert_eq!(violations, 0, "{:?}", policy);
        }
    }
}

/// A decode trace of one layer: `skew` draws from Zipf(1.1) over `n_expert` experts; every
/// `scan_every` steps the step is a sequential scan instead (`n_used` experts walking the id
/// space).
fn zipf_trace(
    n_expert: u32,
    n_used: usize,
    n_steps: usize,
    scan_every: usize,
    zipf: bool,
) -> Trace {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let weights: Vec<f64> = (0..n_expert)
        .map(|r| {
            if zipf {
                1.0 / f64::from(r + 1).powf(1.1)
            } else {
                1.0
            }
        })
        .collect();
    let total: f64 = weights.iter().sum();
    let mut scan = 0u32;
    let mut steps = Vec::new();
    for s in 0..n_steps {
        let ids = if scan_every > 0 && s % scan_every == scan_every - 1 {
            let ids: Vec<u16> = (0..n_used as u32)
                .map(|i| ((scan + i) % n_expert) as u16)
                .collect();
            scan = (scan + n_used as u32) % n_expert;
            ids
        } else {
            draw_ids(&mut rng, n_used, &mut |r| {
                let mut x = r.unit() * total;
                for (e, w) in weights.iter().enumerate() {
                    x -= w;
                    if x <= 0.0 {
                        return e as u16;
                    }
                }
                (n_expert - 1) as u16
            })
        };
        steps.push(vec![ids]);
    }
    decode_trace(header(1, n_expert, n_used as u32), &steps, None)
}

#[test]
fn frequency_beats_lru_on_skewed_and_ties_on_uniform() {
    let (n_expert, n_used, ram) = (128, 4, 24);
    let skewed = zipf_trace(n_expert, n_used, 20_000, 3, true);
    let lru = replay(&skewed, &cfg(0, ram, Policy::Lru, false));
    let freq = replay(&skewed, &cfg(0, ram, Policy::Freq { share: 0.5 }, false));
    eprintln!(
        "skewed: lru {:.4} freq:0.5 {:.4}",
        lru.decode.ram_hit_rate, freq.decode.ram_hit_rate
    );
    assert!(
        freq.decode.ram_hit_rate >= lru.decode.ram_hit_rate + 0.02,
        "freq {} lru {}",
        freq.decode.ram_hit_rate,
        lru.decode.ram_hit_rate
    );
    let uniform = zipf_trace(n_expert, n_used, 20_000, 0, false);
    let lru = replay(&uniform, &cfg(0, ram, Policy::Lru, false));
    let freq = replay(&uniform, &cfg(0, ram, Policy::Freq { share: 0.5 }, false));
    eprintln!(
        "uniform: lru {:.4} freq:0.5 {:.4}",
        lru.decode.ram_hit_rate, freq.decode.ram_hit_rate
    );
    assert!((freq.decode.ram_hit_rate - lru.decode.ram_hit_rate).abs() <= 0.01);
}

/// The inline selection of `Streamer::start_prefetch` before it moved into `prefetch_plan`.
fn former_inline(
    predicted: &[i32],
    n_expert: u32,
    in_compute: &LayerSlots,
    ram: &LayerSlots,
    inflight: &[Vec<u32>],
    ram_slots: usize,
) -> (Vec<u32>, Vec<u32>) {
    let mut votes = vec![0u32; n_expert as usize];
    for &e in predicted {
        if let Some(v) = usize::try_from(e).ok().and_then(|e| votes.get_mut(e)) {
            *v += 1;
        }
    }
    let mut wanted: Vec<u32> = (0..n_expert).filter(|&e| votes[e as usize] > 0).collect();
    wanted.sort_by_key(|&e| std::cmp::Reverse(votes[e as usize]));
    wanted.retain(|&e| in_compute.slot_of(e).is_none());
    let (resident, mut missing): (Vec<u32>, Vec<u32>) =
        wanted.into_iter().partition(|&e| ram.slot_of(e).is_some());
    let mut pins = resident;
    for f in inflight {
        for &e in f {
            if !pins.contains(&e) {
                pins.push(e);
            }
        }
    }
    missing.truncate(ram_slots.saturating_sub(pins.len()));
    (pins, missing)
}

#[test]
fn prefetch_plan_matches_streamer() {
    // The `tests/prefetch.rs` scenario: top-8 of 32 experts, a RAM tier of 12 slots (and 4,
    // below top-8), 8 compute slots; predictions of several tokens with repeated experts.
    let n_expert = 32;
    let mut rng = Rng(77);
    for ram_slots in [32usize, 12, 4] {
        for round in 0..200 {
            let mut compute = LayerSlots::new(n_expert, 8);
            let mut ram = LayerSlots::new(n_expert, ram_slots as u32);
            for _ in 0..rng.below(8) {
                compute.lookup(rng.below(32) as u32);
            }
            for _ in 0..rng.below(ram_slots as u64 + 4) {
                assert!(!matches!(ram.lookup(rng.below(32) as u32), Lookup::Bypass));
            }
            let n_tokens = 1 + rng.below(3) as usize;
            let predicted: Vec<i32> = (0..8 * n_tokens)
                .map(|_| {
                    rng.below(if round % 7 == 0 { 40 } else { 32 }) as i32
                        - (round % 11 == 0) as i32
                })
                .collect();
            let inflight: Vec<Vec<u32>> = (0..rng.below(3))
                .map(|_| (0..rng.below(4)).map(|_| rng.below(32) as u32).collect())
                .collect();
            let flat: Vec<u32> = inflight.iter().flatten().copied().collect();
            let want = former_inline(&predicted, n_expert, &compute, &ram, &inflight, ram_slots);
            let got = prefetch_plan(&predicted, n_expert, &compute, &ram, &flat, ram_slots);
            assert_eq!(got, want, "ram {ram_slots} round {round}");
        }
    }
}

#[test]
fn policy_names_parse_and_roundtrip() {
    for s in ["lru", "belady", "freq:0.25", "freq:1"] {
        let p = Policy::parse(s).unwrap();
        assert_eq!(Policy::parse(&p.name()).unwrap(), p);
    }
    assert!(Policy::parse("freq:0").is_err());
    assert!(Policy::parse("freq:2").is_err());
    assert!(Policy::parse("mru").is_err());
}

#[test]
fn full_hit_share_counts_layer_steps_without_a_vram_miss() {
    // Expert 3 is routed in both steps; the marker after step 0 makes it VRAM-resident, so step 0
    // had a miss and step 1 had none.
    let steps: Vec<Vec<Vec<u16>>> = [3, 3].iter().map(|&e| vec![vec![e]]).collect();
    let t = decode_trace(header(1, 8, 1), &steps, Some(0));
    let o = replay(&t, &cfg(1, 4, Policy::Lru, false));
    assert_eq!(o.decode.full_hit_share, 0.5);
    assert_eq!(o.decode.vram_share, 0.5);
}

#[test]
fn full_hit_share_is_one_with_every_expert_in_vram() {
    // A prefill step touches all four experts, then the marker makes all of them resident
    // (4 VRAM slots for 4 experts); every decode step afterwards is a full hit.
    let mut records = vec![Record::Step(LayerStep {
        step: 0,
        layer: 0,
        n_tokens: 2,
        ids: vec![0, 1, 2, 3],
        predicted: None,
        predicted2: None,
    })];
    records.push(Record::HotRefresh { step: 0 });
    for (s, e) in [2u16, 0, 3].into_iter().enumerate() {
        records.push(Record::Step(LayerStep {
            step: s as u32 + 1,
            layer: 0,
            n_tokens: 1,
            ids: vec![e],
            predicted: None,
            predicted2: None,
        }));
    }
    let t = Trace {
        header: header(1, 4, 1),
        records,
    };
    let o = replay(&t, &cfg(4, 4, Policy::Lru, false));
    assert_eq!(o.decode.full_hit_share, 1.0);
    assert_eq!(o.decode.vram_share, 1.0);
    // no VRAM slots: no step is a full hit
    let none = replay(&t, &cfg(0, 4, Policy::Lru, false));
    assert_eq!(none.decode.full_hit_share, 0.0);
}

// VRAM-tier policies (ADR 0050 (c) addendum, 2026-11-12).

fn vcfg(vram: u32, vp: VramPolicy) -> Config {
    Config {
        vram_policy: vp,
        ..cfg(vram, 4, Policy::Lru, false)
    }
}

#[test]
fn vram_policy_names_parse_back() {
    for s in ["static", "prefill", "lru", "lru:0.5", "freq", "tail:128"] {
        assert_eq!(VramPolicy::parse(s).unwrap().name(), s);
    }
    assert_eq!(VramPolicy::parse("tail").unwrap().name(), "tail:512");
    assert!(VramPolicy::parse("tail:0").is_err());
    assert!(VramPolicy::parse("tail:x").is_err());
    assert!(VramPolicy::parse("tail:").is_err());
    assert!(VramPolicy::parse("lru:1").is_err());
    assert!(VramPolicy::parse("mru").is_err());
}

#[test]
fn static_vram_policy_keeps_the_old_outcome_and_output() {
    let steps: Vec<Vec<Vec<u16>>> = [3, 3, 3, 1, 3, 2, 3]
        .iter()
        .map(|&e| vec![vec![e]])
        .collect();
    let t = decode_trace(header(1, 8, 1), &steps, Some(2));
    let o = replay(&t, &vcfg(1, VramPolicy::Static));
    assert_eq!(o.decode.vram_share, 2.0 / 7.0);
    assert_eq!(o.decode.vram_admit_bytes_per_token, None);
    let j = serde_json::to_value(&o).unwrap();
    assert!(j.get("vram_policy").is_none());
    assert!(j["decode"].get("vram_admit_bytes_per_token").is_none());
}

#[test]
fn lru_admits_a_repeated_non_hot_expert_and_counts_the_bytes() {
    // Expert 3 is routed first, then expert 5 repeats; static pins 3 at the marker and serves
    // none of the 5s from VRAM. lru admits 3 at step 0 (two hits), then 5 at step 3 (four hits).
    let steps: Vec<Vec<Vec<u16>>> = [3, 3, 3, 5, 5, 5, 5, 5]
        .iter()
        .map(|&e| vec![vec![e]])
        .collect();
    let t = decode_trace(header(1, 8, 1), &steps, Some(2));
    let st = replay(&t, &vcfg(1, VramPolicy::Static));
    let lru = replay(&t, &vcfg(1, VramPolicy::Lru { pin: 0.0 }));
    assert_eq!(st.decode.vram_share, 0.0);
    assert_eq!(lru.decode.vram_share, 6.0 / 8.0);
    assert!(lru.decode.vram_share > st.decode.vram_share);
    assert_eq!(
        lru.decode.vram_admit_bytes_per_token,
        Some(2.0 * EXPERT_BYTES as f64 / 8.0)
    );
    assert_eq!(lru.vram_policy, "lru");
}

#[test]
fn lru_never_evicts_a_pinned_expert() {
    // Two slots. The marker after step 2 pins expert 3 (pin share 0.5 of 2 slots); 5 and 7 then
    // compete for the other slot, and 3 is still resident at the last step. Unpinned, 7 would
    // evict 3 (the older of the two).
    let steps: Vec<Vec<Vec<u16>>> = [3, 3, 3, 5, 7, 7, 3]
        .iter()
        .map(|&e| vec![vec![e]])
        .collect();
    let t = decode_trace(header(1, 8, 1), &steps, Some(2));
    let pinned = replay(&t, &vcfg(2, VramPolicy::Lru { pin: 0.5 }));
    let free = replay(&t, &vcfg(2, VramPolicy::Lru { pin: 0.0 }));
    assert_eq!(pinned.decode.vram_share, 4.0 / 7.0);
    assert_eq!(free.decode.vram_share, 3.0 / 7.0);
    assert_eq!(
        pinned.decode.vram_admit_bytes_per_token,
        Some(3.0 * EXPERT_BYTES as f64 / 7.0)
    );
}

#[test]
fn freq_repicks_the_hot_set_during_decode() {
    // Expert 2 for 4 steps, then expert 5; at decode step 16 the counts favour 5.
    let ids: Vec<u16> = (0..32).map(|i| if i < 4 { 2 } else { 5 }).collect();
    let steps: Vec<Vec<Vec<u16>>> = ids.iter().map(|&e| vec![vec![e]]).collect();
    let t = decode_trace(header(1, 8, 1), &steps, None);
    let st = replay(&t, &vcfg(1, VramPolicy::Static));
    let fq = replay(&t, &vcfg(1, VramPolicy::Freq));
    assert_eq!(st.decode.vram_share, 0.0);
    assert_eq!(fq.decode.vram_share, 16.0 / 32.0);
    assert_eq!(
        fq.decode.vram_admit_bytes_per_token,
        Some(EXPERT_BYTES as f64 / 32.0)
    );
}

#[test]
fn prefill_policy_picks_the_hot_set_from_the_whole_prefill() {
    let step = |s: u32, n: u32, ids: Vec<u16>| {
        Record::Step(LayerStep {
            step: s,
            layer: 0,
            n_tokens: n,
            ids,
            predicted: None,
            predicted2: None,
        })
    };
    let mut records = vec![
        step(0, 2, vec![1, 1]),
        Record::HotRefresh { step: 0 },
        step(1, 4, vec![4, 4, 4, 4]),
    ];
    records.extend((2..5).map(|s| step(s, 1, vec![4])));
    let t = Trace {
        header: header(1, 8, 1),
        records,
    };
    let st = replay(&t, &vcfg(1, VramPolicy::Static));
    let pf = replay(&t, &vcfg(1, VramPolicy::Prefill));
    // The marker saw only expert 1; the whole prefill favours 4.
    assert_eq!(st.decode.vram_share, 0.0);
    assert_eq!(pf.decode.vram_share, 1.0);
    assert_eq!(pf.vram_policy, "prefill");
}

/// One layer of 8 experts, one routed per token: a prefill step of `prefill` tokens, then one
/// decode step per entry of `decode`.
fn tail_trace(prefill: &[u16], decode: &[u16]) -> Trace {
    let step = |s: u32, n: u32, ids: Vec<u16>| {
        Record::Step(LayerStep {
            step: s,
            layer: 0,
            n_tokens: n,
            ids,
            predicted: None,
            predicted2: None,
        })
    };
    let mut records = vec![step(0, prefill.len() as u32, prefill.to_vec())];
    records.extend(
        decode
            .iter()
            .enumerate()
            .map(|(i, &e)| step(1 + i as u32, 1, vec![e])),
    );
    Trace {
        header: header(1, 8, 1),
        records,
    }
}

#[test]
fn tail_policy_seeds_the_last_tokens_experts_most_recent_first() {
    // Counts favour 0, but the last three tokens routed 3, 1, 2. With two slots the tail seeds
    // 2 then 1 and not 3, the oldest of the three; 0 (what `prefill` pins with 1) stays out.
    let t = tail_trace(&[0, 0, 0, 0, 3, 1, 2], &[2, 1, 3, 0]);
    let tail = replay(&t, &vcfg(2, VramPolicy::Tail { tokens: 3 }));
    let pf = replay(&t, &vcfg(2, VramPolicy::Prefill));
    assert_eq!(tail.vram_policy, "tail:3");
    // Decode routes 2 and 1 (hits), then 3 and 0 (misses).
    assert_eq!(tail.decode.vram_share, 0.5);
    // `prefill` pins 0 and 1 (counts 4 and 1, ties to the lower id): one hit of 2 and 1.
    assert_eq!(pf.decode.vram_share, 0.5);
    let one = replay(&t, &vcfg(1, VramPolicy::Tail { tokens: 3 }));
    // One slot takes only the most recent expert, 2.
    assert_eq!(one.decode.vram_share, 0.25);
}

#[test]
fn tail_policy_fills_short_tails_from_the_counts() {
    // A tail of one token names expert 2; the second slot comes from the counts, expert 0.
    let t = tail_trace(&[0, 0, 0, 1, 2], &[0, 2, 1]);
    let o = replay(&t, &vcfg(2, VramPolicy::Tail { tokens: 1 }));
    assert_eq!(o.decode.vram_share, 2.0 / 3.0);
}

#[test]
fn tail_policy_sees_the_tail_across_ubatches() {
    // Two prefill steps (3 and 2 tokens); the last 3 tokens routed 7, 4, 6 across both, so two
    // slots take 6 and 4.
    let step = |s: u32, ids: Vec<u16>| {
        Record::Step(LayerStep {
            step: s,
            layer: 0,
            n_tokens: ids.len() as u32,
            ids,
            predicted: None,
            predicted2: None,
        })
    };
    let mut records = vec![step(0, vec![5, 6, 7]), step(1, vec![4, 6])];
    records.extend(
        [6, 4, 7, 5]
            .iter()
            .enumerate()
            .map(|(i, &e)| step(2 + i as u32, vec![e])),
    );
    let t = Trace {
        header: header(1, 8, 1),
        records,
    };
    let o = replay(&t, &vcfg(2, VramPolicy::Tail { tokens: 3 }));
    assert_eq!(o.decode.vram_share, 0.5);
}

proptest! {
    /// Pins never exceed the slots in either tier, and every policy sees the same pairs.
    #[test]
    fn vram_policies_keep_the_pin_invariants(seed in 1u64..u64::MAX, vram in 1u32..5) {
        let mut rng = Rng(seed);
        let mut skew = |r: &mut Rng| {
            if r.unit() < 0.5 { r.below(3) as u16 } else { r.below(8) as u16 }
        };
        let steps: Vec<Vec<Vec<u16>>> = (0..60)
            .map(|_| vec![draw_ids(&mut rng, 2, &mut skew)])
            .collect();
        let t = decode_trace(header(1, 8, 2), &steps, Some(5));
        let mut pairs = None;
        for vp in [
            VramPolicy::Static,
            VramPolicy::Prefill,
            VramPolicy::Lru { pin: 0.0 },
            VramPolicy::Lru { pin: 0.5 },
            VramPolicy::Freq,
        ] {
            let (o, bad) = replay_checked(&t, &vcfg(vram, vp));
            prop_assert_eq!(bad, 0, "{:?}", vp);
            prop_assert_eq!(*pairs.get_or_insert(o.decode.pairs), o.decode.pairs);
        }
    }
}

// RAM-tier policies across layers (ADR 0050 (c) addendum 2026-11-14).

#[test]
fn global_lru_lends_one_layers_bytes_to_another() {
    // Layer 0 cycles through 6 experts, layer 1 always routes expert 0. Per layer, 4 slots: LRU on
    // a cycle of 6 never hits in layer 0. One pool of the same bytes (8 experts) holds all 7.
    let steps: Vec<Vec<Vec<u16>>> = (0..60u16).map(|s| vec![vec![s % 6], vec![0]]).collect();
    let t = decode_trace(header(2, 8, 1), &steps, None);
    let lru = replay(&t, &cfg(0, 4, Policy::Lru, false));
    let glru = replay(&t, &cfg(0, 4, Policy::GlobalLru, false));
    assert_eq!(lru.decode.ram_hits, 59);
    assert_eq!(glru.decode.ram_hits, 120 - 7);
    assert!(glru.decode.disk_bytes_per_token < lru.decode.disk_bytes_per_token / 5.0);
    let spread = glru
        .ram_layer_residents
        .expect("global outcomes report the spread");
    assert_eq!((spread.min, spread.max), (1, 6));
    assert!(lru.ram_layer_residents.is_none());
    assert!(glru.ram_bypasses.is_none());
    let opt = replay(&t, &cfg(0, 4, Policy::GlobalBelady, false));
    assert_eq!(opt.decode.ram_hits, 120 - 7);
}

#[test]
fn existing_outcomes_gain_no_fields() {
    let steps: Vec<Vec<Vec<u16>>> = (0..8u16).map(|s| vec![vec![s % 3]]).collect();
    let t = decode_trace(header(1, 4, 1), &steps, None);
    let lru = serde_json::to_value(replay(&t, &cfg(0, 2, Policy::Lru, false))).unwrap();
    assert!(lru.get("ram_layer_residents").is_none());
    assert!(lru.get("decode_step_bytes").is_none());
    let g = serde_json::to_value(replay(&t, &cfg(0, 2, Policy::GlobalLru, false))).unwrap();
    assert!(g.get("ram_layer_residents").is_some());
    assert_eq!(g["policy"], "glru");
}

#[test]
fn decode_step_bytes_add_up_to_the_decode_bytes() {
    for seed in [3u64, 17, 99] {
        let t = prefetch_trace(seed, 40);
        for policy in [
            Policy::Lru,
            Policy::Freq { share: 0.5 },
            Policy::GlobalLru,
            Policy::GlobalFreq { share: 0.5 },
            Policy::GlobalExpected { horizon: 8 },
        ] {
            for pf in [true, false] {
                let o = replay(&t, &cfg(2, 6, policy, pf));
                assert_eq!(o.decode_step_bytes.len() as u64, o.decode.steps);
                let sum: u64 = o.decode_step_bytes.iter().sum();
                let want = o.decode.disk_bytes_per_token * o.decode.tokens as f64;
                assert!(
                    (sum as f64 - want).abs() < 1e-6,
                    "{policy:?} {pf}: {sum} {want}"
                );
                let sync: u64 = o.decode_step_sync_bytes.iter().sum();
                let want = o.decode.sync_miss_bytes_per_token * o.decode.tokens as f64;
                assert_eq!(o.decode_step_sync_bytes.len() as u64, o.decode.steps);
                assert!((sync as f64 - want).abs() < 1e-6, "{policy:?} {pf} sync");
            }
        }
    }
}

#[test]
fn global_frequency_core_helps_a_skewed_workload() {
    let (n_expert, n_used, ram) = (128, 4, 24);
    let skewed = zipf_trace(n_expert, n_used, 20_000, 3, true);
    let glru = replay(&skewed, &cfg(0, ram, Policy::GlobalLru, false));
    let core = replay(
        &skewed,
        &cfg(0, ram, Policy::GlobalFreq { share: 0.5 }, false),
    );
    eprintln!(
        "skewed: glru {:.4} gfreq:0.5 {:.4}",
        glru.decode.ram_hit_rate, core.decode.ram_hit_rate
    );
    assert!(core.decode.ram_hit_rate >= glru.decode.ram_hit_rate + 0.02);
    // One layer: the pool is the per-layer tier.
    let lru = replay(&skewed, &cfg(0, ram, Policy::Lru, false));
    assert_eq!(lru.decode.ram_hits, glru.decode.ram_hits);
}

#[test]
fn global_policy_names_parse_and_roundtrip() {
    for s in [
        "glru",
        "gbelady",
        "gfreq:0.5",
        "gfreq:1",
        "gexp:512",
        "gexp:7",
    ] {
        let p = Policy::parse(s).unwrap();
        assert_eq!(p.name(), s);
        assert_eq!(Policy::parse(&p.name()).unwrap(), p);
    }
    assert_eq!(
        Policy::parse("gexp").unwrap(),
        Policy::GlobalExpected { horizon: 512 }
    );
    assert!(Policy::parse("gexp:0").is_err());
    assert!(Policy::parse("gexp:x").is_err());
    assert!(Policy::parse("gfreq:0").is_err());
    assert!(Policy::parse("gfreq:1.5").is_err());
}

proptest! {
    /// The pool's invariants under the replay's calls, with prefetch: the budget is never
    /// exceeded and no pinned expert is evicted. Global Belady never loses to global LRU when
    /// every expert has the same size, and both see the same lookups.
    #[test]
    fn global_policies_keep_their_invariants(
        seed in 1u64..u64::MAX,
        ram in 2u32..14,
        n_steps in 4usize..50,
    ) {
        // The Belady bound below needs one chunk per layer step (the prefill step routes 6
        // experts per layer): with several, chunks follow each policy's residency.
        let t = prefetch_trace(seed, n_steps);
        for policy in [
            Policy::GlobalLru,
            Policy::GlobalFreq { share: 0.5 },
            Policy::GlobalFreq { share: 1.0 },
            Policy::GlobalExpected { horizon: 8 },
        ] {
            let (_, violations) = replay_checked(&t, &cfg(2, ram, policy, true));
            prop_assert_eq!(violations, 0, "{:?}", policy);
        }
        let ram = ram.max(6);
        let glru = replay(&t, &cfg(2, ram, Policy::GlobalLru, false));
        let opt = replay(&t, &cfg(2, ram, Policy::GlobalBelady, false));
        prop_assert_eq!(glru.decode.ram_lookups + glru.prefill.ram_lookups,
                        opt.decode.ram_lookups + opt.prefill.ram_lookups);
        prop_assert!(total_hits(&opt) >= total_hits(&glru),
            "ram {}: gbelady {} < glru {}", ram, total_hits(&opt), total_hits(&glru));
    }
}

// ---- replay version 2 (ADR 0092): per-layer counters, `--layers`, `--warm`

#[test]
fn per_layer_counters_add_up_to_the_aggregate() {
    for seed in [3u64, 17] {
        let t = prefetch_trace(seed, 30);
        let o = replay(&t, &cfg(2, 6, Policy::Lru, true));
        for ph in [&o.prefill, &o.decode] {
            assert_eq!(ph.layers.len(), 4);
            for (i, l) in ph.layers.iter().enumerate() {
                assert_eq!(l.layer as usize, i);
            }
            let pairs: u64 = ph.layers.iter().map(|l| l.pairs).sum();
            assert_eq!(pairs, ph.pairs);
            let disk: f64 = ph.layers.iter().map(|l| l.disk_bytes_per_token).sum();
            assert!((disk - ph.disk_bytes_per_token).abs() < 1e-9, "{disk}");
            let sync: f64 = ph.layers.iter().map(|l| l.sync_miss_bytes_per_token).sum();
            assert!((sync - ph.sync_miss_bytes_per_token).abs() < 1e-9);
            let mean: f64 = ph.layers.iter().map(|l| l.ram_hit_rate).sum::<f64>() / 4.0;
            assert!((mean - ph.ram_hit_rate_engine_mean).abs() < 1e-12);
        }
    }
}

#[test]
fn a_layer_span_replays_its_own_layers() {
    let t = prefetch_trace(5, 30);
    let c = cfg(2, 6, Policy::Lru, true);
    let whole = replay(&t, &c);
    let span = replay_scoped(
        &t,
        &c,
        Scope {
            layers: Some((1, 3)),
            warm: 0,
        },
    );
    for (w, s) in [
        (&whole.prefill, &span.prefill),
        (&whole.decode, &span.decode),
    ] {
        assert_eq!(s.layers.len(), 2);
        assert_eq!(
            s.tokens, w.tokens,
            "tokens are counted at the span's first layer"
        );
        for (i, l) in s.layers.iter().enumerate() {
            let full = &w.layers[1 + i];
            assert_eq!(l.layer, 1 + i as u32);
            // what the VRAM tier holds does not depend on the other layers
            assert_eq!(l.pairs, full.pairs);
            assert_eq!(l.vram_share, full.vram_share);
            assert_eq!(l.full_hit_share, full.full_hit_share);
        }
        let pairs: u64 = s.layers.iter().map(|l| l.pairs).sum();
        assert_eq!(s.pairs, pairs);
    }
}

#[test]
fn the_whole_span_is_the_whole_model() {
    let t = prefetch_trace(9, 20);
    let c = cfg(2, 6, Policy::Lru, true);
    let all = Scope {
        layers: Some((0, 4)),
        warm: 0,
    };
    assert_eq!(replay_scoped(&t, &c, all), replay(&t, &c));
}

#[test]
fn a_warm_request_leaves_a_covering_tier_read_free() {
    // 2 VRAM + 6 RAM slots hold all 8 experts: after one warm request the counted prefill
    // reads nothing, where the cold one read 12 experts (the refresh in the first pass only).
    let c = cfg(2, 6, Policy::Lru, false);
    let cold = replay(&covering_trace(0, 20), &c);
    let warm = replay_scoped(
        &covering_trace(0, 20),
        &c,
        Scope {
            layers: None,
            warm: 1,
        },
    );
    assert_eq!(prefill_bytes(&cold), 12 * EXPERT_BYTES);
    assert_eq!(prefill_bytes(&warm), 0);
    assert_eq!(warm.decode.disk_bytes_per_token, 0.0);
    // the counters are those of one request
    assert_eq!(warm.prefill.tokens, cold.prefill.tokens);
    assert_eq!(warm.decode.tokens, cold.decode.tokens);
}

#[test]
fn a_warm_request_does_not_help_a_tier_that_does_not_cover() {
    // 2 VRAM + 4 RAM slots leave 6 experts for 4 slots: the second prefill re-reads (14 above).
    let c = cfg(2, 4, Policy::Lru, false);
    let warm = replay_scoped(
        &covering_trace(0, 0),
        &c,
        Scope {
            layers: None,
            warm: 1,
        },
    );
    assert!(prefill_bytes(&warm) > 0);
}

// ---- expected uses (`gexp`): decayed routing counts plus the router's lookahead

#[test]
fn expected_uses_keep_a_hot_expert_that_lru_evicts() {
    // Expert 0 is routed every 4th step among one-off experts, 3 slots of one layer. Six one-offs
    // pass between its uses, so LRU always lost it; after two uses it outranks every one-off.
    let mut next = 1u16;
    let mut cold = || {
        next += 1;
        next - 1
    };
    let steps: Vec<Vec<Vec<u16>>> = (0..60)
        .map(|s| {
            let first = if s % 4 == 0 { 0 } else { cold() };
            vec![vec![first, cold()]]
        })
        .collect();
    let t = decode_trace(header(1, 256, 2), &steps, None);
    let glru = replay(&t, &cfg(0, 3, Policy::GlobalLru, false));
    let gexp = replay(
        &t,
        &cfg(0, 3, Policy::GlobalExpected { horizon: 64 }, false),
    );
    assert_eq!(glru.decode.ram_hits, 0);
    assert!(gexp.decode.ram_hits >= 12, "{}", gexp.decode.ram_hits);
}

#[test]
fn wrong_predictions_do_not_displace_hot_residents() {
    // Layer 1 routes the experts 0 and 1 every step and fills the pool with layer 0's. Layer 0
    // predicts two fresh experts of layer 1 each step, always wrong. A prefetch under `glru`
    // evicts layer 1's residents; under `gexp` it is refused once they have a history.
    let mut records = Vec::new();
    for s in 0..40u32 {
        let junk = (2 + 2 * s) as u16;
        records.push(Record::Step(LayerStep {
            step: s,
            layer: 0,
            n_tokens: 1,
            ids: vec![0, 1],
            predicted: Some(vec![junk, junk + 1]),
            predicted2: None,
        }));
        records.push(Record::Step(LayerStep {
            step: s,
            layer: 1,
            n_tokens: 1,
            ids: vec![0, 1],
            predicted: None,
            predicted2: None,
        }));
    }
    let t = Trace {
        header: header(2, 256, 2),
        records,
    };
    let glru = replay(&t, &cfg(0, 2, Policy::GlobalLru, true));
    let gexp = replay(&t, &cfg(0, 2, Policy::GlobalExpected { horizon: 64 }, true));
    assert!(
        gexp.decode.sync_miss_bytes_per_token * 2.0 < glru.decode.sync_miss_bytes_per_token,
        "gexp {} glru {}",
        gexp.decode.sync_miss_bytes_per_token,
        glru.decode.sync_miss_bytes_per_token
    );
    assert!(gexp.decode.prefetch_wasted < glru.decode.prefetch_wasted);
}

#[test]
fn expected_uses_replay_prefill_as_glru() {
    for seed in [3u64, 17, 99] {
        let t = prefetch_trace(seed, 30);
        for pf in [true, false] {
            let glru = replay(&t, &cfg(2, 5, Policy::GlobalLru, pf));
            let gexp = replay(&t, &cfg(2, 5, Policy::GlobalExpected { horizon: 16 }, pf));
            assert_eq!(glru.prefill, gexp.prefill, "seed {seed} prefetch {pf}");
        }
    }
}
