//! Plan validator (ADR 0006, 0027): structure, exact-once coverage, degrees, memory, formats,
//! hard hints and the phase capability table. Collects every issue, not just the first.

use crate::{
    BudgetKey, Budgets, BufferKey, BufferKind, ComputeOverride, Expanded, Format, Hints, ModelDesc,
    Phase, PhaseBudget, PhaseBytes, Placement, Plan, Replica, ShardKey, Span, Stage, UnitId,
    UnitKind,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use tetraeder_profiler::{DeviceKind, HardwareGraph, Tier};

/// Everything a plan is checked against.
#[derive(Debug, Clone, Copy)]
pub struct Context<'a> {
    pub hw: &'a HardwareGraph,
    pub model: &'a ModelDesc,
    /// Phase of the executing engine.
    pub phase: Phase,
    /// Measured reserve per device id (CUDA context, workspaces, compositor); missing ids
    /// reserve 0.
    pub reserve: &'a BTreeMap<String, u64>,
    pub hints: Option<&'a Hints>,
}

/// Where in the plan an issue sits: replica and stage indices when known.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct At {
    pub replica: u32,
    pub stage: Option<u32>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Issue {
    /// `plan.model` differs from `ModelDesc::name`.
    WrongModel {
        plan: String,
        model: String,
    },
    NoReplicas,
    /// Stage spans do not tile `0..layers` in order, or a span is empty.
    Spans {
        at: At,
        detail: String,
    },
    UnknownDevice {
        at: At,
        device: String,
    },
    /// A compute device that is not a CPU or GPU.
    CannotCompute {
        at: At,
        device: String,
    },
    /// A compute device outside the stage's device group.
    NotInGroup {
        at: At,
        device: String,
    },
    /// An assign rule that selects no unit of its stage.
    EmptySelection {
        at: At,
        rule: usize,
    },
    /// A unit selected by more than one rule, or in more than one stage.
    Duplicate {
        at: At,
        unit: UnitId,
    },
    /// Complete plans only: a unit no rule selects.
    Missing {
        replica: u32,
        unit: UnitId,
    },
    /// Wrong number of homes (or compute devices) for the unit's kind and the stage's degree.
    ShardCount {
        at: At,
        unit: UnitId,
        expected: String,
        got: usize,
    },
    /// Tensor-parallel shards of one unit compute on the same device.
    SharedShardDevice {
        at: At,
        unit: UnitId,
        device: String,
    },
    /// A degree does not divide what it splits (`what` is heads, kv_heads, experts or devices).
    Degree {
        at: At,
        degree: &'static str,
        value: u32,
        what: &'static str,
        n: u32,
    },
    /// With `ep > 1`, a layer's experts are not spread evenly over `ep` compute devices.
    ExpertSpread {
        at: At,
        layer: u32,
        detail: String,
    },
    /// Complete plans only: an open field (`what` names it).
    Open {
        at: At,
        what: &'static str,
    },
    MemoryExceeded {
        device: String,
        used: u64,
        capacity: u64,
        reserve: u64,
    },
    /// A phase budget that does not fit the stage's slot and workspace arenas on its device
    /// (KV cannot be borrowed), or is given twice for a device.
    PhaseBudget {
        at: At,
        device: String,
        phase: &'static str,
        detail: String,
    },
    /// Weights, KV and a phase's slot and workspace bytes together exceed capacity minus
    /// reserve.
    PhaseMemoryExceeded {
        device: String,
        phase: &'static str,
        used: u64,
        capacity: u64,
        reserve: u64,
    },
    /// Format more precise than the source: conversion only goes downward (ADR 0024).
    Upconvert {
        unit: UnitId,
        source: Format,
        target: Format,
    },
    /// A role format whose role is more precise than the role's source format.
    RoleUpconvert {
        unit: UnitId,
        role: String,
        source: Format,
        target: Format,
    },
    /// `role_formats` of a rule names a role none of the unit kinds it selects has.
    UnknownRole {
        at: At,
        rule: usize,
        role: String,
    },
    /// Experts of one layer differ in format (per role, or per unit without roles); no phase
    /// executes that yet (ADR 0047).
    PerExpertFormats {
        at: At,
        layer: u32,
    },
    /// A `kv_format` pair no flash-attention kernel supports, or on a rule that selects no
    /// attention unit (ADR 0050 b).
    KvFormat {
        at: At,
        rule: usize,
        detail: String,
    },
    /// A slot cache in a stage of a dense model or on an unknown device.
    SlotCache {
        at: At,
        detail: String,
    },
    /// A home on a device that cannot compute and no compute device given.
    NoCompute {
        at: At,
        unit: UnitId,
    },
    /// A field the executing phase cannot run (`field` names it).
    Phase {
        phase: Phase,
        field: &'static str,
    },
    /// A shape the Phase 5 executor cannot run (ADR 0069 capability table, ADR 0070); `rule`
    /// names the rule.
    Shape {
        at: At,
        rule: &'static str,
        detail: String,
    },
    /// A hard hint does not hold.
    Hint {
        detail: String,
    },
    /// A stage whose device group spans nodes (ADR 0091: no group spans nodes).
    StageSpansNodes {
        at: At,
        nodes: Vec<String>,
    },
    /// A unit homed or computed on a node `forbid node` rules out.
    ForbiddenNode {
        at: At,
        node: String,
    },
    /// A device on another node than its stage that none of the two allowed cases covers: the
    /// head unit on the leader's node, an expert homed and computed on one node whose OS and the
    /// stage's are both Linux (ADR 0091).
    CrossNode {
        at: At,
        device: String,
        detail: String,
    },
}

impl fmt::Display for Issue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for Issue {}

/// Bytes of one slot arena of `slots` slots per layer over `layers`: the engine allocates the
/// slots of each layer at that layer's own expert size, so the arena is `slots` times the sum of
/// the layers' largest expert (`layer_max_expert`). A layer without an expert unit counts at
/// the stage's largest, so a uniform model gives `slots x layers x expert` as before. The
/// validator and the planner's `stage_memory` both use it (tree node
/// `planner-validator-per-layer-sizes`).
pub fn slot_cache_bytes(slots: u32, layers: Span, layer_max_expert: &BTreeMap<u32, u64>) -> u64 {
    let stage_max = layer_max_expert.values().copied().max().unwrap_or(0);
    let rows = (layers.0..layers.1).fold(0u64, |acc, l| {
        acc.saturating_add(layer_max_expert.get(&l).copied().unwrap_or(stage_max))
    });
    u64::from(slots).saturating_mul(rows)
}

/// Validate a complete plan; on success returns its expanded form.
pub fn validate(plan: &Plan, ctx: &Context) -> Result<Expanded, Vec<Issue>> {
    let (issues, expanded) = Checker::new(plan, ctx, true).run();
    if issues.is_empty() {
        Ok(expanded)
    } else {
        Err(issues)
    }
}

/// Validate a partial plan: only the fields that are set.
pub fn validate_partial(plan: &Plan, ctx: &Context) -> Result<(), Vec<Issue>> {
    let (issues, _) = Checker::new(plan, ctx, false).run();
    if issues.is_empty() {
        Ok(())
    } else {
        Err(issues)
    }
}

fn divides(d: u32, n: u32) -> bool {
    d != 0 && n.is_multiple_of(d)
}

struct Checker<'a> {
    plan: &'a Plan,
    ctx: Context<'a>,
    complete: bool,
    issues: Vec<Issue>,
    /// Phase fields hit so far, each once.
    fields: Vec<&'static str>,
    exp: Expanded,
    unknown: BTreeSet<(u32, Option<u32>, String)>,
    remote: bool,
    /// Nodes of the devices the plan names (`""` is the local node).
    nodes: BTreeSet<String>,
    /// Node of the current replica's first stage, where its head unit may compute.
    leader: String,
}

impl<'a> Checker<'a> {
    fn new(plan: &'a Plan, ctx: &Context<'a>, complete: bool) -> Self {
        Self {
            plan,
            ctx: *ctx,
            complete,
            issues: Vec::new(),
            fields: Vec::new(),
            exp: Expanded {
                knobs: plan.knobs,
                ..Default::default()
            },
            unknown: BTreeSet::new(),
            remote: false,
            nodes: BTreeSet::new(),
            leader: String::new(),
        }
    }

    fn flag_if(&mut self, cond: bool, field: &'static str) {
        if cond && !self.fields.contains(&field) {
            self.fields.push(field);
        }
    }

    /// Note a device the plan names: unknown ids are issues, remote ones need Phase 6.
    fn named(&mut self, at: At, device: &str) {
        match self.ctx.hw.device(device) {
            None => {
                if self
                    .unknown
                    .insert((at.replica, at.stage, device.to_string()))
                {
                    self.issues.push(Issue::UnknownDevice {
                        at,
                        device: device.to_string(),
                    });
                }
            }
            Some(d) => {
                self.remote |= d.tier == Tier::Remote;
                self.nodes.insert(d.node.clone().unwrap_or_default());
            }
        }
    }

    fn run(mut self) -> (Vec<Issue>, Expanded) {
        let (plan, ctx) = (self.plan, self.ctx);
        let multi_node = ctx.phase.capabilities().multi_node;
        if plan.model != ctx.model.name {
            self.issues.push(Issue::WrongModel {
                plan: plan.model.clone(),
                model: ctx.model.name.clone(),
            });
        }
        if plan.replicas.is_empty() {
            self.issues.push(Issue::NoReplicas);
        }
        self.flag_if(plan.replicas.len() > 1 && !multi_node, "multi_node");
        for (r, rep) in plan.replicas.iter().enumerate() {
            self.replica(r as u32, rep);
        }
        self.flag_if(
            (self.remote || self.nodes.len() > 1) && !multi_node,
            "multi_node",
        );
        self.memory();
        self.phase_memory();
        self.hints();
        for field in std::mem::take(&mut self.fields) {
            self.issues.push(Issue::Phase {
                phase: ctx.phase,
                field,
            });
        }
        (self.issues, self.exp)
    }

    fn replica(&mut self, r: u32, rep: &Replica) {
        let model = self.ctx.model;
        self.spans(r, rep);
        self.leader = rep
            .stages
            .first()
            .and_then(|st| st.devices.first())
            .and_then(|d| self.ctx.hw.device(d))
            .and_then(|d| d.node.clone())
            .unwrap_or_default();
        let mut selected = BTreeSet::new();
        let n = rep.stages.len();
        for (s, st) in rep.stages.iter().enumerate() {
            self.stage(r, s as u32, (s == 0, s + 1 == n), st, &mut selected);
        }
        if self.complete {
            for u in model.units() {
                if !selected.contains(&u) {
                    self.issues.push(Issue::Missing {
                        replica: r,
                        unit: u,
                    });
                }
            }
        }
    }

    fn spans(&mut self, r: u32, rep: &Replica) {
        let layers = self.ctx.model.layers;
        let mut next = 0;
        for (s, st) in rep.stages.iter().enumerate() {
            let at = At {
                replica: r,
                stage: Some(s as u32),
            };
            if st.layers.is_empty() {
                let detail = format!("empty span {}..{}", st.layers.0, st.layers.1);
                self.issues.push(Issue::Spans { at, detail });
            }
            if st.layers.0 != next {
                let detail = format!("starts at layer {}, expected {next}", st.layers.0);
                self.issues.push(Issue::Spans { at, detail });
            }
            next = st.layers.1;
        }
        if next != layers || rep.stages.is_empty() {
            let at = At {
                replica: r,
                stage: None,
            };
            let detail = format!("stages end at layer {next}, model has {layers}");
            self.issues.push(Issue::Spans { at, detail });
        }
    }

    /// A Phase 5 shape issue, once per stage and rule.
    fn shape(
        &mut self,
        seen: &mut BTreeSet<&'static str>,
        at: At,
        rule: &'static str,
        detail: String,
    ) {
        if seen.insert(rule) {
            self.issues.push(Issue::Shape { at, rule, detail });
        }
    }

    fn degrees(&mut self, at: At, st: &Stage) {
        let model = self.ctx.model;
        let devices = st.devices.len() as u32;
        let mut bad = |degree, value, what, n| {
            self.issues.push(Issue::Degree {
                at,
                degree,
                value,
                what,
                n,
            });
        };
        if let Some(tp) = st.tp {
            for (what, n) in [("heads", model.heads), ("kv_heads", model.kv_heads)] {
                if !divides(tp, n) {
                    bad("tp", tp, what, n);
                }
            }
            if devices > 0 && !divides(tp, devices) {
                bad("tp", tp, "devices", devices);
            }
        }
        if let Some(ep) = st.ep {
            if (model.experts == 0 && ep > 1) || !divides(ep, model.experts) {
                bad("ep", ep, "experts", model.experts);
            }
            if devices > 0 && !divides(ep, devices) {
                bad("ep", ep, "devices", devices);
            }
        }
    }

    fn stage(
        &mut self,
        r: u32,
        s: u32,
        (first, last): (bool, bool),
        st: &Stage,
        selected: &mut BTreeSet<UnitId>,
    ) {
        let ctx = self.ctx;
        let (model, hw) = (ctx.model, ctx.hw);
        let caps = ctx.phase.capabilities();
        let at = At {
            replica: r,
            stage: Some(s),
        };

        for d in &st.devices {
            self.named(at, d);
        }
        for a in &st.assign {
            for d in a.home.iter().chain(&a.compute).flatten() {
                self.named(at, d);
            }
        }
        for d in st.kv.iter().flatten().chain(&st.workspace) {
            self.named(at, &d.device);
        }
        for c in &st.expert_cache {
            self.named(at, &c.device);
        }
        for b in &st.phase_budgets {
            self.named(at, &b.device);
        }

        let mut group_nodes: Vec<&str> = Vec::new();
        for d in st.devices.iter().filter_map(|d| hw.device(d)) {
            let n = d.node.as_deref().unwrap_or("");
            if !group_nodes.contains(&n) {
                group_nodes.push(n);
            }
        }
        if group_nodes.len() > 1 {
            let nodes = group_nodes.iter().map(|n| (*n).to_string()).collect();
            self.issues.push(Issue::StageSpansNodes { at, nodes });
        }
        self.node_rules(at, st);
        // With no device group the stage has no node, so `node_rules` and the leader check have
        // nothing to compare against: a stage that names a node's devices needs its group.
        if !self.complete && st.devices.is_empty() && self.names_node_device(st) {
            self.issues.push(Issue::Open {
                at,
                what: "devices",
            });
        }

        if self.complete {
            let mut open = Vec::new();
            for (is_open, what) in [
                (st.devices.is_empty(), "devices"),
                (st.tp.is_none(), "tp"),
                (st.ep.is_none(), "ep"),
                (st.kv.is_none(), "kv"),
            ] {
                if is_open {
                    open.push(what);
                }
            }
            for a in &st.assign {
                if a.home.is_none() {
                    open.push("home");
                }
                if a.format.is_none() {
                    open.push("format");
                }
            }
            self.issues
                .extend(open.into_iter().map(|what| Issue::Open { at, what }));
        }

        self.degrees(at, st);
        self.flag_if(
            (st.tp.unwrap_or(1) > 1 || st.ep.unwrap_or(1) > 1) && !caps.tp_ep,
            "tp_ep",
        );
        // Phase 5 executor shapes (ADR 0069, 0070).
        let p5 = caps.tp_ep && !caps.multi_gpu_cpu_compute;
        // "More than one GPU": a GPU plus the CPU is today's hybrid stage and stays valid.
        let gpus = st
            .devices
            .iter()
            .filter(|d| hw.device(d).is_some_and(|d| d.kind == DeviceKind::Gpu))
            .count();
        let multi = p5 && gpus > 1;
        let mut shape_seen: BTreeSet<&'static str> = BTreeSet::new();
        if p5
            && let (Some(tp), Some(ep)) = (st.tp, st.ep)
            && ep > 1
            && tp != ep
        {
            let detail = format!("ep = {ep} needs tp = ep, got tp = {tp}");
            self.shape(&mut shape_seen, at, "ep_needs_tp", detail);
        }
        if multi {
            if let Some(d) = st
                .devices
                .iter()
                .find(|d| hw.device(d).is_some_and(|d| d.kind == DeviceKind::Cpu))
            {
                let detail = format!("the group of {gpus} GPUs includes CPU {d}");
                self.shape(&mut shape_seen, at, "multi_gpu_cpu_compute", detail);
            }
            if !st.expert_cache.is_empty() {
                let detail = "a stage of several GPUs has no slot cache".to_string();
                self.shape(&mut shape_seen, at, "multi_gpu_slot_cache", detail);
            }
        }
        self.flag_if(
            !st.phase_budgets.is_empty() && !caps.phase_budgets,
            "phase_budgets",
        );
        self.flag_if(
            !st.expert_cache.is_empty() && !caps.expert_tiers,
            "expert_tiers",
        );

        for (i, a) in st.assign.iter().enumerate() {
            let kinds: &[UnitKind] = if a.units.kinds.is_empty() {
                &UnitKind::ALL
            } else {
                &a.units.kinds
            };
            if let Some(kv) = a.kv_format {
                let detail = if !kv.is_allowed() {
                    Some(format!("{kv} is not one of the supported KV format pairs"))
                } else if !kinds.contains(&UnitKind::Attn) || a.units.experts.is_some() {
                    Some("the rule selects no attention unit".to_string())
                } else {
                    None
                };
                if let Some(detail) = detail {
                    self.issues.push(Issue::KvFormat {
                        at,
                        rule: i,
                        detail,
                    });
                }
            }
            for role in a.role_formats.keys() {
                if !kinds.iter().any(|k| k.roles().contains(&role.as_str())) {
                    self.issues.push(Issue::UnknownRole {
                        at,
                        rule: i,
                        role: role.clone(),
                    });
                }
            }
        }

        let rules = st.assign.len();
        let mut first_unit: Vec<Option<UnitId>> = vec![None; rules];
        // Once per (rule, unit kind): the format check (true) and the shard count check (false).
        let mut checked: BTreeSet<(usize, UnitKind, bool)> = BTreeSet::new();
        let mut checked_roles: BTreeSet<(usize, UnitKind, String)> = BTreeSet::new();
        type ExpertFormats = (Option<Format>, BTreeMap<String, Format>);
        let mut expert_formats: BTreeMap<u32, ExpertFormats> = BTreeMap::new();
        let mut mixed_layers: BTreeSet<u32> = BTreeSet::new();
        // The largest expert of each layer of the stage, in the rule's format (slot arenas).
        let mut layer_max_expert: BTreeMap<u32, u64> = BTreeMap::new();
        let mut expert_compute: BTreeMap<(u32, u32), String> = BTreeMap::new();

        for u in model.units() {
            let in_stage = match u {
                UnitId::Embed => first,
                UnitId::Head => last,
                _ => u.layer().is_some_and(|l| st.layers.contains(l)),
            };
            if !in_stage {
                continue;
            }
            let hit: Vec<usize> = (0..rules)
                .filter(|&i| st.assign[i].units.matches(u))
                .collect();
            for &i in &hit {
                first_unit[i].get_or_insert(u);
            }
            let Some(&fi) = hit.first() else { continue };
            let fresh = selected.insert(u);
            if hit.len() > 1 || !fresh {
                self.issues.push(Issue::Duplicate { at, unit: u });
            }
            let Some(size) = model.size(u) else { continue };
            if !fresh {
                continue;
            }
            let a = &st.assign[fi];
            let kind = u.kind();

            for (i, home) in a.home.iter().flatten().enumerate() {
                let comp = a.compute.as_ref().and_then(|c| c.get(i)).unwrap_or(home);
                let disk = hw.device(home).is_some_and(|d| d.kind == DeviceKind::Disk);
                self.flag_if(
                    disk && (!caps.expert_tiers || (kind != UnitKind::Expert && ctx.phase.0 < 5)),
                    "expert_tiers",
                );
                let moved = match caps.compute_override {
                    ComputeOverride::None => true,
                    ComputeOverride::ExpertsOnly => kind != UnitKind::Expert,
                    ComputeOverride::Any => false,
                };
                self.flag_if(comp != home && moved, "compute_override");
                if p5 && comp != home && (kind != UnitKind::Expert || multi) {
                    let detail = format!("{u} homed on {home} computes on {comp}");
                    self.shape(&mut shape_seen, at, "compute_is_home", detail);
                }
                if multi {
                    let kind_of = |d: &str| hw.device(d).map(|d| d.kind);
                    if kind_of(comp) == Some(DeviceKind::Cpu) {
                        let detail = format!("{u} computes on CPU {comp}");
                        self.shape(&mut shape_seen, at, "multi_gpu_cpu_compute", detail);
                    }
                    if kind == UnitKind::Expert && kind_of(home) != Some(DeviceKind::Gpu) {
                        let detail = format!("expert {u} is homed on {home}, not a GPU");
                        self.shape(&mut shape_seen, at, "multi_gpu_expert_home", detail);
                    }
                }
            }
            if size.roles.is_empty() {
                if let Some(f) = a.format {
                    self.flag_if(
                        f != size.source_format && !caps.convert_formats,
                        "format_conversion",
                    );
                    if !size.source_format.at_least(f) && checked.insert((fi, kind, true)) {
                        self.issues.push(Issue::Upconvert {
                            unit: u,
                            source: size.source_format,
                            target: f,
                        });
                    }
                }
            } else {
                for role in &size.roles {
                    let Some(f) = a.role_formats.get(&role.name).copied().or(a.format) else {
                        continue;
                    };
                    self.flag_if(
                        f != role.source_format && !caps.convert_formats,
                        "format_conversion",
                    );
                    let new = checked_roles.insert((fi, kind, role.name.clone()));
                    if !role.source_format.at_least(f) && new {
                        self.issues.push(Issue::RoleUpconvert {
                            unit: u,
                            role: role.name.clone(),
                            source: role.source_format,
                            target: f,
                        });
                    }
                }
            }
            let Some(home) = &a.home else { continue };
            let of = home.len();
            if checked.insert((fi, kind, false)) {
                let (ok, expected) = match (kind, st.tp) {
                    // ep = 1 with tp > 1: an expert is cut like the rest (ADR 0070).
                    (UnitKind::Expert, Some(tp)) if p5 && tp > 1 && st.ep.unwrap_or(1) == 1 => {
                        (of == tp as usize, format!("tp = {tp}"))
                    }
                    (UnitKind::Expert, _) => (of == 1, "1".to_string()),
                    (UnitKind::Attn | UnitKind::Mlp, Some(tp)) => {
                        (of == tp as usize, format!("tp = {tp}"))
                    }
                    (UnitKind::Embed | UnitKind::Head, Some(tp)) => {
                        (of == 1 || of == tp as usize, format!("1 or tp = {tp}"))
                    }
                    (_, None) => (of >= 1, "at least 1".to_string()),
                };
                if !ok || of == 0 {
                    self.issues.push(Issue::ShardCount {
                        at,
                        unit: u,
                        expected,
                        got: of,
                    });
                }
            }
            let (Some(format), true) = (a.format, of > 0) else {
                continue;
            };
            let bytes = size.bytes_with(format, &a.role_formats).div_ceil(of as u64);
            let roles = size.role_formats(format, &a.role_formats);
            if let UnitId::Expert(l, _) = u {
                let key = (size.roles.is_empty().then_some(format), roles.clone());
                let first = expert_formats.entry(l).or_insert_with(|| key.clone());
                if *first != key && mixed_layers.insert(l) && !caps.per_expert_formats {
                    self.issues.push(Issue::PerExpertFormats { at, layer: l });
                }
            }
            for (i, h) in home.iter().enumerate() {
                let comp = a.compute.as_ref().and_then(|c| c.get(i)).unwrap_or(h);
                let key = ShardKey {
                    replica: r,
                    unit: u,
                    shard: i as u32,
                    of: of as u32,
                };
                let placement = Placement {
                    stage: s,
                    home: h.clone(),
                    compute: comp.clone(),
                    format,
                    roles: roles.clone(),
                    bytes,
                };
                if i == 0
                    && let UnitId::Expert(l, e) = u
                {
                    let m = layer_max_expert.entry(l).or_default();
                    *m = (*m).max(bytes);
                    expert_compute.insert((l, e), comp.clone());
                }
                self.exp.shards.insert(key, placement);
            }
        }

        self.rule_checks(at, st, &first_unit);
        self.buffers(r, s, st, &layer_max_expert);
        self.budgets(r, s, st);
        self.expert_spread(at, st, &expert_compute);
    }

    /// Checks that depend on the rule, not the unit; `first_unit` is the first unit it selects.
    fn rule_checks(&mut self, at: At, st: &Stage, first_unit: &[Option<UnitId>]) {
        let hw = self.ctx.hw;
        for (i, a) in st.assign.iter().enumerate() {
            let Some(fu) = first_unit[i] else {
                self.issues.push(Issue::EmptySelection { at, rule: i });
                continue;
            };
            // (device, given as compute device)
            let mut eff: Vec<(&str, bool)> = Vec::new();
            if let Some(c) = &a.compute {
                if let Some(h) = &a.home
                    && h.len() != c.len()
                {
                    self.issues.push(Issue::ShardCount {
                        at,
                        unit: fu,
                        expected: format!("{} compute devices, as many as homes", h.len()),
                        got: c.len(),
                    });
                }
                eff.extend(c.iter().map(|d| (d.as_str(), true)));
            } else if let Some(h) = &a.home {
                eff.extend(h.iter().map(|d| (d.as_str(), false)));
            }
            for &(d, given) in &eff {
                let Some(dev) = hw.device(d) else { continue };
                if dev.kind == DeviceKind::Disk {
                    self.issues.push(if given {
                        Issue::CannotCompute {
                            at,
                            device: d.to_string(),
                        }
                    } else {
                        Issue::NoCompute { at, unit: fu }
                    });
                } else if !st.devices.is_empty() && !st.devices.iter().any(|g| g == d) {
                    // Another node's devices are judged by `node_rules`.
                    let stage_node = st
                        .devices
                        .iter()
                        .find_map(|g| hw.device(g))
                        .map(|g| &g.node);
                    if stage_node.is_none_or(|n| *n == dev.node) {
                        self.issues.push(Issue::NotInGroup {
                            at,
                            device: d.to_string(),
                        });
                    }
                }
            }
            if a.home.as_ref().is_some_and(|h| h.len() > 1) {
                let mut seen = BTreeSet::new();
                if let Some((d, _)) = eff.iter().find(|(d, _)| !seen.insert(*d)) {
                    self.issues.push(Issue::SharedShardDevice {
                        at,
                        unit: fu,
                        device: d.to_string(),
                    });
                }
            }
        }
    }

    /// A device of some node (ADR 0091) named by a rule or a buffer of `st`.
    fn names_node_device(&self, st: &Stage) -> bool {
        let rules = st
            .assign
            .iter()
            .flat_map(|a| a.home.iter().chain(&a.compute).flatten());
        let buffers = (st.kv.iter().flatten().map(|b| &b.device))
            .chain(st.workspace.iter().map(|b| &b.device))
            .chain(st.expert_cache.iter().map(|c| &c.device))
            .chain(st.phase_budgets.iter().map(|b| &b.device));
        rules
            .chain(buffers)
            .any(|d| self.ctx.hw.node_of(d).is_some())
    }

    /// Everything a stage names is on its node (ADR 0091), except two cases: the head unit's
    /// rule on the leader's node, and an expert rule whose home and compute are both on one other
    /// node, Linux on both (ADR 0008). KV, workspace, slot caches and phase budgets never leave
    /// the node.
    fn node_rules(&mut self, at: At, st: &Stage) {
        let hw = self.ctx.hw;
        let Some(here) = st.devices.iter().find_map(|d| hw.device(d)) else {
            return;
        };
        let key = |d: &tetraeder_profiler::Device| d.node.clone().unwrap_or_default();
        let linux = |d: &tetraeder_profiler::Device| d.os.as_deref() == Some("linux");
        let mut found: Vec<(String, String)> = Vec::new();
        let buffers = (st.kv.iter().flatten().map(|b| &b.device))
            .chain(st.workspace.iter().map(|b| &b.device))
            .chain(st.expert_cache.iter().map(|c| &c.device))
            .chain(st.phase_budgets.iter().map(|b| &b.device));
        for id in buffers {
            if hw.device(id).is_some_and(|d| key(d) != key(here)) {
                found.push((
                    id.clone(),
                    "KV, workspace and slot caches stay on the stage's node".into(),
                ));
            }
        }
        for a in &st.assign {
            let devs: Vec<&tetraeder_profiler::Device> = a
                .home
                .iter()
                .chain(&a.compute)
                .flatten()
                .filter_map(|d| hw.device(d))
                .collect();
            let Some(away) = devs.iter().find(|d| key(d) != key(here)) else {
                continue;
            };
            let kinds = a.units.kinds.as_slice();
            let verdict = if kinds == [UnitKind::Head] {
                if devs.iter().all(|d| key(d) == self.leader) {
                    Ok(())
                } else {
                    Err(format!(
                        "the head unit may use only the leader's node {:?}",
                        self.leader
                    ))
                }
            } else if kinds == [UnitKind::Expert] {
                if !devs.iter().all(|d| key(d) == key(away)) {
                    Err("an expert's home and compute stay on one node".to_string())
                } else if linux(here) && linux(away) {
                    Ok(())
                } else {
                    Err(
                        "experts compute on another node only between Linux nodes (ADR 0008)"
                            .to_string(),
                    )
                }
            } else {
                Err("only the head unit and experts may use another node's devices".to_string())
            };
            if let Err(detail) = verdict {
                found.push((away.id.clone(), detail));
            }
        }
        for (device, detail) in found {
            self.issues.push(Issue::CrossNode { at, device, detail });
        }
    }

    fn buffers(&mut self, r: u32, s: u32, st: &Stage, layer_max_expert: &BTreeMap<u32, u64>) {
        let at = At {
            replica: r,
            stage: Some(s),
        };
        let moe = self.ctx.model.is_moe();
        let mut add = |kind, device: &str, bytes: u64| {
            let key = BufferKey {
                replica: r,
                stage: s,
                kind,
                device: device.to_string(),
            };
            let total = self.exp.buffers.entry(key).or_default();
            *total = total.saturating_add(bytes);
        };
        for d in st.kv.iter().flatten() {
            add(BufferKind::Kv, &d.device, d.bytes);
        }
        for d in &st.workspace {
            add(BufferKind::Workspace, &d.device, d.bytes);
        }
        for c in &st.expert_cache {
            if moe {
                let bytes = slot_cache_bytes(c.slots, st.layers, layer_max_expert);
                add(BufferKind::SlotCache, &c.device, bytes);
            } else {
                self.issues.push(Issue::SlotCache {
                    at,
                    detail: format!("slot cache on {} in a dense model", c.device),
                });
            }
        }
    }

    /// Phase budgets of every device with a slot or workspace arena in the stage; the arena
    /// sizes where the plan gives none. Complete plans also check them against the arenas.
    fn budgets(&mut self, r: u32, s: u32, st: &Stage) {
        let at = At {
            replica: r,
            stage: Some(s),
        };
        let arena = |exp: &Expanded, kind, device: &str| {
            let key = BufferKey {
                replica: r,
                stage: s,
                kind,
                device: device.to_string(),
            };
            exp.buffers.get(&key).copied().unwrap_or(0)
        };
        let mut devices: BTreeSet<&str> = self
            .exp
            .buffers
            .keys()
            .filter(|k| {
                (k.replica, k.stage) == (r, s)
                    && matches!(k.kind, BufferKind::Workspace | BufferKind::SlotCache)
            })
            .map(|k| k.device.as_str())
            .collect();
        let mut explicit: BTreeMap<&str, &PhaseBudget> = BTreeMap::new();
        let mut found = Vec::new();
        for b in &st.phase_budgets {
            if explicit.insert(&b.device, b).is_some() {
                found.push(Issue::PhaseBudget {
                    at,
                    device: b.device.clone(),
                    phase: "both",
                    detail: "given twice".into(),
                });
            }
            devices.insert(&b.device);
        }
        let mut out = Vec::new();
        for dev in devices {
            let slots = arena(&self.exp, BufferKind::SlotCache, dev);
            let ws = arena(&self.exp, BufferKind::Workspace, dev);
            let pool = slots.saturating_add(ws);
            let same = PhaseBytes {
                slots,
                workspace: ws,
            };
            let (prefill, decode) = explicit
                .get(dev)
                .map_or((same, same), |b| (b.prefill, b.decode));
            if self.complete && self.ctx.hw.device(dev).is_some() {
                for (phase, b) in [("prefill", prefill), ("decode", decode)] {
                    let total = b.slots.saturating_add(b.workspace);
                    let detail = if b.slots > slots {
                        format!("{} slot bytes, the slot arena has {slots}", b.slots)
                    } else if total > pool {
                        format!("{total} slot and workspace bytes, the arenas hold {pool}")
                    } else {
                        continue;
                    };
                    found.push(Issue::PhaseBudget {
                        at,
                        device: dev.to_string(),
                        phase,
                        detail,
                    });
                }
            }
            let key = BudgetKey {
                replica: r,
                stage: s,
                device: dev.to_string(),
            };
            out.push((key, Budgets { prefill, decode }));
        }
        self.issues.extend(found);
        self.exp.budgets.extend(out);
    }

    fn expert_spread(&mut self, at: At, st: &Stage, compute: &BTreeMap<(u32, u32), String>) {
        let model = self.ctx.model;
        let Some(ep) = st.ep.filter(|&ep| ep > 1) else {
            return;
        };
        if !divides(ep, model.experts) {
            return;
        }
        for l in st.layers.0..st.layers.1.min(model.layers) {
            let mut counts: BTreeMap<&str, u32> = BTreeMap::new();
            for e in 0..model.experts {
                if let Some(d) = compute.get(&(l, e)) {
                    *counts.entry(d).or_default() += 1;
                }
            }
            if counts.values().sum::<u32>() != model.experts {
                continue;
            }
            let each = model.experts / ep;
            if counts.len() != ep as usize || counts.values().any(|&c| c != each) {
                self.issues.push(Issue::ExpertSpread {
                    at,
                    layer: l,
                    detail: format!("want {each} experts on each of {ep} devices, got {counts:?}"),
                });
            }
        }
    }

    fn memory(&mut self) {
        for (dev, used) in self.exp.memory_per_device() {
            let Some(d) = self.ctx.hw.device(&dev) else {
                continue;
            };
            let reserve = self.ctx.reserve.get(&dev).copied().unwrap_or(0);
            if used > d.capacity_bytes.saturating_sub(reserve) {
                self.issues.push(Issue::MemoryExceeded {
                    device: dev,
                    used,
                    capacity: d.capacity_bytes,
                    reserve,
                });
            }
        }
    }

    /// Per phase: weights and KV plus the phase's slot and workspace bytes, on devices with an
    /// explicit budget. Without one a phase equals the arenas and `memory` covers it.
    fn phase_memory(&mut self) {
        let devices: BTreeSet<&str> = (self.plan.replicas.iter())
            .flat_map(|rep| &rep.stages)
            .flat_map(|st| &st.phase_budgets)
            .map(|b| b.device.as_str())
            .collect();
        for dev in devices {
            let Some(d) = self.ctx.hw.device(dev) else {
                continue;
            };
            let mut fixed = 0u64;
            for p in self.exp.shards.values().filter(|p| p.home == dev) {
                fixed = fixed.saturating_add(p.bytes);
            }
            for (k, b) in &self.exp.buffers {
                if k.device == dev && k.kind == BufferKind::Kv {
                    fixed = fixed.saturating_add(*b);
                }
            }
            let reserve = self.ctx.reserve.get(dev).copied().unwrap_or(0);
            let limit = d.capacity_bytes.saturating_sub(reserve);
            for phase in ["prefill", "decode"] {
                let mut used = fixed;
                for (_, b) in self.exp.budgets.iter().filter(|(k, _)| k.device == dev) {
                    let p = if phase == "prefill" {
                        b.prefill
                    } else {
                        b.decode
                    };
                    used = used.saturating_add(p.slots).saturating_add(p.workspace);
                }
                if used > limit {
                    self.issues.push(Issue::PhaseMemoryExceeded {
                        device: dev.to_string(),
                        phase,
                        used,
                        capacity: d.capacity_bytes,
                        reserve,
                    });
                }
            }
        }
    }

    fn hints(&mut self) {
        let Some(h) = self.ctx.hints else { return };
        let hw = self.ctx.hw;
        let shards = &self.exp.shards;
        let mut out = Vec::new();
        let mut report = |label: String, bad: Vec<UnitId>| {
            if let Some(first) = bad.first() {
                out.push(Issue::Hint {
                    detail: format!("{label}: {} shards violate it, first {first}", bad.len()),
                });
            }
        };
        let violating = |f: &dyn Fn(&ShardKey, &Placement) -> bool| -> Vec<UnitId> {
            shards
                .iter()
                .filter(|(k, p)| f(k, p))
                .map(|(k, _)| k.unit)
                .collect()
        };
        for p in &h.pin {
            let bad = violating(&|k, pl| {
                p.units.matches(k.unit) && pl.home != p.device && pl.compute != p.device
            });
            report(format!("pin to {}", p.device), bad);
        }
        for f in &h.forbid {
            let bad = violating(&|k, pl| {
                f.units.as_ref().is_none_or(|u| u.matches(k.unit))
                    && (f
                        .device
                        .as_ref()
                        .is_some_and(|d| &pl.home == d || &pl.compute == d)
                        || f.tier
                            .is_some_and(|t| hw.device(&pl.home).is_some_and(|d| d.tier == t)))
            });
            report(format!("forbid {:?} {:?}", f.device, f.tier), bad);
        }
        let mut banned: BTreeSet<(u32, u32, &str)> = BTreeSet::new();
        let mut node_issues = Vec::new();
        for f in &h.forbid {
            let Some(node) = f.node.as_deref() else {
                continue;
            };
            for (k, pl) in shards {
                let on = |d: &str| hw.node_of(d) == Some(node);
                if f.units.as_ref().is_none_or(|u| u.matches(k.unit))
                    && (on(&pl.home) || on(&pl.compute))
                    && banned.insert((k.replica, pl.stage, node))
                {
                    node_issues.push(Issue::ForbiddenNode {
                        at: At {
                            replica: k.replica,
                            stage: Some(pl.stage),
                        },
                        node: node.to_string(),
                    });
                }
            }
            // KV, workspace, slot caches and phase budgets are not units: a node ruled out for
            // every unit (`units` unset) holds none of them either.
            if f.units.is_some() {
                continue;
            }
            for (r, rep) in self.plan.replicas.iter().enumerate() {
                for (s, st) in rep.stages.iter().enumerate() {
                    let buffers = (st.kv.iter().flatten().map(|b| &b.device))
                        .chain(st.workspace.iter().map(|b| &b.device))
                        .chain(st.expert_cache.iter().map(|c| &c.device))
                        .chain(st.phase_budgets.iter().map(|b| &b.device));
                    let on_node = buffers.into_iter().any(|d| hw.node_of(d) == Some(node));
                    if on_node && banned.insert((r as u32, s as u32, node)) {
                        node_issues.push(Issue::ForbiddenNode {
                            at: At {
                                replica: r as u32,
                                stage: Some(s as u32),
                            },
                            node: node.to_string(),
                        });
                    }
                }
            }
        }
        if let Some(min) = h.min_format {
            let bad = violating(&|_, pl| !pl.all_at_least(min));
            report(format!("min_format {min:?}"), bad);
        }
        for f in &h.format_floor {
            let bad = violating(&|k, pl| f.units.matches(k.unit) && !pl.all_at_least(f.format));
            report(format!("format_floor {:?}", f.format), bad);
        }
        self.issues.extend(out);
        self.issues.extend(node_issues);
    }
}
