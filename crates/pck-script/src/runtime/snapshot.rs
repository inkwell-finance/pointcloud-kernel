//! Canonical little-endian serialization of the full runtime state.

use crate::ir::{Ease, Expr, Target};

use super::bind::Bindings;
use super::state::ObjectState;
use super::task::{Active, Answer, Frame, Iter, MorphRun, Task};
use super::{Object, Runtime};

struct Writer(Vec<u8>);

impl Writer {
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn len(&mut self, n: usize) {
        self.u64(u64::try_from(n).unwrap_or(u64::MAX));
    }
    fn f32(&mut self, v: f32) {
        self.u32(v.to_bits());
    }
    fn bool(&mut self, v: bool) {
        self.u8(u8::from(v));
    }
    fn str(&mut self, s: &str) {
        self.len(s.len());
        self.0.extend_from_slice(s.as_bytes());
    }
    fn floats(&mut self, v: &[f32]) {
        for x in v {
            self.f32(*x);
        }
    }
    fn f64(&mut self, v: f64) {
        self.u64(v.to_bits());
    }
    fn opt_f64(&mut self, v: Option<f64>) {
        self.bool(v.is_some());
        self.f64(v.unwrap_or(0.0));
    }
}

fn state(w: &mut Writer, s: &ObjectState) {
    w.str(&s.name);
    w.str(&s.source);
    w.bool(s.target.is_some());
    w.str(s.target.as_deref().unwrap_or(""));
    w.f32(s.morph_t);
    for p in &s.params {
        w.floats(p);
    }
    w.floats(&s.position);
    w.floats(&s.rotation);
    w.floats(&s.scale);
    w.floats(&[s.density, s.energy, s.time, s.speed]);
    w.bool(s.paused);
    w.bool(s.finished);
}

fn ease(e: Ease) -> u8 {
    match e {
        Ease::Linear => 0,
        Ease::Smooth => 1,
        Ease::Quintic => 2,
        Ease::In => 3,
        Ease::Out => 4,
        Ease::Back => 5,
    }
}

fn active(w: &mut Writer, a: &Option<Active>) {
    match a {
        None => w.u8(0),
        Some(Active::Wait { left, tol }) => {
            w.u8(1);
            w.f64(*left);
            w.f64(*tol);
        }
        Some(Active::Tween {
            start,
            to,
            elapsed,
            duration,
            target: tg,
            ease: e,
        }) => {
            w.u8(2);
            w.floats(start);
            w.floats(to);
            w.f64(*elapsed);
            w.f64(*duration);
            target(w, *tg);
            w.u8(ease(*e));
        }
        Some(Active::Morph(run)) => {
            w.u8(3);
            w.bool(run.is_some());
            let r = run.unwrap_or(MorphRun {
                progress: 0.0,
                duration: 0.0,
                ease: Ease::Linear,
            });
            w.f64(r.progress);
            w.f64(r.duration);
            w.u8(ease(r.ease));
        }
        Some(Active::Load) => w.u8(4),
        Some(Active::Await(waited)) => {
            w.u8(5);
            w.bool(*waited);
        }
        Some(Active::Join { first, count }) => {
            w.u8(6);
            w.u32(*first);
            w.u32(*count);
        }
        Some(Active::Block) => w.u8(7),
    }
}

fn frame(w: &mut Writer, f: &Frame) {
    w.u32(f.block);
    w.len(f.idx);
    match f.iter {
        Iter::Once => w.u8(0),
        Iter::Loop => w.u8(1),
        Iter::Repeat(n) => {
            w.u8(2);
            w.u32(n);
        }
    }
    active(w, &f.active);
}

fn answer(w: &mut Writer, a: &Option<Answer>) {
    let a = a.as_ref().filter(|a| a.valid);
    w.bool(a.is_some());
    if let Some(a) = a {
        w.str(&a.asset);
        w.str(&a.from);
        w.bool(a.ready);
        w.bool(a.transport);
        w.u64(a.generation);
        w.u64(a.step);
    }
}

fn task(w: &mut Writer, t: &Task) {
    w.u32(t.id);
    w.bool(t.parent.is_some());
    w.u32(t.parent.unwrap_or(0));
    w.bool(t.done);
    w.f64(t.leftover);
    w.opt_f64(t.stall);
    w.u32(t.executed);
    w.bool(t.ran);
    answer(w, &t.answer);
    w.u64(t.await_step);
    w.u64(t.await_mask);
    let extra_len = t
        .await_extra
        .iter()
        .rposition(|&x| x != 0)
        .map_or(0, |i| i + 1);
    w.len(extra_len);
    for &word in &t.await_extra[..extra_len] {
        w.u64(word);
    }
    w.len(t.frames.len());
    for f in &t.frames {
        frame(w, f);
    }
}

fn expr(w: &mut Writer, e: &Expr) {
    w.len(e.code.len());
    for word in &e.code {
        w.u32(*word);
    }
    w.u8(e.result);
}

fn target(w: &mut Writer, t: Target) {
    match t {
        Target::Param(i) => {
            w.u8(0);
            w.u8(i);
        }
        Target::Position => w.u8(1),
        Target::Rotation => w.u8(2),
        Target::Scale => w.u8(3),
        Target::Density => w.u8(4),
        Target::Energy => w.u8(5),
    }
}

fn bindings(w: &mut Writer, b: &Bindings) {
    w.len(b.values.len());
    for (t, e) in &b.values {
        target(w, *t);
        expr(w, e);
    }
    w.bool(b.morph.is_some());
    if let Some((name, e)) = &b.morph {
        w.str(name);
        expr(w, e);
    }
}

fn object(w: &mut Writer, o: &Object) {
    w.u32(o.id.0);
    w.u32(o.next_task);
    w.u64(o.step_no);
    w.f64(o.clock);
    state(w, &o.state);
    w.len(o.tasks.len());
    for t in &o.tasks {
        task(w, t);
    }
    bindings(w, &o.bindings);
}

/// Serialize `rt` canonically: identical state gives identical bytes.
pub(super) fn encode(rt: &Runtime) -> Vec<u8> {
    let mut w = Writer(Vec::new());
    w.0.extend_from_slice(b"PCKRT001");
    w.u64(rt.step_index);
    w.u32(rt.next_id);
    w.len(rt.pending.len());
    for s in &rt.pending {
        w.str(s);
    }
    w.len(rt.objects.len());
    for o in &rt.objects {
        object(&mut w, o);
    }
    w.0
}
