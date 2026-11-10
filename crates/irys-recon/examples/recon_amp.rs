//! Feature amplitudes, the smallest experiments (docs/image-to-cad.md,
//! "Feature amplitudes").
//!
//!   recon_amp a            plate + one optional through-hole; the target has it
//!   recon_amp b            the same; the target has no hole
//!   recon_amp c DIR SEED   hole vs counterbore at 0.5/0.5 on a gate part's
//!                          v1 recovery (DIR/v{0,1,2}/SEED.jpg + .json)
//!
//! Each prints its trace and writes `out/recon_amp/{a,b,c-SEED}.json`.

use irys_recon::amp::{self, Problem};
use irys_recon::dsl::{Corner, Feature, Program};
use irys_recon::fit::{Fitter, Target};
use irys_recon::model::{Setup, background, target};
use irys_recon::{canon, render, v1};
use std::path::PathBuf;

fn plate() -> Program {
    Program { w: 60.0, d: 40.0, h: 8.0, corner: Corner::Sharp, features: Vec::new(), pose: None }
}

fn report(name: &str, r: &amp::AmpFit, extra: serde_json::Value) {
    for s in &r.trace {
        println!("stage {} beta {:>6} a {:?} theta {:?} nll {:.1} total {:.1}", s.stage, s.beta, s.a.iter().map(|x| (x * 1000.0).round() / 1000.0).collect::<Vec<_>>(), s.theta.iter().map(|t| t.iter().map(|x| (x * 1000.0).round() / 1000.0).collect::<Vec<_>>()).collect::<Vec<_>>(), s.nll, s.total);
    }
    println!("lengths {:?}  evals {}", r.lengths, r.evals);
    println!("emitted:\n{}", r.program.to_text());
    let out = PathBuf::from("out/recon_amp");
    std::fs::create_dir_all(&out).unwrap();
    let j = serde_json::json!({
        "a": r.a, "lengths": r.lengths, "evals": r.evals, "trace": r.trace,
        "options": r.options.iter().map(|f| f.params()).collect::<Vec<_>>(),
        "emitted": r.program.to_text(), "extra": extra,
    });
    std::fs::write(out.join(format!("{name}.json")), serde_json::to_string_pretty(&j).unwrap()).unwrap();
}

/// (a) and (b): v0's path-traced studio, four known views.
fn synthetic(with_hole: bool) {
    let hole = Feature::Hole { x: 8.0, y: -5.0, r: 4.0 };
    let mut truth = plate();
    if with_hole {
        truth.features.push(hole.clone());
    }
    let setup = Setup::new(render::views());
    let t = target(&truth, &setup, 64, 4242).unwrap();
    let bg = background(&setup, 64);
    let tg = Target::new(t, &bg, setup.film.size);
    let sigma2 = Fitter::new(setup.clone(), tg.clone(), 64, &truth).sigma2;
    // start: the right base, the hole 2 mm off in x and y and 1 mm small, a = 0.5
    let start = Feature::Hole { x: 10.0, y: -3.0, r: 3.0 };
    let prob = Problem { base: plate(), options: vec![start] };
    let t0 = std::time::Instant::now();
    // AMP_LONG=1: a longer anneal (to 1e5 nats)
    let mut ao = amp::Options::default();
    if std::env::var("AMP_LONG").is_ok() {
        ao.stages = vec![(0.0, 12), (10.0, 6), (100.0, 6), (1000.0, 6), (1e4, 6), (1e5, 6)];
    }
    let r = amp::fit(&setup, &tg, sigma2, &prob, &[0.5], &ao).unwrap();
    let secs = t0.elapsed().as_secs_f64();
    let a = r.a[0];
    let (pass, err) = if with_hole {
        let p = r.options[0].params();
        let e = [(p[0] - 8.0).abs(), (p[1] + 5.0).abs(), (p[2] - 4.0).abs()];
        let m = e.iter().cloned().fold(0.0, f64::max);
        (a > 0.99 && m <= 0.5, Some(m))
    } else {
        (a < 0.01, None)
    };
    println!("{} a={a:.4} max_dim_err={err:?} pass={pass} {secs:.0}s sigma={:.4}", if with_hole { "(a)" } else { "(b)" }, sigma2.sqrt());
    let tag = if std::env::var("AMP_LONG").is_ok() { "-long" } else { "" };
    report(&format!("{}{tag}", if with_hole { "a" } else { "b" }), &r, serde_json::json!({ "pass": pass, "max_dim_err_mm": err, "seconds": secs, "truth": truth.to_text() }));
}

#[derive(serde::Deserialize)]
struct Truth {
    program: String,
}

/// (c): run v1 on the gate part's three photos, take the recovered program,
/// and replace its counterbore nearest `(x, y)` by two alternatives at
/// 0.5/0.5: a through-hole of the counterbore's outer radius, and the
/// counterbore itself. The fit decides.
fn gate_part(dir: &str, seed: u64) {
    let dir = PathBuf::from(dir);
    let t: Truth = serde_json::from_str(&std::fs::read_to_string(dir.join("v0").join(format!("{seed}.json"))).unwrap()).unwrap();
    let truth = Program::from_text(&t.program).unwrap();
    let photos: Vec<_> = (0..3).map(|k| v1::load(&dir.join(format!("v{k}")).join(format!("{seed}.jpg"))).unwrap()).collect();
    let mut o = v1::V1Options::default();
    o.fd_occluded = false;
    let t0 = std::time::Instant::now();
    let v = v1::recover_photos(&photos, &o).unwrap();
    let t_v1 = t0.elapsed().as_secs_f64();
    let rec = v.rec.fit.prog.clone();
    println!("truth:\n{}\nv1 recovered ({t_v1:.0}s):\n{}", truth.to_text(), rec.to_text());
    let mut summary: serde_json::Value = serde_json::json!({ "truth": truth.to_text(), "v1": rec.to_text(), "v1_seconds": t_v1 });
    // The alternative pair at one place: v1's counterbore and a hole of its outer radius; or, if
    // this run's v1 found the hole, that hole and the counterbore the gate found on 3016
    // (inner radius 2.105/3.8 = 0.554 R, depth 7.94/15.9 = 0.5 h).
    let (ci, hole, cb) = if let Some(ci) = rec.features.iter().position(|f| matches!(f, Feature::Counterbore { .. })) {
        let Feature::Counterbore { x, y, cr, .. } = rec.features[ci].clone() else { unreachable!() };
        (ci, Feature::Hole { x, y, r: cr }, rec.features[ci].clone())
    } else {
        let ci = (0..rec.features.len()).filter(|&i| matches!(rec.features[i], Feature::Hole { .. }))
            .max_by(|&i, &j| rec.features[i].params()[2].total_cmp(&rec.features[j].params()[2])).expect("a hole");
        let Feature::Hole { x, y, r } = rec.features[ci].clone() else { unreachable!() };
        summary["note"] = "v1 found the hole this run; counterbore alternative built from the gate's reading".into();
        (ci, Feature::Hole { x, y, r }, Feature::Counterbore { x, y, r: 0.554 * r, cr: r, cd: 0.5 * rec.h })
    };
    let mut base = rec.clone();
    base.features.remove(ci);
    println!("alternatives: {hole:?} vs {cb:?}");
    let prob = Problem { base, options: vec![hole, cb] };
    let mut ao = amp::Options { huber: Some(o.huber), exclusive: true, ..amp::Options::default() };
    ao.stages = vec![(0.0, 12), (10.0, 6), (100.0, 6), (1000.0, 6), (1e4, 6), (1e5, 6)];
    let t1 = std::time::Instant::now();
    let r = amp::fit(&v.setup, &v.target, v.sigma.1 * v.sigma.1, &prob, &[0.5, 0.5], &ao).unwrap();
    let secs = t1.elapsed().as_secs_f64();
    let topo = canon::same_topology(&truth, &r.program);
    println!("(c) seed {seed} a={:?} topology_ok={topo} {secs:.0}s", r.a);
    summary["seconds"] = secs.into();
    summary["topology_ok"] = topo.into();
    report(&format!("c-{seed}"), &r, summary);
}

#[derive(serde::Deserialize)]
struct TruthPose {
    program: String,
    pose: [f64; 3],
}

/// (d): the fit behind the paper's web cover. v1 runs on the part's three
/// photos for the cameras, the appearance and the noise; then the *true*
/// program at its true pose has every loose hole and counterbore relaxed
/// into its pair (`amp::hole_or_counterbore`) at equal amplitudes, and the
/// trace of the fit is written out.
fn cover_trace(dir: &str, seed: u64) {
    let dir = PathBuf::from(dir);
    let t: TruthPose = serde_json::from_str(&std::fs::read_to_string(dir.join("v0").join(format!("{seed}.json"))).unwrap()).unwrap();
    let mut truth = Program::from_text(&t.program).unwrap();
    truth.pose = Some(t.pose);
    let photos: Vec<_> = (0..3).map(|k| v1::load(&dir.join(format!("v{k}")).join(format!("{seed}.jpg"))).unwrap()).collect();
    let mut o = v1::V1Options::default();
    o.fd_occluded = false;
    let v = v1::recover_photos(&photos, &o).unwrap();
    println!("truth:\n{}\nv1 recovered:\n{}", truth.to_text(), v.rec.fit.prog.to_text());
    let (prob, a0, groups) = amp::hole_or_counterbore(&truth).expect("a hole or a counterbore");
    let ao = amp::Options { stages: amp::long_stages(), huber: Some(o.huber), groups: groups.clone(), ..amp::Options::default() };
    let t1 = std::time::Instant::now();
    let r = amp::fit(&v.setup, &v.target, v.sigma.1 * v.sigma.1, &prob, &a0, &ao).unwrap();
    let secs = t1.elapsed().as_secs_f64();
    let topo = canon::same_topology(&truth, &r.program);
    println!("(d) seed {seed} a={:?} topology_ok={topo} {secs:.0}s", r.a);
    let kinds: Vec<&str> = prob.options.iter().map(|f| f.kind()).collect();
    report(&format!("d-{seed}"), &r, serde_json::json!({
        "truth": truth.to_text(), "v1": v.rec.fit.prog.to_text(), "seconds": secs, "topology_ok": topo,
        "groups": groups, "kinds": kinds, "a0": a0, "start": prob.options.iter().map(|f| f.params()).collect::<Vec<_>>(),
    }));
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match a.first().map(|s| s.as_str()) {
        Some("a") => synthetic(true),
        Some("b") => synthetic(false),
        Some("c") => gate_part(&a[1], a[2].parse().unwrap()),
        Some("d") => cover_trace(&a[1], a[2].parse().unwrap()),
        _ => eprintln!("recon_amp a | b | c DIR SEED"),
    }
}
