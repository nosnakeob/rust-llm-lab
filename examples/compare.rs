//! Compare two native benchmark reports without flattening repeated prompt depths.
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{env, fs};

#[derive(Deserialize)]
struct Model {
    name: String,
}
#[derive(Deserialize)]
struct Stats {
    min: f64,
    mean: f64,
    max: f64,
}
impl Stats {
    fn valid(&self) -> bool {
        self.min > 0. && self.min <= self.mean && self.mean <= self.max && self.max.is_finite()
    }
}
#[derive(Deserialize)]
struct Row {
    pp: usize,
    prefill_tok_s: Stats,
    decode_tok_s: Stats,
}
#[derive(Deserialize)]
struct Report {
    schema: String,
    model: Model,
    backend: String,
    ctx: usize,
    kv: String,
    tg: usize,
    reps: usize,
    results: Vec<Row>,
}
fn compare(a: &Report, b: &Report) -> Result<Vec<(usize, f64, f64)>> {
    for r in [a, b] {
        ensure!(
            r.schema == "strata.bench.v1"
                && !r.results.is_empty()
                && r.tg > 0
                && r.ctx > 0
                && r.reps > 0,
            "invalid report"
        );
    }
    ensure!(
        a.model.name == b.model.name
            && a.backend == b.backend
            && a.ctx == b.ctx
            && a.kv == b.kv
            && a.tg == b.tg
            && a.reps == b.reps
            && a.results.len() == b.results.len(),
        "incompatible model or workload"
    );
    a.results
        .iter()
        .zip(&b.results)
        .map(|(x, y)| {
            ensure!(
                x.pp == y.pp && x.pp > 0,
                "prompt lengths or run order differ"
            );
            for s in [
                &x.prefill_tok_s,
                &y.prefill_tok_s,
                &x.decode_tok_s,
                &y.decode_tok_s,
            ] {
                ensure!(s.valid(), "invalid timing")
            }
            Ok((
                x.pp,
                (y.prefill_tok_s.mean / x.prefill_tok_s.mean - 1.) * 100.,
                (y.decode_tok_s.mean / x.decode_tok_s.mean - 1.) * 100.,
            ))
        })
        .collect()
}
fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let mut next = || -> Result<Report> {
        Ok(serde_json::from_slice(&fs::read(
            args.next()
                .context("expected baseline.json candidate.json")?,
        )?)?)
    };
    let rows = compare(&next()?, &next()?)?;
    ensure!(args.next().is_none(), "expected two files");
    for (pp, p, d) in rows {
        println!("pp={pp} prefill={p:+.1}% decode={d:+.1}%")
    }
    Ok(())
}

#[test]
fn repeated_depth_and_incompatible_runs() {
    let make = || Report {
        schema: "strata.bench.v1".into(),
        model: Model { name: "m".into() },
        backend: "cuda".into(),
        ctx: 4096,
        kv: "f16".into(),
        tg: 64,
        reps: 5,
        results: (0..2)
            .map(|_| Row {
                pp: 38,
                prefill_tok_s: Stats {
                    min: 1.,
                    mean: 2.,
                    max: 3.,
                },
                decode_tok_s: Stats {
                    min: 1.,
                    mean: 2.,
                    max: 3.,
                },
            })
            .collect(),
    };
    let a = make();
    let mut b = make();
    b.results[1].decode_tok_s.mean = 3.;
    assert_eq!(compare(&a, &b).unwrap(), [(38, 0., 0.), (38, 0., 50.)]);
    b.kv = "q8".into();
    assert!(compare(&a, &b).is_err());
    b.kv = a.kv.clone();
    b.results[0].pp = 39;
    assert!(compare(&a, &b).is_err());
    b.results[0].pp = 38;
    b.results[0].decode_tok_s.mean = f64::NAN;
    assert!(compare(&a, &b).is_err());
}
