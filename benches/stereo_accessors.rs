//! Criterion benchmarks for the whole-molecule stereo accessors against the
//! per-atom and per-bond accessors they answer for.

use core::hint::black_box;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use smiles_rs::prelude::Smiles;

const CHOLESTEROL: &str =
    "C[C@H](CCCC(C)C)[C@H]1CC[C@@H]2[C@@]1(CC[C@H]3[C@H]2CC=C4[C@@]3(CC[C@@H](C4)O)C)C";
const RETINOL: &str = r"CC1=C(C(CCC1)(C)C)/C=C/C(=C/C=C/C(=C/CO)/C)/C";

fn cases() -> [(&'static str, Smiles); 2] {
    [("cholesterol", CHOLESTEROL.parse().unwrap()), ("retinol", RETINOL.parse().unwrap())]
}

fn bonds(smiles: &Smiles) -> Vec<(usize, usize)> {
    (0..smiles.nodes().len())
        .flat_map(|atom| {
            smiles
                .edges_for_node(atom)
                .filter_map(move |edge| edge.other(atom))
                .filter(move |&other| atom < other)
                .map(move |other| (atom, other))
        })
        .collect()
}

fn bench_chiralities(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("tetrahedral_chirality");
    for (name, smiles) in cases() {
        group.bench_with_input(
            BenchmarkId::new("whole_molecule", name),
            &smiles,
            |bench, smiles| {
                bench.iter(|| black_box(smiles).smarts_tetrahedral_chiralities());
            },
        );
        group.bench_with_input(BenchmarkId::new("per_atom", name), &smiles, |bench, smiles| {
            bench.iter(|| {
                (0..smiles.nodes().len())
                    .map(|atom| black_box(smiles).smarts_tetrahedral_chirality(atom))
                    .collect::<Vec<_>>()
            });
        });
    }
    group.finish();
}

fn bench_double_bonds(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("double_bond_stereo");
    for (name, smiles) in cases() {
        let bonds = bonds(&smiles);
        group.bench_with_input(
            BenchmarkId::new("whole_molecule", name),
            &smiles,
            |bench, smiles| {
                bench.iter(|| black_box(smiles).stereo_double_bonds());
            },
        );
        group.bench_with_input(BenchmarkId::new("per_bond", name), &smiles, |bench, smiles| {
            bench.iter(|| {
                bonds
                    .iter()
                    .filter_map(|&(left, right)| {
                        let smiles = black_box(smiles);
                        Some((
                            smiles.double_bond_stereo_config(left, right)?,
                            smiles.double_bond_stereo_atoms(left, right)?,
                        ))
                    })
                    .collect::<Vec<_>>()
            });
        });
    }
    group.finish();
}

criterion_group!(benches, bench_chiralities, bench_double_bonds);
criterion_main!(benches);
