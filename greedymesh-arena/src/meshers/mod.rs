// meshers/mod.rs — Central registry for pluggable greedy meshing algorithms.
//
// To add your implementation:
// 1. Place your module file in `src/meshers/<your_mesher>.rs` (or `src/meshers/<your_mesher>/mod.rs`).
// 2. Declare `mod <your_mesher>;` below.
// 3. Add `MesherRegistration::new::<your_mesher::YourMesher>()` to `register_meshers()`.

pub mod naive_1x1;
pub mod warp_greedy;

use crate::mesher::MesherRegistration;

/// Returns all registered mesher implementations available to `view` and `bench`.
pub fn register_meshers() -> Vec<MesherRegistration> {
    vec![
        MesherRegistration::new::<naive_1x1::Naive1x1Mesher>(),
        MesherRegistration::new::<warp_greedy::WarpGreedyMesher>(),
    ]
}

/// Find a registered mesher by its CLI `id`.
pub fn find_mesher<'a>(
    registry: &'a [MesherRegistration],
    id: &str,
) -> Option<&'a MesherRegistration> {
    registry.iter().find(|m| m.info.id == id)
}
