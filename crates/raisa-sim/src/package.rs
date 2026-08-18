//! Multi-tile / multi-package simulation — the Phase 3 ("integrated
//! package") and part of the Phase 4 ("rack-scale system") software
//! stand-ins.
//!
//! Report Phase 3 is: "First integrated photonic-electronic multi-tile
//! package on a photonic interposer; RustyLink single-hop validation."
//! There is no photonic interposer to integrate here, so [`Package`]
//! models the one thing about that phase that's actually a software
//! question: does a tensor's ownership/lifetime tag survive a hop between
//! two independently-simulated tiles, with the fixed, compiler-known
//! latency report §9 requires ("no dynamic routing, no
//! congestion-dependent backoff")? [`Rack`] does the same one level up,
//! for "packages within a rack (via fiber)" (report §9) — Phase 4's
//! multi-package scale-out.
//!
//! Both types are intentionally thin: they own a collection of
//! [`Machine`]s and one fixed per-hop latency, and their only real logic
//! is [`Package::route`]/[`Rack::route`], which reads a tensor off the
//! source tile, advances both ends' cycle counters by the fixed latency,
//! and re-acquires the tensor on the destination tile under the same id -
//! modeling "the destination tile's MMU can re-validate them on arrival"
//! (report §9) as simply requiring the source read to have succeeded
//! first.

use crate::{Machine, MachineConfig, SimError};
use raisa_isa::{Instruction, Program};
use raisa_types::TensorId;
use std::collections::HashMap;

/// Split a mutable slice into two distinct mutable references, at
/// possibly-out-of-order indices. Panics if `a == b` (there is no
/// meaningful "route a tensor to the tile it's already on" operation at
/// this level - see [`Package::route`]'s same-tile short-circuit for how
/// callers avoid ever hitting that case).
fn two_mut<T>(slice: &mut [T], a: usize, b: usize) -> (&mut T, &mut T) {
    assert_ne!(a, b, "two_mut requires two distinct indices");
    if a < b {
        let (left, right) = slice.split_at_mut(b);
        (&mut left[a], &mut right[0])
    } else {
        let (left, right) = slice.split_at_mut(a);
        (&mut right[0], &mut left[b])
    }
}

/// Move `tensor` from `source` to `dest`: read it (failing if it is dead
/// or was never acquired), charge `latency_cycles` to both machines'
/// cycle counters, and re-acquire it on `dest` under the same id.
fn route_between(
    source: &mut Machine,
    dest: &mut Machine,
    tensor: TensorId,
    latency_cycles: u32,
) -> Result<(), SimError> {
    let data = source.read_tensor(tensor)?.to_vec();
    // TILE.ROUTE on the source side records the fixed latency this hop
    // costs (report §9) and requires the tensor to still be alive there.
    source.execute_instruction(
        &Program::default(),
        &Instruction::TileRoute {
            tensor,
            latency_cycles,
        },
    )?;

    let mut program = Program::default();
    program.push(Instruction::OwnAcquire { tensor });
    program.push(Instruction::LftBegin { tensor });
    let mut inputs = HashMap::new();
    inputs.insert(tensor, data);
    dest.run(&program, inputs)?;
    dest.cycles += latency_cycles as u64;
    Ok(())
}

/// A package: several tiles sharing one photonic interposer, connected by
/// RustyLink with one fixed per-hop latency (report §9).
pub struct Package {
    tiles: Vec<Machine>,
    hop_latency_cycles: u32,
}

impl Package {
    /// Build a package of `num_tiles` freshly-initialized tiles, each
    /// configured identically from `tile_config`.
    pub fn new(num_tiles: usize, tile_config: MachineConfig, hop_latency_cycles: u32) -> Self {
        Package {
            tiles: (0..num_tiles).map(|_| Machine::new(tile_config)).collect(),
            hop_latency_cycles,
        }
    }

    pub fn num_tiles(&self) -> usize {
        self.tiles.len()
    }

    pub fn tile(&self, idx: usize) -> &Machine {
        &self.tiles[idx]
    }

    pub fn tile_mut(&mut self, idx: usize) -> &mut Machine {
        &mut self.tiles[idx]
    }

    /// Move `tensor` from tile `from` to tile `to`, charging this
    /// package's fixed intra-package hop latency. Routing a tile to
    /// itself is a no-op past confirming the tensor is actually alive
    /// there (there is nothing to route).
    pub fn route(&mut self, from: usize, to: usize, tensor: TensorId) -> Result<(), SimError> {
        if from == to {
            self.tiles[from].read_tensor(tensor)?;
            return Ok(());
        }
        let (source, dest) = two_mut(&mut self.tiles, from, to);
        route_between(source, dest, tensor, self.hop_latency_cycles)
    }
}

/// A rack: several packages connected by fiber, with one fixed
/// (larger) per-hop latency than an intra-package hop (report §9:
/// "tiles within a package ... packages within a rack (via fiber)").
pub struct Rack {
    packages: Vec<Package>,
    inter_package_latency_cycles: u32,
}

impl Rack {
    pub fn new(
        num_packages: usize,
        tiles_per_package: usize,
        tile_config: MachineConfig,
        intra_package_hop_cycles: u32,
        inter_package_latency_cycles: u32,
    ) -> Self {
        Rack {
            packages: (0..num_packages)
                .map(|_| Package::new(tiles_per_package, tile_config, intra_package_hop_cycles))
                .collect(),
            inter_package_latency_cycles,
        }
    }

    pub fn num_packages(&self) -> usize {
        self.packages.len()
    }

    pub fn package(&self, idx: usize) -> &Package {
        &self.packages[idx]
    }

    pub fn package_mut(&mut self, idx: usize) -> &mut Package {
        &mut self.packages[idx]
    }

    /// Move `tensor` from `(from_package, from_tile)` to `(to_package,
    /// to_tile)`. Delegates to the cheaper intra-package hop
    /// ([`Package::route`]) when both endpoints are on the same package;
    /// otherwise charges this rack's (larger) inter-package fiber latency.
    pub fn route(
        &mut self,
        from_package: usize,
        from_tile: usize,
        to_package: usize,
        to_tile: usize,
        tensor: TensorId,
    ) -> Result<(), SimError> {
        if from_package == to_package {
            return self.packages[from_package].route(from_tile, to_tile, tensor);
        }
        let (source_pkg, dest_pkg) = two_mut(&mut self.packages, from_package, to_package);
        route_between(
            source_pkg.tile_mut(from_tile),
            dest_pkg.tile_mut(to_tile),
            tensor,
            self.inter_package_latency_cycles,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SimError;

    fn acquire_tensor(machine: &mut Machine, tensor: TensorId, data: Vec<f32>) {
        let mut program = Program::default();
        program.push(Instruction::OwnAcquire { tensor });
        let mut inputs = HashMap::new();
        inputs.insert(tensor, data);
        machine.run(&program, inputs).unwrap();
    }

    #[test]
    fn routing_between_tiles_preserves_data_and_charges_latency() {
        let mut package = Package::new(2, MachineConfig::default(), 50);
        let tensor = TensorId(0);
        acquire_tensor(package.tile_mut(0), tensor, vec![1.0, 2.0, 3.0]);

        package.route(0, 1, tensor).unwrap();

        assert_eq!(package.tile(1).read_tensor(tensor).unwrap(), &[1.0, 2.0, 3.0]);
        assert_eq!(package.tile(0).cycles, 50, "source tile charged the fixed hop latency");
        assert_eq!(package.tile(1).cycles, 50, "destination tile charged the fixed hop latency");
    }

    #[test]
    fn routing_a_dead_tensor_fails_on_the_source_tile() {
        let mut package = Package::new(2, MachineConfig::default(), 10);
        let tensor = TensorId(0);
        // never acquired on tile 0 - routing it must fail exactly like any
        // other read of an unacquired tensor.
        let err = package.route(0, 1, tensor).unwrap_err();
        assert_eq!(err, SimError::UseAfterKill(tensor));
    }

    #[test]
    fn rack_routing_within_one_package_uses_the_cheaper_intra_package_latency() {
        let mut rack = Rack::new(2, 2, MachineConfig::default(), 10, 1000);
        let tensor = TensorId(0);
        acquire_tensor(rack.package_mut(0).tile_mut(0), tensor, vec![9.0]);

        rack.route(0, 0, 0, 1, tensor).unwrap();

        assert_eq!(rack.package(0).tile(1).read_tensor(tensor).unwrap(), &[9.0]);
        assert_eq!(rack.package(0).tile(0).cycles, 10, "same-package hop should use the intra-package latency, not the rack's fiber latency");
    }

    #[test]
    fn rack_routing_across_packages_uses_the_fiber_latency() {
        let mut rack = Rack::new(2, 2, MachineConfig::default(), 10, 1000);
        let tensor = TensorId(0);
        acquire_tensor(rack.package_mut(0).tile_mut(0), tensor, vec![7.0]);

        rack.route(0, 0, 1, 0, tensor).unwrap();

        assert_eq!(rack.package(1).tile(0).read_tensor(tensor).unwrap(), &[7.0]);
        assert_eq!(rack.package(1).tile(0).cycles, 1000, "cross-package hop should use the rack's fiber latency");
    }
}
