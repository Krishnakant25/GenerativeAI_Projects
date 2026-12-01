//! Reproducible parallel random streams.
//!
//! Work is split into fixed-size chunks. Chunk `i` gets its own Xoshiro256++ stream: the
//! seeded base generator jumped `i` times (each jump skips 2^128 draws, so streams never
//! overlap). The result depends only on (seed, chunk size), never on the thread count.

use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

pub const CHUNK: usize = 1 << 14;

pub fn stream(seed: u64, chunk: usize) -> Xoshiro256PlusPlus {
    let mut g = Xoshiro256PlusPlus::seed_from_u64(seed);
    for _ in 0..chunk {
        g.jump();
    }
    g
}

/// Number of chunks needed to cover `n` items.
pub fn n_chunks(n: usize) -> usize {
    n.div_ceil(CHUNK)
}
