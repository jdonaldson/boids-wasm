use crate::rng::Rng;
use crate::vec3::Vec3;

const K: usize = 8;
const NUM_BUCKETS: usize = 1 << K; // 256
pub const MAX_PER_BUCKET: usize = 256;

pub struct LshHash {
    hyperplanes: [Vec3; K],
    /// Flat storage: bucket b starts at b * MAX_PER_BUCKET.
    pub bucket_data: Vec<u32>,
    pub bucket_len: [u16; NUM_BUCKETS],
    /// Per-boid bucket assignment.
    pub assignments: Vec<u8>,
}

impl LshHash {
    pub fn new(rng: &mut Rng, n: usize) -> Self {
        let mut hyperplanes = [Vec3::ZERO; K];
        for hp in hyperplanes.iter_mut() {
            *hp = Vec3(rng.f32_neg1_1(), rng.f32_neg1_1(), rng.f32_neg1_1()).normalize();
        }
        LshHash {
            hyperplanes,
            bucket_data: vec![0u32; NUM_BUCKETS * MAX_PER_BUCKET],
            bucket_len: [0u16; NUM_BUCKETS],
            assignments: vec![0u8; n],
        }
    }

    /// Rehash all positions (centered around center of mass).
    pub fn rehash(&mut self, pos_x: &[f32], pos_y: &[f32], pos_z: &[f32], com: Vec3) {
        self.bucket_len = [0u16; NUM_BUCKETS];
        let n = pos_x.len();

        for i in 0..n {
            let p = Vec3(pos_x[i] - com.0, pos_y[i] - com.1, pos_z[i] - com.2);
            let mut hash: u8 = 0;
            for (bit, hp) in self.hyperplanes.iter().enumerate() {
                if p.dot(*hp) > 0.0 {
                    hash |= 1 << bit;
                }
            }
            self.assignments[i] = hash;
            let b = hash as usize;
            let len = self.bucket_len[b] as usize;
            if len < MAX_PER_BUCKET {
                self.bucket_data[b * MAX_PER_BUCKET + len] = i as u32;
                self.bucket_len[b] += 1;
            }
        }
    }

    /// Collect candidates: same bucket + Hamming-1 neighbors.
    /// Stops early once we have enough candidates (cap at 64).
    pub fn collect_candidates(&self, boid: usize, out: &mut [u32]) -> usize {
        const MAX_CANDIDATES: usize = 64;
        let hash = self.assignments[boid] as usize;
        let mut count = 0;

        // Same bucket
        count = self.append_bucket(hash, boid as u32, out, count);

        // Hamming-1 neighbors — stop early if we already have plenty
        if count < MAX_CANDIDATES {
            for bit in 0..K {
                let neighbor = hash ^ (1 << bit);
                count = self.append_bucket(neighbor, boid as u32, out, count);
                if count >= MAX_CANDIDATES { break; }
            }
        }

        count
    }

    #[inline(always)]
    fn append_bucket(&self, bucket: usize, exclude: u32, out: &mut [u32], mut count: usize) -> usize {
        let len = self.bucket_len[bucket] as usize;
        let base = bucket * MAX_PER_BUCKET;
        for k in 0..len {
            let idx = self.bucket_data[base + k];
            if idx != exclude && count < out.len() {
                out[count] = idx;
                count += 1;
            }
        }
        count
    }
}
