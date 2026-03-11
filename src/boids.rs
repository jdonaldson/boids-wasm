use crate::lsh::{LshHash, MAX_PER_BUCKET};
use crate::rng::Rng;
use crate::vec3::Vec3;

// Physics constants
const SEP_RADIUS: f32 = 0.9;
const MAX_SPEED: f32 = 0.12;
const MIN_SPEED: f32 = 0.07;
const BOUNDARY: f32 = 150.0;
const WANDER_RATE: f32 = 0.06;
const TOPOLOGICAL_K: usize = 7;
const W_FLOCK_CENTER: f32 = 0.0;

const W_SEP: f32 = 3.0;
const W_ALIGN: f32 = 2.5;
const W_COHESION: f32 = 0.08;
const W_WANDER: f32 = 0.8;
const W_BOUNDARY: f32 = 3.0;
const DT: f32 = 0.06;
const BOUNDARY_MARGIN: f32 = 40.0;

// Predator (hawk) constants
const FEAR_RADIUS: f32 = 10.0;
const W_FEAR: f32 = 20.0;
const PRED_MAX_SPEED: f32 = 0.18;   // faster than boids
const PRED_MIN_SPEED: f32 = 0.06;
const PRED_TURN_RATE: f32 = 0.06;   // tighter turning than boids
const PRED_HUNT_ACCEL: f32 = 0.015; // acceleration toward prey
const PRED_BOUNDARY_W: f32 = 3.0;
const PRED_WANDER_W: f32 = 0.04;
const PRED_GRAVITY: f32 = 0.001;

// Roosting attractor — moving point the flock orbits
const ROOST_SPEED: f32 = 0.012;
const ROOST_RADIUS: f32 = 50.0;
const W_ROOST: f32 = 0.0005;

// Flight dynamics
// Max lateral (centripetal) acceleration — constant regardless of speed.
// Angular rate = MAX_LATERAL_ACCEL / speed, so faster birds make wider turns.
// Based on ~45° bank angle at starling cruise speed.
const MAX_LATERAL_ACCEL: f32 = 0.008;
const GRAVITY: f32 = 0.002;      // gentle downward pull
const CLIMB_PENALTY: f32 = 0.15; // slow down when climbing
const DIVE_BOOST: f32 = 0.10;    // speed up when diving
const GROUND_Y: f32 = -15.0;    // floor — terrain peaks at ~-18 in deck.gl coords
const GROUND_MARGIN: f32 = 25.0; // soft repulsion starts this far above GROUND_Y

const MAX_CANDIDATES: usize = 512;
pub struct Simulation {
    pub n: usize,
    pub pos_x: Vec<f32>,
    pub pos_y: Vec<f32>,
    pub pos_z: Vec<f32>,
    pub vel_x: Vec<f32>,
    pub vel_y: Vec<f32>,
    pub vel_z: Vec<f32>,
    pub wander_theta: Vec<f32>,
    pub wander_phi: Vec<f32>,
    pub lsh: LshHash,
    pub rng: Rng,
    pub positions_interleaved: Vec<f32>,
    pub orientations: Vec<f32>, // [pitch, yaw, 0] per boid (degrees)
    cand_buf: Vec<u32>,
    cand_idx: Vec<u32>,
    cand_dist: Vec<f32>,
    // Predator (hawk)
    pub predator_pos: Vec3,
    predator_vel: Vec3,
    predator_wander_t: f32,
    predator_wander_p: f32,
    pub predator_active: bool,
    pub predator_orient: [f32; 3],
    // Roosting attractor
    pub roost_pos: Vec3,
    roost_time: f32,
    // Communities
    pub conformity: Vec<f32>,  // per-boid: 0=maverick, 1=conformist
    frame_count: u32,
}

impl Simulation {
    pub fn new(n: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let lsh = LshHash::new(&mut rng, n);

        let mut sim = Simulation {
            n,
            pos_x: vec![0.0; n],
            pos_y: vec![0.0; n],
            pos_z: vec![0.0; n],
            vel_x: vec![0.0; n],
            vel_y: vec![0.0; n],
            vel_z: vec![0.0; n],
            wander_theta: vec![0.0; n],
            wander_phi: vec![0.0; n],
            lsh,
            rng,
            positions_interleaved: vec![0.0; n * 3],
            orientations: vec![0.0; n * 3],
            cand_buf: vec![0u32; MAX_CANDIDATES],
            cand_idx: vec![0u32; MAX_CANDIDATES],
            cand_dist: vec![0.0f32; MAX_CANDIDATES],
            predator_pos: Vec3(BOUNDARY * 0.8, 0.0, 0.0),
            predator_vel: Vec3(-PRED_MIN_SPEED, 0.0, 0.0),
            predator_wander_t: 0.0,
            predator_wander_p: 1.0,
            predator_active: true,
            predator_orient: [0.0, 180.0, 0.0],
            roost_pos: Vec3(ROOST_RADIUS, 0.0, 0.0),
            roost_time: 0.0,
            conformity: vec![0.0; n],
            frame_count: 0,
        };
        // Uniform distribution: wide range of conformity for emergent behavior
        // ~30% strong mavericks (<0.4), ~40% moderate, ~30% conformist
        for i in 0..n {
            sim.conformity[i] = sim.rng.f32_01() * 0.9 + 0.1; // 0.1..1.0 uniform
        }
        sim.scatter_in_sphere();
        sim
    }

    pub fn scatter_in_sphere(&mut self) {
        let r = BOUNDARY * 0.4;
        let base_theta: f32 = 0.7;
        let base_phi: f32 = 1.2;

        for i in 0..self.n {
            loop {
                let x = self.rng.f32_neg1_1() * r;
                let y = self.rng.f32_neg1_1() * r;
                let z = self.rng.f32_neg1_1() * r;
                if x * x + y * y + z * z <= r * r {
                    self.pos_x[i] = x;
                    self.pos_y[i] = y;
                    self.pos_z[i] = z;
                    break;
                }
            }

            let theta = base_theta + (self.rng.f32_neg1_1()) * 0.25;
            let phi = base_phi + (self.rng.f32_neg1_1()) * 0.25;
            let spd = MIN_SPEED + self.rng.f32_01() * (MAX_SPEED - MIN_SPEED) * 0.3;
            let sp = phi.sin();
            let cp = phi.cos();
            let st = theta.sin();
            let ct = theta.cos();
            self.vel_x[i] = sp * ct * spd;
            self.vel_y[i] = sp * st * spd;
            self.vel_z[i] = cp * spd;
            self.wander_theta[i] = theta;
            self.wander_phi[i] = phi;
        }
        self.predator_pos = Vec3(BOUNDARY * 0.8, 0.0, 0.0);
        self.predator_vel = Vec3(-PRED_MIN_SPEED, 0.0, 0.0);
        self.predator_wander_t = 0.0;
        self.predator_wander_p = 1.0;
        self.roost_time = 0.0;
        self.frame_count = 0;
    }

    fn update_roost(&mut self) {
        self.roost_time += ROOST_SPEED;
        let t = self.roost_time;
        // Lissajous orbit — irrational frequency ratios so it never repeats
        self.roost_pos = Vec3(
            ROOST_RADIUS * (t * 0.71).sin(),
            ROOST_RADIUS * (t * 0.37).sin() * 0.6, // flatter vertical range
            ROOST_RADIUS * (t * 0.53).cos(),
        );
    }

    fn update_predator(&mut self, com: Vec3) {
        if !self.predator_active {
            return;
        }
        let px = self.predator_pos.0;
        let py = self.predator_pos.1;
        let pz = self.predator_pos.2;
        let vx = self.predator_vel.0;
        let vy = self.predator_vel.1;
        let vz = self.predator_vel.2;
        let spd = (vx * vx + vy * vy + vz * vz).sqrt();
        let fwd = if spd > 0.001 {
            Vec3(vx / spd, vy / spd, vz / spd)
        } else {
            Vec3(1.0, 0.0, 0.0)
        };

        // Hunt: accelerate toward flock center of mass
        let dx = com.0 - px;
        let dy = com.1 - py;
        let dz = com.2 - pz;
        let d = (dx * dx + dy * dy + dz * dz).sqrt().max(0.1);
        let hunt = Vec3(
            dx / d * PRED_HUNT_ACCEL,
            dy / d * PRED_HUNT_ACCEL,
            dz / d * PRED_HUNT_ACCEL,
        );

        // Wander (lazy circling when far from flock)
        self.predator_wander_t += self.rng.f32_neg1_1() * 0.06;
        self.predator_wander_p += self.rng.f32_neg1_1() * 0.06;
        let wander = Vec3(
            self.predator_wander_t.sin() * self.predator_wander_p.cos(),
            self.predator_wander_t.sin() * self.predator_wander_p.sin(),
            self.predator_wander_t.cos(),
        );

        // Boundary avoidance
        let dist = (px * px + py * py + pz * pz).sqrt();
        let bnd = if dist > BOUNDARY - BOUNDARY_MARGIN {
            let pen = (dist - (BOUNDARY - BOUNDARY_MARGIN)) / BOUNDARY_MARGIN;
            let s = pen * pen * pen;
            Vec3(-(px / dist) * s, -(py / dist) * s, -(pz / dist) * s)
        } else {
            Vec3::ZERO
        };

        // Total desired acceleration
        let ax = hunt.0 + PRED_WANDER_W * wander.0 + PRED_BOUNDARY_W * bnd.0;
        let ay = hunt.1 + PRED_WANDER_W * wander.1 + PRED_BOUNDARY_W * bnd.1;
        let az = hunt.2 + PRED_WANDER_W * wander.2 + PRED_BOUNDARY_W * bnd.2 - PRED_GRAVITY;

        // Turn rate limiting (same as boids)
        if spd > 0.001 {
            let a_fwd = ax * fwd.0 + ay * fwd.1 + az * fwd.2;
            let lat_x = ax - a_fwd * fwd.0;
            let lat_y = ay - a_fwd * fwd.1;
            let lat_z = az - a_fwd * fwd.2;
            let lat_mag = (lat_x * lat_x + lat_y * lat_y + lat_z * lat_z).sqrt();
            let max_lat = PRED_TURN_RATE * spd;
            if lat_mag > max_lat && lat_mag > 0.001 {
                let clamp = max_lat / lat_mag;
                self.predator_vel.0 += (a_fwd * fwd.0 + lat_x * clamp) * DT;
                self.predator_vel.1 += (a_fwd * fwd.1 + lat_y * clamp) * DT;
                self.predator_vel.2 += (a_fwd * fwd.2 + lat_z * clamp) * DT;
            } else {
                self.predator_vel.0 += ax * DT;
                self.predator_vel.1 += ay * DT;
                self.predator_vel.2 += az * DT;
            }
        } else {
            self.predator_vel.0 += ax * DT;
            self.predator_vel.1 += ay * DT;
            self.predator_vel.2 += az * DT;
        }

        // Pitch-speed coupling (hawks dive fast)
        let mut new_spd = (self.predator_vel.0.powi(2) + self.predator_vel.1.powi(2) + self.predator_vel.2.powi(2)).sqrt();
        if new_spd > 0.001 {
            let pitch = self.predator_vel.2 / new_spd;
            let factor = 1.0 + (-pitch) * if pitch < 0.0 { 0.3 } else { 0.2 };
            let target = new_spd * factor;
            new_spd = new_spd + (target - new_spd) * 0.05;
        }

        // Speed clamp
        if new_spd > PRED_MAX_SPEED {
            let s = PRED_MAX_SPEED / new_spd;
            self.predator_vel.0 *= s;
            self.predator_vel.1 *= s;
            self.predator_vel.2 *= s;
        } else if new_spd > 0.0 && new_spd < PRED_MIN_SPEED {
            let s = PRED_MIN_SPEED / new_spd;
            self.predator_vel.0 *= s;
            self.predator_vel.1 *= s;
            self.predator_vel.2 *= s;
        }

        self.predator_pos.0 += self.predator_vel.0;
        self.predator_pos.1 += self.predator_vel.1;
        self.predator_pos.2 += self.predator_vel.2;

        // Keep predator above ground
        if self.predator_pos.1 < GROUND_Y {
            self.predator_pos.1 = GROUND_Y;
            if self.predator_vel.1 < 0.0 { self.predator_vel.1 = 0.0; }
        }
    }

    pub fn step(&mut self) {
        let n = self.n;
        self.frame_count += 1;

        // Center of mass
        let mut com = Vec3::ZERO;
        for i in 0..n {
            com.0 += self.pos_x[i];
            com.1 += self.pos_y[i];
            com.2 += self.pos_z[i];
        }
        let inv_n = 1.0 / n as f32;
        com = com.scale(inv_n);

        // Update attractor and predator (hawk chases flock COM)
        self.update_roost();
        self.update_predator(com);
        let pred = self.predator_pos;
        let fear_r2 = FEAR_RADIUS * FEAR_RADIUS;

        // Rehash LSH
        self.lsh.rehash(&self.pos_x, &self.pos_y, &self.pos_z, com);

        // Per-boid force computation
        for i in 0..n {
            let px = self.pos_x[i];
            let py = self.pos_y[i];
            let pz = self.pos_z[i];
            let vx = self.vel_x[i];
            let vy = self.vel_y[i];
            let vz = self.vel_z[i];

            let spd0 = (vx * vx + vy * vy + vz * vz).sqrt();
            let fwd = if spd0 > 0.001 {
                Vec3(vx / spd0, vy / spd0, vz / spd0)
            } else {
                Vec3(1.0, 0.0, 0.0)
            };

            // Direct bucket scan — single pass, no sort, no intermediate buffer
            let b = self.lsh.assignments[i] as usize;
            let bucket_len = self.lsh.bucket_len[b] as usize;
            let base = b * MAX_PER_BUCKET;
            let scan = bucket_len.min(24);

            let mut sep = Vec3::ZERO;
            let sep_r2 = SEP_RADIUS * SEP_RADIUS;
            let mut align = Vec3::ZERO;
            let mut coh = Vec3::ZERO;
            let mut nc: u32 = 0;

            for k in 0..scan {
                let j = self.lsh.bucket_data[base + k] as usize;
                if j == i { continue; }

                let dx = self.pos_x[j] - px;
                let dy = self.pos_y[j] - py;
                let dz = self.pos_z[j] - pz;
                let d2 = dx * dx + dy * dy + dz * dz;

                if d2 < sep_r2 && d2 > 0.0 {
                    let inv = 1.0 / d2;
                    sep.0 -= dx * inv;
                    sep.1 -= dy * inv;
                    sep.2 -= dz * inv;
                }

                if d2 > 0.001 {
                    align.0 += self.vel_x[j];
                    align.1 += self.vel_y[j];
                    align.2 += self.vel_z[j];
                    coh.0 += self.pos_x[j];
                    coh.1 += self.pos_y[j];
                    coh.2 += self.pos_z[j];
                    nc += 1;
                }
            }

            if nc > 0 {
                let inv_nc = 1.0 / nc as f32;
                align = align.scale(inv_nc);
                coh = Vec3(
                    coh.0 * inv_nc - px,
                    coh.1 * inv_nc - py,
                    coh.2 * inv_nc - pz,
                );
            }

            // 3D wander
            self.wander_theta[i] += (self.rng.f32_neg1_1()) * WANDER_RATE * 0.5;
            self.wander_phi[i] += (self.rng.f32_neg1_1()) * WANDER_RATE * 0.5;
            let st = self.wander_theta[i].sin();
            let ct = self.wander_theta[i].cos();
            let sp = self.wander_phi[i].sin();
            let cp = self.wander_phi[i].cos();
            let wander = Vec3(st * cp, st * sp, ct);

            // Soft boundary — mavericks sense the wall earlier and turn sooner
            let conf = self.conformity[i];
            // Mavericks (conf~0.1) get 2.5x wider margin; conformists (conf~1) get normal margin
            let margin = BOUNDARY_MARGIN * (1.0 + 1.5 * (1.0 - conf));
            let edge = BOUNDARY - margin;
            let bnd_x = if px > edge { -((px - edge) / margin).powi(2) }
                         else if px < -edge { ((-px - edge) / margin).powi(2) }
                         else { 0.0 };
            let bnd_y = if py > edge { -((py - edge) / margin).powi(2) }
                         else if py < -edge { ((-py - edge) / margin).powi(2) }
                         else { 0.0 };
            let bnd_z = if pz > edge { -((pz - edge) / margin).powi(2) }
                         else if pz < -edge { ((-pz - edge) / margin).powi(2) }
                         else { 0.0 };
            let bnd = Vec3(bnd_x, bnd_y, bnd_z);

            // Ground avoidance — soft upward push when approaching terrain
            let ground_ceil = GROUND_Y + GROUND_MARGIN;
            let ground_push = if py < ground_ceil {
                let pen = (ground_ceil - py) / GROUND_MARGIN; // 0 at ceiling, 1 at ground
                pen * pen * pen // cubic ramp — gentle at top, strong near ground
            } else {
                0.0
            };

            let gc = Vec3::ZERO; // no center pull — roost attractor handles coherence

            // Roosting attractor — orbiting point the flock swirls around
            let roost = self.roost_pos;
            let roost_pull = Vec3(
                (roost.0 - px) * W_ROOST,
                (roost.1 - py) * W_ROOST,
                (roost.2 - pz) * W_ROOST,
            );

            // Predator fear — flee mode replaces flocking
            let mut fear = Vec3::ZERO;
            let mut flee_blend: f32 = 0.0;
            if self.predator_active {
                let fdx = px - pred.0;
                let fdy = py - pred.1;
                let fdz = pz - pred.2;
                let fd2 = fdx * fdx + fdy * fdy + fdz * fdz;
                if fd2 < fear_r2 && fd2 > 0.01 {
                    let fd = fd2.sqrt();
                    let proximity = 1.0 - fd / FEAR_RADIUS;
                    flee_blend = proximity.min(1.0);
                    let strength = proximity * proximity;
                    fear = Vec3(
                        (fdx / fd) * strength,
                        (fdy / fd) * strength,
                        (fdz / fd) * strength,
                    );
                }
            }

            let flock_w = 1.0 - flee_blend;

            // Desired acceleration (before flight dynamics)
            let ax = W_SEP * sep.0
                + flock_w * conf * (W_ALIGN * (align.0 - vx) + W_COHESION * coh.0 + gc.0)
                + W_WANDER * wander.0
                + W_BOUNDARY * bnd.0
                + W_FEAR * fear.0
                + roost_pull.0;
            let ay = W_SEP * sep.1
                + flock_w * conf * (W_ALIGN * (align.1 - vy) + W_COHESION * coh.1 + gc.1)
                + W_WANDER * wander.1
                + W_BOUNDARY * bnd.1
                + W_FEAR * fear.1
                + roost_pull.1
                + W_BOUNDARY * ground_push; // push up away from terrain
            let az = W_SEP * sep.2
                + flock_w * conf * (W_ALIGN * (align.2 - vz) + W_COHESION * coh.2 + gc.2)
                + W_WANDER * wander.2
                + W_BOUNDARY * bnd.2
                + W_FEAR * fear.2
                + roost_pull.2
                - GRAVITY; // gravity pulls down (negative z)

            // ── Flight dynamics: turn rate limiting ──
            // Decompose acceleration into forward (speed change) and lateral (turning)
            if spd0 > 0.001 {
                let a_fwd = ax * fwd.0 + ay * fwd.1 + az * fwd.2; // projection onto velocity
                let lat_x = ax - a_fwd * fwd.0;
                let lat_y = ay - a_fwd * fwd.1;
                let lat_z = az - a_fwd * fwd.2;
                let lat_mag = (lat_x * lat_x + lat_y * lat_y + lat_z * lat_z).sqrt();

                let max_lat = MAX_LATERAL_ACCEL; // constant centripetal limit — faster = wider turns
                if lat_mag > max_lat && lat_mag > 0.001 {
                    let clamp = max_lat / lat_mag;
                    self.vel_x[i] += (a_fwd * fwd.0 + lat_x * clamp) * DT;
                    self.vel_y[i] += (a_fwd * fwd.1 + lat_y * clamp) * DT;
                    self.vel_z[i] += (a_fwd * fwd.2 + lat_z * clamp) * DT;
                } else {
                    self.vel_x[i] += ax * DT;
                    self.vel_y[i] += ay * DT;
                    self.vel_z[i] += az * DT;
                }
            } else {
                self.vel_x[i] += ax * DT;
                self.vel_y[i] += ay * DT;
                self.vel_z[i] += az * DT;
            }

            // ── Pitch-speed coupling: dive faster, climb slower ──
            let mut speed =
                (self.vel_x[i].powi(2) + self.vel_y[i].powi(2) + self.vel_z[i].powi(2)).sqrt();
            if speed > 0.001 {
                let pitch = self.vel_z[i] / speed; // -1 = diving, +1 = climbing
                let pitch_factor = 1.0 + (-pitch) * if pitch < 0.0 { DIVE_BOOST } else { CLIMB_PENALTY };
                let target_speed = speed * pitch_factor;
                let blend = 0.05; // gradual speed adjustment
                speed = speed + (target_speed - speed) * blend;
            }

            // Speed clamp — burst when fleeing
            let max_spd = if fear.0 != 0.0 || fear.1 != 0.0 || fear.2 != 0.0 {
                MAX_SPEED * 2.5
            } else {
                MAX_SPEED
            };

            if speed > max_spd {
                let s = max_spd / speed;
                self.vel_x[i] *= s;
                self.vel_y[i] *= s;
                self.vel_z[i] *= s;
                speed = max_spd;
            }
            if speed > 0.0 && speed < MIN_SPEED {
                let s = MIN_SPEED / speed;
                self.vel_x[i] *= s;
                self.vel_y[i] *= s;
                self.vel_z[i] *= s;
            }

            self.pos_x[i] += self.vel_x[i];
            self.pos_y[i] += self.vel_y[i];
            self.pos_z[i] += self.vel_z[i];
        }

        // Copy to interleaved buffer + compute orientations
        let to_deg = 180.0 / core::f32::consts::PI;
        for i in 0..n {
            let base = i * 3;
            self.positions_interleaved[base] = self.pos_x[i];
            self.positions_interleaved[base + 1] = self.pos_y[i];
            self.positions_interleaved[base + 2] = self.pos_z[i];

            let vx = self.vel_x[i];
            let vy = self.vel_y[i];
            let vz = self.vel_z[i];
            let horiz = (vx * vx + vy * vy).sqrt();
            self.orientations[base] = -(vz.atan2(horiz) * to_deg);      // pitch (nose down = positive)
            self.orientations[base + 1] = vy.atan2(vx) * to_deg;        // yaw
            self.orientations[base + 2] = 0.0;                           // roll
        }

        // Predator orientation
        let pvx = self.predator_vel.0;
        let pvy = self.predator_vel.1;
        let pvz = self.predator_vel.2;
        let ph = (pvx * pvx + pvy * pvy).sqrt();
        self.predator_orient = [
            -(pvz.atan2(ph) * to_deg),
            pvy.atan2(pvx) * to_deg,
            0.0,
        ];
    }
}
