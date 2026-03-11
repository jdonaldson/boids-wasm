mod boids;
mod lsh;
mod rng;
mod vec3;

use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct BoidsWasm {
    sim: boids::Simulation,
    paused: bool,
    pred_buf: [f32; 3],
}

#[wasm_bindgen]
impl BoidsWasm {
    #[wasm_bindgen(constructor)]
    pub fn new(n: usize) -> Self {
        let sim = boids::Simulation::new(n, 0xDEAD_BEEF_CAFE_1234);
        BoidsWasm {
            sim,
            paused: false,
            pred_buf: [0.0; 3],
        }
    }

    pub fn step(&mut self) -> js_sys::Float32Array {
        if !self.paused {
            self.sim.step();
        }
        let p = self.sim.predator_pos;
        self.pred_buf = [p.0, p.1, p.2];
        unsafe { js_sys::Float32Array::view(&self.sim.positions_interleaved) }
    }

    pub fn orientations(&self) -> js_sys::Float32Array {
        unsafe { js_sys::Float32Array::view(&self.sim.orientations) }
    }

    pub fn predator_pos(&self) -> js_sys::Float32Array {
        unsafe { js_sys::Float32Array::view(&self.pred_buf) }
    }

    pub fn predator_orient(&self) -> js_sys::Float32Array {
        unsafe { js_sys::Float32Array::view(&self.sim.predator_orient) }
    }

    pub fn predator_active(&self) -> bool {
        self.sim.predator_active
    }

    pub fn set_predator_active(&mut self, active: bool) {
        self.sim.predator_active = active;
    }

    pub fn reset(&mut self) {
        self.sim.scatter_in_sphere();
    }

    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
    }

    pub fn count(&self) -> usize {
        self.sim.n
    }
}
