#[derive(Clone, Copy)]
#[allow(dead_code)]
pub struct Vec3(pub f32, pub f32, pub f32);

impl Vec3 {
    pub const ZERO: Vec3 = Vec3(0.0, 0.0, 0.0);

    #[inline(always)]
    pub fn dot(self, o: Vec3) -> f32 {
        self.0 * o.0 + self.1 * o.1 + self.2 * o.2
    }

    #[inline(always)]
    pub fn len_sq(self) -> f32 {
        self.dot(self)
    }

    #[inline(always)]
    pub fn len(self) -> f32 {
        self.len_sq().sqrt()
    }

    #[inline(always)]
    pub fn normalize(self) -> Vec3 {
        let l = self.len();
        if l > 1e-8 {
            Vec3(self.0 / l, self.1 / l, self.2 / l)
        } else {
            Vec3(1.0, 0.0, 0.0)
        }
    }

    #[inline(always)]
    pub fn add(self, o: Vec3) -> Vec3 {
        Vec3(self.0 + o.0, self.1 + o.1, self.2 + o.2)
    }

    #[inline(always)]
    pub fn sub(self, o: Vec3) -> Vec3 {
        Vec3(self.0 - o.0, self.1 - o.1, self.2 - o.2)
    }

    #[inline(always)]
    pub fn scale(self, s: f32) -> Vec3 {
        Vec3(self.0 * s, self.1 * s, self.2 * s)
    }
}
