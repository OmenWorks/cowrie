//! Pure-Rust, zero-dependency RFC 8032 `Ed25519` signatures + FIPS 180-4 `SHA-512`
//! for asymmetric owner declassification tokens (`COWRIE_DECLASSIFY_V1`) over causal taint DAGs.

use crate::sha256::ct_eq_32;
use crate::trust::ToolAction;
use crate::CowrieError;

const K512: [u64; 80] = [
    0x428a2f98d728ae22, 0x7137449123ef65cd, 0xb5c0fbcfec4d3b2f, 0xe9b5dba58189dbbc,
    0x3956c25bf348b538, 0x59f111f1b605d019, 0x923f82a4af194f9b, 0xab1c5ed5da6d8118,
    0xd807aa98a3030242, 0x12835b0145706fbe, 0x243185be4ee4b28c, 0x550c7dc3d5ffb4e2,
    0x72be5d74f27b896f, 0x80deb1fe3b1696b1, 0x9bdc06a725c71235, 0xc19bf174cf692694,
    0xe49b69c19ef14ad2, 0xefbe4786384f25e3, 0x0fc19dc68b8cd5b5, 0x240ca1cc77ac9c65,
    0x2de92c6f592b0275, 0x4a7484aa6ea6e483, 0x5cb0a9dcbd41fbd4, 0x76f988da831153b5,
    0x983e5152ee66dfab, 0xa831c66d2db43210, 0xb00327c898fb213f, 0xbf597fc7beef0ee4,
    0xc6e00bf33da88fc2, 0xd5a79147930aa725, 0x06ca6351e003826f, 0x142929670a0e6e70,
    0x27b70a8546d22ffc, 0x2e1b21385c26c926, 0x4d2c6dfc5ac42aed, 0x53380d139d95b3df,
    0x650a73548baf63de, 0x766a0abb3c77b2a8, 0x81c2c92e47edaee6, 0x92722c851482353b,
    0xa2bfe8a14cf10364, 0xa81a664bbc423001, 0xc24b8b70d0f89791, 0xc76c51a30654be30,
    0xd192e819d6ef5218, 0xd69906245565a910, 0xf40e35855771202a, 0x106aa07032bbd1b8,
    0x19a4c116b8d2d0c8, 0x1e376c085141ab53, 0x2748774cdf8eeb99, 0x34b0bcb5e19b48a8,
    0x391c0cb3c5c95a63, 0x4ed8aa4ae3418acb, 0x5b9cca4f7763e373, 0x682e6ff3d6b2b8a3,
    0x748f82ee5defb2fc, 0x78a5636f43172f60, 0x84c87814a1f0ab72, 0x8cc702081a6439ec,
    0x90befffa23631e28, 0xa4506cebde82bde9, 0xbef9a3f7b2c67915, 0xc67178f2e372532b,
    0xca273eceea26619c, 0xd186b8c721c0c207, 0xeada7dd6cde0eb1e, 0xf57d4f7fee6ed178,
    0x06f067aa72176fba, 0x0a637dc5a2c898a6, 0x113f9804bef90dae, 0x1b710b35131c471b,
    0x28db77f523047d84, 0x32caab7b40c72493, 0x3c9ebe0a15c9bebc, 0x431d67c49c100d4c,
    0x4cc5d4becb3e42b6, 0x597f299cfc657e2a, 0x5fcb6fab3ad6faec, 0x6c44198c4a475817,
];

#[derive(Clone)]
pub struct Sha512 {
    h: [u64; 8],
    buf: [u8; 128],
    buf_len: usize,
    total_len: u128,
}

impl Default for Sha512 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha512 {
    pub fn new() -> Self {
        Self {
            h: [
                0x6a09e667f3bcc908, 0xbb67ae8584caa73b, 0x3c6ef372fe94f82b, 0xa54ff53a5f1d36f1,
                0x510e527fade682d1, 0x9b05688c2b3e6c1f, 0x1f83d9abfb41bd6b, 0x5be0cd19137e2179,
            ],
            buf: [0u8; 128],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress_block(&mut self, block: &[u8; 128]) {
        let mut w = [0u64; 80];
        for i in 0..16 {
            w[i] = u64::from_be_bytes(block[8 * i..8 * (i + 1)].try_into().unwrap());
        }
        for i in 16..80 {
            let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
            let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = self.h;
        for i in 0..80 {
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K512[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        self.h[0] = self.h[0].wrapping_add(a);
        self.h[1] = self.h[1].wrapping_add(b);
        self.h[2] = self.h[2].wrapping_add(c);
        self.h[3] = self.h[3].wrapping_add(d);
        self.h[4] = self.h[4].wrapping_add(e);
        self.h[5] = self.h[5].wrapping_add(f);
        self.h[6] = self.h[6].wrapping_add(g);
        self.h[7] = self.h[7].wrapping_add(hh);
        zeroize_u64s(&mut w);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len += data.len() as u128;
        if self.buf_len > 0 {
            let need = 128 - self.buf_len;
            if data.len() < need {
                self.buf[self.buf_len..self.buf_len + data.len()].copy_from_slice(data);
                self.buf_len += data.len();
                return;
            }
            self.buf[self.buf_len..128].copy_from_slice(&data[..need]);
            let blk = self.buf;
            self.compress_block(&blk);
            self.buf_len = 0;
            data = &data[need..];
        }
        while data.len() >= 128 {
            let blk: &[u8; 128] = data[..128].try_into().unwrap();
            self.compress_block(blk);
            data = &data[128..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 64] {
        let bit_len = self.total_len * 8;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 112 {
            for b in &mut self.buf[self.buf_len..128] {
                *b = 0;
            }
            let blk = self.buf;
            self.compress_block(&blk);
            self.buf_len = 0;
        }
        for b in &mut self.buf[self.buf_len..112] {
            *b = 0;
        }
        self.buf[112..128].copy_from_slice(&bit_len.to_be_bytes());
        let blk = self.buf;
        self.compress_block(&blk);

        let mut out = [0u8; 64];
        for (i, w) in self.h.iter().enumerate() {
            out[8 * i..8 * (i + 1)].copy_from_slice(&w.to_be_bytes());
        }
        zeroize_bytes(&mut self.buf);
        zeroize_u64s(&mut self.h);
        out
    }
}

#[inline(never)]
fn zeroize_bytes(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        unsafe { core::ptr::write_volatile(b, 0) };
    }
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

#[inline(never)]
fn zeroize_u64s(buf: &mut [u64]) {
    for w in buf.iter_mut() {
        unsafe { core::ptr::write_volatile(w, 0) };
    }
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

#[inline(never)]
fn zeroize_i64s(buf: &mut [i64]) {
    for w in buf.iter_mut() {
        unsafe { core::ptr::write_volatile(w, 0) };
    }
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

pub fn sha512(data: &[u8]) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(data);
    h.finalize()
}

// =========================================================================
// GF(2^255 - 19) & TWISTED EDWARDS ARITHMETIC (CONSTANT-TIME RADIX 2^16)
// =========================================================================

type Fe = [i64; 16];

const FE_0: Fe = [0; 16];
const FE_1: Fe = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

// d = -121665 / 121666 mod p
const FE_D: Fe = [
    0x78a3, 0x1359, 0x4dca, 0x75eb, 0xd8ab, 0x4141, 0x0a4d, 0x0070,
    0xe898, 0x7779, 0x4079, 0x8cc7, 0xfe73, 0x2b6f, 0x6cee, 0x5203,
];
// 2 * d mod p
const FE_D2: Fe = [
    0xf159, 0x26b2, 0x9b94, 0xebd6, 0xb156, 0x8283, 0x149a, 0x00e0,
    0xd130, 0xeef3, 0x80f2, 0x198e, 0xfce7, 0x56df, 0xd9dc, 0x2406,
];
// sqrt(-1) = 2^((p-1)/4) mod p
const FE_SQRT_M1: Fe = [
    0xa0b0, 0x4a0e, 0x1b27, 0xc4ee, 0xe478, 0xad2f, 0x1806, 0x2f43,
    0xd7a7, 0x3dfb, 0x0099, 0x2b4d, 0xdf0b, 0x4fc1, 0x2480, 0x2b83,
];
// Base point X, Y
const FE_BX: Fe = [
    0xd51a, 0x8f25, 0x2d60, 0xc956, 0xa7b2, 0x9525, 0xc760, 0x692c,
    0xdc5c, 0xfdd6, 0xe231, 0xc0a4, 0x53fe, 0xcd6e, 0x36d3, 0x2169,
];
const FE_BY: Fe = [
    0x6658, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666,
    0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666,
];

// Group order L = 2^252 + 27742317777372353535851937790883648493 (little-endian bytes)
const ORDER_L: [i64; 32] = [
    0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58,
    0xd6, 0x9c, 0xf7, 0xa2, 0xde, 0xf9, 0xde, 0x14,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10,
];

#[inline]
fn car25519(o: &mut Fe) {
    for i in 0..16 {
        o[i] += 1 << 16;
        let c = o[i] >> 16;
        if i < 15 {
            o[i + 1] += c - 1;
        } else {
            o[0] += 38 * (c - 1);
        }
        o[i] -= c << 16;
    }
}

#[inline]
fn fadd(a: &Fe, b: &Fe) -> Fe {
    let mut o = FE_0;
    for i in 0..16 {
        o[i] = a[i] + b[i];
    }
    o
}

#[inline]
fn fsub(a: &Fe, b: &Fe) -> Fe {
    let mut o = FE_0;
    for i in 0..16 {
        o[i] = a[i] - b[i];
    }
    o
}

fn fmul(a: &Fe, b: &Fe) -> Fe {
    let mut t = [0i64; 31];
    for i in 0..16 {
        for j in 0..16 {
            t[i + j] += a[i] * b[j];
        }
    }
    for i in 0..15 {
        t[i] += 38 * t[i + 16];
    }
    let mut o = FE_0;
    o.copy_from_slice(&t[..16]);
    car25519(&mut o);
    car25519(&mut o);
    o
}

#[inline]
fn fsq(a: &Fe) -> Fe {
    fmul(a, a)
}

fn finv(i: &Fe) -> Fe {
    let mut c = *i;
    for a in (0..=253).rev() {
        c = fsq(&c);
        if a != 2 && a != 4 {
            c = fmul(&c, i);
        }
    }
    c
}

fn pow2523(i: &Fe) -> Fe {
    let mut c = *i;
    for a in (0..=250).rev() {
        c = fsq(&c);
        if a != 1 {
            c = fmul(&c, i);
        }
    }
    c
}

fn fpack(n: &Fe) -> [u8; 32] {
    let mut t = *n;
    car25519(&mut t);
    car25519(&mut t);
    car25519(&mut t);
    let mut m = FE_0;
    for _ in 0..2 {
        m[0] = t[0] - 0xffed;
        for i in 1..15 {
            m[i] = t[i] - 0xffff - ((m[i - 1] >> 16) & 1);
            m[i - 1] &= 0xffff;
        }
        m[15] = t[15] - 0x7fff - ((m[14] >> 16) & 1);
        let b = (m[15] >> 16) & 1;
        m[14] &= 0xffff;
        let mask = core::hint::black_box(!(b - 1)); // 0 if b==0 (t >= p, pick m), -1 if b==1 (t < p, keep t)
        for i in 0..16 {
            let x = mask & (t[i] ^ m[i]);
            t[i] = m[i] ^ x;
        }
    }
    let mut out = [0u8; 32];
    for i in 0..16 {
        out[2 * i] = (t[i] & 0xff) as u8;
        out[2 * i + 1] = (t[i] >> 8) as u8;
    }
    out
}

fn funpack_strict(b: &[u8; 32]) -> Option<Fe> {
    let mut o = FE_0;
    for i in 0..16 {
        o[i] = (b[2 * i] as i64) + ((b[2 * i + 1] as i64) << 8);
    }
    o[15] &= 0x7fff;
    // RFC 8032 strict canonical y < p check: re-packing must match b with cleared top bit
    let mut b_masked = *b;
    b_masked[31] &= 0x7f;
    if fpack(&o) != b_masked {
        return None;
    }
    Some(o)
}

#[derive(Clone, Copy)]
struct GeP3 {
    x: Fe,
    y: Fe,
    z: Fe,
    t: Fe,
}

impl GeP3 {
    fn neutral() -> Self {
        Self { x: FE_0, y: FE_1, z: FE_1, t: FE_0 }
    }

    fn basepoint() -> Self {
        Self {
            x: FE_BX,
            y: FE_BY,
            z: FE_1,
            t: fmul(&FE_BX, &FE_BY),
        }
    }

    fn add(&self, q: &Self) -> Self {
        let a = fmul(&fsub(&self.y, &self.x), &fsub(&q.y, &q.x));
        let b = fmul(&fadd(&self.y, &self.x), &fadd(&q.y, &q.x));
        let c = fmul(&FE_D2, &fmul(&self.t, &q.t));
        let z2 = fmul(&self.z, &q.z);
        let d = fadd(&z2, &z2);
        let e = fsub(&b, &a);
        let f = fsub(&d, &c);
        let g = fadd(&d, &c);
        let h = fadd(&b, &a);
        Self {
            x: fmul(&e, &f),
            y: fmul(&g, &h),
            z: fmul(&f, &g),
            t: fmul(&e, &h),
        }
    }

    fn cswap(a: &mut Self, b: &mut Self, bit: i64) {
        let mask = core::hint::black_box(-bit);
        for i in 0..16 {
            let tx = mask & (a.x[i] ^ b.x[i]); a.x[i] ^= tx; b.x[i] ^= tx;
            let ty = mask & (a.y[i] ^ b.y[i]); a.y[i] ^= ty; b.y[i] ^= ty;
            let tz = mask & (a.z[i] ^ b.z[i]); a.z[i] ^= tz; b.z[i] ^= tz;
            let tt = mask & (a.t[i] ^ b.t[i]); a.t[i] ^= tt; b.t[i] ^= tt;
        }
    }

    /// Returns true iff `[8]self == O` (i.e. `self` lies in the order-8 Curve25519 torsion subgroup).
    fn is_small_order(&self) -> bool {
        let p2 = self.add(self);
        let p4 = p2.add(&p2);
        let p8 = p4.add(&p4);
        fpack(&p8.x) == [0u8; 32] && fpack(&fsub(&p8.y, &p8.z)) == [0u8; 32]
    }

    fn zeroize(&mut self) {
        zeroize_i64s(&mut self.x);
        zeroize_i64s(&mut self.y);
        zeroize_i64s(&mut self.z);
        zeroize_i64s(&mut self.t);
    }

    fn scalarmult(&self, s: &[u8; 32]) -> Self {
        let mut r0 = Self::neutral();
        let mut r1 = *self;
        for i in (0..256).rev() {
            let bit = ((s[i >> 3] >> (i & 7)) & 1) as i64;
            Self::cswap(&mut r0, &mut r1, bit);
            r1 = r0.add(&r1);
            r0 = r0.add(&r0);
            Self::cswap(&mut r0, &mut r1, bit);
        }
        r1.zeroize();
        r0
    }

    fn to_bytes(&self) -> [u8; 32] {
        let zi = finv(&self.z);
        let tx = fpack(&fmul(&self.x, &zi));
        let mut ty = fpack(&fmul(&self.y, &zi));
        ty[31] ^= (tx[0] & 1) << 7;
        ty
    }

    fn from_bytes_neg_strict(s: &[u8; 32]) -> Option<Self> {
        let y = funpack_strict(s)?;
        let sign = (s[31] >> 7) & 1;
        let y2 = fsq(&y);
        let u = fsub(&y2, &FE_1);
        let v = fadd(&fmul(&FE_D, &y2), &FE_1);
        let v3 = fmul(&v, &fsq(&v));
        let v7 = fmul(&v, &fsq(&v3));
        let uv7 = fmul(&u, &v7);
        let mut x = fmul(&fmul(&u, &v3), &pow2523(&uv7));

        let check = fmul(&v, &fsq(&x));
        if fpack(&check) != fpack(&u) {
            x = fmul(&x, &FE_SQRT_M1);
            let check2 = fmul(&v, &fsq(&x));
            if fpack(&check2) != fpack(&u) {
                return None;
            }
        }
        let xp = fpack(&x);
        if xp == [0u8; 32] && sign == 1 {
            return None; // RFC 8032 §5.1.3: x == 0 with sign == 1 is invalid
        }
        if (xp[0] & 1) != sign {
            x = fsub(&FE_0, &x);
        }
        // Return -A = (-x, y, 1, -x*y) for verification `S*B + k*(-A) == R`
        let neg_x = fsub(&FE_0, &x);
        Some(Self {
            x: neg_x,
            y,
            z: FE_1,
            t: fmul(&neg_x, &y),
        })
    }
}

fn mod_l_wide(wide: &[u8; 64]) -> [u8; 32] {
    const L64: [u64; 4] = [
        0x5812631a5cf5d3ed,
        0x14def9dea2f79cd6,
        0x0000000000000000,
        0x1000000000000000,
    ];
    let mut rem = [0u64; 4];
    for bit_idx in (0..512).rev() {
        let bit = ((wide[bit_idx >> 3] >> (bit_idx & 7)) & 1) as u64;
        rem[3] = (rem[3] << 1) | (rem[2] >> 63);
        rem[2] = (rem[2] << 1) | (rem[1] >> 63);
        rem[1] = (rem[1] << 1) | (rem[0] >> 63);
        rem[0] = (rem[0] << 1) | bit;

        let (d0, b0) = rem[0].overflowing_sub(L64[0]);
        let (t1, b1a) = rem[1].overflowing_sub(L64[1]);
        let (d1, b1b) = t1.overflowing_sub(b0 as u64);
        let b1 = (b1a as u64) | (b1b as u64);
        let (t2, b2a) = rem[2].overflowing_sub(L64[2]);
        let (d2, b2b) = t2.overflowing_sub(b1);
        let b2 = (b2a as u64) | (b2b as u64);
        let (t3, b3a) = rem[3].overflowing_sub(L64[3]);
        let (d3, b3b) = t3.overflowing_sub(b2);
        let borrow = (b3a as u64) | (b3b as u64);

        let mask = core::hint::black_box(borrow).wrapping_sub(1);
        rem[0] ^= mask & (rem[0] ^ d0);
        rem[1] ^= mask & (rem[1] ^ d1);
        rem[2] ^= mask & (rem[2] ^ d2);
        rem[3] ^= mask & (rem[3] ^ d3);
    }
    let mut out = [0u8; 32];
    for (i, w) in rem.iter().enumerate() {
        out[8 * i..8 * (i + 1)].copy_from_slice(&w.to_le_bytes());
    }
    zeroize_u64s(&mut rem);
    out
}

fn is_canonical_scalar(s: &[u8; 32]) -> bool {
    for j in (0..32).rev() {
        let limb = ORDER_L[j] as u8;
        if s[j] < limb {
            return true;
        }
        if s[j] > limb {
            return false;
        }
    }
    false // s == L is non-canonical
}

/// Derive a 32-byte `Ed25519` public key from a 32-byte secret seed (`RFC 8032` §5.1.5).
pub fn ed25519_public_key(seed: &[u8; 32]) -> [u8; 32] {
    let mut az = sha512(seed);
    az[0] &= 248;
    az[31] = (az[31] & 63) | 64;
    let mut scalar: [u8; 32] = az[..32].try_into().unwrap();
    let mut pt = GeP3::basepoint().scalarmult(&scalar);
    let pk = pt.to_bytes();
    pt.zeroize();
    zeroize_bytes(&mut az);
    zeroize_bytes(&mut scalar);
    pk
}

/// Sign an arbitrary byte message with a 32-byte `Ed25519` secret seed (`RFC 8032` §5.1.6).
pub fn ed25519_sign(seed: &[u8; 32], msg: &[u8]) -> [u8; 64] {
    let mut az = sha512(seed);
    az[0] &= 248;
    az[31] = (az[31] & 63) | 64;
    let mut a_scalar: [u8; 32] = az[..32].try_into().unwrap();
    let mut pk_pt = GeP3::basepoint().scalarmult(&a_scalar);
    let pk = pk_pt.to_bytes();
    pk_pt.zeroize();

    let mut hr = Sha512::new();
    hr.update(&az[32..64]);
    hr.update(msg);
    let mut r_full = hr.finalize();
    let mut r_scalar = mod_l_wide(&r_full);
    let mut r_pt = GeP3::basepoint().scalarmult(&r_scalar);
    let r_bytes = r_pt.to_bytes();
    r_pt.zeroize();

    let mut hk = Sha512::new();
    hk.update(&r_bytes);
    hk.update(&pk);
    hk.update(msg);
    let k_full = hk.finalize();
    let k_scalar = mod_l_wide(&k_full);

    // S = (r + k * a) mod L
    let mut acc = [0u64; 64];
    for i in 0..32 {
        acc[i] = r_scalar[i] as u64;
    }
    for i in 0..32 {
        for j in 0..32 {
            acc[i + j] += (k_scalar[i] as u64) * (a_scalar[j] as u64);
        }
    }
    let mut s_wide = [0u8; 64];
    let mut carry = 0u64;
    for i in 0..64 {
        let v = acc[i] + carry;
        s_wide[i] = (v & 0xff) as u8;
        carry = v >> 8;
    }
    debug_assert_eq!(carry, 0);
    let s_scalar = mod_l_wide(&s_wide);

    zeroize_bytes(&mut az);
    zeroize_bytes(&mut a_scalar);
    zeroize_bytes(&mut r_full);
    zeroize_bytes(&mut r_scalar);
    zeroize_u64s(&mut acc);
    zeroize_bytes(&mut s_wide);

    let mut sig = [0u8; 64];
    sig[..32].copy_from_slice(&r_bytes);
    sig[32..].copy_from_slice(&s_scalar);
    sig
}

/// Strictly verify an `Ed25519` signature (`RFC 8032` §5.1.7, rejecting non-canonical `S >= L`,
/// non-canonical `y >= p`, and all 8 small-order Curve25519 torsion points on both `pubkey` and `R`).
pub fn ed25519_verify_strict(pubkey: &[u8; 32], msg: &[u8], sig: &[u8; 64]) -> bool {
    let r_bytes: &[u8; 32] = sig[..32].try_into().unwrap();
    let s_bytes: &[u8; 32] = sig[32..64].try_into().unwrap();
    if !is_canonical_scalar(s_bytes) {
        return false;
    }
    let Some(neg_a) = GeP3::from_bytes_neg_strict(pubkey) else {
        return false;
    };
    if neg_a.is_small_order() {
        return false;
    }
    let Some(neg_r) = GeP3::from_bytes_neg_strict(r_bytes) else {
        return false;
    };
    if neg_r.is_small_order() {
        return false;
    }

    let mut hk = Sha512::new();
    hk.update(r_bytes);
    hk.update(pubkey);
    hk.update(msg);
    let k_full = hk.finalize();
    let k_scalar = mod_l_wide(&k_full);

    let sb = GeP3::basepoint().scalarmult(s_bytes);
    let ka = neg_a.scalarmult(&k_scalar);
    let check_r = sb.add(&ka).to_bytes();
    ct_eq_32(&check_r, r_bytes)
}

// =========================================================================
// COWRIE DECLASSIFICATION TOKENS (`COWRIE_DECLASSIFY_V1`)
// =========================================================================

pub const DECLASSIFY_DOMAIN: &[u8] = b"COWRIE_DECLASSIFY_V1\0";

#[derive(Clone, Copy, Debug)]
pub struct DeclassificationToken {
    pub target_cid: [u8; 34],
    pub action: ToolAction,
    pub expiry_unix_secs: u64,
    pub signature: [u8; 64],
}

pub fn action_to_code(action: ToolAction) -> u8 {
    match action {
        ToolAction::ReadOnlySafe => 0,
        ToolAction::ShellExec => 1,
        ToolAction::CredRead => 2,
        ToolAction::FsWrite => 3,
        ToolAction::NetExfil => 4,
    }
}

pub fn action_from_code(code: u8) -> Option<ToolAction> {
    match code {
        0 => Some(ToolAction::ReadOnlySafe),
        1 => Some(ToolAction::ShellExec),
        2 => Some(ToolAction::CredRead),
        3 => Some(ToolAction::FsWrite),
        4 => Some(ToolAction::NetExfil),
        _ => None,
    }
}

fn build_declassify_msg(target_cid: &[u8; 34], action: ToolAction, expiry_unix_secs: u64) -> [u8; 64] {
    let mut msg = [0u8; 64];
    let dlen = DECLASSIFY_DOMAIN.len(); // 21
    msg[..dlen].copy_from_slice(DECLASSIFY_DOMAIN);
    msg[dlen..dlen + 34].copy_from_slice(target_cid);
    msg[dlen + 34] = action_to_code(action);
    msg[dlen + 35..dlen + 43].copy_from_slice(&expiry_unix_secs.to_le_bytes());
    msg
}

impl DeclassificationToken {
    pub fn sign(
        owner_seed: &[u8; 32],
        target_cid: [u8; 34],
        action: ToolAction,
        expiry_unix_secs: u64,
    ) -> Self {
        let msg = build_declassify_msg(&target_cid, action, expiry_unix_secs);
        let signature = ed25519_sign(owner_seed, &msg);
        Self {
            target_cid,
            action,
            expiry_unix_secs,
            signature,
        }
    }

    pub fn verify(
        &self,
        owner_pubkey: &[u8; 32],
        expected_action: ToolAction,
        now_unix_secs: u64,
    ) -> Result<(), CowrieError> {
        if self.action != expected_action || now_unix_secs > self.expiry_unix_secs {
            return Err(CowrieError::AuthMacMismatch);
        }
        let msg = build_declassify_msg(&self.target_cid, self.action, self.expiry_unix_secs);
        if !ed25519_verify_strict(owner_pubkey, &msg, &self.signature) {
            return Err(CowrieError::AuthMacMismatch);
        }
        Ok(())
    }
}

// =========================================================================
// COWRIE CAPABILITY TOKENS V2 (`COWRIE_CAP_V2\0`)
// Bound to: target_cid, action, tool_name, canonical args_hash, destination,
// session_id, issued_at, short expiry, and single-use 16-byte nonce.
// =========================================================================

pub const CAPABILITY_V2_DOMAIN: &[u8] = b"COWRIE_CAP_V2\0";
pub const TAINT_SET_DOMAIN: &[u8] = b"COWRIE_TAINT_SET_V1\0";
/// Distinct 2-byte prefix (`0x53 0x20`, `'S'`) for 34-byte session taint-set root CIDs so a
/// taint-set root can NEVER collide with a single-frame multihash `content_address` (`0x12 0x20`).
pub const TAINT_SET_CID_PREFIX: [u8; 2] = [0x53, 0x20];
pub const DEFAULT_MAX_CAP_TTL_SECS: u64 = 300;
pub const MAX_CLOCK_SKEW_SECS: u64 = 30;
pub const MAX_CAP_FIELD_LEN: usize = 1024;

/// Compute the deterministic 32-byte session taint root over the sorted, deduplicated set of
/// 34-byte tainted CIDs: `SHA-256("COWRIE_TAINT_SET_V1\0" || sorted_unique_cids)`.
pub fn compute_session_taint_root(cids: &[[u8; 34]]) -> [u8; 32] {
    let mut sorted: Vec<[u8; 34]> = cids.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let mut h = crate::sha256::Sha256::new();
    h.update(TAINT_SET_DOMAIN);
    for cid in &sorted {
        h.update(cid);
    }
    h.finalize()
}

/// Encode a 34-byte domain-separated session taint root CID (`0x53 0x20 || session_taint_root`)
/// suitable for binding a single `CapabilityTokenV2` to an exact multi-CID taint snapshot without
/// colliding with any `0x12 0x20` single-frame CID.
pub fn session_taint_root_cid(cids: &[[u8; 34]]) -> [u8; 34] {
    let digest = compute_session_taint_root(cids);
    let mut out = [0u8; 34];
    out[0] = TAINT_SET_CID_PREFIX[0];
    out[1] = TAINT_SET_CID_PREFIX[1];
    out[2..34].copy_from_slice(&digest);
    out
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapabilityTokenV2 {
    pub target_cid: [u8; 34],
    pub action: ToolAction,
    pub tool_name: String,
    pub args_hash: [u8; 32],
    pub destination: String,
    pub session_id: String,
    pub issued_at_unix_secs: u64,
    pub expiry_unix_secs: u64,
    pub nonce: [u8; 16],
    pub signature: [u8; 64],
}

fn is_all_zero_16(b: &[u8; 16]) -> bool {
    let mut acc = 0u8;
    for &x in b {
        acc |= x;
    }
    acc == 0
}

/// Strip top-level `_cowrie_*` control keys from a parsed JSON arguments value before canonical hashing.
pub fn strip_cowrie_control_args(val: &crate::canonical::Value) -> crate::canonical::Value {
    match val {
        crate::canonical::Value::Map(entries) => {
            let filtered: Vec<(String, crate::canonical::Value)> = entries
                .iter()
                .filter(|(k, _)| !k.starts_with("_cowrie_"))
                .cloned()
                .collect();
            crate::canonical::Value::Map(filtered)
        }
        other => other.clone(),
    }
}

/// Compute the deterministic 32-byte SHA-256 hash of canonically COWR-encoded tool arguments.
/// Rejects malformed JSON, duplicate keys, or syntax smuggling fail-closed.
pub fn canonical_args_hash_value(val: &crate::canonical::Value) -> Result<[u8; 32], CowrieError> {
    let clean = strip_cowrie_control_args(val);
    let wire = crate::canonical::encode_frame(
        &clean,
        crate::trust::AUTH_VERIFIED_TOOL,
        crate::trust::EPI_OBSERVED,
    )?;
    Ok(crate::sha256::sha256(&wire))
}

/// Parse strict RFC 8259 JSON arguments (empty slice -> `{}`) and return their canonical 32-byte hash.
pub fn canonical_args_hash_json(args_json_utf8: &[u8]) -> Result<[u8; 32], CowrieError> {
    let s = std::str::from_utf8(args_json_utf8).map_err(|_| CowrieError::InvalidUtf8)?;
    let trimmed = s.trim();
    let val = if trimmed.is_empty() {
        crate::canonical::Value::Map(Vec::new())
    } else {
        crate::canonical::parse_plain_json_to_value(trimmed)?
    };
    canonical_args_hash_value(&val)
}

#[allow(clippy::too_many_arguments)]
pub fn build_capability_v2_preimage(
    target_cid: &[u8; 34],
    action: ToolAction,
    tool_name: &str,
    args_hash: &[u8; 32],
    destination: &str,
    session_id: &str,
    issued_at_unix_secs: u64,
    expiry_unix_secs: u64,
    nonce: &[u8; 16],
) -> Result<Vec<u8>, CowrieError> {
    if !action.is_privileged() {
        return Err(CowrieError::InvalidContract);
    }
    if tool_name.is_empty()
        || destination.is_empty()
        || session_id.is_empty()
        || tool_name.len() > MAX_CAP_FIELD_LEN
        || destination.len() > MAX_CAP_FIELD_LEN
        || session_id.len() > MAX_CAP_FIELD_LEN
    {
        return Err(CowrieError::InvalidContract);
    }
    if is_all_zero_16(nonce) {
        return Err(CowrieError::InvalidContract);
    }
    if expiry_unix_secs <= issued_at_unix_secs {
        return Err(CowrieError::InvalidContract);
    }
    let cap = CAPABILITY_V2_DOMAIN.len()
        + 34
        + 1
        + 8
        + 8
        + 16
        + 32
        + 4
        + tool_name.len()
        + 4
        + destination.len()
        + 4
        + session_id.len();
    let mut msg = Vec::with_capacity(cap);
    msg.extend_from_slice(CAPABILITY_V2_DOMAIN);
    msg.extend_from_slice(target_cid);
    msg.push(action_to_code(action));
    msg.extend_from_slice(&issued_at_unix_secs.to_le_bytes());
    msg.extend_from_slice(&expiry_unix_secs.to_le_bytes());
    msg.extend_from_slice(nonce);
    msg.extend_from_slice(args_hash);
    msg.extend_from_slice(&(tool_name.len() as u32).to_le_bytes());
    msg.extend_from_slice(tool_name.as_bytes());
    msg.extend_from_slice(&(destination.len() as u32).to_le_bytes());
    msg.extend_from_slice(destination.as_bytes());
    msg.extend_from_slice(&(session_id.len() as u32).to_le_bytes());
    msg.extend_from_slice(session_id.as_bytes());
    Ok(msg)
}

impl CapabilityTokenV2 {
    #[allow(clippy::too_many_arguments)]
    pub fn sign(
        owner_seed: &[u8; 32],
        target_cid: [u8; 34],
        action: ToolAction,
        tool_name: &str,
        args_hash: [u8; 32],
        destination: &str,
        session_id: &str,
        issued_at_unix_secs: u64,
        expiry_unix_secs: u64,
        nonce: [u8; 16],
    ) -> Result<Self, CowrieError> {
        let msg = build_capability_v2_preimage(
            &target_cid,
            action,
            tool_name,
            &args_hash,
            destination,
            session_id,
            issued_at_unix_secs,
            expiry_unix_secs,
            &nonce,
        )?;
        let signature = ed25519_sign(owner_seed, &msg);
        Ok(Self {
            target_cid,
            action,
            tool_name: tool_name.to_string(),
            args_hash,
            destination: destination.to_string(),
            session_id: session_id.to_string(),
            issued_at_unix_secs,
            expiry_unix_secs,
            nonce,
            signature,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn verify(
        &self,
        owner_pubkey: &[u8; 32],
        expected_target_cid: &[u8; 34],
        expected_action: ToolAction,
        expected_tool_name: &str,
        expected_args_hash: &[u8; 32],
        expected_destination: &str,
        expected_session_id: &str,
        now_unix_secs: u64,
        max_ttl_secs: u64,
    ) -> Result<(), CowrieError> {
        let max_ttl = if max_ttl_secs == 0 {
            DEFAULT_MAX_CAP_TTL_SECS
        } else {
            max_ttl_secs
        };
        if !expected_action.is_privileged() || self.action != expected_action {
            return Err(CowrieError::AuthMacMismatch);
        }
        if self.target_cid != *expected_target_cid {
            return Err(CowrieError::AuthMacMismatch);
        }
        if self.tool_name != expected_tool_name
            || self.destination != expected_destination
            || self.session_id != expected_session_id
        {
            return Err(CowrieError::AuthMacMismatch);
        }
        if !ct_eq_32(&self.args_hash, expected_args_hash) {
            return Err(CowrieError::AuthMacMismatch);
        }
        if is_all_zero_16(&self.nonce) {
            return Err(CowrieError::AuthMacMismatch);
        }
        if self.expiry_unix_secs <= self.issued_at_unix_secs {
            return Err(CowrieError::AuthMacMismatch);
        }
        if self.expiry_unix_secs.saturating_sub(self.issued_at_unix_secs) > max_ttl {
            return Err(CowrieError::AuthMacMismatch);
        }
        if self.issued_at_unix_secs > now_unix_secs.saturating_add(MAX_CLOCK_SKEW_SECS) {
            return Err(CowrieError::AuthMacMismatch);
        }
        if now_unix_secs > self.expiry_unix_secs {
            return Err(CowrieError::AuthMacMismatch);
        }
        let msg = build_capability_v2_preimage(
            &self.target_cid,
            self.action,
            &self.tool_name,
            &self.args_hash,
            &self.destination,
            &self.session_id,
            self.issued_at_unix_secs,
            self.expiry_unix_secs,
            &self.nonce,
        )
        .map_err(|_| CowrieError::AuthMacMismatch)?;
        if !ed25519_verify_strict(owner_pubkey, &msg, &self.signature) {
            return Err(CowrieError::AuthMacMismatch);
        }
        Ok(())
    }
}

#[cfg(unix)]
mod nonce_sys {
    extern "C" {
        pub fn flock(fd: i32, operation: i32) -> i32;
    }
    pub const LOCK_EX: i32 = 2;
    pub const LOCK_UN: i32 = 8;
}

#[cfg(unix)]
struct NonceFlockGuard {
    fd: i32,
}

#[cfg(unix)]
impl NonceFlockGuard {
    fn lock_ex(fd: i32) -> Result<Self, CowrieError> {
        if unsafe { nonce_sys::flock(fd, nonce_sys::LOCK_EX) } != 0 {
            return Err(CowrieError::IoError);
        }
        Ok(Self { fd })
    }
}

#[cfg(unix)]
impl Drop for NonceFlockGuard {
    fn drop(&mut self) {
        unsafe {
            let _ = nonce_sys::flock(self.fd, nonce_sys::LOCK_UN);
        }
    }
}

#[cfg(unix)]
fn nonce_fsync_parent(path: &std::path::Path) {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    if let Ok(df) = std::fs::File::open(parent) {
        let _ = df.sync_all();
    }
}

#[cfg(unix)]
fn open_and_lock_nonce_file(
    path: &std::path::Path,
) -> Result<(std::fs::File, NonceFlockGuard, u64, u64), CowrieError> {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    use std::os::unix::io::AsRawFd;

    let o_nofollow = nonce_o_nofollow();
    for _ in 0..16 {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .mode(0o600)
            .custom_flags(o_nofollow)
            .open(path)
            .map_err(|_| CowrieError::IoError)?;
        let meta = file.metadata().map_err(|_| CowrieError::IoError)?;
        if !meta.file_type().is_file() || (meta.mode() & 0o077) != 0 {
            return Err(CowrieError::InvalidContract);
        }
        let guard = NonceFlockGuard::lock_ex(file.as_raw_fd())?;
        match std::fs::symlink_metadata(path) {
            Ok(pmeta) if pmeta.dev() == meta.dev() && pmeta.ino() == meta.ino() => {
                return Ok((file, guard, meta.dev(), meta.ino()));
            }
            _ => {
                drop(guard);
                drop(file);
            }
        }
    }
    Err(CowrieError::IoError)
}

#[cfg(unix)]
fn parse_nonce_records_into(
    body: &[u8],
    now_unix_secs: u64,
    seen: &mut std::collections::HashMap<[u8; 16], u64>,
) -> Result<(usize, usize), CowrieError> {
    if body.len() % NONCE_RECORD_BYTES != 0 {
        return Err(CowrieError::Truncated);
    }
    let mut records = 0usize;
    let mut pruned = 0usize;
    for chunk in body.chunks_exact(NONCE_RECORD_BYTES) {
        records += 1;
        let mut nonce = [0u8; 16];
        nonce.copy_from_slice(&chunk[..16]);
        let expiry = u64::from_le_bytes(chunk[16..24].try_into().unwrap());
        if now_unix_secs > 0 && expiry.saturating_add(MAX_CLOCK_SKEW_SECS) < now_unix_secs {
            pruned += 1;
            continue;
        }
        seen.entry(nonce)
            .and_modify(|e| {
                if expiry > *e {
                    *e = expiry;
                }
            })
            .or_insert(expiry);
    }
    Ok((records, pruned))
}

/// Single-use nonce ledger preventing V2 capability replay within a session and (when disk-backed)
/// across OS process restarts via an `O_NOFOLLOW`, `0600`, `fsync`'d `CWNL0002` journal with
/// per-operation `flock(LOCK_EX)` synchronization, skew-guarded expiry pruning
/// (`expiry + MAX_CLOCK_SKEW_SECS < now`), and crash-safe atomic compaction.
pub struct NonceLedger {
    seen: std::collections::HashMap<[u8; 16], u64>,
    consume_ops: u64,
    #[cfg(unix)]
    path: Option<std::path::PathBuf>,
    #[cfg(unix)]
    file: Option<std::fs::File>,
    #[cfg(unix)]
    file_dev: u64,
    #[cfg(unix)]
    file_ino: u64,
    #[cfg(unix)]
    file_pos: u64,
    #[cfg(unix)]
    disk_records: usize,
}

#[cfg(unix)]
const NONCE_LEDGER_MAGIC: &[u8; 8] = b"CWNL0002";
#[cfg(unix)]
const NONCE_RECORD_BYTES: usize = 24; // nonce(16) || expiry_u64_le(8)
const NONCE_PRUNE_INTERVAL: u64 = 256;
#[cfg(unix)]
const NONCE_COMPACT_MIN_DEAD: usize = 256;

#[cfg(unix)]
static NONCE_COMPACT_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn current_unix_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(unix)]
fn nonce_o_nofollow() -> i32 {
    #[cfg(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "arm")))]
    {
        0o100000
    }
    #[cfg(all(target_os = "linux", not(any(target_arch = "aarch64", target_arch = "arm"))))]
    {
        0o400000
    }
    #[cfg(target_os = "macos")]
    {
        0x0100
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        0
    }
}

impl NonceLedger {
    pub fn new_in_memory() -> Self {
        Self {
            seen: std::collections::HashMap::new(),
            consume_ops: 0,
            #[cfg(unix)]
            path: None,
            #[cfg(unix)]
            file: None,
            #[cfg(unix)]
            file_dev: 0,
            #[cfg(unix)]
            file_ino: 0,
            #[cfg(unix)]
            file_pos: 0,
            #[cfg(unix)]
            disk_records: 0,
        }
    }

    #[cfg(unix)]
    pub fn open_durable(path: &std::path::Path) -> Result<Self, CowrieError> {
        Self::open_durable_at(path, current_unix_secs())
    }

    #[cfg(unix)]
    pub fn open_durable_at(path: &std::path::Path, now_unix_secs: u64) -> Result<Self, CowrieError> {
        use std::io::{Read, Seek, SeekFrom, Write};

        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|_| CowrieError::IoError)?;
            }
        }
        let (mut file, guard, file_dev, file_ino) = open_and_lock_nonce_file(path)?;

        let mut seen = std::collections::HashMap::new();
        let mut raw = Vec::new();
        let mut disk_records = 0usize;
        let mut pruned_on_load = 0usize;
        file.read_to_end(&mut raw).map_err(|_| CowrieError::IoError)?;
        let file_pos: u64;
        if raw.is_empty() {
            file.write_all(NONCE_LEDGER_MAGIC)
                .map_err(|_| CowrieError::IoError)?;
            file.sync_all().map_err(|_| CowrieError::IoError)?;
            nonce_fsync_parent(path);
            file_pos = NONCE_LEDGER_MAGIC.len() as u64;
        } else {
            if raw.len() < NONCE_LEDGER_MAGIC.len() || &raw[..8] != NONCE_LEDGER_MAGIC {
                return Err(CowrieError::BadMagic);
            }
            let (recs, pruned) = parse_nonce_records_into(&raw[8..], now_unix_secs, &mut seen)?;
            disk_records = recs;
            pruned_on_load = pruned;
            file.seek(SeekFrom::End(0))
                .map_err(|_| CowrieError::IoError)?;
            file_pos = raw.len() as u64;
        }
        let mut ledger = Self {
            seen,
            consume_ops: 0,
            path: Some(path.to_path_buf()),
            file: Some(file),
            file_dev,
            file_ino,
            file_pos,
            disk_records,
        };
        let _active_guard = if pruned_on_load > 0 {
            match ledger.rewrite_durable_atomic_locked(guard) {
                Ok(g2) => g2,
                Err((_, g_orig)) => g_orig,
            }
        } else {
            guard
        };
        Ok(ledger)
    }

    #[cfg(unix)]
    fn lock_existing_or_reopen(&mut self) -> Result<NonceFlockGuard, CowrieError> {
        use std::io::{Read, Seek, SeekFrom};
        use std::os::unix::fs::MetadataExt;
        use std::os::unix::io::AsRawFd;

        let target_path = self.path.clone().ok_or(CowrieError::InvalidContract)?;
        if let Some(ref mut f) = self.file {
            let guard = NonceFlockGuard::lock_ex(f.as_raw_fd())?;
            let same_inode = match std::fs::symlink_metadata(&target_path) {
                Ok(pmeta) => {
                    pmeta.file_type().is_file()
                        && (pmeta.mode() & 0o077) == 0
                        && pmeta.dev() == self.file_dev
                        && pmeta.ino() == self.file_ino
                }
                Err(_) => false,
            };
            if same_inode {
                let cur_len = f.metadata().map_err(|_| CowrieError::IoError)?.len();
                if cur_len < NONCE_LEDGER_MAGIC.len() as u64 {
                    return Err(CowrieError::Truncated);
                }
                if cur_len > self.file_pos {
                    if (cur_len - NONCE_LEDGER_MAGIC.len() as u64) % (NONCE_RECORD_BYTES as u64) != 0 {
                        return Err(CowrieError::Truncated);
                    }
                    f.seek(SeekFrom::Start(self.file_pos))
                        .map_err(|_| CowrieError::IoError)?;
                    let mut tail = Vec::with_capacity((cur_len - self.file_pos) as usize);
                    f.read_to_end(&mut tail).map_err(|_| CowrieError::IoError)?;
                    let (added, _) = parse_nonce_records_into(&tail, 0, &mut self.seen)?;
                    self.disk_records = self.disk_records.saturating_add(added);
                    self.file_pos = cur_len;
                } else if cur_len < self.file_pos {
                    // External truncation on same inode: reload full file cleanly.
                    f.seek(SeekFrom::Start(0)).map_err(|_| CowrieError::IoError)?;
                    let mut raw = Vec::new();
                    f.read_to_end(&mut raw).map_err(|_| CowrieError::IoError)?;
                    if raw.len() < NONCE_LEDGER_MAGIC.len() || &raw[..8] != NONCE_LEDGER_MAGIC {
                        return Err(CowrieError::BadMagic);
                    }
                    let mut reloaded = std::collections::HashMap::new();
                    let (recs, _) = parse_nonce_records_into(&raw[8..], 0, &mut reloaded)?;
                    self.seen = reloaded;
                    self.disk_records = recs;
                    self.file_pos = raw.len() as u64;
                }
                f.seek(SeekFrom::End(0)).map_err(|_| CowrieError::IoError)?;
                return Ok(guard);
            }
            // Inode was replaced by sibling compaction rename(); drop lock & old fd before reopening.
            drop(guard);
            self.file = None;
        }

        let (mut f, guard, dev, ino) = open_and_lock_nonce_file(&target_path)?;
        let mut raw = Vec::new();
        f.read_to_end(&mut raw).map_err(|_| CowrieError::IoError)?;
        if raw.len() < NONCE_LEDGER_MAGIC.len() || &raw[..8] != NONCE_LEDGER_MAGIC {
            return Err(CowrieError::BadMagic);
        }
        let mut reloaded = std::collections::HashMap::new();
        let (recs, _) = parse_nonce_records_into(&raw[8..], 0, &mut reloaded)?;
        f.seek(SeekFrom::End(0)).map_err(|_| CowrieError::IoError)?;
        self.seen = reloaded;
        self.disk_records = recs;
        self.file_dev = dev;
        self.file_ino = ino;
        self.file_pos = raw.len() as u64;
        self.file = Some(f);
        Ok(guard)
    }

    #[cfg(unix)]
    fn rewrite_durable_atomic_locked(
        &mut self,
        old_guard: NonceFlockGuard,
    ) -> Result<NonceFlockGuard, (CowrieError, NonceFlockGuard)> {
        use std::io::{Seek, SeekFrom, Write};
        use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
        use std::os::unix::io::AsRawFd;

        let Some(ref target_path) = self.path else {
            return Ok(old_guard);
        };
        let parent = target_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| std::path::Path::new("."));
        let fname = target_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("nonces.cwnl");

        let mut created: Option<(std::path::PathBuf, std::fs::File)> = None;
        for _ in 0..64 {
            let seq = NONCE_COMPACT_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let ts = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.subsec_nanos())
                .unwrap_or(0);
            let cand = parent.join(format!(".{}.{}.{}.{:08x}.tmp", fname, std::process::id(), seq, ts));
            match std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&cand)
            {
                Ok(f) => {
                    created = Some((cand, f));
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(_) => return Err((CowrieError::IoError, old_guard)),
            }
        }
        let Some((tmp_path, mut tf)) = created else {
            return Err((CowrieError::IoError, old_guard));
        };

        let write_res = (|| -> Result<(), CowrieError> {
            tf.write_all(NONCE_LEDGER_MAGIC)
                .map_err(|_| CowrieError::IoError)?;
            for (nonce, expiry) in &self.seen {
                let mut rec = [0u8; NONCE_RECORD_BYTES];
                rec[..16].copy_from_slice(nonce);
                rec[16..24].copy_from_slice(&expiry.to_le_bytes());
                tf.write_all(&rec).map_err(|_| CowrieError::IoError)?;
            }
            tf.sync_all().map_err(|_| CowrieError::IoError)?;
            Ok(())
        })();

        if let Err(e) = write_res {
            drop(tf);
            let _ = std::fs::remove_file(&tmp_path);
            return Err((e, old_guard));
        }
        // Acquire exclusive flock on the replacement inode BEFORE atomic rename() so any peer
        // opening the new path immediately serializes cleanly behind this compaction.
        let new_guard = match NonceFlockGuard::lock_ex(tf.as_raw_fd()) {
            Ok(g) => g,
            Err(e) => {
                drop(tf);
                let _ = std::fs::remove_file(&tmp_path);
                return Err((e, old_guard));
            }
        };
        if std::fs::rename(&tmp_path, target_path).is_err() {
            drop(new_guard);
            drop(tf);
            let _ = std::fs::remove_file(&tmp_path);
            return Err((CowrieError::IoError, old_guard));
        }
        nonce_fsync_parent(target_path);
        let Ok(tmeta) = tf.metadata() else {
            drop(old_guard);
            self.file = Some(tf);
            return Err((CowrieError::IoError, new_guard));
        };
        let _ = tf.seek(SeekFrom::End(0));
        // Unlock old inode strictly BEFORE replacing self.file (keeps old fd open during LOCK_UN).
        drop(old_guard);
        self.file = Some(tf);
        self.file_dev = tmeta.dev();
        self.file_ino = tmeta.ino();
        self.file_pos = (NONCE_LEDGER_MAGIC.len() + self.seen.len() * NONCE_RECORD_BYTES) as u64;
        self.disk_records = self.seen.len();
        Ok(new_guard)
    }

    #[cfg(unix)]
    fn prune_expired_locked(
        &mut self,
        now_unix_secs: u64,
        guard: NonceFlockGuard,
    ) -> (usize, NonceFlockGuard) {
        if now_unix_secs == 0 {
            return (0, guard);
        }
        let before = self.seen.len();
        self.seen
            .retain(|_, expiry| expiry.saturating_add(MAX_CLOCK_SKEW_SECS) >= now_unix_secs);
        let removed = before.saturating_sub(self.seen.len());
        let dead = self.disk_records.saturating_sub(self.seen.len());
        if dead >= NONCE_COMPACT_MIN_DEAD && dead.saturating_mul(2) >= self.disk_records {
            match self.rewrite_durable_atomic_locked(guard) {
                Ok(g2) => return (removed, g2),
                Err((_, g_orig)) => return (removed, g_orig),
            }
        }
        (removed, guard)
    }

    /// Prune all in-memory nonces whose `expiry + MAX_CLOCK_SKEW_SECS < now_unix_secs`.
    /// When disk-backed and dead records accumulate past compaction threshold, atomically compacts disk.
    pub fn prune_expired(&mut self, now_unix_secs: u64) -> usize {
        if now_unix_secs == 0 {
            return 0;
        }
        #[cfg(unix)]
        if self.path.is_some() {
            if let Ok(guard) = self.lock_existing_or_reopen() {
                let (removed, _g) = self.prune_expired_locked(now_unix_secs, guard);
                return removed;
            }
        }
        let before = self.seen.len();
        self.seen
            .retain(|_, expiry| expiry.saturating_add(MAX_CLOCK_SKEW_SECS) >= now_unix_secs);
        before.saturating_sub(self.seen.len())
    }

    /// Prune expired nonces and force crash-safe atomic compaction of the on-disk `CWNL0002` file.
    #[cfg(unix)]
    pub fn compact_durable(&mut self, now_unix_secs: u64) -> Result<usize, CowrieError> {
        if self.path.is_none() {
            return Ok(self.prune_expired(now_unix_secs));
        }
        let guard = self.lock_existing_or_reopen()?;
        let before = self.seen.len();
        if now_unix_secs > 0 {
            self.seen
                .retain(|_, expiry| expiry.saturating_add(MAX_CLOCK_SKEW_SECS) >= now_unix_secs);
        }
        let removed = before.saturating_sub(self.seen.len());
        if self.disk_records != self.seen.len() {
            let _g2 = self
                .rewrite_durable_atomic_locked(guard)
                .map_err(|(e, _)| e)?;
        }
        Ok(removed)
    }

    pub fn contains(&self, nonce: &[u8; 16]) -> bool {
        self.seen.contains_key(nonce)
    }

    pub fn len(&self) -> usize {
        self.seen.len()
    }

    pub fn is_empty(&self) -> bool {
        self.seen.is_empty()
    }

    /// Atomically reject reuse and durably persist the consumed nonce before returning `Ok(())`.
    /// Periodically prunes expired wall-clock entries (`expiry + MAX_CLOCK_SKEW_SECS < now`).
    pub fn consume(&mut self, nonce: [u8; 16], expiry_unix_secs: u64) -> Result<(), CowrieError> {
        self.consume_at(nonce, expiry_unix_secs, current_unix_secs())
    }

    /// Atomically reject reuse and durably persist the consumed nonce using caller-supplied
    /// `now_unix_secs` for periodic expiry pruning (prevents wall-clock skew premature pruning).
    pub fn consume_at(
        &mut self,
        nonce: [u8; 16],
        expiry_unix_secs: u64,
        now_unix_secs: u64,
    ) -> Result<(), CowrieError> {
        if is_all_zero_16(&nonce) {
            return Err(CowrieError::AuthMacMismatch);
        }
        #[cfg(unix)]
        if self.path.is_some() {
            use std::io::{Seek, SeekFrom, Write};
            let mut guard = self.lock_existing_or_reopen()?;
            if self.seen.contains_key(&nonce) {
                return Err(CowrieError::AuthMacMismatch);
            }
            self.consume_ops = self.consume_ops.wrapping_add(1);
            if self.consume_ops % NONCE_PRUNE_INTERVAL == 0
                && now_unix_secs > 0
                && expiry_unix_secs.saturating_add(DEFAULT_MAX_CAP_TTL_SECS) >= now_unix_secs
            {
                let (_, g2) = self.prune_expired_locked(now_unix_secs, guard);
                guard = g2;
            }
            let f = self.file.as_mut().ok_or(CowrieError::IoError)?;
            let mut rec = [0u8; NONCE_RECORD_BYTES];
            rec[..16].copy_from_slice(&nonce);
            rec[16..24].copy_from_slice(&expiry_unix_secs.to_le_bytes());
            let pre_offset = f.stream_position().map_err(|_| CowrieError::IoError)?;
            if f.write_all(&rec).is_err() || f.sync_data().is_err() {
                let _ = f.set_len(pre_offset);
                let _ = f.seek(SeekFrom::Start(pre_offset));
                return Err(CowrieError::IoError);
            }
            self.file_pos = pre_offset.saturating_add(NONCE_RECORD_BYTES as u64);
            self.disk_records = self.disk_records.saturating_add(1);
            self.seen.insert(nonce, expiry_unix_secs);
            drop(guard);
            return Ok(());
        }

        if self.seen.contains_key(&nonce) {
            return Err(CowrieError::AuthMacMismatch);
        }
        self.consume_ops = self.consume_ops.wrapping_add(1);
        if self.consume_ops % NONCE_PRUNE_INTERVAL == 0
            && now_unix_secs > 0
            && expiry_unix_secs.saturating_add(DEFAULT_MAX_CAP_TTL_SECS) >= now_unix_secs
        {
            let _ = self.prune_expired(now_unix_secs);
        }
        self.seen.insert(nonce, expiry_unix_secs);
        Ok(())
    }
}
