//! ms per stereo pair and per batch on a 6 × 5 m textured room, K1 lens.
use irys_sensor::*;

fn main() {
    let (x0, y0, x1, y1, h) = (-2.0f32, -2.5f32, 4.0f32, 2.5f32, 0.8f32);
    let (ex, ey, ez) = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
    let mut surfs = vec![];
    let mut tris = vec![];
    let mut add = |o: [f32; 3], a: [f32; 3], b: [f32; 3], la: f32, lb: f32, br: f32| {
        let s = surfs.len() as u32;
        surfs.push(Surface { o, a, b, bright: br, amp: 1.0, seed: s + 1 });
        tris.extend(quad(o, a, b, la, lb, s));
    };
    add([x0, y0, 0.0], ex, ey, x1 - x0, y1 - y0, 0.45);
    add([x0, y0, 0.0], ex, ez, x1 - x0, h, 0.6);
    add([x0, y1, 0.0], ex, ez, x1 - x0, h, 0.6);
    add([x0, y0, 0.0], ey, ez, y1 - y0, h, 0.6);
    add([x1, y0, 0.0], ey, ez, y1 - y0, h, 0.6);
    let lens = Lens { width: 544, height: 448, fx: 203.8, fy: 200.9, cx: 280.7, cy: 222.0, k1: 0.0125, k2: -0.0034 };
    let ss: u32 = std::env::args().nth(1).map_or(2, |s| s.parse().unwrap());
    let mut s = Sensor::new(&surfs, &tris, &[lens, lens], Exposure { ss, ..Default::default() }).unwrap();
    // a camera at 0.95 m pitched 0.45 down, looking +x, walking a circle
    let cam = |k: usize, lens: u32| {
        let a = k as f64 * 0.05;
        let (sy, cy) = a.sin_cos();
        let (sp, cp) = 0.45f64.sin_cos();
        let f = [cy * cp, sy * cp, -sp];
        let r_ = [sy, -cy, 0.0]; // right = f × up
        let d = [-(sp * cy), -(sp * sy), -cp]; // down = f × right
        let c = [1.0 + 0.5 * cy, 0.5 * sy, 0.95];
        let r = [r_[0], r_[1], r_[2], d[0], d[1], d[2], f[0], f[1], f[2]];
        let t = [-(r[0] * c[0] + r[1] * c[1] + r[2] * c[2]), -(r[3] * c[0] + r[4] * c[1] + r[5] * c[2]), -(r[6] * c[0] + r[7] * c[1] + r[8] * c[2])];
        Camera { r, t, lens, seed: k as u32 }
    };
    for n in [2usize, 16, 64, 256] {
        let cams: Vec<Camera> = (0..n).map(|k| cam(k, (k % 2) as u32)).collect();
        let _ = s.render(&cams).unwrap();
        let t = std::time::Instant::now();
        let reps = 20;
        let mut img = vec![];
        for _ in 0..reps {
            img = s.render(&cams).unwrap();
        }
        let ms = t.elapsed().as_secs_f64() * 1e3 / reps as f64;
        println!("ss {ss}: batch {n:4} cameras: {ms:8.2} ms/batch, {:.3} ms/pair", ms / (n as f64 / 2.0));
        if n == 2 {
            let mut pgm = b"P5\n544 448\n255\n".to_vec();
            pgm.extend_from_slice(&img[..544 * 448]);
            std::fs::write(std::env::temp_dir().join("irys_sensor_left.pgm"), pgm).unwrap();
        }
    }
}
