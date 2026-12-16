//! A camera 1 m above an untextured floor, looking level along +x: every
//! pixel below the horizon row is floor, every one above is background,
//! and the horizon sits at `cy` (no distortion, no noise, 1 ray per pixel).
use irys_sensor::*;

#[test]
fn level_camera_over_a_floor_splits_at_the_horizon() {
    let surf = Surface { o: [-50.0, -50.0, 0.0], a: [1.0, 0.0, 0.0], b: [0.0, 1.0, 0.0], bright: 0.8, amp: 0.0, seed: 1 };
    let tris = quad(surf.o, surf.a, surf.b, 100.0, 100.0, 0);
    let lens = Lens { width: 64, height: 48, fx: 40.0, fy: 40.0, cx: 32.0, cy: 24.0, k1: 0.0, k2: 0.0 };
    let Ok(mut s) = Sensor::new(&[surf], &tris, &[lens], Exposure { gain: 1.0, sigma: 0.0, ss: 1, background: 0.0 }) else {
        eprintln!("no GPU: skipped");
        return;
    };
    // optical x right = −y, y down = −z, z forward = +x; centre (0, 0, 1)
    let r = [0.0, -1.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0];
    let t = [0.0, 1.0, 0.0]; // −R c
    let img = s.render(&[Camera { r, t, lens: 0, seed: 0 }]).unwrap();
    // rows 24, 25 meet the floor past its 50 m edge (1 m / (1.5 / 40) = 27 m is row 26)
    for v in (0..48usize).filter(|v| !(24..26).contains(v)) {
        let row = &img[v * 64..(v + 1) * 64];
        let want = if v >= 26 { 204 } else { 0 };
        assert!(row.iter().all(|&p| p == want), "row {v}: {:?}", &row[..4]);
    }
}
