// Preprocessing: letterbox RGB -> 640x640 NHWC uint8, and unletterbox boxes.
// Mirrors hailo_osint_v2.py exactly (scale/pad math, clamp semantics).

pub const TARGET: usize = 640;
pub const PAD_COLOR: u8 = 114;

pub struct Letterbox {
    pub scale: f32,
    pub pad_w: usize,
    pub pad_h: usize,
    pub orig_w: usize,
    pub orig_h: usize,
}

/// Nearest-neighbor resize + pad into a 640x640 RGB buffer.
/// ponytail: nearest-neighbor instead of cv2's area-interpolation; boxes are
/// unaffected, detection conf may drift a hair. Swap for bilinear if it matters.
pub fn letterbox(rgb: &[u8], w: usize, h: usize) -> (Vec<u8>, Letterbox) {
    // match python: scale = min(target/h, target/w)
    let scale = (TARGET as f32 / h as f32).min(TARGET as f32 / w as f32);
    let new_w = (w as f32 * scale) as usize;
    let new_h = (h as f32 * scale) as usize;
    let pad_w = (TARGET - new_w) / 2;
    let pad_h = (TARGET - new_h) / 2;

    let mut out = vec![PAD_COLOR; TARGET * TARGET * 3];
    for y in 0..new_h {
        let sy = (y as f32 / scale) as usize;
        let sy = sy.min(h - 1);
        for x in 0..new_w {
            let sx = (x as f32 / scale) as usize;
            let sx = sx.min(w - 1);
            let src = (sy * w + sx) * 3;
            let dst = ((y + pad_h) * TARGET + (x + pad_w)) * 3;
            out[dst] = rgb[src];
            out[dst + 1] = rgb[src + 1];
            out[dst + 2] = rgb[src + 2];
        }
    }
    (out, Letterbox { scale, pad_w, pad_h, orig_w: w, orig_h: h })
}

/// Map a box from 640-space back to original image space, clamped like Python.
pub fn unletterbox(x1: f32, y1: f32, x2: f32, y2: f32, lb: &Letterbox) -> (f32, f32, f32, f32) {
    let clamp = |v: f32, lim: usize| -> f32 { v.max(0.0).min(lim as f32) };
    (
        clamp((x1 - lb.pad_w as f32) / lb.scale, lb.orig_w),
        clamp((y1 - lb.pad_h as f32) / lb.scale, lb.orig_h),
        clamp((x2 - lb.pad_w as f32) / lb.scale, lb.orig_w),
        clamp((y2 - lb.pad_h as f32) / lb.scale, lb.orig_h),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letterbox_roundtrip() {
        // 1280x720 -> scale = 640/1280 = 0.5, new 640x360, pad_h=(640-360)/2=140
        let rgb = vec![0u8; 1280 * 720 * 3];
        let (buf, lb) = letterbox(&rgb, 1280, 720);
        assert_eq!(buf.len(), 640 * 640 * 3);
        assert!((lb.scale - 0.5).abs() < 1e-6);
        assert_eq!(lb.pad_w, 0);
        assert_eq!(lb.pad_h, 140);
        // padding area untouched
        assert_eq!(buf[0], PAD_COLOR);
        // center of image region is from source (0)
        let (x1, y1, x2, y2) = unletterbox(0.0, 140.0, 640.0, 500.0, &lb);
        assert!((x1 - 0.0).abs() < 1e-3 && (y1 - 0.0).abs() < 1e-3);
        assert!((x2 - 1280.0).abs() < 1e-3 && (y2 - 720.0).abs() < 1e-3);
        // clamp beyond bounds
        let (a, b, c, d) = unletterbox(-10.0, -10.0, 9999.0, 9999.0, &lb);
        assert_eq!((a, b, c, d), (0.0, 0.0, 1280.0, 720.0));
    }
}