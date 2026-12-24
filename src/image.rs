// Image decode: JPEG/PNG bytes -> RGB24. Delegates to the C shim (shim.c).
extern "C" {
    fn osint_decode_jpeg(data: *const u8, len: usize, out: *mut *mut u8, w: *mut i32, h: *mut i32) -> i32;
    fn osint_decode_png(data: *const u8, len: usize, out: *mut *mut u8, w: *mut i32, h: *mut i32) -> i32;
}

pub struct Rgb {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>, // RGB24, w*h*3 bytes
}

pub fn decode_image(bytes: &[u8]) -> Option<Rgb> {
    let mut ptr: *mut u8 = std::ptr::null_mut();
    let (mut w, mut h): (i32, i32) = (0, 0);
    let rc = if bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
        unsafe { osint_decode_jpeg(bytes.as_ptr(), bytes.len(), &mut ptr, &mut w, &mut h) }
    } else {
        unsafe { osint_decode_png(bytes.as_ptr(), bytes.len(), &mut ptr, &mut w, &mut h) }
    };
    if rc != 0 || ptr.is_null() {
        return None;
    }
    let len = (w as usize) * (h as usize) * 3;
    let data = unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec();
    unsafe { libc_free(ptr) };
    Some(Rgb { w: w as usize, h: h as usize, data })
}

#[link(name = "c")]
extern "C" {
    fn free(p: *mut std::ffi::c_void);
}
unsafe fn libc_free(p: *mut u8) {
    unsafe { free(p as *mut std::ffi::c_void) }
}