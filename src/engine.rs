// Hailo-8 inference engine: configure once, infer per request.
// Isolated behind this struct so it can later be swapped for an iceoryx2 IPC
// worker (ponytail: single-process for now; the Engine boundary is the seam).

use crate::hailort_ffi::*;
use crate::letterbox::{self, Letterbox};

pub const N_CLASSES: usize = 80;

pub const COCO: [&str; N_CLASSES] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
];

#[derive(Debug, Clone)]
pub struct Detection {
    pub label: String,
    pub conf: f32,
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

fn status_msg(s: hailo_status) -> String {
    unsafe {
        let p = hailo_get_status_message(s);
        if p.is_null() {
            format!("status {}", s)
        } else {
            std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

fn check(s: hailo_status, what: &str) -> Result<(), String> {
    if s != HAILO_SUCCESS {
        return Err(format!("{}: {}", what, status_msg(s)));
    }
    Ok(())
}

pub struct Engine {
    vdevice: *mut hailo_vdevice,
    hef: *mut hailo_hef,
    ng: *mut hailo_configured_network_group,
    input_vstream: *mut hailo_input_vstream,
    output_vstream: *mut hailo_output_vstream,
    input_frame_size: usize,
    output_frame_size: usize,
    n_classes: usize,
    pub hef_path: String,
}

// Engine is not Send; the HTTP server runs inference on the accepting thread.
impl Engine {
    pub fn new(hef_path: &str) -> Result<Self, String> {
        let path_c = std::ffi::CString::new(hef_path).map_err(|e| e.to_string())?;

        let mut vdevice: *mut hailo_vdevice = std::ptr::null_mut();
        let mut vp = hailo_vdevice_params_t::default();
        check(unsafe { hailo_init_vdevice_params(&mut vp) }, "init_vdevice_params")?;
        vp.scheduling_algorithm = 0; // HAILO_SCHEDULING_ALGORITHM_NONE
        check(unsafe { hailo_create_vdevice(&mut vp, &mut vdevice) }, "create_vdevice")?;

        let mut hef: *mut hailo_hef = std::ptr::null_mut();
        if let Err(e) = check(unsafe { hailo_create_hef_file(&mut hef, path_c.as_ptr()) }, "create_hef_file") {
            unsafe { hailo_release_vdevice(vdevice) };
            return Err(e);
        }

        let mut cfg = hailo_configure_params_t { _opaque: [0u8; HAILO_CONFIGURE_PARAMS_SIZE] };
        check(unsafe { hailo_init_configure_params(hef, HAILO_STREAM_INTERFACE_PCIE, &mut cfg) }, "init_configure_params")?;

        let mut ng: *mut hailo_configured_network_group = std::ptr::null_mut();
        let mut ng_count: usize = 1;
        if let Err(e) = check(unsafe { hailo_configure_vdevice(vdevice, hef, &mut cfg, &mut ng, &mut ng_count) }, "configure_vdevice") {
            unsafe { hailo_release_hef(hef); hailo_release_vdevice(vdevice) };
            return Err(e);
        }
        if ng_count < 1 {
            return Err("no network groups in HEF".into());
        }

        // Input vstream: get the actual input stream name from the network group.
        // hailo_stream_info_t is 340 bytes, name is at offset 189 (verified via C offsetof).
        const STREAM_INFO_SIZE: usize = 340;
        const NAME_OFFSET: usize = 189;
        const NAME_SIZE: usize = 128;
        let mut info_buf = [0u8; STREAM_INFO_SIZE];
        let mut input_count: usize = 1;
        check(unsafe { hailo_network_group_get_input_stream_infos(ng, info_buf.as_mut_ptr(), 1, &mut input_count) },
              "get_input_stream_infos")?;
        if input_count == 0 {
            return Err("No input streams found in HEF".to_string());
        }
        let name_bytes = &info_buf[NAME_OFFSET..NAME_OFFSET + NAME_SIZE];
        let name_len = name_bytes.iter().position(|&b| b == 0).unwrap_or(NAME_SIZE);
        let input_name = String::from_utf8_lossy(&name_bytes[..name_len]).to_string();

        let mut in_params: hailo_input_vstream_params_by_name_t = Default::default();
        let in_name_bytes = input_name.as_bytes();
        let in_copy_len = std::cmp::min(in_name_bytes.len(), in_params.name.len() - 1);
        unsafe {
            std::ptr::copy_nonoverlapping(in_name_bytes.as_ptr(), in_params.name.as_mut_ptr() as *mut u8, in_copy_len);
        }
        in_params.params.user_buffer_format = hailo_format_t {
            type_: HAILO_FORMAT_TYPE_UINT8,
            order: HAILO_FORMAT_ORDER_NHCW,
            flags: 0,
        };
        in_params.params.timeout_ms = 5000;
        in_params.params.queue_size = 4;
        let mut input_vstream: *mut hailo_input_vstream = std::ptr::null_mut();
        if let Err(e) = check(unsafe { hailo_create_input_vstreams(ng, &in_params, 1, &mut input_vstream) }, "create_input_vstreams") {
            return Err(e);
        }

        // Get the fused NMS output vstream name (not the raw stream name)
        let mut vstream_names = [hailo_output_vstream_name_by_group_t::default(); 16];
        let mut vstream_name_count: usize = 16;
        let st = unsafe { hailo_get_output_vstream_groups(ng, vstream_names.as_mut_ptr(), &mut vstream_name_count) };
        check(st, "hailo_get_output_vstream_groups")?;
        if vstream_name_count == 0 {
            return Err("No output vstream groups found (HEF has no NMS?)".to_string());
        }
        let fused_name = unsafe {
            std::ffi::CStr::from_ptr(vstream_names[0].name.as_ptr())
                .to_string_lossy().to_string()
        };

        // Output vstream: FLOAT32 so HailoRT dequantizes the NMS result.
        let mut out_params: hailo_output_vstream_params_by_name_t = Default::default();
        let name_bytes = fused_name.as_bytes();
        let copy_len = std::cmp::min(name_bytes.len(), out_params.name.len() - 1);
        unsafe {
            std::ptr::copy_nonoverlapping(name_bytes.as_ptr(), out_params.name.as_mut_ptr() as *mut u8, copy_len);
        }
        out_params.params.user_buffer_format = hailo_format_t {
            type_: HAILO_FORMAT_TYPE_FLOAT32,
            order: HAILO_FORMAT_ORDER_HAILO_NMS_BY_CLASS,
            flags: 0,
        };
        out_params.params.timeout_ms = 5000;
        out_params.params.queue_size = 4;
        let mut output_vstream: *mut hailo_output_vstream = std::ptr::null_mut();
        if let Err(e) = check(unsafe { hailo_create_output_vstreams(ng, &out_params, 1, &mut output_vstream) }, "create_output_vstreams") {
            unsafe { hailo_release_input_vstreams(&input_vstream, 1) };
            return Err(e);
        }

        let mut input_frame_size: usize = 0;
        check(unsafe { hailo_get_input_vstream_frame_size(input_vstream, &mut input_frame_size) }, "input frame size")?;
        let mut output_frame_size: usize = 0;
        check(unsafe { hailo_get_output_vstream_frame_size(output_vstream, &mut output_frame_size) }, "output frame size")?;

        // hailo_vstream_info_t is 436 bytes; nms_shape.number_of_classes is u32 at offset 404.
        const VSTREAM_INFO_SIZE: usize = 436;
        const NMS_CLASSES_OFFSET: usize = 404;
        let mut vstream_info_buf = [0u8; VSTREAM_INFO_SIZE];
        check(unsafe { hailo_get_output_vstream_info(output_vstream, vstream_info_buf.as_mut_ptr()) }, "output vstream info")?;
        let n_classes = u32::from_le_bytes(
            vstream_info_buf[NMS_CLASSES_OFFSET..NMS_CLASSES_OFFSET + 4].try_into().unwrap()
        ) as usize;
        if n_classes == 0 || n_classes > N_CLASSES {
            return Err(format!("unexpected nms class count {}", n_classes));
        }

        Ok(Engine {
            vdevice,
            hef,
            ng,
            input_vstream,
            output_vstream,
            input_frame_size,
            output_frame_size,
            n_classes,
            hef_path: hef_path.to_string(),
        })
    }

    pub fn model_name(&self) -> String {
        std::path::Path::new(&self.hef_path)
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| self.hef_path.clone())
    }

    /// Run inference on a letterboxed 640x640 NHWC uint8 buffer.
    /// Returns (detections sorted by conf desc, inference ms).
    pub fn infer(&mut self, tensor: &[u8], conf_threshold: f32) -> Result<(Vec<Detection>, f64), String> {
        if tensor.len() != self.input_frame_size {
            return Err(format!(
                "tensor size {} != expected {}",
                tensor.len(),
                self.input_frame_size
            ));
        }

        let t0 = std::time::Instant::now();
        let mut activated: *mut hailo_activated_network_group = std::ptr::null_mut();
        check(unsafe { hailo_activate_network_group(self.ng, std::ptr::null_mut(), &mut activated) }, "activate")?;

        let result = (|| -> Result<Vec<Detection>, String> {
            check(unsafe { hailo_vstream_write_raw_buffer(self.input_vstream, tensor.as_ptr() as *const _, tensor.len()) }, "write input")?;

            let mut buf = vec![0f32; self.output_frame_size / 4];
            check(unsafe { hailo_vstream_read_raw_buffer(self.output_vstream, buf.as_mut_ptr() as *mut _, self.output_frame_size) }, "read output")?;

            Ok(decode_nms(&buf, self.n_classes, conf_threshold))
        })();

        unsafe { hailo_deactivate_network_group(activated) };
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        result.map(|d| (d, ms))
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        unsafe {
            hailo_release_output_vstreams(&self.output_vstream, 1);
            hailo_release_input_vstreams(&self.input_vstream, 1);
            hailo_release_hef(self.hef);
            hailo_release_vdevice(self.vdevice);
        }
    }
}

/// Decode the host NMS buffer: per class, {f32 count; bbox_float32_t[count]}.
/// Each bbox is (y_min, x_min, y_max, x_max, score) normalized 0-1 in 640 space.
/// Matches hailo_osint_v2.py EngineNMS.decode exactly (x*640, y*640).
pub fn decode_nms(buf: &[f32], n_classes: usize, conf_threshold: f32) -> Vec<Detection> {
    let mut dets = Vec::new();
    let mut off = 0usize;
    for cls in 0..n_classes {
        if off + 1 > buf.len() {
            break;
        }
        let count = buf[off] as usize;
        off += 1;
        if off + count * 5 > buf.len() {
            break; // truncated/corrupt tail — stop, don't panic
        }
        for i in 0..count {
            let b = &buf[off + i * 5..off + i * 5 + 5];
            let score = b[4];
            if score <= 0.0 || score < conf_threshold {
                continue;
            }
            let label = if cls < COCO.len() { COCO[cls] } else { "object" }.to_string();
            dets.push(Detection {
                label,
                conf: score,
                x1: b[1] * 640.0,
                y1: b[0] * 640.0,
                x2: b[3] * 640.0,
                y2: b[2] * 640.0,
            });
        }
        off += count * 5;
    }
    dets.sort_by(|a, b| b.conf.partial_cmp(&a.conf).unwrap_or(std::cmp::Ordering::Equal));
    dets
}

/// Full pipeline: RGB image -> detections in original image coords.
pub fn detect(engine: &mut Engine, rgb: &[u8], w: usize, h: usize, conf: f32) -> Result<(Vec<Detection>, Letterbox, f64), String> {
    let (tensor, lb) = letterbox::letterbox(rgb, w, h);
    let (mut dets, ms) = engine.infer(&tensor, conf)?;
    for d in dets.iter_mut() {
        let (x1, y1, x2, y2) = letterbox::unletterbox(d.x1, d.y1, d.x2, d.y2, &lb);
        d.x1 = x1;
        d.y1 = y1;
        d.x2 = x2;
        d.y2 = y2;
    }
    Ok((dets, lb, ms))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nms_decode_matches_python_layout() {
        // Synthetic buffer: 2 classes. Class 0: 1 box, class 1: empty, class 2: 1 box.
        // Python row order: (y_min, x_min, y_max, x_max, score).
        let mut buf = Vec::new();
        buf.push(1.0f32); // class 0 count
        buf.extend_from_slice(&[0.1, 0.2, 0.3, 0.4, 0.9]); // y1,x1,y2,x2,score
        buf.push(0.0); // class 1 count
        buf.push(1.0); // class 2 count
        buf.extend_from_slice(&[0.5, 0.5, 0.6, 0.6, 0.8]);

        let dets = decode_nms(&buf, 3, 0.4);
        assert_eq!(dets.len(), 2);
        assert_eq!(dets[0].label, "person"); // cls 0, higher score first
        assert!((dets[0].conf - 0.9).abs() < 1e-6);
        assert!((dets[0].x1 - 0.2 * 640.0).abs() < 1e-3);
        assert!((dets[0].y1 - 0.1 * 640.0).abs() < 1e-3);
        assert!((dets[0].x2 - 0.4 * 640.0).abs() < 1e-3);
        assert!((dets[0].y2 - 0.3 * 640.0).abs() < 1e-3);
        assert_eq!(dets[1].label, "car"); // cls 2
        assert!((dets[1].conf - 0.8).abs() < 1e-6);
    }

    #[test]
    fn nms_decode_truncated_buffer_no_panic() {
        let buf = vec![1.0f32, 0.5, 0.5]; // claims 1 box but only 2 floats
        let dets = decode_nms(&buf, 1, 0.0);
        assert!(dets.is_empty());
    }
}