// FFI bindings for libhailort (Hailo-8) + libjpeg + libpng.
// Hand-rolled; only the symbols this service uses. Struct sizes verified
// against /usr/include/hailo/hailort.h with a C probe (configure_params=84488,
// vstream_info=436, vdevice_params=40).
#![allow(non_camel_case_types, non_upper_case_globals)]

use std::os::raw::{c_char, c_int, c_void};

pub const HAILO_MAX_NAME_SIZE: usize = 128;
pub const HAILO_MAX_DEVICE_ID_LENGTH: usize = 32;

pub type hailo_status = c_int;
pub const HAILO_SUCCESS: hailo_status = 0;
pub const HAILO_STREAM_INTERFACE_PCIE: c_int = 0;

// Host NMS output format order (per-class layout).
pub const HAILO_FORMAT_ORDER_HAILO_NMS_BY_CLASS: c_int = 22;
pub const HAILO_FORMAT_TYPE_UINT8: c_int = 1;
pub const HAILO_FORMAT_TYPE_FLOAT32: c_int = 3;
pub const HAILO_FORMAT_ORDER_NHWC: c_int = 1;
pub const HAILO_FORMAT_ORDER_NHCW: c_int = 2;

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct hailo_version_t {
    pub major: u32,
    pub minor: u32,
    pub revision: u32,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct hailo_device_id_t {
    pub id: [c_char; HAILO_MAX_DEVICE_ID_LENGTH],
}

// Opaque handles.
pub enum hailo_vdevice {}
pub enum hailo_hef {}
pub enum hailo_configured_network_group {}
pub enum hailo_activated_network_group {}
pub enum hailo_input_vstream {}
pub enum hailo_output_vstream {}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct hailo_format_t {
    pub type_: c_int,
    pub order: c_int,
    pub flags: c_int,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct hailo_vstream_params_t {
    pub user_buffer_format: hailo_format_t,
    pub timeout_ms: u32,
    pub queue_size: u32,
    pub vstream_stats_flags: c_int,
    pub pipeline_elements_stats_flags: c_int,
}

#[repr(C)]
pub struct hailo_input_vstream_params_by_name_t {
    pub name: [c_char; HAILO_MAX_NAME_SIZE],
    pub params: hailo_vstream_params_t,
}

impl Default for hailo_input_vstream_params_by_name_t {
    fn default() -> Self {
        Self { name: [0; HAILO_MAX_NAME_SIZE], params: hailo_vstream_params_t::default() }
    }
}

#[repr(C)]
pub struct hailo_output_vstream_params_by_name_t {
    pub name: [c_char; HAILO_MAX_NAME_SIZE],
    pub params: hailo_vstream_params_t,
}

impl Default for hailo_output_vstream_params_by_name_t {
    fn default() -> Self {
        Self { name: [0; HAILO_MAX_NAME_SIZE], params: hailo_vstream_params_t::default() }
    }
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct hailo_3d_image_shape_t {
    pub height: u32,
    pub width: u32,
    pub features: u32,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct hailo_nms_shape_t {
    pub number_of_classes: u32,
    pub max_bboxes_per_class: u32,
    pub max_bboxes_total: u32,
    pub max_accumulated_mask_size: u32,
}

// One NMS box (host side, NMS_BY_CLASS format). 5 floats, no class_id —
// the class index comes from the per-class array position. Field order
// matches the Python (y1,x1,y2,x2,sc) unpack.
#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct hailo_bbox_float32_t {
    pub y_min: f32,
    pub x_min: f32,
    pub y_max: f32,
    pub x_max: f32,
    pub score: f32,
}

// Verified size via C probe.
pub const HAILO_CONFIGURE_PARAMS_SIZE: usize = 84488;
#[repr(C, packed)]
pub struct hailo_configure_params_t {
    pub _opaque: [u8; HAILO_CONFIGURE_PARAMS_SIZE],
}

#[repr(C)]
pub struct hailo_vdevice_params_t {
    pub device_count: u32,
    pub device_ids: *mut hailo_device_id_t,
    pub scheduling_algorithm: c_int,
    pub group_id: *const c_char,
    pub multi_process_service: bool,
}

impl Default for hailo_vdevice_params_t {
    fn default() -> Self {
        Self {
            device_count: 0,
            device_ids: std::ptr::null_mut(),
            scheduling_algorithm: 0, // HAILO_SCHEDULING_ALGORITHM_NONE
            group_id: std::ptr::null(),
            multi_process_service: false,
        }
    }
}

#[repr(C)]
pub struct hailo_vstream_info_t {
    pub name: [c_char; HAILO_MAX_NAME_SIZE],
    pub network_name: [c_char; 2 * HAILO_MAX_NAME_SIZE + 1],
    pub direction: c_int,
    pub format: hailo_format_t,
    pub shape: hailo_3d_image_shape_t,
    pub nms_shape: hailo_nms_shape_t,
    pub quant_info: [u8; 128],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct hailo_output_vstream_name_by_group_t {
    pub name: [c_char; HAILO_MAX_NAME_SIZE],
}

impl Default for hailo_output_vstream_name_by_group_t {
    fn default() -> Self {
        Self { name: [0; HAILO_MAX_NAME_SIZE] }
    }
}

extern "C" {
    pub fn hailo_get_library_version(version: *mut hailo_version_t) -> hailo_status;
    pub fn hailo_get_status_message(status: hailo_status) -> *const c_char;
    pub fn hailo_get_output_vstream_groups(
        network_group: *mut hailo_configured_network_group,
        output_name_by_group: *mut hailo_output_vstream_name_by_group_t,
        output_name_by_group_count: *mut usize,
    ) -> hailo_status;
    pub fn hailo_network_group_get_input_stream_infos(
        network_group: *mut hailo_configured_network_group,
        stream_infos: *mut u8,  // hailo_stream_info_t* — 340 bytes each, name at offset 189
        stream_infos_length: usize,
        number_of_streams: *mut usize,
    ) -> hailo_status;
    pub fn hailo_init_vdevice_params(params: *mut hailo_vdevice_params_t) -> hailo_status;
    pub fn hailo_create_vdevice(params: *mut hailo_vdevice_params_t, vdevice: *mut *mut hailo_vdevice) -> hailo_status;
    pub fn hailo_release_vdevice(vdevice: *mut hailo_vdevice) -> hailo_status;
    pub fn hailo_create_hef_file(hef: *mut *mut hailo_hef, file_name: *const c_char) -> hailo_status;
    pub fn hailo_release_hef(hef: *mut hailo_hef) -> hailo_status;
    pub fn hailo_init_configure_params(
        hef: *mut hailo_hef,
        stream_interface: c_int,
        params: *mut hailo_configure_params_t,
    ) -> hailo_status;
    pub fn hailo_configure_vdevice(
        vdevice: *mut hailo_vdevice,
        hef: *mut hailo_hef,
        params: *mut hailo_configure_params_t,
        network_groups: *mut *mut hailo_configured_network_group,
        number_of_network_groups: *mut usize,
    ) -> hailo_status;
    pub fn hailo_create_input_vstreams(
        ng: *mut hailo_configured_network_group,
        inputs_params: *const hailo_input_vstream_params_by_name_t,
        inputs_count: usize,
        input_vstreams: *mut *mut hailo_input_vstream,
    ) -> hailo_status;
    pub fn hailo_create_output_vstreams(
        ng: *mut hailo_configured_network_group,
        outputs_params: *const hailo_output_vstream_params_by_name_t,
        outputs_count: usize,
        output_vstreams: *mut *mut hailo_output_vstream,
    ) -> hailo_status;
    pub fn hailo_get_input_vstream_frame_size(vstream: *mut hailo_input_vstream, frame_size: *mut usize) -> hailo_status;
    pub fn hailo_get_output_vstream_frame_size(vstream: *mut hailo_output_vstream, frame_size: *mut usize) -> hailo_status;
    pub fn hailo_get_output_vstream_info(vstream: *mut hailo_output_vstream, info: *mut u8) -> hailo_status;
    pub fn hailo_activate_network_group(
        ng: *mut hailo_configured_network_group,
        activation_params: *mut c_void,
        activated: *mut *mut hailo_activated_network_group,
    ) -> hailo_status;
    pub fn hailo_deactivate_network_group(activated: *mut hailo_activated_network_group) -> hailo_status;
    pub fn hailo_vstream_write_raw_buffer(vstream: *mut hailo_input_vstream, buffer: *const c_void, buffer_size: usize) -> hailo_status;
    pub fn hailo_vstream_read_raw_buffer(vstream: *mut hailo_output_vstream, buffer: *mut c_void, buffer_size: usize) -> hailo_status;
    pub fn hailo_release_input_vstreams(vstreams: *const *mut hailo_input_vstream, count: usize) -> hailo_status;
    pub fn hailo_release_output_vstreams(vstreams: *const *mut hailo_output_vstream, count: usize) -> hailo_status;
}

// Image decode (JPEG/PNG -> RGB24) lives in shim.c, compiled by build.rs.