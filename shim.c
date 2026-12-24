// C shim: decode JPEG/PNG from memory into packed RGB24.
// Compiled by build.rs with gcc against the system headers — no fragile
// struct-offset guessing in Rust.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <jpeglib.h>
#include <png.h>
#include <setjmp.h>

// Decode JPEG from `data` (len bytes) into a malloc'd RGB24 buffer.
// Returns 0 on success (*out/*w/*h filled), -1 on failure.
int osint_decode_jpeg(const unsigned char *data, size_t len,
                      unsigned char **out, int *w, int *h) {
    struct jpeg_decompress_struct cinfo;
    struct jpeg_error_mgr jerr;
    cinfo.err = jpeg_std_error(&jerr);
    jpeg_create_decompress(&cinfo);
    jpeg_mem_src(&cinfo, (unsigned char *)data, (unsigned long)len);
    if (jpeg_read_header(&cinfo, TRUE) != JPEG_HEADER_OK) { jpeg_destroy_decompress(&cinfo); return -1; }
    cinfo.out_color_space = JCS_RGB;   // always RGB, matches cv2 IMREAD_COLOR+RGB pipeline
    cinfo.do_fancy_upsampling = 0;     // fast path; letterbox resize dominates anyway
    jpeg_start_decompress(&cinfo);
    int width = cinfo.output_width, height = cinfo.output_height;
    unsigned char *buf = malloc((size_t)width * height * 3);
    if (!buf) { jpeg_destroy_decompress(&cinfo); return -1; }
    JSAMPROW row[1];
    while (cinfo.output_scanline < height) {
        row[0] = buf + (size_t)cinfo.output_scanline * width * 3;
        jpeg_read_scanlines(&cinfo, row, 1);
    }
    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);
    *out = buf; *w = width; *h = height;
    return 0;
}

// PNG memory-read callback state
typedef struct { const unsigned char *data; size_t pos, len; } png_mem;

static void png_read_cb(png_structp png, png_bytep out, png_size_t n) {
    png_mem *m = png_get_io_ptr(png);
    if (m->pos + n > m->len) { longjmp(png_jmpbuf(png), 1); }
    memcpy(out, m->data + m->pos, n);
    m->pos += n;
}

// Decode PNG from memory into malloc'd RGB24. Returns 0 on success.
int osint_decode_png(const unsigned char *data, size_t len,
                     unsigned char **out, int *w, int *h) {
    if (len < 8 || png_sig_cmp((png_bytep)data, 0, 8) != 0) return -1;
    png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, NULL);
    if (!png) return -1;
    png_infop info = png_create_info_struct(png);
    if (!info) { png_destroy_read_struct(&png, NULL, NULL); return -1; }
    if (setjmp(png_jmpbuf(png))) {
        png_destroy_read_struct(&png, &info, NULL);
        return -1;
    }
    png_mem m = { data, 0, len };
    png_set_read_fn(png, &m, png_read_cb);
    png_set_sig_bytes(png, 8);
    png_read_info(png, info);
    int width = png_get_image_width(png, info);
    int height = png_get_image_height(png, info);
    png_byte color = png_get_color_type(png, info);
    // normalize everything to 8-bit RGB
    if (color == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
    if (color == PNG_COLOR_TYPE_GRAY && png_get_bit_depth(png, info) < 8) png_set_expand_gray_1_2_4_to_8(png);
    if (png_get_valid(png, info, PNG_INFO_tRNS)) png_set_tRNS_to_alpha(png);
    if (png_get_bit_depth(png, info) == 16) png_set_strip_16(png);
    if (color == PNG_COLOR_TYPE_GRAY || color == PNG_COLOR_TYPE_GRAY_ALPHA) png_set_gray_to_rgb(png);
    if (color == PNG_COLOR_TYPE_RGB_ALPHA) png_set_strip_alpha(png);
    png_read_update_info(png, info);
    unsigned char *buf = malloc((size_t)width * height * 3);
    if (!buf) { png_destroy_read_struct(&png, &info, NULL); return -1; }
    // read row by row (rowbytes may include padding)
    for (int y = 0; y < height; y++) {
        png_read_row(png, buf + (size_t)y * width * png_get_rowbytes(png, info), NULL);
    }
    // rowbytes may exceed width*3 if padding; repack to tight RGB24
    int rb = png_get_rowbytes(png, info);
    if (rb != width * 3) {
        unsigned char *tight = malloc((size_t)width * height * 3);
        if (!tight) { free(buf); png_destroy_read_struct(&png, &info, NULL); return -1; }
        for (int y = 0; y < height; y++)
            memcpy(tight + (size_t)y * width * 3, buf + (size_t)y * rb, width * 3);
        free(buf);
        buf = tight;
    }
    png_destroy_read_struct(&png, &info, NULL);
    *out = buf; *w = width; *h = height;
    return 0;
}