(function (global) {
  "use strict";

  // ===============================================================
  // Float Scharr derivative with OpenCV-style padding
  // Produces output size (h + 2*padY) × (w + 2*padX) × 2 channels
  // ===============================================================

  function scharr_deriv_float(src, out, padX, padY) {
    const w = src.cols | 0;
    const h = src.rows | 0;
    const w2 = w + 2 * padX;
    const h2 = h + 2 * padY;

    // out: Float32Array of size h2 * w2 * 2 (Ix, Iy)
    const IxIy = out;

    // Pointers offsets
    function idx(x, y) {
      return (y * w2 + x) << 1;
    }

    // -----------------------------------------------------------
    // Scharr kernels:
    //   Gx = [ 3 0 -3 ; 10 0 -10 ; 3 0 -3 ]
    //   Gy = [ 3 10 3 ;  0  0   0 ; -3 -10 -3 ]
    // -----------------------------------------------------------

    const img = src.data; // Uint8 image

    // Compute derivatives within valid region
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const xm1 = x - 1,
          xp1 = x + 1;
        const ym1 = (y - 1) * w;
        const y0 = y * w;
        const yp1 = (y + 1) * w;

        const p00 = img[ym1 + xm1],
          p01 = img[ym1 + x],
          p02 = img[ym1 + xp1];
        const p10 = img[y0 + xm1],
          p11 = img[y0 + x],
          p12 = img[y0 + xp1];
        const p20 = img[yp1 + xm1],
          p21 = img[yp1 + x],
          p22 = img[yp1 + xp1];

        // Scharr Gx
        const Ix =
          3 * p00 +
          0 * p01 -
          3 * p02 +
          10 * p10 +
          0 * p11 -
          10 * p12 +
          3 * p20 +
          0 * p21 -
          3 * p22;

        // Scharr Gy
        const Iy =
          3 * p00 +
          10 * p01 +
          3 * p02 +
          0 * p10 +
          0 * p11 +
          0 * p12 +
          -3 * p20 -
          10 * p21 -
          3 * p22;

        const ox = x + padX;
        const oy = y + padY;
        const oidx = idx(ox, oy);

        IxIy[oidx] = Ix;
        IxIy[oidx + 1] = Iy;
      }
    }

    // -----------------------------------------------------------
    // BORDER PADDING (OpenCV: BORDER_CONSTANT | BORDER_ISOLATED)
    // Everything outside the valid region is set to zero
    // -----------------------------------------------------------

    // Top padding
    for (let y = 0; y < padY; y++) {
      const rowStart = y * w2 * 2;
      IxIy.fill(0, rowStart, rowStart + w2 * 2);
    }

    // Bottom padding
    for (let y = h + padY; y < h2; y++) {
      const rowStart = y * w2 * 2;
      IxIy.fill(0, rowStart, rowStart + w2 * 2);
    }

    // Left + Right padding inside valid rows
    for (let y = padY; y < padY + h; y++) {
      const row = y * w2 * 2;

      // left
      IxIy.fill(0, row, row + padX * 2);

      // right
      IxIy.fill(0, row + (padX + w) * 2, row + w2 * 2);
    }
  }

  // Export it
  global.scharr_deriv_float = scharr_deriv_float;
})(jsfeat);
