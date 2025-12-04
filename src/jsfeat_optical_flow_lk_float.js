/**
 * Float-based Lucas-Kanade optical flow with true float Scharr derivatives + padding
 */

(function (global) {
  "use strict";

  var optical_flow_lk_float = (function () {
    // Use the padded float Scharr derivative we created:
    var scharr_deriv_float = jsfeat.scharr_deriv_float;

    return {
      track: function (
        prev_pyr,
        curr_pyr,
        prev_xy,
        curr_xy,
        count,
        win_size,
        max_iter,
        status,
        eps,
        min_eigen_threshold
      ) {
        if (typeof max_iter === "undefined") max_iter = 30;
        if (typeof status === "undefined") status = new Uint8Array(count);
        if (typeof eps === "undefined") eps = 0.01;
        if (typeof min_eigen_threshold === "undefined")
          min_eigen_threshold = 0.0001;

        var half_win = (win_size - 1) * 0.5;
        var win_area = win_size * win_size;
        var win_area2 = win_area << 1;

        var prev_imgs = prev_pyr.data;
        var next_imgs = curr_pyr.data;

        var w0 = prev_imgs[0].cols;
        var h0 = prev_imgs[0].rows;

        // Buffers for the patch (float)
        var iwin_node = jsfeat.cache
          ? jsfeat.cache.get_buffer(win_area * 4)
          : null;
        var deriv_iwin_node = jsfeat.cache
          ? jsfeat.cache.get_buffer(win_area * 2 * 4)
          : null;

        var iwin_buf = iwin_node ? iwin_node.f32 : new Float32Array(win_area);
        var deriv_iwin = deriv_iwin_node
          ? deriv_iwin_node.f32
          : new Float32Array(win_area * 2);

        // Derivative buffer with padding (for max size)
        // Maximum padded size is (h + 2*win) * (w + 2*win) * 2
        var max_pad_w = w0 + win_size * 2;
        var max_pad_h = h0 + win_size * 2;

        var deriv_lev_node = jsfeat.cache
          ? jsfeat.cache.get_buffer(max_pad_w * max_pad_h * 2 * 4)
          : null;
        var deriv_lev_f32 = deriv_lev_node
          ? deriv_lev_node.f32
          : new Float32Array(max_pad_w * max_pad_h * 2);

        var FLT_EPSILON = 1.1920929e-7;
        eps *= eps;

        // Reset status
        for (let i = 0; i < count; ++i) status[i] = 1;

        var max_level = (prev_pyr.levels - 1) | 0;

        // Process each pyramid level (coarse → fine)
        for (let level = max_level; level >= 0; --level) {
          var lev_sc = 1.0 / (1 << level);
          var lw = w0 >> level;
          var lh = h0 >> level;

          var img_prev = prev_imgs[level].data;
          var img_next = next_imgs[level].data;

          // valid image region borders
          var brd_r = lw - win_size;
          var brd_b = lh - win_size;

          // ================================
          // Compute padded float Scharr
          // ================================
          var padX = win_size;
          var padY = win_size;
          var padded_w = lw + padX * 2;
          var padded_h = lh + padY * 2;

          scharr_deriv_float(prev_imgs[level], deriv_lev_f32, padX, padY);

          // each pixel has 2 channels (Ix, Iy)
          var dstep = padded_w * 2;

          // ================================
          // Track each point
          // ================================
          for (let ptid = 0; ptid < count; ++ptid) {
            let i = ptid << 1;
            let j = i + 1;

            let prev_x = prev_xy[i] * lev_sc;
            let prev_y = prev_xy[j] * lev_sc;

            let next_x, next_y;

            if (level === max_level) {
              // first iteration at top pyramid level
              next_x = prev_x;
              next_y = prev_y;
            } else {
              // propagate down the pyramid
              next_x = curr_xy[i] * 0.5;
              next_y = curr_xy[j] * 0.5;
            }

            // store guess
            curr_xy[i] = next_x;
            curr_xy[j] = next_y;

            // move to patch top-left coordinates
            prev_x -= half_win;
            prev_y -= half_win;

            let iprev_x = prev_x | 0;
            let iprev_y = prev_y | 0;

            // check borders
            if (
              iprev_x < 0 ||
              iprev_x > brd_r ||
              iprev_y < 0 ||
              iprev_y > brd_b
            ) {
              if (level === 0) status[ptid] = 0;
              continue;
            }

            // fractional offset inside pixel
            let a = prev_x - iprev_x;
            let b = prev_y - iprev_y;

            var w00 = (1 - a) * (1 - b);
            var w01 = a * (1 - b);
            var w10 = (1 - a) * b;
            var w11 = a * b;

            // ===================================
            // Build patch + build Hessian A
            // ===================================
            let A11 = 0.0,
              A12 = 0.0,
              A22 = 0.0;

            for (let y = 0; y < win_size; ++y) {
              let src = (y + iprev_y) * lw + iprev_x;
              let dsrc =
                ((y + iprev_y + padY) * padded_w + (iprev_x + padX)) * 2;

              let iptr = y * win_size;
              let diptr = iptr * 2;

              for (let x = 0; x < win_size; ++x, ++src, dsrc += 2, ++iptr) {
                // prev image interpolation
                var p00 = img_prev[src];
                var p01 = img_prev[src + 1];
                var p10 = img_prev[src + lw];
                var p11 = img_prev[src + lw + 1];

                var Iwin = p00 * w00 + p01 * w01 + p10 * w10 + p11 * w11;
                iwin_buf[iptr] = Iwin;

                // derivative interpolation (from padded buffer)
                var ix00 = deriv_lev_f32[dsrc];
                var iy00 = deriv_lev_f32[dsrc + 1];

                var ix01 = deriv_lev_f32[dsrc + 2];
                var iy01 = deriv_lev_f32[dsrc + 3];

                var ix10 = deriv_lev_f32[dsrc + dstep];
                var iy10 = deriv_lev_f32[dsrc + dstep + 1];

                var ix11 = deriv_lev_f32[dsrc + dstep + 2];
                var iy11 = deriv_lev_f32[dsrc + dstep + 3];

                var ix_val = ix00 * w00 + ix01 * w01 + ix10 * w10 + ix11 * w11;
                var iy_val = iy00 * w00 + iy01 * w01 + iy10 * w10 + iy11 * w11;

                deriv_iwin[diptr++] = ix_val;
                deriv_iwin[diptr++] = iy_val;

                A11 += ix_val * ix_val;
                A12 += ix_val * iy_val;
                A22 += iy_val * iy_val;
              }
            }

            var D = A11 * A22 - A12 * A12;
            var min_eig =
              (A22 + A11 - Math.sqrt((A11 - A22) ** 2 + 4.0 * A12 * A12)) /
              win_area2;

            if (min_eig < min_eigen_threshold || D < FLT_EPSILON) {
              if (level === 0) status[ptid] = 0;
              continue;
            }

            var invD = 1.0 / D;

            // LK iterations
            next_x -= half_win;
            next_y -= half_win;

            let prev_dx = 0.0;
            let prev_dy = 0.0;

            for (let iter = 0; iter < max_iter; ++iter) {
              let inext_x = next_x | 0;
              let inext_y = next_y | 0;

              if (
                inext_x < 0 ||
                inext_x > brd_r ||
                inext_y < 0 ||
                inext_y > brd_b
              ) {
                if (level === 0) status[ptid] = 0;
                break;
              }

              a = next_x - inext_x;
              b = next_y - inext_y;

              w00 = (1 - a) * (1 - b);
              w01 = a * (1 - b);
              w10 = (1 - a) * b;
              w11 = a * b;

              let B1 = 0.0,
                B2 = 0.0;

              for (let y = 0; y < win_size; ++y) {
                let jptr = (y + inext_y) * lw + inext_x;
                let iptr = y * win_size;
                let diptr = iptr * 2;

                for (let x = 0; x < win_size; ++x, ++jptr, ++iptr) {
                  var q00 = img_next[jptr];
                  var q01 = img_next[jptr + 1];
                  var q10 = img_next[jptr + lw];
                  var q11 = img_next[jptr + lw + 1];

                  var next_val = q00 * w00 + q01 * w01 + q10 * w10 + q11 * w11;

                  var diff = next_val - iwin_buf[iptr];

                  B1 += diff * deriv_iwin[diptr++];
                  B2 += diff * deriv_iwin[diptr++];
                }
              }

              var dx = (A12 * B2 - A22 * B1) * invD;
              var dy = (A12 * B1 - A11 * B2) * invD;

              next_x += dx;
              next_y += dy;

              curr_xy[i] = next_x + half_win;
              curr_xy[j] = next_y + half_win;

              if (dx * dx + dy * dy <= eps) break;

              if (
                iter > 0 &&
                Math.abs(dx + prev_dx) < 0.01 &&
                Math.abs(dy + prev_dy) < 0.01
              ) {
                curr_xy[i] -= dx * 0.5;
                curr_xy[j] -= dy * 0.5;
                break;
              }

              prev_dx = dx;
              prev_dy = dy;
            }
          }
        }

        // Free cache
        if (iwin_node) jsfeat.cache.put_buffer(iwin_node);
        if (deriv_iwin_node) jsfeat.cache.put_buffer(deriv_iwin_node);
        if (deriv_lev_node) jsfeat.cache.put_buffer(deriv_lev_node);
      },
    };
  })();

  global.optical_flow_lk_float = optical_flow_lk_float;
})(jsfeat);
