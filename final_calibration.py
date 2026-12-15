import numpy as np

    def _final_calibration_apply(u, base_cubic):
        """
        Final piecewise monotone calibration with robust linear-cap extrapolation.

        Covered domain (7 segments):
          [-0.338395, -0.216049)  → base_cubic
          [-0.216049, -0.074405)  → base_cubic
          [-0.074405,  0.009103)  → base_cubic
          [ 0.009103,  0.072154)  → base_cubic
          [ 0.072154,  0.150890)  → base_cubic
          [ 0.150890,  0.227397)  → linear: y = 2.0493612*u + 0.033981081
          [ 0.227397,  0.619510]  → base_cubic  (right edge inclusive)

        Extrapolation (±1 reachable):
          x < -0.338395 → line through (u=-0.338395, y=-0.3000) with slope 2.0000,
                          then hard-cap to -1 for x < -0.688395
          x >  0.619510 → line through (u= 0.619510, y=+0.8000) with slope 0.7651,
                          then hard-cap to +1 for x >  0.880919
        """
        u = np.asarray(u, float)
        y = np.empty_like(u, dtype=float)

        # --- constants from the validated run ---
        LEFTMOST, RIGHTMOST = -0.338395, 0.619510

        # single linear segment in-domain
        LIN_L, LIN_R = 0.150890, 0.227397
        LIN_M, LIN_B = 2.0493612, 0.033981081

        # boundary values & robust tail slopes/cut points
        YL, YR = -0.3000, 0.8000
        SL, SR =  2.0000, 0.7651
        X_CUT_L, X_CUT_R = -0.688395, 0.880919

        # region masks
        left_mask  = u < LEFTMOST
        right_mask = u > RIGHTMOST
        mid_mask   = ~(left_mask | right_mask)

        # --- Left tail: linear, then cap to -1 (reachable) ---
        if np.any(left_mask):
            xx = u[left_mask]
            y_lin = YL + SL * (xx - LEFTMOST)
            y[left_mask] = np.where(xx < X_CUT_L, -1.0, y_lin)

        # --- Right tail: linear, then cap to +1 (reachable) ---
        if np.any(right_mask):
            xx = u[right_mask]
            y_lin = YR + SR * (xx - RIGHTMOST)
            y[right_mask] = np.where(xx > X_CUT_R,  1.0, y_lin)

        # --- Covered domain ---
        if np.any(mid_mask):
            xx = u[mid_mask]
            yy = np.empty_like(xx, dtype=float)

            # linear sub-interval
            lin_mask = (xx >= LIN_L) & (xx < LIN_R)
            if np.any(lin_mask):
                yy[lin_mask] = LIN_M * xx[lin_mask] + LIN_B

            # cubic everywhere else (rightmost interval inclusive)
            base_mask = ~lin_mask
            if np.any(base_mask):
                base_mask_last = base_mask & (xx >= 0.227397) & (xx <= RIGHTMOST)
                base_mask_rest = base_mask & ~base_mask_last
                if np.any(base_mask_rest):
                    yy[base_mask_rest] = base_cubic(xx[base_mask_rest])
                if np.any(base_mask_last):
                    yy[base_mask_last] = base_cubic(xx[base_mask_last])

            # any numeric stragglers fallback to base
            nan_mid = ~np.isfinite(yy)
            if np.any(nan_mid):
                yy[nan_mid] = base_cubic(xx[nan_mid])

            y[mid_mask] = yy

        return np.clip(y, -1.0, 1.0)
    