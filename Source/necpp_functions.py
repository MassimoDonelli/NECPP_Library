import necpp
import numpy as np
import math
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
# .. For optimization ..
from scipy.optimize import minimize
 
# .. Useful Constants and conversion factors ..
C0 = 299792458      # .. Ligth velocity ..
GHz = 1e9
MHz = 1e6
mm = 1e3
Z0 = 50             # .. Reference impedance ..
# .. This global variable take into account the antenna wire geometry and it is used to draw the antenna geometry ..
wires = []
# .. This function add a wire and it is used only to show the nec geometry ..
def add_wire(nec, tag, seg, x1, y1, z1, x2, y2, z2, r, rdel=1, rrad=1):
    # .. Save the geometry data of the nec structure ..
    wires.append({
        "tag": tag,
        "seg": seg,
        "p1": (x1, y1, z1),
        "p2": (x2, y2, z2),
        "radius": r
    })
    # .. Provide the wire to the necpp engine ..
    res = necpp.nec_wire(nec, tag, seg, x1, y1, z1, x2, y2, z2, r, rdel, rrad)
    if res != 0:
       print(necpp.nec_error_message())
# .. Defines a shortened quarter-wave monopole antenna with loading coils, ground, and orientation ..
def ShortenedLoadedMonopole(
    freq,
    shortening_pct=25.0,
    coil_pos_ratio=0.5,
    coil_q=250.0,
    ground_type="real",
    num_radials=4,
    radial_length=None,
    radial_angle=45.0,
    height_z=0.0,
    tilt_deg=0.0,
    azimuth_deg=0.0,
    eps_r=13.0,
    sigma=0.005,
    wire_radius=0.001,
    auto_tune=True,
    plot_ground_ref=True
):
    
    # .. Defines a shortened quarter-wave monopole antenna with a loading coil, orientation, and ground options ..
    # .. Parameters:
    #    - freq: Operating frequency in Hz
    #    - shortening_pct: Percentage of physical length reduction (e.g., 30.0 for 30% shorter)
    #    - coil_pos_ratio: Relative position of the coil along the vertical radiator (0.0 = base, 0.5 = mid-whip)
    #    - coil_q: Quality factor (Q) of the loading inductor (used to compute series loss resistance)
    #    - ground_type: 'perfect' (PEC ground), 'real' (real ground), or 'radials' (elevated radials in free space)
    #    - num_radials: Number of radials (used only if ground_type == 'radials')
    #    - radial_length: Radial length in meters (default: quarter-wavelength)
    #    - radial_angle: Droop inclination angle in degrees (0° = horizontal, 45° = ~50 Ohm match)
    #    - height_z: Base height above Z=0 (used only when ground_type == 'radials')
    #    - tilt_deg: Tilt angle from vertical Z axis in degrees (0° = vertical, >0° = tilted whip)
    #    - azimuth_deg: Azimuth direction of the tilt in degrees (0° = +X, 90° = +Y)
    #    - eps_r: Relative dielectric constant of ground (used only if ground_type == 'real')
    #    - sigma: Ground conductivity in S/m (used only if ground_type == 'real')
    #    - wire_radius: Radius of the antenna wire in meters
    #    - auto_tune: If True, uses bisection search in NEC to find exact resonant inductance (X = 0 Ohm)
    #    - plot_ground_ref: If True, adds visual ground cross at Z=0 for PlotAntenna3D
    wires.clear()
    
    # .. Physical constants and wavelength ..
    wavelength = C0 / freq
    omega = 2.0 * math.pi * freq
    
    # .. Full quarter-wave length and shortened radiator length ..
    full_arm_len = (wavelength / 4.0) * 0.95
    shortening_factor = 1.0 - (shortening_pct / 100.0)
    arm_len = full_arm_len * shortening_factor
    
    # .. Base height: Z=0 on ground plane, height_z if using elevated radials ..
    z_base = 0.0 if ground_type in ("perfect", "real") else height_z
    if ground_type == "real":
        z_base = max(0.05,height_z)

    # .. Compute 3D unit direction vector for the radiator (0° tilt = +Z vertical) ..
    az_rad = math.radians(azimuth_deg)
    tilt_rad = math.radians(tilt_deg)
    ux = math.sin(tilt_rad) * math.cos(az_rad)
    uy = math.sin(tilt_rad) * math.sin(az_rad)
    uz = math.cos(tilt_rad)
    
    if uz <= 0.0:
        raise ValueError("tilt_deg must be strictly less than 90° so the monopole points upward.")
    
    # .. Coil position along the shortened radiator ..
    coil_pos_ratio = max(0.05, min(0.85, coil_pos_ratio))
    coil_dist = arm_len * coil_pos_ratio
    
    # .. Initial analytical estimate for inductive reactance (XL) ..
    z0 = 60.0 * (math.log((2.0 * arm_len) / wire_radius) - 1.0)
    beta = (2.0 * math.pi) / wavelength
    theta_inner = beta * coil_dist
    theta_outer = beta * (arm_len - coil_dist)
    
    xl = max(1.0, z0 * ((1.0 / math.tan(theta_outer)) - math.tan(theta_inner)))
    inductance_h = xl / omega
    r_loss = xl / coil_q if coil_q > 0 else 0.0
    
    # .. Segment calculation along the monopole ..
    num_segments = max(15, int(math.ceil(100 * arm_len / wavelength)))
    seg_length = arm_len / num_segments
    coil_dist = max(coil_dist, 1.5 * seg_length)
    
    inner_len = coil_dist - seg_length
    outer_len = arm_len - coil_dist
    inner_segs = max(1, int(round(inner_len / seg_length)))
    outer_segs = max(1, int(round(outer_len / seg_length)))
    
    # .. Helper to get 3D point at distance d along the radiator from base ..
    def pt(d):
        return (d * ux, d * uy, z_base + (d * uz))
    
    p_base = pt(0.0)
    p_feed_top = pt(seg_length)
    p_coil = pt(coil_dist)
    p_tip = pt(arm_len)
    
    # .. Helper function to build NEC instance for a given inductance L ..
    def build_nec_model(L_val, record_wires=False):
        if record_wires:
            wires.clear()
        nec_inst = necpp.nec_create()
        f_tag = 1
        
        def _wire(tag, seg, p1, p2):
            if record_wires:
                wires.append({
                    "tag": tag,
                    "seg": seg,
                    "p1": p1,
                    "p2": p2,
                    "radius": wire_radius
                })
            res = necpp.nec_wire(nec_inst, tag, seg, *p1, *p2, wire_radius, 1, 1)
            if res != 0:
                print(necpp.nec_error_message())
            
        # .. Tag 1: Base Feed Segment ..
        _wire(f_tag, 1, p_base, p_feed_top)
        # .. Tag 2: Lower Section -> Coil placed at Segment inner_segs ..
        _wire(2, inner_segs, p_feed_top, p_coil)
        # .. Tag 3: Upper Section (from coil to tip) ..
        _wire(3, outer_segs, p_coil, p_tip)
        
        if ground_type == "perfect":
            necpp.nec_geometry_complete(nec_inst, 1)
            necpp.nec_gn_card(nec_inst, 1, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        elif ground_type == "real":
            necpp.nec_geometry_complete(nec_inst, 1)
            necpp.nec_gn_card(nec_inst, 0, 0, eps_r, sigma, 0.0, 0.0, 0.0, 0.0)
        elif ground_type == "radials":
            r_len = radial_length if radial_length is not None else (wavelength / 4.0)
            r_seg = max(15, int(math.ceil(100 * r_len / wavelength)))
            droop_rad = math.radians(radial_angle)
            r_horiz = r_len * math.cos(droop_rad)
            z_end = z_base - (r_len * math.sin(droop_rad))
            
            for i in range(num_radials):
                phi = 2.0 * math.pi * i / num_radials
                p_rad_end = (r_horiz * math.cos(phi), r_horiz * math.sin(phi), z_end)
                _wire(10 + i, r_seg, p_base, p_rad_end)
            necpp.nec_geometry_complete(nec_inst, 0)
        else:
            raise ValueError("ground_type must be 'perfect', 'real', or 'radials'")
            
        r_l = (omega * L_val) / coil_q if coil_q > 0 else 0.0
        if L_val > 0:
            necpp.nec_ld_card(nec_inst, 0, 2, inner_segs, inner_segs, r_l, L_val, 0.0)
            
        necpp.nec_ex_card(nec_inst, 0, f_tag, 1, 0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        return nec_inst, f_tag

        # .. Bisection auto-tune so feedpoint reactance X -> 0 Ohm ..
    if auto_tune and shortening_pct > 0:
        def eval_x(L_try):
            n_tmp, _ = build_nec_model(L_try, record_wires=False)
            necpp.nec_fr_card(n_tmp, 0, 1, freq / 1e6, 0.0)
            necpp.nec_xq_card(n_tmp, 0)
            x_val = necpp.nec_impedance_imag(n_tmp, 0)
            necpp.nec_delete(n_tmp)
            return x_val

        L_low = 0.05e-6
        L_high = inductance_h * 1.5  # Start above the analytical value (which gave +101j)
        x_low = eval_x(L_low)
        x_high = eval_x(L_high)

        while x_high < 0 and L_high < 5e-3:
            L_high *= 2.0
            x_high = eval_x(L_high)

        if x_low < 0 and x_high > 0:
            for _ in range(20):
                L_mid = 0.5 * (L_low + L_high)
                x_mid = eval_x(L_mid)
                if abs(x_mid) < 0.05:
                    break
                if x_mid < 0:
                    L_low = L_mid
                else:
                    L_high = L_mid
            inductance_h = 0.5 * (L_low + L_high)
            xl = omega * inductance_h
            r_loss = xl / coil_q if coil_q > 0 else 0.0

    # .. Build final clean NEC instance ready for ComputeFull3DPattern ..
    nec, feed_tag = build_nec_model(inductance_h, record_wires=True)
    
    # .. Visual-only ground reference cross at Z=0 for PlotAntenna3D ..
    if plot_ground_ref and ground_type in ("perfect", "real"):
        g_span = arm_len
        wires.append({"tag": 99, "seg": 1, "p1": (-g_span, 0.0, 0.0), "p2": (g_span, 0.0, 0.0), "radius": 0.001})
        wires.append({"tag": 99, "seg": 1, "p1": (0.0, -g_span, 0.0), "p2": (0.0, g_span, 0.0), "radius": 0.001})
    
    design_info = {
        "feed_tag": feed_tag,
        "total_length_m": arm_len,
        "tip_coord": p_tip,
        "coil_height_m": coil_dist,
        "inductance_uH": inductance_h * 1e6,
        "reactance_ohm": xl,
        "loss_resistance_ohm": r_loss,
        "ground_type": ground_type
    }
    
    return nec, feed_tag, design_info
# .. Defines a shortened half-wave dipole antenna with symmetrical loading coils, ground, and orientation ..
def ShortenedLoadedDipole(
    freq,
    shortening_pct=25.0,
    coil_pos_ratio=0.5,
    coil_q=250.0,
    height_z=10.0,
    azimuth_deg=0.0,
    tilt_deg=0.0,
    ground_type="real",
    eps_r=13.0,
    sigma=0.005,
    wire_radius=0.001,
    auto_tune=True,
    plot_ground_ref=True
):  
    # .. Defines a shortened half-wave dipole antenna with symmetrical loading coils, ground, and orientation ..
    # .. Parameters:
    #    - freq: Operating frequency in Hz
    #    - shortening_pct: Percentage of physical length reduction (e.g., 25.0 for 25% shorter)
    #    - coil_pos_ratio: Relative position of the coil along each half-arm (0.0 = feedpoint, 0.5 = mid-arm)
    #    - coil_q: Quality factor (Q) of the loading inductors (used to compute series loss resistance)
    #    - height_z: Height of the dipole center feedpoint above ground in meters
    #    - azimuth_deg: Horizontal rotation angle around Z axis in degrees (0° = along X axis, 90° = along Y axis)
    #    - tilt_deg: Vertical tilt angle in degrees (0° = horizontal, 90° = vertical dipole)
    #    - ground_type: 'free_space' (no ground), 'perfect' (PEC ground), or 'real' (real ground)
    #    - eps_r: Relative dielectric constant of ground (used only if ground_type == 'real')
    #    - sigma: Ground conductivity in S/m (used only if ground_type == 'real')
    #    - wire_radius: Radius of the dipole wire in meters
    #    - auto_tune: If True, uses bisection search in NEC to find exact resonant inductance (X = 0 Ohm)
    wires.clear()
        
    # .. Physical constants and wavelength ..
    wavelength = C0 / freq
    omega = 2.0 * math.pi * freq
    
    # .. Full half-wave dipole physical length (with ~5% end-effect correction) ..
    full_half_arm = (wavelength / 4.0) * 0.95
    
    # .. Shortened half-arm length based on shortening percentage ..
    shortening_factor = 1.0 - (shortening_pct / 100.0)
    half_arm_len = full_half_arm * shortening_factor
    
    # .. Compute 3D unit direction vector from azimuth and tilt angles ..
    az_rad = math.radians(azimuth_deg)
    tilt_rad = math.radians(tilt_deg)
    
    ux = math.cos(tilt_rad) * math.cos(az_rad)
    uy = math.cos(tilt_rad) * math.sin(az_rad)
    uz = math.sin(tilt_rad)
    
    # .. Check ground clearance ..
    z_tip1 = height_z - (half_arm_len * uz)
    z_tip2 = height_z + (half_arm_len * uz)
    if ground_type in ("perfect", "real") and min(z_tip1, z_tip2) <= 0.0:
        raise ValueError(
            f"Lowest dipole tip (z={min(z_tip1, z_tip2):.2f}m) touches or goes below ground (Z=0). "
            "Increase height_z or reduce tilt_deg."
        )
    
    # .. Calculate coil position and initial inductive reactance (XL) ..
    coil_pos_ratio = max(0.05, min(0.85, coil_pos_ratio))
    coil_dist = half_arm_len * coil_pos_ratio
    
    z0 = 60.0 * (math.log((2.0 * half_arm_len) / wire_radius) - 1.0)
    beta = (2.0 * math.pi) / wavelength
    theta_inner = beta * coil_dist
    theta_outer = beta * (half_arm_len - coil_dist)
    
    # .. Corrected analytical formula for symmetrical loading reactance per arm ..
    xl = max(1.0, z0 * ((1.0 / math.tan(theta_outer)) - math.tan(theta_inner)))
    inductance_h = xl / omega
    r_loss = xl / coil_q if coil_q > 0 else 0.0
    
    # .. Segment calculation ..
    total_len = 2.0 * half_arm_len
    num_segments = max(21, int(math.ceil(120 * total_len / wavelength)))
    if num_segments % 2 == 0:
        num_segments += 1
        
    seg_length = total_len / num_segments
    half_feed = seg_length / 2.0
    
    # .. Ensure coil_dist is strictly beyond the central feed segment ..
    coil_dist = max(coil_dist, half_feed + seg_length)
    
    inner_len = coil_dist - half_feed
    outer_len = half_arm_len - coil_dist
    
    inner_segs = max(1, int(round(inner_len / seg_length)))
    outer_segs = max(1, int(round(outer_len / seg_length)))
    
    # .. Helper to get 3D point at signed distance d from dipole center ..
    def pt(d):
        return (d * ux, d * uy, height_z + (d * uz))
    
    p_f1 = pt(-half_feed)
    p_f2 = pt( half_feed)
    p_c1 = pt(-coil_dist)
    p_t1 = pt(-half_arm_len)
    p_c2 = pt(coil_dist)
    p_t2 = pt(half_arm_len)

    # .. Helper function to build NEC instance for a given inductance L per coil ..
    def build_nec_model(L_val, record_wires=False):
        if record_wires:
            wires.clear()
        nec_inst = necpp.nec_create()
        f_tag = 1
        
        def _wire(tag, seg, p1, p2):
            if record_wires:
                wires.append({
                    "tag": tag,
                    "seg": seg,
                    "p1": p1,
                    "p2": p2,
                    "radius": wire_radius
                })
            res = necpp.nec_wire(nec_inst, tag, seg, *p1, *p2, wire_radius, 1, 1)
            if res != 0:
                print(necpp.nec_error_message())
        
        # .. Tag 1: Central Feed Segment ..
        _wire(f_tag, 1, p_f1, p_f2)
        # .. Tag 2: Left Inner Section -> Coil at Segment 1 ..
        _wire(2, inner_segs, p_c1, p_f1)
        # .. Tag 3: Left Outer Section ..
        _wire(3, outer_segs, p_t1, p_c1)
        # .. Tag 4: Right Inner Section -> Coil at Segment inner_segs ..
        _wire(4, inner_segs, p_f2, p_c2)
        # .. Tag 5: Right Outer Section ..
        _wire(5, outer_segs, p_c2, p_t2)
        
        # .. Close NEC geometry before ground, loads, and excitation ..
        gpflag = 1 if ground_type in ("perfect", "real") else 0
        necpp.nec_geometry_complete(nec_inst, gpflag)
        
        # .. Configure ground plane (GN card) ..
        if ground_type == "perfect":
            necpp.nec_gn_card(nec_inst, 1, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        elif ground_type == "real":
            # .. Using iperf=0 (Fresnel reflection coefficients) for compatibility with necpp ..
            necpp.nec_gn_card(nec_inst, 0, 0, eps_r, sigma, 0.0, 0.0, 0.0, 0.0)
            
        # .. Apply series RLC loading (ld_type = 0) on both symmetrical coil segments ..
        r_l = (omega * L_val) / coil_q if coil_q > 0 else 0.0
        if L_val > 0:
            necpp.nec_ld_card(nec_inst, 0, 2, 1, 1, r_l, L_val, 0.0)
            necpp.nec_ld_card(nec_inst, 0, 4, inner_segs, inner_segs, r_l, L_val, 0.0)
            
        # .. Apply voltage excitation at feed_tag, Segment 1 ..
        necpp.nec_ex_card(nec_inst, 0, f_tag, 1, 0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        return nec_inst, f_tag

    # .. Bisection auto-tune so feedpoint reactance X -> 0 Ohm ..
    if auto_tune and shortening_pct > 0:
        def eval_x(L_try):
            n_tmp, _ = build_nec_model(L_try, record_wires=False)
            necpp.nec_fr_card(n_tmp, 0, 1, freq / 1e6, 0.0)
            necpp.nec_xq_card(n_tmp, 0)
            x_val = necpp.nec_impedance_imag(n_tmp, 0)
            necpp.nec_delete(n_tmp)
            return x_val

        L_low = 0.05e-6
        L_high = inductance_h * 1.5
        x_low = eval_x(L_low)
        x_high = eval_x(L_high)

        while x_high < 0 and L_high < 5e-3:
            L_high *= 2.0
            x_high = eval_x(L_high)

        if x_low < 0 and x_high > 0:
            for _ in range(20):
                L_mid = 0.5 * (L_low + L_high)
                x_mid = eval_x(L_mid)
                if abs(x_mid) < 0.05:
                    break
                if x_mid < 0:
                    L_low = L_mid
                else:
                    L_high = L_mid
            inductance_h = 0.5 * (L_low + L_high)
            xl = omega * inductance_h
            r_loss = xl / coil_q if coil_q > 0 else 0.0

    # .. Build final clean NEC instance ready for ComputeFull3DPattern ..
    nec, feed_tag = build_nec_model(inductance_h, record_wires=True)
    
    # .. Visual-only ground reference cross at Z=0 for PlotAntenna3D ..
    if plot_ground_ref and ground_type in ("perfect", "real") and height_z > 0:
        g_span = half_arm_len
        wires.append({"tag": 99, "seg": 1, "p1": (-g_span, 0.0, 0.0), "p2": (g_span, 0.0, 0.0), "radius": 0.001})
        wires.append({"tag": 99, "seg": 1, "p1": (0.0, -g_span, 0.0), "p2": (0.0, g_span, 0.0), "radius": 0.001})
    
    design_info = {
        "feed_tag": feed_tag,
        "total_length_m": total_len,
        "endpoints": (p_t1, p_t2),
        "coil_distance_from_center_m": coil_dist,
        "inductance_uH": inductance_h * 1e6,
        "reactance_ohm": xl,
        "loss_resistance_ohm": r_loss,
        "ground_type": ground_type
    }
    
    return nec, feed_tag, design_info
# .. Quarter wavelength monopole geometry ..
def QuarterWavelengthMonopole(
    freq, 
    ground_type="radials", 
    num_radials=4, 
    radial_length=None, 
    radial_angle=45.0,  # .. Inclination angle degrees (0° = Horizontal, 45° = standard 50 Ohm) ..
    height_z=0.0,       # .. Antenna Heigh from groundplane ..
    eps_r=13.0, 
    sigma=0.005
):
    #
    # .. Defines a monopole antenna with different kind of ground planes and possibility to insert radials to create a ground plane antenna ..
    # ..   Ground planes Parameters:
    #    - freq: Frequenza in Hz
    #    - ground_type: 'perfect' (PEC), 'real' (terreno reale Sommerfeld), 
    #                   'radials' (ground plane done with a set of radials in free space)
    #    - num_radials: radials number (used only if ground_type == 'radials')
    #    - radial_length: radials length (default: lambda/4)
    #    - eps_r: electric permttivity (used only is ground_type == 'real')
    #    - sigma: electric conductivity in S/m (used only id ground_type == 'real')

    wires.clear()
    wavelength = 3e8 / freq
    length = (wavelength / 4.0) - 0.0035
    
    nec = necpp.nec_create()
    
    NumSegments = max(15, int(math.ceil(100 * length / wavelength)))
    WireTag = 1
    WireRadius = 0.001 # 1 mm
    
    # .. If the radials are in free space on over a ground plane, the base is at height_z ..
    z_base = 0.0 if ground_type in ["perfect", "real"] else height_z
    
    # .. Main vertical monopole antenna arm ..
    add_wire(nec, WireTag, NumSegments, 
             0.0, 0.0, z_base, 
             0.0, 0.0, z_base + length, 
             WireRadius, 1, 1)           
    # .. Ground plane definition ..
    if ground_type == "perfect":
        necpp.nec_geometry_complete(nec, 1)
        necpp.nec_gn_card(nec, 1, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)       
    elif ground_type == "real":
        necpp.nec_geometry_complete(nec, 1)
        necpp.nec_gn_card(nec, 0, 0, eps_r, sigma, 0.0, 0.0, 0.0, 0.0)        
    elif ground_type == "radials":
        r_len = radial_length if radial_length is not None else (wavelength / 4.0)
        r_seg = max(15, int(math.ceil(100 * r_len / wavelength)))
        # .. droop angle conversion in radiants ..
        droop_rad = math.radians(radial_angle)     
        # .. Horizontal and Vertical projections and radials ..
        r_horiz = r_len * math.cos(droop_rad)
        z_end = z_base - (r_len * math.sin(droop_rad)) # Scende verso -Z
        
        for i in range(num_radials):
            phi = 2.0 * math.pi * i / num_radials
            x_end = r_horiz * math.cos(phi)
            y_end = r_horiz * math.sin(phi)
            
            add_wire(nec, WireTag + 1 + i, r_seg,
                     0.0, 0.0, z_base,   #  .. Junction at the monopole basis ..
                     x_end, y_end, z_end, # .. Punta inclinata verso il basso
                     WireRadius, 1, 1)
                     
    # .. Free space definition (gpflag = 0) ..
        necpp.nec_geometry_complete(nec, 0)      
    else:
        raise ValueError("ground_type deve essere 'perfect', 'real' o 'radials'")

    # .. Power supply (EX Card) at the first segment of the vertical arm near the radials junction ..
    necpp.nec_ex_card(nec, 0, WireTag, 1, 0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    return necpp, nec
# .. Cross Dipole Geometry ..
def CrossDipole(freq,EX1_real,EX1_imag,EX2_real,EX2_imag,Orientation):
    # .. Reset the Wire ..
    wires.clear()
    wavelength = 3e8/(freq)
    length = wavelength/4 
    gap = 0.01
    # .. 1. Creation of a new NEC engine istance ..
    nec = necpp.nec_create()
    # .. Estimate the segment number and makes it odd ..
    NumSegments = int(math.ceil(100*length/wavelength))
    if((NumSegments % 2) == 0):
        NumSegments +=1
    CentralSegment = int(NumSegments/2)+1
    # .. Antenna Definition (GW = Geometry Wire) ..
    # .. Wire definition: tag_wire, segment, x1, y1, z1, x2, y2, z2, radius ..
    WireTag = 1
    WireRadius = 0.001 # .. 1 mm ..
    #
    if(Orientation == 'x' or Orientation == 'X'):
                  # .. First Dipole along X ..
                  add_wire(nec, WireTag, NumSegments, 
                              -length, 0.0, 0.0,  # Wire Begin (X1, Y1, Z1)
                              length, 0.0, 0.0,   # Wire End   (X2, Y2, Z2)
                              WireRadius, 1, 1)
                  # .. Second Dipole along Y ..
                  WireTag += 1
                  add_wire(nec, WireTag, NumSegments, 
                                  0.0, -length,  gap,  # Wire Begin (X1, Y1, Z1)
                                  0.0,  length,  gap,  # Wire End   (X2, Y2, Z2)
                                  WireRadius, 1, 1)
    elif(Orientation == 'y' or Orientation == 'Y'):  
                 # .. First Dipole along Y ..
                  add_wire(nec, WireTag, NumSegments, 
                                  0.0, -length,  0.0,  # Wire Begin (X1, Y1, Z1)
                                  0.0,  length,  0.0,   # Wire End   (X2, Y2, Z2)
                                  WireRadius, 1, 1)
                                  # .. Second Dipole along Z ..
                  WireTag += 1
                  add_wire(nec, WireTag, NumSegments, 
                                  gap, 0.0,  -length,  # Wire Begin (X1, Y1, Z1)
                                  gap, 0.0,  length,   # Wire End   (X2, Y2, Z2)
                                  WireRadius, 1, 1)
    elif(Orientation == 'z' or Orientation == 'Z'):  
                  # .. First Dipole along X ..
                  add_wire(nec, WireTag, NumSegments, 
                                 -length, 0.0, 0.0,  # Wire Begin (X1, Y1, Z1)
                                  length, 0.0, 0.0,   # Wire End   (X2, Y2, Z2)
                                 WireRadius, 1, 1)
                  # .. Second Dipole along Z ..
                  WireTag += 1
                  add_wire(nec, WireTag, NumSegments, 
                                 0.0,  gap, -length, # Wire Begin (X1, Y1, Z1)
                                 0.0,  gap,  length, # Wire End   (X2, Y2, Z2)
                                 WireRadius, 1, 1)
    else:
                print("Error orientation should be x,y,z")
                exit(0)  
    # .. Geometry end (GE card) ..
    necpp.nec_geometry_complete(nec, 0)
    # .. Feeding ater the central segment .. main along 0
    #necpp.nec_ex_card(nec, 1, 1, CentralSegment, 0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    #necpp.nec_ex_card(nec, 1, 2, CentralSegment, 0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0)  
    necpp.nec_ex_card(nec, 1, 1, CentralSegment, 0, EX1_real, EX1_imag, 0.0, 0.0, 0.0, 0.0)
    necpp.nec_ex_card(nec, 1, 2, CentralSegment, 0, EX2_real, EX2_imag, 0.0, 0.0, 0.0, 0.0)  
    return necpp, nec
# .. Half wavelength dipole geometry ..
def HalfWavelengthDipole(freq, Orientation):
    # .. Reset the geometry .. 
    wires.clear()
    wavelength = 3e8/(freq)
    length = wavelength/4 - 0.0035
    # .. 1. Creation of a new NEC engine istance ..
    nec = necpp.nec_create()
    # .. Estimate the segment number and makes it even ..
    NumSegments = int(math.ceil(100*length/wavelength))
    if((NumSegments % 2) == 0):
             NumSegments +=1
    CentralSegment = int(NumSegments/2)+1
    # .. Antenna Definition (GW = Geometry Wire) ..
    # .. Wire definition: tag_wire, segment, x1, y1, z1, x2, y2, z2, radius ..
    WireTag = 1
    WireRadius = 0.001 # .. 1 mm ..
    #
    if(Orientation == 'x' or Orientation == 'X'):
            add_wire(nec, WireTag, NumSegments, 
            -length, 0.0, 0.0,  # Wire Begin (X1, Y1, Z1)
            length, 0.0, 0.0,   # Wire End   (X2, Y2, Z2)
            WireRadius, 1, 1)
    elif(Orientation == 'y' or Orientation == 'Y'):  
            add_wire(nec, WireTag, NumSegments, 
            0.0, -length, 0.0,  # Wire Begin (X1, Y1, Z1)
            0.0, length, 0.0,   # Wire End   (X2, Y2, Z2)
            WireRadius, 1, 1)
    elif(Orientation == 'z' or Orientation == 'Z'):  
            add_wire(nec, WireTag, NumSegments, 
            0.0, 0.0, -length,   # Wire Begin (X1, Y1, Z1)
            0.0, 0.0, length,    # Wire End   (X2, Y2, Z2)
            WireRadius, 1, 1)
    else:
            print("Error orientation should be x,y,z")
            exit(0)  
    # .. Geometry end (GE card) ..
    necpp.nec_geometry_complete(nec, 0)
    # .. Feeding after the central segment ..
    necpp.nec_ex_card(nec, 0, WireTag, CentralSegment, 0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)  
    return necpp, nec
# .. Create a square loop antenna geometry ..
def SquareLoopAntenna(freq, SquareSide,Cp,Cs,PlaneOrientation):
    # .. Reset the geometry .. 
    wires.clear()
    scale = 200
    wavelength = 3e8/(freq)
    # .. 1. Creation of a new NEC engine istance ..
    nec = necpp.nec_create()
    # .. Estimate the segment number and makes it even ..
    NumSegments = int(math.ceil(scale*SquareSide/wavelength)) 
    if((NumSegments % 2) == 0):
             NumSegments +=1
    CentralSegment = int(NumSegments/2)+1
    # .. Antenna Definition (GW = Geometry Wire) ..
    # .. Wire definition: tag_wire, segment, x1, y1, z1, x2, y2, z2, radius ..
    WireTag = 1
    WireRadius = 0.002 # .. 2 mm ..
    # .. Estimates the L matching network .. 
    omega = 2 * math.pi * freq
    # .. Cs remove the serie inductance, Cp increrase the shunt resistance to 50 Ohms and convert them into supsceptances ..
    Bs = omega * (Cs * 1e-12)
    Bp = omega * (Cp * 1e-12)
    # .. Estimation of the Ammettance Matrix Y for the L configuration ..
    # .. Real part (Conductance) è 0 (ideal lossless components) ..
    y11_r = 0.0
    y12_r = 0.0
    y22_r = 0.0
    # .. Imaginary Part (Supscetance) for the L network (Cp on generator, Cs toward loop) ..
    y11_i = Bp + Bs
    y12_i = -Bs
    y22_i = Bs
    if(PlaneOrientation == 'x' or PlaneOrientation == 'X'):
            # .. Square Geometry Definitipon (3  internal sides  + 1 splitted side) ..
            # .. Sides 1, 2, 3 ..
            add_wire(nec, 1, NumSegments, -SquareSide/2, -SquareSide/2, 0, -SquareSide/2, SquareSide/2, 0, WireRadius, 1, 1)
            add_wire(nec, 2, NumSegments, -SquareSide/2, SquareSide/2, 0, SquareSide/2, SquareSide/2, 0,   WireRadius, 1, 1)
            add_wire(nec, 3, NumSegments, SquareSide/2, SquareSide/2, 0, SquareSide/2, -SquareSide/2, 0,   WireRadius, 1, 1)
            # .. Bottom splitted side: isolated central Wire (Wire 5) ..
            add_wire(nec, 4, 4, SquareSide/2, -SquareSide/2, 0, SquareSide/6, -SquareSide/2, 0,   WireRadius, 1, 1)
            add_wire(nec, 5, 1, SquareSide/6, -SquareSide/2, 0, -SquareSide/6, -SquareSide/2, 0,  WireRadius, 1, 1) # .. Loop Connection (Port 2)
            add_wire(nec, 6, 4, -SquareSide/6, -SquareSide/2, 0, -SquareSide/2, -SquareSide/2, 0, WireRadius, 1, 1)
            # .. Wire 100: Isolated virtual segment the source is applied here (Port 1)
            #add_wire(nec, 10000, 1, 0.5, 0.5, 0.5, 0.5, 0.5, 0.051, WireRadius, 1, 1)  
            add_wire(nec, 10000, 1, 10.0, 10.0, 10.0, 10.0, 10.0, 10.002, WireRadius, 1, 1)  
    elif(PlaneOrientation == 'y' or PlaneOrientation == 'Y'):  
            # .. Sides 1, 2, 3 ..
            add_wire(nec, 1, NumSegments, -SquareSide/2, -SquareSide/2, 0, SquareSide/2, -SquareSide/2, 0, WireRadius, 1, 1)
            add_wire(nec, 2, NumSegments, SquareSide/2, -SquareSide/2, 0, SquareSide/2, SquareSide/2, 0,   WireRadius, 1, 1)
            add_wire(nec, 3, NumSegments, SquareSide/2, SquareSide/2, 0, -SquareSide/2, +SquareSide/2, 0,   WireRadius, 1, 1)
            # .. Bottom splitted side: isolated central Wire (Wire 5) ..
            add_wire(nec, 4, 4, -SquareSide/2, SquareSide/2, 0, -SquareSide/2, SquareSide/6, 0,   WireRadius, 1, 1)
            add_wire(nec, 5, 1, -SquareSide/2, SquareSide/6, 0, -SquareSide/2, -SquareSide/6, 0,  WireRadius, 1, 1) # .. Loop Connection (Port 2)
            add_wire(nec, 6, 4, -SquareSide/2, -SquareSide/6, 0,-SquareSide/2, -SquareSide/2, 0, WireRadius, 1, 1)
            # .. Wire 100: Isolated virtual segment the source is applied here (Port 1)
            #add_wire(nec, 10000, 1, 0.5, 0.5, 0.5, 0.5, 0.5, 0.051, WireRadius, 1, 1)    
            add_wire(nec, 10000, 1, 10.0, 10.0, 10.0, 10.0, 10.0, 10.002, WireRadius, 1, 1)
    elif(PlaneOrientation == 'z' or PlaneOrientation == 'Z'):
            # .. Sides 1, 2, 3 ..
            add_wire(nec, 1, NumSegments, -SquareSide/2, 0, -SquareSide/2, -SquareSide/2, 0, SquareSide/2,  WireRadius, 1, 1)
            add_wire(nec, 2, NumSegments, -SquareSide/2, 0, SquareSide/2,  SquareSide/2, 0, SquareSide/2,    WireRadius, 1, 1)
            add_wire(nec, 3, NumSegments, SquareSide/2, 0, SquareSide/2,  SquareSide/2, 0, -SquareSide/2,    WireRadius, 1, 1)
            # .. Bottom splitted side: isolated central Wire (Wire 5) ..
            add_wire(nec, 4, 4, SquareSide/2, 0, -SquareSide/2,  SquareSide/6, 0, -SquareSide/2,    WireRadius, 1, 1)
            add_wire(nec, 5, 1, SquareSide/6, 0, -SquareSide/2,  -SquareSide/6, 0, -SquareSide/2,   WireRadius, 1, 1) # .. Loop Connection (Port 2)
            add_wire(nec, 6, 4, -SquareSide/6,0, -SquareSide/2,  -SquareSide/2, 0, -SquareSide/2,  WireRadius, 1, 1)
            # .. Wire 100: Isolated virtual segment the source is applied here (Port 1)
            #add_wire(nec, 10000, 1, 0.5, 0.5, 0.5, 0.5, 0.5, 0.051, WireRadius, 1, 1) 

            add_wire(nec, 10000, 1, 10.0, 10.0, 10.0, 10.0, 10.0, 10.002, 1e-5, 1, 1)
    else:
            print("Error orientation should be x,y,z")
            exit(0)  
    # .. Add loss in the wires ..        
    for tag in range(1, 7):
            necpp.nec_ld_card(nec, 5, tag, 0, 0, 5.8e7, 0.0, 0.0)        
    # .. Geometry end (GE card) ..
    necpp.nec_geometry_complete(nec, 0)
    # .. Control cards definitions ..
    # .. Free space (No Ground) ..
    necpp.nec_gn_card(nec, -1, 0, 0, 0, 0, 0, 0, 0)
    # .. Working frequency Definition ..
    necpp.nec_fr_card(nec, 0, 1, freq/MHz, 0)
    # .. Matching Network Applications ..
    # .. Porta 1 (Wire 100, seg 1) connection to Port 2 (Wire 5, seg 1) with estimated Y matrix ..
    necpp.nec_nt_card(nec, 10000, 1, 5, 1, y11_r, y11_i, y12_r, y12_i, y22_r, y22_i)
    # Generatore di tensione (EX) applicato sul segmento d'ingresso virtuale (Wire 100)
    necpp.nec_ex_card(nec, 0, 10000, 1, 0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    return necpp,nec
# .. L network optimization for the square loop ..
def estimates_square_loop_swr(freq, SquareSide, PlaneOrientation, componenti):
  Cp_pf, Cs_pf = componenti
  # .. Geometry creation ..
  necpp, nec = SquareLoopAntenna(
      freq, SquareSide, Cp_pf, Cs_pf, PlaneOrientation
  )
  z_real, z_imag = AntennaImpedance(necpp, nec, freq)
  # .. SWR estimation ..
  z = complex(z_real, z_imag)
  z0 = 50.0
  swr = SWR(z, z0)
  return swr  
#
# .. The following funcions are used to simulate log periodic dipoles antenna ..
#
# .. Defines boom length and antenna frequency band ..
def BoomLength(MinFreq,MaxFreq,FactorK,ElevationAngle):
    # .. Defines the ratio between Max and Min frequency ..
    BP = MaxFreq/MinFreq
    print("BP: ",BP)
    # .. Defines the Passband frequency range ..
    BS = FactorK*BP
    print("BS = {}".format(BS))
    ElevationAngleRad =  math.radians(ElevationAngle)
    CotgAlpha = (math.cos(ElevationAngleRad)/math.sin(ElevationAngleRad))
    print("CotAlpha: ",CotgAlpha)
    # .. Boom Length definition ..
    LambdaMin = C0/MinFreq
    PoleLength = round((1-(1/BS))*CotgAlpha*0.25*LambdaMin,2)
    print("BoomLength = {}".format(PoleLength))
    return BS, PoleLength
# .. Defines the dipoles length and spacing  ..
def DipoleLengthSpacing(MinFreq,BoomLength,Tau,ElevationAngle):
    LambdaMin = C0/MinFreq
    DipoleLength =  []
    DipoleSpacing = []
    TotalLength = 0.0
    # .. Calculate the cot(ElevationAngle) ..
    ElevationAngleRad =  math.radians(ElevationAngle)
    CotgAlpha = (math.cos(ElevationAngleRad)/math.sin(ElevationAngleRad))
    # .. Calculate the length of the first dipole ..
    DipoleLength.append(LambdaMin*0.25*Tau)
    I_X_FOR = 1
    DipoleNumber = 1
    while(BoomLength > TotalLength):
         DipoleLength.append(DipoleLength[I_X_FOR-1]*Tau)
         DummySpacing = (DipoleLength[I_X_FOR-1]-DipoleLength[I_X_FOR])*CotgAlpha
         TotalLength += DummySpacing
         DipoleSpacing.append(DummySpacing)
         I_X_FOR+=1
         if(BoomLength < TotalLength):
             break
         else:
             DipoleNumber+=1
    return DipoleNumber,DipoleLength,DipoleSpacing
# .. Analytical definition of the TAU parameter .. 
def TauToInclination(Json_Filename,InclinationAngle,Tau):
    KValFile = open(Json_Filename, 'r')
    KValues = json.load(KValFile)
    KValFile.close()
    K = KValues['{}'.format(InclinationAngle)]\
                   ['{}'.format(Tau)] # .. set K the correct value to the inclination angle ..
     # .. Set dictionary to None in order to save memory ..
    KValues = None
    print("K = {}".format(K))
    return K
# .. Correct the length and radius of each segment try to follows the Necpp rules ..
def AdjustSegmentsLengthAndradius(Length,Freq):
    SegmentsNumber=1
    Lambda= C0/Freq
    SegmentLength = Length/SegmentsNumber
    while(SegmentLength>(Lambda/20)):
        SegmentsNumber += 1
        SegmentLength = Length/SegmentsNumber
    #WireRadius = Lambda/200
    WireRadius = Lambda/400 # .. Suggerito da AI ..
    # .. The segment number refers to a half dipole so you must multiply by 2 ..
    return (2*SegmentsNumber),WireRadius
# .. Design the log periodic dipole antenna geometry ..
def LogPeriodicDipoleAntenna(MinFreq, MaxFreq, BoomZ, StubLen, StubZ, Alpha,Tau, Orientation):
    wires.clear()
    # .. Estimates the maximum and minimum wavelength ..
    cotg = 1.0 / math.tan(math.radians(Alpha))
    LambdaMin_f = C0 / MinFreq
    LambdaMax_f = C0 / MaxFreq
    
    L_start = (LambdaMin_f * 0.25) * 1.02
    L_stop = (LambdaMax_f * 0.25) * 0.92
    
    DipoleLength = [L_start]
    DipoleSpacing = []
    while DipoleLength[-1] > L_stop:
        nxt = DipoleLength[-1] * Tau
        DipoleSpacing.append((DipoleLength[-1] - nxt) * cotg)
        DipoleLength.append(nxt)
   #
    R = round(LambdaMax_f / 300.0, 5)
    Segments = []
    for L in DipoleLength:
        n_seg = max(5, int(math.ceil((2.0 * L) / (LambdaMax_f / 20.0))))
        if (n_seg % 2) == 0:
            n_seg += 1
        Segments.append(n_seg)
    n_dip = len(DipoleLength)
    primo_seg, *_ = Segments
    centro_primo = int(primo_seg / 2) + 1
    ultimo_centro = int(Segments[-1] / 2) + 1
    # .. Let start to create the Necpp geometry ..
    nec = necpp.nec_create()
    z_pos = 0.0
    for i, L in enumerate(DipoleLength):
        if i > 0:
            z_pos += DipoleSpacing[i - 1]
        Lh = round(L, 5)            
        Zp = round(z_pos, 5)
        # .. Boom along Z axis ..
        if(Orientation == 'z' or Orientation == 'Z'):
            add_wire(nec, i + 1, Segments[i], -Lh, 0.0, Zp, Lh, 0.0, Zp, R, 1.0, 1.0)
        # .. Boom along X axis ..
        elif(Orientation == 'x' or Orientation == 'X'):
            add_wire(nec, i + 1, Segments[i], Zp, -Lh, 0.0, Zp, Lh, Zp, 0.0, R, 1.0, 1.0)
        # .. Boom along Y axis ..
        elif(Orientation == 'y' or Orientation == 'Y'):
            add_wire(nec, i + 1, Segments[i], Zp, -Lh, 0.0, Zp,  Lh, 0.0, R, 1.0, 1.0)
    # .. Termination stub wire (far away and with segments > 10*R)
    use_stub = StubLen > 0.003        
    stub_tag = n_dip + 1
    if use_stub:
         if(Orientation == 'z' or Orientation == 'Z'):
            add_wire(nec, stub_tag, 3, -0.015, 0.0, -StubLen, 0.015, 0.0, -StubLen, R, 1.0, 1.0)
         elif(Orientation == 'x' or Orientation == 'X'):
            add_wire(nec, stub_tag, 3,  -0.015,-StubLen, 0.0, 0.015,-StubLen, 0.0, R, 1.0, 1.0)
         elif(Orientation == 'y' or Orientation == 'Y'):
            add_wire(nec, stub_tag, 3,  -StubLen, -0.015, 0.0, -StubLen, 0.015, 0.0, R, 1.0, 1.0)
    # .. Close the Necpp geometry ..
    necpp.nec_geometry_complete(nec, 0)
    # .. Generates the BOOM lines ..
    for i in range(n_dip - 1):
            c1 = int(Segments[i] / 2) + 1
            c2 = int(Segments[i + 1] / 2) + 1
            necpp.nec_tl_card(nec, i + 1, c1, i + 2, c2, -float(BoomZ), 0.0, 0.0, 0.0, 0.0, 0.0)   
    # .. Add the stub at the beginning of the last dipole ..
    if use_stub: 
            necpp.nec_tl_card(nec, 1, centro_primo, stub_tag, 2, float(StubZ), float(StubLen), 0.0, 0.0, 0.0, 0.0)
    
    necpp.nec_ex_card(nec, 0, n_dip, ultimo_centro, 0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    return necpp, nec, DipoleLength, DipoleSpacing
# .. The following funcion are used to optimize the stub of a lpda antenna ..
# .. Simulate the SWR and the antenna impedance for the optimization of the LPDA antenna ..
def Simulate_SWR_Za(necpp,nec,MinFreq, MaxFreq, n_freqs, BoomZ, StubLen, StubZ, Alpha, Tau, Orientation):
    # .. Defines the range for each frequency step for the SWR, and Antenna Impedance .. 
    freqs_mhz = np.linspace(MinFreq / 1e6, MaxFreq / 1e6, n_freqs)
    swr_values = []
    z_values = []
    for f_mhz in freqs_mhz:
            necpp.nec_fr_card(nec, 0, 1, float(f_mhz), 0.0)
            necpp.nec_rp_card(nec, 0, 1, 1, 0, 5, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)  
            zr = necpp.nec_impedance_real(nec, 0)
            zi = necpp.nec_impedance_imag(nec, 0)
            z_in = complex(zr, zi)
            z_values.append(z_in)
            # .. Every step delete the Nec memory so you have to reconstruct the antenna geometry ..
            necpp.nec_delete(nec)
            gamma = min(abs((z_in - Z0) / (z_in + Z0)), 0.9999)
            swr_values.append((1.0 + gamma) / (1.0 - gamma))
            necpp,nec,_ ,_ = LogPeriodicDipoleAntenna(MinFreq, MaxFreq, BoomZ, StubLen, StubZ, Alpha,Tau, Orientation)
    return freqs_mhz, np.array(swr_values), np.array(z_values)
# .. Activate the optimizer ..
def optimize_swr(MinFreq, MaxFreq, NumFreq, Alpha, Tau, Z0):
    # .. Provides the initial values for BoomZ, StubLen, StubZ ..
    BoomZ = 80 
    LambdaMin_f = C0 / MinFreq
    StubLen= LambdaMin_f*0.125
    StubZ= 80
    Orientation = 'Z'
    necpp, nec, DipoleLength, DipoleSpacing =  LogPeriodicDipoleAntenna(MinFreq, MaxFreq, BoomZ, StubLen, StubZ, Alpha,Tau, Orientation)
    necpp.nec_delete(nec)  
    n_dip = len(DipoleLength)

    def cost_function(params):
        z_boom, stub_len, z_stub = params
        if not (55.0 <= z_boom <= 160.0) or not (0.0 <= stub_len <= LambdaMin_f * 0.5) or not (40.0 <= z_stub <= 200.0):
            return 999.0
        necpp, nec, DipoleLength, DipoleSpacing =  LogPeriodicDipoleAntenna(MinFreq, MaxFreq, BoomZ, StubLen, StubZ, Alpha,Tau, Orientation)
        _, swrs, _ = Simulate_SWR_Za(necpp,nec,MinFreq, MaxFreq, NumFreq, BoomZ, StubLen, StubZ, Alpha,Tau, Orientation)
        cost = float(np.max(swrs) + 0.4 * np.mean(swrs))
        print(f"Z_boom={z_boom:5.1f}Ω | Stub={stub_len*100:5.2f}cm ({z_stub:5.1f}Ω) -> SWR Max: {np.max(swrs):.2f} | Medio: {np.mean(swrs):.2f}")
        return cost

    x0 = [55.0, LambdaMin_f * 0.125, 80.0] # .. Optimization initialization ..
    res = minimize(cost_function, x0, method='Nelder-Mead', options={'maxiter': 50, 'xatol': 1e-2, 'fatol': 1e-2})
    #
    opt_z_boom, opt_stub_len, opt_z_stub = res.x
    necpp, nec, DipoleLength, DipoleSpacing =  LogPeriodicDipoleAntenna(MinFreq, MaxFreq, opt_z_boom, opt_stub_len, opt_z_stub, Alpha,Tau, Orientation)
    freqs, final_swrs, final_z = Simulate_SWR_Za(necpp,nec,MinFreq, MaxFreq, NumFreq, opt_z_boom, opt_stub_len, opt_z_stub, Alpha,Tau, Orientation)
    #
    print("\n... OPTIMIZATION DONE ...")
    print(f"Optimal Boom Impedance : {opt_z_boom:.2f} [Ohm]")
    print(f"Optimal Stub length : {opt_stub_len*100:.2f} [cm]")
    print(f"Impedenza Stub ottimale: {opt_z_stub:.2f} [Ohm]")
    print(f"Final SWR  -> Min: {np.min(final_swrs):.2f} | Mean: {np.mean(final_swrs):.2f} | Max: {np.max(final_swrs):.2f}")

    print("\n LPDA geometrical parameters (from long to short dipole):")
    z_pos = 0.0
    for idx in range(n_dip):
        if idx > 0:
            z_pos += DipoleSpacing[idx - 1]
        print(f"Dipolo {idx+1:2d}: Z = {z_pos*100:6.2f} cm | Lunghezza totale (2L) = {DipoleLength[idx]*200:6.2f} cm")

    return res.x, freqs, final_swrs
#
# .. These functions create a linear Array of Dipoles and steer the beam ..
#
def HalfWavelengthDipoleArray(freq, num_elements, spacing, dipole_orientation='z', array_axis='x'):
    # .. Reset the antenna geometry .. 
    wires.clear()
    
    wavelength = 3e8 / freq
    length = wavelength / 4.0 - 0.0035
    wire_radius = 0.001  # 1 mm
    
    # .. Creation of a new NEC engine istance ..
    nec = necpp.nec_create()
    
    # .. Estimate the segment number and makes it even ..
    num_segments = int(math.ceil(100 * length / wavelength))
    if (num_segments % 2) == 0:
        num_segments += 1
    central_segment = int(num_segments / 2) + 1
    
    # .. Antenna Definition (GW = Geometry Wire) ..
    for i in range(num_elements):
        wire_tag = i + 1
        
        # .. Offset estimation along array axis (the mechanical boresight is in the middle)
        offset = (i - (num_elements - 1) / 2.0) * spacing
        dx = offset if array_axis.lower() == 'x' else 0.0
        dy = offset if array_axis.lower() == 'y' else 0.0
        dz = offset if array_axis.lower() == 'z' else 0.0
        
        orient = dipole_orientation.lower()
        if orient == 'x':
            add_wire(nec, wire_tag, num_segments,
                     -length + dx, dy, dz,
                      length + dx, dy, dz,
                     wire_radius, 1, 1)
        elif orient == 'y':
            add_wire(nec, wire_tag, num_segments,
                     dx, -length + dy, dz,
                     dx,  length + dy, dz,
                     wire_radius, 1, 1)
        elif orient == 'z':
            add_wire(nec, wire_tag, num_segments,
                     dx, dy, -length + dz,
                     dx, dy,  length + dz,
                     wire_radius, 1, 1)
        else:
            raise ValueError("The alignment shouild be 'x', 'y' o 'z'")
    # .. Close the nec geometry ..
    necpp.nec_geometry_complete(nec, 0) 
    return necpp, nec, central_segment
# .. This function is used to steer the main beam toward a specific direction ..
def SteerArrayDipoleMainBeam(necpp, nec, freq, num_elements, spacing, central_segment, target_angle_deg, amplitudes=None):
    # Apply phased excitations to the dipoles to steer the main beam toward target_angle_deg.
    # • target_angle_deg: angle in degrees relative to the broadside direction (0° = perpendicular to the array).
    # • amplitudes: optional list of amplitudes (taper) for each element; default = uniform 1.0.
    wavelength = 3e8 / freq
    k = 2.0 * math.pi / wavelength
    theta_rad = math.radians(target_angle_deg)
    # .. Progressive phase shift between two adiacent elemetns ..
    progressive_phase = -k * spacing * math.sin(theta_rad)
    
    if amplitudes is None:
        amplitudes = [1.0] * num_elements
        
    for i in range(num_elements):
        wire_tag = i + 1
        phase = i * progressive_phase
        amp = amplitudes[i]      
        v_real = amp * math.cos(phase)
        v_imag = amp * math.sin(phase)  
        # .. Applys the voltage source with respect to the central segment ..
        necpp.nec_ex_card(nec, 0, wire_tag, central_segment, 0, v_real, v_imag, 0.0, 0.0, 0.0, 0.0)
# .. This function estimates the beam direction of the main beam ..
def ComputeArrayRadiationPattern(necpp, nec, freq, scan_plane='azimuth', fixed_angle_deg=90.0, step_deg=1.0):    
    # .. Computes the radiation pattern and extracts the maximum gain and main beam direction. ..
    # .. scan_plane:
    # .. • azimuth: fixes theta = fixed_angle_deg (e.g., 90° = XY plane) and scans phi from 0° to 360°.
    # .. • elevation: fixes phi = fixed_angle_deg (e.g., 0° = XZ plane) and scans theta from -90° to 90°.
    # .. The frequency must be in MHz ..
    freq_mhz = freq / 1e6
    necpp.nec_fr_card(nec, 0, 1, freq_mhz, 0.0)
    #
    if scan_plane == 'azimuth':
        n_theta = 1
        n_phi = int(360.0 / step_deg) + 1
        theta_start = fixed_angle_deg
        phi_start = 0.0
        d_theta = 0.0
        d_phi = step_deg
    elif scan_plane == 'elevation':
        n_theta = int(180.0 / step_deg) + 1
        n_phi = 1
        theta_start = -90.0
        phi_start = fixed_angle_deg
        d_theta = step_deg
        d_phi = 0.0
    else:
        raise ValueError("scan_plane must be 'azimuth' or 'elevation'")
    # .. Far-Field simulation with (RP card) ..
    # .. calc_mode=0 (free space), output_format=0 (major/minor axis), normalization=0 (none), D=0 (total gain) ..
    necpp.nec_rp_card(nec, 0, n_theta, n_phi, 0, 0, 0, 0,
                      theta_start, phi_start, d_theta, d_phi, 0.0, 0.0)
    # .. Gain estraction (dBi) from the results (index 0 = first frequecy) ..
    gains_db = []
    angles = []
    
    if scan_plane == 'azimuth':
        for j in range(n_phi):
            g = necpp.nec_gain(nec, 0, 0, j)
            gains_db.append(g)
            angles.append(phi_start + j * d_phi)
    else:
        for i in range(n_theta):
            g = necpp.nec_gain(nec, 0, i, 0)
            gains_db.append(g)
            angles.append(theta_start + i * d_theta)
            
    gains_db = np.array(gains_db)
    angles = np.array(angles)   
    # .. Search for the maximum peak ..
    max_idx = int(np.argmax(gains_db))
    max_gain_dbi = gains_db[max_idx]
    peak_angle_nec = angles[max_idx]
    # .. Clear NEC memory at the end of the estimation ..
    necpp.nec_delete(nec)
   
    return angles, gains_db, max_gain_dbi, peak_angle_nec
# .. This function creates a dipole arrays with reflectors .. 
def HalfWavelengthDipoleArrayWithReflector(freq, num_elements, spacing, add_reflector=True):


    # .. Creates an array of dipols along Z and aligned along X ..
    # .. A reflective plane is placed behind the array (at Y = -lambda/4) to obtain a directive beam toward +Y ..
    wires.clear()  
    wavelength = 3e8 / freq
    length = wavelength / 4.0 - 0.0035
    wire_radius = 0.001  # 1 mm  
    nec = necpp.nec_create() 
    # .. Defines the active elements segments ..
    num_segments = int(math.ceil(100 * length / wavelength))
    if (num_segments % 2) == 0:
        num_segments += 1
    central_segment = int(num_segments / 2) + 1
    
    # .. Create the array active elements (from Tag 1 to num_elements) ..
    for i in range(num_elements):
        wire_tag = i + 1
        dx = (i - (num_elements - 1) / 2.0) * spacing
        add_wire(nec, wire_tag, num_segments,
                 dx, 0.0, -length,
                 dx, 0.0,  length,
                 wire_radius, 1, 1)             
    # .. Defines the passive reflectors (No feeding) ..
    if add_reflector:
        ref_y = -wavelength / 4.0  # .. Reflectors optimal distance lambda/4 beyond the array
        # .. The reflectors dimensions should be a little bit alrger with respect to the active elements ..
        array_width = (num_elements - 1) * spacing
        ref_half_w = (array_width / 2.0) + (wavelength / 2.0)
        ref_half_h = length + (wavelength / 4.0)
        
        # Numero di fili verticali del riflettore (spaziati di circa lambda/10)
        wire_step = wavelength / 10.0
        num_ref_wires = int(math.ceil((2 * ref_half_w) / wire_step)) + 1
        ref_segments = int(math.ceil(100 * ref_half_h / wavelength))
        if (ref_segments % 2) == 0:
            ref_segments += 1
            
        current_tag = num_elements + 1
        for k in range(num_ref_wires):
            rx = -ref_half_w + k * (2 * ref_half_w / (num_ref_wires - 1))
            add_wire(nec, current_tag, ref_segments,
                     rx, ref_y, -ref_half_h,
                     rx, ref_y,  ref_half_h,
                     wire_radius, 1, 1)
            current_tag += 1

    # .. Geometry end ..
    necpp.nec_geometry_complete(nec, 0)
    
    return necpp, nec, central_segment
#
# .. The following routines are for thre YagiUda antenna
#
# .. Design a Yagi-Uda array ..
def YagiUdaArray(freq, lengths_m, spacings_m, wire_radius=0.008, 
                 dipole_orientation='z', boom_axis='x', match_type='none',
                 # .. Hairpin Parameters ..
                 hairpin_z0=300.0, hairpin_len_m=0.08,
                 # .. Gamma Match Parameters ..
                 gamma_len_m=0.45, gamma_spacing_m=0.08, gamma_radius=0.005, gamma_cap_pf=75.0):
    wires.clear()
    # .. match_type: 'none', 'hairpin', 'gamma' (physical model complete with junctions on the boundaries) ..
    wavelength = 3e8 / freq
    match_type = match_type.lower()
    #
    if match_type not in ['none', 'hairpin', 'gamma']:
        raise ValueError("match_type must be 'none', 'hairpin' or 'gamma'")
    if len(spacings_m) != (len(lengths_m) - 1):
        raise ValueError("Number of spacings must be (elements number - 1)")
    if dipole_orientation.lower() == boom_axis.lower():
        raise ValueError("Boom axis and dipole orientation must be orthogonal.")
    #
    nec = necpp.nec_create()
    # .. Positions along boom (in meters) ..
    positions = [0.0]
    for sp in spacings_m:
        positions.append(positions[-1] + sp)
    center_offset = positions[-1] / 2.0
    positions = [p - center_offset for p in positions]

    driven_tag = 2
    driven_central_segment = None

    gamma_feed_tag = len(lengths_m) + 3
    gamma_rod_tag = len(lengths_m) + 4
    gamma_short_tag = len(lengths_m) + 5

    # .. Geometry creation (Cards GW) ..
    for i, total_len in enumerate(lengths_m):
        wire_tag = i + 1
        half_length = total_len / 2.0
        pos = positions[i]
        dx = pos if boom_axis.lower() == 'x' else 0.0
        dy = pos if boom_axis.lower() == 'y' else 0.0
        dz = pos if boom_axis.lower() == 'z' else 0.0

        # .. Active element with Gamma Match ..
        if wire_tag == driven_tag and match_type == 'gamma':
            seg_len = wavelength / 120.0
            n_bot = max(2, int(round(half_length / seg_len)))
            n_mid = max(1, int(round(gamma_len_m / seg_len)))
            n_top = max(2, int(round((half_length - gamma_len_m) / seg_len)))
            actual_gamma_len = n_mid * seg_len

            def _pt(offset_along_dipole, offset_along_boom=0.0):
                px, py, pz = dx, dy, dz
                if boom_axis.lower() == 'x':
                    px += offset_along_boom
                elif boom_axis.lower() == 'y':
                    py += offset_along_boom
                elif boom_axis.lower() == 'z':
                    pz += offset_along_boom

                if dipole_orientation.lower() == 'z':
                    pz += offset_along_dipole
                elif dipole_orientation.lower() == 'y':
                    py += offset_along_dipole
                elif dipole_orientation.lower() == 'x':
                    px += offset_along_dipole
                return px, py, pz

            p_bot = _pt(-half_length)
            p_cen = _pt(0.0)
            p_tap = _pt(actual_gamma_len)
            p_top = _pt(half_length)

            # .. Radiator segments (exact junctions at p_cen and p_tap) ..
            add_wire(nec, wire_tag, n_bot, *p_bot, *p_cen, wire_radius, 1.0, 1.0)
            add_wire(nec, len(lengths_m) + 1, n_mid, *p_cen, *p_tap, wire_radius, 1.0, 1.0)
            add_wire(nec, len(lengths_m) + 2, n_top, *p_tap, *p_top, wire_radius, 1.0, 1.0)

            # .. Physical structure of Gamma Match (scale-invariant jumper segmentation) ..
            n_jump = 3
            safe_spacing = max(gamma_spacing_m, n_jump * 5.0 * gamma_radius)
            g_base = _pt(0.0, safe_spacing)
            g_tip = _pt(actual_gamma_len, safe_spacing)

            # .. Feed (3 segs), Gamma Rod (n_mid segs), Shorting bar (3 segs) ..
            add_wire(nec, gamma_feed_tag, n_jump, *p_cen, *g_base, gamma_radius, 1.0, 1.0)
            add_wire(nec, gamma_rod_tag, n_mid, *g_base, *g_tip, gamma_radius, 1.0, 1.0)
            add_wire(nec, gamma_short_tag, n_jump, *g_tip, *p_tap, gamma_radius, 1.0, 1.0)
            continue

        # .. Set all the other elements ..
        num_segments = int(math.ceil(60 * total_len / wavelength))
        if (num_segments % 2) == 0:
            num_segments += 1
        if wire_tag == driven_tag:
            driven_central_segment = (num_segments // 2) + 1

        x1, y1, z1 = dx, dy, dz
        x2, y2, z2 = dx, dy, dz

        if dipole_orientation.lower() == 'z':
            z1 -= half_length
            z2 += half_length
        elif dipole_orientation.lower() == 'y':
            y1 -= half_length
            y2 += half_length
        elif dipole_orientation.lower() == 'x':
            x1 -= half_length
            x2 += half_length

        add_wire(nec, wire_tag, num_segments, x1, y1, z1, x2, y2, z2, wire_radius, 1.0, 1.0)

    # .. Close the geometry (GE card - 0 = free space) ..
    necpp.nec_geometry_complete(nec, 0)

    # .. Apply the power source ..
    if match_type == 'none':
        necpp.nec_ex_card(nec, 0, driven_tag, driven_central_segment, 0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    elif match_type == 'hairpin':
        # .. Excitation in the center of active dipole ..
        necpp.nec_ex_card(nec, 0, driven_tag, driven_central_segment, 0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        # .. Exact calculation of parallel impedance (Z_ant // j*X_stub) via NEC2 NT card ..
        beta = (2.0 * math.pi) / wavelength
        x_stub = hairpin_z0 * math.tan(beta * hairpin_len_m)
        b_stub = -1.0 / x_stub  # Parallel susceptance
        # .. NT card: shunt admittance on port 1 (tag2=driven_tag, seg2=driven_central_segment) ..
        necpp.nec_nt_card(nec, driven_tag, driven_central_segment,
                          driven_tag, driven_central_segment,
                          0.0, b_stub, 0.0, 0.0, 0.0, 0.0)

    elif match_type == 'gamma':
        # .. Series capacitor and excitation on central segment (seg 2 of 3) of feed jumper ..
        cap_farads = gamma_cap_pf * 1e-12
        necpp.nec_ld_card(nec, 0, gamma_feed_tag, 2, 2, 0.0, 0.0, cap_farads)
        necpp.nec_ex_card(nec, 0, gamma_feed_tag, 2, 0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    # .. Set the frequency card in MHz ..
    necpp.nec_fr_card(nec, 0, 1, freq / 1e6, 0)

    if match_type == 'gamma':
        return necpp, nec, gamma_feed_tag, 2
    else:
        return necpp, nec, driven_tag, driven_central_segment
# .. Calculate the exact length of the Hairpin transformer ..
def calc_hairpin_driven_length(freq, current_driven_len_m, r_ant, x_ant, 
                               wire_radius=0.0015, z0_target=50.0, hairpin_z0=300.0):
    # .. Automatically calculates the new length of the shortened driven element and the Hairpin stub length to achieve SWR = 1.00 at any frequency ..

    # .. Args: ..
    # ..    freq (float): Frequency in Hz..
    # ..    current_driven_len_m (float): Current length of the resonant driven element (meters)..
    # ..    r_ant (float): Native resistance measured with the current driven element (Ohms)..
    # ..    x_ant (float): Native reactance measured with the current driven element (Ohms)..
    # ..    wire_radius (float): Conductor radius of the driven element (meters)..
    # .. Returns:
    # ..    tuple[float, float, float]: A tuple containing: ..
    # ..         - new_driven_len_m (float): Exact length of the shortened driven element (meters)..
    # ..        - hairpin_len_m (float): Length of the shorted two-wire stub (meters)..
    # ..        - x_target (float): Calculated ideal capacitive reactance (Ohms)..


    if r_ant <= 0 or r_ant >= z0_target:
        raise ValueError(f"r_ant ({r_ant} Ohm) must be between 0 and {z0_target} Ohm.")

    wavelength = 3e8 / freq
    beta = (2.0 * math.pi) / wavelength

    # .. Q factor and ideal capacitive reactance calculation (X_target < 0) ..
    # .. Note: shortening the dipole by ~3-4% slightly lowers R_ant (~6-7%): let's estimate it right away ..
    r_est = r_ant * 0.935
    q = math.sqrt((z0_target / r_est) - 1.0)
    x_target = -q * r_est
    # .. Reactive slope of the dipole dX/dL (Ohms per meter) as a function of the length-to-radius ratio ..
    z0_dipole = 120.0 * (math.log(current_driven_len_m / wire_radius) - 1.0)
    dx_dl = (math.pi * z0_dipole) / wavelength
    # .. Required reactance change (from current x_ant to negative x_target) ..
    delta_x = x_target - x_ant
    delta_len = delta_x / dx_dl  # .. It results negative (shortening) ..
    new_driven_len_m = current_driven_len_m + delta_len
    # .. Calculate the short stub length (X_stub = Z0 / Q) ..
    x_stub = z0_target / q
    hairpin_len_m = math.atan(x_stub / hairpin_z0) / beta
    #
    return round(new_driven_len_m, 4), round(hairpin_len_m, 4), round(x_target, 2)
# .. Calculate the exact parameters of the hairpin matching transformers ..
def calc_hairpin_match(freq, r_ant, x_ant=0.0, z0_target=50.0, hairpin_z0=300.0):
    # .. Calculates the Hairpin Match (shunt short-circuited stub) parameters..
    # .. Returns: .. 
    # .. - hairpin_len_m: physical length of the shorted stub (meters) ..
    # .. - x_dipole_target: capacitive reactance (< 0) that the radiator must have by shortening it .. 
    if r_ant <= 0 or r_ant >= z0_target:
        raise ValueError(f"Per l'Hairpin r_ant ({r_ant} Ohm) deve essere compresa tra 0 e {z0_target} Ohm.")
    wavelength = 3e8 / freq
    beta = (2.0 * math.pi) / wavelength
    # .. Q factor for the L network ..
    q = math.sqrt((z0_target / r_ant) - 1.0)
    # .. Ideal capacitive reactance that the shortened radiator must present ..
    x_dipole_target = -q * r_ant
    # .. Inductive reactance required by the shunt stub ..
    # .. If x_ant is already capacitive (negative), we calculate the exact stub to compensate for it ..
    if x_ant < -1.0:
        g_ant = r_ant / (r_ant**2 + x_ant**2)
        b_ant = -x_ant / (r_ant**2 + x_ant**2)
        b_req = math.sqrt(max(0.0, g_ant * ((1.0 / z0_target) - g_ant)))
        b_stub = b_req - b_ant
        x_stub = (1.0 / b_stub) if b_stub > 0 else (z0_target / q)
    else:
        x_stub = z0_target / q

   # .. Physical length of the short-circuited twin-lead stub: X = Z0 * tan(beta * L) ..
    hairpin_len_m = math.atan(x_stub / hairpin_z0) / beta

    return round(hairpin_len_m, 4), round(x_dipole_target, 2)
# .. Calculate the gamma match transformer ..
def calc_gamma_match(freq, r_ant, x_ant=0.0, z0_target=50.0,
                     rod_radius=None, driven_radius=0.002, spacing_m=None):
    # .. Calculates rod length and capacitor value synchronized with NEC2 (120 segs/wavelength) ..
    if r_ant <= 0 or r_ant >= z0_target:
        raise ValueError(f"r_ant ({r_ant} Ohm) must be between 0 and {z0_target} Ohm.")

    wavelength = 3e8 / freq
    omega = 2.0 * math.pi * freq
    beta = (2.0 * math.pi) / wavelength
    seg_len = wavelength / 120.0

    if rod_radius is None:
        rod_radius = driven_radius * 0.75
    if spacing_m is None:
        spacing_m = round(0.009 * wavelength, 4)

    eff_spacing = max(spacing_m, 15.0 * rod_radius)

    d, r1, r2 = eff_spacing, driven_radius, rod_radius
    arg1 = max(1.0001, (d**2 - r2**2 + r1**2) / (2.0 * d * r1))
    arg2 = max(1.0001, (d**2 + r2**2 - r1**2) / (2.0 * d * r2))
    k = math.acosh(arg1) / math.acosh(arg2)
    step_up = (1.0 + abs(k))**2

    arg_z0 = max(1.0001, (d**2 - r1**2 - r2**2) / (2.0 * r1 * r2))
    z0_gamma = 60.0 * math.acosh(arg_z0)

    r_eff = r_ant * step_up
    x_stub_req = math.sqrt(z0_target * (r_eff - z0_target)) if r_eff > z0_target else z0_target
    raw_len = math.atan(x_stub_req / z0_gamma) / beta

    # .. Round up to NEC2 node so R_in reaches >= 50 Ohm ..
    n_mid = max(1, math.ceil(raw_len / seg_len))
    actual_len = n_mid * seg_len

    # .. True NEC2 loop inductive reactance (rod + jumper) ..
    effective_loop_len = actual_len + eff_spacing
    x_gamma_ind = z0_gamma * math.tan(beta * effective_loop_len) + (x_ant * step_up)

    # .. Full NEC2 closed-loop inductive reactance (transmission line + jumper self-inductance) ..
    effective_loop_len = actual_len + eff_spacing
    x_gamma_ind = z0_gamma * math.tan(beta * effective_loop_len) + (x_ant * step_up)

    cap_pf = (1e12 / (omega * x_gamma_ind)) if x_gamma_ind > 0 else 100.0
    return round(actual_len, 4), round(cap_pf, 2)
# .. Analyse a Yagi-Uda array ..
def AnalyzeYagiResults(nec, freq_index=0, z0=50.0, num_phi=361):  
    # .. It estimates, ROS (SWR), maxgain and (F/B) ratio from a simulation done withnec_rp_card on horizontal plane (theta=90°, phi=0..360°) ..  
    # .. Function Parameters: ..
    # - nec: Istance NEC pointer
    # - freq_index: frequency index (default 0)
    # - z0: reference impedance  in Ohm (default 50.0)
    # - num_phi: numero di punti angolari phi simulati in nec_rp_card (default 361 per passo 1°) 
    # .. Antenna impedance and SWR estimation ..
    z_real = necpp.nec_impedance_real(nec, freq_index)
    z_imag = necpp.nec_impedance_imag(nec, freq_index)
    z_ant = complex(z_real, z_imag)

    gamma = abs((z_ant - z0) / (z_ant + z0))
    swr = (1.0 + gamma) / (1.0 - gamma) if gamma < 1.0 else float('inf')

    # .. Gain and FBR estimation ..
    # .. Boom aligned along +X: Front = phi 0° (index 0), Back = phi 180° (central index) ..
    gain_max = necpp.nec_gain_max(nec, freq_index)
    
    # .. Total Gain array (in dBi) ..
    gains = [necpp.nec_gain(nec, freq_index, 0, p) for p in range(num_phi)]
    
    gain_front = gains[0]                  # .. phi = 0° (+X) ..
    back_index = (num_phi - 1) // 2        # .. phi = 180° (-X) ..
    gain_back = gains[back_index]
    
    fb_ratio = gain_front - gain_back

    return {
        "z_real": z_real,
        "z_imag": z_imag,
        "swr": swr,
        "gain_max_dbi": gain_max,
        "gain_front_dbi": gain_front,
        "gain_back_dbi": gain_back,
        "fb_ratio_db": fb_ratio
    }
#
# .. The following routines are for Helical Antenna ..
#
# .. Defines a Helical Antenna ..
def AxialHelicalAntenna(
    freq,
    num_turns=10,
    circumference_wl=1.08,
    pitch_wl=0.25,
    gp_radius_wl=0.50,
    num_radials=26,
    wire_radius=0.001,
    right_hand=True
):
    wires.clear()
    wavelength = 3e8 / freq
    circumference = circumference_wl * wavelength
    helix_radius = circumference / (2.0 * math.pi)
    pitch = pitch_wl * wavelength
    gp_radius = gp_radius_wl * wavelength

    nec = necpp.nec_create()
    current_tag = 1

    # .. Ground plane ..
    # Il radiale sull'asse +X viene spezzato alla distanza helix_radius per collegare lo stub verticalmente
    segs_inner = max(2, int(round((helix_radius / wavelength) * 20)))
    add_wire(nec, current_tag, segs_inner, 0.0, 0.0, 0.0, helix_radius, 0.0, 0.0, wire_radius, 1, 1)
    current_tag += 1

    segs_outer = max(3, int(round(((gp_radius - helix_radius) / wavelength) * 20)))
    add_wire(nec, current_tag, segs_outer, helix_radius, 0.0, 0.0, gp_radius, 0.0, 0.0, wire_radius, 1, 1)
    current_tag += 1

    segs_radial = max(5, int(round(gp_radius_wl * 20)))
    for i in range(1, num_radials):
        angle = (2.0 * math.pi * i) / num_radials
        x_end = gp_radius * math.cos(angle)
        y_end = gp_radius * math.sin(angle)
        add_wire(nec, current_tag, segs_radial, 0.0, 0.0, 0.0, x_end, y_end, 0.0, wire_radius, 1, 1)
        current_tag += 1

    # .. Source vertical stub  (Heigh ~0.06 lambda to keep homogeneity with the helical segments) ..
    feed_height = 0.06 * wavelength
    feed_tag = current_tag
    add_wire(nec, feed_tag, 1, helix_radius, 0.0, 0.0, helix_radius, 0.0, feed_height, wire_radius, 1, 1)
    current_tag += 1
    # .. The Helical structure turns along Z axis (centered on the ground plane) ..
    segs_per_turn = 16
    total_steps = int(num_turns * segs_per_turn)
    hand_sign = 1.0 if right_hand else -1.0

    x_prev, y_prev, z_prev = helix_radius, 0.0, feed_height

    for step in range(1, total_steps + 1):
        t = step / segs_per_turn
        phi = hand_sign * 2.0 * math.pi * t
        x_curr = helix_radius * math.cos(phi)
        y_curr = helix_radius * math.sin(phi)
        z_curr = feed_height + pitch * t

        add_wire(nec, current_tag, 1, x_prev, y_prev, z_prev, x_curr, y_curr, z_curr, wire_radius, 1, 1)
        current_tag += 1
        x_prev, y_prev, z_prev = x_curr, y_curr, z_curr
    necpp.nec_geometry_complete(nec, 0)
    necpp.nec_ex_card(nec, 0, feed_tag, 1, 0, 1.0, 0.0, 0, 0, 0, 0)
    return necpp, nec, feed_tag, 1
# .. Analyze the radiation properties of the Helical Antenna ..
def AnalyzeHelicalResults(nec, num_freqs, f_start_mhz, f_step_mhz, f_center, n_theta=361): 

   necpp.nec_fr_card(nec, 0, num_freqs, f_start_mhz, f_step_mhz)
   #necpp.nec_ex_card(nec, 0, feed_tag, feed_seg, 0, 1.0, 0.0, 0, 0, 0, 0)
   necpp.nec_rp_card(nec, 0, n_theta, 1, 1, 0, 0, 0, -180.0, 0.0, 1.0, 0.0, 0.0, 0.0)
   
   # .. Matching with quarterwavelength transformer (Z0_match = sqrt(Za * Z0) = Zs Ohm) ..
   # .. 140 is obtained considering the Krauss formula Rin = Cl*140  here we have Cl = 1 ..
   # .. Usually 0.75*Lambda < Cl < 1.3*Lambda, it is an empirical formula that provide the Rin of an Helical Antenna ..
   z0_match = math.sqrt(140.0 * 50.0)
   wl_center = 3e8 / f_center
   len_qw = 0.25 * wl_center  # .. Electrical length lambda/4 at the central frequency ..
   
   freqs = []
   swrs_raw = []
   swrs_matched = []
   
   for i in range(num_freqs):
           f_curr_hz = (f_start_mhz + i * f_step_mhz) * MHz
           freqs.append(f_start_mhz + i * f_step_mhz)
   
           zr = necpp.nec_impedance_real(nec, i)
           zi = necpp.nec_impedance_imag(nec, i)
           z_ant = complex(zr, zi)
           # .. ROS without matching ..
           gamma_raw = abs((z_ant - 50.0) / (z_ant + 50.0))
           swrs_raw.append((1.0 + gamma_raw) / (1.0 - gamma_raw))
           # .. Impedance transformation with lambda/4 transformer .. 
           beta_l = (2.0 * math.pi * f_curr_hz / 3e8) * len_qw
           z_in = z0_match * (z_ant + 1j * z0_match * math.tan(beta_l)) / (z0_match + 1j * z_ant * math.tan(beta_l))
           gamma_m = abs((z_in - 50.0) / (z_in + 50.0))
           swrs_matched.append((1.0 + gamma_m) / (1.0 - gamma_m))
   
   center_idx = int(num_freqs/2)-1
   zr_c = necpp.nec_impedance_real(nec, center_idx)
   zi_c = necpp.nec_impedance_imag(nec, center_idx)
   gain_max = necpp.nec_gain_max(nec, center_idx)
   gains_theta = [necpp.nec_gain(nec, center_idx, t, 0) for t in range(n_theta)]
    
   gain_boresight = gains_theta[180]
   gain_back = gains_theta[0]
   fb_ratio = gain_boresight - gain_back
    
   print(f"--- Helical Results at freq {f_center/MHz:.2f} --")
   print(f"Unmatched Helical Impedance:  {zr_c:.2f} + j{zi_c:.2f} Ohm")
   print(f"ROS unmatched (on 50 Ohm):   {swrs_raw[center_idx]:.2f}")
   print(f"ROS matched with λ/4 Transformer:   {swrs_matched[center_idx]:.2f} (Z0 linee = {z0_match:.1f} Ohm)")
   print(f"Boresight Gain:       {gain_boresight:.2f} dBi")
   print(f"Front/Back Ratio:      {fb_ratio:.2f} dB")
    
   necpp.nec_delete(nec) 
   # .. Helical Graphs ..
   fig = plt.figure(figsize=(12, 5))  
   # .. ROS with and without quarterwavelength matchoing transformer ..
   ax1 = fig.add_subplot(1, 2, 1)
   ax1.plot(freqs, swrs_raw, 'r--', label='Helical without matching transformer')
   ax1.plot(freqs, swrs_matched, 'b-o', linewidth=2, label=f'With matching λ/4 transformer ({z0_match:.0f} Ω)')
   ax1.axhline(1.5, color='g', linestyle=':', label='ROS = 1.5')
   ax1.set_title("Matching to Impedance 50 Ω")
   ax1.set_xlabel("Frequency [MHz]")
   ax1.set_ylabel("ROS (VSWR)")
   ax1.set_ylim(1.0, 4.5)
   ax1.grid(True)
   ax1.legend()
   # .. Polar Beam Patterns ..
   ax2 = fig.add_subplot(1, 2, 2, projection='polar')
   thetas_rad = np.deg2rad(np.linspace(-180, 180, n_theta))
   ax2.plot(thetas_rad, gains_theta, color='darkorange', linewidth=2)
   ax2.set_theta_zero_location("N")
   ax2.set_theta_direction(-1)
   ax2.set_rlim(gain_max - 30, gain_max + 2)
   ax2.set_title(f"Beam Pattern @ {f_center/MHz:.2f} MHz\n(Gain: {gain_boresight:.1f} dBi | F/B: {fb_ratio:.1f} dB)", pad=15)
   #
   plt.tight_layout()
   plt.show()
#
# .. Service routines ..
#
# .. This Function Calculates the full 3D beam pattern .. 
def ComputeFull3DPattern(necpp, nec, freq, step_deg=3.0, has_ground=False):  
    # .. Estimates the Beam pattern (theta: 0..180° in free space, 0..90° if ground is present) ..
    freq_mhz = freq / 1e6
    necpp.nec_fr_card(nec, 0, 1, freq_mhz, 0.0)
    
    max_theta = 90.0 if has_ground else 180.0
    n_theta = int(max_theta / step_deg) + 1
    n_phi = int(360.0 / step_deg) + 1
    
    necpp.nec_rp_card(nec, 0, n_theta, n_phi, 0, 0, 0, 0,
                      0.0, 0.0, step_deg, step_deg, 0.0, 0.0)
    
    gains_db = np.zeros((n_theta, n_phi))
    for i in range(n_theta):
        for j in range(n_phi):
            gains_db[i, j] = necpp.nec_gain(nec, 0, i, j)
            
    necpp.nec_delete(nec)
    
    # .. Sanitize any NaN at theta=90° (grazing angle on real ground) ..
    gains_db = np.nan_to_num(gains_db, nan=-999.0)
    
    theta_deg = np.linspace(0.0, max_theta, n_theta)
    phi_deg = np.linspace(0.0, 360.0, n_phi)
    
    return theta_deg, phi_deg, gains_db 
    # .. Estimates the Beam patter on the whole sphere  (theta: 0..180°, phi: 0..360°) returns the 2D matrix gain and angular vectors ..
    freq_mhz = freq / 1e6
    necpp.nec_fr_card(nec, 0, 1, freq_mhz, 0.0)
    
    n_theta = int(180.0 / step_deg) + 1
    n_phi = int(360.0 / step_deg) + 1
    
    necpp.nec_rp_card(nec, 0, n_theta, n_phi, 0, 0, 0, 0,
                      0.0, 0.0, step_deg, step_deg, 0.0, 0.0)
    
    gains_db = np.zeros((n_theta, n_phi))
    for i in range(n_theta):
        for j in range(n_phi):
            gains_db[i, j] = necpp.nec_gain(nec, 0, i, j)
            
    necpp.nec_delete(nec)
    
    theta_deg = np.linspace(0.0, 180.0, n_theta)
    phi_deg = np.linspace(0.0, 360.0, n_phi)
    
    return theta_deg, phi_deg, gains_db
# .. This function plots tha 3D beam pattern starting from the Gain matrix already estimate (in dBi) ..
def Plot3DRadiationPattern(gains_db, theta_deg=None, phi_deg=None, dynamic_range_db=35.0, title="3D Beam Pattern"):
    
    # Parameters:
    #  - gains_db: array 2D numpy (n_theta, n_phi) with gain in dBi.
    #  - theta_deg: array 1D with theta in degrees (default: linspace 0..180).
    #  - phi_deg: array 1D with phi in degrees (default: linspace 0..360).
    #  - dynamic_range_db: dinamic in dB below the peak of the color scale 
    #  - title: titolo del grafico.
    
    n_theta, n_phi = gains_db.shape

    if theta_deg is None:
        theta_deg = np.linspace(0.0, 180.0, n_theta)
    if phi_deg is None:
        phi_deg = np.linspace(0.0, 360.0, n_phi)

    max_g = np.max(gains_db)
    min_g = max_g - dynamic_range_db

    # .. Removes deep nulls (es. -999 dBi) and convert in field linear scale to show the main lobe without sphere effect ..
    gains_clipped = np.clip(gains_db, min_g, max_g)
    R = 10.0 ** ((gains_clipped - max_g) / 20.0)

    THETA, PHI = np.meshgrid(np.radians(theta_deg), np.radians(phi_deg), indexing='ij')

    X = R * np.sin(THETA) * np.cos(PHI)
    Y = R * np.sin(THETA) * np.sin(PHI)
    Z = R * np.cos(THETA)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # .. Colors Mapping in dBi values ..
    norm = plt.Normalize(vmin=min_g, vmax=max_g)
    colors = cm.turbo(norm(gains_clipped))

    ax.plot_surface(
        X, Y, Z,
        facecolors=colors,
        rstride=1, cstride=1,
        linewidth=0, antialiased=True, shade=False
    )

    # .. Color legend in dBi ..
    mappable = cm.ScalarMappable(cmap=cm.turbo, norm=norm)
    mappable.set_array(gains_clipped)
    cbar = fig.colorbar(mappable, ax=ax, shrink=0.6, pad=0.08)
    cbar.set_label('Gain (dBi)', fontsize=11)

    # .. Reference cartesian axis ..
    L = 1.2
    ax.quiver(0, 0, 0, L, 0, 0, color='r', arrow_length_ratio=0.08, linewidth=1.5)
    ax.quiver(0, 0, 0, 0, L, 0, color='g', arrow_length_ratio=0.08, linewidth=1.5)
    ax.quiver(0, 0, 0, 0, 0, L, color='b', arrow_length_ratio=0.08, linewidth=1.5)
    ax.text(L * 1.05, 0, 0, '+X (Array)', color='r', fontweight='bold')
    ax.text(0, L * 1.05, 0, '+Y (Broadside)', color='g', fontweight='bold')
    ax.text(0, 0, L * 1.05, '+Z (Dipoles)', color='b', fontweight='bold')

    ax.set_xlim([-1.1, 1.1])
    ax.set_ylim([-1.1, 1.1])
    ax.set_zlim([-1.1, 1.1])
    ax.set_box_aspect([1, 1, 1])
    ax.view_init(elev=25, azim=-60)
    ax.set_title(f"{title} (Max Gain: {max_g:.2f} dBi)", fontsize=13)

    plt.tight_layout()
    plt.show()
# .. Estimate the antenna impedance .. 
def AntennaImpedance(necpp,nec, Freq):
    # .. Configuration of the frequency card (FR card) ..
    necpp.nec_fr_card(nec, 0, 1, Freq/MHz, 0.0)
    # .. Simulation Execution (XQ card) ..
    necpp.nec_xq_card(nec, 0)
    # .. Reading Input Impedance ..
    r_in = necpp.nec_impedance_real(nec, 0)
    x_in = necpp.nec_impedance_imag(nec, 0)
    # .. Clear the NEC memory ..
    necpp.nec_delete(nec)
    return r_in, x_in
# .. Normalize 1D vectors with respect to the maximum value .. 
def Normalization(*args):
    if len(args) == 1:
        max_val = max(args[0])
    elif len(args) == 2:
        # Controlla se args[1] è un singolo numero (int o float) o una lista
#        if isinstance(args[1], (int, float)):
            max_val = args[1]
#        else:
#            max_val = max(args[1])
#    else:
#        raise ValueError("This function accepts only one or two arguments")

    if max_val == 0:
        raise ValueError("Impossibile normalizzare: il valore massimo è 0.")

    Val_Normalized = [x / max_val for x in args[0]]
    return Val_Normalized
# .. Estimates and print the E and H planes Beam pattern ..
def PrintBeamPatternEHplanes(necpp, nec, freq, has_infinite_ground):
    MHz = 1e6
    CalculationMode = 0  # 0 = Far Field
    
    # Se c'è piano di massa infinito (perfect/real), Theta arriva solo fino a 90° (orizzonte)
    # Se siamo in spazio libero con radiali, Theta arriva fino a 180° (Nadir)
    ThetaMax = 90.0 if has_infinite_ground else 180.0
    ThetaStart = 0.0
    ThetaInc = 1.0
    ThetaSteps = int(ThetaMax / ThetaInc) + 1
    
    PhiStart = 0.0
    PhiInc = 1.0
    PhiSteps = int(360.0 / PhiInc) + 1  # Phi=0° e Phi=180° saranno inclusi (indici 0 e 180)
    
    # 1. Frequency Card
    necpp.nec_fr_card(nec, 0, 1, freq / MHz, 0.0)
    
    # .. Simulates the antenna ..
    necpp.nec_rp_card(nec, CalculationMode, ThetaSteps, PhiSteps, 0, 0, 0, 0, 
                      ThetaStart, PhiStart, ThetaInc, PhiInc, 0.0, 0.0)
    theta_deg = []
    E_gain = []
    # .. Right side: Phi = 0°, Theta from 0° (Zenit) to ThetaMax
    idx_phi_0 = 0
    for i in range(ThetaSteps):
        g_dbi = necpp.nec_gain(nec, 0, i, idx_phi_0)
        E_gain.append(10**(g_dbi / 10.0))
        theta_deg.append(i * ThetaInc)    
    # .. If we have infinite ground, from 90° to 270° (underground) the field is zero ..
    if has_infinite_ground:
        for deg in range(91, 270):
            E_gain.append(0.0)
            theta_deg.append(deg)         
    # .. Left side: Phi = 180°, Theta rises from ThetaMax toward 0° (Zenit) .. 
    idx_phi_180 = int(180.0 / PhiInc)
    for i in range(ThetaSteps - 1, -1, -1):
        g_dbi = necpp.nec_gain(nec, 0, i, idx_phi_180)
        E_gain.append(10**(g_dbi / 10.0))
        theta_deg.append(360.0 - (i * ThetaInc))  
    theta_rad = np.radians(theta_deg)
    # .. Note: with inclinated radials the main lobe is over the horizont (es. Theta=75°-85°) ..
    idx_theta_horiz = int(90.0 / ThetaInc)
    phi_rad = []
    H_gain = []
    
    for j in range(PhiSteps):
        g_dbi = necpp.nec_gain(nec, 0, idx_theta_horiz, j)
        H_gain.append(10**(g_dbi / 10.0))
        phi_rad.append(np.radians(j * PhiInc))
        
    # Normalizzazione
    E_gain = np.array(E_gain)
    H_gain = np.array(H_gain)
    if np.max(E_gain) > 0:
        E_gain = E_gain / np.max(E_gain)
    if np.max(H_gain) > 0:
        H_gain = H_gain / np.max(H_gain)
        
    necpp.nec_delete(nec)
    
    # .. Defines the plot ..
    fig = plt.figure(figsize=(10, 5))
    
    # .. E plane (Vertical: 0° = High / Axis +Z, 90° = Right / Orizzontal)
    ax1 = fig.add_subplot(1, 2, 1, projection='polar')
    ax1.set_theta_zero_location('N')  # .. 0° along (+Z) ..
    ax1.set_theta_direction(-1)       # .. Clock wise direction ..
    ax1.plot(theta_rad, E_gain, color='blue', linewidth=2, label='E-plane (norm)')
    ax1.set_title("E-plane (Verticale Z)", va='bottom', fontsize=13)
    ax1.grid(True)
    ax1.legend(loc='lower right')
    
    # Piano H (Orizzontale XY)
    ax2 = fig.add_subplot(1, 2, 2, projection='polar')
    ax2.set_theta_zero_location('E')  # 0° a destra (+X)
    ax2.plot(phi_rad, H_gain, color='red', linewidth=2, label='H-plane (norm)')
    ax2.set_title("H-plane (Orizzontale XY)", va='bottom', fontsize=13)
    ax2.grid(True)
    ax2.legend(loc='lower right')
    
    plt.tight_layout()
    plt.show()
    return theta_rad, E_gain, phi_rad, H_gain
# .. Estimates the SWR in a given frequency range ..
def PrintVSWR(necpp,nec,min_freq,max_freq,delta_freq,z0):
    frequency_points = int((max_freq-min_freq)/delta_freq)+1
    print("Freq points:",frequency_points)
    print("Min Freq. [MHz]:", min_freq/MHz)
    print("Max Freq. [MHz]:", max_freq/MHz)
    print("Delta Freq. [MHz]", delta_freq/MHz)
    # .. Configuration of the frequency card (FR card) ..
    necpp.nec_fr_card(nec, 0,frequency_points, (min_freq/MHz), (delta_freq/MHz))
    
    # .. Simulation Execution (XQ card) ..
    necpp.nec_xq_card(nec, 0)
    swr = []
    freq = []
    for I_X_FOR in range(frequency_points):
        # .. Reading Input Impedance ..
        r_in = necpp.nec_impedance_real(nec, I_X_FOR)
        x_in = necpp.nec_impedance_imag(nec, I_X_FOR)
        swr.append(SWR(complex(r_in, x_in),z0))
        freq.append(min_freq+(I_X_FOR*delta_freq))
    # .. Clear the NEC memory ..
    necpp.nec_delete(nec)    
    plt.plot(freq, swr, color='red', linewidth=2, label='Antenna SWR')
    plt.title("SWR vs. Freq", va='bottom', fontsize=14)    
    plt.xlabel("Frequency [MHz]")
    plt.ylabel("SWR")
    plt.grid(True)
    plt.show()    
# .. Calculate the SWR ..
def SWR(Z, Z0):
  Gamma = np.abs((Z - Z0) / (Z + Z0))
  if(abs(Gamma) >= 1.0):
      return 999999.0
  swr = (1 + Gamma)/(1 - Gamma) 
  return(swr)
# .. Estimates the S11 in a given frequency range ..
def PrintS11(necpp,nec,min_freq,max_freq,delta_freq,z0):


    frequency_points = int((max_freq-min_freq)/delta_freq)+1
    print("Freq points:",frequency_points)
    print("Min Freq. [MHz]:", min_freq/MHz)
    print("Max Freq. [MHz]:", max_freq/MHz)
    print("Delta Freq. [MHz]", delta_freq/MHz)
    # .. Configuration of the frequency card (FR card) ..
    necpp.nec_fr_card(nec, 0,frequency_points, (min_freq/MHz), (delta_freq/MHz))
    
    # .. Simulation Execution (XQ card) ..
    necpp.nec_xq_card(nec, 0)
    S11 = []
    freq = []
    for I_X_FOR in range(frequency_points):
        # .. Reading Input Impedance ..
        r_in = necpp.nec_impedance_real(nec, I_X_FOR)
        x_in = necpp.nec_impedance_imag(nec, I_X_FOR)
        Z = complex(r_in, x_in)
        S11.append(10*np.log(np.abs((Z - z0) / (Z + z0))))
        freq.append(min_freq+(I_X_FOR*delta_freq))
    # .. Clear the NEC memory ..
    necpp.nec_delete(nec)    
    plt.plot(freq, S11, color='red', linewidth=2, label='S11')
    plt.title("S11 vs. Freq", va='bottom', fontsize=14)    
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("Return Loss")
    plt.grid(True)
    plt.show()    
# .. Plot the antenna deometry ..
def PlotAntenna3D(wires, feed_tag=None, title="3D Antenna Geometry"):
    # .. Visualize in 3D the geometry save in the wires list .. 
  if not wires:
    print("Warning: 'wires' list is empty, I can't visualize the antenna structure.")
    return

  fig = plt.figure(figsize=(8, 7))
  ax = fig.add_subplot(111, projection="3d")

  all_x, all_y, all_z = [], [], []
  feed_plotted = False  # .. Avoid duplicate in the legend ..

  for wire in wires:
    # .. Dictionary extraction ..
    tag = wire["tag"]
    x1, y1, z1 = wire["p1"]
    x2, y2, z2 = wire["p2"]

    # .. Conversion from meters to cm ..
    xs = [x1 * 100.0, x2 * 100.0]
    ys = [y1 * 100.0, y2 * 100.0]
    zs = [z1 * 100.0, z2 * 100.0]

    all_x.extend(xs)
    all_y.extend(ys)
    all_z.extend(zs)

    # .. Differential paint for element's role ..
    if feed_tag is not None and tag == feed_tag:
      label = "Feed / Eccitazione" if not feed_plotted else ""
      # .. Source Stub (red) ..
      ax.plot(xs, ys, zs, color="red", linewidth=3.0, label=label)
      # .. Central stub (source) ..
      ax.scatter(
          [(xs[0] + xs[1]) / 2],
          [(ys[0] + ys[1]) / 2],
          [(zs[0] + zs[1]) / 2],
          color="red",
          s=60,
          zorder=5,
      )
      feed_plotted = True
    elif abs(z1) < 1e-6 and abs(z2) < 1e-6:
      # .. Ground plane on z = 0 (grey/dark-blue) ..
      ax.plot(xs, ys, zs, color="slategray", linewidth=1.2, alpha=0.8)
    else:
      # Spire dell'elica (rame/arancio)
      ax.plot(xs, ys, zs, color="darkorange", linewidth=2.0)

  # .. Set the correct proportions on X, Y and Z ..
  max_range = (
      max(
          max(all_x) - min(all_x),
          max(all_y) - min(all_y),
          max(all_z) - min(all_z),
      )
      / 2.0
  )
  # .. Avoid errors is the structure is point like  (max_range == 0) ..
  if max_range == 0:
    max_range = 1.0

  mid_x = (max(all_x) + min(all_x)) * 0.5
  mid_y = (max(all_y) + min(all_y)) * 0.5
  mid_z = (max(all_z) + min(all_z)) * 0.5

  ax.set_xlim(mid_x - max_range, mid_x + max_range)
  ax.set_ylim(mid_y - max_range, mid_y + max_range)
  ax.set_zlim(mid_z - max_range, mid_z + max_range)

  ax.set_xlabel("X [cm]")
  ax.set_ylabel("Y [cm]")
  ax.set_zlabel("Z [cm]")
  ax.set_title(title)

  if feed_plotted:
    ax.legend()
  plt.tight_layout()
  plt.show()
# .. This funcion is useful to read the input data from a stdio keyboard it eliminates the comments ..
def read_float_input(prompt, min_val=None, max_val=None):
       # .. Read a float avoid comments after '#' and check the correct range values ..
          while True:
              raw_input = input(prompt).split('#')[0].strip()
              try:
                  value = float(raw_input)
              except ValueError:
                  print("Error: You must insert a valid number!")
                  continue
      
              if min_val is not None and value < min_val:
                  print(f"Error: The minimum valuse should be {min_val}.")
                  continue
              if max_val is not None and value > max_val:
                  print(f"Error: The value cant exceed {max_val}.")
                  continue      
              return value     
# .. Gain vector normalization ..
def _normalize_dbi(gain_dbi, max_ref_dbi, min_ref_dbi, dyn_range=30.0):
    gain = np.asarray(gain_dbi, dtype=float)
    # Usa il maggiore tra (max - dyn_range) e il minimo reale (se i dati non hanno nulli profondi)
    effective_floor = max(max_ref_dbi - dyn_range, min_ref_dbi)
    span = max_ref_dbi - effective_floor
    if span < 1e-6:
        return np.ones_like(gain)
    clipped = np.clip(gain, effective_floor, max_ref_dbi)
    return (clipped - effective_floor) / span
# .. Plot the antenna geometry and E/H beam pattern plane ..
def Geometry_Design(
    *args,
    ground_plane=False,
    dyn_range=30.0,
    theta_is_elevation=False,
    mirror_e_plane=True,
):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    all_points = []

    # .. Antenna geometry ..
    for wire in wires:
        if(wire['tag'] != 10000):
            p1, p2 = np.asarray(wire['p1'], dtype=float), np.asarray(
                wire['p2'], dtype=float
            )
            all_points.extend([p1, p2])
            ax.plot(
                [p1[0], p2[0]],
                [p1[1], p2[1]],
                [p1[2], p2[2]],
                marker='o',
                markersize=3,
                linewidth=2,
                label=f"Wire {wire['tag']} ({wire['seg']} seg)",
            )
            if (wire['seg'] > 1):
                segment = np.linspace(p1, p2, wire['seg'] + 1)
                ax.scatter(
                    segment[1:-1, 0],
                    segment[1:-1, 1],
                    segment[1:-1, 2],
                    color='red',
                    s=10,
                    alpha=0.6,
                )

    if all_points:
        array_points = np.array(all_points)
        ant_span = max(np.ptp(array_points, axis=0).max(), 1e-6)
        origin = np.array([
            (array_points[:, 0].max() + array_points[:, 0].min()) * 0.5,
            (array_points[:, 1].max() + array_points[:, 1].min()) * 0.5,
            0.0
            if ground_plane
            else (array_points[:, 2].max() + array_points[:, 2].min()) * 0.5,
        ])
    else:
        ant_span = 1.0
        origin = np.zeros(3)

    scale_factor = ant_span * 1.5

    # .. Estimates the max and min between the planes ..
    all_gains = []
    if len(args) in (2, 4):
        all_gains.append(np.asarray(args[1], dtype=float))
    if len(args) == 4:
        all_gains.append(np.asarray(args[3], dtype=float))

    global_max = max(np.max(g) for g in all_gains) if all_gains else 0.0
    global_min = min(np.min(g) for g in all_gains) if all_gains else -30.0

    # .. Plane E (XZ) ..
    if len(args) in (2, 4):
        theta = np.asarray(args[0], dtype=float)
        EGain = np.asarray(args[1], dtype=float)

        print(
            f'[DEBUG Piano E] theta: [{theta.min():.3f}, {theta.max():.3f}] rad | EGain: [{EGain.min():.2f}, {EGain.max():.2f}]'
        )
        r_E = (
            _normalize_dbi(
                EGain, global_max, global_min, dyn_range=dyn_range
            )
            * scale_factor
        )
        if theta_is_elevation:
            horiz = r_E * np.cos(theta)
            vert = r_E * np.sin(theta)
        else:
            horiz = r_E * np.sin(theta)
            vert = r_E * np.cos(theta)

        if ground_plane:
            mask = vert >= -1e-6
            horiz, vert = horiz[mask], vert[mask]

        BpEX = origin[0] + horiz
        BpEY = np.full_like(horiz, origin[1])
        BpEZ = origin[2] + vert

        ax.plot(
            BpEX,
            BpEY,
            BpEZ,
            color='blue',
            linewidth=1.5,
            label=f'E-plane (max {np.max(EGain):.1f} dBi)',
        )
        all_points.extend(np.column_stack((BpEX, BpEY, BpEZ)))

        if mirror_e_plane and np.min(horiz) >= -1e-6:
            BpEX_neg = origin[0] - horiz
            ax.plot(BpEX_neg, BpEY, BpEZ, color='blue', linewidth=1.5)
            all_points.extend(np.column_stack((BpEX_neg, BpEY, BpEZ)))

    # .. Plane  H (XY) ..
    if len(args) == 4:
        phi = np.asarray(args[2], dtype=float)
        HGain = np.asarray(args[3], dtype=float)

        print(
            f'[DEBUG Piano H] phi: [{phi.min():.3f}, {phi.max():.3f}] rad | HGain: [{HGain.min():.2f}, {HGain.max():.2f}]'
        )

        r_H = (
            _normalize_dbi(
                HGain, global_max, global_min, dyn_range=dyn_range
            )
            * scale_factor
        )
        BpHX = origin[0] + r_H * np.cos(phi)
        BpHY = origin[1] + r_H * np.sin(phi)
        BpHZ = np.full_like(phi, origin[2])

        ax.plot(
            BpHX,
            BpHY,
            BpHZ,
            color='green',
            linewidth=1.5,
            label=f'H-plane (max {np.max(HGain):.1f} dBi)',
        )
        all_points.extend(np.column_stack((BpHX, BpHY, BpHZ)))

    # .. Check the Proportion 1:1:1 ..
    if all_points:
        all_pts_arr = np.array(all_points)
        max_range = max(np.ptp(all_pts_arr, axis=0).max() / 2.0, 1e-6)
        mid_x = (all_pts_arr[:, 0].max() + all_pts_arr[:, 0].min()) * 0.5
        mid_y = (all_pts_arr[:, 1].max() + all_pts_arr[:, 1].min()) * 0.5
        mid_z = (all_pts_arr[:, 2].max() + all_pts_arr[:, 2].min()) * 0.5

        if ground_plane:
            gx = np.linspace(mid_x - max_range, mid_x + max_range, 10)
            gy = np.linspace(mid_y - max_range, mid_y + max_range, 10)
            GX, GY = np.meshgrid(gx, gy)
            ax.plot_surface(
                GX, GY, np.zeros_like(GX), color='gray', alpha=0.15
            )
            ax.set_zlim(0, max(mid_z + max_range, max_range * 1.2))
        else:
            ax.set_zlim(mid_z - max_range, mid_z + max_range)

        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.legend()
    plt.show()