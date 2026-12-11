# .. @ Massimo Donelli, December, 2026 ..
# .. This code is to demonstrate the NECPP routines in the necpp_functions.py library .. 
# .. Import the library ..
import necpp
import numpy as np
import math
import matplotlib.pyplot as plt
from necpp_functions import *
from scipy.optimize import minimize
# .. Main Function ..
if __name__ == "__main__":

    FREQ = 14.2
    SHORT_PERC = 30.0
    # .. Simulate a shortened Monopole antenna ..
    print("Simulate a shortened Monopole antenna on a ground plane")
    nec, feed_tag, info = ShortenedLoadedMonopole(
    freq=FREQ*MHz,
    shortening_pct=SHORT_PERC,      
    coil_pos_ratio=0.5,       # .. Coil placed halfway up the radiator ..
    coil_q=250.0,             # .. Realistic coil Q factor ..
    ground_type="perfect",    # .. 'real', 'perfect', or 'radials' ..
    tilt_deg=0.0,             # .. 0° = vertical monopole ..
    azimuth_deg=0.0,
    eps_r=13.0,               # .. Average soil relative permittivity ..
    sigma=0.005               # .. Average soil conductivity (S/m) ..
)
    #
    necpp.nec_fr_card(nec, 0, 1, FREQ, 0.0)
    necpp.nec_xq_card(nec, 0)
    #
    z_real = necpp.nec_impedance_real(nec, 0)
    z_imag = necpp.nec_impedance_imag(nec, 0)
    
    print(".. Oriented Shortened Loaded Monopole ..")
    print(f"Total Physical Length : {info['total_length_m']:.2f} m")
    print(f"Inductance per Coil   : {info['inductance_uH']:.2f} uH (XL = {info['reactance_ohm']:.1f} Ohm)")
    print(f"Simulated Impedance   : {z_real:.2f} {z_imag:+.2f}j Ohm")
    # .. Show Geometry ..
    PlotAntenna3D(wires, feed_tag=feed_tag, title="Short Dipole Antenna Geometry")
    necpp.nec_delete(nec)

    nec, feed_tag, info = ShortenedLoadedMonopole(
    freq=FREQ*MHz,
    shortening_pct=SHORT_PERC,      
    coil_pos_ratio=0.5,       # .. Coil placed halfway up the radiator ..
    coil_q=250.0,             # .. Realistic coil Q factor ..
    ground_type="real",       # .. 'real', 'perfect', or 'radials' ..
    tilt_deg=0.0,             # .. 0° = vertical monopole ..
    azimuth_deg=0.0,
    eps_r=13.0,               # .. Average soil relative permittivity ..
    sigma=0.005               # .. Average soil conductivity (S/m) ..
)


    theta_deg, phi_deg, gains_3d = ComputeFull3DPattern(necpp, nec, FREQ*MHz, step_deg=3.0,has_ground=True)
    # .. H plane extraction (Horizzontal, theta = 90°) ..
    idx_theta_90 = np.argmin(np.abs(theta_deg - 90.0))
    gains_plane_H = gains_3d[idx_theta_90, :]  # .. it changes with phi_deg (0..360°) ..
    # .. E plane extraction (vertical, phi = 90° or along the peak) ..
    idx_phi_90 = np.argmin(np.abs(phi_deg - 90.0))
    gains_plane_E = gains_3d[:, idx_phi_90]    # .. it changes with theta_deg (0..180°) ..
    # .. Plots 3D beam pattern from gains matrix ..
    Plot3DRadiationPattern(gains_3d, theta_deg=theta_deg, phi_deg=phi_deg)    
    # .. Simulate a shortened Dipole antenna ..
    print("Simulate a shortened Dipole antenna")
    nec, feed_tag, info = ShortenedLoadedDipole(
        freq=FREQ*MHz,
        shortening_pct=SHORT_PERC,      # 25% shorter than full half-wave
        coil_pos_ratio=0.5,       # Coils at mid-arm
        coil_q=250.0,
        height_z=10.0,            # Feedpoint at 10 m height
        azimuth_deg=90.0,         # Oriented at 45 degrees in XY plane
        tilt_deg=90.0,            # Tilted 30 degrees (sloper configuration; 90° = vertical)
        ground_type="real",
        eps_r=13.0,
        sigma=0.005
    )
 #
    necpp.nec_fr_card(nec, 0, 1, FREQ, 0.0)
    necpp.nec_xq_card(nec, 0)
    
    z_real = necpp.nec_impedance_real(nec, 0)
    z_imag = necpp.nec_impedance_imag(nec, 0)
    
    print(".. Oriented Shortened Loaded Dipole ..")
    print(f"Total Physical Length : {info['total_length_m']:.2f} m")
    print(f"Endpoints (x, y, z)   : {tuple(round(v, 2) for v in info['endpoints'][0])} -> {tuple(round(v, 2) for v in info['endpoints'][1])}")
    print(f"Inductance per Coil   : {info['inductance_uH']:.2f} uH (XL = {info['reactance_ohm']:.1f} Ohm)")
    print(f"Simulated Impedance   : {z_real:.2f} {z_imag:+.2f}j Ohm")
    # .. Show Geometry ..
    PlotAntenna3D(wires, feed_tag=feed_tag, title="Short Dipole Antenna Geometry")
    necpp.nec_delete(nec)
    # .. Now plot the 3D beam pattern .
    nec, feed_tag, info = ShortenedLoadedDipole(
            freq=FREQ*MHz,
            shortening_pct=SHORT_PERC,      # 25% shorter than full half-wave
            coil_pos_ratio=0.5,       # Coils at mid-arm
            coil_q=250.0,
            height_z=10.0,            # Feedpoint at 10 m height
            azimuth_deg=90.0,         # Oriented at 45 degrees in XY plane
            tilt_deg=90.0,            # Tilted 30 degrees (sloper configuration; 90° = vertical)
            ground_type="real",
            eps_r=13.0,
            sigma=0.005
        )
    theta_deg, phi_deg, gains_3d = ComputeFull3DPattern(necpp, nec, FREQ*MHz, step_deg=3.0,has_ground=True)
    # .. H plane extraction (Horizzontal, theta = 90°) ..
    idx_theta_90 = np.argmin(np.abs(theta_deg - 90.0))
    gains_plane_H = gains_3d[idx_theta_90, :]  # .. it changes with phi_deg (0..360°) ..
    # .. E plane extraction (vertical, phi = 90° or along the peak) ..
    idx_phi_90 = np.argmin(np.abs(phi_deg - 90.0))
    gains_plane_E = gains_3d[:, idx_phi_90]    # .. it changes with theta_deg (0..180°) ..
    # .. Plots 3D beam pattern from gains matrix ..
    Plot3DRadiationPattern(gains_3d, theta_deg=theta_deg, phi_deg=phi_deg)
    # .. The frequency values must be expressed in MHz ..
    FREQ = 63.91
    MIN_FREQ = 50
    MAX_FREQ = 100
    DELTA_FREQ = 1
    # 
    ORIENTATION = 'Y'
    # .. Let us simulate a monopole antenna on a ground plane  PEC ..
    NECPP,NEC = QuarterWavelengthMonopole(
    FREQ*MHz, 
    ground_type="perfect", 
    num_radials=4, 
    radial_length=None, 
    radial_angle=None,  
    height_z=0.0,       
    eps_r=0.0, 
    sigma=0.0
    )
    theta_rad,E_gain,phi_rad,H_gain = PrintBeamPatternEHplanes(NECPP,NEC,FREQ*MHz,True)
    Geometry_Design(theta_rad, E_gain, phi_rad, H_gain, ground_plane=True)
    # .. Let us simulate dipole antenna in free space no ground ..                                 
    NECPP,NEC = HalfWavelengthDipole(FREQ*MHz, ORIENTATION)
    print("Let us simulate an halfwave dipole in free space placed along ",ORIENTATION," axes")
    R_IN, X_IN = AntennaImpedance(NECPP, NEC, FREQ*MHz)
    print(f"Risultati simulazione a",FREQ,"MHz:")
    print(f"Dipole arms length [m]:",round((C0/FREQ)/4,4))
    print(f"Radiation resistance (R [Ohm]): {round(R_IN,4):.2f} Ohm")
    print(f"Reactance (jX [Ohm]): {round(X_IN,4):.2f} Ohm")
    print(f"Antenna Impedance Za: {complex(R_IN, X_IN)} Ohm")
    #
    # .. Let us simulate a monopole antenna on a ground plane  PEC ..
    NECPP,NEC = QuarterWavelengthMonopole(
    FREQ*MHz, 
        ground_type="perfect", 
        num_radials=4, 
        radial_length=None, 
        radial_angle=None,  
        height_z=0.0,       
        eps_r=0.0, 
        sigma=0.0
        )
    theta_deg, phi_deg, gains_3d = ComputeFull3DPattern(NECPP, NEC, FREQ*MHz, step_deg=3.0,has_ground=True)
    # .. H plane extraction (Horizzontal, theta = 90°) ..
    idx_theta_90 = np.argmin(np.abs(theta_deg - 90.0))
    gains_plane_H = gains_3d[idx_theta_90, :]  # .. it changes with phi_deg (0..360°) ..
    # .. E plane extraction (vertical, phi = 90° or along the peak) ..
    idx_phi_90 = np.argmin(np.abs(phi_deg - 90.0))
    gains_plane_E = gains_3d[:, idx_phi_90]    # .. it changes with theta_deg (0..180°) ..
    # .. Plots 3D beam pattern from gains matrix ..
    Plot3DRadiationPattern(gains_3d, theta_deg=theta_deg, phi_deg=phi_deg)
    # .. Dipole Antenna ..
    NECPP,NEC = HalfWavelengthDipole(FREQ*MHz, ORIENTATION)
    theta_rad,E_gain,phi_rad,H_gain = PrintBeamPatternEHplanes(NECPP,NEC,FREQ*MHz,False)
    Geometry_Design(theta_rad,E_gain,phi_rad,H_gain,ground_plane=False)
    # .. SWR vs. Freq. Plot ..
    NECPP,NEC = HalfWavelengthDipole(FREQ*MHz, ORIENTATION)
    PrintVSWR(NECPP,NEC,MIN_FREQ*MHz,MAX_FREQ*MHz,DELTA_FREQ*MHz,Z0)
    NECPP,NEC = HalfWavelengthDipole(FREQ*MHz, ORIENTATION)
    PrintS11(NECPP,NEC,MIN_FREQ*MHz,MAX_FREQ*MHz,DELTA_FREQ*MHz,Z0)
    ORIENTATION = 'X'
    print("Now let us simulate an halfwave dipole in free space placed along ",ORIENTATION," axes")
    NECPP,NEC = HalfWavelengthDipole(FREQ*MHz, ORIENTATION)
    theta_rad,E_gain,phi_rad,H_gain = PrintBeamPatternEHplanes(NECPP,NEC,FREQ*MHz,False)
    Geometry_Design(theta_rad,E_gain,phi_rad,H_gain,ground_plane=False)
    ORIENTATION = 'Z'
    print("Now let us simulate an halfwave dipole in free space placed along ",ORIENTATION," axes")
    NECPP,NEC = HalfWavelengthDipole(FREQ*MHz, ORIENTATION)
    theta_rad,E_gain,phi_rad,H_gain = PrintBeamPatternEHplanes(NECPP,NEC,FREQ*MHz,False)
    Geometry_Design(theta_rad,E_gain,phi_rad,H_gain,ground_plane=False)
    # .. Ground plane antenna ..
    NECPP,NEC = QuarterWavelengthMonopole(
        FREQ*MHz, 
        ground_type="radials", 
        num_radials=4, 
        radial_length=(C0/(FREQ*MHz))/4, 
        radial_angle=45,  
        height_z=5.0,       
        eps_r=0.0, 
        sigma=0.0
        )
    R_IN, X_IN = AntennaImpedance(NECPP, NEC, FREQ*MHz)
    print(f"Risultati simulazione a",FREQ,"MHz:")
    print(f"Dipole arms length [m]:",round((C0/FREQ)/4,4))
    print(f"Radiation resistance (R [Ohm]): {round(R_IN,4):.2f} Ohm")
    print(f"Reactance (jX [Ohm]): {round(X_IN,4):.2f} Ohm")
    print(f"Antenna Impedance Za: {complex(R_IN, X_IN)} Ohm")
    #
    NECPP,NEC = QuarterWavelengthMonopole(
            FREQ*MHz, 
            ground_type="radials", 
            num_radials=4, 
            radial_length=(C0/(FREQ*MHz))/4, 
            radial_angle=45,  
            height_z=5.0,       
            eps_r=0.0, 
            sigma=0.0
            )
    theta_rad,E_gain,phi_rad,H_gain = PrintBeamPatternEHplanes(NECPP,NEC,FREQ*MHz,False)
    Geometry_Design(theta_rad, E_gain, phi_rad, H_gain, ground_plane=False)
    # .. Square Loop parameters ..
    FREQ = 63.9  # .. MHz ..
    side = 0.2   # .. Loop quadrato 20x20 cm ..
    # .. L matchiong network ..
    # Cs remove the inductance (serie), Cp raise the impedance up to 50 OHms (shunt)
    Cs_pf = 8.51
    Cp_pf = 955.0 
    # .. Square Loop Antenna Demo  .. 
    print(f"Now let us simulate a square loop antenna of frequancy {FREQ} MHz and side {side} m")
    print(f'A L matching network with two capacitors Cs: {Cs_pf} pf and Cp: {Cp_pf} has been inserted to reach 50 Ohms')
    necpp, nec = SquareLoopAntenna(FREQ*MHz, side,Cp_pf,Cs_pf,'X')
    # --- Esecuzione del Calcolo ---
    z_real, z_imag = AntennaImpedance(necpp,nec, FREQ*1e6)
    Z = complex(z_real, z_imag)
    # .. SWR estimation rispetto a 50 Ohm ..
    swr = SWR(Z, Z0)
    print(f"--- Results of the matching network with Cs={Cs_pf}pF e Cp={Cp_pf}pF ---")
    print(f"Antenna Impedance from the generator: {z_real:.3f} + j({z_imag:.3f}) Ohm")
    print(f"SWR (50 Ohm): {swr:.2f}")
    # .. Visualize antenna geometry ..
    necpp, nec = SquareLoopAntenna(FREQ*MHz, side,Cp_pf,Cs_pf,'X')
    theta_rad,E_gain,phi_rad,H_gain = PrintBeamPatternEHplanes(necpp,nec,FREQ*MHz,False)
    Geometry_Design(theta_rad,E_gain,phi_rad,H_gain,ground_plane=False)
    print("Now place the square loop parallel to plane Y")
    necpp, nec = SquareLoopAntenna(FREQ*MHz, side,Cp_pf,Cs_pf,'Y')
    theta_rad,E_gain,phi_rad,H_gain = PrintBeamPatternEHplanes(necpp,nec,FREQ*1e6,False)
    Geometry_Design(theta_rad,E_gain,phi_rad,H_gain,ground_plane=False)
    print("Now place the square loop parallel to plane Z")
    necpp, nec = SquareLoopAntenna(FREQ*MHz,side,Cp_pf,Cs_pf,'Z')
    theta_rad,E_gain,phi_rad,H_gain = PrintBeamPatternEHplanes(necpp,nec,FREQ*MHz,False)
    Geometry_Design(theta_rad,E_gain,phi_rad,H_gain,ground_plane=False)
    # .. Now let us simulate the L network optimization process for a loop antenna ..
    print("Now let us simulate the L network optimization process for a loop antenna")
    print("Square Loop L network optimization, it requires few seconds ..")
    # .. Initialization Values estimates to obtain high Q: Cs low, Cp very high (both values in pF) .. 
    PlaneOrientation = 'Z'
    initialization = [750.0, 10.5]
    # Limiti fisici: Cp e Cs compresi tra 0.1 pF e 5000 pF
    limiti = [(0.1, 5000.0), (0.1, 5000.0)]
    # .. Powell works well with bounds and different ranges ..
    results = minimize(
        lambda x: estimates_square_loop_swr(FREQ*MHz, side, PlaneOrientation, x),
        initialization,
        method="Powell",
        bounds=limiti,
        options={"xtol": 1e-4, "ftol": 1e-4},
        )
    if results.success:
        Cp_optimized, Cs_optimized = results.x
        swr_final = results.fun
        print("\n.. Matching Network found  ..")
        print(f"Cs (series): {Cs_optimized:.2f} pF")
        print(f"Cp (shunt): {Cp_optimized:.2f} pF")
        print(f"SWR Finale ottenuto: {swr_final:.3f}")
    else:
        print(f"Ottimizzazione non riuscita: {results.message}")
    FREQ = 150
    print(f"Now let us simulate a cross-dipole antenna of frequency {FREQ} MHz ")
    print(f'A dipole placed along X axis and the other ortogonal on the Y axis')
    # .. Cross Dipole Demo ..
    NECPP,NEC = CrossDipole(FREQ*MHz,1,0,1,1,'X')
    theta_rad,E_gain,phi_rad,H_gain = PrintBeamPatternEHplanes(NECPP,NEC,FREQ*MHz,False)
    Geometry_Design(theta_rad,E_gain,phi_rad,H_gain,ground_plane=False)
    # .. 
    print(f'Now a dipole placed along X axis and the other ortogonal on the Z axis')
    NECPP,NEC = CrossDipole(FREQ*MHz,1,0,1,1,'Y')
    theta_rad,E_gain,phi_rad,H_gain = PrintBeamPatternEHplanes(NECPP,NEC,FREQ*MHz,False)
    Geometry_Design(theta_rad,E_gain,phi_rad,H_gain,ground_plane=False)
    # .. 
    print(f'Now a dipole placed along Y axis and the other ortogonal on the Z axis')
    NECPP,NEC = CrossDipole(FREQ*MHz,1,0,1,1,'Z')
    theta_rad,E_gain,phi_rad,H_gain = PrintBeamPatternEHplanes(NECPP,NEC,FREQ*MHz,False)
    Geometry_Design(theta_rad,E_gain,phi_rad,H_gain,ground_plane=False)
#
    MIN_FREQ = MHz*600
    MAX_FREQ = MHz*1100
    FREQ = MHz*900
    DELTA_FREQ = MHz*10
    ALPHA_ANGLE = 5
    TAU = 0.95
    BOOM_LINE_IMPEDANCE = 150
    STUB_LENGTH = 0.05
    STUB_LINE_IMPEDANCE = 150
    NUM_FREQ = int((MAX_FREQ - MIN_FREQ) / DELTA_FREQ)
    ORIENTATION = 'Z'
    # .. Optimization of a Log periodic Antenna ..
    # .. Let starts with the LPDA optimization ..
    print("Now let us optimize a log periodic dipole antenna")
    optimize_swr(MIN_FREQ, MAX_FREQ, NUM_FREQ, ALPHA_ANGLE, TAU, Z0)
    # .. Start simulation of an optimized log periodic antenna ..
    BOOM_LINE_IMPEDANCE = 55
    STUB_LENGTH = 0.0625
    STUB_LINE_IMPEDANCE = 180
    NECPP,NEC,_,_ = LogPeriodicDipoleAntenna(MIN_FREQ,MAX_FREQ, BOOM_LINE_IMPEDANCE, STUB_LENGTH, STUB_LINE_IMPEDANCE, ALPHA_ANGLE,TAU, ORIENTATION)
    # ..
    Geometry_Design()
    PrintVSWR(NECPP,NEC,MIN_FREQ,MAX_FREQ,DELTA_FREQ,Z0)
    NECPP,NEC,_,_ = LogPeriodicDipoleAntenna(MIN_FREQ,MAX_FREQ, BOOM_LINE_IMPEDANCE, STUB_LENGTH, STUB_LINE_IMPEDANCE, ALPHA_ANGLE,TAU, ORIENTATION)
    theta_rad,E_gain,phi_rad,H_gain = PrintBeamPatternEHplanes(NECPP,NEC,FREQ,False)
    Geometry_Design(theta_rad,E_gain,phi_rad,H_gain,ground_plane=False) 
    #
    NECPP,NEC,_,_ = LogPeriodicDipoleAntenna(MIN_FREQ,MAX_FREQ, BOOM_LINE_IMPEDANCE, STUB_LENGTH, STUB_LINE_IMPEDANCE, ALPHA_ANGLE,TAU, ORIENTATION)
    # .. Estimates all the 3D Beam pattern ..
    theta_deg, phi_deg, gains_3d = ComputeFull3DPattern(NECPP, NEC, FREQ, step_deg=3.0)
    # .. H plane extraction (Horizzontal, theta = 90°) ..
    idx_theta_90 = np.argmin(np.abs(theta_deg - 90.0))
    gains_plane_H = gains_3d[idx_theta_90, :]  # .. it changes with phi_deg (0..360°) ..
    # .. E plane extraction (vertical, phi = 90° or along the peak) ..
    idx_phi_90 = np.argmin(np.abs(phi_deg - 90.0))
    gains_plane_E = gains_3d[:, idx_phi_90]    # .. it changes with theta_deg (0..180°) ..
    # .. Plots 3D beam pattern from gains matrix ..
    Plot3DRadiationPattern(gains_3d, theta_deg=theta_deg, phi_deg=phi_deg)
    #
    print("Now i'm going to simulate a linear arry of dipoles")
    FREQ = 2400  # 1 GHz
    wavelength = 3e8 / (FREQ*MHz)
    N = 8
    d = wavelength / 2.0
    target_steer = 30.0  # .. Desired Sttering angle: +30° with respect tho the normal (Y axis) ..
    # .. Array geometry generation ..
    NECPP, NEC, central_seg = HalfWavelengthDipoleArray(freq=FREQ*MHz, num_elements=N, spacing=d, dipole_orientation='z', array_axis='x')
    # .. Main Beam Steering .. 
    SteerArrayDipoleMainBeam(necpp=NECPP, nec=NEC, freq=FREQ*MHz, num_elements=N, spacing=d,central_segment=central_seg, target_angle_deg=target_steer)
    angles_phi, gains, max_gain, peak_phi = ComputeArrayRadiationPattern(necpp=NECPP, nec=NEC, freq=FREQ*MHz, scan_plane='azimuth', fixed_angle_deg=90.0, step_deg=0.5)
    # .. Radiation Pattern estimation along the horizontal plane (theta = 90°) ..
    # .. NEC angle (phi) conversion into an agle with respect to the array normal ..
    # .. Note: A symmetric linear array has two symmetrical front-to-back lobes at +Y and -Y 
    # .. For the front half-space, (0° <= phi <= 180°):
    front_mask = (angles_phi >= 0) & (angles_phi <= 180)
    front_idx = np.argmax(gains[front_mask])
    actual_steer_deg = 90.0 - angles_phi[front_mask][front_idx]
    actual_max_gain = gains[front_mask][front_idx]
    #
    print(f"Required Steering Angle:  {target_steer:.1f}°")
    print(f"Obtained Steering Angle:  {actual_steer_deg:.1f}° (Phi NEC = {angles_phi[front_mask][front_idx]:.1f}°)")
    print(f"Max Gain:  {actual_max_gain:.2f} dBi")
    #
    NECPP, NEC, central_seg = HalfWavelengthDipoleArray(freq=FREQ*MHz, num_elements=N, spacing=d, dipole_orientation='z', array_axis='x')
    # .. Main Beam Steering .. 
    SteerArrayDipoleMainBeam(necpp=NECPP, nec=NEC, freq=FREQ*MHz, num_elements=N, spacing=d,central_segment=central_seg, target_angle_deg=target_steer)
    theta_rad,E_gain,phi_rad,H_gain = PrintBeamPatternEHplanes(NECPP,NEC,FREQ*MHz,False)
    Geometry_Design(theta_rad,E_gain,phi_rad,H_gain,ground_plane=False)
    #
    NECPP, NEC, central_seg = HalfWavelengthDipoleArray(freq=FREQ*MHz, num_elements=N, spacing=d, dipole_orientation='z', array_axis='x')
    # .. Main Beam Steering .. 
    SteerArrayDipoleMainBeam(necpp=NECPP, nec=NEC, freq=FREQ*MHz, num_elements=N, spacing=d,central_segment=central_seg, target_angle_deg=target_steer) 
    # .. Estimates all the 3D Beam pattern ..
    theta_deg, phi_deg, gains_3d = ComputeFull3DPattern(NECPP, NEC, FREQ*MHz, step_deg=3.0)
    # .. H plane extraction (Horizzontal, theta = 90°) ..
    idx_theta_90 = np.argmin(np.abs(theta_deg - 90.0))
    gains_plane_H = gains_3d[idx_theta_90, :]  # .. it changes with phi_deg (0..360°) ..
    # .. E plane extraction (vertical, phi = 90° or along the peak) ..
    idx_phi_90 = np.argmin(np.abs(phi_deg - 90.0))
    gains_plane_E = gains_3d[:, idx_phi_90]    # .. it changes with theta_deg (0..180°) ..
    # .. Plots 3D beam pattern from gains matrix ..
    Plot3DRadiationPattern(gains_3d, theta_deg=theta_deg, phi_deg=phi_deg)
    # .. Now Create the array with reflectors ..
    print("Now simulates a dipole array with reflectors")
    NECPP, NEC, central_seg = HalfWavelengthDipoleArrayWithReflector(freq=FREQ*MHz, num_elements=N, spacing=d, add_reflector=True)
    # .. Main Beam Steering .. 
    SteerArrayDipoleMainBeam(necpp=NECPP, nec=NEC, freq=FREQ*MHz, num_elements=N, spacing=d,central_segment=central_seg, target_angle_deg=target_steer)
    theta_rad,E_gain,phi_rad,H_gain = PrintBeamPatternEHplanes(NECPP,NEC,FREQ*MHz,False)
    Geometry_Design(theta_rad,E_gain,phi_rad,H_gain,ground_plane=False)    
    print("Now simulates a dipole array with reflectors")
    NECPP, NEC, central_seg = HalfWavelengthDipoleArrayWithReflector(freq=FREQ*MHz, num_elements=N, spacing=d, add_reflector=True)
    # .. Main Beam Steering .. 
    SteerArrayDipoleMainBeam(necpp=NECPP, nec=NEC, freq=FREQ*MHz, num_elements=N, spacing=d,central_segment=central_seg, target_angle_deg=target_steer)
    # .. Estimates all the 3D Beam pattern ..
    theta_deg, phi_deg, gains_3d = ComputeFull3DPattern(NECPP, NEC, FREQ*MHz, step_deg=3.0)
    # .. H plane extraction (Horizzontal, theta = 90°) ..
    idx_theta_90 = np.argmin(np.abs(theta_deg - 90.0))
    gains_plane_H = gains_3d[idx_theta_90, :]  # .. it changes with phi_deg (0..360°) ..
    # .. E plane extraction (vertical, phi = 90° or along the peak) ..
    idx_phi_90 = np.argmin(np.abs(phi_deg - 90.0))
    gains_plane_E = gains_3d[:, idx_phi_90]    # varia con theta_deg (0..180°)
    # .. Plots 3D beam pattern from gains matrix ..
    Plot3DRadiationPattern(gains_3d, theta_deg=theta_deg, phi_deg=phi_deg)    
    print("Now let us test a Yagi-Uda Antenna")
    freq_hz = 145e6         
    lengths = [1.035, 0.99, 0.95, 0.93, 0.92, 0.92, 0.90, 0.90, 0.88]
    spacings = [0.31, 0.18, 0.34, 0.52, 0.52, 0.52, 0.52, 0.41]
    # .. Simulation without match ..
    necpp, nec, driven_tag, driven_seg = YagiUdaArray(
        freq=freq_hz,
        lengths_m=lengths,
        spacings_m=spacings,
        wire_radius=0.0015,
        dipole_orientation='z',
        boom_axis='x',
        match_type='none'
    )
    necpp.nec_rp_card(nec, 0, 1, 361, 1, 0, 0, 0, 90.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    z_real = necpp.nec_impedance_real(nec, 0)
    z_imag = necpp.nec_impedance_imag(nec, 0)
    print(f"Z original (without matching): {z_real:.2f} {z_imag:+.2f}j Ohm")

    # .. Beam pattern (RP card) estimation and start simulation ..
    # .. Scan horizontal plane (theta = 90°, phi da 0° a 360° with 1° steps) ..
    necpp.nec_rp_card(nec, 0, 1, 361, 1, 0, 0, 0, 90.0, 0.0, 0.0, 1.0, 0.0, 0.0)

    # .. Read main antenna parameters ..
    z_real = necpp.nec_impedance_real(nec, 0)
    z_imag = necpp.nec_impedance_imag(nec, 0)
    gain_max = necpp.nec_gain_max(nec, 0) # .. MAx Gain in dBi ..
    print(f"Frequecy: {freq_hz/MHz} MHz")
    print(f"Antenna Impedance: {z_real:.2f} + j{z_imag:.2f} Ohm")
    print(f"Max gain: {gain_max:.2f} dBi")
    # .. Beam pattern estimation  (RP card): theta=90°, phi da 0° a 360° (361 points) ..
    n_phi = 361
    necpp.nec_rp_card(nec, 0, 1, n_phi, 1, 0, 0, 0, 90.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    # .. Antenna parameters analysis ..
    results = AnalyzeYagiResults(nec, freq_index=0, z0=50.0, num_phi=n_phi)
    print(f"Frequency:       {freq_hz/MHz:.2f} MHz")
    print(f"Antenna Impedence:       {results['z_real']:.2f} + j{results['z_imag']:.2f} Ohm")
    print(f"ROS (50 Ohm): {results['swr']:.2f}")
    print(f"Max Gain:    {results['gain_max_dbi']:.2f} dBi")
    print(f"Front/Back:      {results['fb_ratio_db']:.2f} dB")

    # .. Clean memory ..
    necpp.nec_delete(nec)
#
    necpp, nec, driven_tag, driven_seg = YagiUdaArray(
        freq=freq_hz,
        lengths_m=lengths,
        spacings_m=spacings,
        wire_radius=0.0015,      # Raggio conduttore: 1.5 mm
        dipole_orientation='z',  # Dipoli verticali (asse Z)
        boom_axis='x'            # Direzione di puntamento lungo +X
    )

    theta_rad,E_gain,phi_rad,H_gain = PrintBeamPatternEHplanes(necpp,nec,freq_hz,False)
    Geometry_Design(theta_rad,E_gain,phi_rad,H_gain,ground_plane=False)
    #
    necpp, nec, driven_tag, driven_seg = YagiUdaArray(
        freq=freq_hz,
        lengths_m=lengths,
        spacings_m=spacings,
        wire_radius=0.0015,      # Raggio conduttore: 1.5 mm
        dipole_orientation='z',  # Dipoli verticali (asse Z)
        boom_axis='x'            # Direzione di puntamento lungo +X
    )

    theta_deg, phi_deg, gains_3d = ComputeFull3DPattern(necpp, nec, freq_hz, step_deg=3.0)
    # .. H plane extraction (Horizzontal, theta = 90°) ..
    idx_theta_90 = np.argmin(np.abs(theta_deg - 90.0))
    gains_plane_H = gains_3d[idx_theta_90, :]  # .. it changes with phi_deg (0..360°) ..
    # .. E plane extraction (vertical, phi = 90° or along the peak) ..
    idx_phi_90 = np.argmin(np.abs(phi_deg - 90.0))
    gains_plane_E = gains_3d[:, idx_phi_90]    # .. it changes with theta_deg (0..180°) ..
    # .. Plots 3D beam pattern from gains matrix ..
    Plot3DRadiationPattern(gains_3d, theta_deg=theta_deg, phi_deg=phi_deg)
    PlotAntenna3D(wires, feed_tag=None, title="3D Yagi-Uda Antenna Geometry")
    
    # .. Now let us analyze the introduction of a matching transformer ..
    print("Now let us analyze the introduction of a Hairpin matching transformer")
    # .. Yagi-Uda 3 elements (es. : 1 Riflectors, 1 Active, 1 Direttori)
    freq_hz = 27e6
    lengths = [5.68, 5.34, 5.06]   # Riflector 5.68m, Source 5.34m, Director 5.06m
    spacings = [1.65, 2.10]  
    # .. Simulation withoiut matching ..
    necpp, nec, driven_tag, driven_seg = YagiUdaArray(
        freq=freq_hz,
        lengths_m=lengths,
        spacings_m=spacings,
        wire_radius=0.0015,
        dipole_orientation='z',
        boom_axis='x',
        match_type='none'
    )
    necpp.nec_rp_card(nec, 0, 1, 361, 1, 0, 0, 0, 90.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    z_real = necpp.nec_impedance_real(nec, 0)
    z_imag = necpp.nec_impedance_imag(nec, 0)
    print(f"Z nativa (senza adattamento): {z_real:.2f} {z_imag:+.2f}j Ohm")

    input("Push a button")
    print("\nNow let us introduce the Hairpin Match ...")
    # .. Automatic estimation of the shortened source dipole and stub ..
    new_rad_len, hp_len, x_ideal = calc_hairpin_driven_length(
        freq=freq_hz,
        current_driven_len_m=lengths[1],
        r_ant=z_real,
        x_ant=z_imag,
        wire_radius=0.0015,
        z0_target=50.0,
        hairpin_z0=300.0
    )
    print(f"Source dipole automatically shortened: {new_rad_len} m (Target X: {x_ideal} Ohm) | Stub: {hp_len} m")
    # .. Update only the source dipole (index 1) ..
    lengths_hp = list(lengths)
    lengths_hp[1] = new_rad_len
    # .. Final simulation with Hairpin mathcing inserted ..
    _, nec3, _, _ = YagiUdaArray(
        freq=freq_hz,
        lengths_m=lengths_hp,
        spacings_m=spacings,
        wire_radius=0.0015,
        dipole_orientation='z',
        boom_axis='x',
        match_type='hairpin',
        hairpin_z0=300.0,
        hairpin_len_m=hp_len
    )
    necpp.nec_rp_card(nec3, 0, 1, 361, 1, 0, 0, 0, 90.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    z_real_hp = necpp.nec_impedance_real(nec3, 0)
    z_imag_hp = necpp.nec_impedance_imag(nec3, 0)
    res3 = AnalyzeYagiResults(nec3, freq_index=0, z0=50.0, num_phi=361)

    print(f"Frequency:         {freq_hz/1e6:.2f} MHz")
    print(f"Antenna Impedance: {z_real_hp:.2f} + j{z_imag_hp:.2f} Ohm")
    print(f"ROS (50 Ohm):      {res3['swr']:.2f}")
    print(f"Max Gain:          {res3['gain_max_dbi']:.2f} dBi")
    print(f"Front/Back:        {res3['fb_ratio_db']:.2f} dB")

    input("Push a button")

    # .. Now let us analyze the introduction of a matching transformer ..
    print("Now let us analyze the introduction of a Gamma Match matching transformer")
    freq_hz = 145e6         
    lengths = [1.035, 0.99, 0.95, 0.93, 0.92, 0.92, 0.90, 0.90, 0.88]
    spacings = [0.31, 0.18, 0.34, 0.52, 0.52, 0.52, 0.52, 0.41]

  
    print("Without any transformer ...")
   
    # .. Beam pattern (RP card) estimation and start simulation ..
    # .. Scan horizontal plane (theta = 90°, phi da 0° a 360° with 1° steps) ..
    necpp.nec_rp_card(nec, 0, 1, 361, 1, 0, 0, 0, 90.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    # .. Read main antenna parameters ..
    z_real = necpp.nec_impedance_real(nec, 0)
    z_imag = necpp.nec_impedance_imag(nec, 0)
    gain_max = necpp.nec_gain_max(nec, 0) # .. MAx Gain in dBi ..
    # .. Beam pattern estimation  (RP card): theta=90°, phi da 0° a 360° (361 points) ..
    n_phi = 361
    necpp.nec_rp_card(nec, 0, 1, n_phi, 1, 0, 0, 0, 90.0, 0.0, 0.0, 1.0, 0.0, 0.0)

    # .. Antenna parameters analysis ..
    results = AnalyzeYagiResults(nec, freq_index=0, z0=50.0, num_phi=n_phi)
    print(f"Frequency:       {freq_hz/MHz:.2f} MHz")
    print(f"Antenna Impedence:       {results['z_real']:.2f} + j{results['z_imag']:.2f} Ohm")
    print(f"ROS (50 Ohm): {results['swr']:.2f}")
    print(f"Max Gain:    {results['gain_max_dbi']:.2f} dBi")
    print(f"Front/Back:      {results['fb_ratio_db']:.2f} dB")
    #
    # .. Clean memory ..
    necpp.nec_delete(nec)
    print("Now let us introduce the Gamma Match")
    #
    r_tube = 0.0015
    r_rod = round(r_tube * 0.75, 5)
    g_spacing = max(round(0.009 * (3e8 / freq_hz), 4), 15.0 * r_rod)
    g_len, g_cap = calc_gamma_match(
    freq=freq_hz,
    r_ant=z_real,
    x_ant=z_imag,
    rod_radius=r_rod,
    driven_radius=r_tube,
    spacing_m=g_spacing)
    print(f"Gamma Match Parameters Length: {g_len} m | Capacitor: {g_cap} pF")
    # .. Now run with gamma match ..
    necpp, nec, driven_tag, driven_seg = YagiUdaArray(
            freq=freq_hz,
            lengths_m=lengths,
            spacings_m=spacings,
            wire_radius=r_tube,      # .. Conductor ray: 1.5 mm ..
            dipole_orientation='z',  # .. Vertical dipoles (along Z) ..
            boom_axis='x',           # .. Boom direction along +X ..
            match_type='gamma',
            hairpin_z0=300.0, hairpin_len_m=0.08,
            gamma_len_m=g_len, gamma_spacing_m=g_spacing, gamma_radius=r_rod, gamma_cap_pf=g_cap)
    # .. Beam pattern (RP card) estimation and start simulation ..
    # .. Scan horizontal plane (theta = 90°, phi da 0° a 360° with 1° steps) ..
    necpp.nec_rp_card(nec, 0, 1, 361, 1, 0, 0, 0, 90.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    # .. Read main antenna parameters ..
    z_real = necpp.nec_impedance_real(nec, 0)
    z_imag = necpp.nec_impedance_imag(nec, 0)
    gain_max = necpp.nec_gain_max(nec, 0) # .. MAx Gain in dBi ..
    # .. Beam pattern estimation  (RP card): theta=90°, phi da 0° a 360° (361 points) ..
    n_phi = 361
    necpp.nec_rp_card(nec, 0, 1, n_phi, 1, 0, 0, 0, 90.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    # .. Antenna parameters analysis ..
    results = AnalyzeYagiResults(nec, freq_index=0, z0=50.0, num_phi=n_phi)
    print(f"Frequency:       {freq_hz/MHz:.2f} MHz")
    print(f"Antenna Impedence:       {results['z_real']:.2f} + j{results['z_imag']:.2f} Ohm")
    print(f"ROS (50 Ohm): {results['swr']:.2f}")
    print(f"Max Gain:    {results['gain_max_dbi']:.2f} dBi")
    print(f"Front/Back:      {results['fb_ratio_db']:.2f} dB")
    # .. Clean memory ..
    necpp.nec_delete(nec)
    # .. Now run with gamma match ..
    necpp, nec, driven_tag, driven_seg = YagiUdaArray(
                freq=freq_hz,
                lengths_m=lengths,
                spacings_m=spacings,
                wire_radius=r_tube,      # .. Conductor ray: 1.5 mm ..
                dipole_orientation='z',  # .. Vertical dipoles (along Z) ..
                boom_axis='x',           # .. Boom direction along +X ..
                match_type='gamma',
                hairpin_z0=300.0, hairpin_len_m=0.08,
                gamma_len_m=g_len, gamma_spacing_m=g_spacing, gamma_radius=r_rod, gamma_cap_pf=g_cap)
    
    theta_deg, phi_deg, gains_3d = ComputeFull3DPattern(necpp, nec, freq_hz, step_deg=3.0)
    # .. H plane extraction (Horizzontal, theta = 90°) ..
    idx_theta_90 = np.argmin(np.abs(theta_deg - 90.0))
    gains_plane_H = gains_3d[idx_theta_90, :]  # .. it changes with phi_deg (0..360°) ..
    # .. E plane extraction (vertical, phi = 90° or along the peak) ..
    idx_phi_90 = np.argmin(np.abs(phi_deg - 90.0))
    gains_plane_E = gains_3d[:, idx_phi_90]    # .. it changes with theta_deg (0..180°) ..
    # .. Plots 3D beam pattern from gains matrix ..
    Plot3DRadiationPattern(gains_3d, theta_deg=theta_deg, phi_deg=phi_deg)
    PlotAntenna3D(wires, feed_tag=None, title="3D Yagi-Uda Antenna Geometry")    
    print("Now let us simulate an Helical Antenna")
    input("Push a button")
    f_center = 1691*MHz
    f_start_mhz = 1550.0
    f_step_mhz = 15.0
    num_freqs = 21  #
    # .. Defines the Helical parameters ..
    H_TURNS = 10
    H_CIRCUMFERENCE = 1.08
    PITCH = 0.25    # .. Is the spacing between consecutive turns ..
    RADIALS = 50
    GROUND_RADIUS = 0.5
    W_RADIUS = 0.001
    necpp, nec, feed_tag, feed_seg = AxialHelicalAntenna(
        freq=f_center,
        num_turns=H_TURNS,
        circumference_wl=H_CIRCUMFERENCE,
        pitch_wl=PITCH,
        gp_radius_wl=GROUND_RADIUS,
        num_radials=RADIALS,
        wire_radius=W_RADIUS,
        right_hand=True
    )
    # .. Visualize the antenna Geometry ..
    PlotAntenna3D(wires, feed_tag=feed_tag, title="Helicoidal Antenna Geometry (RHCP)")
    # .. Analyze the radiation properties ..
    AnalyzeHelicalResults(nec, num_freqs, f_start_mhz, f_step_mhz, f_center, n_theta=361)

    # .. Now plot the 3D beam pattern ..
    necpp, nec, feed_tag, feed_seg = AxialHelicalAntenna(
            freq=f_center,
            num_turns=H_TURNS,
            circumference_wl=H_CIRCUMFERENCE,
            pitch_wl=PITCH,
            gp_radius_wl=GROUND_RADIUS,
            num_radials=RADIALS,
            wire_radius=W_RADIUS,
            right_hand=True
        )
    theta_deg, phi_deg, gains_3d = ComputeFull3DPattern(necpp, nec, f_center, step_deg=3.0)
    # .. H plane extraction (Horizzontal, theta = 90°) ..
    idx_theta_90 = np.argmin(np.abs(theta_deg - 90.0))
    gains_plane_H = gains_3d[idx_theta_90, :]  # .. it changes with phi_deg (0..360°) ..
    # .. E plane extraction (vertical, phi = 90° or along the peak) ..
    idx_phi_90 = np.argmin(np.abs(phi_deg - 90.0))
    gains_plane_E = gains_3d[:, idx_phi_90]    # .. it changes with theta_deg (0..180°) ..
    # .. Plots 3D beam pattern from gains matrix ..
    Plot3DRadiationPattern(gains_3d, theta_deg=theta_deg, phi_deg=phi_deg)
            
    print("Thats all folks!")
        