# NECPP_Library
# About the project NECPP_LIB is a set of routines aimed at simulating and visualizing antenna structures with the NECPP simulation software. The code is written in Python 3 and is an alternative to other libraries.
The library implements the following functions:
# .. This function adds a wire, and it is used only to show the NEC geometry ..
add_wire(nec, tag, seg, x1, y1, z1, x2, y2, z2, r, rdel=1, rrad=1):
# .. Defines a shortened quarter-wave monopole antenna with loading coils, ground, and orientation ..
ShortenedLoadedMonopole(freq,shortening_pct=25.0,coil_pos_ratio=0.5,coil_q=250.0,ground_type="real",num_radials=4,radial_length=None,radial_angle=45.0,height_z=0.0,tilt_deg=0.0,azimuth_deg=0.0,
eps_r=13.0,sigma=0.005,wire_radius=0.001,auto_tune=True,plot_ground_ref=True):
# .. Defines a shortened half-wave dipole antenna with symmetrical loading coils, ground, and orientation ..
ShortenedLoadedDipole(freq,shortening_pct=25.0,coil_pos_ratio=0.5,coil_q=250.0,height_z=10.0,azimuth_deg=0.0,tilt_deg=0.0,ground_type="real",eps_r=13.0,sigma=0.005,wire_radius=0.001,auto_tune=True,plot_ground_ref=True):  
# .. Quarter wavelength monopole geometry ..
QuarterWavelengthMonopole(freq, ground_type="radials", num_radials=4, radial_length=None, radial_angle=45.0,height_z=0.0,eps_r=13.0, sigma=0.005):
# .. Cross Dipole Geometry ..
CrossDipole(freq,EX1_real,EX1_imag,EX2_real,EX2_imag,Orientation):
# .. Half-wavelength dipole geometry ..
HalfWavelengthDipole(freq, Orientation):
# .. Create a square loop antenna geometry ..
SquareLoopAntenna(freq, SquareSide,Cp,Cs,PlaneOrientation):
# .. L network optimization for the square loop ..
estimates_square_loop_swr(freq, SquareSide, PlaneOrientation, componenti):
#
# .. The following functions are used to simulate a log-periodic dipole antenna ..
#
# .. Defines boom length and antenna frequency band ..
BoomLength(MinFreq,MaxFreq,FactorK,ElevationAngle):
# .. Defines the dipole's length and spacing  ..
DipoleLengthSpacing(MinFreq,BoomLength,Tau,ElevationAngle):
# .. Analytical definition of the TAU parameter .. 
TauToInclination(Json_Filename,InclinationAngle,Tau):
# .. Correct the length and radius of each segment; try to follow the Necpp rules ..
AdjustSegmentsLengthAndradius(Length,Freq):
# .. Design the log periodic dipole antenna geometry ..
LogPeriodicDipoleAntenna(MinFreq, MaxFreq, BoomZ, StubLen, StubZ, Alpha,Tau, Orientation):
# .. The following functions are used to optimize the stub of an LPDA antenna ..
# .. Simulate the SWR and the antenna impedance for the optimization of the LPDA antenna ..
Simulate_SWR_Za(necpp,nec,MinFreq, MaxFreq, n_freqs, BoomZ, StubLen, StubZ, Alpha, Tau, Orientation):
#
# .. These functions create a linear Array of Dipoles and steer the beam ..
#
HalfWavelengthDipoleArray(freq, num_elements, spacing, dipole_orientation='z', array_axis='x'):
# .. This function is used to steer the main beam toward a specific direction ..
SteerArrayDipoleMainBeam(necpp, nec, freq, num_elements, spacing, central_segment, target_angle_deg, amplitudes=None):
# .. This function estimates the beam direction of the main beam ..
ComputeArrayRadiationPattern(necpp, nec, freq, scan_plane='azimuth', fixed_angle_deg=90.0, step_deg=1.0):    
# .. This function creates a dipole array with reflectors .. 
HalfWavelengthDipoleArrayWithReflector(freq, num_elements, spacing, add_reflector=True):
#
# .. The following routines are for the Yagi-Uda antenna
#
# .. Design a Yagi-Uda array ..
YagiUdaArray(freq, lengths_m, spacings_m, wire_radius=0.008,dipole_orientation='z', boom_axis='x', match_type='none',hairpin_z0=300.0, hairpin_len_m=0.08, gamma_len_m=0.45, gamma_spacing_m=0.08, gamma_radius=0.005, gamma_cap_pf=75.0):
# .. Calculate the exact length of the Hairpin transformer ..
def calc_hairpin_driven_length(freq, current_driven_len_m, r_ant, x_ant, wire_radius=0.0015, z0_target=50.0, hairpin_z0=300.0):
# .. Calculate the exact parameters of the hairpin matching transformers ..
calc_hairpin_match(freq, r_ant, x_ant=0.0, z0_target=50.0, hairpin_z0=300.0):
# .. Calculate the gamma match transformer ..
calc_gamma_match(freq, r_ant, x_ant=0.0, z0_target=50.0,rod_radius=None, driven_radius=0.002, spacing_m=None):    
# .. Analyse a Yagi-Uda array ..
AnalyzeYagiResults(nec, freq_index=0, z0=50.0, num_phi=361):  
#
# .. The following routines are for Helical Antenna ..
#
# .. Defines a Helical Antenna ..
AxialHelicalAntenna(freq,num_turns=10,circumference_wl=1.08,pitch_wl=0.25,gp_radius_wl=0.50,num_radials=26,wire_radius=0.001,right_hand=True):
#
# .. Service routines ..
#
# .. This Function Calculates the full 3D beam pattern .. 
ComputeFull3DPattern(necpp, nec, freq, step_deg=3.0, has_ground=False):  
# .. This function plots the 3D beam pattern starting from the Gain matrix already estimated (in dBi) ..
Plot3DRadiationPattern(gains_db, theta_deg=None, phi_deg=None, dynamic_range_db=35.0, title="3D Beam Pattern"):
# .. Estimate the antenna impedance .. 
AntennaImpedance(necpp,nec, Freq):
# .. Normalize 1D vectors with respect to the maximum value .. 
Normalization(*args):
# .. Estimates and prints the E and H plane beam pattern ..
PrintBeamPatternEHplanes(necpp, nec, freq, has_infinite_ground):
# .. Estimates the SWR in a given frequency range ..
PrintVSWR(necpp,nec,min_freq,max_freq,delta_freq,z0):    
# .. Estimates the S11 in a given frequency range ..
PrintS11(necpp,nec,min_freq,max_freq,delta_freq,z0):
# .. Plot the antenna geometry..
PlotAntenna3D(wires, feed_tag=None, title="3D Antenna Geometry"): 
# .. This function is useful to read the input data from a stdio keyboard it eliminates the comments ..
read_float_input(prompt, min_val=None, max_val=None):
# .. Gain vector normalization ..
_normalize_dbi(gain_dbi, max_ref_dbi, min_ref_dbi, dyn_range=30.0):
 # .. Plot the antenna geometry and E/H beam pattern plane ..
Geometry_Design()

Usage: python3 Source/Demo.py    <--- this demo provides an example of use of all the functions implemented in necpp_functions.py 


License:
See LICENSE.txt for more information.

Contact: Massimo Donelli - massimo.donelli@unitn.it 

Project link: 
