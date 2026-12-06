#pragma once
#include <vector>

struct StudioBeamScatterInput {
    const double* light_geom;   // (n_light,6) world start/end metres
    const double* light_beta;   // (n_light,bands) native beta magnitude
    const double* camera_geom;  // (n_camera,6) world start/end metres
    const double* camera_beta;  // (n_camera,bands) native beta magnitude
    const double* camera_sensor; // (n_camera,2) T5 film coordinates
    const float* sigma_t;       // (nz,ny,nx) m^-1
    const float* bounds;        // (2,3) world metres
    const double* film;         // (bands,3) RGB response
    int n_light, n_camera, bands, nx, ny, nz, resolution;
    double albedo, asymmetry_g, radius_m, half_width_m, half_height_m;
};

// Returns Studio photo orientation (down,right,RGB), linear float32.
std::vector<float> studio_beam_scatter_image(const StudioBeamScatterInput& input);

// The same exact piecewise-constant optical-depth integral used by the
// scattering estimator, exposed to T1 path propagation and T5 connections.
double studio_volume_optical_depth(const float* sigma_t, const float* bounds,
                                   int nx, int ny, int nz,
                                   const double* start_m, const double* end_m);
