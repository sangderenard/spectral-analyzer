#pragma once
/* auto-generated from camera_designer/volume_march.py by
 * python -m camera_designer.volume_march_native -- DO NOT EDIT */
#include <cmath>

namespace volume_march_laws {

struct face_result { double cosine, reflectance; };
inline face_result face(double ci, double n1, double n2)
{
    const double v0 = sqrt(fmax(0, -pow(n1, 2)*(1 - pow(ci, 2))/pow(n2, 2) + 1));
    const double v1 = ci*n1;
    const double v2 = n2*v0;
    const double v3 = ci*n2;
    return { v0, (1.0/2.0)*pow(v1 - v2, 2)/pow(v1 + v2, 2) + (1.0/2.0)*pow(n1*v0 - v3, 2)/pow(n1*v0 + v3, 2) };
}

struct turn_result { double rx, ry, rz, tx, ty, tz; };
inline turn_result turn(double ci, double ct, double dx, double dy, double dz, double mx, double my, double mz, double n1, double n2)
{
    const double v0 = 2*ci;
    const double v1 = n1/n2;
    const double v2 = ci*v1 - ct;
    return { dx + mx*v0, dy + my*v0, dz + mz*v0, dx*v1 + mx*v2, dy*v1 + my*v2, dz*v1 + mz*v2 };
}

struct flight_result { double chord; };
inline flight_result flight(double sigma, double u)
{
    return { -log(u)/sigma };
}

struct rayleigh_angle_result { double mu; };
inline rayleigh_angle_result rayleigh_angle(double u)
{
    const double v0 = 4*u - 2;
    const double v1 = cbrt(v0 + sqrt(pow(v0, 2) + 1));
    return { v1 - 1/v1 };
}

struct henyey_angle_result { double mu; };
inline henyey_angle_result henyey_angle(double g, double u)
{
    const double v0 = pow(g, 2);
    return { (1.0/2.0)*(v0 - pow(1 - v0, 2)/pow(2*g*u - g + 1, 2) + 1)/g };
}

struct bend_result { double bx, by, bz; };
inline bend_result bend(double dx, double dy, double dz, double mu, double phi, double s)
{
    const double v0 = sqrt(fmax(0, 1 - pow(mu, 2)));
    const double v1 = 1.0/(dz + s);
    const double v2 = sin(phi);
    const double v3 = dy*v2;
    const double v4 = cos(phi);
    const double v5 = s*v1;
    const double v6 = dx*v4;
    return { dx*mu + v0*(-dx*v1*v3 + v4*(-pow(dx, 2)*v5 + 1)), dy*mu + v0*(-dy*v5*v6 + v2*(-pow(dy, 2)*v1 + s)), dz*mu + v0*(-s*v6 - v3) };
}

}  // namespace volume_march_laws
