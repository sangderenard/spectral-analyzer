/* plens_surface.h -- the Bezier faces of T2's parametric lens (PLENS, 14949).
 *
 * A face of revolution about local +X:  x = x_vertex + conic_sag(q) + B(u),
 * q = y^2 + z^2, where B is a piecewise cubic Bezier profile in u = r or u = q.
 * A conic face keeps T2's closed form; only a face flagged PLENS_FLAG_BEZIER
 * comes here. The profile table stands after the spectral tail, one table per
 * flagged face in surface order, at the float offset in surface word [7]:
 *   [0] n_segments   [1] variable: 0 = r, 1 = r^2
 *   then per segment: u0, u1, b0, b1, b2, b3   (metres; control ordinates)
 * Beyond the last segment the last ordinate holds (the flat seat of a blank).
 */
#pragma once
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>

enum PlensSurfaceFlags {
    PLENS_FLAG_STOP   = 1,  /* aperture check only */
    PLENS_FLAG_BEZIER = 2,  /* profile table at word [7] */
    PLENS_FLAG_BARE   = 4   /* uncoated: the path keeps 1 - R of Fresnel */
};

/* Floats the canonical payload occupies (header, surfaces, spectral tail and
 * profile tables), or -1 when a table is malformed or runs past `n_floats`. */
inline int plens_payload_floats(const float* p, int n_floats)
{
    if (!p || n_floats < 8) return -1;
    const int n = static_cast<int>(p[1]);
    if (n < 1 || n > 64) return -1;
    int end = 8 + 8 * n;
    if (end > n_floats) return -1;
    if (p[5] > 0.0f) {
        if (!(p[6] >= static_cast<float>(end)) || !(p[7] >= 2.0f * p[5])
            || double(p[6]) + double(n) * double(p[7]) > double(n_floats))
            return -1;
        end = static_cast<int>(p[6]) + n * static_cast<int>(p[7]);
    }
    for (int s = 0; s < n; ++s) {
        const float* w = p + 8 + 8 * s;
        if (!(static_cast<int>(w[6]) & PLENS_FLAG_BEZIER)) continue;
        if (static_cast<int>(w[7]) != end || end + 2 > n_floats) return -1;
        const float* table = p + end;
        const int segments = static_cast<int>(table[0]);
        if (segments < 1 || segments > 4096
            || (table[1] != 0.0f && table[1] != 1.0f)
            || end + 2 + 6 * segments > n_floats)
            return -1;
        float last = 0.0f;
        for (int i = 0; i < segments; ++i) {
            const float* seg = table + 2 + 6 * i;
            if (seg[0] != last || !(seg[1] > seg[0])) return -1;
            for (int j = 0; j < 6; ++j) if (!std::isfinite(seg[j])) return -1;
            last = seg[1];
        }
        end += 2 + 6 * segments;
    }
    return end;
}

struct PlensBezierFace {
    double x_v = 0.0, c = 0.0, kp = 1.0;
    int segments = 0;
    bool squared = false;
    const float* seg = nullptr;

    PlensBezierFace(const float* payload, int surface)
    {
        const float* w = payload + 8 + 8 * surface;
        const float* table = payload + static_cast<int>(w[7]);
        x_v = w[0];
        c = std::abs(w[1]) < 1e-12f ? 0.0 : 1.0 / double(w[1]);
        kp = 1.0 + double(w[5]);
        segments = static_cast<int>(table[0]);
        squared = table[1] != 0.0f;
        seg = table + 2;
    }

    struct Local { double h = 0.0, hq = 0.0, hqq = 0.0; };  /* value, d/dq, d2/dq2 */

    double edge_q(int i) const  /* q where segment i ends */
    {
        const double u = seg[6 * i + 1];
        return squared ? u : u * u;
    }

    int segment_of(double q) const
    {
        int lo = 0, hi = segments;  /* == segments: the seat */
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (q < edge_q(mid)) hi = mid; else lo = mid + 1;
        }
        return lo;
    }

    /* The face on one segment's own polynomial, so a shared edge is one-sided. */
    bool at(double q, int i, Local& out) const
    {
        const double inside = 1.0 - kp * c * c * q;
        if (!(inside > 0.0)) return false;
        const double root = std::sqrt(inside);
        out.h = c * q / (1.0 + root);
        out.hq = 0.5 * c / root;
        out.hqq = 0.25 * kp * c * c * c / (inside * root);
        if (i >= segments) { out.h += seg[6 * (segments - 1) + 5]; return true; }
        const float* w = seg + 6 * i;
        const double u0 = w[0], du = double(w[1]) - u0;
        const double b0 = w[2], b1 = w[3], b2 = w[4], b3 = w[5];
        const double r = std::sqrt(std::max(0.0, q));
        const double s = ((squared ? q : r) - u0) / du, m = 1.0 - s;
        out.h += m*m*m*b0 + 3.0*m*m*s*b1 + 3.0*m*s*s*b2 + s*s*s*b3;
        const double d1 = 3.0 * (m*m*(b1-b0) + 2.0*m*s*(b2-b1) + s*s*(b3-b2)) / du;
        const double d2 = 6.0 * (m*(b2-2.0*b1+b0) + s*(b3-2.0*b2+b1)) / (du*du);
        if (squared) { out.hq += d1; out.hqq += d2; }
        else if (r > 1e-10) {
            out.hq += d1 / (2.0 * r);
            out.hqq += (d2 - d1 / r) / (4.0 * q);
        } else out.hq += 0.5 * d2;
        return true;
    }

    /* Largest |dh/dr| on a segment over r <= r_max, from its derivative polygon. */
    double slope_bound(int i, double r_max) const
    {
        const double inside = 1.0 - kp * c * c * r_max * r_max;
        double bound = inside > 0.0
            ? std::abs(c) * r_max / std::min(1.0, std::sqrt(inside))
            : std::numeric_limits<double>::infinity();
        if (i >= segments) return bound;
        const float* w = seg + 6 * i;
        const double du = double(w[1]) - double(w[0]);
        const double d = 3.0 * std::max({std::abs(double(w[3]) - w[2]),
                                         std::abs(double(w[4]) - w[3]),
                                         std::abs(double(w[5]) - w[4])}) / du;
        return bound + (squared ? 2.0 * r_max * d : d);
    }

    /* First root of f on [a, b], all in segment i. |f'| <= speed there, so an
     * interval whose ends are too far from zero to reach it holds none. */
    template <class F>
    bool first_root(const F& f, double a, double b, double fa, double fb,
                    double speed, int depth, double& t) const
    {
        if (fa == 0.0) { t = a; return true; }
        if (fb == 0.0 || (fa < 0.0) != (fb < 0.0)) {
            for (int k = 0; k < 200; ++k) {
                /* Newton from the closer end, kept inside the bracket. */
                double g = 0.0;
                const bool left = std::abs(fa) < std::abs(fb);
                const double from = left ? a : b;
                const double value = f(from, g);
                double next = g != 0.0 ? from - value / g : 0.5 * (a + b);
                if (!(next > a && next < b) || k % 3 == 2) next = 0.5 * (a + b);
                if (next <= a || next >= b) break;
                const double fn = f(next, g);
                if (fn == 0.0) { a = b = next; break; }
                if ((fn < 0.0) == (fa < 0.0)) { a = next; fa = fn; }
                else                          { b = next; fb = fn; }
            }
            t = std::abs(fa) < std::abs(fb) ? a : b;
            return true;
        }
        if (depth >= 40 || std::abs(fa) + std::abs(fb) > speed * (b - a)) return false;
        const double mid = 0.5 * (a + b);
        double g = 0.0;
        const double fm = f(mid, g);
        return first_root(f, a, mid, fa, fm, speed, depth + 1, t)
            || first_root(f, mid, b, fm, fb, speed, depth + 1, t);
    }

    /* The ray's first meeting with the face at t >= t_min. `segment` is the one
     * that holds it, or -1 on the vertical wall of an etched step. */
    bool intersect(const Eigen::Vector3d& o, const Eigen::Vector3d& d,
                   double t_min, double& t, int& segment) const
    {
        /* Every ordinate lies in the control polygon's hull, so the face lies
         * between two copies of its conic: the ray can only meet it between them. */
        double lo = seg[2], hi = seg[2];
        for (int i = 0; i < segments; ++i)
            for (int j = 2; j < 6; ++j) {
                lo = std::min(lo, double(seg[6*i + j]));
                hi = std::max(hi, double(seg[6*i + j]));
            }
        double ends[2];
        for (int side = 0; side < 2; ++side)
            if (!conic(o, d, x_v + (side ? hi : lo), c, kp, t_min - 1e-6, ends[side]))
                return false;
        double a = std::min(ends[0], ends[1]), b = std::max(ends[0], ends[1]);
        const double pad = 1e-12 + 1e-9 * (b - a);
        a = std::max(a - pad, t_min);
        b += pad;
        if (!(b > a)) return false;

        const double qa = d.y()*d.y() + d.z()*d.z();
        const double qb = o.y()*d.y() + o.z()*d.z();
        const double qc = o.y()*o.y() + o.z()*o.z();
        const auto q_at = [&](double x) { return std::max(0.0, (qa*x + 2.0*qb)*x + qc); };
        double from = a;
        bool have_previous = false;
        double previous = 0.0;
        for (int guard = 0; guard < 2 * segments + 4 && from < b; ++guard) {
            /* The segment just after `from`, and where the ray leaves it. */
            const double probe = from + std::min(1e-13, 0.5 * (b - from));
            const int i = segment_of(q_at(probe));
            double until = b;
            const double edges[2] = {i > 0 ? edge_q(i - 1) : -1.0,
                                     i < segments ? edge_q(i) : -1.0};
            for (double edge : edges) {
                if (edge <= 0.0 || qa < 1e-30) continue;
                const double disc = qb*qb - qa*(qc - edge);
                if (disc <= 0.0) continue;
                const double root = std::sqrt(disc);
                for (double x : {(-qb - root) / qa, (-qb + root) / qa})
                    if (x > probe && x < until) until = x;
            }
            const double r_max = std::sqrt(std::max(q_at(from), q_at(until)));
            const double speed = std::abs(d.x()) + std::sqrt(qa) * slope_bound(i, r_max);
            bool valid = true;
            const auto f = [&](double x, double& g) {
                const double q = q_at(x);
                Local v;
                if (!at(q, i, v)) { valid = false; g = 0.0; return 1.0; }
                g = d.x() - v.hq * 2.0 * (qa*x + qb);
                return o.x() + x*d.x() - x_v - v.h;
            };
            double g = 0.0;
            const double fa = f(from, g), fb = f(until, g);
            if (!valid) return false;
            if (have_previous && previous != 0.0 && fa != 0.0
                && (previous < 0.0) != (fa < 0.0)) {
                t = from; segment = -1; return true;
            }
            if (first_root(f, from, until, fa, fb, speed, 0, t)) {
                segment = i;
                return valid;
            }
            have_previous = true;
            previous = fb;
            from = until;
        }
        return false;
    }

    /* The conic alone: the root on its own sheet (1 - (1+k) c x > 0). */
    static bool conic(const Eigen::Vector3d& o, const Eigen::Vector3d& d,
                      double x_v, double c, double kp, double t_min, double& t)
    {
        if (c == 0.0) {
            if (std::abs(d.x()) < 1e-12) return false;
            t = (x_v - o.x()) / d.x();
            return t >= t_min;
        }
        const double ox = o.x() - x_v;
        const double A = c * (d.y()*d.y() + d.z()*d.z() + kp*d.x()*d.x());
        const double H = c * (o.y()*d.y() + o.z()*d.z() + kp*ox*d.x()) - d.x();
        const double C = c * (o.y()*o.y() + o.z()*o.z() + kp*ox*ox) - 2.0*ox;
        const double disc = H*H - A*C;
        if (disc < 0.0) return false;
        /* The stable pair: no difference of near-equal numbers. */
        const double big = -(H + (H < 0.0 ? -std::sqrt(disc) : std::sqrt(disc)));
        const double roots[2] = {big != 0.0 ? C / big : 0.0,
                                 std::abs(A) > 1e-300 ? big / A
                                     : std::numeric_limits<double>::infinity()};
        bool found = false;
        for (double x : roots) {
            if (!std::isfinite(x) || x < t_min) continue;
            if (1.0 - kp * c * (ox + x*d.x()) <= 0.0) continue;
            if (!found || std::abs(x) < std::abs(t)) { t = x; found = true; }
        }
        return found;
    }
};
