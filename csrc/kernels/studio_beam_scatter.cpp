#include "studio_beam_scatter.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace {
constexpr double PI = 3.141592653589793238462643383279502884;
struct V3 {
    double x, y, z;
    V3 operator+(V3 b) const { return {x+b.x, y+b.y, z+b.z}; }
    V3 operator-(V3 b) const { return {x-b.x, y-b.y, z-b.z}; }
    V3 operator*(double k) const { return {x*k, y*k, z*k}; }
};
double dot(V3 a, V3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
double norm(V3 a) { return std::sqrt(dot(a,a)); }
V3 point(const double* p) { return {p[0],p[1],p[2]}; }
V3 point(const float* p) { return {p[0],p[1],p[2]}; }

struct Grid {
    const float* sigma;
    V3 low, high;
    int nx, ny, nz;
    double coefficient(V3 p) const {
        if (p.x < low.x || p.y < low.y || p.z < low.z ||
            p.x >= high.x || p.y >= high.y || p.z >= high.z) return 0.;
        const int x = std::clamp((int)((p.x-low.x)/(high.x-low.x)*nx),0,nx-1);
        const int y = std::clamp((int)((p.y-low.y)/(high.y-low.y)*ny),0,ny-1);
        const int z = std::clamp((int)((p.z-low.z)/(high.z-low.z)*nz),0,nz-1);
        return sigma[(z*ny+y)*nx+x];
    }
    double depth(V3 a,V3 b) const {
        const V3 d=b-a;
        const double length=norm(d);
        if (!(length>0.)) return 0.;
        double enter=0.,leave=1.;
        const double aa[3]={a.x,a.y,a.z},dd[3]={d.x,d.y,d.z};
        const double lo[3]={low.x,low.y,low.z},hi[3]={high.x,high.y,high.z};
        const int dims[3]={nx,ny,nz};
        for(int k=0;k<3;++k){
            if(dd[k]==0.){if(aa[k]<lo[k]||aa[k]>hi[k])return 0.;continue;}
            double t0=(lo[k]-aa[k])/dd[k],t1=(hi[k]-aa[k])/dd[k];
            if(t1<t0)std::swap(t0,t1);
            enter=std::max(enter,t0);leave=std::min(leave,t1);
            if(leave<=enter)return 0.;
        }
        if(nx==1&&ny==1&&nz==1)return sigma[0]*length*(leave-enter);
        std::vector<double> cuts{enter,leave};
        cuts.reserve((size_t)nx+ny+nz+5);
        for(int k=0;k<3;++k){
            if(dd[k]==0.)continue;
            for(int i=1;i<dims[k];++i){
                const double plane=lo[k]+(hi[k]-lo[k])*(double)i/dims[k];
                const double t=(plane-aa[k])/dd[k];
                if(t>enter&&t<leave)cuts.push_back(t);
            }
        }
        std::sort(cuts.begin(),cuts.end());
        double tau=0.;
        for(size_t i=1;i<cuts.size();++i){
            const double dt=cuts[i]-cuts[i-1];
            if(dt>0.)tau+=coefficient(a+d*((cuts[i-1]+cuts[i])*.5))*dt*length;
        }
        return tau;
    }
};

struct Cell { int x,y,z; bool operator==(Cell b) const {return x==b.x&&y==b.y&&z==b.z;} };
struct CellHash {
    size_t operator()(Cell c) const {
        uint64_t h=1469598103934665603ull;
        for(int v:{c.x,c.y,c.z}){h^=(uint32_t)v;h*=1099511628211ull;}
        return (size_t)h;
    }
};
Cell cell(V3 p,double width){return {(int)std::floor(p.x/width),(int)std::floor(p.y/width),(int)std::floor(p.z/width)};}
double phase(double g,double cosine){
    const double denom=std::pow(1.+g*g-2.*g*std::clamp(cosine,-1.,1.),1.5);
    return (1.-g*g)/(4.*PI*denom);
}
void splat(std::vector<float>& image,const StudioBeamScatterInput& in,int ci,const std::vector<double>& spectrum){
    double rgb[3]={0.,0.,0.};
    for(int b=0;b<in.bands;++b)for(int k=0;k<3;++k)
        rgb[k]+=spectrum[(size_t)b]*in.film[(size_t)b*3+k];
    if(!(rgb[0]+rgb[1]+rgb[2]>0.))return;
    const double fy=(in.camera_sensor[(size_t)ci*2]+in.half_width_m)*in.resolution/(2.*in.half_width_m)-0.5;
    const double fz=(in.camera_sensor[(size_t)ci*2+1]+in.half_height_m)*in.resolution/(2.*in.half_height_m)-0.5;
    const int y0=(int)std::floor(fy),z0=(int)std::floor(fz);
    double total=0.;
    for(int dy=0;dy<2;++dy)for(int dz=0;dz<2;++dz){
        const int y=y0+dy,z=z0+dz;
        if(y<0||z<0||y>=in.resolution||z>=in.resolution)continue;
        total+=std::max(0.,1.-std::abs(y-fy))*std::max(0.,1.-std::abs(z-fz));
    }
    if(!(total>0.))return;
    for(int dy=0;dy<2;++dy)for(int dz=0;dz<2;++dz){
        const int y=y0+dy,z=z0+dz;
        if(y<0||z<0||y>=in.resolution||z>=in.resolution)continue;
        const double w=std::max(0.,1.-std::abs(y-fy))*std::max(0.,1.-std::abs(z-fz))/total;
        const size_t pixel=((size_t)z*in.resolution+y)*3; // T5 readback transposes right/up.
        for(int k=0;k<3;++k)image[pixel+k]+=(float)(rgb[k]*w);
    }
}
}

std::vector<float> studio_beam_scatter_image(const StudioBeamScatterInput& in){
    const size_t pixel_count=(size_t)in.resolution*in.resolution*3;
    std::vector<float> image(pixel_count,0.f);
    if(in.n_light==0||in.n_camera==0||in.albedo==0.)return image;
    const Grid grid{in.sigma_t,point(in.bounds),point(in.bounds+3),in.nx,in.ny,in.nz};
    const double radius=in.radius_m, radius2=radius*radius, width=4.*radius;
    const double kernel=3./(4.*PI*radius*radius*radius);
    std::unordered_map<Cell,std::vector<int>,CellHash> buckets;
    std::vector<V3> light_start((size_t)in.n_light),light_dir((size_t)in.n_light);
    std::vector<double> light_length((size_t)in.n_light);
    size_t samples=0;
    for(int i=0;i<in.n_light;++i){
        const double* row=in.light_geom+(size_t)i*6;
        const V3 a=point(row),d=point(row+3)-a;
        const double length=norm(d);
        light_start[(size_t)i]=a;light_length[(size_t)i]=length;
        if(!(length>0.))continue;
        light_dir[(size_t)i]=d*(1./length);
        const int count=std::max(1,(int)std::ceil(length/(2.*radius)));
        samples+=(size_t)count;
        if(samples>2000000u)throw std::invalid_argument("beam index exceeds two million segment samples");
        for(int j=0;j<count;++j){
            const V3 mid=a+d*((j+.5)/count);
            buckets[cell(mid,width)].push_back(i);
        }
    }
    std::vector<int> seen((size_t)in.n_light,-1);
    int stamp=0;
    for(int ci=0;ci<in.n_camera;++ci){
        const double* crow=in.camera_geom+(size_t)ci*6;
        const V3 ca=point(crow),delta=point(crow+3)-ca;
        const double length=norm(delta);
        if(!(length>0.))continue;
        const V3 dir=delta*(1./length);
        const int steps=std::max(1,(int)std::ceil(length/(radius*.5)));
        if(steps>10000)throw std::invalid_argument("camera segment needs more than 10000 atmosphere steps");
        const double step=length/steps;
        std::vector<double> spectrum((size_t)in.bands,0.);
        for(int j=0;j<steps;++j){
            const V3 p=ca+dir*((j+.5)*step);
            const double sigma_s=grid.coefficient(p)*in.albedo;
            if(!(sigma_s>0.))continue;
            const double camera_transmit=std::exp(-grid.depth(ca,p));
            const Cell home=cell(p,width);
            if(stamp==std::numeric_limits<int>::max()){
                std::fill(seen.begin(),seen.end(),-1);stamp=0;
            }
            ++stamp;
            for(int dx=-1;dx<=1;++dx)for(int dy=-1;dy<=1;++dy)for(int dz=-1;dz<=1;++dz){
                const auto found=buckets.find({home.x+dx,home.y+dy,home.z+dz});
                if(found==buckets.end())continue;
                for(int li:found->second){
                    if(seen[(size_t)li]==stamp)continue;
                    seen[(size_t)li]=stamp;
                    const V3 a=light_start[(size_t)li],u=light_dir[(size_t)li];
                    const double q=dot(p-a,u);
                    const double perp2=dot(p-a,p-a)-q*q;
                    if(perp2>=radius2)continue;
                    const double half=std::sqrt(std::max(0.,radius2-std::max(0.,perp2)));
                    const double begin=std::max(0.,q-half),end=std::min(light_length[(size_t)li],q+half);
                    if(end<=begin)continue;
                    const V3 middle=a+u*((begin+end)*.5);
                    const double factor=(end-begin)*kernel*sigma_s*step*camera_transmit
                        *std::exp(-grid.depth(a,middle))*phase(in.asymmetry_g,-dot(u,dir));
                    const double* lb=in.light_beta+(size_t)li*in.bands;
                    const double* cb=in.camera_beta+(size_t)ci*in.bands;
                    for(int b=0;b<in.bands;++b)spectrum[(size_t)b]+=lb[b]*cb[b]*factor;
                }
            }
        }
        splat(image,in,ci,spectrum);
    }
    return image;
}

double studio_volume_optical_depth(const float* sigma_t, const float* bounds,
                                   int nx, int ny, int nz,
                                   const double* start_m, const double* end_m) {
    const Grid grid{sigma_t, point(bounds), point(bounds+3), nx, ny, nz};
    return grid.depth(point(start_m), point(end_m));
}
