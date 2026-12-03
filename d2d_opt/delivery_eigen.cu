// Unit-sphere solve from sorted column eigenvectors, including the singular hard case.
struct C {
    double x, y;
    __device__ C(double a=0, double b=0): x(a), y(b) {}
    __device__ C bar() const { return C(x,-y); }
    __device__ C operator+(C b) const { return C(x+b.x,y+b.y); }
    __device__ C operator-(C b) const { return C(x-b.x,y-b.y); }
    __device__ C operator*(C b) const { return C(x*b.x-y*b.y,x*b.y+y*b.x); }
};

extern "C" __global__ void unit_sphere4(
    const double *values, const C *vectors, const C *rhs, C *out, int count
) {
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=count) return;
    double offset[4], power[4], total=0, rest=1, lowest_rhs=0;
    C b[4], hard[4];
    double tol=1e-12*fmax(1.0,fmax(fabs(values[4*id]),fabs(values[4*id+3])));
    for(int i=0;i<4;i++) {
        C v;
        for(int r=0;r<4;r++) v=v+vectors[id*16+r*4+i].bar()*rhs[id*4+r];
        b[i]=v;
        power[i]=v.x*v.x+v.y*v.y;
        total+=power[i];
        offset[i]=values[id*4+i]-values[id*4];
        if(offset[i]<=tol) {
            lowest_rhs=fmax(lowest_rhs,sqrt(power[i]));
            hard[i]=C();
        } else {
            hard[i]=v*C(1/offset[i]);
            rest-=power[i]/(offset[i]*offset[i]);
        }
    }
    if(rest>=0 && lowest_rhs<=1e-14*sqrt(total)) {
        hard[0]=C(sqrt(rest));
        for(int i=0;i<4;i++) b[i]=hard[i];
    } else {
        double lo=0, hi=sqrt(total);
        for(int j=0;j<32;j++) {
            double mid=.5*(lo+hi), sum=0;
            for(int i=0;i<4;i++) {
                double d=offset[i]+mid;
                sum+=power[i]/fmax(d*d,1e-280);
            }
            if(sum>1) lo=mid; else hi=mid;
        }
        for(int i=0;i<4;i++) b[i]=b[i]*C(1/fmax(offset[i]+hi,1e-140));
    }
    C y[4];
    double length=0;
    for(int i=0;i<4;i++) {
        for(int j=0;j<4;j++) y[i]=y[i]+vectors[id*16+i*4+j]*b[j];
        length+=y[i].x*y[i].x+y[i].y*y[i].y;
    }
    for(int i=0;i<4;i++) out[id*4+i] = length>0?y[i]*C(rsqrt(length)):C(i==0);
}
